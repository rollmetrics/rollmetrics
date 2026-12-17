"""Standalone Cloud Run multi-annotator web app for RollMetrics hand-burst labeling."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Annotated, Any, Protocol
from urllib.parse import quote

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from google.auth.exceptions import GoogleAuthError
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel, Field

KEYS: dict[str, str] = {
    "2": "two",
    "3": "three",
    "4": "four",
    "u": "points_unclear",
    "v": "advantage",
    "p": "penalty",
    "e": "deduction",
    "q": "dq",
    "g": "procedural",
    "d": "cancel_score",
    "w": "winner_raise",
    "n": "not_signal",
    "x": "cant_tell",
    "h": "hand_not_visible",
    "r": "ref_not_tracked",
    "o": "other_mat_ref",
}
VALID_LABELS: tuple[str, ...] = (*KEYS.values(), "skip")
HANDS: tuple[str, ...] = ("armband", "no_armband", "both", "unknown")

CORE_CLASS_MAP: dict[str, str] = {
    "two": "2",
    "three": "3",
    "four": "4",
    "advantage": "advantage",
    "penalty": "penalty",
    "deduction": "penalty",
    "dq": "penalty",
    "not_signal": "not_signal",
    "procedural": "not_signal",
    "winner_raise": "not_signal",
    "cancel_score": "not_signal",
    "cant_tell": "cant_tell",
    "points_unclear": "cant_tell",
    "hand_not_visible": "cant_tell",
    "ref_not_tracked": "cant_tell",
    "other_mat_ref": "cant_tell",
}

DEFAULT_GOOGLE_CLIENT_ID = ""
DEFAULT_ALLOWLIST = ""
DEFAULT_GCS_BUCKET = "rollmetrics-media-store"
DEFAULT_GCS_PREFIX = "hand_labels/active_queue_v1"

_SAFE_GIF_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.gif$")
_SAFE_MATCH_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
MAX_RANGE_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB cap for Cloud Run HTTP/1.1 & iOS Safari compatibility
_GCS_CRED_CACHE: dict[str, Any] = {"creds": None}


def load_match_context(crops_root: Path) -> dict[str, dict[str, Any]]:
    """Load optional match_context.json mapping match_id to masked video URI and YouTube start metadata."""
    ctx_path = crops_root / "match_context.json"
    if not ctx_path.is_file():
        return {}
    try:
        raw = json.loads(ctx_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def parse_gcs_uri(uri: str) -> tuple[str, str] | None:
    """Parse gs://bucket/object into (bucket, object_name)."""
    text = str(uri or "").strip()
    if not text.startswith("gs://"):
        return None
    rest = text[len("gs://") :]
    if "/" not in rest:
        return None
    bucket, obj = rest.split("/", 1)
    if not bucket or not obj:
        return None
    return bucket, obj


def parse_bounded_byte_range(
    range_header: str | None,
    total_size: int,
    max_chunk_bytes: int = MAX_RANGE_CHUNK_BYTES,
) -> tuple[int, int]:
    """Parse an HTTP Range header and clamp every response to <= max_chunk_bytes."""
    if total_size <= 0:
        raise HTTPException(status_code=416, detail="Empty media object.")
    if not range_header:
        return 0, min(total_size - 1, max_chunk_bytes - 1)
    m = _RANGE_RE.match(range_header.strip())
    if not m:
        raise HTTPException(
            status_code=416,
            detail="Unsupported Range header.",
            headers={"Content-Range": f"bytes */{total_size}"},
        )
    raw_start, raw_end = m.group(1), m.group(2)
    if raw_start == "" and raw_end == "":
        raise HTTPException(
            status_code=416,
            detail="Empty Range bounds.",
            headers={"Content-Range": f"bytes */{total_size}"},
        )
    if raw_start == "":
        suffix = int(raw_end)
        if suffix <= 0:
            raise HTTPException(
                status_code=416,
                detail="Invalid suffix range.",
                headers={"Content-Range": f"bytes */{total_size}"},
            )
        start = max(0, total_size - min(suffix, max_chunk_bytes))
        end = total_size - 1
    else:
        start = int(raw_start)
        if start >= total_size:
            raise HTTPException(
                status_code=416,
                detail="Requested range start beyond EOF.",
                headers={"Content-Range": f"bytes */{total_size}"},
            )
        req_end = int(raw_end) if raw_end != "" else total_size - 1
        end = min(total_size - 1, req_end, start + max_chunk_bytes - 1)
        if end < start:
            raise HTTPException(
                status_code=416,
                detail="Requested range end before start.",
                headers={"Content-Range": f"bytes */{total_size}"},
            )
    return start, end


def build_youtube_context_url(ctx: dict[str, Any], lead_in_sec: float) -> str:
    """Build a direct YouTube URL offset to the match start plus burst lead-in seconds."""
    vid = str(ctx.get("video_id") or "").strip()
    if not vid:
        return ""
    try:
        start_sec = float(ctx.get("start_sec") or 0.0)
    except (TypeError, ValueError):
        start_sec = 0.0
    t_abs = max(0, round(start_sec + max(0.0, lead_in_sec)))
    return f"https://www.youtube.com/watch?v={quote(vid, safe='')}&t={t_abs}s"


def sample_id(burst_id: str) -> str:
    """Stable, human-readable unique ID for every hand-burst sample."""
    return "HB-" + hashlib.sha1(burst_id.encode("utf-8")).hexdigest()[:8]


def safe_burst_filename(burst_id: str) -> str:
    """Sanitize a burst ID to match rendered GIF filenames."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", burst_id)


def sanitize_email_filename(email: str) -> str:
    """Sanitize an annotator email for safe GCS/local JSONL filenames."""
    cleaned = re.sub(r"[^a-z0-9.@_-]+", "_", (email or "").strip().lower())
    cleaned = cleaned.replace("..", "_").strip("._")
    if not cleaned:
        raise ValueError(f"Invalid annotator email: {email!r}")
    return cleaned


def to_core_ibjjf_class(label: str) -> str:
    """Map detailed referee signal labels into the 7 core IBJJF classes."""
    return CORE_CLASS_MAP.get(label, "cant_tell")


def _relaxed_ok(frame: dict[str, Any]) -> bool:
    """Looser frame filter matching scripts/label_hand_bursts.py."""
    return frame.get("black_frac", 0.0) <= 0.10 and frame["crop_px"] >= 20 and frame["wr_up"] >= 0.25


def _relaxed_bursts(frames: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    for arm in ("left", "right"):
        fr = sorted((f for f in frames if f["arm"] == arm and _relaxed_ok(f)), key=lambda f: f["t"])
        cur: list[dict[str, Any]] = []
        for f in fr:
            if cur and f["t"] - cur[-1]["t"] > 0.40:
                out.append(cur)
                cur = []
            cur.append(f)
        if cur:
            out.append(cur)
    return [b for b in out if len(b) >= 3]


def build_bursts(crops_root: Path, seed: int = 7) -> list[dict[str, Any]]:
    """Build deterministic bursts from crops_meta.jsonl and order by priority.json."""
    meta_path = crops_root / "crops_meta.jsonl"
    if not meta_path.is_file():
        return []
    meta = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    crops = [m for m in meta if m.get("kind", "crop") == "crop"]
    by_win: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    for m in crops:
        by_win[(m["match_id"], m.get("win_idx", m.get("hud_t")))].append(m)

    bursts: list[dict[str, Any]] = []
    for (mid, wkey), fr in by_win.items():
        for b in _relaxed_bursts(fr):
            sharp_frames = sorted(b, key=lambda f: -f["sharp"])[:8]
            bid = f"{mid}@{wkey}@{b[0]['arm']}@{b[0]['t']:.2f}"
            bursts.append(
                {
                    "burst_id": bid,
                    "sample_id": sample_id(bid),
                    "match_id": mid,
                    "venue": b[0].get("event_id") or mid,
                    "arm": b[0]["arm"],
                    "win_type": b[0]["win_type"],
                    "hud_value": b[0].get("win_value"),
                    "rel_t_mean": (
                        round(sum(f["rel_t"] for f in b) / len(b), 2)
                        if b[0].get("rel_t") is not None
                        else None
                    ),
                    "t0": b[0]["t"],
                    "t1": b[-1]["t"],
                    "frames": [f"{mid}/{f['file']}" for f in sharp_frames],
                    "n_frames": len(b),
                }
            )

    rng = random.Random(seed)
    by_venue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in bursts:
        by_venue[b["venue"]].append(b)
    for venue_bursts in by_venue.values():
        rng.shuffle(venue_bursts)

    ordered: list[dict[str, Any]] = []
    while any(by_venue.values()):
        for venue in sorted(by_venue):
            if by_venue[venue]:
                ordered.append(by_venue[venue].pop())

    priority_path = crops_root / "priority.json"
    if priority_path.is_file():
        try:
            prio_list = json.loads(priority_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            prio_list = []
        if isinstance(prio_list, list) and prio_list:
            rank_map = {str(bid): idx for idx, bid in enumerate(prio_list)}
            ordered.sort(key=lambda b: rank_map.get(b["burst_id"], len(rank_map)))

    gifs_dir = crops_root / "gifs"
    for idx, b in enumerate(ordered, start=1):
        gif_name = f"{safe_burst_filename(b['burst_id'])}.gif"
        b["priority_rank"] = idx
        b["gif_name"] = gif_name
        b["has_gif"] = (gifs_dir / gif_name).is_file()
    return ordered


def compute_cohens_kappa(seq_a: list[str], seq_b: list[str]) -> float | None:
    """Compute unweighted Cohen's kappa for two equal-length label sequences."""
    n = len(seq_a)
    if n == 0 or n != len(seq_b):
        return None
    observed = sum(1 for a, b in zip(seq_a, seq_b, strict=True) if a == b) / n
    counts_a = Counter(seq_a)
    counts_b = Counter(seq_b)
    categories = set(counts_a) | set(counts_b)
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    denom = 1.0 - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else 0.0
    return round((observed - expected) / denom, 4)


def compute_agreement(
    records_by_user: dict[str, list[dict[str, Any]]],
    bursts: list[dict[str, Any]],
    allowlist: list[str] | tuple[str, ...] | set[str] = (),
) -> dict[str, Any]:
    """Compute live multi-annotator agreement, Cohen's kappa, and disagreement review rows."""
    by_burst = {b["burst_id"]: b for b in bursts}
    total_bursts = len(bursts)

    annotator_emails = sorted(
        {e.strip().lower() for e in allowlist if e.strip()}
        | {e.strip().lower() for e in records_by_user if e.strip()}
    )

    # Latest non-skip record per (annotator, burst_id), plus skip counts
    votes_by_burst: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    annotator_summaries: list[dict[str, Any]] = []

    for email in annotator_emails:
        raw_rows = records_by_user.get(email, [])
        latest_all: dict[str, dict[str, Any]] = {}
        for row in raw_rows:
            bid = str(row.get("burst_id") or "")
            if bid in by_burst:
                latest_all[bid] = row

        non_skip = {bid: r for bid, r in latest_all.items() if r.get("label") != "skip"}
        skipped_count = len(latest_all) - len(non_skip)
        for bid, rec in non_skip.items():
            votes_by_burst[bid][email] = rec

        label_counts = Counter(str(r.get("label") or "") for r in non_skip.values())
        last_at = max((str(r.get("labeled_at") or "") for r in latest_all.values()), default="")
        annotator_summaries.append(
            {
                "email": email,
                "done": len(non_skip),
                "skipped": skipped_count,
                "total": total_bursts,
                "pct": round(100.0 * len(non_skip) / total_bursts, 1) if total_bursts else 0.0,
                "label_counts": dict(label_counts),
                "last_labeled_at": last_at,
            }
        )

    overlapping_bids = [
        b["burst_id"] for b in bursts if len(votes_by_burst.get(b["burst_id"], {})) >= 2
    ]
    n_overlap = len(overlapping_bids)

    exact_agree = 0
    core_agree = 0
    hand_agree = 0
    known_hand_total = 0
    known_hand_agree = 0
    disagreements: list[dict[str, Any]] = []
    overlapping_rows: list[dict[str, Any]] = []

    for bid in overlapping_bids:
        b = by_burst[bid]
        votes = votes_by_burst[bid]
        labels = [str(v.get("label") or "") for v in votes.values()]
        cores = [to_core_ibjjf_class(lbl) for lbl in labels]
        hands = [str(v.get("hand") or "unknown") for v in votes.values()]

        is_exact = len(set(labels)) == 1
        is_core = len(set(cores)) == 1
        is_hand = len(set(hands)) == 1

        if is_exact:
            exact_agree += 1
        if is_core:
            core_agree += 1
        if is_hand:
            hand_agree += 1

        if all(h in ("armband", "no_armband", "both") for h in hands):
            known_hand_total += 1
            if is_hand:
                known_hand_agree += 1

        row_payload = {
            "sample_id": b["sample_id"],
            "burst_id": bid,
            "match_id": b.get("match_id", ""),
            "priority_rank": b.get("priority_rank", 0),
            "venue": b.get("venue", ""),
            "arm": b.get("arm", ""),
            "t0": b.get("t0"),
            "t1": b.get("t1"),
            "match_context_url": f"/match-context?burst_id={quote(bid, safe='')}",
            "has_gif": bool(b.get("has_gif")),
            "gif_url": f"/media/gif/{b['gif_name']}" if b.get("has_gif") else "",
            "exact_agree": is_exact,
            "core_agree": is_core,
            "hand_agree": is_hand,
            "votes": {
                em: {
                    "label": str(rec.get("label") or ""),
                    "core_class": to_core_ibjjf_class(str(rec.get("label") or "")),
                    "hand": str(rec.get("hand") or "unknown"),
                    "comment": str(rec.get("comment") or ""),
                    "labeled_at": str(rec.get("labeled_at") or ""),
                }
                for em, rec in sorted(votes.items())
            },
        }
        overlapping_rows.append(row_payload)
        if not is_exact or not is_hand:
            disagreements.append(row_payload)

    # Pairwise stats (covers 2 annotators cleanly and generalizes to 3+)
    active_annotators = [s["email"] for s in annotator_summaries if s["done"] > 0]
    pairwise: list[dict[str, Any]] = []
    for em_a, em_b in combinations(active_annotators, 2):
        shared_bids = [
            bid
            for bid in overlapping_bids
            if em_a in votes_by_burst[bid] and em_b in votes_by_burst[bid]
        ]
        n_pair = len(shared_bids)
        if n_pair == 0:
            continue
        lbl_a = [str(votes_by_burst[bid][em_a].get("label") or "") for bid in shared_bids]
        lbl_b = [str(votes_by_burst[bid][em_b].get("label") or "") for bid in shared_bids]
        core_a = [to_core_ibjjf_class(x) for x in lbl_a]
        core_b = [to_core_ibjjf_class(x) for x in lbl_b]
        hand_a = [str(votes_by_burst[bid][em_a].get("hand") or "unknown") for bid in shared_bids]
        hand_b = [str(votes_by_burst[bid][em_b].get("hand") or "unknown") for bid in shared_bids]

        p_exact = sum(1 for a, b in zip(lbl_a, lbl_b, strict=True) if a == b)
        p_core = sum(1 for a, b in zip(core_a, core_b, strict=True) if a == b)
        p_hand = sum(1 for a, b in zip(hand_a, hand_b, strict=True) if a == b)

        pairwise.append(
            {
                "annotator_a": em_a,
                "annotator_b": em_b,
                "n_overlap": n_pair,
                "exact_agreement_pct": round(100.0 * p_exact / n_pair, 1),
                "core_agreement_pct": round(100.0 * p_core / n_pair, 1),
                "hand_agreement_pct": round(100.0 * p_hand / n_pair, 1),
                "cohens_kappa": compute_cohens_kappa(lbl_a, lbl_b),
                "core_cohens_kappa": compute_cohens_kappa(core_a, core_b),
                "hand_cohens_kappa": compute_cohens_kappa(hand_a, hand_b),
            }
        )

    headline_kappa = pairwise[0]["cohens_kappa"] if len(pairwise) == 1 else (
        round(sum(p["cohens_kappa"] for p in pairwise if p["cohens_kappa"] is not None) / len(pairwise), 4)
        if pairwise and all(p["cohens_kappa"] is not None for p in pairwise)
        else None
    )
    headline_core_kappa = pairwise[0]["core_cohens_kappa"] if len(pairwise) == 1 else (
        round(
            sum(p["core_cohens_kappa"] for p in pairwise if p["core_cohens_kappa"] is not None)
            / len(pairwise),
            4,
        )
        if pairwise and all(p["core_cohens_kappa"] is not None for p in pairwise)
        else None
    )
    headline_hand_kappa = pairwise[0]["hand_cohens_kappa"] if len(pairwise) == 1 else (
        round(
            sum(p["hand_cohens_kappa"] for p in pairwise if p["hand_cohens_kappa"] is not None)
            / len(pairwise),
            4,
        )
        if pairwise and all(p["hand_cohens_kappa"] is not None for p in pairwise)
        else None
    )

    label_disagreements = [d for d in disagreements if not d["exact_agree"]]
    core_disagreements = [d for d in disagreements if not d["core_agree"]]

    return {
        "n_total": total_bursts,
        "annotators": annotator_summaries,
        "n_overlap": n_overlap,
        "exact_agree_count": exact_agree,
        "exact_agreement_pct": round(100.0 * exact_agree / n_overlap, 1) if n_overlap else None,
        "core_agree_count": core_agree,
        "core_agreement_pct": round(100.0 * core_agree / n_overlap, 1) if n_overlap else None,
        "hand_agree_count": hand_agree,
        "hand_agreement_pct": round(100.0 * hand_agree / n_overlap, 1) if n_overlap else None,
        "known_hand_overlap": known_hand_total,
        "known_hand_agreement_pct": (
            round(100.0 * known_hand_agree / known_hand_total, 1) if known_hand_total else None
        ),
        "cohens_kappa": headline_kappa,
        "core_cohens_kappa": headline_core_kappa,
        "hand_cohens_kappa": headline_hand_kappa,
        "pairwise": pairwise,
        "n_label_disagreements": len(label_disagreements),
        "n_core_disagreements": len(core_disagreements),
        "disagreements": disagreements,
        "overlapping": overlapping_rows,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def parse_jsonl_records(raw_text: str) -> list[dict[str, Any]]:
    """Parse newline-delimited JSON records, skipping blank or malformed trailing lines."""
    rows: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("burst_id"):
            rows.append(item)
    return rows


def serialize_jsonl_records(records: list[dict[str, Any]]) -> bytes:
    """Serialize label records to deterministic UTF-8 JSONL bytes."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")


class LabelStore(Protocol):
    """Durable per-annotator JSONL persistence backend."""

    def list_annotators(self) -> list[str]: ...

    def load_user_records(self, email: str) -> list[dict[str, Any]]: ...

    def save_user_records(self, email: str, records: list[dict[str, Any]]) -> None: ...


class LocalDirLabelStore:
    """Atomic local filesystem JSONL store for local development and tests."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, email: str) -> Path:
        return self.state_dir / f"{sanitize_email_filename(email)}.jsonl"

    def list_annotators(self) -> list[str]:
        if not self.state_dir.is_dir():
            return []
        return sorted(p.stem for p in self.state_dir.glob("*.jsonl") if p.is_file())

    def load_user_records(self, email: str) -> list[dict[str, Any]]:
        path = self._path(email)
        if not path.is_file():
            return []
        return parse_jsonl_records(path.read_text(encoding="utf-8"))

    def save_user_records(self, email: str, records: list[dict[str, Any]]) -> None:
        path = self._path(email)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{time.time_ns()}.tmp")
        tmp.write_bytes(serialize_jsonl_records(records))
        os.replace(tmp, path)


def _get_gcs_bearer_token() -> str:
    """Obtain and cache a Google ADC bearer token for GCS JSON API calls."""
    import google.auth
    import google.auth.transport.requests as g_requests

    creds = _GCS_CRED_CACHE.get("creds")
    if creds is None:
        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/devstorage.read_write"]
        )
        _GCS_CRED_CACHE["creds"] = creds
    if not getattr(creds, "valid", False) or getattr(creds, "expired", False) or not creds.token:
        creds.refresh(g_requests.Request())
    if not creds.token:
        raise RuntimeError("Failed to obtain Google ADC access token for GCS.")
    return str(creds.token)


class GcsLabelStore:
    """Durable GCS JSONL store using Google Cloud Storage JSON API and atomic object writes."""

    def __init__(
        self,
        bucket: str,
        prefix: str = DEFAULT_GCS_PREFIX,
        timeout_sec: float = 20.0,
        token_provider: Callable[[], str] | None = None,
    ) -> None:
        self.bucket = bucket.strip()
        self.prefix = prefix.strip().strip("/")
        self.timeout_sec = timeout_sec
        self._token_provider = token_provider or _get_gcs_bearer_token
        self._client = httpx.Client(timeout=timeout_sec)

    def object_name(self, email: str) -> str:
        safe = sanitize_email_filename(email)
        return f"{self.prefix}/{safe}.jsonl" if self.prefix else f"{safe}.jsonl"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token_provider()}"}

    def list_annotators(self) -> list[str]:
        list_prefix = f"{self.prefix}/" if self.prefix else ""
        emails: set[str] = set()
        page_token: str | None = None
        while True:
            params: dict[str, str] = {"prefix": list_prefix}
            if page_token:
                params["pageToken"] = page_token
            url = f"https://storage.googleapis.com/storage/v1/b/{quote(self.bucket, safe='')}/o"
            resp = self._client.get(url, headers=self._headers(), params=params)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"GCS list failed ({resp.status_code}): {resp.text[:240]}"
                )
            payload = resp.json()
            for item in payload.get("items") or []:
                name = str(item.get("name") or "")
                if not name.endswith(".jsonl"):
                    continue
                leaf = name.removeprefix(list_prefix)
                if "/" not in leaf and leaf.endswith(".jsonl"):
                    emails.add(leaf[: -len(".jsonl")].strip().lower())
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return sorted(emails)

    def load_user_records(self, email: str) -> list[dict[str, Any]]:
        obj = self.object_name(email)
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{quote(self.bucket, safe='')}/o/"
            f"{quote(obj, safe='')}?alt=media"
        )
        resp = self._client.get(url, headers=self._headers())
        if resp.status_code == 404:
            return []
        if resp.status_code != 200:
            raise RuntimeError(f"GCS read failed for {obj} ({resp.status_code}): {resp.text[:240]}")
        return parse_jsonl_records(resp.text)

    def save_user_records(self, email: str, records: list[dict[str, Any]]) -> None:
        obj = self.object_name(email)
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{quote(self.bucket, safe='')}/o"
            f"?uploadType=media&name={quote(obj, safe='')}"
        )
        resp = self._client.post(
            url,
            content=serialize_jsonl_records(records),
            headers={**self._headers(), "Content-Type": "application/x-ndjson"},
        )
        if resp.status_code not in (200, 201):
            raise RuntimeError(
                f"GCS write failed for {obj} ({resp.status_code}): {resp.text[:240]}"
            )


@dataclass(frozen=True)
class LabelerSettings:
    env: str
    google_client_id: str
    allowlist_emails: tuple[str, ...]
    local_dev_email: str
    assets_dir: Path
    gcs_bucket: str
    gcs_prefix: str
    local_state_dir: Path | None
    app_name: str = "RollMetrics Hand-Burst Labeler"

    @property
    def allow_local_bypass(self) -> bool:
        return self.env == "local" and bool(self.local_dev_email.strip())

    @classmethod
    def from_env(cls) -> LabelerSettings:
        env = os.getenv("LABELER_ENV", "cloud").strip().lower() or "cloud"
        google_client_id = os.getenv("LABELER_GOOGLE_CLIENT_ID", DEFAULT_GOOGLE_CLIENT_ID).strip()
        raw_allow = os.getenv("LABELER_ALLOWLIST_EMAILS", DEFAULT_ALLOWLIST)
        allowlist = tuple(
            sorted({e.strip().lower() for e in raw_allow.split(",") if e.strip()})
        )
        local_dev_email = os.getenv("LABELER_LOCAL_DEV_EMAIL", "").strip().lower()
        default_assets = (
            Path("/app/assets")
            if Path("/app/assets").is_dir()
            else Path("data/runtime/hand_crops/train_v1_active_queue")
        )
        assets_dir = Path(os.getenv("LABELER_ASSETS_DIR", str(default_assets)))
        gcs_bucket = os.getenv("LABELER_GCS_BUCKET", DEFAULT_GCS_BUCKET).strip()
        gcs_prefix = os.getenv("LABELER_GCS_PREFIX", DEFAULT_GCS_PREFIX).strip().strip("/")
        raw_local_state = os.getenv("LABELER_LOCAL_STATE_DIR", "").strip()
        local_state_dir = Path(raw_local_state) if raw_local_state else None
        return cls(
            env=env,
            google_client_id=google_client_id,
            allowlist_emails=allowlist,
            local_dev_email=local_dev_email,
            assets_dir=assets_dir,
            gcs_bucket=gcs_bucket,
            gcs_prefix=gcs_prefix,
            local_state_dir=local_state_dir,
        )


class LabelSubmitRequest(BaseModel):
    burst_id: str = Field(..., min_length=1, max_length=256)
    label: str = Field(..., min_length=1, max_length=64)
    hand: str = Field(default="unknown", max_length=32)
    comment: str = Field(default="", max_length=500)


class LabelerState:
    """In-memory burst index and per-user lock-protected durable label state."""

    def __init__(self, settings: LabelerSettings, store: LabelStore) -> None:
        self.settings = settings
        self.store = store
        self.bursts: list[dict[str, Any]] = build_bursts(settings.assets_dir)
        self.by_id: dict[str, dict[str, Any]] = {b["burst_id"]: b for b in self.bursts}
        self.match_context: dict[str, dict[str, Any]] = load_match_context(settings.assets_dir)
        self._gcs_size_cache: dict[str, int] = {}
        self.records_by_user: dict[str, list[dict[str, Any]]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._hydrated = False

    def user_lock(self, email: str) -> asyncio.Lock:
        key = email.strip().lower()
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    def hydrate_from_store(self) -> None:
        """Load all persisted annotator JSONL files into memory."""
        known_emails = set(self.settings.allowlist_emails)
        try:
            known_emails.update(self.store.list_annotators())
        except Exception:
            if self.settings.env == "cloud":
                raise
        loaded: dict[str, list[dict[str, Any]]] = {}
        for email in sorted(known_emails):
            clean = email.strip().lower()
            if not clean:
                continue
            loaded[clean] = self.store.load_user_records(clean)
        self.records_by_user = loaded
        self._hydrated = True

    def ensure_hydrated(self) -> None:
        if not self._hydrated:
            self.hydrate_from_store()

    def get_user_records(self, email: str) -> list[dict[str, Any]]:
        self.ensure_hydrated()
        return self.records_by_user.setdefault(email.strip().lower(), [])

    def get_user_done_map(self, email: str) -> dict[str, dict[str, Any]]:
        return {
            str(r["burst_id"]): r
            for r in self.get_user_records(email)
            if r.get("burst_id") in self.by_id
        }

    def public_burst_payload(
        self,
        burst: dict[str, Any],
        *,
        n_done: int,
        review: bool = False,
        existing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Serialize a burst for blind labeling without exposing HUD or other annotators."""
        mid = str(burst.get("match_id") or "")
        ctx = self.match_context.get(mid)
        payload: dict[str, Any] = {
            "done": False,
            "review": review,
            "burst_id": burst["burst_id"],
            "sample_id": burst["sample_id"],
            "match_id": mid,
            "priority_rank": burst["priority_rank"],
            "venue": burst["venue"],
            "arm": burst["arm"],
            "t0": burst.get("t0"),
            "t1": burst.get("t1"),
            "n_frames": burst["n_frames"],
            "n_done": n_done,
            "n_total": len(self.bursts),
            "has_gif": bool(burst["has_gif"]),
            "gif_url": f"/media/gif/{burst['gif_name']}" if burst["has_gif"] else "",
            "frame_urls": [f"/media/frame/{f}" for f in burst["frames"]],
            "has_match_context": ctx is not None,
            "match_context_url": f"/match-context?burst_id={quote(burst['burst_id'], safe='')}" if ctx else "",
        }
        if existing is not None:
            payload["label"] = existing.get("label")
            payload["hand"] = existing.get("hand", "unknown")
            payload["comment"] = existing.get("comment", "")
        return payload

    async def save_label(
        self,
        email: str,
        burst_id: str,
        label: str,
        hand: str,
        comment: str,
    ) -> dict[str, Any]:
        clean_email = email.strip().lower()
        burst = self.by_id.get(burst_id)
        if burst is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown burst_id.")
        if label not in VALID_LABELS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported label {label!r}.",
            )
        clean_hand = hand if hand in HANDS else "unknown"
        clean_comment = str(comment or "").strip()[:500]

        rec: dict[str, Any] = {
            "sample_id": burst["sample_id"],
            "burst_id": burst["burst_id"],
            "match_id": burst["match_id"],
            "venue": burst["venue"],
            "arm": burst["arm"],
            "win_type": burst["win_type"],
            "hud_value": burst["hud_value"],
            "rel_t_mean": burst["rel_t_mean"],
            "t0": burst["t0"],
            "t1": burst["t1"],
            "n_frames": burst["n_frames"],
            "priority_rank": burst["priority_rank"],
            "label": label,
            "hand": clean_hand,
            "comment": clean_comment,
            "annotator": clean_email,
            "frames": list(burst["frames"]),
            "crops_root": str(self.settings.assets_dir),
            "labeled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        async with self.user_lock(clean_email):
            current = list(self.get_user_records(clean_email))
            replaced = False
            for idx, existing in enumerate(current):
                if existing.get("burst_id") == burst_id:
                    current[idx] = rec
                    replaced = True
                    break
            if not replaced:
                current.append(rec)
            try:
                await asyncio.to_thread(self.store.save_user_records, clean_email, current)
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Failed to persist label to storage: {exc}",
                ) from exc
            self.records_by_user[clean_email] = current

        done_count = len(self.get_user_done_map(clean_email))
        return {
            "ok": True,
            "sample_id": burst["sample_id"],
            "burst_id": burst_id,
            "label": label,
            "hand": clean_hand,
            "comment": clean_comment,
            "replaced": replaced,
            "n_done": done_count,
            "n_total": len(self.bursts),
        }

    async def undo_last(self, email: str) -> dict[str, Any]:
        clean_email = email.strip().lower()
        async with self.user_lock(clean_email):
            current = list(self.get_user_records(clean_email))
            if not current:
                return {
                    "ok": True,
                    "undone_burst_id": None,
                    "undone_sample_id": None,
                    "n_done": 0,
                    "n_total": len(self.bursts),
                }
            removed = current.pop()
            try:
                await asyncio.to_thread(self.store.save_user_records, clean_email, current)
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Failed to persist undo to storage: {exc}",
                ) from exc
            self.records_by_user[clean_email] = current

        done_count = len(self.get_user_done_map(clean_email))
        return {
            "ok": True,
            "undone_burst_id": removed.get("burst_id"),
            "undone_sample_id": removed.get("sample_id"),
            "n_done": done_count,
            "n_total": len(self.bursts),
        }


def extract_token_from_request(request: Request) -> str:
    """Extract a Google ID token from Authorization Bearer header or ?token= query param."""
    auth_header = request.headers.get("authorization")
    if auth_header:
        parts = auth_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    query_token = request.query_params.get("token")
    if query_token and query_token.strip():
        return query_token.strip()
    return ""


def verify_google_id_token_claims(
    token: str,
    settings: LabelerSettings,
    verifier: Callable[[str, Any, str | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify Google OAuth2 ID token signature, email_verified flag, and strict allowlist."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Google ID token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    verify_fn = verifier or google_id_token.verify_oauth2_token
    audience = settings.google_client_id.strip() or None
    try:
        claims = verify_fn(token, google_requests.Request(), audience)
    except (ValueError, GoogleAuthError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired Google ID token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not isinstance(claims, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed Google ID token claims.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if claims.get("email_verified") is not True:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google account email is not verified.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    email = str(claims.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google ID token missing email claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if email not in settings.allowlist_emails:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account '{email}' is not authorized to access this labeler.",
        )

    return {
        "email": email,
        "name": str(claims.get("name") or email.split("@")[0]),
        "picture": str(claims.get("picture") or ""),
        "auth_mode": "google_id_token",
    }


def _require_user_dep(request: Request) -> dict[str, Any]:
    """FastAPI dependency enforcing verified Google ID token + allowlist (or local dev bypass)."""
    cfg: LabelerSettings = request.app.state.labeler_settings
    verifier = getattr(request.app.state, "token_verifier", None)
    token = extract_token_from_request(request)
    if not token and cfg.allow_local_bypass:
        dev_email = cfg.local_dev_email.strip().lower()
        return {
            "email": dev_email,
            "name": dev_email.split("@")[0],
            "picture": "",
            "auth_mode": "local_dev_bypass",
        }
    return verify_google_id_token_claims(token, cfg, verifier=verifier)


CurrentUser = Annotated[dict[str, Any], Depends(_require_user_dep)]


def _default_store_for_settings(settings: LabelerSettings) -> LabelStore:
    if settings.local_state_dir is not None:
        return LocalDirLabelStore(settings.local_state_dir)
    if settings.env == "local" and not settings.gcs_bucket:
        return LocalDirLabelStore(Path("/tmp/rollmetrics_labeler_local_state"))
    return GcsLabelStore(bucket=settings.gcs_bucket, prefix=settings.gcs_prefix)


def create_app(
    settings: LabelerSettings | None = None,
    store: LabelStore | None = None,
    token_verifier: Callable[[str, Any, str | None], dict[str, Any]] | None = None,
) -> FastAPI:
    """Create the standalone RollMetrics Cloud Run Hand-Burst Labeler FastAPI app."""
    cfg = settings or LabelerSettings.from_env()
    resolved_store = store or _default_store_for_settings(cfg)
    state = LabelerState(cfg, resolved_store)
    page_path = Path(__file__).resolve().parent / "index.html"
    context_page_path = Path(__file__).resolve().parent / "match_context.html"

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(state.hydrate_from_store)
        yield

    app = FastAPI(title=cfg.app_name, lifespan=lifespan)
    app.state.labeler_settings = cfg
    app.state.labeler_state = state
    app.state.token_verifier = token_verifier

    @app.get("/healthz")
    @app.get("/api/health")
    def healthz() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "rollmetrics-labeler",
            "env": cfg.env,
            "n_bursts": len(state.bursts),
            "gcs_bucket": cfg.gcs_bucket if isinstance(resolved_store, GcsLabelStore) else "",
        }

    @app.get("/api/auth/config")
    def auth_config() -> dict[str, Any]:
        return {
            "google_client_id": cfg.google_client_id,
            "app_name": cfg.app_name,
            "local_dev_bypass": cfg.allow_local_bypass,
        }

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> Response:
        if not page_path.is_file():
            raise HTTPException(status_code=500, detail="index.html not found.")
        return HTMLResponse(
            content=page_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/me")
    def get_me(user: CurrentUser) -> dict[str, Any]:
        done_map = state.get_user_done_map(user["email"])
        non_skip = sum(1 for r in done_map.values() if r.get("label") != "skip")
        return {
            "email": user["email"],
            "name": user["name"],
            "picture": user["picture"],
            "auth_mode": user["auth_mode"],
            "n_done": len(done_map),
            "n_labeled": non_skip,
            "n_total": len(state.bursts),
        }

    @app.get("/api/bursts")
    def list_bursts(user: CurrentUser) -> dict[str, Any]:
        done_map = state.get_user_done_map(user["email"])
        items = []
        for b in state.bursts:
            existing = done_map.get(b["burst_id"])
            items.append(
                {
                    "burst_id": b["burst_id"],
                    "sample_id": b["sample_id"],
                    "priority_rank": b["priority_rank"],
                    "venue": b["venue"],
                    "arm": b["arm"],
                    "n_frames": b["n_frames"],
                    "has_gif": bool(b["has_gif"]),
                    "gif_url": f"/media/gif/{b['gif_name']}" if b["has_gif"] else "",
                    "labeled": existing is not None,
                    "label": existing.get("label") if existing else None,
                    "hand": existing.get("hand") if existing else None,
                }
            )
        return {
            "n_total": len(state.bursts),
            "n_done": len(done_map),
            "bursts": items,
        }

    @app.get("/api/next")
    def get_next_burst(
        user: CurrentUser,
        burst_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        done_map = state.get_user_done_map(user["email"])
        if burst_id:
            target = state.by_id.get(burst_id)
            if target is None:
                raise HTTPException(status_code=404, detail="Unknown burst_id.")
            existing = done_map.get(burst_id)
            return state.public_burst_payload(
                target,
                n_done=len(done_map),
                review=existing is not None,
                existing=existing,
            )

        for b in state.bursts:
            if b["burst_id"] not in done_map:
                return state.public_burst_payload(b, n_done=len(done_map), review=False)

        return {
            "done": True,
            "n_done": len(done_map),
            "n_total": len(state.bursts),
        }

    @app.get("/api/back")
    def get_previous_burst(
        user: CurrentUser,
        k: int = Query(default=1, ge=1),
    ) -> dict[str, Any]:
        labeled = [r for r in state.get_user_records(user["email"]) if r.get("burst_id") in state.by_id]
        if k > len(labeled):
            return {"none": True}
        rec = labeled[-k]
        burst = state.by_id[rec["burst_id"]]
        return state.public_burst_payload(
            burst,
            n_done=max(0, len(labeled) - k),
            review=True,
            existing=rec,
        )

    @app.post("/api/label")
    async def submit_label(
        body: LabelSubmitRequest,
        user: CurrentUser,
    ) -> dict[str, Any]:
        return await state.save_label(
            email=user["email"],
            burst_id=body.burst_id,
            label=body.label,
            hand=body.hand,
            comment=body.comment,
        )

    @app.post("/api/undo")
    async def undo_label(user: CurrentUser) -> dict[str, Any]:
        return await state.undo_last(user["email"])

    @app.get("/api/agreement")
    async def get_agreement(
        _user: CurrentUser,
        refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        if refresh:
            await asyncio.to_thread(state.hydrate_from_store)
        else:
            state.ensure_hydrated()
        return compute_agreement(
            records_by_user=state.records_by_user,
            bursts=state.bursts,
            allowlist=cfg.allowlist_emails,
        )

    @app.get("/match-context", response_class=HTMLResponse)
    def match_context_page() -> Response:
        if not context_page_path.is_file():
            raise HTTPException(status_code=500, detail="match_context.html not found.")
        return HTMLResponse(
            content=context_page_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/match-context")
    def get_match_context(
        _user: CurrentUser,
        burst_id: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        burst = state.by_id.get(burst_id)
        if burst is None:
            raise HTTPException(status_code=404, detail="Unknown burst_id.")
        mid = str(burst.get("match_id") or "")
        ctx = state.match_context.get(mid)
        if ctx is None:
            raise HTTPException(status_code=404, detail="Match context video not configured for this burst.")
        t0 = float(burst.get("t0") or 0.0)
        t1 = float(burst.get("t1") or t0)
        lead_in_sec = round(max(0.0, t0 - 5.0), 2)
        return {
            "sample_id": burst["sample_id"],
            "burst_id": burst["burst_id"],
            "match_id": mid,
            "priority_rank": burst["priority_rank"],
            "venue": burst["venue"],
            "tournament_name": str(ctx.get("tournament_name") or burst["venue"]),
            "age_group": str(ctx.get("age_group") or ""),
            "belt": str(ctx.get("belt") or ""),
            "uniform": str(ctx.get("uniform") or ""),
            "arm": burst["arm"],
            "t0": round(t0, 2),
            "t1": round(t1, 2),
            "lead_in_sec": lead_in_sec,
            "duration_sec": float(ctx.get("duration_sec") or 0.0),
            "video_url": f"/media/match-video/{quote(mid, safe='')}",
            "youtube_url": build_youtube_context_url(ctx, lead_in_sec),
            "gif_url": f"/media/gif/{burst['gif_name']}" if burst.get("has_gif") else "",
        }

    @app.api_route("/media/match-video/{match_id}", methods=["GET", "HEAD"])
    async def stream_match_video(
        match_id: str,
        request: Request,
        _user: CurrentUser,
    ) -> Response:
        if not _SAFE_MATCH_ID_RE.match(match_id):
            raise HTTPException(status_code=404, detail="Match video not found.")
        ctx = state.match_context.get(match_id)
        if ctx is None:
            raise HTTPException(status_code=404, detail="Match video not found.")

        local_path_raw = str(ctx.get("local_masked_path") or "").strip()
        if local_path_raw:
            local_path = Path(local_path_raw)
            if not local_path.is_file():
                raise HTTPException(status_code=404, detail="Local match video not found.")
            total_size = local_path.stat().st_size
            start, end = parse_bounded_byte_range(request.headers.get("range"), total_size)
            length = end - start + 1
            headers = {
                "Content-Range": f"bytes {start}-{end}/{total_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
                "Cache-Control": "private, max-age=3600",
            }
            if request.method == "HEAD":
                return Response(status_code=206, media_type="video/mp4", headers=headers)

            def _iter_local() -> Any:
                with local_path.open("rb") as fh:
                    fh.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = fh.read(min(262144, rem))
                        if not chunk:
                            break
                        rem -= len(chunk)
                        yield chunk

            return StreamingResponse(_iter_local(), status_code=206, media_type="video/mp4", headers=headers)

        parsed = parse_gcs_uri(str(ctx.get("gcs_masked_uri") or ""))
        if parsed is None:
            raise HTTPException(status_code=404, detail="Masked match video URI missing.")
        bucket, obj = parsed
        token = await asyncio.to_thread(_get_gcs_bearer_token)
        auth_headers = {"Authorization": f"Bearer {token}"}
        cache_key = f"{bucket}/{obj}"
        total_size = state._gcs_size_cache.get(cache_key, 0)
        if total_size <= 0:
            meta_url = (
                f"https://storage.googleapis.com/storage/v1/b/{quote(bucket, safe='')}/o/"
                f"{quote(obj, safe='')}?fields=size"
            )
            async with httpx.AsyncClient(timeout=20.0) as client:
                meta_resp = await client.get(meta_url, headers=auth_headers)
            if meta_resp.status_code == 404:
                raise HTTPException(status_code=404, detail="Masked video missing in GCS.")
            if meta_resp.status_code != 200:
                raise HTTPException(status_code=502, detail=f"GCS metadata error ({meta_resp.status_code}).")
            total_size = int(meta_resp.json().get("size") or 0)
            if total_size <= 0:
                raise HTTPException(status_code=404, detail="Empty masked video in GCS.")
            state._gcs_size_cache[cache_key] = total_size

        start, end = parse_bounded_byte_range(request.headers.get("range"), total_size)
        length = end - start + 1
        out_headers = {
            "Content-Range": f"bytes {start}-{end}/{total_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
            "Cache-Control": "private, max-age=3600",
        }
        if request.method == "HEAD":
            return Response(status_code=206, media_type="video/mp4", headers=out_headers)

        media_url = (
            f"https://storage.googleapis.com/storage/v1/b/{quote(bucket, safe='')}/o/"
            f"{quote(obj, safe='')}?alt=media"
        )
        gcs_headers = {**auth_headers, "Range": f"bytes={start}-{end}"}

        async def _iter_gcs() -> AsyncIterator[bytes]:
            async with (
                httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0)) as client,
                client.stream("GET", media_url, headers=gcs_headers) as upstream,
            ):
                if upstream.status_code not in (200, 206):
                    raise HTTPException(status_code=502, detail=f"GCS stream failed ({upstream.status_code}).")
                async for chunk in upstream.aiter_bytes(chunk_size=262144):
                    if chunk:
                        yield chunk

        return StreamingResponse(_iter_gcs(), status_code=206, media_type="video/mp4", headers=out_headers)

    @app.get("/media/gif/{gif_name}")
    def serve_gif(
        gif_name: str,
        _user: CurrentUser,
    ) -> FileResponse:
        if not _SAFE_GIF_NAME_RE.match(gif_name):
            raise HTTPException(status_code=404, detail="GIF not found.")
        base = (cfg.assets_dir / "gifs").resolve()
        target = (base / gif_name).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            raise HTTPException(status_code=404, detail="GIF not found.")
        return FileResponse(
            target,
            media_type="image/gif",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get("/media/frame/{frame_path:path}")
    def serve_frame(
        frame_path: str,
        _user: CurrentUser,
    ) -> FileResponse:
        base = (cfg.assets_dir / "raw").resolve()
        target = (base / frame_path).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            raise HTTPException(status_code=404, detail="Frame not found.")
        return FileResponse(
            target,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    return app


app = create_app()
