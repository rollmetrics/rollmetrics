#!/usr/bin/env python3
"""Local burst-level labeling page for referee hand signals (pure CV training labels, $0.00).

Shows one stable raised-hand burst at a time (up to 8 frames, sharpest first) WITHOUT the HUD
label, so labels are independent of scoreboard timing. Keyboard:
  2 / 3 / 4  = finger count (IBJJF points)       f = closed fist (penalty)
  o = open palm / advantage / wave               n = not a signal (hair, pointing, other)
  x = can't tell (blur, wrong crop, occluded)    Backspace = undo last   s = skip

Usage:
  .venv/bin/python scripts/label_hand_bursts.py --crops data/runtime/hand_crops/hand_harvest_v2 \
      [--out knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl] [--port 8091]
Then open http://127.0.0.1:8091
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

KEYS = {"2": "two", "3": "three", "4": "four", "u": "points_unclear", "v": "advantage", "p": "penalty", "e": "deduction",
        "q": "dq", "g": "procedural", "d": "cancel_score",
        "w": "winner_raise", "n": "not_signal", "x": "cant_tell", "h": "hand_not_visible", "r": "ref_not_tracked",
        "o": "other_mat_ref",
        "_f": "fist", "_o": "open_palm"}  # legacy labels, no longer on the page
HANDS = ("armband", "no_armband", "both", "unknown")  # both = same signal for both athletes (e.g. double advantage)


def sample_id(burst_id: str) -> str:
    """Stable, human-readable unique ID for every labeling sample (burst)."""
    return "HB-" + hashlib.sha1(burst_id.encode()).hexdigest()[:8]


def _safe(burst_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", burst_id)

PAGE = Path(__file__).resolve().parent / "label_hand_bursts_page.html"  # re-read per request (live edits)
OVERVIEW = Path(__file__).resolve().parent / "project_overview.html"


def _relaxed_ok(f: dict[str, Any]) -> bool:
    """Looser frame filter for human labeling (humans mark unreadable ones as can't tell)."""
    return f.get("black_frac", 0.0) <= 0.10 and f["crop_px"] >= 20 and f["wr_up"] >= 0.25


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


def build_bursts(crops_root: Path, seed: int) -> list[dict[str, Any]]:
    meta = [json.loads(x) for x in (crops_root / "crops_meta.jsonl").read_text().splitlines() if x.strip()]
    crops = [m for m in meta if m.get("kind", "crop") == "crop"]
    by_win: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    for m in crops:
        by_win[(m["match_id"], m.get("win_idx", m.get("hud_t")))].append(m)
    bursts: list[dict[str, Any]] = []
    for (mid, wkey), fr in by_win.items():
        for b in _relaxed_bursts(fr):
            frames = sorted(b, key=lambda f: -f["sharp"])[:8]
            bursts.append({
                "burst_id": f"{mid}@{wkey}@{b[0]['arm']}@{b[0]['t']:.2f}",
                "match_id": mid, "venue": b[0].get("event_id") or mid, "arm": b[0]["arm"],
                "win_type": b[0]["win_type"], "hud_value": b[0].get("win_value"),
                "rel_t_mean": round(sum(f["rel_t"] for f in b) / len(b), 2) if b[0].get("rel_t") is not None else None,
                "t0": b[0]["t"], "t1": b[-1]["t"],
                "frames": [f"{mid}/{f['file']}" for f in frames], "n_frames": len(b),
            })
    rng = random.Random(seed)
    by_venue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in bursts:
        by_venue[b["venue"]].append(b)
    for v in by_venue.values():
        rng.shuffle(v)
    ordered: list[dict[str, Any]] = []
    while any(by_venue.values()):  # round-robin across venues for diversity
        for v in sorted(by_venue):
            if by_venue[v]:
                ordered.append(by_venue[v].pop())
    return ordered


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, nargs="+", required=True, help="One or more harvest dirs (interleaved)")
    ap.add_argument("--out", type=Path, default=Path("knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"))
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--host", type=str, default="127.0.0.1", help="Use 0.0.0.0 to reach it from a phone on the same Wi-Fi")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gif-only", action="store_true", help="Serve bursts that already have a rendered GIF first")
    ap.add_argument("--prelabels", type=Path, default=Path("data/runtime/hand_crops/vlm_pilot_v1/prelabels_v1.jsonl"),
                    help="VLM best guesses (read live); guessed clips are served first for confirm / modify")
    ap.add_argument("--priority", type=Path, default=Path("data/runtime/hand_crops/label_priority_v1.json"),
                    help="Ordered burst ids (most valuable first, from analyze_label_sources.py); served before the rest")
    args = ap.parse_args()
    roots: list[Path] = list(args.crops)
    pools = [[{**b, "root": ri} for b in build_bursts(r, args.seed)] for ri, r in enumerate(roots)]
    bursts: list[dict[str, Any]] = []
    while any(pools):  # interleave pools 1:1 (HUD-aligned bursts + new-venue scan bursts)
        for p in pools:
            if p:
                bursts.append(p.pop(0))
    by_id = {b["burst_id"]: b for b in bursts}

    def gif_path(b: dict[str, Any]) -> Path:
        return roots[b["root"]] / "gifs" / f"{_safe(b['burst_id'])}.gif"

    def video_path(b: dict[str, Any], layout: str) -> Path:
        return roots[b["root"]] / "videos" / f"{_safe(b['burst_id'])}_{layout}.mp4"

    def has_media(b: dict[str, Any]) -> bool:
        return video_path(b, "side").exists() or gif_path(b).exists()

    def track_flags(b: dict[str, Any]) -> dict[str, Any] | None:
        p = roots[b["root"]] / "videos" / f"{_safe(b['burst_id'])}_track.json"
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except (json.JSONDecodeError, OSError):
            return None

    def guesses() -> dict[str, dict[str, Any]]:
        """Latest VLM guess per burst (file grows while the pre-label run is in progress)."""
        out: dict[str, dict[str, Any]] = {}
        if args.prelabels.exists():
            for x in args.prelabels.read_text().splitlines():
                try:
                    r = json.loads(x)
                except json.JSONDecodeError:
                    continue  # partially written last line
                if r.get("burst_id") in by_id and r.get("signal"):
                    out[r["burst_id"]] = {k: r.get(k) for k in ("signal", "hand", "confidence", "route", "why", "gesture_id")}
        return out
    done: list[str] = []
    if args.out.exists():
        done = [json.loads(x)["burst_id"] for x in args.out.read_text().splitlines() if x.strip()]
    done_set = set(done)

    def stats() -> dict[str, Any]:
        """Live progress for the project overview page."""
        rows = [json.loads(x) for x in args.out.read_text().splitlines() if x.strip()] if args.out.exists() else []
        g = guesses()
        lab = Counter(r["label"] for r in rows)
        hands = Counter(r.get("hand", "none") for r in rows)
        dec = Counter(r["decision"] for r in rows if r.get("decision"))
        by_route: dict[str, Counter] = {}
        swaps: Counter = Counter()
        hand_cmp = Counter()
        for r in rows:
            gs = r.get("vlm_guess")
            if gs and r.get("decision"):
                by_route.setdefault(gs.get("route") or "?", Counter())[r["decision"]] += 1
                if gs.get("hand") in ("armband", "no_armband") and r.get("hand") in ("armband", "no_armband"):
                    hand_cmp["match" if gs["hand"] == r["hand"] else "differ"] += 1
                if r["decision"] == "modified" and gs.get("signal") != r["label"]:
                    swaps[f"{gs.get('signal')} > {r['label']}"] += 1
        renders = []
        for root in roots:
            logs = sorted(root.glob("mp4_render_v*.log"), key=lambda p: p.stat().st_mtime)
            log = logs[-1] if logs else root / "none.log"
            since = log.stat().st_birthtime if log.exists() and hasattr(log.stat(), "st_birthtime") else 0.0
            vids = list((root / "videos").glob("*_side.mp4")) if (root / "videos").exists() else []
            renders.append({"pool": root.name, "isolated": sum(1 for p in vids if p.stat().st_mtime >= since),
                            "any_video": len(vids)})
        return {"n_total": len(bursts), "n_labeled": len(rows), "labels": dict(lab), "hands": dict(hands),
                "decisions": dict(dec), "by_route": {k: dict(v) for k, v in by_route.items()},
                "top_changes": swaps.most_common(6), "guesses_total": len(g),
                "guesses_left": sum(1 for b in g if b not in done_set),
                "guess_routes": dict(Counter(v.get("route") for v in g.values())),
                "renders": renders, "updated": time.strftime("%H:%M:%S"),
                "venues_total": len({b["venue"] for b in bursts}), "hand_cmp": dict(hand_cmp),
                "venues_labeled": len({r.get("venue") for r in rows if r.get("label") != "skip"})}
    print(f"{len(bursts)} bursts available, {len(done_set)} already labeled -> http://127.0.0.1:{args.port}", flush=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            if u.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/overview":
                self._send(200, OVERVIEW.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/stats":
                self._send(200, json.dumps(stats()).encode(), "application/json")
            elif u.path == "/next":
                pending = [b for b in bursts if b["burst_id"] not in done_set]
                if args.gif_only:
                    pending = [b for b in pending if has_media(b)] or pending
                g = guesses()
                pending = [b for b in pending if b["burst_id"] in g] + [b for b in pending if b["burst_id"] not in g]
                if args.priority.exists():
                    try:
                        rank = {bid: i for i, bid in enumerate(json.loads(args.priority.read_text()))}
                    except (json.JSONDecodeError, OSError):
                        rank = {}
                    if rank:
                        pending = sorted(pending, key=lambda b: rank.get(b["burst_id"], len(rank)))
                nxt = pending[0] if pending else None
                payload = {"done": True} if nxt is None else {
                    "done": False, "burst_id": nxt["burst_id"], "sample_id": sample_id(nxt["burst_id"]),
                    "frames": [f"{nxt['root']}/{f}" for f in nxt["frames"]],
                    "venue": nxt["venue"], "arm": nxt["arm"], "n_frames": nxt["n_frames"], "n_done": len(done_set),
                    "n_total": len(bursts), "has_gif": gif_path(nxt).exists(), "guess": g.get(nxt["burst_id"]),
                    "flags": track_flags(nxt),
                    "n_guessed_left": sum(1 for b in pending if b["burst_id"] in g),
                    "has_video": video_path(nxt, "side").exists() and video_path(nxt, "stack").exists()}
                self._send(200, json.dumps(payload).encode(), "application/json")
            elif u.path == "/back":
                k = int(parse_qs(u.query).get("k", ["1"])[0] or 1)
                labeled = [json.loads(x) for x in args.out.read_text().splitlines() if x.strip()] if args.out.exists() else []
                labeled = [r for r in labeled if r["burst_id"] in by_id]
                if k < 1 or k > len(labeled):
                    self._send(200, json.dumps({"none": True}).encode(), "application/json")
                    return
                r = labeled[-k]
                b = by_id[r["burst_id"]]
                payload = {"done": False, "review": True, "burst_id": b["burst_id"], "sample_id": sample_id(b["burst_id"]),
                           "frames": [f"{b['root']}/{f}" for f in b["frames"]], "venue": b["venue"], "arm": b["arm"],
                           "n_frames": b["n_frames"], "n_done": len(done_set) - k, "n_total": len(bursts),
                           "has_gif": gif_path(b).exists(),
                           "has_video": video_path(b, "side").exists() and video_path(b, "stack").exists(),
                           "label": r.get("label"), "hand": r.get("hand", "unknown"), "comment": r.get("comment", ""),
                           "guess": r.get("vlm_guess"), "flags": track_flags(b)}
                self._send(200, json.dumps(payload).encode(), "application/json")
            elif u.path == "/video":
                q = parse_qs(u.query)
                b = by_id.get(q.get("b", [""])[0])
                layout = q.get("layout", ["side"])[0]
                p = video_path(b, layout) if (b and layout in ("side", "stack")) else None
                if p is None or not p.is_file():
                    self._send(404, b"", "text/plain")
                    return
                data = p.read_bytes()
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    # iOS Safari only plays <video> when byte ranges are honoured (206 Partial Content)
                    a, _, z = rng[6:].partition("-")
                    start = int(a) if a else 0
                    end = min(int(z) if z else len(data) - 1, len(data) - 1)
                    chunk = data[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif u.path == "/gif":
                bid = parse_qs(u.query).get("b", [""])[0]
                b = by_id.get(bid)
                p = gif_path(b) if b else None
                if p is None or not p.is_file():
                    self._send(404, b"", "text/plain")
                    return
                self._send(200, p.read_bytes(), "image/gif")
            elif u.path == "/img":
                rel = parse_qs(u.query).get("f", [""])[0]
                ri_s, _, rest = rel.partition("/")
                if not ri_s.isdigit() or int(ri_s) >= len(roots):
                    self._send(404, b"", "text/plain")
                    return
                base = (roots[int(ri_s)] / "raw").resolve()
                p = (base / rest).resolve()
                if not str(p).startswith(str(base)) or not p.is_file():
                    self._send(404, b"", "text/plain")
                    return
                self._send(200, p.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/label":
                b = by_id.get(body.get("burst_id"))
                if b is not None and body.get("label") in (*KEYS.values(), "skip"):
                    rec = {"sample_id": sample_id(b["burst_id"])} | {k: v for k, v in b.items() if k not in ("frames", "root")} | {
                        "label": body["label"], "hand": body.get("hand") if body.get("hand") in HANDS else "unknown",
                        "comment": str(body.get("comment") or "")[:500], "frames": b["frames"],
                        "crops_root": str(roots[b["root"]]), "labeled_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    gs = guesses().get(b["burst_id"])
                    if gs:
                        same = gs.get("signal") == rec["label"] and (gs.get("hand") or "unknown") == rec["hand"]
                        rec |= {"vlm_guess": gs, "decision": "confirmed" if same else "modified"}
                    if b["burst_id"] in done_set:
                        # Re-label from Back: replace in place, keep history order
                        lines = [x for x in args.out.read_text().splitlines() if x.strip()]
                        lines = [json.dumps(rec) if json.loads(x)["burst_id"] == b["burst_id"] else x for x in lines]
                        args.out.write_text("".join(x + "\n" for x in lines))
                    else:
                        with args.out.open("a") as fh:
                            fh.write(json.dumps(rec) + "\n")
                        done.append(b["burst_id"])
                        done_set.add(b["burst_id"])
                self._send(200, b"{}", "application/json")
            elif self.path == "/undo":
                if done:
                    last = done.pop()
                    done_set.discard(last)
                    lines = [x for x in args.out.read_text().splitlines() if x.strip()]
                    for i in range(len(lines) - 1, -1, -1):
                        if json.loads(lines[i])["burst_id"] == last:
                            lines.pop(i)
                            break
                    args.out.write_text("".join(x + "\n" for x in lines))
                self._send(200, b"{}", "application/json")
            else:
                self._send(404, b"", "text/plain")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
