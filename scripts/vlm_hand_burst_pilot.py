#!/usr/bin/env python3
"""Cost-capped Gemini 4 Neon pilot: VLM pass over referee hand-signal labeling bursts.

Each burst GIF (top tile = referee crop with hand circled, bottom tile = widened hand crop) is
converted to a short MP4 and sent inline to the Interactions API with static frame sampling and
high per-frame resolution, asking for structured JSON (referee tracked, hand visible, signal).

Subcommands:
  select  build the pilot set (human-labeled bursts + stratified fill) -> pilot_set.jsonl
  run     call Gemini on the pilot set (resumable, concurrency, retries, hard USD budget)
  report  agreement with human labels, HUD accuracy, cost, routing recommendation -> report.md

Usage:
  .venv/bin/python scripts/vlm_hand_burst_pilot.py select --n 80
  .venv/bin/python scripts/vlm_hand_burst_pilot.py run --budget 3.00 --concurrency 5
  .venv/bin/python scripts/vlm_hand_burst_pilot.py report
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "backend"))

POOLS = {
    "hand_harvest_v2": REPO / "data/runtime/hand_crops/hand_harvest_v2",
    "venue_scan_v1": REPO / "data/runtime/hand_crops/venue_scan_v1",
}
LABELS = REPO / "knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"  # read only
OUT_DIR = REPO / "data/runtime/hand_crops/vlm_pilot_v1"
MODEL = "gemini-4-neon"
# Conservative budget-guard rates (gemini_cloud.estimate_gemini_cost_usd Neon tier) plus the
# lower list tariff from evals/pricing.py for reference.
GUARD_IN_PER_M, GUARD_OUT_PER_M = 3.00, 15.00
LIST_IN_PER_M, LIST_OUT_PER_M = 1.50, 10.00
RESERVE_PER_CALL_USD = 0.06  # worst-case reservation held while a call is in flight
FPS = 5.0
SIGNALS = ["two", "three", "four", "fist", "open_palm", "winner_raise", "not_signal", "unreadable"]
PROMPT_VERSION = "v1_winner_raise"
FINGER_SIGNALS = {"two": 2, "three": 3, "four": 4}

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "referee_tracked": {"type": "boolean"},
        "hand_visible": {"type": "boolean"},
        "signal": {"type": "string", "enum": SIGNALS},
        "fingers_extended": {"type": ["integer", "null"]},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["referee_tracked", "hand_visible", "signal", "fingers_extended", "confidence", "rationale"],
}

PROMPT = """You are auditing a short clip (about 2 to 4 seconds) cut from a Brazilian Jiu-Jitsu match broadcast.
The video has two tiles stacked vertically:
- TOP tile: a crop around the person our tracker believes is the center (mat) referee. The tracked hand is circled in green.
- BOTTOM tile: a zoomed crop around that tracked hand. Its border is green while our detector thinks the hand is raised and held, gray otherwise.

Answer three questions about the whole clip.

1. referee_tracked: true only if the TOP tile is centered on the center referee: standing, wearing referee attire
(black, dark grey, or dark navy shirt and trousers, sometimes with a lanyard or badge), facing or near the athletes.
false if the tracked person is an athlete in a gi or rash guard, a coach, a table official, a spectator, a
camera operator, or if the crop shows no clear person. In short: false whenever the crop follows the wrong person.

2. hand_visible: true only if the referee's signaling hand (the circled one) is actually inside the BOTTOM tile
for at least part of the clip with fingers resolvable. false if the bottom tile shows background, another
person, an athlete, the referee's head or body without the hand, or is too blurred to see a hand at all.

3. signal: the clearest deliberate IBJJF referee hand signal the referee holds during the clip, using these definitions:
- two: index and middle fingers raised in a V (2 points: takedown, sweep, knee on belly)
- three: index, middle and ring fingers raised (3 points: guard pass)
- four: four fingers raised with the thumb folded (4 points: mount, back control)
- fist: closed fist raised (penalty)
- open_palm: open hand with fingers together, arm extended roughly horizontal toward an athlete (advantage),
  or an open palm waving (point deduction)
- winner_raise: at the end of the match the referee grips an athlete's wrist or hand and raises that athlete's
  arm overhead to declare the winner (not a scoring signal; the raised arm belongs to the athlete)
- not_signal: the hand is visible but is not making one of the signals above (pointing, gesturing to stand up,
  adjusting clothing, touching hair, arm resting, single index finger, a thumbs up)
- unreadable: a signal may be present but fingers cannot be counted reliably (blur, low resolution, occlusion,
  hand turned edge-on), or referee_tracked or hand_visible is false.
Count only fingers that are clearly extended. Prefer frames where the hand is held still (green border).
Do not guess a finger count from context; if you cannot count, answer unreadable.

fingers_extended: the number of extended fingers you count on the signaling hand (0 for a fist), or null if not countable.
confidence: your probability from 0 to 1 that your signal answer is exactly right.
rationale: one short sentence citing what you saw (which tile, which frames, finger shape)."""


def sample_id(burst_id: str) -> str:
    return "HB-" + hashlib.sha1(burst_id.encode()).hexdigest()[:8]


def safe_id(burst_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", burst_id)


def gif_path(pool: str, burst_id: str) -> Path:
    return POOLS[pool] / "gifs" / f"{safe_id(burst_id)}.gif"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def load_labels() -> dict[str, str]:
    """Latest human label per burst_id (later lines override earlier ones), skips excluded."""
    out: dict[str, str] = {}
    for row in read_jsonl(LABELS):
        if row.get("burst_id") and row.get("label"):
            out[row["burst_id"]] = row["label"]
    return {k: v for k, v in out.items() if v != "skip"}


def all_bursts() -> dict[str, dict[str, Any]]:
    import label_hand_bursts as L  # read-only use of build_bursts

    out: dict[str, dict[str, Any]] = {}
    for pool, root in POOLS.items():
        for b in L.build_bursts(root, seed=7):
            if gif_path(pool, b["burst_id"]).exists():
                out[b["burst_id"]] = {
                    k: b.get(k) for k in ("burst_id", "match_id", "arm", "t0", "t1", "venue", "win_type", "hud_value")
                } | {"pool": pool, "order": len(out)}
    return out


# ----------------------------------------------------------------------------- select
def cmd_select(args: argparse.Namespace) -> int:
    bursts = all_bursts()
    labels = load_labels()
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for bid in labels:
        if bid in bursts and bid not in seen:
            chosen.append({**bursts[bid], "reason": "human_labeled"})
            seen.add(bid)
    fill = max(0, args.n - len(chosen))
    n_hud = round(fill * args.hud_frac)
    per_val = n_hud // 3
    ordered = sorted(bursts.values(), key=lambda b: b["order"])  # build_bursts venue round-robin order
    for val in (2, 3, 4):
        picks = [b for b in ordered if b["pool"] == "hand_harvest_v2" and b["win_type"] == "pos"
                 and b["hud_value"] == val and b["burst_id"] not in seen][:per_val]
        for b in picks:
            chosen.append({**b, "reason": f"hud_pos_{val}"})
            seen.add(b["burst_id"])
    n_scan = args.n - len(chosen)
    scan = [b for b in ordered if b["pool"] == "venue_scan_v1" and b["burst_id"] not in seen]
    by_venue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in scan:
        by_venue[b["venue"]].append(b)
    rng = random.Random(7)
    venues = sorted(by_venue)
    rng.shuffle(venues)
    picks: list[dict[str, Any]] = []
    while len(picks) < n_scan and any(by_venue.values()):
        for v in venues:
            if by_venue[v] and len(picks) < n_scan:
                picks.append(by_venue[v].pop(0))
    for b in picks:
        chosen.append({**b, "reason": "venue_scan"})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "pilot_set.jsonl"
    with out.open("w") as fh:
        for b in chosen:
            b.pop("order", None)
            fh.write(json.dumps({**b, "sample_id": sample_id(b["burst_id"])}) + "\n")
    print(f"wrote {len(chosen)} bursts -> {out}  {Counter(b['reason'] for b in chosen)}")
    return 0


# ----------------------------------------------------------------------------- run
def gif_to_mp4_b64(gif: Path) -> tuple[str, float]:
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "clip.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(gif), "-vf",
             "scale=iw*2:ih*2:flags=lanczos,pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
             "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-an", "-movflags", "+faststart", str(mp4)],
            check=True,
        )
        dur = 0.0
        try:
            dur = float(subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
                check=True, capture_output=True, text=True).stdout.strip())
        except (ValueError, subprocess.SubprocessError):
            pass
        return base64.b64encode(mp4.read_bytes()).decode("ascii"), dur


def guard_cost(in_tok: int, out_tok: int) -> float:
    return (in_tok * GUARD_IN_PER_M + out_tok * GUARD_OUT_PER_M) / 1e6


def list_cost(in_tok: int, out_tok: int) -> float:
    return (in_tok * LIST_IN_PER_M + out_tok * LIST_OUT_PER_M) / 1e6


def is_transient(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".upper()
    return any(t in msg for t in ("429", "500", "502", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                                  "DEADLINE", "TIMEOUT", "OVERLOADED", "INTERNAL", "CONNECTION"))


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        env = REPO / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                m = re.match(r"\s*(?:ROLLMETRICS_)?(GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*(.+)", line)
                if m:
                    key = m.group(2).strip().strip('"').strip("'")
                    break
    if not key:
        raise SystemExit("GEMINI_API_KEY not found in env or .env")
    return key


async def cmd_run_async(args: argparse.Namespace) -> int:
    from google import genai
    from rollmetrics.providers.base import parse_json_lenient
    from rollmetrics.providers.gemini_cloud import extract_interaction_text, extract_interaction_usage

    client = genai.Client(api_key=api_key(), http_options={"timeout": 180000})
    pilot = read_jsonl(OUT_DIR / "pilot_set.jsonl")
    if args.limit:
        pilot = pilot[: args.limit]
    res_path = OUT_DIR / "results.jsonl"
    prior = read_jsonl(res_path)
    done = {r["burst_id"] for r in prior if r.get("status") == "ok"}
    # Budget counts every call ever made in this pilot dir, including archived earlier prompt versions.
    all_prior = [r for p in sorted(OUT_DIR.glob("results*.jsonl")) for r in read_jsonl(p)]
    state = {"spent": sum(float(r.get("est_cost_usd", 0.0)) for r in all_prior), "reserved": 0.0, "aborted": False}
    todo = [b for b in pilot if b["burst_id"] not in done]
    print(f"{len(todo)} to run, {len(done)} already done, prior spend ${state['spent']:.4f} (guard rates)", flush=True)
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.concurrency)
    fh = res_path.open("a")

    async def one(b: dict[str, Any]) -> None:
        async with sem:
            async with lock:
                if state["spent"] + state["reserved"] + RESERVE_PER_CALL_USD > args.budget:
                    state["aborted"] = True
                    return
                state["reserved"] += RESERVE_PER_CALL_USD
            try:
                data, dur = await asyncio.to_thread(gif_to_mp4_b64, gif_path(b["pool"], b["burst_id"]))
                kwargs: dict[str, Any] = {
                    "model": MODEL,
                    "input": [
                        {"type": "video", "data": data, "mime_type": "video/mp4", "resolution": "high",
                         "processing": {"type": "static", "fps": FPS, "content_layers": ["frames"]}},
                        {"type": "text", "text": PROMPT},
                    ],
                    "response_format": {"type": "text", "mime_type": "application/json", "schema": SCHEMA},
                    "generation_config": {"thinking_level": args.thinking},
                    "store": False,
                }
                inter, err, attempts, latency = None, "", 0, 0.0
                for attempt in range(4):
                    attempts = attempt + 1
                    t0 = time.perf_counter()
                    try:
                        inter = await asyncio.to_thread(client.interactions.create, **kwargs)
                        latency = time.perf_counter() - t0
                        break
                    except Exception as exc:  # noqa: BLE001
                        err = f"{type(exc).__name__}: {str(exc)[:300]}"
                        if not is_transient(exc) or attempt == 3:
                            break
                        await asyncio.sleep(2.0 * (2**attempt) + random.random())
                in_tok, out_tok, thought_tok = extract_interaction_usage(inter) if inter is not None else (0, 0, 0)
                parsed = parse_json_lenient(extract_interaction_text(inter)) if inter is not None else {}
                gcost, lcost = guard_cost(in_tok, out_tok), list_cost(in_tok, out_tok)
                row = {
                    "burst_id": b["burst_id"], "sample_id": sample_id(b["burst_id"]), "pool": b["pool"],
                    "reason": b.get("reason"), "venue": b["venue"], "win_type": b["win_type"],
                    "hud_value": b["hud_value"], "model": MODEL, "prompt_version": PROMPT_VERSION,
                    "thinking_level": args.thinking, "fps": FPS,
                    "clip_sec": round(dur, 2), "status": "ok" if parsed else "error", "error": "" if parsed else err,
                    "attempts": attempts, "latency_sec": round(latency, 2), "input_tokens": in_tok,
                    "output_tokens": out_tok, "thought_tokens": thought_tok, "est_cost_usd": round(gcost, 6),
                    "est_cost_usd_list": round(lcost, 6), "response": parsed,
                }
            except Exception as exc:  # noqa: BLE001
                gcost = 0.0
                row = {"burst_id": b["burst_id"], "sample_id": sample_id(b["burst_id"]), "status": "error",
                       "error": f"{type(exc).__name__}: {str(exc)[:300]}", "est_cost_usd": 0.0, "model": MODEL}
            async with lock:
                state["reserved"] -= RESERVE_PER_CALL_USD
                state["spent"] += gcost
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                r = row.get("response") or {}
                print(f"[{row['sample_id']}] {row['status']} sig={r.get('signal')} ref={r.get('referee_tracked')} "
                      f"hand={r.get('hand_visible')} conf={r.get('confidence')} in={row.get('input_tokens')} "
                      f"out={row.get('output_tokens')} ${gcost:.4f} total=${state['spent']:.4f} {row.get('error', '')}",
                      flush=True)

    await asyncio.gather(*(one(b) for b in todo))
    fh.close()
    print(f"done. spend ${state['spent']:.4f} (guard rates){'  ABORTED at budget cap' if state['aborted'] else ''}")
    return 2 if state["aborted"] else 0


# ----------------------------------------------------------------------------- report
def vlm_label(r: dict[str, Any]) -> str:
    """Map structured VLM output onto the human label space."""
    if not r.get("referee_tracked", True):
        return "ref_not_tracked"
    if not r.get("hand_visible", True):
        return "hand_not_visible"
    s = r.get("signal", "unreadable")
    return "cant_tell" if s == "unreadable" else s


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100.0 * a / b:.0f}%)" if b else "0/0"


def _binary(rows: list[tuple[str, str]], cls: str) -> str:
    tp = sum(1 for h, v in rows if h == cls and v == cls)
    fp = sum(1 for h, v in rows if h != cls and v == cls)
    fn = sum(1 for h, v in rows if h == cls and v != cls)
    return f"human positives {tp + fn}, VLM positives {tp + fp}, TP {tp}, FP {fp}, FN {fn}"


def cmd_report(args: argparse.Namespace) -> int:
    rows = [r for r in read_jsonl(OUT_DIR / "results.jsonl")]
    ok_by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("status") == "ok":
            ok_by_id[r["burst_id"]] = r
    ok = list(ok_by_id.values())
    errors = [r for r in rows if r.get("status") != "ok" and r["burst_id"] not in ok_by_id]
    labels = load_labels()
    n = len(ok)
    spent = sum(float(r.get("est_cost_usd", 0.0)) for r in rows)
    spent_list = sum(float(r.get("est_cost_usd_list", 0.0)) for r in rows)
    archived = [r for p in sorted(OUT_DIR.glob("results_*.jsonl")) for r in read_jsonl(p)]
    arch_cost = sum(float(r.get("est_cost_usd", 0.0)) for r in archived)
    arch_cost_list = sum(float(r.get("est_cost_usd_list", 0.0)) for r in archived)
    in_tok = sum(int(r.get("input_tokens", 0)) for r in ok)
    out_tok = sum(int(r.get("output_tokens", 0)) for r in ok)
    th_tok = sum(int(r.get("thought_tokens", 0)) for r in ok)
    lat = sorted(float(r["latency_sec"]) for r in ok)
    L: list[str] = ["# Gemini 4 Neon hand-burst VLM pilot (vlm_pilot_v1)", ""]
    L += [(f"Model `{MODEL}`, inline MP4 (GIF upscaled 2x), static sampling {FPS:g} fps, per-frame resolution high, "
          f"thinking `{ok[0].get('thinking_level') if ok else '?'}`."), ""]
    L += ["## Cost and latency", "",
          f"- Calls OK: {n}, errors: {len(errors)}",
          (f"- Spend: ${spent:.3f} at budget-guard rates ($3/$15 per 1M), ${spent_list:.3f} at pricing.py list "
          f"rates ($1.50/$10 per 1M)"),
          f"- Per burst: ${spent / max(1, n):.4f} guard, ${spent_list / max(1, n):.4f} list",
          (f"- Archived earlier-prompt calls ({len(archived)}): ${arch_cost:.3f} guard, ${arch_cost_list:.3f} list; "
          f"pilot total ${spent + arch_cost:.3f} guard, ${spent_list + arch_cost_list:.3f} list"),
          (f"- Tokens: input {in_tok} (mean {in_tok // max(1, n)}), output {out_tok} (mean {out_tok // max(1, n)}, "
          f"of which thinking {th_tok})"),
          (f"- Latency: mean {sum(lat) / max(1, n):.1f}s, median {lat[n // 2] if n else 0:.1f}s, "
          f"p90 {lat[int(n * 0.9)] if n else 0:.1f}s"), ""]

    # Human agreement
    overlap = [(labels[r["burst_id"]], vlm_label(r["response"]), r) for r in ok if r["burst_id"] in labels]
    pairs = [(h, v) for h, v, _ in overlap]
    exact = sum(1 for h, v in pairs if h == v)
    L += ["## Agreement with human labels", "",
          f"- Overlap (human-labeled, excluding skip): {len(pairs)}",
          f"- Exact label agreement: {_pct(exact, len(pairs))}"]
    hs = [(h, v) for h, v in pairs if h in FINGER_SIGNALS or h in ("fist", "open_palm", "winner_raise")]
    L += [(f"- On human-readable signals (two/three/four/fist/open_palm/winner_raise): {_pct(sum(1 for h, v in hs if h == v), len(hs))}"
          f"; VLM abstained (cant_tell/hand_not_visible/ref_not_tracked) on "
          f"{sum(1 for h, v in hs if v in ('cant_tell', 'hand_not_visible', 'ref_not_tracked'))}")]
    for cls in ("hand_not_visible", "ref_not_tracked", "winner_raise", "cant_tell"):
        L.append(f"- `{cls}`: {_binary(pairs, cls)}")
    cats = sorted({h for h, _ in pairs} | {v for _, v in pairs})
    conf = Counter(pairs)
    L += ["", "Confusion (rows = human, cols = VLM):", "",
          "| human \\ vlm | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    for h in cats:
        if any(hh == h for hh, _ in pairs):
            L.append(f"| {h} | " + " | ".join(str(conf.get((h, v), "")) for v in cats) + " |")
    L += ["", "Per-sample overlap detail:", "", "| sample | human | vlm | conf | rationale |", "|---|---|---|---|---|"]
    for h, v, r in sorted(overlap, key=lambda x: x[2]["sample_id"]):
        rat = str(r["response"].get("rationale", "")).replace("|", "/")[:140]
        L.append(f"| {r['sample_id']} | {h} | {v} | {r['response'].get('confidence')} | {rat} |")

    # HUD accuracy
    hud = [r for r in ok if r.get("pool") == "hand_harvest_v2" and r.get("win_type") == "pos"
           and r.get("hud_value") in (2, 3, 4)]
    said = [r for r in hud if vlm_label(r["response"]) in FINGER_SIGNALS]
    corr = [r for r in said if FINGER_SIGNALS[vlm_label(r["response"])] == r["hud_value"]]
    L += ["", "## Finger count vs HUD value (hand_harvest_v2, win_type=pos)", "",
          f"- Bursts: {len(hud)}; VLM gave a finger-count signal on {_pct(len(said), len(hud))}",
          f"- Accuracy when it gave a count: {_pct(len(corr), len(said))}",
          "- Note: HUD value is a weak proxy (burst may precede or follow the actual signal, or show a different signal).", ""]
    hc = Counter((r["hud_value"], vlm_label(r["response"])) for r in hud)
    vcols = sorted({v for _, v in hc})
    L += ["| HUD \\ vlm | " + " | ".join(vcols) + " |", "|---" * (len(vcols) + 1) + "|"]
    for hv in (2, 3, 4):
        L.append(f"| +{hv} | " + " | ".join(str(hc.get((hv, v), "")) for v in vcols) + " |")
    for thr in (0.6, 0.7, 0.8, 0.9):
        s2 = [r for r in said if float(r["response"].get("confidence", 0)) >= thr]
        c2 = [r for r in s2 if FINGER_SIGNALS[vlm_label(r["response"])] == r["hud_value"]]
        L.append(f"- conf >= {thr}: count given on {len(s2)}, HUD-consistent {_pct(len(c2), len(s2))}")

    # Overall distribution
    dist = Counter(vlm_label(r["response"]) for r in ok)
    L += ["", "## VLM label distribution (all pilot bursts)", "",
          ", ".join(f"{k} {v}" for k, v in dist.most_common()), ""]
    by_pool = defaultdict(Counter)
    for r in ok:
        by_pool[r.get("pool")][vlm_label(r["response"])] += 1
    for p, c in by_pool.items():
        L.append(f"- {p}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))

    # Confidence-routing analysis using all available ground truth (human labels first, HUD otherwise)
    def gt_ok(r: dict[str, Any]) -> bool | None:
        v = vlm_label(r["response"])
        if r["burst_id"] in labels:
            return labels[r["burst_id"]] == v
        if r in hud and v in FINGER_SIGNALS:
            return FINGER_SIGNALS[v] == r["hud_value"]
        return None

    L += ["", "## Confidence routing", "",
          ("Auto-accept = VLM gives a definite signal (two/three/four/fist/open_palm) with confidence >= threshold. "
          "Everything else routes to the human pass. Correctness uses human labels where present, else HUD value."), "",
          "| threshold | auto-accepted | routed to human | auto-accept correct (where checkable) |", "|---|---|---|---|"]
    definite = {"two", "three", "four", "fist", "open_palm", "winner_raise"}
    for thr in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        acc = [r for r in ok if vlm_label(r["response"]) in definite and float(r["response"].get("confidence", 0)) >= thr]
        chk = [g for g in (gt_ok(r) for r in acc) if g is not None]
        L.append(f"| {thr} | {_pct(len(acc), n)} | {n - len(acc)} | {_pct(sum(chk), len(chk))} |")
    per = spent / max(1, n)
    per_list = spent_list / max(1, n)
    L += ["", (f"Expected VLM cost per 1,000 bursts at this config: ${1000 * per:.2f} (guard rates), "
          f"${1000 * per_list:.2f} (list rates)."), ""]
    if errors:
        L += ["## Errors", ""] + [f"- {r['sample_id']}: {r.get('error', '')[:200]}" for r in errors]
    (OUT_DIR / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--n", type=int, default=80)
    s.add_argument("--hud-frac", type=float, default=0.65, help="Share of fill drawn from HUD pos bursts")
    r = sub.add_parser("run")
    r.add_argument("--budget", type=float, default=3.00)
    r.add_argument("--concurrency", type=int, default=5)
    r.add_argument("--thinking", default="low", choices=["minimal", "low", "medium", "high"])
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "select":
        return cmd_select(args)
    if args.cmd == "run":
        return asyncio.run(cmd_run_async(args))
    return cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
