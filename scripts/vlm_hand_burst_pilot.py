#!/usr/bin/env python3
"""Cost-capped Gemini 4 Neon pilot: VLM pass over referee hand-signal labeling bursts.

Each burst GIF (top tile = referee crop with hand circled, bottom tile = widened hand crop) is
converted to a short MP4 and sent inline to the Interactions API with static frame sampling and
high per-frame resolution, asking for structured JSON (referee tracked, hand visible, signal).

Subcommands:
  select  build the pilot set (human-labeled bursts + stratified fill) -> pilot_set.jsonl
  run     call Gemini on the pilot set (resumable, concurrency, retries, hard USD budget)
  report  agreement with human labels, HUD accuracy, cost, routing recommendation -> report.md
  run2    v2 taxonomy + signaling-hand pass over human-labeled bursts (zeroshot or fewshot) -> v2/
  report2 v2 agreement (signal, hand), confusion, routing simulation -> v2/report.md
  prelabel pre-label queue_next300.jsonl with v3 catalog + few-shot -> prelabels_v1.jsonl (live, append)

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


# ============================================================================= v2 taxonomy
# Prompt v2: new human taxonomy (points_unclear, advantage, penalty, cancel_score, winner_raise),
# signaling-hand wristband attribution, pose-tracked 30 fps side-by-side MP4s where present.
# Runs only on human-labeled calibration bursts; outputs live in OUT_DIR/v2 (v1 outputs untouched).
V2_DIR = OUT_DIR / "v2"
V2_PROMPT_VERSION = "v2_taxonomy_hand"
V2_SIGNALS = ["two", "three", "four", "points_unclear", "advantage", "penalty", "cancel_score", "winner_raise",
              "not_signal", "unreadable"]
V2_HANDS = ["armband", "no_armband", "unknown"]
V2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "referee_tracked": {"type": "boolean"},
        "hand_visible": {"type": "boolean"},
        "signal": {"type": "string", "enum": V2_SIGNALS},
        "fingers_extended": {"type": ["integer", "null"]},
        "wristband_visible": {"type": "boolean"},
        "hand": {"type": "string", "enum": V2_HANDS},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["referee_tracked", "hand_visible", "signal", "fingers_extended", "wristband_visible", "hand",
                 "confidence", "rationale"],
}
# Few-shot examples: Kory-labeled calibration bursts spanning the taxonomy (excluded from few-shot eval).
FEWSHOT_IDS = ["HB-0604d016", "HB-c626cff1", "HB-3c571e69", "HB-a6b11af8", "HB-685a7b6e"]
FEWSHOT_FPS = 2.5
ROUTE = {"cant_tell", "hand_not_visible", "ref_not_tracked"}
LEGACY = {"fist": "penalty", "open_palm": "advantage"}

LAYOUT = {
    "side": ("The video has two panels side by side.\n"
             "- LEFT panel: a crop around the person our tracker believes is the center (mat) referee. The tracked "
             "hand is circled in green.\n"
             "- RIGHT panel: a zoomed crop that follows that hand (pose tracked). Its border is green while the arm "
             "is raised and held, gray otherwise."),
    "gif": ("The video has two tiles stacked vertically.\n"
            "- TOP tile: a crop around the person our tracker believes is the center (mat) referee. The tracked hand "
            "is circled in green.\n"
            "- BOTTOM tile: a zoomed crop around that hand. Its border is green while the arm is raised and held, "
            "gray otherwise."),
}
PANEL = {"side": ("LEFT panel", "RIGHT panel"), "gif": ("TOP tile", "BOTTOM tile")}

PROMPT_V2 = """You are auditing a short clip (about 2 to 4 seconds) cut from a Brazilian Jiu-Jitsu match broadcast.
{layout}

Answer these questions about the whole clip.

1. referee_tracked: true only if the {ref_panel} is centered on the center referee: standing, wearing referee
attire (black, dark grey or dark navy shirt and trousers, sometimes with a lanyard or badge), near the athletes.
false whenever the crop follows the wrong person: an athlete in a gi or rash guard, a coach, a table official,
a spectator, a camera operator, or no clear person.

2. hand_visible: true only if the referee's signaling hand (the circled one) is inside the {hand_panel} for at
least part of the clip with the hand shape resolvable. false if that panel shows background, another person,
the referee's head or body without the hand, or is too blurred to see a hand at all.

3. signal: the clearest deliberate official IBJJF referee gesture made during the clip:
- two / three / four: points. The arm is raised with 2, 3 or 4 fingers up (two = index and middle in a V,
  2 points for takedown, sweep, knee on belly; three = index, middle and ring, 3 points for guard pass;
  four = four fingers with the thumb folded, 4 points for mount or back control).
- points_unclear: the arm is clearly raised and held for a points signal, but the number of fingers cannot be
  counted (blur, low resolution, hand edge-on or partly occluded).
- advantage: the arm is extended parallel to the mat (roughly horizontal) toward an athlete, open hand with
  fingers together, palm facing forward.
- penalty: the referee points at an athlete and then brings a clenched fist up to shoulder height (foul or
  serious foul). A disqualification (forearms crossed overhead with fists) also counts as penalty.
- cancel_score: the referee annuls a score or advantage just given, typically by repeating that gesture and
  then waving the hand side to side or across the body.
- winner_raise: at the end of the match the referee grips an athlete's wrist or hand and raises that athlete's
  arm to declare the winner (not a scoring signal; the raised arm belongs to the athlete).
- not_signal: the hand is visible but makes none of the gestures above (pointing only, gesturing athletes to
  stand or move, adjusting clothing, touching hair or face, a single index finger, a thumbs up, arm resting).
- unreadable: cannot judge the gesture at all, or referee_tracked or hand_visible is false.
Count only fingers that are clearly extended and prefer frames where the arm is held still (green border).
Never infer the finger count from context; if the arm is up for points but fingers cannot be counted, answer
points_unclear.

4. wristband_visible: true if a coloured wristband or armband (any colour, often green, yellow, red or blue,
worn on the referee's wrist or forearm) is visible on the referee's signaling arm in any frame.

5. hand: which of the referee's hands makes the gesture, relative to the coloured wristband the referee wears on
one wrist (this decides which athlete scores):
- armband: the signaling hand or arm wears the coloured wristband.
- no_armband: the signaling arm is clearly bare (no wristband) while the referee does wear a wristband on the
  other arm, or the signaling wrist is clearly visible with no band.
- unknown: cannot tell (wrist not visible, blur, no gesture, wrong person tracked).
For winner_raise, judge the referee's own hand that grips and lifts the athlete's arm.

fingers_extended: the number of clearly extended fingers on the signaling hand (0 for a fist), or null.
confidence: your probability from 0 to 1 that your signal answer is exactly right.
rationale: one short sentence citing what you saw (which panel, which moment, hand shape, wristband)."""


# ============================================================================= v3 catalog prompt
# Prompt v3: gesture descriptions generated from the official IBJJF gesture catalog (Rules Video 16 cards),
# adds deduction / dq / procedural labels and a gesture_id field.
CATALOG = REPO / "knowledge_base/evals/ibjjf_official_playlist/gesture_catalog_v1.json"
V3_PROMPT_VERSION = "v3_catalog"
V3_EXTRA_DEFS = {
    "points_unclear": "one arm clearly raised and held overhead for a points gesture (G8, G9 or G10) but the "
                      "fingers cannot be counted (blur, low resolution, hand edge-on or partly occluded).",
    "cancel_score": "the referee waves the signalling hand to annul a score, advantage or penalty just given (the "
                    "G5-6 style wave; not an official standalone gesture).",
    "not_signal": "the hand is visible but makes no catalog gesture (touching hair or face, adjusting clothing, "
                  "talking with the hands, arm resting, a thumbs up).",
    "unreadable": "cannot judge the gesture at all, or referee_tracked or hand_visible is false.",
}


def v3_catalog() -> dict[str, Any]:
    return json.loads(CATALOG.read_text())


def v3_signals() -> list[str]:
    return [*v3_catalog()["labeler_mapping"].keys(), "not_signal", "unreadable"]


def v3_schema() -> dict[str, Any]:
    ids = [g["id"] for g in v3_catalog()["gestures"]]
    schema = json.loads(json.dumps(V2_SCHEMA))
    schema["properties"]["signal"]["enum"] = v3_signals()
    schema["properties"]["gesture_id"] = {"type": "string", "enum": [*ids, "none"]}
    schema["required"] = [*schema["required"], "gesture_id"]
    return schema


def v3_prompt(kind: str) -> str:
    cat = v3_catalog()
    names = {g["id"]: g["name"] for g in cat["gestures"]}
    ref_p, hand_p = PANEL[kind]
    lines = []
    for g in cat["gestures"]:
        conf = ", ".join(f"{c} {names.get(c, c)}" for c in g.get("confusers") or [])
        lines.append(f"- {g['id']} {g['name']} -> signal `{g['label']}`: {g['official']} (arm height {g['arm_height']}; "
                     f"hands {g['hands']}; hand shape {g['hand_shape']}; motion {g['motion']})."
                     + (f" Often confused with {conf}." if conf else ""))
    extra = "\n".join(f"- `{k}`: {v}" for k, v in V3_EXTRA_DEFS.items())
    return f"""You are auditing a short clip (about 2 to 4 seconds) cut from a Brazilian Jiu-Jitsu match broadcast.
{LAYOUT[kind]}

Answer these questions about the whole clip.

1. referee_tracked: true only if the {ref_p} is centered on the center referee: standing, wearing referee
attire (black, dark grey or dark navy shirt and trousers, sometimes with a lanyard or badge), near the athletes.
false whenever the crop follows the wrong person: an athlete in a gi or rash guard, a coach, a table official,
a spectator, a camera operator, or no clear person.

2. hand_visible: true only if the referee's signalling hand (the circled one) is inside the {hand_p} for at
least part of the clip with the hand shape resolvable. false if that panel shows background, another person,
the referee's head or body without the hand, or is too blurred to see a hand at all.

3. gesture_id and signal: identify the clearest deliberate referee gesture in the clip using the official IBJJF
referee gesture catalog (card text from IBJJF Rules Video 16). Each entry maps to one signal value:
{chr(10).join(lines)}
Additional signal values:
{extra}
Set gesture_id to the matching catalog id, or "none" for points_unclear, cancel_score, not_signal, unreadable.

Critical distinctions:
- advantage (G7) is the whole arm extended parallel to the mat, hand open, palm forward. deduction (G11) is the
  hand held up at shoulder height with the palm open, arm bent rather than extended horizontally. A raised open
  palm with all five fingers spread is deduction or procedural, never four.
- Points (G8, G9, G10) are ONE arm raised overhead with a static finger count held still. Raised-arm procedural
  gestures are common false positives for points: both arms up and beckoning (G1), both arms open at shoulder
  height in a T (G3), open palms circling at shoulder height (G14), pointing at an athlete then lifting the arm
  (G15). Label those procedural.
- four (G10) has the thumb folded across the palm; count only fingers that are clearly extended and never infer
  the count from context. If the arm is up for points but fingers cannot be counted, answer points_unclear.
- winner_raise (G12): the raised arm belongs to the athlete; the referee grips and lifts it.

4. wristband_visible: true if a coloured wristband or armband (often green, yellow, red or blue) is visible on
the referee's signalling arm in any frame.

5. hand: {cat['side_semantics']} Answer:
- armband: the signalling hand or arm wears the coloured wristband.
- no_armband: the signalling arm is clearly bare while the referee wears the wristband on the other arm, or the
  signalling wrist is clearly visible with no band.
- unknown: cannot tell (wrist not visible, blur, no gesture, wrong person tracked).
For winner_raise, judge the referee's own hand that grips and lifts the athlete's arm.

fingers_extended: the number of clearly extended fingers on the signalling hand (0 for a fist), or null.
confidence: your probability from 0 to 1 that your signal answer is exactly right.
rationale: one short sentence citing what you saw (which panel, which moment, hand shape, wristband)."""


def v2_label_rows() -> list[dict[str, Any]]:
    """Latest human label per burst (calibration labels only), skip excluded."""
    last: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(LABELS):
        if row.get("burst_id") and row.get("label"):
            last[row["burst_id"]] = row
    return [r for r in last.values() if r["label"] != "skip"]


def v2_media(row: dict[str, Any]) -> tuple[str, Path] | None:
    """Prefer the pose-tracked side-by-side MP4, fall back to the stacked GIF."""
    sid = safe_id(row["burst_id"])
    roots: list[Path] = []
    if row.get("crops_root"):
        roots.append(REPO / row["crops_root"])
    roots += [p for p in POOLS.values() if p not in roots]
    for root in roots:
        side = root / "videos" / f"{sid}_side.mp4"
        if side.exists():
            return "side", side
    for root in roots:
        gif = root / "gifs" / f"{sid}.gif"
        if gif.exists():
            return "gif", gif
    return None


def v2_video_item(kind: str, path: Path, fps: float) -> dict[str, Any]:
    if kind == "side":
        data = base64.b64encode(path.read_bytes()).decode("ascii")
    else:
        data, _ = gif_to_mp4_b64(path)
    return {"type": "video", "data": data, "mime_type": "video/mp4", "resolution": "high",
            "processing": {"type": "static", "fps": fps, "content_layers": ["frames"]}}


def v2_norm_human(label: str) -> str:
    return LEGACY.get(label, label)


def v2_human_answer(row: dict[str, Any]) -> dict[str, Any]:
    """Kory's label rendered in the v2 output schema (used as the few-shot reference answer)."""
    lab = v2_norm_human(row["label"])
    tracked = lab != "ref_not_tracked"
    visible = tracked and lab != "hand_not_visible"
    sig = "unreadable" if lab in ROUTE else lab
    hand = row.get("hand") or "unknown"
    return {"referee_tracked": tracked, "hand_visible": visible, "signal": sig,
            "fingers_extended": FINGER_SIGNALS.get(sig), "wristband_visible": hand in ("armband", "no_armband"),
            "hand": hand, "confidence": 1.0, "rationale": row.get("comment") or f"Reference label: {row['label']}."}


def v2_vlm_label(r: dict[str, Any]) -> str:
    if not r.get("referee_tracked", True):
        return "ref_not_tracked"
    if not r.get("hand_visible", True):
        return "hand_not_visible"
    s = r.get("signal", "unreadable")
    return "cant_tell" if s == "unreadable" else s


def v2_bucket(label: str) -> str:
    return "route" if label in ROUTE else label


async def cmd_run2_async(args: argparse.Namespace) -> int:
    from google import genai
    from rollmetrics.providers.base import parse_json_lenient
    from rollmetrics.providers.gemini_cloud import extract_interaction_text, extract_interaction_usage

    client = genai.Client(api_key=api_key(), http_options={"timeout": 240000})
    V2_DIR.mkdir(parents=True, exist_ok=True)
    rows = v2_label_rows()
    by_sid = {sample_id(r["burst_id"]): r for r in rows}
    fewshot = args.variant == "fewshot"
    v3 = args.prompt == "v3"
    shots = [by_sid[s] for s in FEWSHOT_IDS if s in by_sid] if fewshot else []
    targets = [r for r in rows if not (fewshot and sample_id(r["burst_id"]) in FEWSHOT_IDS)]
    if v3:  # seeded order so a budget-capped partial run is still a random subset
        random.Random(11).shuffle(targets)
    if args.limit:
        targets = targets[: args.limit]
    schema = v3_schema() if v3 else V2_SCHEMA
    prompt_version = V3_PROMPT_VERSION if v3 else V2_PROMPT_VERSION
    res_path = V2_DIR / (f"results_v3_{args.variant}.jsonl" if v3 else f"results_{args.variant}.jsonl")
    done = {r["burst_id"] for r in read_jsonl(res_path) if r.get("status") == "ok"}
    round_rows = [r for p in sorted(V2_DIR.glob("results_*.jsonl")) for r in read_jsonl(p)]
    state = {"spent": sum(float(r.get("est_cost_usd", 0.0)) for r in round_rows), "reserved": 0.0, "aborted": False}
    todo = [r for r in targets if r["burst_id"] not in done]
    print(f"[{args.variant}] {len(todo)} to run, {len(done)} done, round spend ${state['spent']:.4f} "
          f"(guard rates, cap ${args.budget:.2f})", flush=True)

    prefix: list[dict[str, Any]] = []
    if shots:
        prefix.append({"type": "text", "text": (
            "Reference examples labeled by an expert reviewer follow. Each shows a clip and the correct JSON "
            "answer. Match the reviewer's labeling policy.")})
        for i, s in enumerate(shots, 1):
            m = v2_media(s)
            if m is None:
                continue
            prefix += [{"type": "text", "text": f"Example {i}:"}, v2_video_item(m[0], m[1], FEWSHOT_FPS),
                       {"type": "text", "text": "Correct answer: " + json.dumps(v2_human_answer(s))}]
        prefix.append({"type": "text", "text": "Now the clip to audit:"})

    lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.concurrency)
    fh = res_path.open("a")
    reserve = RESERVE_PER_CALL_USD * (3 if shots else 1)

    async def one(h: dict[str, Any]) -> None:
        async with sem:
            async with lock:
                if state["spent"] + state["reserved"] + reserve > args.budget:
                    state["aborted"] = True
                    return
                state["reserved"] += reserve
            gcost = 0.0
            sid = sample_id(h["burst_id"])
            try:
                media = v2_media(h)
                if media is None:
                    raise FileNotFoundError("no side MP4 or GIF")
                kind, path = media
                ref_p, hand_p = PANEL[kind]
                prompt = (v3_prompt(kind) if v3 else
                          PROMPT_V2.format(layout=LAYOUT[kind], ref_panel=ref_p, hand_panel=hand_p))
                item = await asyncio.to_thread(v2_video_item, kind, path, FPS)
                kwargs: dict[str, Any] = {
                    "model": MODEL,
                    "input": [{"type": "text", "text": prompt}, *prefix, item,
                              {"type": "text", "text": "Answer for this clip as JSON."}],
                    "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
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
                gcost = guard_cost(in_tok, out_tok)
                row = {
                    "burst_id": h["burst_id"], "sample_id": sid, "variant": args.variant,
                    "prompt_version": prompt_version, "model": MODEL, "thinking_level": args.thinking,
                    "fps": FPS, "media": kind, "media_path": str(path.relative_to(REPO)),
                    "fewshot_ids": [sample_id(s["burst_id"]) for s in shots],
                    "human_label": h["label"], "human_hand": h.get("hand"),
                    "status": "ok" if parsed else "error", "error": "" if parsed else err, "attempts": attempts,
                    "latency_sec": round(latency, 2), "input_tokens": in_tok, "output_tokens": out_tok,
                    "thought_tokens": thought_tok, "est_cost_usd": round(gcost, 6),
                    "est_cost_usd_list": round(list_cost(in_tok, out_tok), 6), "response": parsed,
                }
            except Exception as exc:  # noqa: BLE001
                row = {"burst_id": h["burst_id"], "sample_id": sid, "variant": args.variant, "status": "error",
                       "error": f"{type(exc).__name__}: {str(exc)[:300]}", "est_cost_usd": round(gcost, 6)}
            async with lock:
                state["reserved"] -= reserve
                state["spent"] += gcost
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                r = row.get("response") or {}
                print(f"[{sid}] {row['status']} human={h['label']}/{h.get('hand')} vlm={v2_vlm_label(r) if r else '-'}"
                      f"/{r.get('hand')} conf={r.get('confidence')} in={row.get('input_tokens')} "
                      f"out={row.get('output_tokens')} ${gcost:.4f} round=${state['spent']:.4f} {row.get('error', '')}",
                      flush=True)

    await asyncio.gather(*(one(h) for h in todo))
    fh.close()
    print(f"[{args.variant}] done. round spend ${state['spent']:.4f}{'  ABORTED at cap' if state['aborted'] else ''}")
    return 2 if state["aborted"] else 0


def _prf(pairs: list[tuple[str, str]], cls: str) -> tuple[int, int, int]:
    tp = sum(1 for h, v in pairs if h == cls and v == cls)
    return tp, sum(1 for _, v in pairs if v == cls), sum(1 for h, _ in pairs if h == cls)


def _confusion(pairs: list[tuple[str, str]], title: str) -> list[str]:
    cats = sorted({h for h, _ in pairs} | {v for _, v in pairs})
    conf = Counter(pairs)
    out = [title, "", "| human \\ vlm | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    for h in cats:
        if any(hh == h for hh, _ in pairs):
            out.append(f"| {h} | " + " | ".join(str(conf.get((h, v), "")) for v in cats) + " |")
    return out


def _v2_section(name: str, ok: list[dict[str, Any]], subset: set[str] | None = None) -> list[str]:
    rows = [r for r in ok if subset is None or r["burst_id"] in subset]
    n = len(rows)
    pairs = [(v2_norm_human(r["human_label"]), v2_vlm_label(r["response"])) for r in rows]
    bpairs = [(v2_bucket(h), v2_bucket(v)) for h, v in pairs]
    L = [f"### {name} (n={n})", "",
         (f"- Exact signal agreement: {_pct(sum(h == v for h, v in pairs), n)} (legacy fist/open_palm mapped to "
         "penalty/advantage)"),
         (f"- Agreement with the route-or-drop bucket collapsed (cant_tell, hand_not_visible, ref_not_tracked = route): "
         f"{_pct(sum(h == v for h, v in bpairs), n)}")]
    hp = [(r["human_hand"], r["response"].get("hand", "unknown")) for r in rows
          if r.get("human_hand") in ("armband", "no_armband")]
    L.append(f"- Hand agreement where Kory marked armband/no_armband: {_pct(sum(h == v for h, v in hp), len(hp))}; "
             f"Neon answered unknown on {sum(1 for _, v in hp if v == 'unknown')}")
    hp_known = [(h, v) for h, v in hp if v != "unknown"]
    L.append(f"- Hand agreement when Neon committed to a side: {_pct(sum(h == v for h, v in hp_known), len(hp_known))}")
    hu = [r for r in rows if r.get("human_hand") == "unknown"]
    L.append(f"- Kory hand=unknown: Neon also unknown on {_pct(sum(1 for r in hu if r['response'].get('hand') == 'unknown'), len(hu))}")
    L += ["", "| class | Neon says it: correct / total (precision) | Kory says it: Neon found / total (recall) |",
          "|---|---|---|"]
    for cls in sorted({b for b, _ in bpairs} | {v for _, v in bpairs}):
        tp, npred, ntrue = _prf(bpairs, cls)
        L.append(f"| {cls} | {_pct(tp, npred)} | {_pct(tp, ntrue)} |")
    L += [""] + _confusion(pairs, "Signal confusion (rows = Kory, cols = Neon):") + [""]
    return L


def cmd_report2(args: argparse.Namespace) -> int:
    del args
    variants = {}
    for v, fname in (("zeroshot", "results_zeroshot"), ("fewshot", "results_fewshot"),
                     ("v3_zeroshot", "results_v3_zeroshot")):
        rs = read_jsonl(V2_DIR / f"{fname}.jsonl")
        ok: dict[str, dict[str, Any]] = {}
        for r in rs:
            if r.get("status") == "ok":
                ok[r["burst_id"]] = r
        variants[v] = (rs, list(ok.values()))
    all_rows = [r for rs, _ in variants.values() for r in rs]
    spent = sum(float(r.get("est_cost_usd", 0.0)) for r in all_rows)
    spent_list = sum(float(r.get("est_cost_usd_list", 0.0)) for r in all_rows)
    L = ["# Gemini 4 Neon hand-burst VLM pass v2/v3 (new taxonomy + signaling hand)", "",
         (f"Prompts `{V2_PROMPT_VERSION}` (hand-written gesture text) and `{V3_PROMPT_VERSION}` (gesture text "
          f"generated from {CATALOG.relative_to(REPO)}), model `{MODEL}`, thinking low, inline video at {FPS:g} fps "
          "sampled, high per-frame resolution. Media: pose-tracked side-by-side MP4 where present, else the "
          "stacked GIF. Calibration labels only (latest record per burst, skip excluded). v1 outputs are "
          "untouched in the parent directory."), "",
         "## Cost", "",
         (f"- Round spend: ${spent:.3f} at guard rates ($3/$15 per 1M), ${spent_list:.3f} at list rates "
         "($1.50/$10 per 1M); cap $5.00 at guard rates.")]
    for v, (rs, ok) in variants.items():
        if not ok:
            continue
        c = sum(float(r.get("est_cost_usd", 0.0)) for r in rs)
        cl = sum(float(r.get("est_cost_usd_list", 0.0)) for r in rs)
        lat = sorted(float(r["latency_sec"]) for r in ok)
        L.append(f"- {v}: {len(ok)} ok / {len(rs)} calls, ${c / len(ok):.4f} per burst guard (${cl / len(ok):.4f} "
                 f"list), mean input {sum(r['input_tokens'] for r in ok) // len(ok)} tok, mean output "
                 f"{sum(r['output_tokens'] for r in ok) // len(ok)} tok, latency mean {sum(lat) / len(lat):.1f}s "
                 f"median {lat[len(lat) // 2]:.1f}s; media {dict(Counter(r.get('media') for r in ok))}")
    L += ["", "## Agreement with Kory", ""]
    zs_ok, fs_ok = variants["zeroshot"][1], variants["fewshot"][1]
    if zs_ok:
        L += _v2_section("Zero-shot, all labeled bursts", zs_ok)
    if fs_ok:
        eval_ids = {r["burst_id"] for r in fs_ok}
        L += _v2_section("Zero-shot, few-shot eval subset (examples left out)", zs_ok, eval_ids)
        L += _v2_section(f"Few-shot ({len(FEWSHOT_IDS)} examples: {', '.join(FEWSHOT_IDS)}), examples left out",
                         fs_ok)
    v3_ok = variants["v3_zeroshot"][1]
    if v3_ok:
        v3_ids = {r["burst_id"] for r in v3_ok}
        L += _v2_section("v3 catalog prompt, zero-shot (seeded random subset if budget-capped)", v3_ok)
        L += _v2_section("v2 zero-shot on the same subset as v3", zs_ok, v3_ids)
        both = v3_ids & {r["burst_id"] for r in fs_ok}
        L += _v2_section("v3 catalog zero-shot, intersection with few-shot eval set", v3_ok, both)
        L += _v2_section("v2 few-shot, intersection with v3 subset", fs_ok, both)
        gid = Counter((r["response"].get("gesture_id"), v2_vlm_label(r["response"])) for r in v3_ok)
        L += ["v3 gesture_id usage: " + ", ".join(f"{g}->{s} {c}" for (g, s), c in gid.most_common()), ""]
    best = fs_ok or zs_ok
    L += ["## Disagreements (best variant)", "", "| sample | Kory | Neon | Kory hand | Neon hand | conf | rationale |",
          "|---|---|---|---|---|---|---|"]
    for r in sorted(best, key=lambda x: x["sample_id"]):
        h, v = v2_norm_human(r["human_label"]), v2_vlm_label(r["response"])
        if h != v or (r.get("human_hand") in ("armband", "no_armband") and r["response"].get("hand") != r["human_hand"]):
            rat = str(r["response"].get("rationale", "")).replace("|", "/")[:150]
            L.append(f"| {r['sample_id']} | {r['human_label']} | {v} | {r.get('human_hand')} | "
                     f"{r['response'].get('hand')} | {r['response'].get('confidence')} | {rat} |")
    # Routing simulation on the labeled set
    for title, res in (("v2 few-shot", fs_ok), ("v3 catalog zero-shot", v3_ok)):
        if res:
            L += _routing_table(title, res)
    (V2_DIR / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def _routing_table(title: str, best: list[dict[str, Any]]) -> list[str]:
    L = ["", f"## Routing simulation (labeled set, {title})", "",
         ("Auto-accept when Neon's signal is in the accept set and confidence >= threshold; all else goes to Kory. "
         "Correct = same label as Kory with the route-or-drop bucket collapsed."),
         "", "| accept set | threshold | auto-accepted | accepted correct | Kory load per 1,000 |", "|---|---|---|---|---|"]
    n = len(best)
    definite = (set(V2_SIGNALS) | set(v3_signals())) - {"unreadable"}
    for name, acc_set in (("two/three/advantage/winner_raise", {"two", "three", "advantage", "winner_raise"}),
                          ("two/three/four/advantage/winner_raise", {"two", "three", "four", "advantage", "winner_raise"}),
                          ("all definite signals", definite),
                          ("definite + route bucket (drop)", definite | ROUTE)):
        for thr in (0.8, 0.9, 0.95):
            acc = [r for r in best if v2_bucket(v2_vlm_label(r["response"])) in ({v2_bucket(a) for a in acc_set})
                   and float(r["response"].get("confidence", 0)) >= thr]
            corr = sum(1 for r in acc if v2_bucket(v2_norm_human(r["human_label"])) == v2_bucket(v2_vlm_label(r["response"])))
            L.append(f"| {name} | {thr} | {_pct(len(acc), n)} | {_pct(corr, len(acc))} | "
                     f"{round(1000 * (n - len(acc)) / max(1, n))} |")
    return L


# ============================================================================= prelabel queue
# Pre-label Kory's labeling queue with the recommended setup (v3 catalog prompt + 5 few-shot examples).
# Writes one compact record per clip to prelabels_v1.jsonl (read live by the labeling server) and a full
# audit record (tokens, rationale, media) to prelabels_v1_raw.jsonl.
QUEUE = OUT_DIR / "queue_next300.jsonl"
PRELABELS = OUT_DIR / "prelabels_v1.jsonl"
PRELABELS_RAW = OUT_DIR / "prelabels_v1_raw.jsonl"
PRELABEL_PROMPT_VERSION = "v3_catalog_fewshot5"
PRELABEL_FEWSHOT_FPS = 2.0  # examples sampled slightly sparser than the 2.5 fps study to fit 300 clips in $18
ACCEPT_SIGNALS = {"two", "three", "four", "advantage", "winner_raise"}
LABEL_GESTURE = {"two": "G8", "three": "G9", "four": "G10", "advantage": "G7", "winner_raise": "G12",
                 "penalty": "G4", "deduction": "G11", "dq": "G6"}


def route_for(resp: dict[str, Any], label: str) -> str:
    """Routing rule from the v2/v3 calibration study."""
    conf = float(resp.get("confidence", 0) or 0)
    if (label in ACCEPT_SIGNALS and conf >= 0.9 and resp.get("referee_tracked") and resp.get("hand_visible")
            and resp.get("hand") in ("armband", "no_armband")):
        return "accept"
    if label in ROUTE and conf >= 0.95:
        return "drop"
    return "review"


def short_why(text: str, n: int = 12) -> str:
    words = str(text or "").replace("\n", " ").split()
    return " ".join(words[:n]).rstrip(",;:")


def v3_human_answer(row: dict[str, Any]) -> dict[str, Any]:
    ans = v2_human_answer(row)
    lab = v2_norm_human(row["label"])
    ans["gesture_id"] = LABEL_GESTURE.get(lab, "none")
    ans["why"] = short_why(row.get("comment") or f"Reference label {row['label']}")
    return ans


def prelabel_schema() -> dict[str, Any]:
    schema = v3_schema()
    schema["properties"]["why"] = {"type": "string"}
    schema["required"] = [*schema["required"], "why"]
    return schema


def queue_media(q: dict[str, Any]) -> tuple[str, bytes] | None:
    """Open media at call time (renders are swapped in by atomic rename): side MP4 first, else GIF."""
    sid = safe_id(q["burst_id"])
    root = REPO / (q.get("crops_root") or "")
    sides = [REPO / q["side_mp4"]] if q.get("side_mp4") else []
    sides.append(root / "videos" / f"{sid}_side.mp4")
    for p in sides:
        try:
            return "side", p.read_bytes()
        except OSError:
            continue
    gif = REPO / q["gif"] if q.get("gif") else root / "gifs" / f"{sid}.gif"
    if gif.exists():
        data, _ = gif_to_mp4_b64(gif)
        return "gif", base64.b64decode(data)
    return None


async def cmd_prelabel_async(args: argparse.Namespace) -> int:
    from google import genai
    from rollmetrics.providers.base import parse_json_lenient
    from rollmetrics.providers.gemini_cloud import extract_interaction_text, extract_interaction_usage

    client = genai.Client(api_key=api_key(), http_options={"timeout": 240000})
    queue = sorted(read_jsonl(QUEUE), key=lambda q: q.get("rank", 0))
    queue = [q for q in queue if q["sample_id"] not in FEWSHOT_IDS]
    if args.limit:
        queue = queue[: args.limit]
    done = {r["burst_id"] for r in read_jsonl(PRELABELS)}
    raw_prior = read_jsonl(PRELABELS_RAW)
    state = {"spent": sum(float(r.get("cost_guard", 0.0)) for r in raw_prior), "reserved": 0.0, "aborted": False}
    todo = [q for q in queue if q["burst_id"] not in done]
    print(f"[prelabel] {len(todo)} to run, {len(done)} done, spend ${state['spent']:.4f} (guard, cap "
          f"${args.budget:.2f})", flush=True)

    by_sid = {sample_id(r["burst_id"]): r for r in v2_label_rows()}
    shots = [by_sid[s] for s in FEWSHOT_IDS if s in by_sid]
    prefix: list[dict[str, Any]] = [{"type": "text", "text": (
        "Reference examples labeled by an expert reviewer follow. Each shows a clip and the correct JSON answer. "
        "Match the reviewer's labeling policy.")}]
    for i, s in enumerate(shots, 1):
        m = v2_media(s)
        if m is not None:
            prefix += [{"type": "text", "text": f"Example {i}:"}, v2_video_item(m[0], m[1], PRELABEL_FEWSHOT_FPS),
                       {"type": "text", "text": "Correct answer: " + json.dumps(v3_human_answer(s))}]
    prefix.append({"type": "text", "text": "Now the clip to audit:"})
    schema = prelabel_schema()
    why_note = "\nwhy: the same reason in 12 words or fewer."

    lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.concurrency)
    fh, fraw = PRELABELS.open("a"), PRELABELS_RAW.open("a")
    reserve = 0.08

    async def one(q: dict[str, Any]) -> None:
        async with sem:
            async with lock:
                if state["aborted"] or state["spent"] + state["reserved"] + reserve > args.budget:
                    state["aborted"] = True
                    return
                state["reserved"] += reserve
            gcost, inter, err, latency, kind = 0.0, None, "", 0.0, ""
            in_tok = out_tok = thought_tok = 0
            parsed: dict[str, Any] = {}
            try:
                media = await asyncio.to_thread(queue_media, q)
                if media is None:
                    raise FileNotFoundError("no side MP4 or GIF")
                kind, blob = media
                item = {"type": "video", "data": base64.b64encode(blob).decode("ascii"), "mime_type": "video/mp4",
                        "resolution": "high", "processing": {"type": "static", "fps": FPS, "content_layers": ["frames"]}}
                kwargs: dict[str, Any] = {
                    "model": MODEL,
                    "input": [{"type": "text", "text": v3_prompt(kind) + why_note}, *prefix, item,
                              {"type": "text", "text": "Answer for this clip as JSON."}],
                    "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
                    "generation_config": {"thinking_level": "low"},
                    "store": False,
                }
                for attempt in range(4):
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
                if inter is not None:
                    in_tok, out_tok, thought_tok = extract_interaction_usage(inter)
                    parsed = parse_json_lenient(extract_interaction_text(inter))
                    gcost = guard_cost(in_tok, out_tok)
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {str(exc)[:300]}"
            label = v2_vlm_label(parsed) if parsed else ""
            rec = None
            if parsed:
                rec = {
                    "burst_id": q["burst_id"], "sample_id": q["sample_id"], "signal": label,
                    "hand": parsed.get("hand") if parsed.get("hand") in V2_HANDS else "unknown",
                    "confidence": round(float(parsed.get("confidence", 0) or 0), 3),
                    "gesture_id": parsed.get("gesture_id") or "none", "route": route_for(parsed, label),
                    "why": short_why(parsed.get("why") or parsed.get("rationale", "")), "model": MODEL,
                    "prompt_version": PRELABEL_PROMPT_VERSION, "cost_guard": round(gcost, 6),
                }
            raw = {"rank": q.get("rank"), "burst_id": q["burst_id"], "sample_id": q["sample_id"],
                   "status": "ok" if parsed else "error", "error": "" if parsed else err, "media": kind,
                   "latency_sec": round(latency, 2), "input_tokens": in_tok, "output_tokens": out_tok,
                   "thought_tokens": thought_tok, "cost_guard": round(gcost, 6),
                   "cost_list": round(list_cost(in_tok, out_tok), 6), "response": parsed}
            async with lock:
                state["reserved"] -= reserve
                state["spent"] += gcost
                if rec is not None:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                fraw.write(json.dumps(raw) + "\n")
                fraw.flush()
                print(f"[r{q.get('rank')} {q['sample_id']}] {raw['status']} {kind} {label}/{rec and rec['hand']} "
                      f"conf={rec and rec['confidence']} route={rec and rec['route']} in={in_tok} out={out_tok} "
                      f"${gcost:.4f} total=${state['spent']:.4f} {err if not parsed else ''}", flush=True)

    await asyncio.gather(*(one(q) for q in todo))
    fh.close()
    fraw.close()
    recs = read_jsonl(PRELABELS)
    print(f"[prelabel] done. {len(recs)} prelabels, spend ${state['spent']:.4f} guard"
          f"{'  STOPPED at cost cap' if state['aborted'] else ''}")
    print("route:", dict(Counter(r["route"] for r in recs)))
    print("signal:", dict(Counter(r["signal"] for r in recs).most_common()))
    return 2 if state["aborted"] else 0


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
    r2 = sub.add_parser("run2", help="v2 taxonomy pass over human-labeled calibration bursts")
    r2.add_argument("--variant", default="zeroshot", choices=["zeroshot", "fewshot"])
    r2.add_argument("--prompt", default="v3", choices=["v2", "v3"], help="v3 = official gesture catalog prompt")
    r2.add_argument("--budget", type=float, default=5.00, help="Cap for all v2 calls combined (guard rates)")
    r2.add_argument("--concurrency", type=int, default=5)
    r2.add_argument("--thinking", default="low", choices=["minimal", "low", "medium", "high"])
    r2.add_argument("--limit", type=int, default=0)
    sub.add_parser("report2")
    pl = sub.add_parser("prelabel", help="pre-label the labeling queue (v3 catalog + few-shot), live JSONL")
    pl.add_argument("--budget", type=float, default=18.00, help="Cap for all prelabel calls (guard rates)")
    pl.add_argument("--concurrency", type=int, default=6)
    pl.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "prelabel":
        return asyncio.run(cmd_prelabel_async(args))
    if args.cmd == "run2":
        return asyncio.run(cmd_run2_async(args))
    if args.cmd == "report2":
        return cmd_report2(args)
    if args.cmd == "select":
        return cmd_select(args)
    if args.cmd == "run":
        return asyncio.run(cmd_run_async(args))
    return cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
