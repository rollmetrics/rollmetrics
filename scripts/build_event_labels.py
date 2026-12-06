#!/usr/bin/env python3
"""Densifies HUD ground truth into atomic, sub-second score-change events (training labels only).

The factory timeline was OCR-sampled at 0.5 fps, so each change is only known to within 2s and
quick sequences (pass then mount) were merged into one +7 jump. This re-reads the unmasked
raw.mp4 HUD at 8 fps around every known change with local Apple Vision OCR ($0.00), finds the
exact change instant, and splits merged jumps when an intermediate HUD state is visible.

Strictly calibration/train splits. Inference never sees the HUD.

Output: knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl
  {match_id, hud_template, kind: points|advantage|penalty, side, value, hud_t, hud_t_coarse,
   merged, split_from, ocr_support}
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from factory_segment_and_label import (  # noqa: E402
    DEFAULT_TEMPLATES_PATH,
    load_hud_templates,
    run_vision_ocr_over_crops,
)

DATASET = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"
OUT = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl"
LEGAL = (2, 3, 4)


def _extract_crops(raw_mp4: Path, hud_box: Any, t0: float, t1: float, fps: float, out_dir: Path) -> list[tuple[float, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cw, ch = hud_box.x1 - hud_box.x0, hud_box.y1 - hud_box.y0
    vf = (
        f"fps={fps:.3f},"
        f"crop=w='trunc(iw*{cw:.4f}/2)*2':h='trunc(ih*{ch:.4f}/2)*2':"
        f"x='trunc(iw*{hud_box.x0:.4f}/2)*2':y='trunc(ih*{hud_box.y0:.4f}/2)*2',scale=iw*2:ih*2"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{t1 - max(0.0, t0):.3f}",
         "-i", str(raw_mp4), "-vf", vf, "-q:v", "2", str(out_dir / "c_%05d.jpg")],
        check=True, capture_output=True, timeout=300,
    )
    files = sorted(out_dir.glob("c_*.jpg"))
    return [(round(max(0.0, t0) + i / fps, 3), p) for i, p in enumerate(files)]


def _stable_states(readings: list[Any], key: str, min_run: int = 3) -> list[tuple[float, int]]:
    """Returns [(first_t, value)] for each value held for >= min_run consecutive valid readings."""
    vals = [(r.t_sec, getattr(r, key)) for r in readings if getattr(r, key) is not None]
    out: list[tuple[float, int]] = []
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1][1] == vals[i][1]:
            j += 1
        if (j - i + 1) >= min_run and (not out or out[-1][1] != vals[i][1]):
            out.append((vals[i][0], int(vals[i][1])))
        i = j + 1
    return out


def densify_bout(row: dict[str, Any], tmpl: dict[str, Any], fps: float, workdir: Path) -> list[dict[str, Any]]:
    mid = row["match_id"]
    off = float(row.get("start_sec", 0.0))
    evs = [g for g in (row["ground_truth"].get("timeline_events") or [])]
    if not evs:
        return []
    raw_uri = row.get("gcs_raw_uri") or f"gs://rollmetrics-ibjjf-vault/factory_clips/{mid}/raw.mp4"
    raw_mp4 = workdir / f"{mid}.mp4"
    subprocess.run(["gcloud", "storage", "cp", raw_uri, str(raw_mp4)], check=True, capture_output=True, timeout=600)
    out: list[dict[str, Any]] = []
    try:
        for ei, g in enumerate(evs):
            t_c = float(g["video_sec"]) - off
            side = g.get("athlete") or g.get("side")
            sa = g["score_after"]
            pts_key = "pts_a" if side == "A" else "pts_b"
            pts_after = int(sa[pts_key])
            delta = int(g.get("pts_delta", 0))
            pts_before = pts_after - delta
            merged = delta > 0 and delta not in LEGAL
            span = 12.0 if merged else 4.5
            crops = _extract_crops(raw_mp4, tmpl["hud_box"], t_c - span, t_c + 1.0, fps, workdir / f"{mid}_{ei}")
            readings = run_vision_ocr_over_crops(crops, tmpl, workers=4) if crops else []
            states = _stable_states(readings, pts_key)
            base = {"match_id": mid, "hud_template": row.get("hud_template"), "side": side, "hud_t_coarse": round(t_c, 2)}
            if delta > 0:
                # exact instant the post-event score first appears stably
                t_after = next((t for t, v in states if v == pts_after), None)
                inter = [(t, v) for t, v in states if pts_before < v < pts_after]
                if merged and inter:
                    prev_v = pts_before
                    for t, v in inter + [(t_after if t_after is not None else t_c, pts_after)]:
                        step = v - prev_v
                        out.append({**base, "kind": "points", "value": step, "hud_t": round(t, 2), "merged": step not in LEGAL,
                                    "split_from": delta, "ocr_support": len(readings)})
                        prev_v = v
                else:
                    out.append({**base, "kind": "points", "value": delta, "hud_t": round(t_after if t_after is not None else t_c, 2),
                                "merged": merged, "split_from": None, "ocr_support": len(readings),
                                "refined": t_after is not None})
            if int(g.get("adv_delta", 0)) != 0:
                out.append({**base, "kind": "advantage", "value": int(g["adv_delta"]), "hud_t": round(t_c, 2), "merged": False})
            if int(g.get("pen_delta", 0)) != 0:
                out.append({**base, "kind": "penalty", "value": int(g["pen_delta"]), "hud_t": round(t_c, 2), "merged": False})
    finally:
        raw_mp4.unlink(missing_ok=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--max-bouts", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    templates = load_hud_templates(DEFAULT_TEMPLATES_PATH)
    rows = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("split") != "heldout" and (r["ground_truth"].get("timeline_events") or [])]
    if args.max_bouts:
        rows = rows[: args.max_bouts]
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rm_dense_hud_") as td, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(densify_bout, r, templates[r["hud_template"]], args.fps, Path(td)): r["match_id"] for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            mid = futs[fut]
            try:
                evs = fut.result()
                results.extend(evs)
                print(f"[{i}/{len(rows)}] {mid}: {len(evs)} atomic events", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{i}/{len(rows)}] {mid}: FAILED {exc}", flush=True)
    results.sort(key=lambda e: (e["match_id"], e["hud_t"]))
    args.out.write_text("".join(json.dumps(e) + "\n" for e in results))
    pts = [e for e in results if e["kind"] == "points"]
    print(f"wrote {len(results)} events ({len(pts)} point events, refined={sum(1 for e in pts if e.get('refined') or e.get('split_from'))}, "
          f"split={sum(1 for e in pts if e.get('split_from'))}, still_merged={sum(1 for e in pts if e['merged'])}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
