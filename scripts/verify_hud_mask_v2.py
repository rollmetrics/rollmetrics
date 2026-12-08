#!/usr/bin/env python3
"""Zero-pixel leakage verification for the v2 (tight) HUD blackout masks on calibration clips.

Two checks per clip, both calibration only (heldout rows are refused):

1. Mask gate on raw frames: sample `--frames` frames evenly across the unmasked factory clip,
   apply the v2 mask (solid #000), then run `assert_frame_leakage_free` against the v2 preset and
   check every original HUD graphic region (score card, athlete rows, clock, division) is pure black.
2. Residual-graphics scan: Apple Vision OCR over the "ring" (the v1 mask area that v2 now exposes,
   with the v2 boxes blacked out) on frames every `--ring-every-sec` seconds. Any score digits,
   clock strings or names that show up in the ring would mean a HUD graphic escaped the v2 boxes.

Usage (calibration snapshot rows only):
  .venv/bin/python scripts/verify_hud_mask_v2.py \
      --dataset knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl \
      --raw-dir <dir of raw.mp4 as <match_id>.mp4> --out knowledge_base/evals/scoreboard_v2/mask_v2/leakage_raw_v2.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from rollmetrics.evals.scoreboard_bench.hud_masks import graphic_regions, mask_boxes_for, register_presets
from rollmetrics.evals.scoreboard_bench.labeler import _get_macos_vision_ocr_bin
from rollmetrics.evals.scoreboard_bench.masking import (
    assert_frame_leakage_free,
    assert_regions_black,
    mask_frame_scoreboard,
)
from rollmetrics.evals.scoreboard_bench.schema import ScoreboardLeakageError

TEMPLATES = REPO / "knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json"
RING = (0.0, 0.0, 0.72, 0.22)  # superset of the v1 top-split mask band
CLOCK_RE = re.compile(r"\d{1,2}\s*[:.]\s*\d{2}")
DIGIT_RE = re.compile(r"\d")


def _sample_frames(path: Path, n: int, every_sec: float | None = None) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if every_sec:
        idxs = list(range(int(fps * 1.0), max(1, total - 1), max(1, round(every_sec * fps))))
    else:
        idxs = [int(total * (k + 0.5) / n) for k in range(n)]
    out: list[tuple[float, np.ndarray]] = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if ok:
            out.append((fi / fps, bgr))
    cap.release()
    return out


def _ring_image(bgr: np.ndarray, v2_boxes: list[Any]) -> np.ndarray:
    h, w = bgr.shape[:2]
    img = bgr.copy()
    for b in v2_boxes:
        x0, y0, x1, y1 = b.to_pixel_rect(w, h)
        img[y0:y1, x0:x1] = 0
    rx1, ry1 = round(RING[2] * w), round(RING[3] * h)
    ring = img[:ry1, :rx1]
    scale = 1280.0 / w
    return cv2.resize(ring, None, fx=scale * 1.5, fy=scale * 1.5, interpolation=cv2.INTER_CUBIC)


def verify_clip(row: dict[str, Any], raw: Path, cfg: dict[str, Any], frames: int, ring_every: float,
                ring_dir: Path) -> dict[str, Any]:
    fam = row["hud_template"]
    preset_v2 = f"{fam}@v2"
    graphics = list(graphic_regions(cfg).values())
    v2_boxes = mask_boxes_for(cfg, "v2")
    res: dict[str, Any] = {"match_id": row["match_id"], "video_id": row["video_id"], "family": fam,
                           "frames_checked": 0, "failures": [], "ring_frames": []}
    for t, bgr in _sample_frames(raw, frames):
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        masked = mask_frame_scoreboard(img, preset_name=fam, mask_version="v2")
        try:
            # allow_codec_luma_floor=0: the frame is masked in memory, so every pixel must be exactly 0.
            assert_frame_leakage_free(masked, preset_name=preset_v2, allow_codec_luma_floor=0.0)
            assert_regions_black(masked, graphics, inset_px=0, max_luma=0.0)
        except ScoreboardLeakageError as exc:
            res["failures"].append({"t": round(t, 2), "error": str(exc)[:240]})
        res["frames_checked"] += 1
    for t, bgr in _sample_frames(raw, 0, every_sec=ring_every):
        p = ring_dir / f"{row['match_id']}_{t:08.2f}.png"
        cv2.imwrite(str(p), _ring_image(bgr, v2_boxes))
        res["ring_frames"].append(str(p))
    return res


def _ocr(paths: list[str], vision_bin: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for i in range(0, len(paths), 64):
        chunk = paths[i:i + 64]
        proc = subprocess.run([str(vision_bin), *chunk], capture_output=True, text=True, timeout=600, check=False)
        for item in json.loads(proc.stdout or "[]"):
            out[str(item.get("path"))] = item.get("tokens", [])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True, help="Local dir of <match_id>.mp4 unmasked factory clips")
    ap.add_argument("--families", default="ibjjf_hud,cbjj_hud")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--ring-every-sec", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    templates = json.loads(TEMPLATES.read_text())["templates"]
    register_presets(templates, "v2", suffix_version=True)
    register_presets(templates, "v1")
    fams = {f for f in args.families.split(",") if f}
    rows = [json.loads(x) for x in args.dataset.read_text().splitlines() if x.strip()]
    if any(r.get("split") == "heldout" for r in rows):
        raise SystemExit("Refusing to verify heldout rows: calibration only until the final one-shot gate.")
    rows = [r for r in rows if r["hud_template"] in fams]

    vision_bin = _get_macos_vision_ocr_bin()
    with tempfile.TemporaryDirectory(prefix="rm_ring_") as td:
        ring_dir = Path(td)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda r: verify_clip(r, args.raw_dir / f"{r['match_id']}.mp4",
                                                          templates[r["hud_template"]], args.frames,
                                                          args.ring_every_sec, ring_dir), rows))
        all_ring = [p for r in results for p in r["ring_frames"]]
        tokens: dict[str, list[dict[str, Any]]] = {}
        if vision_bin:
            chunks = [all_ring[i:i + 512] for i in range(0, len(all_ring), 512)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                for part in pool.map(lambda c: _ocr(c, vision_bin), chunks):
                    tokens.update(part)
        by_video_tok: dict[str, Counter[str]] = defaultdict(Counter)
        flagged: list[dict[str, Any]] = []
        for r in results:
            n_tok = 0
            for p in r["ring_frames"]:
                for tok in tokens.get(p, []):
                    txt = str(tok.get("text", "")).strip()
                    if not txt:
                        continue
                    n_tok += 1
                    by_video_tok[r["video_id"]][txt] += 1
                    if CLOCK_RE.search(txt) or DIGIT_RE.search(txt):
                        flagged.append({"match_id": r["match_id"], "frame": Path(p).name, "text": txt,
                                        "x": tok.get("x"), "y": tok.get("y"), "conf": tok.get("conf")})
            r["ring_frames_scanned"] = len(r["ring_frames"])
            r["ring_tokens"] = n_tok
            del r["ring_frames"]
        if flagged:
            keep = args.out.parent / "ring_flagged"
            keep.mkdir(parents=True, exist_ok=True)
            for f in flagged[:400]:
                src = ring_dir / f["frame"]
                if src.exists():
                    (keep / f["frame"]).write_bytes(src.read_bytes())

    summary = {
        "mask_version": "v2",
        "clips": len(results),
        "frames_masked_and_checked": sum(r["frames_checked"] for r in results),
        "mask_gate_failures": sum(len(r["failures"]) for r in results),
        "ring_frames_ocr_scanned": sum(r["ring_frames_scanned"] for r in results),
        "ring_ocr_available": bool(vision_bin),
        "ring_tokens_total": sum(r["ring_tokens"] for r in results),
        "ring_digit_tokens": len(flagged),
        "ring_tokens_by_video": {v: dict(c.most_common(25)) for v, c in by_video_tok.items()},
        "ring_digit_flags": flagged[:400],
        "per_clip": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_clip", "ring_digit_flags", "ring_tokens_by_video")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
