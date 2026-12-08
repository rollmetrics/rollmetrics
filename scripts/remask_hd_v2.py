#!/usr/bin/env python3
"""Re-masks HD factory clips with a versioned HUD mask (default v2: tight score card + clock strip boxes).

Same source and encode settings as `upgrade_v22_cal_to_hd.py` (the v1 HD clips): full-stream
`yt-dlp` download (137/299/136/298 <=1080p), per-bout `create_masked_video_clip` (ffmpeg drawbox,
solid #000, libx264 veryfast crf 23, yuv420p, native 1080/720 height), so only the mask changes.

Per bout, before upload, the rendered MP4 must pass the zero-pixel leakage gate on `--verify-frames`
frames sampled evenly across the clip: `assert_frame_leakage_free` on the versioned preset (score card
crop + every mask box, 8 px codec inset) plus `assert_regions_black` on every original HUD graphic
region (score card, both athlete rows, clock, division). Failing bouts are never uploaded.

Outputs:
  gs://rollmetrics-ibjjf-vault/factory_clips_hd/<match_id>/masked_v2.mp4
  <out manifest>: rows identical to the source manifest except `gcs_masked_uri` (v2 rows point to
  masked_v2.mp4, previous URI kept in `gcs_masked_uri_v1`) plus a `mask_version` field on every row.
  <report>.jsonl: one verification record per bout.

Calibration (default):
  .venv/bin/python scripts/remask_hd_v2.py
Heldout (final one-shot gate ONLY; do not run while tuning):
  .venv/bin/python scripts/remask_hd_v2.py --split heldout --final-gate \
      --src knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset.jsonl \
      --out knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_heldout.jsonl \
      --families all --report knowledge_base/evals/scoreboard_v2/mask_v2/remask_heldout_report.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.evals.scoreboard_bench.hud_masks import (
    graphic_regions,
    register_presets,
    versioned_preset_name,
)
from rollmetrics.evals.scoreboard_bench.masking import (
    assert_frame_leakage_free,
    assert_regions_black,
    create_masked_video_clip,
)
from rollmetrics.evals.scoreboard_bench.schema import ScoreboardLeakageError

SNAP = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "snapshots"
TEMPLATES_PATH = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "factory_staging" / "hud_templates.json"
COOKIES_PATH = REPO_ROOT / "data" / "runtime" / "youtube_cookies.txt"
GCS_HD_PREFIX = "gs://rollmetrics-ibjjf-vault/factory_clips_hd"
YT_FORMAT = "137/299/136/298/bestvideo[height<=1080][ext=mp4]/best[height<=1080]"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = (
        f"/opt/homebrew/bin:/opt/homebrew/share/google-cloud-sdk/bin:"
        f"{Path.home() / 'google-cloud-sdk/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    )
    return env


def _probe_height(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap.release()
    return 1080 if h >= 960 else (720 if h >= 640 else 480)


def masked_filename(mask_version: str) -> str:
    return "masked.mp4" if mask_version == "v1" else f"masked_{mask_version}.mp4"


def row_mask_version(row: dict[str, Any], templates: dict[str, Any], requested: str) -> str:
    """Requested version when the template defines boxes for it, else v1 (e.g. Smoothcomp bottom bars)."""
    if requested == "v1":
        return "v1"
    cfg = templates.get(str(row.get("hud_template")), {})
    return requested if cfg.get(f"mask_boxes_{requested}") else "v1"


def verify_rendered(mp4: Path, preset_key: str, graphics: list[Any], n_frames: int) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(mp4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    checked, failures = 0, []
    for k in range(n_frames):
        fi = int(total * (k + 0.5) / n_frames)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok:
            failures.append({"frame": fi, "error": "decode failed"})
            continue
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        try:
            assert_frame_leakage_free(img, preset_name=preset_key)
            assert_regions_black(img, graphics)
        except ScoreboardLeakageError as exc:
            failures.append({"frame": fi, "t": round(fi / fps, 2), "error": str(exc)[:240]})
        checked += 1
    cap.release()
    return {"frames_checked": checked, "failures": failures, "width": width, "height": height,
            "n_frames": total, "fps": round(fps, 3), "duration_sec": round(total / fps, 2) if fps else 0.0}


def _gcs(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["gcloud", "storage", *args], env=_env(), capture_output=True, check=False)


def _list_existing(names: set[str]) -> set[str]:
    done: set[str] = set()
    for name in names:
        proc = _gcs(["ls", f"{GCS_HD_PREFIX}/**/{name}"])
        for line in (proc.stdout or b"").decode().splitlines():
            parts = line.strip().split("/")
            if len(parts) >= 2 and parts[-1] == name:
                done.add(parts[-2])
    return done


def align_check(v2_mp4: Path, v1_uri: str, cfg_v1_boxes: list[Any], work: Path) -> dict[str, Any]:
    """Mean abs pixel diff between v1 and v2 renders outside the v1 mask (same source and timing => ~codec noise)."""
    v1_local = work / f"_align_{v2_mp4.stem}_v1.mp4"
    if _gcs(["cp", v1_uri, str(v1_local)]).returncode != 0:
        return {"ok": False, "error": "v1 download failed"}
    try:
        diffs = []
        caps = [cv2.VideoCapture(str(v1_local)), cv2.VideoCapture(str(v2_mp4))]
        n = int(min(c.get(cv2.CAP_PROP_FRAME_COUNT) for c in caps))
        for k in (0.2, 0.5, 0.8):
            frames = []
            for c in caps:
                c.set(cv2.CAP_PROP_POS_FRAMES, int(n * k))
                frames.append(c.read()[1])
            if any(f is None for f in frames) or frames[0].shape != frames[1].shape:
                return {"ok": False, "error": "frame shape mismatch"}
            h, w = frames[0].shape[:2]
            keep = np.ones((h, w), dtype=bool)
            for b in cfg_v1_boxes:
                x0, y0, x1, y1 = b.to_pixel_rect(w, h)
                keep[y0:y1, x0:x1] = False
            d = np.abs(frames[0].astype(np.int16) - frames[1].astype(np.int16)).mean(axis=2)
            diffs.append(float(d[keep].mean()))
        for c in caps:
            c.release()
        return {"ok": max(diffs) < 4.0, "mean_abs_diff_outside_v1": [round(x, 3) for x in diffs]}
    finally:
        v1_local.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SNAP / "v2.2" / "dataset_hd_cal.jsonl")
    ap.add_argument("--out", type=Path, default=SNAP / "v2.3" / "dataset_hd_cal.jsonl")
    ap.add_argument("--report", type=Path, default=REPO_ROOT / "knowledge_base/evals/scoreboard_v2/mask_v2/remask_cal_report.jsonl")
    ap.add_argument("--split", choices=["calibration", "heldout"], default="calibration")
    ap.add_argument("--final-gate", action="store_true", help="Required for --split heldout (one-shot final gate)")
    ap.add_argument("--families", default="ibjjf_hud,cbjj_hud", help="Comma list or 'all'")
    ap.add_argument("--mask-version", default="v2")
    ap.add_argument("--verify-frames", type=int, default=12)
    ap.add_argument("--stream-workers", type=int, default=2)
    ap.add_argument("--encode-workers", type=int, default=2)
    ap.add_argument("--align-checks-per-stream", type=int, default=1)
    ap.add_argument("--only-video", default="", help="Optional comma list of video_ids (debug)")
    ap.add_argument("--manifest-only", action="store_true", help="Rebuild the output manifest from the report")
    args = ap.parse_args()

    if args.split == "heldout" and not args.final_gate:
        raise SystemExit("Heldout re-masking is reserved for the final one-shot gate: pass --final-gate explicitly.")

    templates = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))["templates"]
    register_presets(templates, "v1")
    register_presets(templates, args.mask_version, suffix_version=True)

    src_rows = [json.loads(x) for x in args.src.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.split == "calibration":
        if any(r.get("split") == "heldout" for r in src_rows):
            raise SystemExit("Calibration run refuses a source manifest that contains heldout rows.")
        rows = src_rows
    else:
        rows = [r for r in src_rows if r.get("split") == "heldout"]
    fams = set(templates) if args.families == "all" else {f for f in args.families.split(",") if f}
    only = {v for v in args.only_video.split(",") if v}
    def wanted(r: dict[str, Any]) -> bool:
        if r["hud_template"] not in fams or (only and r["video_id"] not in only):
            return False
        # Calibration keeps v1 clips for templates without v2 boxes; heldout renders every row once.
        return args.split == "heldout" or row_mask_version(r, templates, args.mask_version) != "v1"

    todo_rows = [r for r in rows if wanted(r)]

    args.report.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    passed: dict[str, dict[str, Any]] = {}
    if args.report.exists():
        for x in args.report.read_text().splitlines():
            if x.strip():
                rec = json.loads(x)
                if rec.get("uploaded"):
                    passed[rec["match_id"]] = rec

    def write_manifest() -> None:
        out_lines = []
        for r in rows:
            rc = dict(r)
            rec = passed.get(str(rc["match_id"]))
            if rec:
                if rec["mask_version"] != "v1" or args.split == "heldout":
                    rc["gcs_masked_uri_v1"] = rc.get("gcs_masked_uri")
                rc["gcs_masked_uri"] = rec["gcs_uri"]
                rc["hd_height"] = rec["height"]
                rc["mask_version"] = rec["mask_version"]
            else:
                rc["mask_version"] = "v1"
            out_lines.append(json.dumps(rc))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    if args.manifest_only:
        write_manifest()
        return 0

    names = {masked_filename(row_mask_version(r, templates, args.mask_version)) for r in todo_rows}
    existing = _list_existing(names)
    pending = [r for r in todo_rows if not (r["match_id"] in passed and r["match_id"] in existing)]
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pending:
        by_vid[str(r["video_id"])].append(r)
    print(f"[remask] split={args.split} mask={args.mask_version}: {len(todo_rows)} target bouts, "
          f"{len(todo_rows) - len(pending)} already verified+uploaded, {len(pending)} pending across {len(by_vid)} streams",
          flush=True)
    t0 = time.perf_counter()

    def record(rec: dict[str, Any]) -> None:
        with lock:
            with args.report.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if rec.get("uploaded"):
                passed[rec["match_id"]] = rec
            write_manifest()

    with tempfile.TemporaryDirectory(prefix="rm_remask_") as tmp_s:
        tmp_root = Path(tmp_s)

        def process_bout(r: dict[str, Any], stream: Path, height: int, work: Path, do_align: bool) -> None:
            mid = str(r["match_id"])
            mv = row_mask_version(r, templates, args.mask_version)
            fam = str(r["hud_template"])
            preset_key = versioned_preset_name(fam, mv) if mv != "v1" else fam
            dst = work / f"{mid}_{mv}.mp4"
            rec: dict[str, Any] = {"match_id": mid, "video_id": r["video_id"], "family": fam, "mask_version": mv,
                                   "uploaded": False}
            try:
                create_masked_video_clip(src_video=stream, start_sec=float(r["start_sec"]), end_sec=float(r["end_sec"]),
                                         dst_video=dst, preset_name=preset_key, target_height=height)
                ver = verify_rendered(dst, preset_key, list(graphic_regions(templates[fam]).values()), args.verify_frames)
                rec.update(ver)
                expect_h = int(r.get("hd_height") or height)
                rec["height_matches_v1"] = ver["height"] == expect_h
                if do_align and r.get("gcs_masked_uri"):
                    from rollmetrics.evals.scoreboard_bench.hud_masks import mask_boxes_for

                    rec["align_check"] = align_check(dst, str(r["gcs_masked_uri"]), mask_boxes_for(templates[fam], "v1"), work)
                if not ver["failures"] and ver["frames_checked"] >= args.verify_frames:
                    uri = f"{GCS_HD_PREFIX}/{mid}/{masked_filename(mv)}"
                    if _gcs(["cp", str(dst), uri]).returncode == 0:
                        rec.update({"uploaded": True, "gcs_uri": uri, "bytes": dst.stat().st_size})
            except Exception as exc:  # noqa: BLE001
                rec["error"] = str(exc)[:300]
            finally:
                dst.unlink(missing_ok=True)
            record(rec)
            print(f"  [{'OK' if rec['uploaded'] else 'FAIL'}] {mid} {mv} {rec.get('height')}p "
                  f"frames={rec.get('frames_checked')} fails={len(rec.get('failures', []))} "
                  f"{rec.get('align_check', '')} {rec.get('error', '')}", flush=True)

        def process_stream(vid: str) -> None:
            bouts = sorted(by_vid[vid], key=lambda r: float(r["start_sec"]))
            s_dir = tmp_root / vid
            s_dir.mkdir(parents=True, exist_ok=True)
            yt = ["yt-dlp", "-f", YT_FORMAT, "--concurrent-fragments", "8"]
            if COOKIES_PATH.is_file():
                shutil.copy(COOKIES_PATH, s_dir / "cookies.txt")
                yt.extend(["--cookies", str(s_dir / "cookies.txt")])
            stream = s_dir / f"stream_{vid}.mp4"
            ts = time.perf_counter()
            print(f"  [DL START] {vid} ({len(bouts)} bouts)", flush=True)
            proc = subprocess.run([*yt, "-o", str(stream), f"https://www.youtube.com/watch?v={vid}"],
                                  env=_env(), capture_output=True, check=False)
            if proc.returncode != 0 or not stream.is_file():
                print(f"  [WARN] {vid} download failed: {(proc.stderr or b'').decode(errors='ignore')[-300:]}", flush=True)
                for r in bouts:
                    record({"match_id": r["match_id"], "video_id": vid, "family": r["hud_template"],
                            "mask_version": row_mask_version(r, templates, args.mask_version), "uploaded": False,
                            "error": "stream download failed"})
                shutil.rmtree(s_dir, ignore_errors=True)
                return
            height = _probe_height(stream)
            print(f"  [DL DONE] {vid} {height}p {stream.stat().st_size / 1e9:.2f} GB in {time.perf_counter() - ts:.0f}s", flush=True)
            with ThreadPoolExecutor(max_workers=args.encode_workers) as pool:
                futs = [pool.submit(process_bout, r, stream, height, s_dir, i < args.align_checks_per_stream)
                        for i, r in enumerate(bouts)]
                for f in futs:
                    f.result()
            shutil.rmtree(s_dir, ignore_errors=True)
            print(f"  [STREAM DONE] {vid}", flush=True)

        order = sorted(by_vid, key=lambda v: len(by_vid[v]))
        with ThreadPoolExecutor(max_workers=args.stream_workers) as pool:
            list(pool.map(process_stream, order))

    write_manifest()
    n_ok = sum(1 for r in todo_rows if r["match_id"] in passed)
    print(f"[remask] COMPLETE: {n_ok}/{len(todo_rows)} verified+uploaded in {(time.perf_counter() - t0) / 60:.1f}m "
          f"-> {args.out}", flush=True)
    return 0 if n_ok == len(todo_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
