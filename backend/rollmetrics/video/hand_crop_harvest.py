"""GPU referee hand-crop harvester around HUD-labeled scoring windows (training data, $0.00).

For every bout in the shard:
  - positive windows: [hud_t - 16s, hud_t + 2s] around each atomic +2/+3/+4 HUD event
  - advantage windows: same span around advantage events
  - quiet windows: up to 3 random 6s spans with no HUD change within +/-20s
Runs YOLO11s-Pose (batched, FP16) + center-referee isolation + RTMW-133 at 8 fps over the
union of windows, and saves a native-resolution square crop of the signaling hand whenever
the referee's wrist is above the shoulder line. Writes per-bout JSONL metadata + a tar of crops.

Labels come only from calibration/train HUD timelines; inference never uses this module.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from rollmetrics.video.cv_batch_job import _gcs_cp, _gcs_exists, select_shard_items
from rollmetrics.video.cv_referee_cascade import (
    _laplacian_var_bgr,
    crop_referee_for_wholebody,
    isolate_center_referee_coco17,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture

POS_PRE, POS_POST = 16.0, 2.0
QUIET_LEN, QUIET_GUARD = 6.0, 20.0


def build_windows(row: dict[str, Any], events: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    dur = float(row.get("duration_sec") or 0.0)
    if row.get("_scan"):
        # Unlabeled venue scan (no HUD timeline): whole clip, crops kept for human labeling / self-training.
        return [{"type": "scan", "value": 0, "side": None, "hud_t": None, "t0": 0.0, "t1": dur}] if dur > 0 else []
    wins: list[dict[str, Any]] = []
    for e in events:
        if e["kind"] == "points" and e["value"] in (2, 3, 4) and not e.get("merged"):
            wtype = "pos"
        elif e["kind"] == "advantage":
            wtype = "adv"
        else:
            continue
        t = float(e["hud_t"])
        wins.append({"type": wtype, "value": int(e["value"]), "side": e.get("side"), "hud_t": t,
                     "t0": max(0.0, t - POS_PRE), "t1": min(dur, t + POS_POST)})
    change_ts = [float(e["hud_t"]) for e in events]
    cands = [s for s in np.arange(8.0, max(8.0, dur - QUIET_LEN - 4.0), 3.0)
             if all(abs(s - c) > QUIET_GUARD and abs(s + QUIET_LEN - c) > QUIET_GUARD for c in change_ts)]
    rng.shuffle(cands)
    for s in cands[:3]:
        wins.append({"type": "quiet", "value": 0, "side": None, "hud_t": None, "t0": float(s), "t1": float(s) + QUIET_LEN})
    return wins


def _frame_times(wins: list[dict[str, Any]], fps: float) -> list[tuple[float, int]]:
    """Returns sorted unique (t, window_index) sample times across all windows."""
    out: dict[float, int] = {}
    for wi, w in enumerate(wins):
        for t in np.arange(w["t0"], w["t1"], 1.0 / fps):
            out.setdefault(round(float(t), 3), wi)
    return sorted((t, wi) for t, wi in out.items())


def harvest_bout(
    row: dict[str, Any],
    events: list[dict[str, Any]],
    mp4: Path,
    *,
    yolo: Any,
    rtmw: Any,
    device: str,
    out_dir: Path,
    fps: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    import cv2

    if row.get("_scan") and not row.get("duration_sec"):
        cap0 = cv2.VideoCapture(str(mp4))
        n0, f0 = cap0.get(cv2.CAP_PROP_FRAME_COUNT) or 0, cap0.get(cv2.CAP_PROP_FPS) or 30.0
        cap0.release()
        row = {**row, "duration_sec": float(n0) / float(f0) if f0 else 0.0}
    wins = build_windows(row, events, rng)
    if not wins:
        return []
    times = _frame_times(wins, fps)
    cap = cv2.VideoCapture(str(mp4))
    nfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    use_half = device.startswith("cuda")
    recs: list[dict[str, Any]] = []
    prev_center: tuple[float, float] | None = None
    last_t = -99.0
    cur_f = -1
    batch: list[tuple[float, int, np.ndarray]] = []
    tracks: dict[int, dict[str, Any]] = {}
    next_tid = [1]

    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return float(inter / ua) if ua > 0 else 0.0

    def _assign_tracks(boxes: np.ndarray, t: float) -> list[int]:
        """Greedy IoU tracker (gap-tolerant up to 1.5s) giving each person box a persistent id."""
        live = {k: v for k, v in tracks.items() if t - v["t"] <= 1.5}
        pairs = sorted(((_iou(b, v["box"]), bi, k) for bi, b in enumerate(boxes) for k, v in live.items()), reverse=True)
        ids = [0] * len(boxes)
        used_b: set[int] = set()
        used_k: set[int] = set()
        for iou, bi, k in pairs:
            if iou < 0.25 or bi in used_b or k in used_k:
                continue
            ids[bi] = k
            used_b.add(bi)
            used_k.add(k)
        for bi in range(len(boxes)):
            if ids[bi] == 0:
                ids[bi] = next_tid[0]
                next_tid[0] += 1
            tracks[ids[bi]] = {"box": boxes[bi], "t": t}
        return ids

    def _flush() -> None:
        nonlocal prev_center, last_t
        if not batch:
            return
        frames = [b[2] for b in batch]
        w = frames[0].shape[1]
        ys = yolo.predict(frames, imgsz=1280 if w >= 1200 else 960, conf=0.30, half=use_half, device=device, verbose=False)
        for (t, wi, bgr), y in zip(batch, ys, strict=False):
            if t - last_t > 3.0:
                prev_center = None
            last_t = t
            if y.boxes is None or y.keypoints is None or len(y.boxes) == 0:
                continue
            h, w2 = bgr.shape[:2]
            boxes_np = y.boxes.xyxy.cpu().numpy()
            tids = _assign_tracks(boxes_np, t)
            picked = isolate_center_referee_coco17(
                boxes_np, y.keypoints.xy.cpu().numpy(), y.keypoints.conf.cpu().numpy(), w2, h,
                prev_center=prev_center, frame_bgr=bgr, boxes_conf=y.boxes.conf.cpu().numpy(),
            )
            if picked is None:
                continue
            ref_idx, rbox, kp17 = picked
            ref_tid = int(tids[ref_idx]) if 0 <= ref_idx < len(tids) else -1
            win = wins[wi]
            recs.append({"kind": "frame", "match_id": row["match_id"], "t": round(t, 3), "win_idx": wi,
                         "win_type": win["type"], "ref_track": ref_tid,
                         "ref_h_frac": round(float(rbox[3] - rbox[1]) / h, 3),
                         "ref_cx": round(float(0.5 * (rbox[0] + rbox[2])) / w2, 3)})
            prev_center = (0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3]))
            rcrop, (ox, oy, _, _), lbox = crop_referee_for_wholebody(bgr, rbox, kp17=kp17)
            k_all, s_all = rtmw.pose_model(rcrop, bboxes=[lbox])
            if not len(k_all):
                continue
            kp, sc = k_all[0], s_all[0]
            torso = max(20.0, abs(0.5 * (kp[11, 1] + kp[12, 1]) - 0.5 * (kp[5, 1] + kp[6, 1])))
            sh_w = max(10.0, float(np.hypot(*(kp[5] - kp[6]))))
            nose = kp[0]
            for arm, (wi_k, sh_k, el_k, hs, he) in {"left": (9, 5, 7, 91, 112), "right": (10, 6, 8, 112, 133)}.items():
                wr_up = float((kp[sh_k, 1] - kp[wi_k, 1]) / torso)
                if wr_up < 0.10 or sc[wi_k] < 0.30:
                    continue
                hxy = kp[hs:he]
                hsc = sc[hs:he]
                good = hxy[hsc > 0.25] if (hsc > 0.25).sum() >= 5 else np.vstack([kp[wi_k], kp[wi_k] + 0.45 * (kp[wi_k] - kp[el_k])])
                span = float(max(np.ptp(good[:, 0]), np.ptp(good[:, 1]), 1.0))
                fore = float(np.hypot(*(kp[wi_k] - kp[el_k])))
                cx, cy = float(np.mean(good[:, 0])) + ox, float(np.mean(good[:, 1])) + oy
                side = int(max(28.0, 1.7 * span, 0.75 * fore))
                x0, y0 = round(cx - side / 2), round(cy - side / 2)
                x0, y0 = max(0, min(w2 - side, x0)), max(0, min(h - side, y0))
                crop = bgr[y0:y0 + side, x0:x0 + side]
                if crop.size == 0 or min(crop.shape[:2]) < 16:
                    continue
                post = classify_ref_arm_posture([(float(a) / rcrop.shape[1], float(b) / rcrop.shape[0]) for a, b in kp[:17]], layout="coco17")
                hcx_c, hcy_c = cx - ox, cy - oy
                v1, v2 = kp[sh_k] - kp[el_k], kp[wi_k] - kp[el_k]
                elbow = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6), -1, 1))))
                name = f"{row['match_id']}_{t:08.2f}_{arm}.jpg"
                cv2.imwrite(str(out_dir / name), cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA if side > 112 else cv2.INTER_CUBIC),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                recs.append({
                    "kind": "crop", "match_id": row["match_id"], "event_id": row.get("event_id"), "family": row.get("hud_template"),
                    "file": name, "t": round(t, 3), "win_idx": wi, "win_type": win["type"], "win_value": win["value"],
                    "win_side": win["side"], "hud_t": win["hud_t"], "rel_t": round(t - win["hud_t"], 3) if win["hud_t"] is not None else None,
                    "arm": arm, "posture": post.posture, "sig_arm": post.signaling_arm, "wr_up": round(wr_up, 3),
                    "hand_conf": round(float(np.mean(hsc)), 3), "span_px": round(span, 1), "crop_px": side,
                    "sharp": round(float(_laplacian_var_bgr(crop)), 1), "ref_h_frac": round(float(rbox[3] - rbox[1]) / h, 3),
                    "ref_track": ref_tid, "hand_cx": round(cx, 1), "hand_cy": round(cy, 1),
                    "nose_dy": round(float(nose[1] - hcy_c) / sh_w, 3) if sc[0] > 0.3 else None,
                    "face_dist": round(float(np.hypot(hcx_c - nose[0], hcy_c - nose[1])) / sh_w, 3) if sc[0] > 0.3 else None,
                    "hand_dx_sh": round(abs(hcx_c - float(kp[sh_k, 0])) / sh_w, 3), "elbow_deg": round(elbow, 1),
                    "black_frac": round(float((crop.max(axis=2) < 12).mean()), 3),
                })
        batch.clear()

    for t, wi in times:
        fidx = round(t * nfps)
        if fidx <= cur_f:
            continue
        if fidx - cur_f > 12 or cur_f < 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            cur_f = fidx - 1
        ok = True
        bgr = None
        while cur_f < fidx and ok:
            ok = cap.grab()
            cur_f += 1
        if not ok:
            break
        ok, bgr = cap.retrieve()
        if not ok:
            continue
        batch.append((t, wi, bgr))
        if len(batch) >= 16:
            _flush()
    _flush()
    cap.release()
    return recs


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    from rtmlib import Wholebody
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("/app/models"))
    ap.add_argument("--device", type=str, default=os.environ.get("ROLLMETRICS_CV_DEVICE", "cuda:0"))
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--scan-fps", type=float, default=4.0)
    ap.add_argument("--task-index", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")))
    ap.add_argument("--task-count", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
    ap.add_argument("--exclude", type=str, default="", help="Comma-separated match_ids to skip (e.g. frozen feeds)")
    args, _ = ap.parse_known_args(argv)

    rows = [json.loads(x) for x in args.dataset.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("split") != "heldout"]
    excl = {s for s in args.exclude.split(",") if s}
    rows = [r for r in rows if r["match_id"] not in excl]
    evs: dict[str, list[dict[str, Any]]] = {}
    for x in args.labels.read_text().splitlines():
        if x.strip():
            e = json.loads(x)
            evs.setdefault(e["match_id"], []).append(e)
    mine = select_shard_items(rows, args.task_index, args.task_count)
    print(f"[harvest] shard {args.task_index}/{args.task_count}: {len(mine)} bouts", flush=True)

    yolo = YOLO(str(args.model_dir / "yolo11s-pose.pt"))
    dev = "cuda" if args.device.startswith("cuda") else "cpu"
    try:
        rtmw = Wholebody(mode="balanced", backend="onnxruntime", device=dev)
    except (OSError, RuntimeError, ValueError):
        rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    rng = random.Random(1234 + args.task_index)

    with tempfile.TemporaryDirectory(prefix="rm_harvest_") as td:
        tdp = Path(td)
        for i, row in enumerate(mine, 1):
            mid = row["match_id"]
            dst_meta = f"{args.output.rstrip('/')}/{mid}.jsonl"
            if args.output.startswith("gs://") and _gcs_exists(dst_meta):
                continue
            mp4 = tdp / f"{mid}.mp4"
            if not _gcs_cp(row.get("gcs_masked_uri") or row.get("gcs_video_uri"), str(mp4)):
                print(f"[harvest] skip {mid}: download failed", flush=True)
                continue
            crop_dir = tdp / mid
            crop_dir.mkdir(exist_ok=True)
            recs = harvest_bout(row, evs.get(mid, []), mp4, yolo=yolo, rtmw=rtmw, device=args.device,
                                out_dir=crop_dir, fps=args.scan_fps if row.get("_scan") else args.fps, rng=rng)
            mp4.unlink(missing_ok=True)
            tar_p = tdp / f"{mid}.tar"
            with tarfile.open(tar_p, "w") as tf:
                for p in sorted(crop_dir.glob("*.jpg")):
                    tf.add(p, arcname=f"{mid}/{p.name}")
            meta_p = tdp / f"{mid}.jsonl"
            meta_p.write_text("".join(json.dumps(r) + "\n" for r in recs))
            _gcs_cp(str(tar_p), f"{args.output.rstrip('/')}/{mid}.tar")
            _gcs_cp(str(meta_p), dst_meta)
            subprocess.run(["rm", "-rf", str(crop_dir), str(tar_p), str(meta_p)], check=False)
            print(f"[harvest] {i}/{len(mine)} {mid}: {sum(1 for r in recs if r.get('kind') == 'crop')} crops, "
                  f"{sum(1 for r in recs if r.get('kind') == 'frame')} ref frames", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
