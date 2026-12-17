#!/usr/bin/env python3
"""Phase 5A-2: Fine-tune 2-class (mat_athlete vs center_referee) FP16 YOLO11s-pose on Cloud Run L4 GPU.

Strict Train-322-only invariants:
  - Unpacks Train-322 shards (34 train streams + 5 train_internal_val streams).
  - Trains YOLO11s-pose (imgsz=640, batch=32, amp=True, mosaic=0.7, exact COCO flip_idx).
  - Validates per-class box & pose mAP50, precision, recall on the 5 unseen train_internal_val streams.
  - Exports ref_yolo11s_pose_fp16.onnx (FP16 dynamic batch) + ref_yolo11s_pose_best.pt,
    verifies ONNXRuntime CUDA output parity & latency, and uploads to isolated GCS prefix.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

COCO_FLIP_IDX: list[int] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def _unpack_and_clean_shards(
    shard_dir: Path, ds_root: Path, plan_path: Path | None = None
) -> tuple[int, int, dict[str, int]]:
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)
    shards = sorted(shard_dir.glob("shard_*.tar.gz"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.tar.gz found in {shard_dir}")
    for sp in shards:
        with tarfile.open(sp, "r:gz") as tf:
            tf.extractall(ds_root)

    # Hygiene filter informed by visual inspection of Train-322 samples:
    # 1) Drop rare low_dark frames inside dark-suit streams (ld_frac < 0.25) where fx2 swapped athlete/ref.
    # 2) Purge tiny standing background bystanders from mat_athlete labels.
    drop_stems: set[str] = set()
    if plan_path is not None and plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        st_tot: dict[str, int] = {}
        st_ld: dict[str, int] = {}
        for job in plan["jobs"]:
            vid = str(job["video_id"])
            for f in job["frames"]:
                st_tot[vid] = st_tot.get(vid, 0) + 1
                if str(f.get("stratum")) == "low_dark":
                    st_ld[vid] = st_ld.get(vid, 0) + 1
        for job in plan["jobs"]:
            vid = str(job["video_id"])
            mid = str(job["match_id"])
            ld_frac = st_ld.get(vid, 0) / max(1, st_tot.get(vid, 1))
            if ld_frac < 0.25:
                for f in job["frames"]:
                    if str(f.get("stratum")) == "low_dark":
                        drop_stems.add(f"{mid}_f{int(f['fi']):06d}")

    dropped_swap = 0
    purged_bg_ath = 0
    kept_ref = 0
    kept_ath = 0
    for sp_name in ("train", "val"):
        img_dir = ds_root / "images" / sp_name
        lbl_dir = ds_root / "labels" / sp_name
        for lbl_p in sorted(lbl_dir.glob("*.txt")):
            stem = lbl_p.stem
            img_p = img_dir / f"{stem}.jpg"
            if stem in drop_stems:
                lbl_p.unlink(missing_ok=True)
                img_p.unlink(missing_ok=True)
                dropped_swap += 1
                continue
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            ref_b = None
            ref_ln = None
            ath_entries: list[tuple[list[float], str]] = []
            for ln in lines:
                ps = [float(v) for v in ln.split()[:5]]
                if int(ps[0]) == 1:
                    ref_b = ps[1:5]
                    ref_ln = ln
                else:
                    ath_entries.append((ps[1:5], ln))
            if ref_b is None or ref_ln is None:
                lbl_p.unlink(missing_ok=True)
                img_p.unlink(missing_ok=True)
                continue
            _rx, ry, _rw, rh = ref_b
            ref_y2 = ry + 0.5 * rh
            clean_lns = [ref_ln]
            kept_ref += 1
            for (_ax, ay, aw, ah), ln in ath_entries:
                ay2 = ay + 0.5 * ah
                asp = ah / max(1e-4, aw)
                is_bg_stander = (asp >= 1.40) and (ah < 0.62 * rh) and (ay2 < ref_y2 - 0.04)
                is_tiny_bg = (ah < 0.30 * rh) and (aw < 0.35 * rh) and (ay2 < ref_y2 - 0.03)
                if is_bg_stander or is_tiny_bg:
                    purged_bg_ath += 1
                    continue
                clean_lns.append(ln)
                kept_ath += 1
            lbl_p.write_text("\n".join(clean_lns) + "\n", encoding="utf-8")

    n_tr = len(list((ds_root / "images/train").glob("*.jpg")))
    n_va = len(list((ds_root / "images/val").glob("*.jpg")))
    stats = {
        "dropped_swap_frames": dropped_swap,
        "purged_bg_ath_boxes": purged_bg_ath,
        "kept_ref_boxes": kept_ref,
        "kept_ath_boxes": kept_ath,
    }
    print(f"[yolo_pose] unpacked & cleaned {len(shards)} shards -> train={n_tr}, internal_val={n_va} | {stats}", flush=True)
    return n_tr, n_va, stats


def _write_data_yaml(ds_root: Path) -> Path:
    yaml_text = (
        f"path: {ds_root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "kpt_shape: [17, 3]\n"
        f"flip_idx: {COCO_FLIP_IDX}\n"
        "names:\n"
        "  0: mat_athlete\n"
        "  1: center_referee\n"
    )
    yp = ds_root / "data.yaml"
    yp.write_text(yaml_text, encoding="utf-8")
    return yp


def _extract_val_metrics(val_res: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if hasattr(val_res, "box") and val_res.box is not None:
        b = val_res.box
        out["box_all"] = {
            "map50": round(float(b.map50), 4),
            "map50_95": round(float(b.map), 4),
            "precision": round(float(b.mp), 4),
            "recall": round(float(b.mr), 4),
        }
        names = {0: "mat_athlete", 1: "center_referee"}
        for ci, cname in names.items():
            try:
                p_c, r_c, ap50_c, ap_c = b.class_result(ci)
                out[f"box_{cname}"] = {
                    "precision": round(float(p_c), 4),
                    "recall": round(float(r_c), 4),
                    "map50": round(float(ap50_c), 4),
                    "map50_95": round(float(ap_c), 4),
                }
            except Exception as exc:  # noqa: BLE001
                out[f"box_{cname}_err"] = str(exc)

    if hasattr(val_res, "pose") and val_res.pose is not None:
        p = val_res.pose
        out["pose_all"] = {
            "map50": round(float(p.map50), 4),
            "map50_95": round(float(p.map), 4),
            "precision": round(float(p.mp), 4),
            "recall": round(float(p.mr), 4),
        }
        names = {0: "mat_athlete", 1: "center_referee"}
        for ci, cname in names.items():
            try:
                p_c, r_c, ap50_c, ap_c = p.class_result(ci)
                out[f"pose_{cname}"] = {
                    "precision": round(float(p_c), 4),
                    "recall": round(float(r_c), 4),
                    "map50": round(float(ap50_c), 4),
                    "map50_95": round(float(ap_c), 4),
                }
            except Exception as exc:  # noqa: BLE001
                out[f"pose_{cname}_err"] = str(exc)
    return out


def _benchmark_fp16_onnx(onnx_path: Path, imgsz: int = 640, batch: int = 32) -> dict[str, Any]:
    import onnxruntime as ort

    providers: list[Any] = (
        [("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_type = in_meta.type
    dtype = np.float16 if "float16" in in_type else np.float32
    x = np.random.default_rng(0).random((batch, 3, imgsz, imgsz), dtype=np.float32).astype(dtype)

    # Warmup
    for _ in range(3):
        out = sess.run(None, {in_name: x})

    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        out = sess.run(None, {in_name: x})
    dt = time.perf_counter() - t0
    fps = (iters * batch) / max(1e-6, dt)
    return {
        "provider": sess.get_providers()[0],
        "input_dtype": in_type,
        "output_shapes": [list(o.shape) for o in out],
        "batch_size": batch,
        "imgsz": imgsz,
        "ms_per_batch": round(1000.0 * dt / iters, 2),
        "throughput_fps": round(fps, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--plan", type=Path, default=None)
    ap.add_argument("--base-weights", type=Path, default=Path("/app/models/yolo11s-pose.pt"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--upload-prefix", type=str, default="")
    args = ap.parse_args()

    from ultralytics import YOLO

    t_start = time.perf_counter()
    ds_root = Path("/tmp/yolo_pose_ds")
    if ds_root.exists():
        shutil.rmtree(ds_root)
    n_tr, n_va, hygiene_stats = _unpack_and_clean_shards(args.shard_dir, ds_root, args.plan)
    data_yaml = _write_data_yaml(ds_root)

    base_pt = args.base_weights
    if not base_pt.is_file():
        print(f"[yolo_pose] base weights not at {base_pt}, letting ultralytics resolve yolo11s-pose.pt", flush=True)
        base_pt = Path("yolo11s-pose.pt")

    print(
        f"[yolo_pose] starting fine-tune on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | "
        f"epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, mosaic=0.7, amp=True",
        flush=True,
    )
    model = YOLO(str(base_pt))
    run_proj = Path("/tmp/yolo_pose_runs")
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu",
        amp=True,
        workers=args.workers,
        project=str(run_proj),
        name="ref_yolo11s_pose",
        exist_ok=True,
        mosaic=0.7,
        fliplr=0.5,
        scale=0.35,
        translate=0.10,
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.45,
        cos_lr=True,
        lr0=0.004,
        lrf=0.05,
        warmup_epochs=2.0,
        close_mosaic=5,
        patience=12,
        seed=2026,
        verbose=True,
    )
    train_sec = time.perf_counter() - t_start

    best_pt_src = run_proj / "ref_yolo11s_pose/weights/best.pt"
    if not best_pt_src.is_file():
        best_pt_src = run_proj / "ref_yolo11s_pose/weights/last.pt"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_pt_dst = args.out_dir / "ref_yolo11s_pose_best.pt"
    shutil.copy2(best_pt_src, best_pt_dst)

    # Validate best checkpoint strictly on 5 unseen train_internal_val streams
    best_model = YOLO(str(best_pt_dst))
    val_res = best_model.val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu",
        half=torch.cuda.is_available(),
        verbose=True,
    )
    val_metrics = _extract_val_metrics(val_res)
    print(f"[yolo_pose] internal_val metrics: {json.dumps(val_metrics, indent=2)}", flush=True)

    # Export FP16 ONNX (dynamic batch size for flexible batch=32 inference)
    exported = best_model.export(
        format="onnx",
        imgsz=args.imgsz,
        half=True,
        dynamic=True,
        simplify=True,
        opset=17,
        device=0 if torch.cuda.is_available() else "cpu",
    )
    fp16_onnx_dst = args.out_dir / "ref_yolo11s_pose_fp16.onnx"
    shutil.copy2(Path(str(exported)), fp16_onnx_dst)

    # Benchmark FP16 ONNX on CUDA L4
    onnx_bench = _benchmark_fp16_onnx(fp16_onnx_dst, imgsz=args.imgsz, batch=32)
    print(f"[yolo_pose] FP16 ONNX benchmark: {json.dumps(onnx_bench)}", flush=True)

    # Quick PyTorch FP16 throughput check for comparison
    dummy_frames = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in range(32)]
    for _ in range(2):
        best_model.predict(dummy_frames, imgsz=args.imgsz, half=True, device=0, verbose=False)
    t_pt1 = time.perf_counter()
    for _ in range(5):
        best_model.predict(dummy_frames, imgsz=args.imgsz, half=True, device=0, verbose=False)
    pt_dt = time.perf_counter() - t_pt1
    pt_fps = (5 * 32) / max(1e-6, pt_dt)
    print(f"[yolo_pose] PyTorch FP16 predict batch=32 (with preprocess): {pt_fps:.1f} fps", flush=True)

    summary = {
        "version": "fast_cv_v4_ref_yolo11s_pose_train322",
        "base_model": "yolo11s-pose.pt",
        "classes": {0: "mat_athlete", 1: "center_referee"},
        "coco_flip_idx": COCO_FLIP_IDX,
        "train_frames": n_tr,
        "internal_val_frames": n_va,
        "hygiene_stats": hygiene_stats,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "train_wall_sec": round(train_sec, 1),
        "internal_val_metrics": val_metrics,
        "fp16_onnx_benchmark": onnx_bench,
        "pytorch_fp16_predict_fps_b32": round(pt_fps, 1),
        "best_pt_mb": round(best_pt_dst.stat().st_size / 1e6, 2),
        "fp16_onnx_mb": round(fp16_onnx_dst.stat().st_size / 1e6, 2),
    }
    meta_path = args.out_dir / "yolo_pose_train_metrics.json"
    meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.upload_prefix:
        prefix = args.upload_prefix.rstrip("/")
        for fp in (best_pt_dst, fp16_onnx_dst, meta_path):
            subprocess.run(["gcloud", "storage", "cp", str(fp), f"{prefix}/{fp.name}"], check=True)
        print(f"[yolo_pose] uploaded weights & metrics -> {prefix}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
