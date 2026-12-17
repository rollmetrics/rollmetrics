#!/usr/bin/env python3
"""Phase 5A-1: Build leak-free Train-322 2-class (mat_athlete vs center_referee) YOLO11s-pose dataset.

Hard Invariants:
  1. Uses ONLY Train-322 matches (322 matches across 39 streams) from split_manifest_v2.json.
     Machine-asserts 0 match_id overlap and 0 video_id/stream overlap with Dev-Val-87 (11 streams)
     and Heldout-103 (6 streams).
  2. Uses hijack-purged v17a perspective-aware foreground labels (hijack == 0.0) so neighbor-mat
     referees and bleacher spectators are NEVER labeled center_referee.
  3. Reads ONLY gcs_masked_uri ("masked" in uri and "raw.mp4" not in uri), ignores audio,
     and deletes every temporary MP4 file inside finally:.
  4. Holds out 5 of the 39 Train-322 streams internally as train_internal_val to validate
     center_referee mAP50, recall, and precision BEFORE exporting FP16 ONNX.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import random
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

REPO_ROOT = (
    Path(__file__).resolve().parents[5]
    if len(Path(__file__).resolve().parents) > 5
    else Path(__file__).resolve().parent
)
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    REPO_ROOT / "data/runtime/score_cycles/runs/v12",
    REPO_ROOT / "data/runtime/score_cycles/runs/v13",
    REPO_ROOT / "data/runtime/score_cycles/runs/v17",
    UNIFORM_DIR,
    Path("/tmp/p5a/code/backend"),
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SPLIT_MANIFEST = UNIFORM_DIR / "split_manifest_v2.json"
GOLD_PIN_JSONL = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
FX2_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2-train-cal-410-15fps-scaleaug"

COCO_FLIP_IDX: list[int] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
COCO_EDGES: list[tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def assert_masked_uri(uri: str) -> None:
    if not uri or "masked" not in uri or "raw.mp4" in uri:
        raise AssertionError(f"NON-MASKED VIDEO BLOCKED: {uri}")


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ab = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1e-6, aa + ab - inter)


def _format_yolo_pose_line(
    cls_id: int,
    box_xyxy: np.ndarray,
    kp17_xy: np.ndarray,
    kp17_sc: np.ndarray,
    fw: int,
    fh: int,
) -> str | None:
    x1 = float(np.clip(box_xyxy[0], 0.0, fw - 1.0))
    y1 = float(np.clip(box_xyxy[1], 0.0, fh - 1.0))
    x2 = float(np.clip(box_xyxy[2], 0.0, fw - 1.0))
    y2 = float(np.clip(box_xyxy[3], 0.0, fh - 1.0))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 14.0 or bh < 18.0:
        return None
    xc = 0.5 * (x1 + x2) / float(fw)
    yc = 0.5 * (y1 + y2) / float(fh)
    wn = bw / float(fw)
    hn = bh / float(fh)
    parts = [f"{cls_id}", f"{xc:.6f}", f"{yc:.6f}", f"{wn:.6f}", f"{hn:.6f}"]
    for k in range(17):
        kx = float(kp17_xy[k, 0])
        ky = float(kp17_xy[k, 1])
        ks = float(kp17_sc[k])
        in_bounds = 0.0 <= kx < float(fw) and 0.0 <= ky < float(fh) and np.isfinite(kx) and np.isfinite(ky)
        if in_bounds and ks >= 0.35:
            parts.extend([f"{kx / fw:.6f}", f"{ky / fh:.6f}", "2"])
        elif in_bounds and ks >= 0.18:
            parts.extend([f"{kx / fw:.6f}", f"{ky / fh:.6f}", "1"])
        else:
            parts.extend(["0.000000", "0.000000", "0"])
    return " ".join(parts)


def _plan_one_match(task: tuple[dict[str, Any], str]) -> dict[str, Any]:
    import run_v12a as rv12a
    import run_v17_cv_backbone as rv17cv
    from rollmetrics.video.feature_cache import BoutFeatures
    from smoke_test_v13 import compute_fg_p85_ath_h
    from smoke_test_v13_v2 import compute_fg_p85_ref_h

    row, fx2_npz_path = task
    mid = str(row["match_id"])
    vid = str(row["video_id"])
    uri = str(row["gcs_masked_uri"])
    assert_masked_uri(uri)

    bf = BoutFeatures.load(Path(fx2_npz_path))
    arr = bf.arrays
    fh, fw = bf.frame_hw
    nfps = float(bf.meta.get("native_fps", 30.0))

    fg_p85_ath_h = compute_fg_p85_ath_h(arr)
    fg_p85_ref_h = compute_fg_p85_ref_h(arr, fh)
    sm_pair_cx, sm_pair_y1 = rv12a.precompute_smooth_fg_pair_track(fw, fh, arr)
    hinfo = rv17cv.compute_perspective_aware_hijack_flags(
        arr, fw, fh, fg_p85_ath_h, fg_p85_ref_h, sm_pair_cx, sm_pair_y1
    )
    hij = hinfo["hijack"]
    far_fg = hinfo["far_corner_fg"]

    t_arr = arr["t"]
    ref_tid = arr["ref_tid"]
    ref_box = arr["ref_box"]
    ref_crop = arr["ref_crop"]
    ref_kp = arr["ref_kp"]
    ref_sc = arr["ref_sc"]
    ref_has_kp = arr["ref_has_kp"].astype(bool)
    ath_box = arr["ath_box"]
    ath_kp = arr["ath_kp"]
    ath_sc = arr["ath_sc"]
    ath_has = arr["ath_has_pose"].astype(bool)
    det_off = arr["det_off"]
    det_tid = arr["det_tid"]
    det_dark = arr["det_dark"]
    thumb = arr["thumb"]
    r_frame_set = set(arr["r_frame"].tolist())

    candidates: list[dict[str, Any]] = []
    n_f = len(t_arr)
    low_dark_cnt = 0

    for j in range(n_f):
        # Strictly require hijack-purged foreground referee (hijack == 0.0)
        if int(ref_tid[j]) < 0 or float(hij[j]) > 0.0 or not bool(ref_has_kp[j]):
            continue
        rb = ref_box[j]
        if not np.all(np.isfinite(rb[:4])):
            continue
        rbw, rbh = float(rb[2] - rb[0]), float(rb[3] - rb[1])
        if rbw < 18.0 or rbh < 36.0:
            continue

        rkp_full = ref_kp[j, :17, :2].astype(np.float32) + ref_crop[j, :2].astype(np.float32)[None, :]
        rsc17 = ref_sc[j, :17].astype(np.float32)
        n_good_rkp = int(np.sum(rsc17 >= 0.35))
        if n_good_rkp < 8:
            continue

        # Validate foreground athletes (avoid margin edge false detections and duplicate ref box)
        ath_lines: list[str] = []
        for bi in (0, 1):
            if not bool(ath_has[j, bi]):
                continue
            ab = ath_box[j, bi]
            if not np.all(np.isfinite(ab[:4])):
                continue
            aw, ah = float(ab[2] - ab[0]), float(ab[3] - ab[1])
            acx = 0.5 * (float(ab[0]) + float(ab[2]))
            is_margin = (
                (acx < 0.12 * fw or acx > 0.88 * fw)
                and (ah / max(1.0, aw) >= 1.65)
                and (float(ab[3]) < 0.78 * fh)
            )
            if is_margin or _box_iou(ab, rb) > 0.65:
                continue
            if int(np.sum(ath_sc[j, bi, :17] >= 0.35)) < 6:
                continue
            ln = _format_yolo_pose_line(0, ab, ath_kp[j, bi, :17, :2], ath_sc[j, bi, :17], fw, fh)
            if ln is not None:
                ath_lines.append(ln)

        if not ath_lines:
            continue

        ref_line = _format_yolo_pose_line(1, rb, rkp_full, rsc17, fw, fh)
        if ref_line is None:
            continue

        # Determine stratum attributes
        s0, s1 = int(det_off[j]), int(det_off[j + 1])
        n_dets = s1 - s0
        ref_dark_val = 0.5
        for di in range(s0, s1):
            if int(det_tid[di]) == int(ref_tid[j]):
                ref_dark_val = float(det_dark[di])
                break
        is_low_dark = ref_dark_val < 0.35
        if is_low_dark:
            low_dark_cnt += 1
        is_raise = j in r_frame_set
        is_far = float(far_fg[j]) > 0.5
        upper_luma = float(thumb[j, :9].mean()) if j < len(thumb) else 100.0
        is_glare = upper_luma >= 145.0
        is_crowded = n_dets >= 6

        if is_raise:
            stratum = "raise_clean"
        elif is_low_dark:
            stratum = "low_dark"
        elif is_far:
            stratum = "far_corner"
        elif is_glare or is_crowded:
            stratum = "glare_crowded"
        else:
            stratum = "general"

        candidates.append({
            "fi": round(float(t_arr[j]) * nfps),
            "t_sec": round(float(t_arr[j]), 3),
            "stratum": stratum,
            "n_ath": len(ath_lines),
            "is_raise": is_raise,
            "is_low_dark": is_low_dark,
            "is_far": is_far,
            "is_glare": is_glare,
            "is_crowded": is_crowded,
            "labels": ath_lines + [ref_line],
        })

    return {
        "match_id": mid,
        "video_id": vid,
        "gcs_masked_uri": uri,
        "frame_hw": [fh, fw],
        "native_fps": nfps,
        "low_dark_frac": low_dark_cnt / max(1, len(candidates)),
        "candidates": candidates,
    }


def _select_spaced(
    pool: list[dict[str, Any]],
    k: int,
    chosen_times: list[float],
    min_gap_sec: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if k <= 0 or not pool:
        return []
    # Prefer frames with both athletes labeled, then shuffle within tie groups
    both_ath = [c for c in pool if c["n_ath"] == 2]
    one_ath = [c for c in pool if c["n_ath"] < 2]
    rng.shuffle(both_ath)
    rng.shuffle(one_ath)
    ordered = both_ath + one_ath
    picked: list[dict[str, Any]] = []
    for c in ordered:
        t = float(c["t_sec"])
        if all(abs(t - ct) >= min_gap_sec for ct in chosen_times):
            picked.append(c)
            chosen_times.append(t)
            if len(picked) >= k:
                break
    return picked


def build_plan(out_plan: Path, target_total: int = 4400, n_shards: int = 8, workers: int = 8) -> dict[str, Any]:
    sp = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_ids = set(sp["train_match_ids"])
    dev_ids = set(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    dev_streams = set(sp["dev_val_streams"])
    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(held_ids) == 103
    assert not (train_ids & dev_ids) and not (train_ids & held_ids) and not (dev_ids & held_ids)

    gold_rows = [json.loads(ln) for ln in GOLD_PIN_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    held_streams = {str(r["video_id"]) for r in gold_rows if str(r["match_id"]) in held_ids and r.get("video_id")}
    tr_rows = [r for r in gold_rows if str(r["match_id"]) in train_ids]
    assert len(tr_rows) == 322

    # Hard anti-leak assertions on Train-322 rows
    for r in tr_rows:
        mid = str(r["match_id"])
        vid = str(r["video_id"])
        assert mid in train_ids and mid not in dev_ids and mid not in held_ids
        assert vid not in dev_streams and vid not in held_streams
        assert_masked_uri(str(r["gcs_masked_uri"]))

    tasks = [(r, str(FX2_LOCAL_DIR / str(r["match_id"]) / "features.npz")) for r in tr_rows]
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        match_infos = list(pool.map(_plan_one_match, tasks, chunksize=4))
    print(f"[plan] scanned 322 Train-322 fx2 caches in {time.perf_counter() - t0:.1f}s", flush=True)

    by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for info in match_infos:
        by_stream[info["video_id"]].append(info)
    assert len(by_stream) == 39, f"Expected 39 Train-322 streams, got {len(by_stream)}"

    # Pick 5 diverse internal validation streams (stratified across light-polo and dark-suit streams)
    stream_meta = []
    for vid, minfos in sorted(by_stream.items()):
        n_m = len(minfos)
        ld_frac = float(np.mean([m["low_dark_frac"] for m in minfos]))
        n_cands = sum(len(m["candidates"]) for m in minfos)
        stream_meta.append((vid, n_m, ld_frac, n_cands))

    # Select 5 medium-sized diverse streams (~12-15% of matches, mix of light-polo and dark-suit)
    med_streams = [s for s in stream_meta if 3 <= s[1] <= 17 and s[3] >= 200]
    light_cands = sorted([s for s in med_streams if s[2] >= 0.30], key=lambda x: (-x[1], x[0]))
    dark_cands = sorted([s for s in med_streams if s[2] < 0.30], key=lambda x: (-x[1], x[0]))
    val_streams_list: list[str] = []
    for s in light_cands[:2]:
        val_streams_list.append(s[0])
    # Pick 3 dark-suit streams spread across match counts
    for idx_pick in (0, len(dark_cands) // 2, max(0, len(dark_cands) - 1)):
        if idx_pick < len(dark_cands) and dark_cands[idx_pick][0] not in val_streams_list:
            val_streams_list.append(dark_cands[idx_pick][0])
    for s in med_streams:
        if len(val_streams_list) >= 5:
            break
        if s[0] not in val_streams_list:
            val_streams_list.append(s[0])
    val_streams = set(val_streams_list[:5])
    tr_streams = set(by_stream.keys()) - val_streams
    assert len(val_streams) == 5 and len(tr_streams) == 34
    assert not (val_streams & dev_streams) and not (val_streams & held_streams)

    # Balanced per-stream frame budgets (~target_total total across all 39 streams)
    rng = random.Random(202605)
    raw_weights = {vid: math.sqrt(len(minfos)) for vid, minfos in by_stream.items()}
    w_sum = sum(raw_weights.values())
    stream_quotas: dict[str, int] = {}
    for vid, w in raw_weights.items():
        q = max(35, min(220, round(target_total * (w / w_sum))))
        stream_quotas[vid] = q

    match_jobs: list[dict[str, Any]] = []
    stratum_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    total_frames = 0
    total_boxes = Counter()

    for vid, minfos in sorted(by_stream.items()):
        split_name = "val" if vid in val_streams else "train"
        minfos_sorted = sorted(minfos, key=lambda x: x["match_id"])
        q_stream = stream_quotas[vid]
        per_m_base = max(6, round(q_stream / max(1, len(minfos_sorted))))

        for mi in minfos_sorted:
            cands = mi["candidates"]
            if not cands:
                continue
            k_m = min(len(cands), max(4, per_m_base))
            by_strat: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in cands:
                by_strat[c["stratum"]].append(c)

            chosen_times: list[float] = []
            selected: list[dict[str, Any]] = []
            # Priority quotas: 35% raise_clean, 20% low_dark, 15% far_corner, 15% glare_crowded, 15% general
            quotas = [
                ("raise_clean", max(2, round(0.35 * k_m))),
                ("low_dark", round(0.20 * k_m)),
                ("far_corner", round(0.15 * k_m)),
                ("glare_crowded", round(0.15 * k_m)),
                ("general", max(1, round(0.15 * k_m))),
            ]
            for sname, sq in quotas:
                selected.extend(_select_spaced(by_strat.get(sname, []), sq, chosen_times, 3.0, rng))

            # Top-up to k_m if any stratum was sparse
            if len(selected) < k_m:
                picked_fis = {x["fi"] for x in selected}
                rem = [c for c in cands if c["fi"] not in picked_fis]
                selected.extend(_select_spaced(rem, k_m - len(selected), chosen_times, 2.0, rng))
            if len(selected) < k_m:
                picked_fis = {x["fi"] for x in selected}
                rem = [c for c in cands if c["fi"] not in picked_fis]
                selected.extend(_select_spaced(rem, k_m - len(selected), chosen_times, 0.5, rng))

            selected.sort(key=lambda x: x["fi"])
            if not selected:
                continue

            for s_item in selected:
                stratum_counts[s_item["stratum"]] += 1
                split_counts[split_name] += 1
                total_frames += 1
                for ln in s_item["labels"]:
                    cls_id = int(ln.split(" ", 1)[0])
                    total_boxes[cls_id] += 1

            match_jobs.append({
                "match_id": mi["match_id"],
                "video_id": vid,
                "split": split_name,
                "gcs_masked_uri": mi["gcs_masked_uri"],
                "frame_hw": mi["frame_hw"],
                "frames": [
                    {
                        "fi": int(x["fi"]),
                        "t_sec": float(x["t_sec"]),
                        "stratum": str(x["stratum"]),
                        "labels": x["labels"],
                    }
                    for x in selected
                ],
            })

    # Assign match jobs evenly across n_shards
    match_jobs.sort(key=lambda x: (-len(x["frames"]), x["match_id"]))
    shard_loads = [0] * n_shards
    for job in match_jobs:
        si = min(range(n_shards), key=lambda k: shard_loads[k])
        job["shard"] = si
        shard_loads[si] += len(job["frames"])

    # Final machine leakage verification on output plan
    plan_mids = {j["match_id"] for j in match_jobs}
    plan_vids = {j["video_id"] for j in match_jobs}
    assert plan_mids.issubset(train_ids)
    assert not (plan_mids & dev_ids) and not (plan_mids & held_ids)
    assert not (plan_vids & dev_streams) and not (plan_vids & held_streams)
    for j in match_jobs:
        assert_masked_uri(j["gcs_masked_uri"])

    plan = {
        "version": "fast_cv_v4_yolo_pose_dataset_plan",
        "train_streams": sorted(tr_streams),
        "train_internal_val_streams": sorted(val_streams),
        "n_matches": len(match_jobs),
        "n_frames_total": total_frames,
        "split_counts": dict(split_counts),
        "stratum_counts": dict(stratum_counts),
        "box_counts": {"mat_athlete": int(total_boxes[0]), "center_referee": int(total_boxes[1])},
        "shard_loads": shard_loads,
        "coco_flip_idx": COCO_FLIP_IDX,
        "invariants": {
            "train_322_only": True,
            "dev_val_87_overlap_matches": 0,
            "dev_val_87_overlap_streams": 0,
            "heldout_103_overlap_matches": 0,
            "heldout_103_overlap_streams": 0,
            "masked_videos_only": True,
        },
        "jobs": match_jobs,
    }
    out_plan.parent.mkdir(parents=True, exist_ok=True)
    out_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        f"[plan] saved {out_plan} | matches={len(match_jobs)}/322 | frames={total_frames} "
        f"(train={split_counts['train']}, internal_val={split_counts['val']}) | "
        f"strata={dict(stratum_counts)} | boxes={plan['box_counts']}",
        flush=True,
    )
    print(f"[plan] train_internal_val streams (5/39): {sorted(val_streams)}", flush=True)
    return plan


class GCSHttpHelper:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tok = ""
        self._ts = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=180.0, write=180.0, pool=60.0),
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=16),
        )

    def _token(self, *, force: bool = False) -> str:
        with self._lock:
            now = time.monotonic()
            if not force and self._tok and (now - self._ts) < 1800.0:
                return self._tok
            with contextlib.suppress(httpx.HTTPError, OSError, KeyError, ValueError):
                r = self._client.get(
                    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                    headers={"Metadata-Flavor": "Google"},
                    timeout=3.0,
                )
                if r.status_code == 200:
                    self._tok = str(r.json()["access_token"])
                    self._ts = now
                    return self._tok
            self._tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
            self._ts = now
            return self._tok

    @staticmethod
    def _split_uri(uri: str) -> tuple[str, str]:
        assert uri.startswith("gs://"), f"Not gs:// URI: {uri}"
        bkt, _, obj = uri[5:].partition("/")
        return bkt, obj

    def download_to_file(self, uri: str, dest: Path) -> None:
        bkt, obj = self._split_uri(uri)
        url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{urllib.parse.quote(obj, safe='')}?alt=media"
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                tok = self._token(force=(attempt > 0))
                with self._client.stream("GET", url, headers={"Authorization": f"Bearer {tok}"}) as resp:
                    if resp.status_code == 401 and attempt < 2:
                        continue
                    resp.raise_for_status()
                    with dest.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1 << 20):
                            fh.write(chunk)
                return
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed downloading {uri}: {last_exc}")

    def upload_file(self, src: Path, uri: str) -> None:
        bkt, obj = self._split_uri(uri)
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{bkt}/o"
            f"?uploadType=media&name={urllib.parse.quote(obj, safe='')}"
        )
        payload = src.read_bytes()
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                tok = self._token(force=(attempt > 0))
                resp = self._client.post(
                    url,
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/octet-stream"},
                    content=payload,
                )
                if resp.status_code == 401 and attempt < 2:
                    continue
                resp.raise_for_status()
                return
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed uploading {uri}: {last_exc}")

    def close(self) -> None:
        self._client.close()


def draw_annotated_sample(img: np.ndarray, label_lines: list[str], title: str) -> np.ndarray:
    vis = img.copy()
    h, w = vis.shape[:2]
    for ln in label_lines:
        parts = ln.split()
        cls_id = int(parts[0])
        xc, yc, bw, bh = [float(v) for v in parts[1:5]]
        x1 = round((xc - 0.5 * bw) * w)
        y1 = round((yc - 0.5 * bh) * h)
        x2 = round((xc + 0.5 * bw) * w)
        y2 = round((yc + 0.5 * bh) * h)
        color = (0, 230, 80) if cls_id == 0 else (0, 180, 255)
        name = "mat_athlete" if cls_id == 0 else "center_referee"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, name, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        kps: list[tuple[int, int, int]] = []
        for k in range(17):
            kx = float(parts[5 + 3 * k]) * w
            ky = float(parts[5 + 3 * k + 1]) * h
            kv = int(parts[5 + 3 * k + 2])
            kps.append((round(kx), round(ky), kv))
        for a, b in COCO_EDGES:
            if kps[a][2] > 0 and kps[b][2] > 0:
                cv2.line(vis, (kps[a][0], kps[a][1]), (kps[b][0], kps[b][1]), color, 2)
        for kx, ky, kv in kps:
            if kv > 0:
                cv2.circle(vis, (kx, ky), 3, (255, 255, 255), -1)
    cv2.rectangle(vis, (0, 0), (min(w, 720), 30), (15, 18, 24), -1)
    cv2.putText(vis, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return vis


def _extract_match_frames(
    job: dict[str, Any],
    gcs: GCSHttpHelper,
    out_root: Path,
    max_width: int = 1280,
) -> tuple[int, list[tuple[str, Path, list[str]]]]:
    uri = str(job["gcs_masked_uri"])
    assert_masked_uri(uri)
    mid = str(job["match_id"])
    split_name = str(job["split"])
    targets = {int(f["fi"]): f for f in job["frames"]}
    if not targets:
        return 0, []
    max_fi = max(targets.keys())

    tmp_mp4 = Path(tempfile.mktemp(prefix=f"rm_p5a_{mid}_", suffix=".mp4"))
    written = 0
    sample_candidates: list[tuple[str, Path, list[str]]] = []
    try:
        gcs.download_to_file(uri, tmp_mp4)
        cap = cv2.VideoCapture(str(tmp_mp4))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open masked MP4 for {mid}")
        try:
            fi = 0
            while fi <= max_fi:
                if not cap.grab():
                    break
                if fi in targets:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        fh, fw = frame.shape[:2]
                        if fw > max_width:
                            scale = max_width / float(fw)
                            frame = cv2.resize(
                                frame,
                                (max_width, max(2, round(fh * scale))),
                                interpolation=cv2.INTER_AREA,
                            )
                        stem = f"{mid}_f{fi:06d}"
                        img_p = out_root / "images" / split_name / f"{stem}.jpg"
                        lbl_p = out_root / "labels" / split_name / f"{stem}.txt"
                        cv2.imwrite(str(img_p), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        lbl_p.write_text("\n".join(targets[fi]["labels"]) + "\n", encoding="utf-8")
                        written += 1
                        sample_candidates.append((str(targets[fi]["stratum"]), img_p, targets[fi]["labels"]))
                fi += 1
        finally:
            cap.release()
    finally:
        with contextlib.suppress(OSError):
            if tmp_mp4.exists():
                tmp_mp4.unlink()
    return written, sample_candidates


def extract_shard(
    plan_path: Path,
    shard_idx: int,
    out_tar: Path,
    *,
    upload_uri: str = "",
    sample_upload_prefix: str = "",
    workers: int = 4,
) -> None:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    jobs = [j for j in plan["jobs"] if int(j["shard"]) == int(shard_idx)]
    print(f"[shard {shard_idx:02d}] starting extraction for {len(jobs)} Train-322 matches...", flush=True)

    t0 = time.perf_counter()
    gcs = GCSHttpHelper()
    work_dir = Path(tempfile.mkdtemp(prefix=f"rm_p5a_s{shard_idx:02d}_"))
    for sp_name in ("train", "val"):
        (work_dir / "images" / sp_name).mkdir(parents=True, exist_ok=True)
        (work_dir / "labels" / sp_name).mkdir(parents=True, exist_ok=True)

    total_written = 0
    all_samples: list[tuple[str, Path, list[str]]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_extract_match_frames, j, gcs, work_dir) for j in jobs]
            for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                cnt, scands = fut.result()
                total_written += cnt
                if shard_idx == 0 and len(all_samples) < 200:
                    all_samples.extend(scands[:3])
                if idx_done % 10 == 0 or idx_done == len(jobs):
                    print(
                        f"[shard {shard_idx:02d}] {idx_done}/{len(jobs)} matches | frames={total_written} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

        # Save 4 annotated visual-inspection samples from shard 0 (Train-322 only)
        if shard_idx == 0 and sample_upload_prefix and all_samples:
            chosen_vis: list[tuple[str, Path, list[str]]] = []
            seen_strata: set[str] = set()
            for strat, img_p, lns in all_samples:
                if strat not in seen_strata:
                    chosen_vis.append((strat, img_p, lns))
                    seen_strata.add(strat)
                if len(chosen_vis) >= 4:
                    break
            for vi, (strat, img_p, lns) in enumerate(chosen_vis):
                im = cv2.imread(str(img_p))
                if im is not None:
                    ann = draw_annotated_sample(im, lns, f"Train-322 Sample #{vi+1} | {strat} | {img_p.stem}")
                    ann_p = work_dir / f"sample_train322_{vi+1}_{strat}.jpg"
                    cv2.imwrite(str(ann_p), ann, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    gcs.upload_file(ann_p, f"{sample_upload_prefix.rstrip('/')}/{ann_p.name}")

        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "w:gz") as tf:
            tf.add(work_dir / "images", arcname="images")
            tf.add(work_dir / "labels", arcname="labels")
        print(
            f"[shard {shard_idx:02d}] packed {total_written} frames -> {out_tar} "
            f"({out_tar.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        if upload_uri:
            gcs.upload_file(out_tar, upload_uri)
            print(f"[shard {shard_idx:02d}] uploaded -> {upload_uri}", flush=True)
    finally:
        gcs.close()
        subprocess.run(["rm", "-rf", str(work_dir)], check=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("plan", "extract-shard"), required=True)
    ap.add_argument("--plan", type=Path, default=STEP5_DIR / "pose_dataset_plan.json")
    ap.add_argument("--target-total", type=int, default=4400)
    ap.add_argument("--n-shards", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--out-tar", type=Path, default=Path("/tmp/pose_shard.tar.gz"))
    ap.add_argument("--upload-uri", type=str, default="")
    ap.add_argument("--sample-upload-prefix", type=str, default="")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "plan":
        build_plan(args.plan, target_total=args.target_total, n_shards=args.n_shards, workers=args.workers)
        return 0
    extract_shard(
        args.plan,
        args.shard_idx,
        args.out_tar,
        upload_uri=args.upload_uri,
        sample_upload_prefix=args.sample_upload_prefix,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
