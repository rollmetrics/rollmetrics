"""Evaluate gemini-decision-1 end-to-end bout Points MAE on calibration split only.

Zero heldout access, 100% HUD-masked inputs:
  2A: Hand-crop episode escalation from cached features.npz (`r_crop_jpeg` / `dr_crop_jpeg`) across
      all 37 Bucket C bouts + 23 stratified Clean calibration bouts (60 bouts total).
  2B: Native masked-video 20-second window scoring (`masked.mp4` / `masked_v2.mp4` from GCS) across
      10 Bucket C bouts + 10 Clean bouts (including five 0-0 control bouts).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from PIL import Image, ImageDraw
from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.temporal_match_decoder import (
    NumpyTemporalEpisodeClassifier,
    SoftIBJJFStateGraph,
    TemporalDecoderSettings,
    build_tally_from_episode_posteriors,
    extract_candidate_episodes,
)

DEFAULT_CACHE_ROOT = Path("data/runtime/feature_cache/fx2-wide-prox-raise-6fps")
DEFAULT_CLF_PATH = Path("data/runtime/models/temporal_decoder_v1/temporal_decoder_v1.npz")
DEFAULT_DATASET = Path("knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl")
DEFAULT_AUDIT = Path("knowledge_base/evals/scoreboard_v2/audit_60_report.json")
DEFAULT_OUT_DIR = Path("data/runtime/evals/decision1_bout_mae")

DECISION1_USD_PER_M_INPUT = 0.10

EPISODE_QUESTIONS: dict[str, Any] = {
    "signal_class": {
        "type": "choice",
        "instructions": (
            "Classify the IBJJF BJJ referee hand gesture shown across this sequence of zoomed hand crops "
            "(chronological left-to-right, top-to-bottom)."
        ),
        "criteria": {
            "points": "Referee clearly holds up 2, 3, or 4 extended fingers vertically to award IBJJF points.",
            "advantage": "Open flat palm extended horizontally/sideways for an advantage.",
            "penalty": "Closed clenched fist for a penalty.",
            "other": "Non-scoring gesture: winner raise, procedural/stoppage, cancel score, neutral hand, or background mat referee.",
            "unusable": "Hand missing, cut off, heavily occluded, or too blurry to read.",
        },
    },
    "point_value": {
        "type": "choice",
        "instructions": "Assuming the referee is signaling IBJJF points with raised vertical fingers, how many fingers are extended?",
        "criteria": {
            "two": "2 fingers extended vertically (2 points).",
            "three": "3 fingers extended vertically (3 points).",
            "four": "4 fingers extended vertically (4 points).",
        },
    },
    "is_points_noul": {
        "type": "noul",
        "instructions": "Is the referee clearly holding up 2, 3, or 4 extended fingers to signal IBJJF points?",
    },
}

VIDEO_WINDOW_QUESTIONS: dict[str, Any] = {
    "scored_in_window": {
        "type": "noul",
        "instructions": (
            "Are IBJJF match points (2, 3, or 4 points) clearly awarded by the foreground center referee "
            "OR clearly stabilized for 3 full seconds (takedown, sweep, knee on belly, guard pass, mount, or back control) "
            "during this clip? Answer No for neutral standing, guard retention, scrambles without 3s control, or advantages only."
        ),
    },
    "ref_arm_raised_points": {
        "type": "noul",
        "instructions": (
            "Does the foreground center referee visibly raise one arm vertically with extended fingers "
            "to signal 2, 3, or 4 points in this clip?"
        ),
    },
    "window_points": {
        "type": "choice",
        "instructions": (
            "How many total new IBJJF points are awarded or newly stabilized for 3 seconds on the active mat "
            "during this 20-second clip?"
        ),
        "criteria": {
            "0": "Zero new points (standing, guard retention, scramble, continuing an already-held pin, or advantage/penalty only).",
            "2": "2 points (one takedown, sweep, or knee on belly).",
            "3": "3 points (one guard pass).",
            "4": "4 points (one mount or back control).",
            "6": "Multiple scoring actions in the same window totaling 5 to 8 points (e.g., pass+mount=7, sweep+mount=6, mount+back=8).",
        },
    },
    "dominant_action": {
        "type": "choice",
        "instructions": "What is the primary new scoring transition in this clip (if any)?",
        "criteria": {
            "none": "No new scoring transition completed.",
            "takedown_sweep_kob": "Takedown, sweep from guard, or knee on belly (+2).",
            "guard_pass": "Guard pass into side control or north-south (+3).",
            "mount_or_back": "Full mount or back control with hooks/body triangle (+4).",
            "multi_chain": "Two or more consecutive scoring transitions in this clip (+5 to +8).",
        },
    },
}


def pair_mae(gt_a: int, gt_b: int, cv_r: int, cv_l: int) -> float:
    g = sorted([int(gt_a), int(gt_b)])
    c = sorted([int(cv_r), int(cv_l)])
    return 0.5 * (abs(g[0] - c[0]) + abs(g[1] - c[1]))


def find_npz(cache_root: Path, mid: str, mv: str) -> Path | None:
    p = cache_root / f"hudmask_{mv}" / mid / "features.npz"
    if p.exists():
        return p
    alt = "v2" if mv == "v1" else "v1"
    p2 = cache_root / f"hudmask_{alt}" / mid / "features.npz"
    return p2 if p2.exists() else None


def extract_ep_crop_sheet_b64(bf: BoutFeatures, t0: float, t1: float, arm_name: str, max_k: int = 8) -> tuple[str | None, int]:
    arr = bf.arrays
    arm_id = 0 if arm_name == "left" else 1
    crops: list[tuple[float, bytes]] = []
    if "dr_crop_off" in arr and len(arr["dr_crop_off"]) > 1:
        dr_t, dr_arm, dr_off, dr_jpg = arr["dr_t"], arr["dr_arm"], arr["dr_crop_off"], arr["dr_crop_jpeg"]
        for i in range(len(dr_t)):
            if dr_arm[i] == arm_id and (t0 - 0.25) <= float(dr_t[i]) <= (t1 + 0.25):
                s, e = int(dr_off[i]), int(dr_off[i + 1])
                if e > s:
                    crops.append((float(dr_t[i]), bytes(dr_jpg[s:e])))
    if len(crops) < 2 and "r_crop_off" in arr and len(arr["r_crop_off"]) > 1:
        t_arr, r_frame, r_arm, r_off, r_jpg = arr["t"], arr["r_frame"], arr["r_arm"], arr["r_crop_off"], arr["r_crop_jpeg"]
        for i in range(len(r_frame)):
            if r_arm[i] == arm_id and (t0 - 0.25) <= float(t_arr[r_frame[i]]) <= (t1 + 0.25):
                s, e = int(r_off[i]), int(r_off[i + 1])
                if e > s:
                    crops.append((float(t_arr[r_frame[i]]), bytes(r_jpg[s:e])))
    if not crops:
        return None, 0
    crops.sort(key=lambda x: x[0])
    if len(crops) > max_k:
        picks = np.linspace(0, len(crops) - 1, max_k).round().astype(int)
        crops = [crops[j] for j in picks]
    tile = 160
    imgs = [Image.open(io.BytesIO(b)).convert("RGB").resize((tile, tile), Image.Resampling.BICUBIC) for _, b in crops]
    cols = min(4, len(imgs))
    rows_n = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows_n * tile), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(imgs):
        x, y = (i % cols) * tile, (i // cols) * tile
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 22, y + 16], fill=(0, 0, 0))
        draw.text((x + 4, y + 2), f"#{i + 1}", fill=(255, 255, 255))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii"), len(imgs)


def should_escalate_episode(ep: Any, p4: np.ndarray) -> str | None:
    q = 1.0 - float(p4[0])
    if ep.p6_outlier:
        return None
    if 0.08 <= q <= 0.88:
        return "uncertain_q"
    if q > 0.50 and (float(np.max(p4[1:4])) / max(1e-6, q)) < 0.78:
        return "uncertain_val"
    if ep.n_r >= 5 and ep.p_pts_top3 >= 0.30 and q < 0.50:
        return "suppressed_hand"
    if ep.dur >= 2.0 and ep.n_r >= 10 and q < 0.50:
        return "suppressed_long"
    return None


def call_decision_episode(api_key: str, key: str, arm: str, b64: str, n_frames: int) -> dict[str, Any]:
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    t0 = time.perf_counter()
    res = None
    for attempt in range(3):
        try:
            res = client.decisions.create(
                model="gemini-decision-1",
                input=[
                    {"type": "text", "text": f"IBJJF referee {arm}-hand crop burst ({n_frames} sequential frames labeled #1..#{n_frames}).\n"},
                    {"type": "image", "data": b64, "mime_type": "image/jpeg", "resolution": "high"},
                ],
                questions=EPISODE_QUESTIONS,
            )
            break
        except Exception as exc:  # noqa: BLE001 - catch SDK API/network/safety errors for retry or fallback
            if "prohibited_content" in str(exc).lower() or "input blocked" in str(exc).lower():
                return {"key": key, "ms": round((time.perf_counter() - t0) * 1000.0, 1), "tokens": 0, "blocked": True}
            time.sleep(0.5 * (attempt + 1))
    if res is None:
        return {"key": key, "ms": round((time.perf_counter() - t0) * 1000.0, 1), "tokens": 0, "blocked": True}
    dt_ms = (time.perf_counter() - t0) * 1000.0
    a = res.answers
    sc = a["signal_class"]
    pv = a["point_value"]
    pv_vec = np.array(
        [
            float(pv.probabilities.get("two", 0.33)),
            float(pv.probabilities.get("three", 0.33)),
            float(pv.probabilities.get("four", 0.34)),
        ],
        dtype=np.float64,
    )
    pv_vec /= max(1e-9, float(pv_vec.sum()))
    return {
        "key": key,
        "ms": round(dt_ms, 1),
        "tokens": int(res.usage.total_input_tokens),
        "p_pts_choice": float(sc.probabilities.get("points", 0.0)),
        "p_pts_noul": float(a["is_points_noul"].noul),
        "pv": pv_vec.tolist(),
        "sig_choice": sc.choice,
        "val_choice": pv.choice,
    }


def cut_masked_mp4(src: Path, t0: float, dur: float, width: int = 640, fps: int = 2) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out_p = Path(tmp.name)
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{max(0.0, t0):.2f}", "-i", str(src), "-t", f"{dur:.2f}",
                "-an", "-vf", f"fps={fps},scale={width}:-2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-movflags", "+faststart",
                str(out_p),
            ],
            check=True,
        )
        return out_p.read_bytes()
    finally:
        out_p.unlink(missing_ok=True)


def call_decision_video_window(api_key: str, key: str, src: Path, t0: float, dur: float) -> dict[str, Any]:
    mp4_bytes = cut_masked_mp4(src, t0, dur, width=640, fps=2)
    b64 = base64.b64encode(mp4_bytes).decode("ascii")
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    ts0 = time.perf_counter()
    res = None
    for attempt in range(3):
        try:
            res = client.decisions.create(
                model="gemini-decision-1",
                input=[
                    {"type": "text", "text": f"BJJ competition clip ({t0:.0f}s to {t0 + dur:.0f}s). Scoreboard areas are masked black.\n"},
                    {"type": "video", "data": b64, "mime_type": "video/mp4"},
                ],
                questions=VIDEO_WINDOW_QUESTIONS,
            )
            break
        except Exception as exc:  # noqa: BLE001 - catch SDK API/network/safety errors for retry or fallback
            if "prohibited_content" in str(exc).lower() or "input blocked" in str(exc).lower():
                return {
                    "key": key, "t0": t0, "dur": dur, "ms": round((time.perf_counter() - ts0) * 1000.0, 1),
                    "tokens": 0, "blocked": True, "scored_noul": 0.0, "ref_noul": 0.0,
                    "win_pts_choice": "0", "win_pts_probs": {"0": 1.0}, "exp_pts": 0.0, "dom_action": "none",
                }
            time.sleep(0.6 * (attempt + 1))
    if res is None:
        return {
            "key": key, "t0": t0, "dur": dur, "ms": round((time.perf_counter() - ts0) * 1000.0, 1),
            "tokens": 0, "blocked": True, "scored_noul": 0.0, "ref_noul": 0.0,
            "win_pts_choice": "0", "win_pts_probs": {"0": 1.0}, "exp_pts": 0.0, "dom_action": "none",
        }
    dt_ms = (time.perf_counter() - ts0) * 1000.0
    a = res.answers
    wp = a["window_points"].probabilities
    exp_pts = sum(int(k) * float(v) for k, v in wp.items())
    return {
        "key": key,
        "t0": t0,
        "dur": dur,
        "ms": round(dt_ms, 1),
        "tokens": int(res.usage.total_input_tokens),
        "scored_noul": float(a["scored_in_window"].noul),
        "ref_noul": float(a["ref_arm_raised_points"].noul),
        "win_pts_choice": a["window_points"].choice,
        "win_pts_probs": {k: float(v) for k, v in wp.items()},
        "exp_pts": round(exp_pts, 3),
        "dom_action": a["dominant_action"].choice,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark gemini-decision-1 bout MAE on calibration split.")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--classifier", type=Path, default=DEFAULT_CLF_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()

    load_dotenv(".env")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("ROLLMETRICS_GEMINI_API_KEY") or ""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = args.out_dir / "masked_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    ep_cache_path = args.out_dir / "exp2a_episode_calls.jsonl"
    win_cache_path = args.out_dir / "exp2b_video_windows.jsonl"

    rows = {r["match_id"]: r for r in (json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip())}
    audit = json.loads(args.audit.read_text())
    buckets = {r["match_id"]: r["bucket"] for r in audit["bouts"]}
    clf = NumpyTemporalEpisodeClassifier.load(args.classifier)

    bucket_c_ids = sorted([mid for mid, b in buckets.items() if b == "C_true_high_scoring_match" and mid in rows])
    clean_ids = sorted([mid for mid in rows if mid not in buckets])
    pick_clean = [clean_ids[i] for i in np.linspace(0, len(clean_ids) - 1, 23).round().astype(int)]
    cohort = [(mid, "bucket_c") for mid in bucket_c_ids] + [(mid, "clean") for mid in pick_clean]

    cached_ep: dict[str, dict[str, Any]] = {}
    if ep_cache_path.exists():
        for line in ep_cache_path.read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                cached_ep[o["key"]] = o

    cfg = TemporalDecoderSettings()
    default_thr = float(clf.meta.get("event_threshold", 0.5))
    bout_states = []
    todo_ep = []

    for mid, grp in cohort:
        r = rows[mid]
        p = find_npz(args.cache_root, mid, r.get("mask_version", "v1"))
        if p is None:
            continue
        bf = BoutFeatures.load(p)
        fps = float(bf.meta.get("fps", 6.0))
        sg = SoftIBJJFStateGraph.run_on_arrays(bf.arrays, bf.frame_hw, fps=fps)
        eps, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=fps, state_graph=sg, merge_gap_sec=cfg.merge_gap_sec)
        p4_list = clf.predict_episodes(eps)
        base_tally, _ = build_tally_from_episode_posteriors(bf, eps, p4_list, sg, cfg, default_event_threshold=default_thr)
        gt = r["ground_truth"]
        base_mae = pair_mae(gt["points_a"], gt["points_b"], base_tally.pts_right, base_tally.pts_left)

        esc_indices = []
        for ei, (ep, p4) in enumerate(zip(eps, p4_list)):
            reason = should_escalate_episode(ep, p4)
            if reason is None:
                continue
            key = f"{mid}#ep{ei}#{ep.arm}#{ep.t0:.2f}"
            esc_indices.append((ei, key, reason))
            if key not in cached_ep:
                b64, nf = extract_ep_crop_sheet_b64(bf, ep.t0, ep.t1, ep.arm, max_k=8)
                if b64 is not None:
                    todo_ep.append((key, ep.arm, b64, nf))

        bout_states.append({
            "mid": mid, "group": grp, "row": r, "bf": bf, "sg": sg, "eps": eps,
            "p4_base": p4_list, "base_tally": base_tally, "base_mae": base_mae, "esc": esc_indices,
        })

    if todo_ep:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required for uncached API calls.")
        with ep_cache_path.open("a") as fout, ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(call_decision_episode, api_key, k, arm, b64, nf): k for k, arm, b64, nf in todo_ep}
            for fut in as_completed(futs):
                rec = fut.result()
                cached_ep[rec["key"]] = rec
                fout.write(json.dumps(rec) + "\n")
                fout.flush()

    def eval_2a(mode: str, w_d1: float) -> dict[str, Any]:
        maes_all, maes_c, maes_cl = [], [], []
        for st in bout_states:
            new_p4 = [p.copy() for p in st["p4_base"]]
            for ei, key, reason in st["esc"]:
                rec = cached_ep.get(key)
                if not rec or rec.get("blocked"):
                    continue
                q_d1 = float(rec["p_pts_choice"])
                pv_d1 = np.asarray(rec["pv"], dtype=np.float64)
                p4_d1 = np.array([1.0 - q_d1, q_d1 * pv_d1[0], q_d1 * pv_d1[1], q_d1 * pv_d1[2]], dtype=np.float64)
                if (mode == "uncertain" and reason in ("uncertain_q", "uncertain_val")) or mode == "boost_recall":
                    mix = (1.0 - w_d1) * new_p4[ei] + w_d1 * p4_d1
                    new_p4[ei] = mix / max(1e-9, float(mix.sum()))
            tally, _ = build_tally_from_episode_posteriors(st["bf"], st["eps"], new_p4, st["sg"], cfg, default_event_threshold=default_thr)
            gt = st["row"]["ground_truth"]
            m = pair_mae(gt["points_a"], gt["points_b"], tally.pts_right, tally.pts_left)
            maes_all.append(m)
            (maes_c if st["group"] == "bucket_c" else maes_cl).append(m)
        return {
            "all_mae": round(float(np.mean(maes_all)), 4),
            "bucket_c_mae": round(float(np.mean(maes_c)), 4),
            "clean_mae": round(float(np.mean(maes_cl)), 4),
        }

    out: dict[str, Any] = {
        "exp2a": {
            "n_bouts": len(bout_states),
            "baseline_all_mae": round(float(np.mean([st["base_mae"] for st in bout_states])), 4),
            "uncertain_w0.40": eval_2a("uncertain", 0.40),
            "boost_recall_w0.50": eval_2a("boost_recall", 0.50),
        }
    }

    if not args.skip_video:
        pick_c = [
            "fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216",
            "fac_ibjjf_hud_1TXZKaNWtHE_06454",
        ] + [m for m in bucket_c_ids if m not in ("fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216", "fac_ibjjf_hud_1TXZKaNWtHE_06454")][:8]
        zero_clean = [m for m in clean_ids if int(rows[m]["ground_truth"]["points_a"]) + int(rows[m]["ground_truth"]["points_b"]) == 0][:5]
        nonzero_clean = [m for m in clean_ids if 2 <= int(rows[m]["ground_truth"]["points_a"]) + int(rows[m]["ground_truth"]["points_b"]) <= 8][:5]
        vid_cohort = [(m, "bucket_c") for m in pick_c] + [(m, "clean") for m in (zero_clean + nonzero_clean)]

        def dl_one(mid: str) -> Path:
            dst = clips_dir / f"{mid}.mp4"
            if not dst.exists():
                subprocess.run(["gcloud", "storage", "cp", "-q", rows[mid]["gcs_masked_uri"], str(dst)], check=True)
            return dst

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(dl_one, [m for m, _ in vid_cohort]))

        cached_win: dict[str, dict[str, Any]] = {}
        if win_cache_path.exists():
            for line in win_cache_path.read_text().splitlines():
                if line.strip():
                    o = json.loads(line)
                    cached_win[o["key"]] = o

        todo_w = []
        for mid, _ in vid_cohort:
            dur = float(rows[mid]["duration_sec"])
            src = clips_dir / f"{mid}.mp4"
            t = 0.0
            while t < dur - 2.0:
                w = min(20.0, dur - t)
                k = f"{mid}@{t:.0f}_{w:.0f}"
                if k not in cached_win:
                    todo_w.append((k, src, t, w))
                t += 20.0

        if todo_w:
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is required for uncached API calls.")
            with win_cache_path.open("a") as fout, ThreadPoolExecutor(max_workers=10) as ex:
                futs = {ex.submit(call_decision_video_window, api_key, k, src, wt, wd): k for k, src, wt, wd in todo_w}
                for fut in as_completed(futs):
                    rec = fut.result()
                    cached_win[rec["key"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
        out["exp2b_windows_cached"] = len(cached_win)

    (args.out_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
