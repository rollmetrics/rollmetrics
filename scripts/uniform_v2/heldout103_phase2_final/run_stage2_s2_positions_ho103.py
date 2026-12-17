#!/usr/bin/env python3
"""Stage 2 (~$1.25 API): Frozen Sprint 2 Ref-Blind BJJ Position Mapping on Heldout-103.

Executes strictly frozen Sprint 2 logic byte-for-byte on 103/103 unseen matches:
  - Stage 2A: Ref-blind 384x384 athlete-pair crops (100% masked MP4, -an, ref_box + ref_kp
    black-masked) + whole-match gemini-decision-2 (resolution="medium", chunk_size=120).
  - Stage 2B ($0 API): Frozen Viterbi + IBJJFRefereeEngine decoding using exact Train-322
    frozen parameters from sprint2_results.json:
      trans_pen=1.35, dom_switch_pen=2.2, prior_alpha=0.0, min_hold_sec=3.0,
      min_transition_conf=0.22, takedown_via_scramble=True, keep_guard_through_turtle=True,
      award_time_shift_sec=1.5, sub_finish_thr=0.39.

Strict Vault Invariants:
  - 100% masked GCS MP4s (-an), fallback temp MP4s deleted inside finally:.
  - ZERO Heldout-103 match IDs, predictions, timelines, or errors logged anywhere.
  - Thread-safe UnifiedCycleBudgetGuard strictly enforcing <= $12.00 USD cumulative cap.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

VAULT_DIR = Path(__file__).resolve().parent
if str(VAULT_DIR) not in sys.path:
    sys.path.insert(0, str(VAULT_DIR))

from common_vault103 import (
    CACHE_S2_POSITIONS_DIR,
    FX4_HELDOUT_LOCAL_DIR,
    HARD_MAX_BUDGET_USD,
    SPRINT2_DIR,
    TIMELINES_S2_HO_DIR,
    UnifiedCycleBudgetGuard,
    assert_masked_vault_uri,
    atomic_write_json,
    load_heldout103_context,
)

assert VAULT_DIR.is_dir()

from classify_positions_d2 import Decision2PositionRunner
from common_sprint2 import (
    CACHE_409_DIR,
    CANONICAL_POSITIONS,
    GCSHelper,
    load_allowed_gold_records,
    load_gemini_api_key,
    load_strict_split,
)
from decode_position_timeline import (
    DecoderParams,
    decode_match_timeline_and_score,
)
from eval_sprint2_position_map import (
    _compute_empirical_priors,
    _fit_l2_logistic,
    _predict_l2_logistic,
    _sub_feature_vector,
)
from extract_athlete_crops import (
    _decode_frames_ffmpeg_pipe,
    build_athlete_pair_tracks,
    crop_ref_blind_athlete_pair,
    select_sample_timestamps,
)


class _Stage2GuardAdapter:
    """Thin wrapper tagging Decision2PositionRunner calls with stage='stage2_positions'."""

    def __init__(self, guard: UnifiedCycleBudgetGuard) -> None:
        self._g = guard

    @property
    def spent_usd(self) -> float:
        return self._g.spent_pricing_table_usd

    def reserve(self, amount_usd: float) -> float:
        return self._g.reserve(amount_usd)

    def release(self, reserved_usd: float) -> None:
        self._g.release(reserved_usd)

    def record_call(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        tag: str,
        split_v2: str,
        reserved_usd: float = 0.0,
        status: str = "completed",
    ) -> float:
        return self._g.record_call(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            service_tier="standard",
            stage="stage2_positions",
            tag=tag,
            split_v2=split_v2,
            reserved_usd=reserved_usd,
            status=status,
        )


def extract_match_athlete_crops_ho(
    mid: str,
    masked_uri: str,
    gcs: GCSHelper,
    *,
    ho_set: set[str],
    non_ho_set: set[str],
    quarantined_set: set[str],
    crop_size: int = 384,
    max_frames: int = 108,
    threads: int = 2,
) -> dict[str, Any]:
    """Identical to Sprint 2 extract_match_athlete_crops, reading FX4_HELDOUT_LOCAL_DIR."""
    safe_uri = assert_masked_vault_uri(masked_uri, mid, ho_set, non_ho_set, quarantined_set)
    t0 = time.perf_counter()

    fx4_path = FX4_HELDOUT_LOCAL_DIR / mid / "features.npz"
    with np.load(fx4_path, allow_pickle=False) as fz:
        tracks = build_athlete_pair_tracks(fz)

    fh, fw = tracks["frame_hw"]
    target_ts = select_sample_timestamps(tracks, max_frames=max_frames)
    if not target_ts:
        raise RuntimeError("No sample timestamps generated for Heldout match")

    decoded: dict[int, np.ndarray] = {}
    io_mode = "http_vt_pipe"
    url = gcs.https_url(safe_uri)
    for attempt in range(2):
        tok = gcs.token(force=(attempt > 0))
        decoded = _decode_frames_ffmpeg_pipe(
            url,
            fw=fw,
            fh=fh,
            target_ts=target_ts,
            headers=f"Authorization: Bearer {tok}\r\n",
            pipe_fps_expr="2/3",
            pipe_fps_val=2.0 / 3.0,
            threads=threads,
            use_hwaccel=(attempt == 0),
        )
        if len(decoded) >= max(5, int(0.85 * len(target_ts))):
            if attempt > 0:
                io_mode = "http_cpu_pipe"
            break

    if len(decoded) < max(5, int(0.85 * len(target_ts))):
        io_mode = "temp_mp4_fallback"
        tmp_dir = Path(tempfile.mkdtemp(prefix="rm_vault_s2_"))
        tmp_mp4 = tmp_dir / "masked.mp4"
        try:
            gcs.download_to_file(safe_uri, tmp_mp4)
            decoded = _decode_frames_ffmpeg_pipe(
                str(tmp_mp4),
                fw=fw,
                fh=fh,
                target_ts=target_ts,
                headers=None,
                pipe_fps_expr="2/3",
                pipe_fps_val=2.0 / 3.0,
                threads=threads,
                use_hwaccel=False,
            )
        finally:
            with contextlib.suppress(OSError):
                if tmp_mp4.exists():
                    tmp_mp4.unlink()
            with contextlib.suppress(OSError):
                if tmp_dir.exists():
                    tmp_dir.rmdir()

    fx4_t = tracks["t"]
    crops: list[np.ndarray] = []
    frames_meta: list[dict[str, Any]] = []
    n_ref_in_crop = 0
    n_ref_masked = 0

    for ti, ts in enumerate(target_ts):
        bgr = decoded.get(ti)
        if bgr is None:
            continue
        fx4_idx = int(np.argmin(np.abs(fx4_t - ts)))
        crop_img, cinfo = crop_ref_blind_athlete_pair(bgr, tracks, fx4_idx, crop_size=crop_size)
        crops.append(crop_img)
        if cinfo["ref_in_crop"]:
            n_ref_in_crop += 1
        if cinfo["ref_masked"]:
            n_ref_masked += 1
        frames_meta.append(
            {
                "frame_idx": len(crops) - 1,
                "t_sec": round(float(ts), 2),
                "fx4_idx": fx4_idx,
                **cinfo,
            }
        )

    elapsed_sec = time.perf_counter() - t0
    n_ok = len(crops)
    return {
        "match_id": mid,
        "duration_sec": round(float(fx4_t[-1]), 2),
        "frame_hw": [fh, fw],
        "crop_size": crop_size,
        "io_mode": io_mode,
        "extract_sec": round(elapsed_sec, 2),
        "n_requested": len(target_ts),
        "n_extracted": n_ok,
        "ref_in_crop_pct": round(100.0 * n_ref_in_crop / max(1, n_ok), 2),
        "ref_masked_pct": round(100.0 * n_ref_masked / max(1, n_ok), 2),
        "ref_masked_given_in_crop_pct": round(100.0 * n_ref_masked / max(1, n_ref_in_crop), 2),
        "crops": crops,
        "frames_meta": frames_meta,
    }


def run_stage2_positions_ho(
    ho_ctx: dict[str, Any],
    guard: UnifiedCycleBudgetGuard,
    *,
    workers: int = 8,
    ffmpeg_sem_n: int = 5,
) -> dict[str, Any]:
    CACHE_S2_POSITIONS_DIR.mkdir(parents=True, exist_ok=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    gold = ho_ctx["gold_by_id"]
    pending = [m for m in ho_ids if not (CACHE_S2_POSITIONS_DIR / f"{m}.json").is_file()]
    print(
        f"[Stage 2A Ref-Blind Positions] total=103 | cached={103 - len(pending)} | pending={len(pending)} "
        f"| spent=${guard.spent_pricing_table_usd:.4f} / ${guard.max_budget_usd:.2f}",
        flush=True,
    )

    t_wall0 = time.perf_counter()
    failed_cnt = 0
    if pending:
        runner = Decision2PositionRunner(load_gemini_api_key(), _Stage2GuardAdapter(guard))  # type: ignore[arg-type]
        gcs = GCSHelper()
        ffmpeg_sem = threading.Semaphore(max(1, ffmpeg_sem_n))
        lock = threading.Lock()
        done_cnt = 0
        ext_secs: list[float] = []
        api_ms_list: list[float] = []
        frame_cnts: list[int] = []
        ref_mask_given_pcts: list[float] = []

        def _process_one(mid: str) -> None:
            nonlocal done_cnt
            rec = gold[mid]
            uri = str(rec["gcs_masked_uri"])
            with ffmpeg_sem:
                ext = extract_match_athlete_crops_ho(
                    mid,
                    uri,
                    gcs,
                    ho_set=ho_ctx["heldout_set"],
                    non_ho_set=ho_ctx["non_heldout_set"],
                    quarantined_set=ho_ctx["quarantined_set"],
                    crop_size=384,
                    max_frames=108,
                    threads=2,
                )

            d2 = runner.score_match_crops(
                ext["crops"],
                ext["frames_meta"],
                resolution="medium",
                chunk_size=120,
                context_overlap=2,
                ask_submission_noul=True,
                tag="vault_s2_positions_ho103",
                split_v2="heldout_103",
                jpeg_quality=85,
            )

            doc: dict[str, Any] = {
                "match_id": mid,
                "split": "heldout_103",
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "duration_sec": ext["duration_sec"],
                "frame_hw": ext["frame_hw"],
                "crop_size": ext["crop_size"],
                "io_mode": ext["io_mode"],
                "extract_sec": ext["extract_sec"],
                "n_requested": ext["n_requested"],
                "n_frames": d2["n_frames"],
                "n_chunks": d2["n_chunks"],
                "n_questions": d2["n_questions"],
                "ref_in_crop_pct": ext["ref_in_crop_pct"],
                "ref_masked_pct": ext["ref_masked_pct"],
                "ref_masked_given_in_crop_pct": ext["ref_masked_given_in_crop_pct"],
                "model": d2["model"],
                "resolution": d2["resolution"],
                "total_input_tokens": d2["total_input_tokens"],
                "total_output_tokens": d2["total_output_tokens"],
                "cost_usd": d2["cost_usd"],
                "api_latency_ms": d2["api_latency_ms"],
                "prohibited_fallback": d2["prohibited_fallback"],
                "prohibited_skipped": d2["prohibited_skipped"],
                "match_end_submission_noul": d2["match_end_submission_noul"],
                "match_end_submission_confidence": d2["match_end_submission_confidence"],
                "frames": d2["frames"],
            }
            atomic_write_json(CACHE_S2_POSITIONS_DIR / f"{mid}.json", doc)

            with lock:
                done_cnt += 1
                ext_secs.append(float(ext["extract_sec"]))
                api_ms_list.append(float(d2["api_latency_ms"]))
                frame_cnts.append(int(d2["n_frames"]))
                ref_mask_given_pcts.append(float(ext["ref_masked_given_in_crop_pct"]))
                if done_cnt % 15 == 0 or done_cnt == len(pending):
                    el = time.perf_counter() - t_wall0
                    print(
                        f"  [Stage 2A] done={done_cnt}/{len(pending)} | "
                        f"mean_frames={np.mean(frame_cnts):.1f} | "
                        f"ref_mask_in_crop={np.mean(ref_mask_given_pcts):.2f}% | "
                        f"ext={np.mean(ext_secs):.1f}s | api={np.mean(api_ms_list):.0f}ms | "
                        f"spent=${guard.spent_pricing_table_usd:.4f} | elapsed={el:.0f}s",
                        flush=True,
                    )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_process_one, mid) for mid in pending]
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        fut.result()
                    except Exception as exc:
                        with lock:
                            failed_cnt += 1
                        print(
                            f"  [Stage 2A][WARN] Worker error count={failed_cnt}: {type(exc).__name__}",
                            flush=True,
                        )
                        if "BudgetExceededError" in type(exc).__name__:
                            raise
        finally:
            gcs.close()

    # Aggregate-only hygiene audit (ZERO Heldout match IDs!)
    n_cached = 0
    tot_in = 0
    tot_cost = 0.0
    all_n_frames: list[int] = []
    all_ref_in: list[float] = []
    all_ref_mask: list[float] = []
    all_ref_mask_given: list[float] = []
    n_prohib = 0
    for mid in ho_ids:
        fp = CACHE_S2_POSITIONS_DIR / f"{mid}.json"
        if not fp.is_file():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        n_cached += 1
        tot_in += int(d.get("total_input_tokens", 0))
        tot_cost += float(d.get("cost_usd", 0.0))
        all_n_frames.append(int(d.get("n_frames", 0)))
        all_ref_in.append(float(d.get("ref_in_crop_pct", 0.0)))
        all_ref_mask.append(float(d.get("ref_masked_pct", 0.0)))
        all_ref_mask_given.append(float(d.get("ref_masked_given_in_crop_pct", 0.0)))
        if d.get("prohibited_fallback"):
            n_prohib += 1

    summary = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_cached": n_cached,
        "failed_cnt": failed_cnt,
        "stage2_input_tokens": tot_in,
        "stage2_cost_usd": round(tot_cost, 6),
        "mean_cost_per_match_usd": round(tot_cost / max(1, n_cached), 6),
        "mean_frames_per_match": round(float(np.mean(all_n_frames)), 2) if all_n_frames else 0.0,
        "mean_ref_in_crop_pct": round(float(np.mean(all_ref_in)), 2) if all_ref_in else 0.0,
        "mean_ref_masked_pct": round(float(np.mean(all_ref_mask)), 2) if all_ref_mask else 0.0,
        "mean_ref_masked_given_in_crop_pct": round(float(np.mean(all_ref_mask_given)), 2)
        if all_ref_mask_given
        else 0.0,
        "prohibited_fallback_matches": n_prohib,
        "wall_sec": round(time.perf_counter() - t_wall0, 1),
    }
    atomic_write_json(CACHE_S2_POSITIONS_DIR / "_stage2_ho103_summary.json", summary)
    print(
        f"[Stage 2A COMPLETE] cached={n_cached}/103 | cost=${tot_cost:.4f} | "
        f"mean_frames={summary['mean_frames_per_match']} | "
        f"ref_masked={summary['mean_ref_masked_pct']}% (given_in_crop={summary['mean_ref_masked_given_in_crop_pct']}%)",
        flush=True,
    )
    assert n_cached == 103, f"Expected 103/103 Stage 2 position caches, got {n_cached}"
    return summary


def decode_frozen_s2_timelines_ho(ho_ctx: dict[str, Any]) -> None:
    """Decodes 103/103 Heldout timelines using strictly frozen Train-322 Sprint 2 parameters ($0 API)."""
    TIMELINES_S2_HO_DIR.mkdir(parents=True, exist_ok=True)
    s2_res = json.loads((SPRINT2_DIR / "sprint2_results.json").read_text(encoding="utf-8"))
    fr = s2_res["frozen_decoder"]

    frozen_params = DecoderParams(
        trans_pen=float(fr["trans_pen"]),
        dom_switch_pen=float(fr["dom_switch_pen"]),
        min_hold_sec=float(fr["min_hold_sec"]),
        min_transition_conf=float(fr["min_transition_conf"]),
        prior_alpha=float(fr["prior_alpha"]),
        takedown_via_scramble=bool(fr["takedown_via_scramble"]),
        keep_guard_through_turtle=bool(fr["keep_guard_through_turtle"]),
        award_time_shift_sec=float(fr["award_time_shift_sec"]),
        sub_finish_thr=float(fr["sub_cal_threshold"]),
    )

    # Re-fit Sprint 2's 6-dim L2 (l2=3.0) submission calibrator strictly on Train-322
    # and assert byte-for-byte parity with sprint2_results.json["frozen_decoder"]!
    sp = load_strict_split()
    gold_409 = load_allowed_gold_records(sp)
    train_ids: list[str] = list(sp["train_ids"])
    cache_tr = {
        m: json.loads((CACHE_409_DIR / f"{m}.json").read_text(encoding="utf-8")) for m in train_ids
    }
    pi_train_all = _compute_empirical_priors(train_ids, cache_tr)
    for k_i, k in enumerate(CANONICAL_POSITIONS):
        assert abs(float(pi_train_all[k_i]) - float(fr["train322_empirical_priors"][k])) < 1e-4

    X_tr = []
    y_tr = []
    for m in train_ids:
        dec_m = decode_match_timeline_and_score(
            cache_tr[m], frozen_params, gold_row=gold_409[m], class_priors=pi_train_all
        )
        X_tr.append(_sub_feature_vector(dec_m["submission_features"]))
        y_tr.append(1.0 if str(gold_409[m].get("end_method") or "").lower() == "submission" else 0.0)
    w_fr, b_fr, mu_fr, sd_fr = _fit_l2_logistic(
        np.stack(X_tr, axis=0), np.array(y_tr, dtype=np.float64), l2=3.0
    )
    assert np.allclose(w_fr, np.array(fr["sub_cal_weights"], dtype=np.float64), atol=1e-3), (
        "Sprint 2 frozen Train-322 sub weights parity check failed!"
    )
    assert abs(float(b_fr) - float(fr["sub_cal_bias"])) < 1e-3, (
        "Sprint 2 frozen Train-322 sub bias parity check failed!"
    )

    # Decode all 103 Heldout matches cold with ZERO tuning and ZERO per-match logging
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    gold_ho = ho_ctx["gold_by_id"]
    n_tot_ivs = 0
    n_tot_trans = 0
    for mid in ho_ids:
        doc = json.loads((CACHE_S2_POSITIONS_DIR / f"{mid}.json").read_text(encoding="utf-8"))
        dec_pre = decode_match_timeline_and_score(
            doc, frozen_params, gold_row=gold_ho[mid], class_priors=pi_train_all
        )
        x_h = _sub_feature_vector(dec_pre["submission_features"])[None, :]
        p_h = float(_predict_l2_logistic(x_h, w_fr, b_fr, mu_fr, sd_fr)[0])
        dec = decode_match_timeline_and_score(
            doc,
            frozen_params,
            gold_row=gold_ho[mid],
            class_priors=pi_train_all,
            sub_score_override=p_h,
        )
        atomic_write_json(TIMELINES_S2_HO_DIR / f"{mid}.json", dec)
        n_tot_ivs += len(dec.get("intervals") or [])
        n_tot_trans += int(dec.get("n_scoring_transitions_awarded", 0))

    print(
        f"[Stage 2B Timelines COMPLETE] decoded=103/103 | parity_train322=OK | "
        f"mean_intervals={n_tot_ivs / 103.0:.1f} | total_awarded_transitions={n_tot_trans}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ffmpeg-sem", type=int, default=5)
    ap.add_argument("--budget-cap", type=float, default=HARD_MAX_BUDGET_USD)
    args = ap.parse_args()

    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.budget_cap)
    run_stage2_positions_ho(ho_ctx, guard, workers=args.workers, ffmpeg_sem_n=args.ffmpeg_sem)
    decode_frozen_s2_timelines_ho(ho_ctx)
    print(f"[Stage 2 ALL DONE] Final budget snapshot: {guard.snapshot()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
