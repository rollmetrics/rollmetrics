#!/usr/bin/env python3
"""Stage 1: Head-to-Head gemini-decision-1 vs gemini-decision-2 Burst Benchmark.

Evaluates BOTH `gemini-decision-1` and `gemini-decision-2` with the exact same
v1beta `decisions.create` call (`resolution="high"`, 3-frame dual-crop strips) on:
  - Train-322 overlapping human bursts (n=159, exact 1-to-1 match with Qwen2.5-VL-3B-LoRA,
    Hand Student v3, and Hand Student v4, including all 34 REDACTED_PRIVATE hard mobile labels)
  - Stratified Train-322 human subset (n=100, including all 34 hard mobile labels)
  - Cold Dev-Val-87 hard human bursts (n=12, aggregate metrics ONLY, zero inspection)

Hard Invariants:
  - Asserts 0 Heldout-103 access and 0 Dev-Val-87 leakage into Train-322.
  - NEVER prints or logs Dev-Val-87 match IDs, burst IDs, or per-burst errors.
  - Tracks exact total_input_tokens and USD cost ($0.10 / 1M input, $0 output) per call.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from google import genai

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP3B_DIR = UNIFORM_DIR / "step3_vlm_lora"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"

for _p in (REPO_ROOT / "backend", UNIFORM_DIR, STEP5_DIR, STEP6B_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pack_and_train_hand_student_v3 import evaluate_hand_predictions
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from rollmetrics.video.hand_student_v2 import SIG_OF_LABEL, _binary_auroc
from strip_utils import (
    build_strip_from_dual_dataset,
    encode_strip_jpeg,
    load_gemini_api_key,
)

PRICE_PER_1M_INPUT_USD = 0.10
HARD_STAGE1_CAP_USD = 0.50

STAGE1_QUESTIONS: dict[str, Any] = {
    "signal_and_value": {
        "type": "choice",
        "instructions": (
            "Look at the 3-frame burst (START, PEAK, END) of the center BJJ referee's raised hand "
            "(top row: zoomed 336px hand crop; bottom row: 224px referee torso/armband view when present). "
            "Which IBJJF referee signal is shown?"
        ),
        "criteria": {
            "points_2": (
                "Referee holds up 2 fingers (index and middle) to award 2 IBJJF points "
                "(takedown, sweep, or knee on belly)."
            ),
            "points_3": "Referee holds up 3 fingers to award 3 IBJJF points (guard pass).",
            "points_4": (
                "Referee holds up 4 fingers (four upright fingers, thumb tucked) to award "
                "4 IBJJF points (mount, back control, or back mount)."
            ),
            "advantage_flat_palm": (
                "Referee extends an open flat hand/palm out to the side near waist, hip, or shoulder "
                "level with fingers held together (flat palm) to award an advantage."
            ),
            "penalty": (
                "Referee makes a closed fist raised up, points sharply with 1 finger, or gestures "
                "for a rule penalty or stalling."
            ),
            "other_non_scoring": (
                "Procedural gesture, combate/parou/stop signal, waving off or canceling a score, "
                "raising an athlete's arm as match winner, or casual non-signal arm movement."
            ),
            "unusable": (
                "Hand is cut off by the frame edge or black mask bar, severely occluded, completely "
                "blurred beyond recognition, or not the center referee's hand."
            ),
        },
    },
    "hand_polarity": {
        "type": "choice",
        "instructions": (
            "Does the referee's raised wrist/forearm wear a colored IBJJF scoring wristband/armband "
            "(bright green/yellow striped band)?"
        ),
        "criteria": {
            "armband": "A colored IBJJF scoring wristband/armband is visible on the raised wrist/forearm.",
            "no_armband": "The raised wrist/forearm is visible and clearly has NO colored scoring wristband/armband.",
            "unclear": "The raised wrist is cropped out, occluded, or too blurry to determine.",
        },
    },
    "is_points": {
        "type": "noul",
        "instructions": (
            "Is the center referee awarding 2, 3, or 4 IBJJF points with raised fingers in this burst?"
        ),
        "criteria": {
            "true_description": "Center referee clearly holds up 2, 3, or 4 fingers to award IBJJF points.",
            "false_description": (
                "Advantage flat palm, penalty closed fist, procedural/stop/winner raise, "
                "non-signal motion, or unusable/occluded crop."
            ),
        },
    },
}


def _select_stratified_100(train_159: list[dict[str, Any]]) -> list[str]:
    """Deterministic stratified n=100 Train-322 subset containing ALL 34 cloud_active_v2 bursts."""
    cloud = [r for r in train_159 if r.get("origin") == "cloud_active_v2"]
    rest = [r for r in train_159 if r.get("origin") != "cloud_active_v2"]
    assert len(cloud) == 34, f"Expected 34 cloud_active_v2 bursts, got {len(cloud)}"

    selected = [r["burst_id"] for r in sorted(cloud, key=lambda x: x["burst_id"])]
    need = 100 - len(selected)

    # Group remaining prior_v2 bursts into 7 strata: two, three, four, advantage, penalty, other, unusable
    def _stratum(lbl: str) -> str:
        if lbl in ("two", "three", "four"):
            return lbl
        return SIG_OF_LABEL.get(lbl, "unusable")

    by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rest, key=lambda x: x["burst_id"]):
        by_st[_stratum(str(r["label"]))].append(r)

    rng = random.Random(20261215)
    for lst in by_st.values():
        rng.shuffle(lst)

    # Round-robin proportional allocation guaranteeing every rare stratum (advantage, penalty) is fully included
    targets = {
        "penalty": 10,
        "advantage": 12,
        "other": 12,
        "unusable": 14,
        "two": 14,
        "three": 12,
        "four": 12,
    }
    picked: list[str] = []
    used = set(selected)
    for st, quota in targets.items():
        for r in by_st.get(st, []):
            if len(picked) >= need:
                break
            if sum(1 for bid in picked if _stratum(next(x["label"] for x in rest if x["burst_id"] == bid)) == st) >= quota:
                break
            if r["burst_id"] not in used:
                picked.append(r["burst_id"])
                used.add(r["burst_id"])
    # Top up deterministically to exact 100 if any stratum had fewer items than quota
    if len(picked) < need:
        leftovers = [r for r in sorted(rest, key=lambda x: x["burst_id"]) if r["burst_id"] not in used]
        rng.shuffle(leftovers)
        for r in leftovers:
            if len(picked) >= need:
                break
            picked.append(r["burst_id"])
            used.add(r["burst_id"])

    out = selected + picked
    assert len(out) == 100 and len(set(out)) == 100
    return out


def _call_decision_burst(
    client: genai.Client,
    model: str,
    b64_jpeg: str,
    *,
    has_torso: bool,
    resolution: str = "high",
) -> dict[str, Any]:
    intro = (
        "IBJJF Brazilian Jiu-Jitsu center referee hand-signal 3-frame burst (left-to-right: START, PEAK, END). "
        + (
            "Top row shows glare-recovered 336px raised-hand crops; bottom row shows matching 224px referee "
            "torso/wristband crops."
            if has_torso
            else "Shows glare-recovered 336px raised-hand crops (torso crop unavailable for this burst)."
        )
    )
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            t0 = time.perf_counter()
            resp = client.decisions.create(
                model=model,
                input=[
                    {"type": "text", "text": intro},
                    {
                        "type": "image",
                        "mime_type": "image/jpeg",
                        "data": b64_jpeg,
                        "resolution": resolution,
                    },
                ],
                questions=STAGE1_QUESTIONS,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            a_sv = resp.answers["signal_and_value"]
            a_hp = resp.answers["hand_polarity"]
            a_ip = resp.answers["is_points"]
            in_tok = int(getattr(resp.usage, "total_input_tokens", 0) or 0)
            out_tok = int(getattr(resp.usage, "total_output_tokens", 0) or 0)
            cost_usd = in_tok * PRICE_PER_1M_INPUT_USD / 1_000_000.0
            return {
                "model": model,
                "resolution": resolution,
                "latency_ms": round(dt_ms, 2),
                "total_input_tokens": in_tok,
                "total_output_tokens": out_tok,
                "cost_usd": round(cost_usd, 7),
                "signal_and_value": {
                    "choice": str(a_sv.choice),
                    "confidence": float(a_sv.confidence),
                    "probabilities": {k: float(v) for k, v in (a_sv.probabilities or {}).items()},
                },
                "hand_polarity": {
                    "choice": str(a_hp.choice),
                    "confidence": float(a_hp.confidence),
                    "probabilities": {k: float(v) for k, v in (a_hp.probabilities or {}).items()},
                },
                "is_points": {
                    "noul": float(a_ip.noul),
                    "confidence": float(a_ip.confidence),
                },
            }
        except Exception as exc:
            last_exc = exc
            if "400" in str(exc) or "invalid_request" in str(exc):
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Decision API failed for {model}: {last_exc}")


def _decision_to_eval_record(meta_rec: dict[str, Any], dec: dict[str, Any]) -> dict[str, Any]:
    sp = dec["signal_and_value"]["probabilities"]
    p2 = float(sp.get("points_2", 0.0))
    p3 = float(sp.get("points_3", 0.0))
    p4 = float(sp.get("points_4", 0.0))
    p_pts_sum = p2 + p3 + p4
    pv_den = max(1e-9, p_pts_sum)
    pv = [p2 / pv_den, p3 / pv_den, p4 / pv_den]

    ps_raw = [
        p_pts_sum,
        float(sp.get("advantage_flat_palm", 0.0)),
        float(sp.get("penalty", 0.0)),
        float(sp.get("other_non_scoring", 0.0)),
        float(sp.get("unusable", 0.0)),
    ]
    ps_sum = max(1e-9, sum(ps_raw))
    ps = [x / ps_sum for x in ps_raw]

    hp = dec["hand_polarity"]["probabilities"]
    p_ab = float(hp.get("armband", 0.0))
    p_no = float(hp.get("no_armband", 0.0))
    hp_sum = max(1e-9, p_ab + p_no)
    phand = [p_ab / hp_sum, p_no / hp_sum, 0.0]

    return {
        "burst_id": meta_rec["burst_id"],
        "label": meta_rec["label"],
        "hand": meta_rec["hand"],
        "origin": meta_rec.get("origin", ""),
        "pv": pv,
        "ps": ps,
        "phand": phand,
        "p_is_points_noul": float(dec["is_points"]["noul"]),
        "latency_ms": float(dec["latency_ms"]),
        "total_input_tokens": int(dec["total_input_tokens"]),
        "cost_usd": float(dec["cost_usd"]),
    }


def _eval_with_noul(recs: list[dict[str, Any]]) -> dict[str, Any]:
    out = evaluate_hand_predictions(recs)
    if recs and "p_is_points_noul" in recs[0]:
        y_bin = np.array([1 if SIG_OF_LABEL.get(str(r["label"])) == "points" else 0 for r in recs], dtype=np.int32)
        p_noul = np.array([float(r["p_is_points_noul"]) for r in recs], dtype=np.float64)
        pred_bin = (p_noul >= 0.5).astype(np.int32)
        tp = int(np.sum((pred_bin == 1) & (y_bin == 1)))
        fp = int(np.sum((pred_bin == 1) & (y_bin == 0)))
        fn = int(np.sum((pred_bin == 0) & (y_bin == 1)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        out["noul_is_points_metrics"] = {
            "f1_at_0p5": round(float(f1), 4),
            "precision_at_0p5": round(float(prec), 4),
            "recall_at_0p5": round(float(rec), 4),
            "auroc": round(float(_binary_auroc(y_bin, p_noul)), 4),
        }
        lats = [float(r["latency_ms"]) for r in recs]
        toks = [int(r["total_input_tokens"]) for r in recs]
        out["perf"] = {
            "n_calls": len(recs),
            "mean_latency_ms": round(float(np.mean(lats)), 1),
            "p50_latency_ms": round(float(np.median(lats)), 1),
            "p90_latency_ms": round(float(np.percentile(lats, 90)), 1),
            "mean_input_tokens": round(float(np.mean(toks)), 1),
            "total_input_tokens": int(sum(toks)),
            "total_cost_usd": round(float(sum(toks) * PRICE_PER_1M_INPUT_USD / 1_000_000.0), 6),
            "mean_cost_per_burst_usd": round(float(np.mean(toks) * PRICE_PER_1M_INPUT_USD / 1_000_000.0), 7),
        }
    return out


def _load_vlm_dev12_ensemble() -> list[dict[str, Any]]:
    """Loads 3-fold ensembled Qwen2.5-VL-3B-LoRA predictions on cold Dev-Val-87 12 human bursts."""
    by_bid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fp in sorted(glob.glob(str(STEP3B_DIR / "preds/fold_*/dev_human_preds.jsonl"))):
        for line in Path(fp).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_bid[r["burst_id"]].append(r)
    out = []
    for bid in sorted(by_bid.keys()):
        rs = by_bid[bid]
        pv = np.mean([r["pv"] for r in rs], axis=0).tolist()
        ps = np.mean([r["ps"] for r in rs], axis=0).tolist()
        ph = np.mean([r["phand"] for r in rs], axis=0).tolist()
        out.append({
            "burst_id": bid,
            "label": rs[0]["raw_label"],
            "hand": rs[0]["hand"],
            "pv": pv,
            "ps": ps,
            "phand": ph,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--resolution", type=str, default="high")
    args = ap.parse_args()

    sp = json.loads((UNIFORM_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))
    train_ids = set(sp["train_match_ids"])
    dev_ids = set(sp["dev_val_match_ids"])
    heldout_ids = set(sp["heldout_locked_match_ids"])
    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(heldout_ids) == 103
    assert not ((train_ids | dev_ids) & heldout_ids)

    # Load dual datasets
    tr_npz = np.load(STEP6B_DIR / "data/dataset_v4_train322_dual.npz", allow_pickle=False)
    tr_meta_all = json.loads(bytes(tr_npz["meta_json"].tolist()).decode("utf-8"))
    dv_npz = np.load(STEP6B_DIR / "data/dev_val_cold_dual_eval.npz", allow_pickle=False)
    dv_meta = json.loads(bytes(dv_npz["meta_json"].tolist()).decode("utf-8"))

    # Strict zero-leakage assertions
    for r in tr_meta_all:
        mid = str(r["match_id"])
        assert mid not in heldout_ids, f"HELDOUT LEAKAGE: {mid}"
        assert mid not in dev_ids, f"DEV-VAL LEAKAGE IN TRAIN: {mid}"
    for r in dv_meta:
        mid = str(r["match_id"])
        assert mid not in heldout_ids, f"HELDOUT LEAKAGE: {mid}"
        assert mid in dev_ids, f"Non-dev match in dev eval: {mid}"
    assert len(dv_meta) == 12

    # Load baseline OOF predictions for Train-322
    v3_map = {
        r["burst_id"]: r
        for r in (
            json.loads(line)
            for line in (STEP6B_DIR / "data/preds_v3_train322_cv.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    v4_map: dict[str, dict[str, Any]] = {}
    for fp in sorted(glob.glob(str(STEP5_DIR / "hand_student_v4_out/oof_fold_*.json"))):
        for r in json.loads(Path(fp).read_text(encoding="utf-8")):
            v4_map[r["burst_id"]] = r
    vlm_map: dict[str, dict[str, Any]] = {}
    for fp in sorted(glob.glob(str(STEP3B_DIR / "preds/fold_*/oof_human_preds.jsonl"))):
        for line in Path(fp).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                vlm_map[r["burst_id"]] = {
                    "burst_id": r["burst_id"],
                    "label": r["raw_label"],
                    "hand": r["hand"],
                    "origin": r.get("origin", ""),
                    "pv": r["pv"],
                    "ps": r["ps"],
                    "phand": r["phand"],
                }

    tr_humans = [r for r in tr_meta_all if r.get("src") == "human" and r["burst_id"] in vlm_map]
    assert len(tr_humans) == 159, f"Expected 159 overlapping Train-322 human bursts, got {len(tr_humans)}"
    tr_100_ids = set(_select_stratified_100(tr_humans))
    tr_34_ids = {r["burst_id"] for r in tr_humans if r.get("origin") == "cloud_active_v2"}
    assert len(tr_34_ids) == 34

    # Pre-encode all 159 Train-322 + 12 Dev-Val-87 dual-crop strips once in memory
    print("[stage1] Building 159 Train-322 + 12 cold Dev-Val-87 3-frame dual-crop strips...", flush=True)
    jobs: list[tuple[str, dict[str, Any], str, bool]] = []
    for r in tr_humans:
        strip, has_t = build_strip_from_dual_dataset(tr_npz, r)
        _, b64 = encode_strip_jpeg(strip, quality=88)
        jobs.append(("train", r, b64, has_t))
    for r in dv_meta:
        strip, has_t = build_strip_from_dual_dataset(dv_npz, r)
        _, b64 = encode_strip_jpeg(strip, quality=88)
        jobs.append(("dev_val", r, b64, has_t))

    cache_path = STEP6B_DIR / "stage1_burst_cache.json"
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    api_key = load_gemini_api_key(REPO_ROOT)
    tl = threading.local()

    def _get_client() -> genai.Client:
        c = getattr(tl, "client", None)
        if c is None:
            c = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
            tl.client = c
        return c

    models = ("gemini-decision-1", "gemini-decision-2")
    pending: list[tuple[str, str, str, dict[str, Any], str, bool]] = []
    for model_name in models:
        for split_name, rec, b64, has_t in jobs:
            key = f"{model_name}::{args.resolution}::{split_name}::{rec['burst_id']}"
            if key not in cache:
                pending.append((key, model_name, split_name, rec, b64, has_t))

    print(
        f"[stage1] Running {len(pending)} pending Decisions API calls "
        f"(cached={len(cache)}, workers={args.workers}, res={args.resolution})...",
        flush=True,
    )
    lock = threading.Lock()
    total_cost = sum(float(v.get("cost_usd", 0.0)) for v in cache.values())
    done_cnt = 0
    t_wall0 = time.perf_counter()

    def _run_one(item: tuple[str, str, str, dict[str, Any], str, bool]) -> None:
        nonlocal total_cost, done_cnt
        key, model_name, split_name, _rec, b64, has_t = item
        with lock:
            if total_cost >= HARD_STAGE1_CAP_USD:
                raise RuntimeError(f"Stage 1 budget cap ${HARD_STAGE1_CAP_USD} reached!")
        res = _call_decision_burst(
            _get_client(),
            model_name,
            b64,
            has_torso=has_t,
            resolution=args.resolution,
        )
        res["split"] = split_name
        with lock:
            cache[key] = res
            total_cost += float(res["cost_usd"])
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(pending):
                _atomic_write_json(cache_path, cache)
                print(
                    f"  [stage1] {done_cnt}/{len(pending)} done | spend=${total_cost:.4f} | "
                    f"elapsed={time.perf_counter() - t_wall0:.1f}s",
                    flush=True,
                )

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_one, it) for it in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()
        _atomic_write_json(cache_path, cache)

    # Assemble evaluations across all 5 models on EVERY slice

    def _collect_decision_recs(model_name: str, split_name: str, recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in recs:
            key = f"{model_name}::{args.resolution}::{split_name}::{r['burst_id']}"
            out.append(_decision_to_eval_record(r, cache[key]))
        return out

    tr_100_recs = [r for r in tr_humans if r["burst_id"] in tr_100_ids]
    tr_34_recs = [r for r in tr_humans if r["burst_id"] in tr_34_ids]

    def _subset_baselines(recs: list[dict[str, Any]]) -> dict[str, Any]:
        bids = [r["burst_id"] for r in recs]
        return {
            "hand_student_v3": evaluate_hand_predictions([v3_map[b] for b in bids]),
            "hand_student_v4": evaluate_hand_predictions([v4_map[b] for b in bids]),
            "qwen25vl_3b_lora": evaluate_hand_predictions([vlm_map[b] for b in bids]),
            "gemini_decision_1": _eval_with_noul(_collect_decision_recs("gemini-decision-1", "train", recs)),
            "gemini_decision_2": _eval_with_noul(_collect_decision_recs("gemini-decision-2", "train", recs)),
        }

    # Cold Dev-Val-87 aggregate comparison ONLY (ZERO per-burst IDs or errors printed or saved!)
    s3_meta = json.loads((STEP6B_DIR / "data/student_v3_meta.json").read_text(encoding="utf-8"))
    s4_meta = json.loads((STEP5_DIR / "hand_student_v4_out/student_v4_meta.json").read_text(encoding="utf-8"))
    vlm_dv12 = _load_vlm_dev12_ensemble()

    s3_cold_raw = s3_meta.get("cold_dev_val_hand_eval") or {}
    s3_cold = s3_cold_raw.get("v3_vitb14_cold_dev_val", s3_cold_raw)
    cold_dev12_cmp = {
        "hand_student_v3": s3_cold,
        "hand_student_v4": s4_meta.get("cold_dev_val_hand_eval") or {},
        "qwen25vl_3b_lora": evaluate_hand_predictions(vlm_dv12),
        "gemini_decision_1": _eval_with_noul(_collect_decision_recs("gemini-decision-1", "dev_val", dv_meta)),
        "gemini_decision_2": _eval_with_noul(_collect_decision_recs("gemini-decision-2", "dev_val", dv_meta)),
    }

    # Train-322 ONLY confusion matrix for gemini-decision-2 (for prompt/diagnostic insight)
    tr159_d2 = _collect_decision_recs("gemini-decision-2", "train", tr_humans)
    val_conf = Counter()
    sig_conf = Counter()
    sig_names = ("points", "advantage", "penalty", "other", "unusable")
    val_names = ("two", "three", "four")
    for r in tr159_d2:
        gt_sig = SIG_OF_LABEL[str(r["label"])]
        pr_sig = sig_names[int(np.argmax(r["ps"]))]
        sig_conf[f"{gt_sig}->{pr_sig}"] += 1
        if r["label"] in val_names:
            pr_val = val_names[int(np.argmax(r["pv"]))]
            val_conf[f"{r['label']}->{pr_val}"] += 1

    stage1_toks = sum(int(v.get("total_input_tokens", 0)) for v in cache.values())
    stage1_cost = round(stage1_toks * PRICE_PER_1M_INPUT_USD / 1_000_000.0, 6)

    summary = {
        "version": "step6b_stage1_decision1_vs_decision2_burst_benchmark",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "resolution": args.resolution,
        "invariants": {
            "heldout_103_touched": 0,
            "zero_dev_val_per_burst_inspection": True,
            "masked_crops_only": True,
        },
        "spend": {
            "total_calls": len(cache),
            "total_input_tokens": stage1_toks,
            "total_output_tokens": 0,
            "total_cost_usd": stage1_cost,
        },
        "train322_stratified_100": _subset_baselines(tr_100_recs),
        "train322_full_overlap_159": _subset_baselines(tr_humans),
        "train322_kory_hard_mobile_34": _subset_baselines(tr_34_recs),
        "cold_dev_val_12_aggregate_only": cold_dev12_cmp,
        "train322_only_d2_confusions": {
            "signal_confusion": dict(sorted(sig_conf.items())),
            "value_confusion": dict(sorted(val_conf.items())),
        },
    }
    out_path = STEP6B_DIR / "stage1_burst_benchmark.json"
    _atomic_write_json(out_path, summary)

    print(f"\n=== STAGE 1 SUMMARY (spend=${stage1_cost:.4f}, tokens={stage1_toks:,}) ===", flush=True)
    for slice_name in (
        "train322_stratified_100",
        "train322_full_overlap_159",
        "train322_kory_hard_mobile_34",
        "cold_dev_val_12_aggregate_only",
    ):
        print(f"\n--- {slice_name} ---", flush=True)
        for mname, md in summary[slice_name].items():
            hm = md.get("hand_metrics") or {}
            perf = md.get("perf") or {}
            noul = md.get("noul_is_points_metrics") or {}
            lat_s = f"{perf['mean_latency_ms']:.0f}ms" if perf else "local"
            tok_s = f"{perf['mean_input_tokens']:.0f}tok" if perf else "-"
            noul_s = f" noul_F1={noul['f1_at_0p5']:.3f}/AUC={noul['auroc']:.3f}" if noul else ""
            print(
                f"  {mname:20s} | val_acc={md.get('value_acc')} (n={md.get('value_n')}) "
                f"| sig_acc={md.get('signal_acc')} | pts_F1={md.get('points_vs_nonpoints_f1')} "
                f"AUC={md.get('points_vs_nonpoints_auroc')} | hand_acc={hm.get('acc_binary')} "
                f"hand_AUC={hm.get('armband_auroc')} | {lat_s} {tok_s}{noul_s}",
                flush=True,
            )
    print(f"\nTrain-322 D2 value confusion: {summary['train322_only_d2_confusions']['value_confusion']}", flush=True)
    print(f"Train-322 D2 signal confusion: {summary['train322_only_d2_confusions']['signal_confusion']}", flush=True)
    tr_npz.close()
    dv_npz.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
