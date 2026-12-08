#!/usr/bin/env python3
"""Pillar 3 v2: Multi-frame quality-weighted hand-crop classifier probe.

Evaluates venue-held-out GroupKFold cross-validation on the updated 254 human
hand-burst labels (`knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl`)
plus non-overlapping Neon/Hydrogen VLM teacher labels (`prelabels_v1.jsonl`),
and probes multi-venue `fx2-wide-prox-raise-6fps` episode caches combining
6 fps `r_emb`, 15 fps dense `dr_emb`, and `r_crop_jpeg` sharpness cues.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (BACKEND_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_hand_from_labels as M
import train_hand_student as S
from rollmetrics.video.hand_student import _softmax, preprocess_batch

DEFAULT_EMB_ONNX = REPO_ROOT / "data/runtime/models/hand_student_v1/student_final_emb.onnx"
DEFAULT_V1_META = REPO_ROOT / "data/runtime/models/hand_student_v1/student_final.json"
DEFAULT_V1_OOF = REPO_ROOT / "data/runtime/models/hand_student_v1/preds_teacher.jsonl"
DEFAULT_FX2_CACHE = REPO_ROOT / "data/runtime/feature_cache/fx2-wide-prox-raise-6fps"
DEFAULT_REPORT_OUT = REPO_ROOT / "benchmarks/scoreboard_v2/hand_student_v2_probe_report.json"


def compute_frame_sharpness(bgr: np.ndarray) -> tuple[float, float]:
    """Returns `(log_laplacian_var, center_contrast_std)` on the inner hand region."""
    if bgr.size == 0:
        return 0.0, 0.0
    h, w = bgr.shape[:2]
    y0, y1 = h // 5, (4 * h) // 5
    x0, x1 = w // 5, (4 * w) // 5
    roi = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi if roi.size else bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(np.std(gray)) / 255.0
    return math.log1p(max(0.0, lap_var)), contrast


def pool_burst_multiframe_features(
    embs: np.ndarray,
    val_logits: np.ndarray,
    sig_logits: np.ndarray,
    sharpness: np.ndarray,
    contrast: np.ndarray,
) -> dict[str, np.ndarray]:
    """Builds uniform v1 baseline predictions and quality-weighted v2 multi-frame descriptors."""
    n = len(embs)
    if n == 0:
        return {
            "pv_v1": np.full(3, 1.0 / 3.0, dtype=np.float32),
            "ps_v1": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "feat_v2": np.zeros(768 * 2 + 24, dtype=np.float32),
        }

    pv = _softmax(val_logits.astype(np.float32))
    ps = _softmax(sig_logits.astype(np.float32))

    # v1 baseline: uniform mean of per-frame softmax probabilities
    pv_v1 = pv.mean(axis=0).astype(np.float32)
    ps_v1 = ps.mean(axis=0).astype(np.float32)

    # v2 frame quality weights: sharpness * usable_prob * temporal hold-plateau bell
    pos = np.linspace(-1.0, 1.0, n, dtype=np.float32) if n > 1 else np.zeros(1, dtype=np.float32)
    plateau_w = np.exp(-0.45 * np.square(pos))
    sharp_norm = sharpness / (float(np.max(sharpness)) + 1e-5)
    usable_p = np.clip(1.0 - ps[:, 4], 0.08, 1.0)
    val_conf = np.max(pv, axis=1)

    w_sig = (0.25 + 0.75 * sharp_norm) * usable_p * plateau_w
    w_sig = w_sig / (float(np.sum(w_sig)) + 1e-8)

    w_val = w_sig * (0.20 + np.square(np.clip(ps[:, 0], 0.05, 1.0))) * (0.40 + 0.60 * val_conf)
    w_val = w_val / (float(np.sum(w_val)) + 1e-8)

    emb_normed = embs.astype(np.float32)
    norms = np.linalg.norm(emb_normed, axis=1, keepdims=True) + 1e-6
    emb_normed = emb_normed / norms

    emb_q_sig = (w_sig[:, None] * emb_normed).sum(axis=0)
    emb_q_sig = emb_q_sig / (float(np.linalg.norm(emb_q_sig)) + 1e-6)

    top_k = min(3, n)
    top_idx = np.argsort(w_val)[-top_k:]
    emb_top_val = emb_normed[top_idx].mean(axis=0)
    emb_top_val = emb_top_val / (float(np.linalg.norm(emb_top_val)) + 1e-6)

    pv_q = (w_val[:, None] * pv).sum(axis=0)
    pv_top = pv[top_idx].mean(axis=0)
    ps_q = (w_sig[:, None] * ps).sum(axis=0)
    ps_max = ps.max(axis=0)

    stats = np.array(
        [
            math.log1p(n),
            float(np.mean(sharpness)),
            float(np.max(sharpness)),
            float(np.mean(contrast)),
            float(np.max(val_conf)),
            float(np.std(ps[:, 0])),
            float(np.mean(usable_p)),
            float(np.max(ps[:, 0]) - np.max(ps[:, 1:4])),
        ],
        dtype=np.float32,
    )
    feat_v2 = np.concatenate([emb_q_sig, emb_top_val, pv_q, pv_top, ps_q, ps_max, stats]).astype(np.float32)
    return {"pv_v1": pv_v1, "ps_v1": ps_v1, "pv_q": pv_q.astype(np.float32), "ps_q": ps_q.astype(np.float32), "feat_v2": feat_v2}


def venue_grouped_oof_probe(
    X: np.ndarray,
    y: np.ndarray,
    venues: np.ndarray,
    is_human: np.ndarray,
    sample_weights: np.ndarray,
    *,
    n_classes: int,
    reg_c: float = 0.08,
    folds: int = 5,
    use_teacher: bool = True,
) -> np.ndarray:
    """Strict venue-grouped GroupKFold OOF probabilities; excludes all held-out venue teacher rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    human_mask = is_human & (y >= 0)
    unique_venues = sorted(set(venues[human_mask].tolist()))
    rng = np.random.default_rng(42)
    perm_venues = list(unique_venues)
    rng.shuffle(perm_venues)
    fold_of = {v: idx % folds for idx, v in enumerate(perm_venues)}

    oof_probs = np.zeros((len(y), n_classes), dtype=np.float32)
    for k in range(folds):
        held_venues = {v for v, fk in fold_of.items() if fk == k}
        te_mask = human_mask & np.isin(venues, list(held_venues))
        if not np.any(te_mask):
            continue
        tr_pool = is_human if not use_teacher else np.ones(len(y), dtype=bool)
        tr_mask = tr_pool & (y >= 0) & (~np.isin(venues, list(held_venues)))
        if len(set(y[tr_mask].tolist())) < 2:
            continue

        scaler = StandardScaler().fit(X[tr_mask])
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=reg_c)
        clf.fit(scaler.transform(X[tr_mask]), y[tr_mask], sample_weight=sample_weights[tr_mask])
        probs = clf.predict_proba(scaler.transform(X[te_mask]))
        full = np.zeros((int(te_mask.sum()), n_classes), dtype=np.float32)
        full[:, clf.classes_] = probs.astype(np.float32)
        oof_probs[te_mask] = full
    return oof_probs


def decode_jpeg_sharpness(buf: np.ndarray, off: np.ndarray, idx: int) -> float:
    """Decodes a single `r_crop_jpeg` slice from a cached `features.npz` and computes log Laplacian sharpness."""
    if idx < 0 or idx + 1 >= len(off):
        return 0.0
    s0, s1 = int(off[idx]), int(off[idx + 1])
    if s1 <= s0:
        return 0.0
    arr = np.frombuffer(buf[s0:s1].tobytes(), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return 0.0
    sharp, _ = compute_frame_sharpness(bgr)
    return sharp


def extract_fx2_episode_features_for_bursts(
    rows: list[dict[str, Any]],
    fx2_cache_root: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Matches burst rows `[t0, t1]` + `arm` against cached `fx2` `r_emb` + `dr_emb` + `r_crop_jpeg` arrays."""
    npz_by_mid: dict[str, Path] = {}
    for mv in ("hudmask_v2", "hudmask_v1", "raw"):
        sub_root = fx2_cache_root / mv
        if sub_root.is_dir():
            for d in sub_root.iterdir():
                f_npz = d / "features.npz"
                if f_npz.is_file() and d.name not in npz_by_mid:
                    npz_by_mid[d.name] = f_npz

    rows_by_mid: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        mid = str(r["match_id"])
        if mid in npz_by_mid:
            rows_by_mid.setdefault(mid, []).append(idx)

    feat_dim = 768 * 2 + 21
    X_fx2 = np.zeros((len(rows), feat_dim), dtype=np.float32)
    matched_mask = np.zeros(len(rows), dtype=bool)

    for mid, idxs in rows_by_mid.items():
        with np.load(str(npz_by_mid[mid]), allow_pickle=False) as z:
            files = set(z.files)
            t = z["t"]
            r_frame = z["r_frame"]
            r_arm = z["r_arm"]
            r_strict = z["r_strict"] if "r_strict" in files else np.ones(len(r_frame), dtype=bool)
            r_tile_ok = z["r_tile_ok"]
            r_tile_side = z["r_tile_side"] if "r_tile_side" in files else np.full(len(r_frame), 64.0, dtype=np.float32)
            r_pv = z["r_pv"]
            r_ps = z["r_ps"]
            r_emb = z["r_emb"]
            r_crop_off = z["r_crop_off"] if "r_crop_off" in files else np.zeros(0, dtype=np.int64)
            r_crop_jpeg = z["r_crop_jpeg"] if "r_crop_jpeg" in files else np.zeros(0, dtype=np.uint8)

            dr_t = z["dr_t"] if "dr_t" in files else np.zeros(0, dtype=np.float64)
            dr_arm = z["dr_arm"] if "dr_arm" in files else np.zeros(0, dtype=np.int8)
            dr_tile_ok = z["dr_tile_ok"] if "dr_tile_ok" in files else np.zeros(0, dtype=bool)
            dr_pv = z["dr_pv"] if "dr_pv" in files else np.zeros((0, 3), dtype=np.float32)
            dr_ps = z["dr_ps"] if "dr_ps" in files else np.zeros((0, 5), dtype=np.float32)
            dr_emb = z["dr_emb"] if "dr_emb" in files else np.zeros((0, 768), dtype=np.float16)

            r_times = t[r_frame] if len(r_frame) else np.zeros(0, dtype=np.float64)

            for ridx in idxs:
                row = rows[ridx]
                arm_code = 1 if row.get("arm") == "right" else 0
                t0 = float(row.get("t0", 0.0)) - 0.35
                t1 = float(row.get("t1", 0.0)) + 0.35

                r_sel = np.where((r_arm == arm_code) & r_tile_ok & (r_times >= t0) & (r_times <= t1))[0]
                dr_sel = np.where((dr_arm == arm_code) & dr_tile_ok & (dr_t >= t0) & (dr_t <= t1))[0]
                if len(r_sel) == 0 and len(dr_sel) == 0:
                    continue

                embs_l: list[np.ndarray] = []
                pvs_l: list[np.ndarray] = []
                pss_l: list[np.ndarray] = []
                w_l: list[float] = []
                sharps_l: list[float] = []
                sides_l: list[float] = []
                strict_l: list[float] = []

                for ri in r_sel:
                    sh = decode_jpeg_sharpness(r_crop_jpeg, r_crop_off, int(ri)) if len(r_crop_off) else 3.5
                    side_px = float(r_tile_side[ri])
                    st_f = 1.0 if bool(r_strict[ri]) else 0.65
                    usable = max(0.08, 1.0 - float(r_ps[ri, 4]))
                    qual = (0.3 + 0.7 * min(1.0, sh / 6.0)) * min(1.2, side_px / 64.0) * st_f * usable
                    embs_l.append(r_emb[ri].astype(np.float32))
                    pvs_l.append(r_pv[ri].astype(np.float32))
                    pss_l.append(r_ps[ri].astype(np.float32))
                    w_l.append(qual)
                    sharps_l.append(sh)
                    sides_l.append(side_px)
                    strict_l.append(1.0 if bool(r_strict[ri]) else 0.0)

                for di in dr_sel:
                    usable = max(0.08, 1.0 - float(dr_ps[di, 4]))
                    qual = 0.85 * usable
                    embs_l.append(dr_emb[di].astype(np.float32))
                    pvs_l.append(dr_pv[di].astype(np.float32))
                    pss_l.append(dr_ps[di].astype(np.float32))
                    w_l.append(qual)

                emb_mat = np.stack(embs_l)
                emb_mat = emb_mat / (np.linalg.norm(emb_mat, axis=1, keepdims=True) + 1e-6)
                pv_mat = np.stack(pvs_l)
                ps_mat = np.stack(pss_l)
                w_arr = np.asarray(w_l, dtype=np.float32)
                w_sig = w_arr / (float(np.sum(w_arr)) + 1e-8)

                w_val = w_sig * (0.15 + np.square(np.clip(ps_mat[:, 0], 0.05, 1.0)))
                w_val = w_val / (float(np.sum(w_val)) + 1e-8)

                e_sig = (w_sig[:, None] * emb_mat).sum(axis=0)
                e_sig = e_sig / (float(np.linalg.norm(e_sig)) + 1e-6)

                top_k = min(4, len(emb_mat))
                top_i = np.argsort(w_val)[-top_k:]
                e_val = emb_mat[top_i].mean(axis=0)
                e_val = e_val / (float(np.linalg.norm(e_val)) + 1e-6)

                pv_q = (w_val[:, None] * pv_mat).sum(axis=0)
                pv_top = pv_mat[top_i].mean(axis=0)
                ps_q = (w_sig[:, None] * ps_mat).sum(axis=0)
                ps_max = ps_mat.max(axis=0)
                aux = np.array(
                    [
                        math.log1p(len(r_sel)),
                        math.log1p(len(dr_sel)),
                        float(np.mean(sharps_l)) if sharps_l else 3.5,
                        float(np.mean(sides_l)) / 100.0 if sides_l else 0.64,
                        float(np.mean(strict_l)) if strict_l else 0.8,
                    ],
                    dtype=np.float32,
                )
                X_fx2[ridx] = np.concatenate([e_sig, e_val, pv_q, pv_top, ps_q, ps_max, aux])
                matched_mask[ridx] = True

    return X_fx2, matched_mask


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Pillar 3 v2 Hand-Crop Classifier Probe on 254 human + Neon labels")
    ap.add_argument("--emb-onnx", type=Path, default=DEFAULT_EMB_ONNX)
    ap.add_argument("--fx2-cache", type=Path, default=DEFAULT_FX2_CACHE)
    ap.add_argument("--out", type=Path, default=DEFAULT_REPORT_OUT)
    args = ap.parse_args(argv)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.emb_onnx), providers=["CPUExecutionProvider"])
    rows = S.build_rows(use_teacher=True)
    frames_list = S.load_frames(rows)

    old_oof_ids: set[str] = set()
    if DEFAULT_V1_OOF.is_file():
        for line in DEFAULT_V1_OOF.read_text(encoding="utf-8").splitlines():
            if line.strip():
                old_oof_ids.add(str(json.loads(line).get("burst_id") or ""))

    pooled_records: list[dict[str, np.ndarray]] = []
    for fr in frames_list:
        if len(fr) == 0:
            pooled_records.append(
                pool_burst_multiframe_features(
                    np.zeros((0, 768), np.float32),
                    np.zeros((0, 3), np.float32),
                    np.zeros((0, 5), np.float32),
                    np.zeros(0, np.float32),
                    np.zeros(0, np.float32),
                )
            )
            continue
        x = preprocess_batch(list(fr))
        lv, ls, emb = sess.run(None, {"pixels": x})
        sh_list, ct_list = zip(*(compute_frame_sharpness(im) for im in fr), strict=False)
        pooled_records.append(
            pool_burst_multiframe_features(
                emb,
                lv,
                ls,
                np.asarray(sh_list, dtype=np.float32),
                np.asarray(ct_list, dtype=np.float32),
            )
        )

    valid_frames = np.array([len(fr) > 0 for fr in frames_list], dtype=bool)
    is_human = np.array([r["src"] == "human" for r in rows], dtype=bool) & valid_frames
    is_new_28 = np.array([r["src"] == "human" and r["burst_id"] not in old_oof_ids for r in rows], dtype=bool) & valid_frames
    venues = np.array([str(r["venue"]) for r in rows])
    weights = np.array([float(r["w"]) for r in rows], dtype=np.float32)

    y_val = np.array([M.VALUE.get(r["label"], -1) for r in rows], dtype=np.int64)
    y_sig = np.array([M.SIG.index(M.SIG_OF[r["label"]]) for r in rows], dtype=np.int64)
    X_v2 = np.stack([p["feat_v2"] for p in pooled_records])

    # 1) Multi-frame quality-weighted pooling alone (zero retraining, on student_final_emb.onnx)
    hm_val = is_human & (y_val >= 0)
    new_val = is_new_28 & (y_val >= 0)
    pv_v1_all = np.stack([p["pv_v1"] for p in pooled_records])
    ps_v1_all = np.stack([p["ps_v1"] for p in pooled_records])
    pv_q_all = np.stack([p["pv_q"] for p in pooled_records])
    ps_q_all = np.stack([p["ps_q"] for p in pooled_records])

    # 2) Venue-grouped 5-fold OOF Student v2 head (human-only vs human + 1,544 Neon teacher)
    oof_pv_hum = venue_grouped_oof_probe(X_v2, y_val, venues, is_human, weights, n_classes=3, reg_c=0.06, use_teacher=False)
    oof_ps_hum = venue_grouped_oof_probe(X_v2, y_sig, venues, is_human, weights, n_classes=len(M.SIG), reg_c=0.06, use_teacher=False)

    oof_pv_tea = venue_grouped_oof_probe(X_v2, y_val, venues, is_human, weights, n_classes=3, reg_c=0.05, use_teacher=True)
    oof_ps_tea = venue_grouped_oof_probe(X_v2, y_sig, venues, is_human, weights, n_classes=len(M.SIG), reg_c=0.05, use_teacher=True)

    oof_preds_for_cal = [
        {
            "burst_id": rows[i]["burst_id"],
            "venue": rows[i]["venue"],
            "label": rows[i]["label"],
            "pv": oof_pv_tea[i].tolist(),
            "ps": oof_ps_tea[i].tolist(),
        }
        for i in np.where(is_human)[0]
    ]
    cal_v2 = S.calibrate_thresholds(oof_preds_for_cal)

    # 3) Cached fx2 (6fps r_emb + 15fps dense dr_emb + r_crop_jpeg sharpness) multi-venue episode probe
    X_fx2, fx2_matched = extract_fx2_episode_features_for_bursts(rows, args.fx2_cache)
    fx2_hum = is_human & fx2_matched
    fx2_report: dict[str, Any] = {
        "matched_human_bursts": int(fx2_hum.sum()),
        "matched_teacher_bursts": int((~is_human & fx2_matched).sum()),
        "matched_human_venues": len(set(venues[fx2_hum].tolist())),
    }
    if int((fx2_hum & (y_val >= 0)).sum()) >= 20:
        oof_fx2_pv = venue_grouped_oof_probe(
            X_fx2, y_val, venues, fx2_hum, weights, n_classes=3, reg_c=0.05, use_teacher=True,
        )
        oof_fx2_ps = venue_grouped_oof_probe(
            X_fx2, y_sig, venues, fx2_hum, weights, n_classes=len(M.SIG), reg_c=0.05, use_teacher=True,
        )
        m_v = fx2_hum & (y_val >= 0)
        fx2_report["oof_value_acc"] = round(float(np.mean(oof_fx2_pv[m_v].argmax(1) == y_val[m_v])), 4)
        fx2_report["oof_value_n"] = int(m_v.sum())
        fx2_report["oof_signal_acc"] = round(float(np.mean(oof_fx2_ps[fx2_hum].argmax(1) == y_sig[fx2_hum])), 4)
        fx2_report["oof_signal_n"] = int(fx2_hum.sum())

        # Fusion of burst tile probe + fx2 dense episode features on matched human bursts
        fused_pv = 0.5 * oof_pv_tea[m_v] + 0.5 * oof_fx2_pv[m_v]
        fused_ps = 0.5 * oof_ps_tea[fx2_hum] + 0.5 * oof_fx2_ps[fx2_hum]
        fx2_report["oof_fused_tile_plus_fx2_value_acc"] = round(float(np.mean(fused_pv.argmax(1) == y_val[m_v])), 4)
        fx2_report["oof_fused_tile_plus_fx2_signal_acc"] = round(float(np.mean(fused_ps.argmax(1) == y_sig[fx2_hum])), 4)

    v1_prev_cv = json.loads(DEFAULT_V1_META.read_text(encoding="utf-8")).get("cv", {}) if DEFAULT_V1_META.is_file() else {}

    report: dict[str, Any] = {
        "counts": {
            "human_non_skip": int(is_human.sum()),
            "human_new_hard_boundary": int(is_new_28.sum()),
            "human_value_bursts": int(hm_val.sum()),
            "human_venues": len(set(venues[is_human].tolist())),
            "teacher_rows": int((~is_human & valid_frames).sum()),
            "human_labels_by_class": dict(sorted(Counter(rows[i]["label"] for i in np.where(is_human)[0]).items())),
        },
        "previous_v1_226_human_oof": v1_prev_cv,
        "new_28_hard_boundary_unseen_eval_on_v1_onnx": {
            "n_total": int(is_new_28.sum()),
            "n_value": int(new_val.sum()),
            "v1_uniform_mean_value_acc": round(float(np.mean(pv_v1_all[new_val].argmax(1) == y_val[new_val])), 4) if np.any(new_val) else None,
            "v2_qweight_pool_value_acc": round(float(np.mean(pv_q_all[new_val].argmax(1) == y_val[new_val])), 4) if np.any(new_val) else None,
            "v1_uniform_mean_signal_acc": round(float(np.mean(ps_v1_all[is_new_28].argmax(1) == y_sig[is_new_28])), 4) if np.any(is_new_28) else None,
            "v2_qweight_pool_signal_acc": round(float(np.mean(ps_q_all[is_new_28].argmax(1) == y_sig[is_new_28])), 4) if np.any(is_new_28) else None,
        },
        "venue_5fold_oof_on_254_human": {
            "v2_probe_human_only": {
                "value_acc": round(float(np.mean(oof_pv_hum[hm_val].argmax(1) == y_val[hm_val])), 4),
                "signal_acc": round(float(np.mean(oof_ps_hum[is_human].argmax(1) == y_sig[is_human])), 4),
            },
            "v2_probe_human_plus_1544_neon": {
                "value_acc": round(float(np.mean(oof_pv_tea[hm_val].argmax(1) == y_val[hm_val])), 4),
                "signal_acc": round(float(np.mean(oof_ps_tea[is_human].argmax(1) == y_sig[is_human])), 4),
                "calibrated_gates": cal_v2,
            },
        },
        "fx2_episode_r_emb_dr_emb_jpeg_probe": fx2_report,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
