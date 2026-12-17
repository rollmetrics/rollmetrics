#!/usr/bin/env python3
"""$0 Diagnostic Audit strictly on Train-322 (39 streams) across all 4 Sprint 3 pillars.

Strict Invariants:
  - ZERO access to Dev-Val-87 gold labels, predictions, or match IDs.
  - ZERO access to Heldout-103 or quarantined matches.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SPRINT3_DIR = Path(__file__).resolve().parent
UNIFORM_DIR = SPRINT3_DIR.parent
for _p in (SPRINT3_DIR, UNIFORM_DIR / "phase2_sprint1_full_signals", UNIFORM_DIR / "phase2_sprint2_position_map"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import (
    err_best_pair,
    simulate_ibjjf_match,
)
from common_sprint3 import (
    FX4_LOCAL_DIR,
    load_all_cached_409,
    load_sprint3_split,
)
from eval_sprint1_full_signals import (
    build_sub_feature_vector,
    fit_l2_logistic,
    predict_l2_logistic,
)


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ba = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1.0, aa + ba - inter)


def _valid_box(b: np.ndarray) -> bool:
    return (
        b.shape == (4,)
        and bool(np.all(np.isfinite(b)))
        and float(b[2] - b[0]) > 5.0
        and float(b[3] - b[1]) > 5.0
    )


def compute_blind_ref_frame_flags(mid: str) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Computes strictly causal per-frame blind-referee flags from local fx4 features."""
    npz_path = FX4_LOCAL_DIR / mid / "features.npz"
    fx = np.load(npz_path, allow_pickle=False)
    meta = json.loads(bytes(fx["meta_json"]).decode("utf-8"))
    fh, fw = float(meta["frame_hw"][0]), float(meta["frame_hw"][1])
    t = np.asarray(fx["t"], dtype=np.float64)
    rb = np.asarray(fx["ref_box"], dtype=np.float32)
    ab = np.asarray(fx["ath_box"], dtype=np.float32)

    n = len(t)
    blind = np.zeros(n, dtype=bool)
    c_miss = 0
    c_edge = 0
    c_top = 0
    c_ground = 0

    for i in range(n):
        r = rb[i]
        if not _valid_box(r):
            blind[i] = True
            c_miss += 1
            continue
        x1, y1, x2, y2 = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        rw = x2 - x1
        rh = y2 - y1
        if x1 <= 8.0 or x2 >= fw - 8.0:
            blind[i] = True
            c_edge += 1
            continue
        if y1 <= 20.0 and rh >= 0.70 * fh:
            blind[i] = True
            c_top += 1
            continue
        if rw / max(1.0, rh) > 1.05:
            b0, b1 = ab[i, 0], ab[i, 1]
            v0, v1 = _valid_box(b0), _valid_box(b1)
            if v0 or v1:
                if v0 and v1:
                    u = np.array(
                        [min(b0[0], b1[0]), min(b0[1], b1[1]), max(b0[2], b1[2]), max(b0[3], b1[3])],
                        dtype=np.float32,
                    )
                else:
                    u = b0 if v0 else b1
                if _box_iou(r, u) >= 0.35:
                    blind[i] = True
                    c_ground += 1
                    continue

    stats = {
        "n_frames": float(n),
        "blind_pct": round(100.0 * float(blind.mean()), 2) if n > 0 else 0.0,
        "miss_pct": round(100.0 * c_miss / max(1, n), 2),
        "edge_pct": round(100.0 * c_edge / max(1, n), 2),
        "top_pct": round(100.0 * c_top / max(1, n), 2),
        "ground_pct": round(100.0 * c_ground / max(1, n), 2),
    }
    return t, blind, stats


def collect_on_camera_ref_scoring_ts(mid: str, caches: dict[str, Any]) -> list[float]:
    """Collects causal timestamps of on-camera referee point-scoring events across witnesses."""
    ts_list: list[float] = []
    for src_key in ("zoom_docs", "step4_docs", "step6_docs", "step7_docs"):
        doc = caches[src_key].get(mid)
        if not doc:
            continue
        for ev in doc.get("events") or []:
            pts = int(ev.get("points", 0) or 0)
            if pts in (2, 3, 4) and ev.get("timestamp_sec") is not None:
                ts_list.append(float(ev["timestamp_sec"]))
    s3_doc = caches["stage3_neon"].get(mid)
    if s3_doc:
        for ev in s3_doc.get("points_events") or []:
            pts = int(ev.get("points", 0) or 0)
            if pts in (2, 3, 4) and ev.get("timestamp_sec") is not None:
                ts_list.append(float(ev["timestamp_sec"]))
    d2_doc = caches["d2_step6b_docs"].get(mid)
    if d2_doc:
        for ep in d2_doc.get("episodes") or []:
            cp = ep.get("class_probs") or {}
            p_pts = sum(float(cp.get(k, 0.0) or 0.0) for k in ("points_2", "points_3", "points_4"))
            if (p_pts >= 0.50 or float(ep.get("is_points_noul", 0.0) or 0.0) >= 0.55) and ep.get("t_award") is not None:
                ts_list.append(float(ep["t_award"]))
    return sorted(ts_list)


def audit_pillar1_blind_ref(train_ids: list[str], gold: dict[str, Any], caches: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("PILLAR 1 AUDIT (Train-322 ONLY): BLIND_REF_TRANSITION Candidates")
    print("=" * 72)

    all_cands: list[dict[str, Any]] = []
    target_ids = [
        m for m in train_ids if ("6v2DdMcGJ-E_16114" in m or "1TXZKaNWtHE_06454" in m)
    ]

    for mid in train_ids:
        t_fx, blind, bstats = compute_blind_ref_frame_flags(mid)
        tl = caches["s2_timelines"][mid]
        sig = caches["signals"][mid]
        g = gold[mid]
        oncam_ts = collect_on_camera_ref_scoring_ts(mid, caches)

        pa_vlm, pb_vlm = int(sig["pts_vlm_3w"][0]), int(sig["pts_vlm_3w"][1])
        pa_s7, pb_s7 = int(sig["pts_s7_champ"][0]), int(sig["pts_s7_champ"][1])
        ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
        eb_vlm = err_best_pair(pa_vlm, pb_vlm, ga, gb)
        undercount_pts = (ga + gb) - (pa_vlm + pb_vlm)

        # Check target off-camera matches explicitly
        if mid in target_ids:
            print(
                f"\n[TARGET CHECK] {mid}: gold=({ga},{gb}) s7=({pa_s7},{pb_s7}) "
                f"vlm3w=({pa_vlm},{pb_vlm}) blind_stats={bstats} oncam_n={len(oncam_ts)}"
            )
            for tr in tl.get("scoring_transitions") or []:
                if int(tr.get("awarded_pts", 0)) <= 0:
                    continue
                t_tr = float(tr["t_sec"])
                mask_w = (t_fx >= t_tr - 4.0) & (t_fx <= t_tr + 12.0)
                bf = float(blind[mask_w].mean()) if np.any(mask_w) else 0.0
                has_oncam = any((t_tr - 30.0) <= ot <= (t_tr + 20.0) for ot in oncam_ts)
                print(
                    f"   trans t={t_tr:.1f}s {tr['kind']}(+{tr['awarded_pts']}) hold={tr['hold_dur_sec']:.1f}s "
                    f"conf={tr['confidence']:.2f} blind_frac={bf:.2f} has_oncam={has_oncam}"
                )

        for tr in tl.get("scoring_transitions") or []:
            if int(tr.get("awarded_pts", 0)) <= 0:
                continue
            t_tr = float(tr["t_sec"])
            # Check bidirectional exclusion window [t_trans - 30s, t_trans + 20s]
            if any((t_tr - 30.0) <= ot <= (t_tr + 20.0) for ot in oncam_ts):
                continue
            # Measure blind-ref fraction around the transition + referee reaction window [t_tr - 2s, t_tr + 12s]
            mask_w = (t_fx >= t_tr - 2.0) & (t_fx <= t_tr + 12.0)
            if not np.any(mask_w):
                continue
            blind_frac = float(blind[mask_w].mean())
            # Also check gold scoring_moments strictly for Train-322 diagnostic hit rate!
            moms = [m for m in (g.get("scoring_moments") or []) if m.get("kind") == "points"]
            hits_gold_mom = any(abs(float(m["t_sec"]) - t_tr) <= 15.0 for m in moms)
            all_cands.append(
                {
                    "mid": mid,
                    "t_sec": t_tr,
                    "kind": str(tr["kind"]),
                    "pts": int(tr["awarded_pts"]),
                    "hold": float(tr["hold_dur_sec"]),
                    "conf": float(tr["confidence"]),
                    "blind_frac": blind_frac,
                    "match_blind_pct": bstats["blind_pct"],
                    "undercount_pts": undercount_pts,
                    "eb_vlm": eb_vlm,
                    "hits_gold_mom": hits_gold_mom,
                }
            )

    print(f"\nTotal S2 awarded transitions outside oncam [-30s,+20s] on Train-322: {len(all_cands)}")
    for bf_thr in (0.40, 0.55, 0.65, 0.75, 0.85):
        for conf_thr in (0.22, 0.30, 0.36):
            sub = [c for c in all_cands if c["blind_frac"] >= bf_thr and c["conf"] >= conf_thr]
            n_m = len({c["mid"] for c in sub})
            n_und = sum(1 for c in sub if c["undercount_pts"] >= 2)
            n_hit_m = sum(1 for c in sub if c["hits_gold_mom"])
            n_hit_und = sum(1 for c in sub if c["hits_gold_mom"] and c["undercount_pts"] >= 2)
            print(
                f"  blind>={bf_thr:.2f} conf>={conf_thr:.2f}: cands={len(sub):3d} (matches={n_m:3d}) | "
                f"on_undercount_match={n_und:2d} ({100*n_und/max(1,len(sub)):4.1f}%) | "
                f"hits_gold_mom={n_hit_m:2d} | hit_AND_undercount={n_hit_und:2d}"
            )

    # Show top blind-ref undercount matches on Train-322
    und_matches = [
        c for c in all_cands if c["blind_frac"] >= 0.55 and c["undercount_pts"] >= 2
    ]
    print(f"\nTrain-322 blind_frac>=0.55 transitions on undercounted matches ({len(und_matches)}):")
    for c in sorted(und_matches, key=lambda x: (-x["undercount_pts"], -x["blind_frac"]))[:20]:
        print(
            f"  {c['mid']} t={c['t_sec']:5.1f}s {c['kind']:12s}(+{c['pts']}) hold={c['hold']:4.1f}s "
            f"conf={c['conf']:.2f} bf={c['blind_frac']:.2f} under={c['undercount_pts']:+d} hit_mom={c['hits_gold_mom']}"
        )


def build_s2_rich_features(mid: str, caches: dict[str, Any]) -> dict[str, float]:
    """Extracts rich causal ref-blind Sprint 2 features for submissions, adv, pen, and winner."""
    c_doc = caches["s2_cache"][mid]
    tl = caches["s2_timelines"][mid]
    frames = c_doc.get("frames") or []
    intervals = tl.get("intervals") or []
    sf = tl.get("submission_features") or {}
    dur = max(1.0, float(c_doc.get("duration_sec", 300.0)))

    # 1. Tap-and-release signature: high submission_noul followed by reset/standing near active end
    t_last = float(sf.get("t_last_active", dur))
    sub_before_end = 0.0
    reset_after_sub = 0.0
    for f in frames:
        ts = float(f["t_sec"])
        sn = float(f.get("submission_noul", 0.0))
        ps = float((f.get("position_probs") or {}).get("submission_attempt", 0.0))
        if (t_last - 14.0) <= ts <= (t_last + 2.0):
            sub_before_end = max(sub_before_end, max(sn, ps))
    post_reset = float(sf.get("post_finish_reset_sec", 0.0))
    if post_reset >= 4.0 and sub_before_end >= 0.15:
        reset_after_sub = sub_before_end * min(1.0, post_reset / 12.0)

    # Check if final active interval was closed_guard, mount, back_control, or submission_attempt
    last_active_st = "standing"
    last_active_dom = "neutral"
    for iv in reversed(intervals):
        if iv["state"] not in ("scramble_or_reset", "standing"):
            last_active_st = str(iv["state"])
            last_active_dom = str(iv["dominant_side"])
            break
    last_active_sub_prone = 1.0 if last_active_st in ("back_control", "mount", "closed_guard", "submission_attempt") else 0.0

    # Tap-and-release drop: max sub_noul in [t_last-15, t_last] minus mean sub_noul after t_last+2
    after_subs = [float(f.get("submission_noul", 0.0)) for f in frames if float(f["t_sec"]) > t_last + 2.0]
    after_sub_mean = float(np.mean(after_subs)) if after_subs else 0.0
    tap_drop = max(0.0, float(sf.get("tail18_active_sub_noul_max", 0.0)) - after_sub_mean)

    # Fraction of frames after t_last that are scramble_or_reset / standing
    tail_frames = [f for f in frames if float(f["t_sec"]) >= dur - 12.0]
    tail_reset_frac = (
        float(
            np.mean(
                [
                    1.0 if str(f.get("position_choice")) in ("scramble_or_reset", "standing") else 0.0
                    for f in tail_frames
                ]
            )
        )
        if tail_frames
        else 0.0
    )

    # 2. Near-score advantage physics (mid-match unfinished submission attempts & brief top pin flashes)
    mid_sub_episodes = 0
    in_ep = False
    for f in frames:
        ts = float(f["t_sec"])
        if ts >= t_last - 12.0:
            break
        sn = float(f.get("submission_noul", 0.0))
        ps = float((f.get("position_probs") or {}).get("submission_attempt", 0.0))
        if max(sn, ps) >= 0.35:
            if not in_ep:
                mid_sub_episodes += 1
                in_ep = True
        else:
            in_ep = False

    near_score_adv_cnt = sum(
        1 for tr in (tl.get("scoring_transitions") or []) if int(tr.get("awarded_adv", 0)) > 0
    )
    # Also count brief sub-3s pin/guard-pass/sweep flashes (1.0s <= dur < 3.0s)
    short_pin_flashes = sum(
        1
        for iv in intervals
        if str(iv["state"]) in ("side_control", "knee_on_belly", "mount", "back_control")
        and 0.8 <= float(iv["duration_sec"]) < 3.0
        and float(iv["confidence"]) >= 0.25
    )

    # 3. Prolonged static position intervals (>= 25s same state) for stalling check
    max_static_dur = max((float(iv["duration_sec"]) for iv in intervals if iv["state"] != "scramble_or_reset"), default=0.0)
    n_static_25s = sum(
        1 for iv in intervals if iv["state"] != "scramble_or_reset" and float(iv["duration_sec"]) >= 25.0
    )

    # 4. Dominant athlete position share (darker="A" vs lighter="B" in S2 convention)
    dom_sec = {"A": 0.0, "B": 0.0}
    pin_sec = {"A": 0.0, "B": 0.0}
    for iv in intervals:
        d_s = str(iv["dominant_side"])
        if d_s in ("A", "B"):
            w = float(iv["duration_sec"])
            dom_sec[d_s] += w
            if str(iv["state"]) in ("side_control", "knee_on_belly", "mount", "back_control", "submission_attempt"):
                pin_sec[d_s] += w
    dom_tot = max(1.0, dom_sec["A"] + dom_sec["B"])
    pin_tot = max(1.0, pin_sec["A"] + pin_sec["B"])

    return {
        "tail18_active_sub_noul_max": float(sf.get("tail18_active_sub_noul_max", 0.0)),
        "tail18_active_sub_noul_top2": float(sf.get("tail18_active_sub_noul_top2", 0.0)),
        "tail18_active_sub_pos_max": float(sf.get("tail18_active_sub_pos_max", 0.0)),
        "match_end_sub_noul": float(sf.get("match_end_sub_noul", 0.0)),
        "post_finish_reset_sec": min(35.0, post_reset) / 35.0,
        "last_active_is_back_or_mount": float(sf.get("last_active_is_back_or_mount", 0.0)),
        "last_active_sub_prone": last_active_sub_prone,
        "reset_after_sub": reset_after_sub,
        "tap_drop": tap_drop,
        "tail_reset_frac": tail_reset_frac,
        "mid_sub_episodes": float(mid_sub_episodes),
        "near_score_adv_cnt": float(near_score_adv_cnt),
        "short_pin_flashes": float(short_pin_flashes),
        "max_static_dur": max_static_dur,
        "n_static_25s": float(n_static_25s),
        "s2_dom_a_share": dom_sec["A"] / dom_tot,
        "s2_pin_a_share": pin_sec["A"] / pin_tot,
        "s2_last_dom_is_a": 1.0 if last_active_dom == "A" else (-1.0 if last_active_dom == "B" else 0.0),
        "t_last_active": t_last,
    }


def _eval_lovo_sub(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    train_ids: list[str],
    gold: dict[str, Any],
    l2_reg: float = 6.0,
) -> tuple[np.ndarray, float, float]:
    by_stream: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(train_ids):
        by_stream[str(gold[m]["video_id"])].append(i)
    oof_p = np.zeros(len(train_ids), dtype=np.float64)
    oof_hat = np.zeros(len(train_ids), dtype=np.int32)
    thr_grid = np.linspace(0.30, 0.70, 41)

    def _f1(yt: np.ndarray, pr: np.ndarray, thr: float) -> float:
        yp = (pr >= thr).astype(np.int32)
        tp = int(np.sum((yt > 0.5) & (yp == 1)))
        fp = int(np.sum((yt <= 0.5) & (yp == 1)))
        fn = int(np.sum((yt > 0.5) & (yp == 0)))
        return (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    for st, out_idx in sorted(by_stream.items()):
        out_set = set(out_idx)
        in_idx = [i for i in range(len(train_ids)) if i not in out_set]
        c, b, mu, sd = fit_l2_logistic(X[in_idx], y[in_idx], l2_reg=l2_reg)
        p_in = predict_l2_logistic(X[in_idx], c, b, mu, sd)
        p_out = predict_l2_logistic(X[out_idx], c, b, mu, sd)
        best_thr = max(thr_grid, key=lambda t: _f1(y[in_idx], p_in, float(t)))
        for k, gi in enumerate(out_idx):
            oof_p[gi] = float(p_out[k])
            oof_hat[gi] = 1 if p_out[k] >= best_thr else 0

    tp = int(np.sum((y > 0.5) & (oof_hat == 1)))
    fp = int(np.sum((y <= 0.5) & (oof_hat == 1)))
    fn = int(np.sum((y > 0.5) & (oof_hat == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    # Compute rank AUROC
    from common import _compute_auroc

    auc = _compute_auroc(y.astype(np.int8), oof_p)
    unc_n = int(np.sum((oof_p >= 0.35) & (oof_p <= 0.65)))
    unc_err = int(np.sum(((oof_p >= 0.35) & (oof_p <= 0.65)) & (oof_hat != y.astype(np.int32))))
    print(
        f"  {name:44s} | F1={100*f1:5.2f}% (P={100*prec:5.1f}% R={100*rec:5.1f}%) "
        f"AUROC={auc:.4f} | unc[0.35..0.65]={unc_n:2d} (errs={unc_err:2d})"
    )
    return oof_p, f1, auc


def audit_pillar2_submissions(train_ids: list[str], gold: dict[str, Any], caches: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("PILLAR 2 AUDIT (Train-322 39-Fold LOVO): Submission Fusion & Stream Shift")
    print("=" * 72)

    y = np.array([1.0 if str(gold[m]["end_method"]) == "submission" else 0.0 for m in train_ids])

    # Check stream variance of p_win_seen vs other features across 39 Train streams
    by_st_win: dict[str, list[float]] = defaultdict(list)
    by_st_sub: dict[str, list[float]] = defaultdict(list)
    for m in train_ids:
        ed = caches["endings"].get(m) or {}
        p_no = float((ed.get("winner_hand_raised_probs") or {}).get("no_winner_raise_visible", 1.0) or 1.0)
        by_st_win[str(gold[m]["video_id"])].append(1.0 - p_no)
        by_st_sub[str(gold[m]["video_id"])].append(1.0 if str(gold[m]["end_method"]) == "submission" else 0.0)
    st_win_means = [float(np.mean(v)) for v in by_st_win.values() if len(v) >= 5]
    print(
        f"Stream-level p_win_seen mean range (streams n>=5): "
        f"min={min(st_win_means):.3f}, max={max(st_win_means):.3f}, std={np.std(st_win_means):.3f}"
    )

    X_s1_s3 = np.vstack(
        [
            build_sub_feature_vector(
                gold[m], caches["signals"][m], caches["endings"].get(m), caches["stage3_neon"].get(m)
            )
            for m in train_ids
        ]
    )
    _eval_lovo_sub("S1 Stage 3 baseline (9-feat w/ p_win_seen)", X_s1_s3, y, train_ids, gold, l2_reg=3.0)

    # Drop p_win_seen from S1
    X_s1_nopwin = X_s1_s3[:, :8]
    _eval_lovo_sub("S1 Stage 3 drop p_win_seen (8-feat)", X_s1_nopwin, y, train_ids, gold, l2_reg=4.0)

    # Build Joint Fusion feature matrices (S1 stream-invariant + S2 position map)
    s2_rich = {m: build_s2_rich_features(m, caches) for m in train_ids}

    def _make_joint(include_dur: bool, include_s3: bool, include_pwin: bool) -> np.ndarray:
        rows = []
        for m in train_ids:
            sig = caches["signals"][m]
            ed = caches["endings"].get(m) or {}
            s3 = caches["stage3_neon"].get(m) if include_s3 else None
            r2 = s2_rich[m]

            p_sub = float(ed.get("is_submission_noul", 0.5) or 0.5)
            em_sub = float((ed.get("end_method_probs") or {}).get("submission_finish", p_sub) or 0.0)
            p_hold = float(ed.get("submission_hold_seen_noul", 0.0) or 0.0)
            p_act = float(ed.get("active_grappling_at_end_noul", 0.5) or 0.5)
            p_acab = float(ed.get("ref_arms_crossed_acabou_noul", 0.0) or 0.0)
            p_no_raise = float(
                (ed.get("winner_hand_raised_probs") or {}).get("no_winner_raise_visible", 1.0) or 1.0
            )
            p_win_seen = float(np.clip(1.0 - p_no_raise, 0.0, 1.0))

            s3_p = p_sub
            s3_flag = 0.0
            if s3 is not None:
                s3_det = 1.0 if bool(s3.get("submission_detected", False)) else 0.0
                s3_conf = float(np.clip(float(s3.get("submission_confidence", 0.5) or 0.5), 0.0, 1.0))
                s3_p = s3_conf if s3_det > 0.5 else (1.0 - s3_conf)
                s3_flag = s3_p - 0.5

            feat = [
                p_sub,
                em_sub,
                p_hold,
                1.0 - p_act,
                p_acab,
                r2["tail18_active_sub_noul_max"],
                r2["tail18_active_sub_noul_top2"],
                r2["tail18_active_sub_pos_max"],
                r2["match_end_sub_noul"],
                r2["post_finish_reset_sec"],
                r2["last_active_sub_prone"],
                r2["tap_drop"],
                r2["reset_after_sub"],
            ]
            if include_s3:
                feat.extend([s3_p, s3_flag])
            if include_dur:
                dur_r = float(np.clip(float(sig.get("dur_over_nominal", 1.0) or 1.0), 0.05, 1.80))
                early_gap = max(0.0, 1.0 - dur_r)
                feat.extend([dur_r, early_gap])
            if include_pwin:
                feat.append(p_win_seen)
            rows.append(feat)
        return np.array(rows, dtype=np.float64)

    for l2 in (4.0, 10.0, 20.0):
        _eval_lovo_sub(f"Joint (Ref+S2, no dur, no pwin, S3) l2={l2}", _make_joint(False, True, False), y, train_ids, gold, l2_reg=l2)
    for l2 in (6.0, 12.0, 25.0):
        _eval_lovo_sub(f"Joint (Ref+S2+dur, no pwin, S3) l2={l2}", _make_joint(True, True, False), y, train_ids, gold, l2_reg=l2)
    _eval_lovo_sub("Joint Fast-Tier (Ref+S2+dur, no S3) l2=12", _make_joint(True, False, False), y, train_ids, gold, l2_reg=12.0)
    _eval_lovo_sub("Joint Fast-Tier (Ref+S2, no dur, no S3) l2=12", _make_joint(False, False, False), y, train_ids, gold, l2_reg=12.0)


def audit_pillar3_adv_pen_winner(train_ids: list[str], gold: dict[str, Any], caches: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("PILLAR 3 AUDIT (Train-322): Advantages, Penalties, Winner Side")
    print("=" * 72)

    s2_rich = {m: build_s2_rich_features(m, caches) for m in train_ids}

    # Check correlation of Sprint 2 near-score features with gold advantages and residual adv errors
    g_adv = np.array([int(gold[m]["final_adv_a"]) + int(gold[m]["final_adv_b"]) for m in train_ids], dtype=np.float64)
    g_pen = np.array([int(gold[m]["final_pen_a"]) + int(gold[m]["final_pen_b"]) for m in train_ids], dtype=np.float64)
    mid_sub = np.array([s2_rich[m]["mid_sub_episodes"] for m in train_ids], dtype=np.float64)
    near_adv = np.array([s2_rich[m]["near_score_adv_cnt"] for m in train_ids], dtype=np.float64)
    short_pin = np.array([s2_rich[m]["short_pin_flashes"] for m in train_ids], dtype=np.float64)
    max_stat = np.array([s2_rich[m]["max_static_dur"] for m in train_ids], dtype=np.float64)
    n_stat25 = np.array([s2_rich[m]["n_static_25s"] for m in train_ids], dtype=np.float64)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.std() < 1e-8 or b.std() < 1e-8:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    print(
        f"Corr with total gold ADV: mid_sub={_corr(g_adv, mid_sub):+.3f}, "
        f"near_adv={_corr(g_adv, near_adv):+.3f}, short_pin={_corr(g_adv, short_pin):+.3f}"
    )
    print(
        f"Corr with total gold PEN: max_static_dur={_corr(g_pen, max_stat):+.3f}, "
        f"n_static_25s={_corr(g_pen, n_stat25):+.3f}"
    )

    # Audit Winner Side breakdown on Train-322 using Sprint 1 Stage 3 predictions
    s1_diag = json.loads(
        (Path(__file__).resolve().parents[1] / "phase2_sprint1_full_signals/train322_diagnostics.json").read_text()
    )["per_match"]

    err_cats: Counter[str] = Counter()
    tot_w = 0
    ok_w = 0
    tie_pts_tot = 0
    tie_pts_ok = 0
    sub_tot = 0
    sub_ok = 0
    pts_lead_tot = 0
    pts_lead_ok = 0
    for m in train_ids:
        g = gold[m]
        gw = str(g.get("winner_side") or "")
        if gw not in ("A", "B"):
            continue
        tot_w += 1
        d = s1_diag[m]["stage3"]
        pw = str(d["winner_side"])
        pa, pb = int(d["points_a"]), int(d["points_b"])
        ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
        is_sub = str(g["end_method"]) == "submission"
        if pw == gw:
            ok_w += 1
        if is_sub:
            sub_tot += 1
            if pw == gw:
                sub_ok += 1
        if pa == pb:
            tie_pts_tot += 1
            if pw == gw:
                tie_pts_ok += 1
        else:
            pts_lead_tot += 1
            if pw == gw:
                pts_lead_ok += 1

        if pw != gw:
            if pa != pb and ((pa > pb and gw == "B") or (pb > pa and gw == "A")):
                if (ga > gb and gw == "A") or (gb > ga and gw == "B"):
                    err_cats["pts_side_flipped_or_wrong"] += 1
                else:
                    err_cats["sub_comeback_against_pts_lead"] += 1
            elif pa == pb:
                if is_sub:
                    err_cats["tied_pts_sub_winner_wrong"] += 1
                else:
                    err_cats["tied_pts_nonsub_winner_wrong"] += 1
            else:
                err_cats["other"] += 1

    print(
        f"S1 Stage 3 Winner Side (Train-322): {ok_w}/{tot_w} ({100*ok_w/tot_w:.2f}%) | "
        f"pts_lead={pts_lead_ok}/{pts_lead_tot} ({100*pts_lead_ok/max(1,pts_lead_tot):.1f}%) | "
        f"pts_tied={tie_pts_ok}/{tie_pts_tot} ({100*tie_pts_ok/max(1,tie_pts_tot):.1f}%) | "
        f"sub={sub_ok}/{sub_tot} ({100*sub_ok/max(1,sub_tot):.1f}%)"
    )
    print("Winner error breakdown:", dict(err_cats))

    # Check if we can align Sprint 2 darker/lighter (A/B) with IBJJF Armband (A/B) using on-camera scoring events!
    align_ok = 0
    align_tot = 0
    for m in train_ids:
        g = gold[m]
        gw = str(g.get("winner_side") or "")
        if gw not in ("A", "B"):
            continue
        # Correlate zoom/s6/s7 scoring events (side A/B) with S2 dominant_side at [t-6, t]
        tl = caches["s2_timelines"][m]
        ivs = tl.get("intervals") or []
        same_votes = 0.0
        flip_votes = 0.0
        for src_k in ("step7_docs", "step6_docs", "zoom_docs"):
            doc = caches[src_k].get(m)
            if not doc:
                continue
            for ev in doc.get("events") or []:
                ath = str(ev.get("athlete") or "").upper()
                ts = ev.get("timestamp_sec")
                if ath not in ("A", "B") or ts is None:
                    continue
                t_q = float(ts) - 3.0
                for iv in ivs:
                    if float(iv["t_start"]) <= t_q <= float(iv["t_end"]):
                        dom = str(iv["dominant_side"])
                        if dom in ("A", "B"):
                            if dom == ath:
                                same_votes += 1.0
                            else:
                                flip_votes += 1.0
                        break
        if same_votes + flip_votes >= 1.0:
            s2_is_same = same_votes >= flip_votes
            r2 = s2_rich[m]
            dom_w = "A" if r2["s2_dom_a_share"] >= 0.5 else "B"
            mapped_w = dom_w if s2_is_same else ("B" if dom_w == "A" else "A")
            align_tot += 1
            if mapped_w == gw:
                align_ok += 1
    print(
        f"S2 dominant-share mapped via on-camera scoring events vs gold winner: "
        f"{align_ok}/{align_tot} ({100*align_ok/max(1,align_tot):.1f}%)"
    )


def audit_pillar4_ref_blind(train_ids: list[str], gold: dict[str, Any], caches: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("PILLAR 4 AUDIT (Train-322): Ref-Blind Athlete-Only Calibration Check")
    print("=" * 72)
    eb_s2 = []
    for m in train_ids:
        tl = caches["s2_timelines"][m]
        g = gold[m]
        eb_s2.append(err_best_pair(tl["engine_points_a"], tl["engine_points_b"], g["final_points_a"], g["final_points_b"]))
    print(f"Sprint 2 frozen timeline Ref-Blind Points MAE (Train-322): {np.mean(eb_s2):.4f}")

    # Test confidence & hold_dur filtering of S2 transitions (keeping strictly IBJJFRefereeEngine!)
    for min_conf in (0.22, 0.28, 0.34, 0.40, 0.46):
        for min_hold in (3.0, 4.5, 6.0):
            errs = []
            exact = 0
            for m in train_ids:
                tl = caches["s2_timelines"][m]
                g = gold[m]
                evs = [
                    {
                        "timestamp_sec": tr["t_sec"],
                        "athlete": tr["actor"],
                        "points": tr["awarded_pts"],
                        "confidence": tr["confidence"],
                    }
                    for tr in tl.get("scoring_transitions") or []
                    if int(tr.get("awarded_pts", 0)) > 0
                    and float(tr.get("confidence", 0.0)) >= min_conf
                    and float(tr.get("hold_dur_sec", 0.0)) >= min_hold
                ]
                sim = simulate_ibjjf_match(g, points_a=0, points_b=0, point_events=evs)
                e = err_best_pair(sim["points_a"], sim["points_b"], g["final_points_a"], g["final_points_b"])
                errs.append(e)
                if e == 0.0:
                    exact += 1
            print(
                f"  Ref-Blind min_conf>={min_conf:.2f} min_hold>={min_hold:.1f}s -> "
                f"MAE={np.mean(errs):.4f}, exact={100*exact/len(train_ids):.2f}%"
            )


def main() -> int:
    sp = load_sprint3_split()
    train_ids = sp["train_ids"]
    gold = sp["gold_by_id"]
    caches = load_all_cached_409(sp)

    audit_pillar1_blind_ref(train_ids, gold, caches)
    audit_pillar2_submissions(train_ids, gold, caches)
    audit_pillar3_adv_pen_winner(train_ids, gold, caches)
    audit_pillar4_ref_blind(train_ids, gold, caches)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
