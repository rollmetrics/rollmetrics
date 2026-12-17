#!/usr/bin/env python3
"""Self-contained Cloud Run L4 GPU worker for 39-fold Train-322 LOVO (ZERO Dev-Val or Gemini deps)."""

from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[5]
for _p in (REPO_ROOT / "backend", REPO_ROOT / "scripts"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rollmetrics.video.temporal_match_decoder import (
    CandidateRaiseEpisode,
    apply_logit_calibration,
    build_bout_p4_head_inputs,
)
from train_temporal_decoder import (
    FastTreeDPHelper,
    _featurize_episode,
    calibrate_on_train_bouts,
    compute_fold_em_targets,
    compute_inner_oof_embs,
    compute_inner_oof_p4_head,
    fit_single_model,
    visual_prior_p4,
)

INTER_EP_CTX_DIM = 8


def build_strict_fold_burst_anchors(
    bursts: list[dict[str, Any]],
    allowed_mids: set[str],
    forbidden_vids: set[str],
) -> dict[tuple[str, str], list[tuple[float, float, str]]]:
    anchors: dict[tuple[str, str], list[tuple[float, float, str]]] = defaultdict(list)
    for d in bursts:
        mid = str(d.get("match_id") or "")
        ven = str(d.get("venue") or "")
        if any(fv and (fv in mid or fv == ven) for fv in forbidden_vids):
            continue
        if d.get("in_gold_pin") and mid not in allowed_mids:
            continue
        lbl = str(d.get("label") or "").strip().lower()
        arm = str(d.get("arm") or "").strip().lower()
        if arm in ("right", "left") and lbl and lbl not in ("skip", "cant_tell"):
            anchors[(mid, arm)].append((float(d.get("t0", 0.0)), float(d.get("t1", 0.0)), lbl))
    return anchors


def _inter_episode_ctx(b: dict[str, Any]) -> np.ndarray:
    eps: list[CandidateRaiseEpisode] = b["episodes"]
    n = len(eps)
    if n == 0:
        return np.zeros((0, INTER_EP_CTX_DIM), dtype=np.float32)
    dur = max(10.0, float(b.get("duration_sec", 300.0)))
    extras = b.get("ep_meta_extras") or [{} for _ in range(n)]
    out = np.zeros((n, INTER_EP_CTX_DIM), dtype=np.float32)
    for i, ep in enumerate(eps):
        t_cur = float(ep.t_award or ep.t0)
        dt_prev = math.log1p(max(0.0, t_cur - float(eps[i - 1].t_award or eps[i - 1].t0))) if i > 0 else 4.0
        dt_next = math.log1p(max(0.0, float(eps[i + 1].t_award or eps[i + 1].t0) - t_cur)) if i + 1 < n else 4.0
        same_prev = 1.0 if (i > 0 and eps[i - 1].arm == ep.arm) else 0.0
        same_next = 1.0 if (i + 1 < n and eps[i + 1].arm == ep.arm) else 0.0
        arm_r = 1.0 if ep.arm == "right" else -1.0
        rel_pos = float(np.clip(t_cur / dur, 0.0, 1.0))
        ex = extras[i]
        out[i] = np.array([
            dt_prev, dt_next, same_prev, same_next, arm_r, rel_pos,
            float(ex.get("armband_agree", 0.5)), float(ex.get("th_rel_q85", 0.5)),
        ], dtype=np.float32)
    return out


class BiGRUTCNSequenceDecoder(nn.Module):
    def __init__(
        self,
        tab_dim: int,
        val_dim: int,
        seq_ch: int,
        emb_dim: int = 8,
        p4_head_dim: int = 4,
        ctx_dim: int = INTER_EP_CTX_DIM,
        hidden_dim: int = 64,
        gru_hidden: int = 48,
        drop_p: float = 0.28,
        val_res_scale: float = 0.55,
    ) -> None:
        super().__init__()
        self.val_res_scale = val_res_scale
        self.conv1 = nn.Conv1d(seq_ch, 32, kernel_size=3, dilation=1, padding=1)
        self.conv2 = nn.Conv1d(32, 32, kernel_size=3, dilation=2, padding=2)
        self.conv3 = nn.Conv1d(32, 24, kernel_size=3, dilation=4, padding=4)
        in_dim = tab_dim + 72 + emb_dim + p4_head_dim + ctx_dim
        self.ep_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(drop_p),
        )
        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=drop_p,
        )
        self.ctx_norm = nn.LayerNorm(hidden_dim + 2 * gru_hidden)
        self.ctx_drop = nn.Dropout(drop_p)
        self.fc_det = nn.Linear(hidden_dim + 2 * gru_hidden, 1)
        self.fc_val = nn.Linear(val_dim + emb_dim + p4_head_dim + 2 * gru_hidden, 3)
        nn.init.zeros_(self.fc_val.weight)
        nn.init.zeros_(self.fc_val.bias)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_seq: torch.Tensor,
        x_val: torch.Tensor,
        x_emb: torch.Tensor,
        x_p4: torch.Tensor,
        x_ctx: torch.Tensor,
        slices: list[tuple[int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = F.silu(self.conv1(x_seq))
        h2 = F.silu(self.conv2(h1) + h1)
        h3 = F.silu(self.conv3(h2))
        h_act = h3[:, :, 8:]
        tcn_feat = torch.cat(
            [h_act.mean(dim=2), h_act.amax(dim=2), h_act[:, :, 8:].mean(dim=2) - h_act[:, :, :8].mean(dim=2)],
            dim=1,
        )
        z_in = torch.cat([x_tab, tcn_feat, x_emb, x_p4, x_ctx], dim=1)
        h_ep = self.ep_proj(z_in)
        non_empty = [(bi, s0, s1) for bi, (s0, s1) in enumerate(slices) if s1 > s0]
        gru_flat = torch.zeros((h_ep.shape[0], 2 * self.bigru.hidden_size), device=h_ep.device, dtype=h_ep.dtype)
        if non_empty:
            lengths = [s1 - s0 for _, s0, s1 in non_empty]
            max_l = max(lengths)
            padded = torch.zeros((len(non_empty), max_l, h_ep.shape[1]), device=h_ep.device, dtype=h_ep.dtype)
            for idx_b, (_, s0, s1) in enumerate(non_empty):
                padded[idx_b, : s1 - s0] = h_ep[s0:s1]
            packed = nn.utils.rnn.pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
            out_packed, _ = self.bigru(packed)
            out_pad, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True, total_length=max_l)
            for idx_b, (_, s0, s1) in enumerate(non_empty):
                gru_flat[s0:s1] = out_pad[idx_b, : s1 - s0]
        h_comb = self.ctx_drop(self.ctx_norm(torch.cat([h_ep, gru_flat], dim=1)))
        det_logit = self.fc_det(h_comb).squeeze(-1)
        q = torch.sigmoid(det_logit)
        prior_logits = x_val[:, :3] * x_val[:, 6:7]
        val_logits = prior_logits + self.val_res_scale * self.fc_val(torch.cat([x_val, x_emb, x_p4, gru_flat], dim=1))
        v_probs = F.softmax(val_logits, dim=-1)
        p4 = torch.cat([(1.0 - q).unsqueeze(-1), q.unsqueeze(-1) * v_probs], dim=-1)
        return det_logit, val_logits, p4


def _build_dp_tensors(
    tr_bouts: list[dict[str, Any]],
    slices: list[tuple[int, int]],
    em_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    device: str,
) -> tuple[torch.Tensor, ...]:
    g4 = np.concatenate([em_map[b["match_id"]][0] for b in tr_bouts], axis=0)
    dw = np.concatenate([em_map[b["match_id"]][1] for b in tr_bouts], axis=0)
    w0 = np.array([em_map[b["match_id"]][3] for b in tr_bouts], dtype=np.float32)
    arm_slots: list[list[int]] = []
    for bi, b in enumerate(tr_bouts):
        s0, _ = slices[bi]
        rm = em_map[b["match_id"]][2]
        arm_slots.append([s0 + i for i, ep in enumerate(b["episodes"]) if ep.arm == "right" and rm[i] > 0.5])
        arm_slots.append([s0 + i for i, ep in enumerate(b["episodes"]) if ep.arm == "left" and rm[i] > 0.5])
    k_max = max(1, max(len(x) for x in arm_slots))
    slot_np = np.zeros((2 * len(tr_bouts), k_max), dtype=np.int64)
    mask_np = np.zeros((2 * len(tr_bouts), k_max), dtype=bool)
    for ri, sl in enumerate(arm_slots):
        for ci, idx_ep in enumerate(sl):
            slot_np[ri, ci] = idx_ep
            mask_np[ri, ci] = True
    val_sum = np.maximum(1e-6, np.sum(g4[:, 1:4], axis=1, keepdims=True))
    val_w = (1.0 - g4[:, 0]).astype(np.float32)
    return (
        torch.from_numpy((1.0 - g4[:, 0]).astype(np.float32)).to(device),
        torch.from_numpy(dw.astype(np.float32)).to(device),
        torch.from_numpy((g4[:, 1:4] / val_sum).astype(np.float32)).to(device),
        torch.from_numpy(val_w).to(device),
        torch.from_numpy(slot_np).to(device),
        torch.from_numpy(mask_np).to(device),
        torch.from_numpy(w0).to(device),
    )


def fit_and_predict_bigru_tcn(
    tr_bouts: list[dict[str, Any]],
    te_bouts: list[dict[str, Any]],
    *,
    fold_anchors: dict[tuple[str, str], list[tuple[float, float, str]]],
    device: str,
    dp_helper: FastTreeDPHelper,
    n_seeds: int = 3,
    epochs: int = 55,
    seed: int = 42,
) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    def _extract_raw(bouts_list: list[dict[str, Any]]):
        tabs_l, seqs_l, vals_l, ctxs_l = [], [], [], []
        sl: list[tuple[int, int]] = []
        cur = 0
        for b in bouts_list:
            eps = b["episodes"]
            s0 = cur
            for ep in eps:
                t_f, s_f, v_f = _featurize_episode(ep, use_p6=True, use_sg=True)
                tabs_l.append(t_f)
                seqs_l.append(s_f)
                vals_l.append(v_f)
            if eps:
                ctxs_l.append(_inter_episode_ctx(b))
            cur += len(eps)
            sl.append((s0, cur))
        if not tabs_l:
            return (
                np.zeros((0, 1), dtype=np.float32),
                np.zeros((0, 1, 24), dtype=np.float32),
                np.zeros((0, 21), dtype=np.float32),
                np.zeros((0, INTER_EP_CTX_DIM), dtype=np.float32),
                sl,
            )
        return (
            np.stack(tabs_l).astype(np.float32),
            np.stack(seqs_l).astype(np.float32),
            np.stack(vals_l).astype(np.float32),
            np.concatenate(ctxs_l, axis=0).astype(np.float32),
            sl,
        )

    x_tr_raw, s_tr_np, v_tr_np, c_tr_raw, tr_slices = _extract_raw(tr_bouts)
    tab_mu = x_tr_raw.mean(axis=0, keepdims=True)
    tab_sd = x_tr_raw.std(axis=0, keepdims=True) + 1e-5
    ctx_mu = c_tr_raw.mean(axis=0, keepdims=True)
    ctx_sd = c_tr_raw.std(axis=0, keepdims=True) + 1e-5

    x_tr_np = ((x_tr_raw - tab_mu) / tab_sd).astype(np.float32)
    c_tr_np = ((c_tr_raw - ctx_mu) / ctx_sd).astype(np.float32)

    init_p4 = {b["match_id"]: [visual_prior_p4(ep) for ep in b["episodes"]] for b in tr_bouts}
    em_map = compute_fold_em_targets(tr_bouts, init_p4, burst_anchors=fold_anchors, miss_prob=0.10)
    gamma4_np = np.concatenate([em_map[b["match_id"]][0] for b in tr_bouts], axis=0)

    embs_tr_np, emb_mean, emb_comp = compute_inner_oof_embs(tr_bouts, tr_slices, gamma4_np, emb_dim=8)
    p4h_tr_np, p4h_mu, p4h_sd, p4h_w = compute_inner_oof_p4_head(tr_bouts, tr_slices, gamma4_np)

    xt = torch.from_numpy(x_tr_np).to(device)
    st = torch.from_numpy(s_tr_np).to(device)
    vt = torch.from_numpy(v_tr_np).to(device)
    et = torch.from_numpy(embs_tr_np).to(device)
    pt = torch.from_numpy(p4h_tr_np).to(device)
    ct = torch.from_numpy(c_tr_np).to(device)

    gt_a = torch.tensor([int(b["ga"]) for b in tr_bouts], dtype=torch.long, device=device)
    gt_b = torch.tensor([int(b["gb"]) for b in tr_bouts], dtype=torch.long, device=device)
    gt_max = torch.tensor([float(max(b["ga"], b["gb"])) for b in tr_bouts], dtype=torch.float32, device=device)
    gt_min = torch.tensor([float(min(b["ga"], b["gb"])) for b in tr_bouts], dtype=torch.float32, device=device)

    y_det_t, det_w_t, y_val_t, val_w_t, slot_t, mask_t, w0_t = _build_dp_tensors(tr_bouts, tr_slices, em_map, device)

    models: list[BiGRUTCNSequenceDecoder] = []
    tr_p4_members: list[np.ndarray] = []
    realign_ep = max(15, epochs // 2)

    for m_i in range(n_seeds):
        torch.manual_seed(seed + 41 * m_i)
        np.random.seed(seed + 41 * m_i)
        net = BiGRUTCNSequenceDecoder(
            tab_dim=x_tr_np.shape[1],
            val_dim=v_tr_np.shape[1],
            seq_ch=s_tr_np.shape[1],
            emb_dim=embs_tr_np.shape[1],
            p4_head_dim=p4h_tr_np.shape[1],
            ctx_dim=INTER_EP_CTX_DIM,
            hidden_dim=64 if m_i % 2 == 0 else 48,
            gru_hidden=48 if m_i % 2 == 0 else 36,
            drop_p=0.28,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.4e-3, weight_decay=3.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

        cur_y_det, cur_det_w, cur_y_val, cur_val_w, cur_slot, cur_mask, cur_w0 = (
            y_det_t, det_w_t, y_val_t, val_w_t, slot_t, mask_t, w0_t
        )
        net.train()
        for ep_i in range(epochs):
            if ep_i == realign_ep:
                net.eval()
                with torch.no_grad():
                    _, _, p4_mid = net(xt, st, vt, et, pt, ct, tr_slices)
                    p4_mid_np = p4_mid.detach().cpu().numpy()
                mid_map = {
                    b["match_id"]: [p4_mid_np[k] for k in range(tr_slices[bi][0], tr_slices[bi][1])]
                    for bi, b in enumerate(tr_bouts)
                }
                em_mid = compute_fold_em_targets(tr_bouts, mid_map, burst_anchors=fold_anchors, miss_prob=0.10)
                cur_y_det, cur_det_w, cur_y_val, cur_val_w, cur_slot, cur_mask, cur_w0 = _build_dp_tensors(
                    tr_bouts, tr_slices, em_mid, device
                )
                net.train()
            opt.zero_grad(set_to_none=True)
            det_logit, val_logits, p4_pred = net(xt, st, vt, et, pt, ct, tr_slices)
            bce = F.binary_cross_entropy_with_logits(det_logit, cur_y_det, reduction="none")
            loss_det = (bce * cur_det_w).sum() / torch.clamp(cur_det_w.sum(), min=1.0)
            log_vp = F.log_softmax(val_logits, dim=-1)
            ce_val = -(cur_y_val * log_vp).sum(dim=-1)
            loss_val = (ce_val * cur_val_w).sum() / torch.clamp(cur_val_w.sum(), min=1.0)
            exp_l1, dp_nll = dp_helper.forward_loss(
                p4_pred, cur_slot, cur_mask, gt_a, gt_b, gt_max, gt_min, cur_w0, under_weight=1.15
            )
            loss = loss_det + 0.85 * loss_val + 0.22 * exp_l1 + 0.16 * dp_nll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            _, _, p4_m = net(xt, st, vt, et, pt, ct, tr_slices)
            tr_p4_members.append(p4_m.detach().cpu().numpy())
        models.append(net)

    tr_p4_avg = np.mean(tr_p4_members, axis=0)
    tr_raw_map = {
        b["match_id"]: [tr_p4_avg[k] for k in range(tr_slices[bi][0], tr_slices[bi][1])]
        for bi, b in enumerate(tr_bouts)
    }
    alpha, beta, q_floor, _g7, ev_thr = calibrate_on_train_bouts(
        tr_bouts, tr_raw_map, decoder="joint_bayes", use_sg_potentials=True, q_floor=0.08, search_fine_grid=True
    )

    x_te_raw, s_te_np, v_te_np, c_te_raw, te_slices = _extract_raw(te_bouts)
    out_p4: dict[str, list[np.ndarray]] = {}
    if len(x_te_raw) == 0:
        for b in te_bouts:
            out_p4[b["match_id"]] = []
        return out_p4, {"alpha": alpha, "beta": beta, "q_floor": q_floor, "event_thr": ev_thr}

    x_te_np = ((x_te_raw - tab_mu) / tab_sd).astype(np.float32)
    c_te_np = ((c_te_raw - ctx_mu) / ctx_sd).astype(np.float32)
    te_eps = [ep for b in te_bouts for ep in b["episodes"]]
    embs_te_np = np.stack(
        [((ep.emb[None, :] - emb_mean) @ emb_comp)[0] if ep.has_tile else np.zeros(8, dtype=np.float32) for ep in te_eps]
    ).astype(np.float32)
    p4_te_raw = np.concatenate(
        [build_bout_p4_head_inputs(b["episodes"]) for b in te_bouts if b["episodes"]], axis=0
    ).astype(np.float32)
    p4h_te_np = (((p4_te_raw - p4h_mu) / p4h_sd) @ p4h_w).astype(np.float32)

    xt_e = torch.from_numpy(x_te_np).to(device)
    st_e = torch.from_numpy(s_te_np).to(device)
    vt_e = torch.from_numpy(v_te_np).to(device)
    et_e = torch.from_numpy(embs_te_np).to(device)
    pt_e = torch.from_numpy(p4h_te_np).to(device)
    ct_e = torch.from_numpy(c_te_np).to(device)

    with torch.no_grad():
        preds_m = [m(xt_e, st_e, vt_e, et_e, pt_e, ct_e, te_slices)[2].detach().cpu().numpy() for m in models]
    p4_te_avg = np.mean(preds_m, axis=0)
    for bi, b in enumerate(te_bouts):
        s0, s1 = te_slices[bi]
        raw_list = [p4_te_avg[k] for k in range(s0, s1)]
        out_p4[b["match_id"]] = apply_logit_calibration(raw_list, alpha, beta, q_floor=q_floor)
    return out_p4, {"alpha": round(alpha, 4), "beta": round(beta, 4), "q_floor": round(q_floor, 4), "event_thr": round(ev_thr, 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lovo-inputs-pkl", type=Path, required=True)
    ap.add_argument("--lovo-shard-idx", type=int, required=True)
    ap.add_argument("--lovo-num-shards", type=int, default=8)
    ap.add_argument("--lovo-shard-out", type=Path, required=True)
    ap.add_argument("--tcn-epochs", type=int, default=45)
    ap.add_argument("--tcn-ens-k", type=int, default=3)
    ap.add_argument("--bigru-epochs", type=int, default=55)
    ap.add_argument("--bigru-seeds", type=int, default=3)
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    pkg = pickle.loads(args.lovo_inputs_pkl.read_bytes())
    tr_bouts = pkg["tr_bouts"]
    sorted_tr_streams = pkg["sorted_tr_streams"]
    anchors_all = pkg["anchors_all"]
    ref_map_train322 = pkg["ref_map_train322"]
    dv_streams = pkg["dv_streams"]
    assert len(sorted_tr_streams) == 39
    assert not ({b["vid"] for b in tr_bouts} & dv_streams)

    dp_helper = FastTreeDPHelper(device)
    my_folds = [fi for fi in range(len(sorted_tr_streams)) if (fi % args.lovo_num_shards) == args.lovo_shard_idx]
    tcn_oof_v: dict[str, list[np.ndarray]] = {}
    tcn_oof_o: dict[str, list[np.ndarray]] = {}
    tcn_oof_thr: dict[str, float] = {}
    gru_oof_v: dict[str, list[np.ndarray]] = {}
    gru_oof_thr: dict[str, float] = {}

    t0_s = time.perf_counter()
    print(f"[lovo_gpu s{args.lovo_shard_idx}/{args.lovo_num_shards}] device={device}, folds={my_folds}", flush=True)
    for fi in my_folds:
        held_vid = sorted_tr_streams[fi]
        f_tr = [b for b in tr_bouts if b["vid"] != held_vid]
        f_te = [b for b in tr_bouts if b["vid"] == held_vid]
        f_tr_mids = {b["match_id"] for b in f_tr}
        assert held_vid not in {b["vid"] for b in f_tr}
        for b in f_tr:
            mid_b = b["match_id"]
            b["train_hud_evs"] = (
                ref_map_train322[mid_b]
                if (mid_b in ref_map_train322 and sum(x["value"] for x in ref_map_train322[mid_b]) == b["ga"] + b["gb"])
                else b["gt_evs"]
            )
        for b in f_te:
            b["train_hud_evs"] = b["gt_evs"]
        fold_anc = build_strict_fold_burst_anchors(anchors_all, f_tr_mids, {held_vid} | dv_streams)
        gp4, gmeta = fit_and_predict_bigru_tcn(
            f_tr, f_te, fold_anchors=fold_anc, device=device, dp_helper=dp_helper,
            n_seeds=args.bigru_seeds, epochs=args.bigru_epochs, seed=100 + fi,
        )
        for b in f_te:
            gru_oof_v[b["match_id"]] = gp4[b["match_id"]]
            gru_oof_thr[b["match_id"]] = float(gmeta["event_thr"])
        clf_tcn = fit_single_model(
            f_tr, device=device, dp_helper=dp_helper, fold_burst_anchors=fold_anc,
            use_p6=True, use_sg=True, use_p4=True, use_p4_occluded=True, use_p7=False,
            use_tcn=True, emb_mode="sup8", use_em_align=True, use_bout_loss=True,
            ensemble_k=args.tcn_ens_k, ensemble_avg_mode="postcal_median", use_oof_cal=True,
            decoder_for_cal="joint_bayes", epochs=args.tcn_epochs, seed=42,
            diverse_ens_specs=True, under_count_weight=1.15, dp_l1_weight=0.18,
            em_miss_prob=0.10, expanded_cal_grid=True,
        )
        ev_thr = float(clf_tcn.meta.get("event_threshold", 0.44))
        for b in f_te:
            p4_all = clf_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
            nv = len(b["episodes"])
            tcn_oof_v[b["match_id"]] = p4_all[:nv]
            tcn_oof_o[b["match_id"]] = p4_all[nv:]
            tcn_oof_thr[b["match_id"]] = ev_thr
        print(f"[lovo_gpu s{args.lovo_shard_idx}] fold {fi} ({held_vid}) done ({time.perf_counter()-t0_s:.1f}s)", flush=True)

    args.lovo_shard_out.parent.mkdir(parents=True, exist_ok=True)
    args.lovo_shard_out.write_bytes(
        pickle.dumps({
            "shard_idx": args.lovo_shard_idx,
            "folds": my_folds,
            "tcn_oof_v": tcn_oof_v,
            "tcn_oof_o": tcn_oof_o,
            "tcn_oof_thr": tcn_oof_thr,
            "gru_oof_v": gru_oof_v,
            "gru_oof_thr": gru_oof_thr,
        })
    )
    print(f"[lovo_gpu s{args.lovo_shard_idx}] COMPLETE ({len(gru_oof_v)} matches, {time.perf_counter()-t0_s:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
