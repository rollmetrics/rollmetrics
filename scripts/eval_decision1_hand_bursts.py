"""Evaluate gemini-decision-1 vs hand_student_v2 (OOF) on human-labeled hand bursts.

Strict calibration-only benchmark (zero heldout access):
  1. hand_student_v2 5-fold venue-grouped OOF ($0.00 local ONNX)
  2. gemini-decision-1 zero-shot (single prefill pass, 0 output tokens)
  3. Hybrid ensemble and confidence-gated escalation
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from PIL import Image, ImageDraw
from rollmetrics.video.hand_student import SIGNAL_CLASSES
from rollmetrics.video.hand_student_v2 import SIG_OF_LABEL, VALUE_CLASSES, VALUE_MAP

DEFAULT_LABELS = Path("knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl")
DEFAULT_STUDENT_PREDS = Path("data/runtime/models/hand_student_v2/preds_v2_winner.jsonl")
DEFAULT_OUT_DIR = Path("data/runtime/evals/decision1_hand_bursts")

RAW_ROOTS = (
    Path("data/runtime/hand_crops/hand_harvest_v2/raw"),
    Path("data/runtime/hand_crops/venue_scan_v1/raw"),
    Path("data/runtime/hand_crops/hand_harvest_v1/raw"),
)

DECISION1_USD_PER_M_INPUT = 0.10

QUESTIONS: dict[str, Any] = {
    "signal_class": {
        "type": "choice",
        "instructions": (
            "Classify the IBJJF Brazilian Jiu-Jitsu referee hand gesture shown across this sequence of zoomed hand crops "
            "(ordered chronologically left-to-right, top-to-bottom)."
        ),
        "criteria": {
            "points": "Referee clearly holds up 2, 3, or 4 extended fingers vertically to award IBJJF points.",
            "advantage": "Referee extends an open flat palm horizontally or sideways (fingers together/flat) to award an advantage.",
            "penalty": "Referee raises a closed clenched fist (or points down/up for a penalty foul).",
            "other": (
                "Non-scoring gesture: raising winner's arm at end of match, procedural/stoppage/Parou gesture, "
                "canceling points, neutral hand not signaling, or background referee from another mat."
            ),
            "unusable": "Hand is missing, cut off, heavily occluded, not tracked, or too blurry to identify any gesture.",
        },
    },
    "point_value": {
        "type": "choice",
        "instructions": (
            "Assuming the referee is holding up extended fingers to award IBJJF points, how many fingers are extended vertically? "
            "Pick the best match among 2, 3, or 4 fingers."
        ),
        "criteria": {
            "two": "2 fingers extended vertically (index and middle finger forming a V or peace sign: 2 points).",
            "three": "3 fingers extended vertically (index, middle, and ring finger up: 3 points).",
            "four": "4 fingers extended vertically (all four fingers up, thumb folded or visible: 4 points).",
        },
    },
    "is_points_noul": {
        "type": "noul",
        "instructions": (
            "Is the referee clearly signaling 2, 3, or 4 IBJJF points with raised extended fingers "
            "in at least one sharp frame of this burst?"
        ),
    },
}


def resolve_frames(rel_frames: list[str], max_k: int = 8) -> list[Path]:
    found: list[Path] = []
    for rel in rel_frames:
        for rt in RAW_ROOTS:
            p = rt / rel
            if p.exists():
                found.append(p)
                break
    found.sort(key=lambda p: p.name)
    if len(found) > max_k:
        idxs = np.linspace(0, len(found) - 1, max_k).round().astype(int)
        found = [found[i] for i in idxs]
    return found


def make_contact_sheet_b64(paths: list[Path], tile: int = 160) -> str:
    imgs = [Image.open(p).convert("RGB").resize((tile, tile), Image.Resampling.BICUBIC) for p in paths]
    cols = min(4, len(imgs))
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(imgs):
        x, y = (i % cols) * tile, (i // cols) * tile
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 22, y + 16], fill=(0, 0, 0))
        draw.text((x + 4, y + 2), f"#{i + 1}", fill=(255, 255, 255))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_one(row: dict[str, Any], api_key: str, use_high_res: bool = True) -> dict[str, Any]:
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    paths = resolve_frames(row["frames"], max_k=8)
    b64 = make_contact_sheet_b64(paths, tile=160)
    img_block: dict[str, Any] = {"type": "image", "data": b64, "mime_type": "image/jpeg"}
    if use_high_res:
        img_block["resolution"] = "high"
    arm = row.get("arm", "unknown")
    t0 = time.perf_counter()
    res = None
    last_err = ""
    for attempt in range(3):
        try:
            res = client.decisions.create(
                model="gemini-decision-1",
                input=[
                    {
                        "type": "text",
                        "text": f"IBJJF referee {arm}-hand crop burst ({len(paths)} sequential frames labeled #1..#{len(paths)}).\n",
                    },
                    img_block,
                ],
                questions=QUESTIONS,
            )
            break
        except Exception as exc:  # noqa: BLE001 - catch SDK API/network/safety errors for retry or fallback
            last_err = str(exc)
            if "prohibited_content" in last_err.lower() or "input blocked" in last_err.lower():
                return {
                    "burst_id": row["burst_id"],
                    "match_id": row["match_id"],
                    "venue": row["venue"],
                    "label": row["label"],
                    "n_frames_sent": len(paths),
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "input_tokens": 0,
                    "blocked": True,
                    "ps": [0.0, 0.0, 0.0, 0.0, 1.0],
                    "pv": [1.0 / 3, 1.0 / 3, 1.0 / 3],
                    "p_points_noul": 0.0,
                    "sig_choice": "unusable",
                    "val_choice": "two",
                }
            if "resolution" in last_err.lower() and "resolution" in img_block:
                img_block.pop("resolution", None)
                continue
            time.sleep(0.5 * (attempt + 1))
    if res is None:
        raise RuntimeError(f"Failed for {row['burst_id']}: {last_err}")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ans = res.answers
    sc = ans["signal_class"]
    pv = ans["point_value"]
    noul = ans["is_points_noul"]
    return {
        "burst_id": row["burst_id"],
        "match_id": row["match_id"],
        "venue": row["venue"],
        "label": row["label"],
        "n_frames_sent": len(paths),
        "ms": round(dt_ms, 1),
        "input_tokens": int(res.usage.total_input_tokens),
        "ps": [float(sc.probabilities.get(c, 0.0)) for c in SIGNAL_CLASSES],
        "pv": [float(pv.probabilities.get(c, 0.0)) for c in VALUE_CLASSES],
        "p_points_noul": float(noul.noul),
        "sig_choice": sc.choice,
        "val_choice": pv.choice,
    }


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return wins / (len(pos) * len(neg))


def eval_predictions(preds: list[dict[str, Any]], use_noul_for_pts: bool = False) -> dict[str, Any]:
    sig_idx = {c: i for i, c in enumerate(SIGNAL_CLASSES)}
    sig_correct = 0
    val_correct = 0
    val_total = 0
    y_pts: list[int] = []
    p_pts: list[float] = []
    brier_pts: list[float] = []
    per_sig_ok = {c: 0 for c in SIGNAL_CLASSES}
    per_sig_n = {c: 0 for c in SIGNAL_CLASSES}

    for r in preds:
        lbl = r["label"]
        if lbl not in SIG_OF_LABEL:
            continue
        gt_sig = SIG_OF_LABEL[lbl]
        ps = np.asarray(r["ps"], dtype=np.float64)
        pred_sig = SIGNAL_CLASSES[int(np.argmax(ps))]
        per_sig_n[gt_sig] += 1
        if pred_sig == gt_sig:
            sig_correct += 1
            per_sig_ok[gt_sig] += 1

        is_pt = 1 if gt_sig == "points" else 0
        prob_pt = float(r["p_points_noul"]) if (use_noul_for_pts and "p_points_noul" in r) else float(ps[sig_idx["points"]])
        y_pts.append(is_pt)
        p_pts.append(prob_pt)
        brier_pts.append((prob_pt - is_pt) ** 2)

        if lbl in VALUE_MAP:
            val_total += 1
            pv = np.asarray(r["pv"], dtype=np.float64)
            if int(np.argmax(pv)) == VALUE_MAP[lbl]:
                val_correct += 1

    y_arr = np.asarray(y_pts, dtype=np.int32)
    p_arr = np.asarray(p_pts, dtype=np.float64)
    pred_bin = (p_arr >= 0.5).astype(np.int32)
    tp = int(np.sum((pred_bin == 1) & (y_arr == 1)))
    fp = int(np.sum((pred_bin == 1) & (y_arr == 0)))
    fn = int(np.sum((pred_bin == 0) & (y_arr == 1)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1_05 = 2 * prec * rec / max(1e-9, prec + rec)

    best_f1, best_thr = 0.0, 0.5
    for thr in np.linspace(0.1, 0.9, 81):
        pb = (p_arr >= thr).astype(np.int32)
        t_tp = int(np.sum((pb == 1) & (y_arr == 1)))
        t_fp = int(np.sum((pb == 1) & (y_arr == 0)))
        t_fn = int(np.sum((pb == 0) & (y_arr == 1)))
        t_p = t_tp / max(1, t_tp + t_fp)
        t_r = t_tp / max(1, t_tp + t_fn)
        t_f1 = 2 * t_p * t_r / max(1e-9, t_p + t_r)
        if t_f1 > best_f1:
            best_f1, best_thr = t_f1, float(thr)

    return {
        "n": len(y_arr),
        "signal_acc": round(sig_correct / max(1, len(y_arr)), 4),
        "value_acc": round(val_correct / max(1, val_total), 4),
        "value_n": val_total,
        "pts_f1_at_05": round(f1_05, 4),
        "pts_prec_at_05": round(prec, 4),
        "pts_rec_at_05": round(rec, 4),
        "pts_best_f1": round(best_f1, 4),
        "pts_best_thr": round(best_thr, 2),
        "pts_auroc": round(auroc(y_arr, p_arr), 4),
        "pts_brier": round(float(np.mean(brier_pts)), 4),
        "per_signal_recall": {c: round(per_sig_ok[c] / max(1, per_sig_n[c]), 3) for c in SIGNAL_CLASSES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark gemini-decision-1 on human-labeled hand bursts.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--student-preds", type=Path, default=DEFAULT_STUDENT_PREDS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    load_dotenv(".env")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("ROLLMETRICS_GEMINI_API_KEY") or ""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "decision1_preds.jsonl"
    summary_json = args.out_dir / "summary.json"

    human_rows = [json.loads(line) for line in args.labels.read_text().splitlines() if line.strip()]
    human_rows = [r for r in human_rows if r.get("label") in SIG_OF_LABEL]
    v2_preds = {
        r["burst_id"]: r
        for r in (json.loads(line) for line in args.student_preds.read_text().splitlines() if line.strip())
    }

    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                existing[obj["burst_id"]] = obj

    todo = [r for r in human_rows if r["burst_id"] not in existing]
    print(f"Total bursts: {len(human_rows)} | cached: {len(existing)} | todo: {len(todo)}", flush=True)

    if todo:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY or ROLLMETRICS_GEMINI_API_KEY is required.")
        t0_wall = time.perf_counter()
        with out_jsonl.open("a") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(call_one, r, api_key, True): r["burst_id"] for r in todo}
            for done_n, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                existing[rec["burst_id"]] = rec
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if done_n % 50 == 0 or done_n == len(todo):
                    print(f"  {done_n}/{len(todo)} in {time.perf_counter() - t0_wall:.1f}s", flush=True)

    d1_list = [existing[r["burst_id"]] for r in human_rows if r["burst_id"] in existing]
    v2_list = [v2_preds[r["burst_id"]] for r in human_rows if r["burst_id"] in v2_preds]

    hybrids: dict[str, Any] = {}
    for w_d1 in (0.35, 0.50, 0.65):
        fused_all = []
        for r in human_rows:
            bid = r["burst_id"]
            if bid not in v2_preds or bid not in existing:
                continue
            p2, p1 = v2_preds[bid], existing[bid]
            if p1.get("blocked"):
                ps, pv = np.asarray(p2["ps"]), np.asarray(p2["pv"])
            else:
                ps = (1.0 - w_d1) * np.asarray(p2["ps"]) + w_d1 * np.asarray(p1["ps"])
                pv = (1.0 - w_d1) * np.asarray(p2["pv"]) + w_d1 * np.asarray(p1["pv"])
            fused_all.append({"burst_id": bid, "label": r["label"], "ps": ps.tolist(), "pv": pv.tolist()})
        hybrids[f"blend_all_w{w_d1:.2f}"] = eval_predictions(fused_all)

    for tau in (0.65, 0.75, 0.85):
        esc_list = []
        n_esc = 0
        for r in human_rows:
            bid = r["burst_id"]
            if bid not in v2_preds or bid not in existing:
                continue
            p2, p1 = v2_preds[bid], existing[bid]
            ps2, pv2 = np.asarray(p2["ps"]), np.asarray(p2["pv"])
            uncertain = (float(np.max(ps2)) < tau) or (float(ps2[0]) >= 0.35 and float(np.max(pv2)) < tau)
            if uncertain and not p1.get("blocked"):
                n_esc += 1
                ps = 0.55 * ps2 + 0.45 * np.asarray(p1["ps"])
                pv = 0.55 * pv2 + 0.45 * np.asarray(p1["pv"])
            else:
                ps, pv = ps2, pv2
            esc_list.append({"burst_id": bid, "label": r["label"], "ps": ps.tolist(), "pv": pv.tolist()})
        m = eval_predictions(esc_list)
        m["escalated_pct"] = round(100.0 * n_esc / max(1, len(esc_list)), 1)
        m["escalated_n"] = n_esc
        hybrids[f"escalate_tau{tau:.2f}"] = m

    lat_ms = [x["ms"] for x in d1_list]
    toks = [x["input_tokens"] for x in d1_list]
    summary = {
        "n_bursts": len(d1_list),
        "blocked_count": sum(1 for x in d1_list if x.get("blocked")),
        "signal_classes": list(SIGNAL_CLASSES),
        "latency_ms": {
            "median": round(float(np.median(lat_ms)), 1),
            "p95": round(float(np.percentile(lat_ms, 95)), 1),
            "mean": round(float(np.mean(lat_ms)), 1),
        },
        "tokens": {
            "mean": round(float(np.mean(toks)), 1),
            "total": int(sum(toks)),
            "cost_usd_total": round(sum(toks) * DECISION1_USD_PER_M_INPUT / 1_000_000, 5),
            "cost_usd_per_burst": round(float(np.mean(toks)) * DECISION1_USD_PER_M_INPUT / 1_000_000, 6),
        },
        "student_v2_oof": eval_predictions(v2_list),
        "decision1_zero_shot_choice": eval_predictions(d1_list, use_noul_for_pts=False),
        "decision1_zero_shot_noul": eval_predictions(d1_list, use_noul_for_pts=True),
        "hybrids": hybrids,
    }
    summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
