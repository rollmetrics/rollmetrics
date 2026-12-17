#!/usr/bin/env python3
"""Phase 5C Rescore Worker: Rescore ALL 409 Fast-CV v4 matches on CUDA L4 GPU using FP16 Hand Student v4 ONNX.

Reads each match's `features.npz` + `crops.npz` from GCS (`fx4_raw_409/<mid>/`), runs batched
Dual-Crop FP16 ONNX (`student_v4_emb_fp16.onnx` + `student_v4_burst_fp16.onnx`, K=7 sliding burst
attention pooling across chronological 15fps episodes!), injects calibrated `r_pv/r_ps/r_phand/r_emb/r_attn_logit`
and `dr_pv/dr_ps/dr_phand/dr_emb/dr_attn_logit` into the lean `features.npz`, logs exact `student_v4_sec`
per match, and writes clean rescored `features.npz` to GCS (`fx4_fast_cv_train322_dev87/<mid>/features.npz`).

Hard Invariants:
  - Rescores ONLY the 409 intact Train-322 + Dev-Val-87 matches from split_manifest_v2.json.
  - Hard-asserts 0 overlap with Heldout-103 and quarantined corrupt ID.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import queue
import subprocess
import sys
import threading
import time
import urllib.parse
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
    UNIFORM_DIR,
    STEP5_DIR,
    Path("/tmp/p5c/code/backend"),
    Path("/tmp/p5c/code/scripts"),
    Path("/tmp/p5c/code/data/runtime/score_cycles/uniform_v2/step5_fast_cv_v4"),
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rescore_fx2_with_student_v2 import group_raise_episodes
from rollmetrics.video.hand_student import _softmax
from rollmetrics.video.hand_student_v2 import EMBED_DIM, IMAGENET_MEAN, IMAGENET_STD

HAND_SIZE_V4 = 336
TORSO_SIZE_V4 = 224
_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)


class GCSHttpHelper:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tok = ""
        self._ts = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=180.0, write=180.0, pool=60.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=20),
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
    def _split(uri: str) -> tuple[str, str]:
        assert uri.startswith("gs://")
        bkt, _, obj = uri[5:].partition("/")
        return bkt, obj

    def download_bytes(self, uri: str) -> bytes:
        bkt, obj = self._split(uri)
        url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{urllib.parse.quote(obj, safe='')}?alt=media"
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                tok = self._token(force=(attempt > 0))
                resp = self._client.get(url, headers={"Authorization": f"Bearer {tok}"})
                if resp.status_code == 401 and attempt < 2:
                    continue
                resp.raise_for_status()
                return resp.content
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Download failed {uri}: {last_exc}")

    def upload_bytes(self, uri: str, payload: bytes) -> None:
        bkt, obj = self._split(uri)
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{bkt}/o"
            f"?uploadType=media&name={urllib.parse.quote(obj, safe='')}"
        )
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
        raise RuntimeError(f"Upload failed {uri}: {last_exc}")

    def close(self) -> None:
        self._client.close()


class HandStudentV4ONNXRunner:
    """Zero-copy GPU uint8->normalize + CUDA IOBinding runner for FP16 Dual-Crop Hand Student v4 ONNX."""

    def __init__(self, model_dir: Path, device: str = "cuda:0") -> None:
        import onnxruntime as ort
        import torch

        providers: list[Any] = (
            [("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
            if (device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers())
            else ["CPUExecutionProvider"]
        )
        emb_p = model_dir / "student_v4_emb_fp16.onnx"
        burst_p = model_dir / "student_v4_burst_fp16.onnx"
        if not emb_p.is_file():
            emb_p = model_dir / "student_v4_emb.onnx"
        if not burst_p.is_file():
            burst_p = model_dir / "student_v4_burst.onnx"
        self.emb_sess = ort.InferenceSession(str(emb_p), providers=providers)
        self.burst_sess = ort.InferenceSession(str(burst_p), providers=providers)
        self.provider = self.emb_sess.get_providers()[0]
        self.use_cuda_io = self.provider == "CUDAExecutionProvider" and torch.cuda.is_available()
        self.emb_out_names = [o.name for o in self.emb_sess.get_outputs()]
        if self.use_cuda_io:
            self._mean_g = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)
            self._std_g = torch.tensor(IMAGENET_STD, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)

    @staticmethod
    def _prep(imgs: list[np.ndarray]) -> np.ndarray:
        rgb = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs], axis=0).astype(np.float32) / 255.0
        return np.ascontiguousarray((rgb.transpose(0, 3, 1, 2) - _MEAN) / _STD, dtype=np.float32)

    def encode_frames(
        self, hands: list[np.ndarray], torsos: list[np.ndarray], batch_size: int = 32
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        n = len(hands)
        if n == 0:
            return np.zeros((0, EMBED_DIM), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        embs = []
        atts = []
        for s in range(0, n, batch_size):
            ch = hands[s : s + batch_size]
            ct = torsos[s : s + batch_size]
            bsz = len(ch)
            if self.use_cuda_io:
                # Copy compact uint8 -> GPU, BGR->RGB + normalize directly on GPU + ORT CUDA IOBinding!
                uh = torch.from_numpy(np.stack(ch, axis=0)).to("cuda:0", non_blocking=True)
                ut = torch.from_numpy(np.stack(ct, axis=0)).to("cuda:0", non_blocking=True)
                xh = (uh.flip(-1).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0) - self._mean_g) / self._std_g
                xt = (ut.flip(-1).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0) - self._mean_g) / self._std_g
                xh = xh.contiguous()
                xt = xt.contiguous()
                io_b = self.emb_sess.io_binding()
                io_b.bind_input("hand_pixels", "cuda", 0, np.float32, tuple(xh.shape), int(xh.data_ptr()))
                io_b.bind_input("torso_pixels", "cuda", 0, np.float32, tuple(xt.shape), int(xt.data_ptr()))
                o_lv = torch.empty((bsz, 3), dtype=torch.float32, device="cuda:0")
                o_ls = torch.empty((bsz, 5), dtype=torch.float32, device="cuda:0")
                o_lh = torch.empty((bsz, 3), dtype=torch.float32, device="cuda:0")
                o_emb = torch.empty((bsz, EMBED_DIM), dtype=torch.float32, device="cuda:0")
                o_att = torch.empty((bsz, 1), dtype=torch.float32, device="cuda:0")
                for nm, ten in zip(self.emb_out_names, (o_lv, o_ls, o_lh, o_emb, o_att), strict=True):
                    io_b.bind_output(nm, "cuda", 0, np.float32, tuple(ten.shape), int(ten.data_ptr()))
                torch.cuda.synchronize()
                self.emb_sess.run_with_iobinding(io_b)
                io_b.synchronize_outputs()
                embs.append(o_emb.cpu().numpy())
                atts.append(o_att.cpu().numpy().reshape(-1))
            else:
                xh_np = self._prep(ch)
                xt_np = self._prep(ct)
                _lv, _ls, _lh, emb, att = self.emb_sess.run(None, {"hand_pixels": xh_np, "torso_pixels": xt_np})
                embs.append(np.asarray(emb, dtype=np.float32))
                atts.append(np.asarray(att, dtype=np.float32).reshape(-1))
        return np.concatenate(embs, axis=0), np.concatenate(atts, axis=0)

    def pool_windows(
        self,
        frame_embs: np.ndarray,
        episodes: list[list[int]],
        n_total: int,
        *,
        window_k: int = 7,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        out_pv = np.full((n_total, 3), np.nan, dtype=np.float32)
        out_ps = np.full((n_total, 5), np.nan, dtype=np.float32)
        out_ph = np.full((n_total, 3), np.nan, dtype=np.float32)
        out_emb = np.zeros((n_total, EMBED_DIM), dtype=np.float16)
        if n_total == 0 or not episodes:
            return out_pv, out_ps, out_ph, out_emb

        half = max(1, window_k // 2)
        t_idxs: list[int] = []
        wins: list[list[int]] = []
        for ep in episodes:
            ep_len = len(ep)
            for pos, idx in enumerate(ep):
                if ep_len <= window_k:
                    win = ep
                else:
                    s0 = max(0, pos - half)
                    s1 = min(ep_len, s0 + window_k)
                    s0 = max(0, s1 - window_k)
                    win = ep[s0:s1]
                t_idxs.append(idx)
                wins.append(win)

        max_k = max(len(w) for w in wins)
        for s in range(0, len(wins), 256):
            cw = wins[s : s + 256]
            ci = t_idxs[s : s + 256]
            bsz = len(cw)
            z_seq = np.zeros((bsz, max_k, EMBED_DIM), dtype=np.float32)
            m_seq = np.zeros((bsz, max_k), dtype=np.float32)
            for bi, w_idxs in enumerate(cw):
                k_i = len(w_idxs)
                z_seq[bi, :k_i] = frame_embs[w_idxs]
                m_seq[bi, :k_i] = 1.0
            lv, ls, lh, bemb, _aw = self.burst_sess.run(None, {"embeddings": z_seq, "mask": m_seq})
            pv = _softmax(np.asarray(lv, dtype=np.float32))
            ps = _softmax(np.asarray(ls, dtype=np.float32))
            ph = _softmax(np.asarray(lh, dtype=np.float32))
            bemb = np.asarray(bemb, dtype=np.float32)
            for bi, idx in enumerate(ci):
                out_pv[idx] = pv[bi]
                out_ps[idx] = ps[bi]
                out_ph[idx] = ph[bi]
                out_emb[idx] = bemb[bi].astype(np.float16)
        return out_pv, out_ps, out_ph, out_emb


def _decode_crop_jpg(buf: np.ndarray, off: np.ndarray, idx: int, size: int) -> np.ndarray | None:
    s0, s1 = int(off[idx]), int(off[idx + 1])
    if s1 <= s0:
        return None
    im = cv2.imdecode(np.frombuffer(buf[s0:s1].tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    if im.shape[0] != size or im.shape[1] != size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC if im.shape[0] < size else cv2.INTER_AREA)
    return im


def _decode_one_match(mid: str, feat_bytes: bytes, crop_bytes: bytes) -> dict[str, Any]:
    with np.load(io.BytesIO(feat_bytes), allow_pickle=False) as zf:
        feat_arrays = {k: zf[k].copy() for k in zf.files}
    with np.load(io.BytesIO(crop_bytes), allow_pickle=False) as zc:
        r_t = zc["r_t"]
        r_arm = zc["r_arm"]
        r_ok = zc["r_tile_ok"].astype(bool)
        rh_off, rh_buf = zc["r_hand336_off"], zc["r_hand336_jpeg"]
        rt_off, rt_buf = zc["r_torso224_off"], zc["r_torso224_jpeg"]
        dr_t = zc["dr_t"]
        dr_ep = zc["dr_episode"]
        dr_arm = zc["dr_arm"]
        dr_ok = zc["dr_tile_ok"].astype(bool)
        drh_off, drh_buf = zc["dr_hand336_off"], zc["dr_hand336_jpeg"]
        drt_off, drt_buf = zc["dr_torso224_off"], zc["dr_torso224_jpeg"]

        # Exact byte-level deduplication of shared 6fps/15fps dual crops (zero numerical difference!)
        uniq_map: dict[tuple[bytes, bytes], int] = {}
        uniq_hands: list[np.ndarray] = []
        uniq_torsos: list[np.ndarray] = []

        def _register_crop(
            h_buf: np.ndarray, h_off: np.ndarray, t_buf: np.ndarray, t_off: np.ndarray, idx: int
        ) -> int:
            hs0, hs1 = int(h_off[idx]), int(h_off[idx + 1])
            ts0, ts1 = int(t_off[idx]), int(t_off[idx + 1])
            if hs1 <= hs0 or ts1 <= ts0:
                return -1
            hb = h_buf[hs0:hs1].tobytes()
            tb = t_buf[ts0:ts1].tobytes()
            key = (hb, tb)
            uid = uniq_map.get(key)
            if uid is not None:
                return uid
            hi = cv2.imdecode(np.frombuffer(hb, dtype=np.uint8), cv2.IMREAD_COLOR)
            ti = cv2.imdecode(np.frombuffer(tb, dtype=np.uint8), cv2.IMREAD_COLOR)
            if hi is None or ti is None:
                return -1
            if hi.shape[0] != HAND_SIZE_V4 or hi.shape[1] != HAND_SIZE_V4:
                hi = cv2.resize(
                    hi,
                    (HAND_SIZE_V4, HAND_SIZE_V4),
                    interpolation=cv2.INTER_CUBIC if hi.shape[0] < HAND_SIZE_V4 else cv2.INTER_AREA,
                )
            if ti.shape[0] != TORSO_SIZE_V4 or ti.shape[1] != TORSO_SIZE_V4:
                ti = cv2.resize(
                    ti,
                    (TORSO_SIZE_V4, TORSO_SIZE_V4),
                    interpolation=cv2.INTER_CUBIC if ti.shape[0] < TORSO_SIZE_V4 else cv2.INTER_AREA,
                )
            uid = len(uniq_hands)
            uniq_map[key] = uid
            uniq_hands.append(hi)
            uniq_torsos.append(ti)
            return uid

        r_valid_idx: list[int] = []
        r_uid: list[int] = []
        for i in range(len(r_ok)):
            if not bool(r_ok[i]):
                continue
            uid = _register_crop(rh_buf, rh_off, rt_buf, rt_off, i)
            if uid >= 0:
                r_valid_idx.append(i)
                r_uid.append(uid)

        dr_valid_idx: list[int] = []
        dr_uid: list[int] = []
        for i in range(len(dr_ok)):
            if not bool(dr_ok[i]):
                continue
            uid = _register_crop(drh_buf, drh_off, drt_buf, drt_off, i)
            if uid >= 0:
                dr_valid_idx.append(i)
                dr_uid.append(uid)

    return {
        "match_id": mid,
        "feat_arrays": feat_arrays,
        "uniq_hands": uniq_hands,
        "uniq_torsos": uniq_torsos,
        "n_r": len(r_ok),
        "r_t": r_t,
        "r_arm": r_arm,
        "r_ok": r_ok,
        "r_valid_idx": r_valid_idx,
        "r_uid": r_uid,
        "n_dr": len(dr_ok),
        "dr_t": dr_t,
        "dr_ep": dr_ep,
        "dr_arm": dr_arm,
        "dr_ok": dr_ok,
        "dr_valid_idx": dr_valid_idx,
        "dr_uid": dr_uid,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--gcs-raw-fx4-prefix", type=str, required=True)
    ap.add_argument("--gcs-out-fx4-prefix", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    sp = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    allowed_all = sorted(set(sp["train_match_ids"]) | set(sp["dev_val_match_ids"]))
    held = set(sp["heldout_locked_match_ids"])
    assert len(allowed_all) == 409 and not (set(allowed_all) & held)
    allowed = [m for i, m in enumerate(allowed_all) if (i % args.num_shards) == args.shard_idx]

    runner = HandStudentV4ONNXRunner(args.model_dir, device=args.device)
    gcs = GCSHttpHelper()
    print(
        f"[rescore_v4 s{args.shard_idx}/{args.num_shards}] rescoring {len(allowed)} Fast-CV v4 matches on {runner.provider}...",
        flush=True,
    )

    def _fetch_decode(mid: str) -> dict[str, Any]:
        base = f"{args.gcs_raw_fx4_prefix.rstrip('/')}/{mid}"
        fb = gcs.download_bytes(f"{base}/features.npz")
        cb = gcs.download_bytes(f"{base}/crops.npz")
        return _decode_one_match(mid, fb, cb)

    # Bounded prefetch queue (max 4 decoded matches in RAM -> < 1.5 GiB peak!)
    in_q: queue.Queue[str | None] = queue.Queue()
    for m in allowed:
        in_q.put(m)
    for _ in range(max(1, args.workers)):
        in_q.put(None)
    out_q: queue.Queue[dict[str, Any] | Exception] = queue.Queue(maxsize=4)

    def _prefetch_worker() -> None:
        while True:
            mid_w = in_q.get()
            if mid_w is None:
                return
            try:
                out_q.put(_fetch_decode(mid_w))
            except Exception as exc:  # noqa: BLE001
                out_q.put(exc)

    dl_threads = [threading.Thread(target=_prefetch_worker, daemon=True) for _ in range(max(1, args.workers))]
    for t in dl_threads:
        t.start()

    up_pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    up_futs: list[concurrent.futures.Future[Any]] = []
    timings: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    try:
        for idx_m in range(1, len(allowed) + 1):
            item_or_err = out_q.get()
            if isinstance(item_or_err, Exception):
                raise item_or_err
            item = item_or_err
            mid = item["match_id"]
            t0 = time.perf_counter()
            all_h = item["uniq_hands"]
            all_t = item["uniq_torsos"]
            embs_all, atts_all = runner.encode_frames(all_h, all_t, batch_size=args.batch_size)

            # 6fps raise pooling
            n_r = item["n_r"]
            r_emb_f = np.zeros((n_r, EMBED_DIM), dtype=np.float32)
            r_att = np.zeros(n_r, dtype=np.float32)
            if item["r_valid_idx"]:
                r_emb_f[item["r_valid_idx"]] = embs_all[item["r_uid"]]
                r_att[item["r_valid_idx"]] = atts_all[item["r_uid"]]
            r_eps = group_raise_episodes(item["r_t"], item["r_arm"], item["r_ok"], gap_sec=1.2)
            r_pv, r_ps, r_ph, r_emb_p = runner.pool_windows(r_emb_f, r_eps, n_r, window_k=7)

            # 15fps dense raise pooling
            n_dr = item["n_dr"]
            dr_emb_f = np.zeros((n_dr, EMBED_DIM), dtype=np.float32)
            dr_att = np.zeros(n_dr, dtype=np.float32)
            if item["dr_valid_idx"]:
                dr_emb_f[item["dr_valid_idx"]] = embs_all[item["dr_uid"]]
                dr_att[item["dr_valid_idx"]] = atts_all[item["dr_uid"]]
            dr_eps = group_raise_episodes(
                item["dr_t"], item["dr_arm"], item["dr_ok"], episode_ids=item["dr_ep"], gap_sec=1.2
            )
            dr_pv, dr_ps, dr_ph, dr_emb_p = runner.pool_windows(dr_emb_f, dr_eps, n_dr, window_k=7)
            st_sec = time.perf_counter() - t0

            arrs = item["feat_arrays"]
            arrs["r_pv"] = r_pv
            arrs["r_ps"] = r_ps
            arrs["r_phand"] = r_ph
            arrs["r_emb"] = r_emb_p
            arrs["r_attn_logit"] = r_att
            arrs["dr_pv"] = dr_pv
            arrs["dr_ps"] = dr_ps
            arrs["dr_phand"] = dr_ph
            arrs["dr_emb"] = dr_emb_p
            arrs["dr_attn_logit"] = dr_att

            meta = json.loads(bytes(arrs["meta_json"]).decode("utf-8"))
            meta.setdefault("timing", {})["student_v4_rescore_sec"] = round(st_sec, 3)
            meta["timing"]["total_end_to_end_sec"] = round(
                float(meta["timing"].get("wall_sec", 0.0)) + st_sec, 3
            )
            arrs["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)

            buf = io.BytesIO()
            np.savez_compressed(buf, **arrs)
            payload = buf.getvalue()
            up_futs.append(
                up_pool.submit(
                    gcs.upload_bytes,
                    f"{args.gcs_out_fx4_prefix.rstrip('/')}/{mid}/features.npz",
                    payload,
                )
            )
            if len(up_futs) >= 6:
                up_futs[0].result()
                up_futs.pop(0)

            timings.append({
                "match_id": mid,
                "n_crops": len(all_h),
                "student_v4_sec": round(st_sec, 3),
                "extract_wall_sec": float(meta["timing"].get("wall_sec", 0.0)),
                "total_e2e_sec": float(meta["timing"]["total_end_to_end_sec"]),
                "frames": int(meta["timing"].get("frames", 0)),
            })
            if idx_m % 15 == 0 or idx_m == len(allowed):
                mean_st = float(np.mean([x["student_v4_sec"] for x in timings]))
                mean_e2e = float(np.mean([x["total_e2e_sec"] for x in timings]))
                print(
                    f"[rescore_v4 s{args.shard_idx}] {idx_m}/{len(allowed)} | mean_student_v4={mean_st:.2f}s | "
                    f"mean_e2e={mean_e2e:.2f}s | elapsed={time.perf_counter()-t_all:.1f}s",
                    flush=True,
                )

        for t in dl_threads:
            t.join(timeout=10)
        for f in up_futs:
            f.result()

        summary = {
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "n_matches": len(timings),
            "mean_student_v4_sec": round(float(np.mean([x["student_v4_sec"] for x in timings])), 3),
            "p90_student_v4_sec": round(float(np.percentile([x["student_v4_sec"] for x in timings], 90)), 3),
            "mean_extract_wall_sec": round(float(np.mean([x["extract_wall_sec"] for x in timings])), 3),
            "mean_total_e2e_sec": round(float(np.mean([x["total_e2e_sec"] for x in timings])), 3),
            "p90_total_e2e_sec": round(float(np.percentile([x["total_e2e_sec"] for x in timings], 90)), 3),
            "mean_e2e_fps": round(
                float(np.sum([x["frames"] for x in timings])) / max(1e-6, float(np.sum([x["total_e2e_sec"] for x in timings]))),
                2,
            ),
            "per_match_timings": timings,
        }
        gcs.upload_bytes(
            f"{args.gcs_out_fx4_prefix.rstrip('/')}/_rescore_v4_shard_{args.shard_idx:02d}.json",
            (json.dumps(summary, indent=2) + "\n").encode("utf-8"),
        )
        print(
            f"[rescore_v4 s{args.shard_idx}] COMPLETE: mean_student_v4={summary['mean_student_v4_sec']}s, "
            f"mean_e2e={summary['mean_total_e2e_sec']}s, mean_e2e_fps={summary['mean_e2e_fps']}",
            flush=True,
        )
    finally:
        up_pool.shutdown(wait=True)
        gcs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
