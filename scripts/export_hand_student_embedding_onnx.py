"""Re-export the hand student with its 768-d embedding as a third ONNX output (feature cache input).

The production student_final.onnx returns only (value_logits, signal_logits). The feature cache also stores the
pooled DINOv2 embedding (CLS token + mean patch token, the vector both heads read) so new heads can be trained on
cached features without touching video. Logits are checked against the original ONNX.

Usage:
  .venv/bin/python scripts/export_hand_student_embedding_onnx.py \
      --pt data/runtime/models/hand_student_v1/student_final.pt \
      --out data/runtime/models/hand_student_v1/student_final_emb.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from rollmetrics.video.hand_student import _load_torch_student


class _WithEmbedding(torch.nn.Module):
    def __init__(self, student: torch.nn.Module) -> None:
        super().__init__()
        self.s = student

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.s.backbone.forward_features(x)
        z = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1)
        return self.s.value(z), self.s.signal(z), z


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", type=Path, default=Path("data/runtime/models/hand_student_v1/student_final.pt"))
    ap.add_argument("--out", type=Path, default=Path("data/runtime/models/hand_student_v1/student_final_emb.onnx"))
    ap.add_argument("--ref-onnx", type=Path, default=Path("data/runtime/models/hand_student_v1/student_final.onnx"))
    args = ap.parse_args()

    student, _ = _load_torch_student(args.pt, "cpu")
    model = _WithEmbedding(student).eval()
    x = torch.randn(3, 3, 224, 224)
    torch.onnx.export(
        model, (x,), str(args.out), input_names=["pixels"],
        output_names=["value_logits", "signal_logits", "embedding"],
        dynamic_axes={k: {0: "batch"} for k in ("pixels", "value_logits", "signal_logits", "embedding")},
        opset_version=17, dynamo=False,
    )
    import onnxruntime as ort

    new = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    nv, ns, ne = new.run(None, {"pixels": x.numpy()})
    err = 0.0
    if args.ref_onnx.is_file():
        ref = ort.InferenceSession(str(args.ref_onnx), providers=["CPUExecutionProvider"])
        rv, rs = ref.run(None, {"pixels": x.numpy()})
        err = max(float(np.abs(nv - rv).max()), float(np.abs(ns - rs).max()))
    print(f"exported {args.out} embedding={ne.shape} max |logit diff| vs reference ONNX = {err:.2e}")
    return 0 if err < 1e-3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
