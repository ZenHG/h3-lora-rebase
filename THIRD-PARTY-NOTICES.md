# THIRD-PARTY NOTICES

Algorithm attribution only. No third-party code is vendored.

- **Affine least-squares AdaLN curve projection** — follows the public
  `adaln_curve_affine_lstsq_pinv1025_with_diff_b` scheme published in the
  Wesley1234/T8 curveproj1025 conversion manifest.
- **AdaLN port formulation** (`.diff` + `.diff_b` on weight and bias, both
  directions) — the same formulation appears independently in PlagueKind's
  *H3 AdaLN LoRA Fix* / sandpies HTC (MIT). No code is copied or vendored:
  this tool reads safetensors headers and rewrites files offline, while those
  are runtime ComfyUI nodes. They share the mathematics, not the code.
- **Reverse direction** — `A_dense = A_curve @ pinv(V)`, folding `alpha/r` into
  dense `A` and writing `-B @ (A @ c)` as `.diff_b`; the algebraic inverse of
  the least-squares scheme above.
- **PyTorch** (`pytorch/pytorch`) — BSD-3-Clause.
- **NumPy** (`numpy/numpy`) — BSD-3-Clause.
- **safetensors** (`huggingface/safetensors`) — Apache-2.0.

No model weights or LoRA files are redistributed.
