# THIRD-PARTY NOTICES

Algorithm attribution only. No third-party code is vendored.

- **Affine least-squares AdaLN curve projection** — follows the public
  `adaln_curve_affine_lstsq_pinv1025_with_diff_b` scheme published in the
  Wesley1234/T8 curveproj1025 conversion manifest.
- **Reverse-direction folding** — derived here by inverting the forward
  projection (`A @ pinv(V)`, scale folded into dense `A`, negative `.diff_b`
  bias). No third-party code is involved in this direction.
- **PyTorch** (`pytorch/pytorch`) — BSD-3-Clause.
- **NumPy** (`numpy/numpy`) — BSD-3-Clause.
- **safetensors** (`huggingface/safetensors`) — Apache-2.0.

No model weights or LoRA files are redistributed.
