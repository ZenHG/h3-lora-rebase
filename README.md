# h3-lora-rebase

Offline converter for MiniMax-H3 (Hailuo 3) AdaLN LoRA factors: dense `[r,2688]` ↔
curve-pruned `[r,8]`. Output loads in stock ComfyUI `LoraLoaderModelOnly` — no
custom node, no runtime cost.

## Why this exists

Pruned H3 checkpoints replace the time embedder with `adaln_t_table [1025,8]`, so
AdaLN takes an 8-wide input instead of 2688. ComfyUI loads those checkpoints
(`comfy/model.py` and `comfy/controlnet.py` already handle the pruning), but its
LoRA loader has no rebase step: a dense LoRA's AdaLN patches match by name, fail
on shape, and get dropped with `WARNING SHAPE MISMATCH ... WEIGHT NOT MERGED`.
This tool rewrites the file offline so stock ComfyUI applies every patch.

## Not the only option

Runtime nodes for curve LoRAs exist (T8mars, Spark-H3, SwarmUI-H3Attn, sandpies
HTC). They intercept AdaLN while loading and stay in the graph. This tool rewrites
the file offline instead: no runtime, no custom node, no per-workflow switch.
Choose a node if you want to toggle at runtime; choose this if you want finished
files that work in a stock install.

## Speed

**A 781 MB LoRA converts in 3–6 s** end-to-end on a 16-core/32-thread desktop
with source and output on separate physical disks (CPU default). Measured
repeatedly: CLI 3.2–6.0 s, one-shot script 3.1–5.6 s. `--inspect` reads headers
only — effectively instant.

It is disk-bound: the AdaLN math is ~70 MFLOP. Peak RAM is one tensor plus a 4 MB
buffer. Put source and output on different physical disks to avoid contention.
Extra CPU threads do not help (1/2/4/8/16/32 benchmarked; 32 was slowest), so
BLAS is pinned to 1.

## Install

```bash
pip install h3-lora-rebase       # once published on PyPI
pip install -e ".[dev]"          # from a clone, adds ruff
```

Requires Python ≥3.10, `torch`, `safetensors`. On a machine without a GPU, install
torch from the CPU index first — the default Linux wheel drags in ~2.5 GB of CUDA:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

Development checks (from the repo root):

```bash
python -m ruff check .
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

## Usage

Inspect first. This reads headers plus the checkpoint's `adaln_t_table` only — no
LoRA tensors, no output written:

```bash
h3-lora-rebase --input my_lora.safetensors --model pruned.safetensors --inspect
h3-lora-rebase --input /path/to/loras --model pruned.safetensors --inspect
```

Verdicts: `rebase-needed` (convert), `already-curve` / `native-curve` / `no-adaln` (no action), `mixed-width` / `unsupported` (refused).

Convert:

```bash
h3-lora-rebase \
  --input dense.safetensors \
  --output curve.safetensors \
  --model pruned_checkpoint.safetensors \
  --basis-dir /path/to/basis
```

`--basis-dir` picks the basis whose `table_hash` matches the target checkpoint.
Falling back to `--grid-dir` fits each grid and keeps the lowest residual,
rejecting anything above 5e-3. Resolution order is `--basis` → `--basis-dir` →
`--grid` → `--grid-dir`.

Math:

```
A_curve = A_dense @ V              # [r,2688] -> [r,8]
diff_b  = (alpha/r) * B @ (A_dense @ c)
```

`B` is copied unchanged; `c` goes to ComfyUI's additive `.diff_b` because the
curve table has no constant input column. Reverse direction folds `alpha/r` into
dense `A` and appends `-B @ (A@c)`.

Options: `--direction auto|dense-to-curve|curve-to-dense`, `--mode factors|deltas`
(deltas output is dense-to-curve only), `--device cpu|cuda` (default cpu),
`--io-order source|key`, `--verify-full`, `--rename OLD=NEW`,
`--key-style diffusers-to-comfy`.

Supported AdaLN keys: `lora_A/B`, `lora_A/B.default`, `lora_down/up`, `.diff` /
`.delta` full patches. DoRA magnitude, `.set_weight`, `.diff_param`, flattened
keys and a plain `.linear.bias` are refused rather than guessed at.

**Alpha** is read only from `<module>.alpha` tensors — the same rule ComfyUI
applies. `metadata.alpha` and `adapter_config.json` are deliberately ignored so the
output behaves exactly like the input did in ComfyUI; a metadata-only alpha is
reported as `alpha_ignored` in the JSON report. Missing alpha means scale 1.0.

## Hard gate: table families

Basis is selected by `metadata.table_hash`, never by filename or `source` metadata
(the `source` field names the grid provider, not the checkpoint family).

| table_hash | family |
|---|---|
| `f62840c0e5dc6b95` | FL2VA |
| `a6464d75e885d1d8` | Ref2VA |
| `30786537a7f55dd9` | Ref2VA (BF16 roundtrip) |
| `2a12d5f2cd1f0877` | H3-Image |

FL2VA and Ref2VA are different DiT partitions with identical module names; a LoRA
trained for one can silently mismatch the other. Self-basis residual `4.3e-4/5.9e-4`
vs cross-partition `4.5e-2`. `--inspect` gives a filename-based hint only — verify
the LoRA's source yourself. Hybrid checkpoints carry one base-trunk table; hybrid
PDD LoRAs needing per-block tables are not supported.

Checkpoint headers use bare module paths (`blocks.N...`) while LoRA keys use
`diffusion_model.blocks.N...`; the tool normalises both. Detecting a curve base
means `adaln_t_table` is present and the AdaLN weight's second dimension is 8 —
the `minimax_h3: adaln_basis` metadata tag only exists on some checkpoints.

## Limits

- Only AdaLN branches change; backbone tensors are copied byte for byte.
- Not bit-exact: least-squares basis gives ~1e-4 relative reconstruction error.
- A round trip is not the identity. Curve factors live in an 8-dim subspace, so
  dense → curve → dense keeps the pruned-side effect but re-derives `A` rather
  than restoring it.
- `diff_b` is an additive patch on the module bias. A checkpoint whose
  `adaln_proj.linear` has no bias drops it silently, so conversion refuses rather
  than write a patch the loader would discard.
- Works on bf16, fp8_scaled, int8_convrot and w4a8 bases: AdaLN projections stay
  unquantized (F16/BF16) in every quantized H3 checkpoint tested, so the delta
  lands on plain parameters. If a future base packs `adaln_proj`, the bias delta
  would be dropped silently — verify one sample before trusting a new quantization.
- Re-deriving a fresh SVD basis breaks already-converted LoRAs.
- Prefix rewriting does not restructure fused QKV or SwiGLU ordering.
- Block-pruned variants (FastH3 Trim etc.) have different layer indices.

## License

Apache-2.0. Not affiliated with MiniMax or Comfy Org. Converted LoRAs remain
subject to the MiniMax-H3 Community License that covers the model itself.
