# h3-lora-rebase

Offline converter for MiniMax-H3 AdaLN LoRA factors: dense `[r,2688]` ↔ curve-pruned `[r,8]`.
Output loads in stock ComfyUI `LoraLoaderModelOnly` — no custom node, no runtime cost.

## Speed

**A 781 MB LoRA converts in 3–6 s** end-to-end on a 16-core/32-thread desktop
(source `I:`, output `H:`, CPU default). Measured repeatedly: CLI 3.2–6.0 s,
one-shot script 3.1–5.6 s. `--inspect` reads headers only — effectively instant.

It is disk-bound: the AdaLN math is ~70 MFLOP. Peak RAM is one tensor plus a 4 MB
buffer. Put source and output on different physical disks to avoid contention.
Extra CPU threads do not help (1/2/4/8/16/32 benchmarked; 32 was slowest), so
BLAS is pinned to 1.

## Install

```bash
pip install -e .
```

Requires Python ≥3.10, `torch`, `safetensors`.

Development checks (from the repo root):

```bash
python -m ruff check .
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

## Usage

Inspect first (header only, no tensor reads):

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
Without a matching basis, `--grid-dir` fits each grid and picks the lowest residual
(rejects >5e-3). Explicit `--basis` / `--grid` take precedence.

Math:

```
A_curve = A_dense @ V              # [r,2688] -> [r,8]
diff_b  = (alpha/r) * B @ (A_dense @ c)
```

`B` unchanged; `c` goes to ComfyUI's additive `.diff_b` since the curve table has no
constant input column. Reverse direction folds `alpha/r` into dense `A`.

Options: `--direction auto|dense-to-curve|curve-to-dense`, `--mode factors|deltas`,
`--device cpu|cuda` (default cpu), `--io-order source|key`, `--verify-full`,
`--rename OLD=NEW`, `--key-style diffusers-to-comfy`.

Supported AdaLN keys: `lora_A/B`, `lora_A/B.default`, `lora_down/up`, `.diff` / `.delta`
full patches. DoRA magnitude, `.set_weight`, `.diff_param`, and flattened keys are refused.
Alpha priority: per-tensor `.alpha` → metadata → `adapter_config.json`; missing = 1.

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

## Limits

- Only AdaLN branches change; backbone tensors are copied byte for byte.
- Not bit-exact: least-squares basis gives ~1e-4 relative reconstruction error.
- Re-deriving a fresh SVD basis breaks already-converted LoRAs.
- Prefix rewriting does not restructure fused QKV or SwiGLU ordering.
- Block-pruned variants (FastH3 Trim etc.) have different layer indices.

## License

Apache-2.0.
