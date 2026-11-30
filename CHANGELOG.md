# Changelog

## 0.1.0

First release.

- Convert AdaLN LoRA factors between dense `[r,2688]` and curve-pruned `[r,8]`,
  in both directions, from factor pairs or full `.diff` / `.delta` patches.
- `--inspect` reports header-only verdicts for ComfyUI, PEFT, LyCORIS and delta
  layouts, plus the checkpoint's table family.
- Refuse rather than guess: DoRA magnitude, `.set_weight`, `.diff_param`,
  flattened ai-toolkit keys and a plain `.linear.bias` are rejected with a message.
- Atomic write through a `.part` file; `--output` can never overwrite `--input`
  or `--model`.
- Basis chosen by `table_hash`, so FL2VA and Ref2VA LoRAs cannot be silently mixed.
- Declare `numpy` as a runtime dependency; tensor writes go through
  `Tensor.numpy()` and torch does not pull it in.
