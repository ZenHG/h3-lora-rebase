"""Command line entry point for h3-lora-rebase."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .detect import inspect as inspect_lora
from .detect import partition_hint
from .rebase import find_table, model_table_hash, read_header, rebase, table_family


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="h3-lora-rebase",
        description="Port MiniMax-H3 AdaLN LoRA factors between dense and curve-pruned layouts.",
    )
    ap.add_argument("--input", required=True, type=Path, help="source LoRA safetensors")
    ap.add_argument("--output", type=Path, help="destination safetensors")
    ap.add_argument("--model", type=Path,
                    help="pruned checkpoint supplying adaln_t_table")
    ap.add_argument("--basis", type=Path,
                    help="safetensors with c/V and table_hash metadata")
    ap.add_argument("--basis-dir", type=Path,
                    help="directory of basis files; exact table_hash wins")
    ap.add_argument("--grid", type=Path,
                    help="silu_t_emb_grid safetensors; derives c/V when --basis absent")
    ap.add_argument("--grid-dir", type=Path,
                    help="directory of grid files; best-fit residual wins")
    ap.add_argument("--direction", choices=("auto", "dense-to-curve", "curve-to-dense"),
                    default="auto")
    ap.add_argument("--mode", choices=("factors", "deltas"), default="factors",
                    help="output LoRA factors or full F32 deltas (dense-to-curve only)")
    ap.add_argument("--device", default="cpu",
                    help="cpu (default) or cuda; the AdaLN products are tiny, "
                         "GPU rarely helps and may contend with a running ComfyUI")
    ap.add_argument("--io-order", choices=("source", "key"), default="source",
                    help="read tensors in source file order (sequential IO) or key order")
    ap.add_argument("--verify-full", action="store_true",
                    help="read back every output tensor (default checks header + size only)")
    ap.add_argument("--rename", action="append", default=[], metavar="OLD=NEW",
                    help="rewrite key prefix; repeatable, applied in order")
    ap.add_argument("--key-style", choices=("auto", "diffusers-to-comfy"), default="auto",
                    help="preset prefix rewrites for non-ComfyUI key styles")
    ap.add_argument("--inspect", action="store_true",
                    help="header-only report; no tensors read, no output written")
    args = ap.parse_args()

    curve_width = 8
    model_family = "unknown"
    if args.model is not None:
        _key, info, _start, _header = find_table(args.model)
        curve_width = info["shape"][1]
        model_family = table_family(model_table_hash(args.model))
    if args.inspect:
        if args.input.is_dir():
            targets = sorted(args.input.rglob("*.safetensors"))
        else:
            targets = [args.input]
        for path in targets:
            try:
                report = inspect_lora(path, curve_width).as_dict()
            except (OSError, ValueError) as exc:
                raise SystemExit(f"error: {exc}") from None
            report["model_table_family"] = model_family
            print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return

    if args.output is None or args.model is None:
        ap.error("--output and --model are required unless --inspect is set")
    src_keys = [k for k in read_header(args.input)[0] if k != "__metadata__"]
    model_keys = [k for k in read_header(args.model)[0] if k != "__metadata__"]
    src_part = partition_hint(args.input, src_keys)
    model_part = partition_hint(args.model, model_keys)
    if (src_part != "unknown" and model_part != "unknown" and src_part != model_part):
        print(f"WARNING: LoRA hints {src_part}, model hints {model_part}; "
              "FL2VA/Ref2VA share module names and can silently mismatch", flush=True)
    renames: list[tuple[str, str]] = []
    if args.key_style == "diffusers-to-comfy":
        print("WARNING: prefix rewrite alone does not convert fused QKV or SwiGLU "
              "module layouts; check backbone keys after conversion", flush=True)
        renames.extend((("transformer_blocks.", "blocks."),
                        ("transformer.", "diffusion_model."),
                        ("base_model.model.", "")))
    for item in args.rename:
        if "=" not in item:
            ap.error(f"--rename expects OLD=NEW, got {item!r}")
        old, new = item.split("=", 1)
        renames.append((old, new))
    try:
        report = rebase(args.input, args.output, args.model, args.basis, args.grid,
                        args.direction, args.mode, torch_device(args.device),
                        args.basis_dir, args.grid_dir, tuple(renames),
                        args.io_order, args.verify_full)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    if report.pop("alpha_ignored", False):
        print("WARNING: alpha in metadata is ignored (ComfyUI applies scale 1.0); "
              "this file has no per-module .alpha tensor", file=sys.stderr)
    if report.pop("adaln_unmatched", False):
        print("WARNING: no AdaLN module in the LoRA lines up with the checkpoint, so "
              "nothing would be applied; check --model or --rename", file=sys.stderr)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


def torch_device(name: str):
    import torch
    torch.set_num_threads(1)  # IO-bound; torch's default pool would starve ComfyUI
    try:
        device = torch.device(name)
    except (RuntimeError, ValueError):
        raise SystemExit(f"bad --device {name!r}; use cpu or cuda") from None
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable; use --device cpu")
    return device


if __name__ == "__main__":
    main()
