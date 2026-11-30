"""Header-only inspection of MiniMax-H3 LoRA layouts."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from .rebase import read_header

# (A suffix, B suffix, alpha suffix or None, layout name)
FACTOR_LAYOUTS: tuple[tuple[str, str, str | None, str], ...] = (
    (".adaln_proj.linear.lora_A.weight", ".adaln_proj.linear.lora_B.weight",
     ".adaln_proj.linear.alpha", "lora"),
    (".adaln_proj.linear.lora_A.default.weight", ".adaln_proj.linear.lora_B.default.weight",
     ".adaln_proj.linear.alpha.default", "peft"),
    (".adaln_proj.linear.lora_down.weight", ".adaln_proj.linear.lora_up.weight",
     ".adaln_proj.linear.alpha", "lycoris"),
    (".adaln_proj.linear.lora_down.default.weight", ".adaln_proj.linear.lora_up.default.weight",
     ".adaln_proj.linear.alpha.default", "peft-lycoris"),
)

BIAS_SUFFIXES = (
    ".adaln_proj.linear.diff_b",
    ".adaln_proj.linear.diff_bias",
    ".adaln_proj.linear.folded_bias",
    ".adaln_proj.linear.bias",
)
DIFF_SUFFIXES = (".adaln_proj.linear.diff", ".adaln_proj.linear.delta")
UNSUPPORTED_MARKERS = (
    ".adaln_proj.linear.lora_magnitude_vector",
    ".adaln_proj.linear.magnitude",
    ".adaln_proj.linear.mag",
    ".adaln_proj.linear.dora_scale",
    ".adaln_proj.linear.set_weight",
    ".adaln_proj.linear.set_param",
    ".adaln_proj.linear.diff_param",
)
CURVE_FACTOR_LAYOUTS = (
    (".adaln_proj.linear.curve_A.weight", ".adaln_proj.linear.curve_B.weight", "lms-curve"),
)
FLATTENED_ADALN = (
    "_adaln_proj_linear_lora_a.weight",
    "_adaln_proj_linear_lora_b.weight",
    "_adaln_proj_linear_lora_down.weight",
    "_adaln_proj_linear_lora_up.weight",
)


@dataclass
class Inspection:
    path: str
    tensors: int
    layout: str = "none"
    key_style: str = "comfy"
    partition_hint: str = "unknown"
    adaln_count: int = 0
    factor_widths: list[int] = field(default_factory=list)
    delta_widths: list[int] = field(default_factory=list)
    bias_count: int = 0
    alpha_count: int = 0
    verdict: str = "no-adaln"
    reason: str = ""
    unsupported: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def partition_hint(path: Path, keys: list[str]) -> str:
    name = path.name.lower()
    if any("transformer_ref." in k for k in keys[:200]):
        return "ref2va"
    if "hybrid" in name:
        return "hybrid"
    if any(x in name for x in ("ref2v", "ref2va", "i2va", "fl2va_i2v")):
        return "ref2va"
    if "fl2v" in name or "dasiwa" in name:
        return "fl2va"
    return "unknown"


def key_style(keys: list[str]) -> str:
    joined = " ".join(keys[:200])
    if "base_model.model." in joined:
        return "peft"
    if joined.startswith("transformer.") or " transformer." in joined:
        return "diffusers"
    if "transformer_blocks." in joined:
        return "diffusers"
    if "diffusion_model." in joined:
        return "comfy"
    return "unknown"


def inspect(path: Path, curve_width: int = 8) -> Inspection:
    header, _ = read_header(path)
    keys = [k for k in header if k != "__metadata__"]
    rep = Inspection(path=str(path), tensors=len(keys), key_style=key_style(keys),
                     partition_hint=partition_hint(path, keys))

    found: list[tuple[str, str, str | None, str]] = []
    for a_suffix, b_suffix, alpha_suffix, name in FACTOR_LAYOUTS:
        a_keys = [k for k in keys if k.endswith(a_suffix)]
        if not a_keys:
            continue
        missing = [k[: -len(a_suffix)] + b_suffix for k in a_keys
                   if k[: -len(a_suffix)] + b_suffix not in header]
        if missing:
            rep.unsupported.append(f"missing B factors: {missing[0]}")
            continue
        found.append((a_suffix, b_suffix, alpha_suffix, name))
        rep.layout = name if len(found) == 1 else "mixed"
        rep.adaln_count += len(a_keys)
        rep.factor_widths.extend(header[k]["shape"][-1] for k in a_keys)
        if alpha_suffix:
            rep.alpha_count += sum(k.endswith(alpha_suffix) for k in keys)

    for a_suffix, _b_suffix, name in CURVE_FACTOR_LAYOUTS:
        a_keys = [k for k in keys if k.endswith(a_suffix)]
        if not a_keys:
            continue
        rep.layout = name
        rep.adaln_count += len(a_keys)
        rep.factor_widths.extend(header[k]["shape"][-1] for k in a_keys)

    diff_keys = [k for k in keys if any(k.endswith(s) for s in DIFF_SUFFIXES)]
    if diff_keys:
        rep.layout = rep.layout if rep.layout != "none" else "delta"
        rep.delta_widths.extend(header[k]["shape"][-1] for k in diff_keys)

    rep.bias_count = sum(any(k.endswith(s) for s in BIAS_SUFFIXES) for k in keys)
    rep.unsupported.extend(
        k for k in keys if any(s in k for s in UNSUPPORTED_MARKERS)
    )
    flattened = [k for k in keys if any(k.endswith(s) for s in FLATTENED_ADALN)]
    if flattened:
        rep.unsupported.append(f"flattened ai-toolkit keys e.g. {flattened[0]}")

    rep.factor_widths = sorted(set(rep.factor_widths))
    rep.delta_widths = sorted(set(rep.delta_widths))
    widths = sorted(set(rep.factor_widths + rep.delta_widths))
    if rep.unsupported:
        rep.verdict = "unsupported"
        rep.reason = "DoRA magnitude or incomplete factor pair; refusing to guess"
    elif not widths:
        rep.verdict = "no-adaln"
        rep.reason = "no AdaLN factors or deltas found; nothing to rebase"
    elif len(widths) != 1:
        rep.verdict = "mixed-width"
        rep.reason = f"inconsistent AdaLN widths {widths}; refusing partial conversion"
    elif widths[0] == curve_width:
        rep.verdict = "already-curve" if rep.bias_count else "native-curve"
        rep.reason = ("curve width with diff_b; already rebased" if rep.bias_count
                      else "curve width, no diff_b; trained for pruned checkpoint")
    else:
        if rep.bias_count:
            rep.verdict = "unsupported"
            rep.reason = "non-curve width with diff_b present; inconsistent file"
        else:
            rep.verdict = "rebase-needed"
            rep.reason = f"AdaLN width {widths[0]} -> curve {curve_width}"
    return rep
