"""Port MiniMax-H3 AdaLN LoRA factors between dense and curve-pruned layouts."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open

DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}
TORCH_DTYPE = {
    "F64": torch.float64, "F32": torch.float32,
    "F16": torch.float16, "BF16": torch.bfloat16,
}
A_SUFFIXES = (
    ".adaln_proj.linear.lora_A.weight",
    ".adaln_proj.linear.lora_A.default.weight",
    ".adaln_proj.linear.lora_down.weight",
    ".adaln_proj.linear.lora_down.default.weight",
)
B_SUFFIXES = (
    ".adaln_proj.linear.lora_B.weight",
    ".adaln_proj.linear.lora_B.default.weight",
    ".adaln_proj.linear.lora_up.weight",
    ".adaln_proj.linear.lora_up.default.weight",
)
BIAS_SUFFIX = ".adaln_proj.linear.diff_b"
DIFF_SUFFIX = ".adaln_proj.linear.diff"
DIFF_SUFFIXES = (DIFF_SUFFIX, ".adaln_proj.linear.delta")
BIAS_SUFFIXES = (
    BIAS_SUFFIX,
    ".adaln_proj.linear.diff_bias",
    ".adaln_proj.linear.folded_bias",
)
ALPHA_SUFFIX = ".adaln_proj.linear.alpha"
ALPHA_SUFFIXES = (ALPHA_SUFFIX,)
UNSUPPORTED_MARKERS = (
    ".adaln_proj.linear.lora_magnitude_vector",
    ".adaln_proj.linear.magnitude",
    ".adaln_proj.linear.mag",
    ".adaln_proj.linear.dora_scale",
    ".adaln_proj.linear.set_weight",
    ".adaln_proj.linear.set_param",
    ".adaln_proj.linear.diff_param",
)
FLATTENED_ADALN = (
    "_adaln_proj_linear_lora_a.weight",
    "_adaln_proj_linear_lora_b.weight",
    "_adaln_proj_linear_lora_down.weight",
    "_adaln_proj_linear_lora_up.weight",
)
KNOWN_TABLE_HASHES = {
    "f62840c0e5dc6b95": "fl2va",
    "a6464d75e885d1d8": "ref2va",
    "30786537a7f55dd9": "ref2va-bf16-roundtrip",
    "2a12d5f2cd1f0877": "h3-image",
}
MAX_RESIDUAL = 5e-3
MAX_HEADER_BYTES = 100 << 20


def table_family(digest: str) -> str:
    return KNOWN_TABLE_HASHES.get(digest, "unknown")


def diff_suffix(key: str) -> str | None:
    return next((s for s in DIFF_SUFFIXES if key.endswith(s)), None)


def bias_suffixes_for(prefix: str, header: dict) -> list[str]:
    return [prefix + s for s in BIAS_SUFFIXES if prefix + s in header]


def alpha_key_for(prefix: str, header: dict) -> str | None:
    return next((prefix + s for s in ALPHA_SUFFIXES if prefix + s in header), None)


def read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ValueError(f"not a safetensors file: {path}")
        size = struct.unpack("<Q", raw)[0]
        if not 0 < size <= MAX_HEADER_BYTES:
            raise ValueError(f"not a safetensors file: {path} (header size {size})")
        payload = fh.read(size)
    if len(payload) != size:
        raise ValueError(f"truncated safetensors header: {path}")
    try:
        header = json.loads(payload)
    except ValueError as exc:
        raise ValueError(f"corrupt safetensors header: {path}") from exc
    return header, 8 + size


def read_tensor_at(path: Path, info: dict, data_start: int) -> torch.Tensor:
    dtype = info["dtype"]
    if dtype not in TORCH_DTYPE:
        raise ValueError(f"cannot read {dtype} tensors ({path.name}); "
                         "convert the file to BF16/F32 first")
    numel = 1
    for dim in info["shape"]:
        numel *= dim
    with path.open("rb") as fh:
        fh.seek(data_start + info["data_offsets"][0])
        buf = fh.read(numel * DTYPE_BYTES[dtype])
    return torch.frombuffer(bytearray(buf), dtype=TORCH_DTYPE[dtype]) \
        .reshape(info["shape"]).clone()


def apply_renames(header: dict, renames: tuple[tuple[str, str], ...]
                  ) -> tuple[dict, dict[str, str]]:
    renamed: dict[str, str] = {}
    for key in header:
        new = key
        for old, replacement in renames:
            if old in new:
                new = new.replace(old, replacement, 1)
        if new in renamed:
            raise ValueError(f"rename collision: {new}")
        renamed[new] = key
    return ({new: header[original] for new, original in renamed.items()}, renamed)


def reject_unsupported(header: dict) -> None:
    hit = next((k for k in header if any(m in k for m in UNSUPPORTED_MARKERS)), None)
    if hit is not None:
        raise ValueError(f"unsupported AdaLN key {hit}: DoRA (dora_scale / magnitude), "
                         "set_weight and diff_param cannot be rebased")
    flat = next((k for k in header if any(k.endswith(m) for m in FLATTENED_ADALN)), None)
    if flat is not None:
        raise ValueError(f"unsupported flattened key {flat}: rewrite keys to "
                         "*.adaln_proj.linear.* first")
    bare = next((k for k in header if k.endswith(".adaln_proj.linear.bias")), None)
    if bare is not None:
        raise ValueError(f"plain bias {bare} is not a folded patch; refusing to guess")


def write_tensor(fh, t: torch.Tensor) -> None:
    t = t.contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.uint16)
    elif not t.is_floating_point():
        t = t.view(torch.uint8)
    fh.write(memoryview(t.numpy()))


def tensor_hash(t: torch.Tensor) -> str:
    t = t.detach().float().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(t.shape)).encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def find_table(model: Path) -> tuple[str, dict, int, dict]:
    header, start = read_header(model)
    key = next((k for k in header if k.endswith("adaln_t_table")), None)
    if key is None:
        raise ValueError(f"no adaln_t_table in {model.name}")
    if len(header[key]["shape"]) != 2:
        raise ValueError(f"adaln_t_table must be 2-D, got {header[key]['shape']}")
    return key, header[key], start, header


def model_table_hash(model: Path) -> str:
    key, info, start, _header = find_table(model)
    return tensor_hash(read_tensor_at(model, info, start))


def solve_basis(table: torch.Tensor, grid: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, float]:
    x = torch.cat([torch.ones(table.shape[0], 1), table], dim=1)
    sol = torch.linalg.lstsq(x, grid.float()).solution
    residual = (x @ sol - grid.float()).norm() / grid.float().norm()
    return sol[0].contiguous(), sol[1:].T.contiguous(), float(residual)


def _load_basis_file(basis: Path, expected_hash: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    with safe_open(basis, framework="pt") as fh:
        meta = dict(fh.metadata() or {})
        c = fh.get_tensor("c").float()
        v = fh.get_tensor("V").float()
    if meta.get("table_hash") != expected_hash:
        raise ValueError(f"basis hash mismatch: {meta.get('table_hash')} != {expected_hash}")
    return c, v, meta


def _load_grid_file(grid: Path, table: torch.Tensor, expected_hash: str
                    ) -> tuple[torch.Tensor, torch.Tensor, dict, float]:
    with safe_open(grid, framework="pt") as fh:
        key = "silu_t_emb_grid" if "silu_t_emb_grid" in fh.keys() else sorted(fh.keys())[0]
        g = fh.get_tensor(key).float()
    if g.shape[0] != table.shape[0] and g.shape[1] == table.shape[0]:
        g = g.T.contiguous()
    if g.shape[0] != table.shape[0]:
        raise ValueError(f"grid rows {g.shape[0]} != table rows {table.shape[0]}: {grid.name}")
    c, v, residual = solve_basis(table, g)
    return c, v, {"table_hash": expected_hash, "source": grid.name}, residual


def resolve_basis(basis: Path | None, grid: Path | None,
                  basis_dir: Path | None, grid_dir: Path | None,
                  table: torch.Tensor, expected_hash: str
                  ) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if basis is not None:
        return _load_basis_file(basis, expected_hash)
    if basis_dir is not None:
        for path in sorted(basis_dir.glob("*.safetensors")):
            with safe_open(path, framework="pt") as fh:
                meta = dict(fh.metadata() or {})
            if meta.get("table_hash") == expected_hash:
                return _load_basis_file(path, expected_hash)
    if grid is not None:
        c, v, meta, residual = _load_grid_file(grid, table, expected_hash)
        if residual >= MAX_RESIDUAL:
            raise ValueError(f"{grid.name} fits table with residual {residual:.3g} "
                             f">= {MAX_RESIDUAL:g}; wrong partition?")
        meta["residual"] = repr(residual)
        return c, v, meta
    if grid_dir is not None:
        best = None
        for path in sorted(grid_dir.glob("*.safetensors")):
            try:
                c, v, _meta, residual = _load_grid_file(path, table, expected_hash)
            except Exception:
                continue
            if best is None or residual < best[0]:
                best = (residual, path, c, v)
        if best is not None and best[0] < MAX_RESIDUAL:
            return best[2], best[3], {
                "table_hash": expected_hash, "source": best[1].name,
                "residual": repr(best[0]),
            }
        raise ValueError(f"no grid in {grid_dir} fits table within {MAX_RESIDUAL:g}"
                         + (f" (best {best[0]:.3g})" if best else ""))
    raise ValueError("provide --basis, --grid, --basis-dir or --grid-dir")


def a_suffix(key: str) -> str:
    for suffix in A_SUFFIXES:
        if key.endswith(suffix):
            return suffix
    raise ValueError(f"not an AdaLN A key: {key}")


def b_key_for(a_key: str, header: dict) -> str:
    suffix = a_suffix(a_key)
    key = a_key[: -len(suffix)] + B_SUFFIXES[A_SUFFIXES.index(suffix)]
    if key not in header:
        raise ValueError(f"missing paired B key for {a_key}")
    return key


def discover_a_keys(header: dict) -> list[str]:
    return sorted(k for k in header if any(k.endswith(s) for s in A_SUFFIXES))


def module_prefix(a_key: str) -> str:
    return a_key[: -len(a_suffix(a_key))]


def pieces_for_key(key: str, info: dict, src_header: dict,
                   a_keys: set[str], diff_keys: set[str], direction: str, mode: str,
                   dense_width: int, curve_width: int) -> list[tuple[str, list[int], str]]:
    if key in diff_keys:
        prefix = key[: -len(diff_suffix(key))]
        out = info["shape"][0]
        return [(prefix + DIFF_SUFFIX, [out, curve_width], "F32"),
                (prefix + BIAS_SUFFIX, [out], "F32")]
    if key not in a_keys:
        return [(key, list(info["shape"]), info["dtype"])]
    prefix = module_prefix(key)
    b_key = b_key_for(key, src_header)
    rank = info["shape"][0]
    out = src_header[b_key]["shape"][0]
    width = src_header[b_key]["dtype"]
    if direction == "curve-to-dense":
        return [(key, [rank, dense_width], info["dtype"]),
                (b_key, src_header[b_key]["shape"], width),
                (prefix + BIAS_SUFFIX, [out], "F32"),
                (prefix + ALPHA_SUFFIX, [], "F32")]
    if direction == "dense-to-curve":
        if mode == "deltas":
            return [(prefix + DIFF_SUFFIX, [out, curve_width], "F32"),
                    (prefix + BIAS_SUFFIX, [out], "F32")]
        return [(key, [rank, curve_width], info["dtype"]),
                (b_key, src_header[b_key]["shape"], width),
                (prefix + BIAS_SUFFIX, [out], "F32")]
    raise ValueError(f"unknown direction: {direction}")


def build_output_header(src_header: dict, keys: list[str], a_keys: set[str],
                        diff_keys: set[str], direction: str, mode: str,
                        dense_width: int, curve_width: int) -> dict:
    out: dict[str, dict] = {}
    offset = 0
    for key in keys:
        for name, shape, dtype in pieces_for_key(
            key, src_header[key], src_header, a_keys, diff_keys, direction, mode,
            dense_width, curve_width,
        ):
            if name in out:
                raise ValueError(f"duplicate output tensor: {name}")
            numel = 1
            for dim in shape:
                numel *= dim
            size = numel * DTYPE_BYTES[dtype]
            out[name] = {"dtype": dtype, "shape": shape,
                         "data_offsets": [offset, offset + size]}
            offset += size
    return out


def write_pieces(key: str, fsrc: safe_open, src_header: dict,
                 a_keys: set[str], diff_keys: set[str], direction: str, mode: str,
                 c: torch.Tensor, v: torch.Tensor, pinv_v: torch.Tensor,
                 device: torch.device, orig_for_new: dict[str, str]
                 ) -> Iterator[tuple[str, torch.Tensor]]:
    def get(name: str) -> torch.Tensor:
        return fsrc.get_tensor(orig_for_new[name])

    if key in diff_keys:
        prefix = key[: -len(diff_suffix(key))]
        delta = get(key).float().to(device)
        if delta.shape[1] != v.shape[0]:
            raise ValueError(f"{key} width {delta.shape[1]} != basis width {v.shape[0]}")
        yield prefix + DIFF_SUFFIX, (delta @ v).float().cpu()
        yield prefix + BIAS_SUFFIX, (delta @ c).float().cpu()
        return
    if key not in a_keys:
        yield key, get(key)
        return

    prefix = module_prefix(key)
    b_key = b_key_for(key, src_header)
    a = get(key).float().to(device)
    b = get(b_key).float().to(device)
    rank = a.shape[0]
    if a.shape[1] != (v.shape[1] if direction == "curve-to-dense" else v.shape[0]):
        raise ValueError(f"{key} width {a.shape[1]} does not fit basis {tuple(v.shape)}")
    if b.shape[1] != rank:
        raise ValueError(f"rank mismatch: {key} r={rank}, {b_key} r={b.shape[1]}")
    scale = 1.0
    alpha_key = alpha_key_for(prefix, src_header)
    if alpha_key is not None:
        scale = float(get(alpha_key).reshape(()).item()) / rank

    if direction == "dense-to-curve":
        projected = a @ v
        bias = (b @ (a @ c)).mul_(scale).float().cpu()
        if mode == "deltas":
            yield prefix + DIFF_SUFFIX, b.matmul(projected).mul_(scale).float().cpu()
        else:
            yield key, projected.to(TORCH_DTYPE[src_header[key]["dtype"]]).cpu()
            yield b_key, get(b_key)
        yield prefix + BIAS_SUFFIX, bias
    else:
        dense_a = (a @ pinv_v).mul_(scale)
        bias = (b @ (dense_a @ c)).neg_().float().cpu()
        yield key, dense_a.to(TORCH_DTYPE[src_header[key]["dtype"]]).cpu()
        yield b_key, get(b_key)
        yield prefix + BIAS_SUFFIX, bias
        # Scale is folded into A, so pin alpha == rank instead of relying on a
        # loader default (ComfyUI assumes 1.0, kohya assumes rank).
        yield prefix + ALPHA_SUFFIX, torch.tensor(float(rank), dtype=torch.float32)


def verify_output(path: Path, expected: int, full: bool = False) -> None:
    header, start = read_header(path)
    keys = [k for k in header if k != "__metadata__"]
    if len(keys) != expected:
        raise ValueError(f"verify: expected {expected} tensors, got {len(keys)}")
    offset = 0
    for key in sorted(keys, key=lambda k: header[k]["data_offsets"][0]):
        begin, end = header[key]["data_offsets"]
        if begin != offset:
            raise ValueError(f"verify: non-contiguous offsets at {key}")
        offset = end
    if path.stat().st_size != start + offset:
        raise ValueError(f"verify: file size {path.stat().st_size} != {start + offset}")
    if full:
        with safe_open(path, framework="pt") as fh:
            for key in keys:
                fh.get_tensor(key)


def _strip_known_prefix(prefix: str) -> str:
    """Drop wrapper prefixes so LoRA and checkpoint keys compare by module."""
    changed = True
    while changed:
        changed = False
        for head in ("base_model.model.", "model.", "diffusion_model.", "transformer."):
            if prefix.startswith(head):
                prefix = prefix[len(head):]
                changed = True
    return prefix.replace("transformer_blocks.", "blocks.")


def _same_path(a: Path, b: Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def rebase(src: Path, out: Path, model: Path, basis: Path | None, grid: Path | None,
           direction: str, mode: str, device: torch.device,
           basis_dir: Path | None = None, grid_dir: Path | None = None,
           renames: tuple[tuple[str, str], ...] = (), io_order: str = "source",
           verify_full: bool = False) -> dict:
    if mode not in ("factors", "deltas"):
        raise ValueError(f"unknown mode: {mode}")
    for other, label in ((src, "--input"), (model, "--model")):
        if _same_path(out, other):
            raise ValueError(f"--output must not overwrite {label}")

    _key, table_info, table_start, model_header = find_table(model)
    table = read_tensor_at(model, table_info, table_start).float()
    table_digest = tensor_hash(table)

    src_header, _start = read_header(src)
    src_meta = dict(src_header.pop("__metadata__", None) or {})
    src_header, orig_for_new = apply_renames(src_header, renames)
    reject_unsupported(src_header)
    a_keys = discover_a_keys(src_header)
    diff_keys = {k for k in src_header if diff_suffix(k)}
    widths = {src_header[k]["shape"][-1] for k in set(a_keys) | diff_keys}
    has_tensor_alpha = bool(a_keys) and all(
        alpha_key_for(module_prefix(k), src_header) for k in a_keys)
    meta_alpha = next((src_meta[k] for k in ("alpha", "lora_alpha", "training_alpha")
                       if k in src_meta), None)
    if len(widths) > 1:
        raise ValueError(f"inconsistent AdaLN widths {sorted(widths)}; "
                         "refusing partial conversion")

    if direction == "auto":
        if not widths:
            raise ValueError("no AdaLN factors or deltas found; nothing to rebase")
        width = widths.pop()
        has_bias = any(k.endswith(BIAS_SUFFIXES) for k in src_header)
        if width == table.shape[1]:
            if not has_bias:
                raise ValueError("AdaLN already at curve width without diff_b; "
                                 "trained for pruned checkpoint, nothing to rebase")
            direction = "curve-to-dense"
        else:
            direction = "dense-to-curve"
    if direction not in ("dense-to-curve", "curve-to-dense"):
        raise ValueError(f"unknown direction: {direction}")
    if direction == "curve-to-dense" and diff_keys:
        raise ValueError("input is a full delta patch, already pruned-compatible; "
                         "deltas carry no factors to split back into dense A/B")

    c, v, basis_meta = resolve_basis(basis, grid, basis_dir, grid_dir, table, table_digest)
    if v.shape[1] != table.shape[1] or c.shape[0] != v.shape[0]:
        raise ValueError(f"basis c{tuple(c.shape)}/V{tuple(v.shape)} does not fit "
                         f"table {tuple(table.shape)}")
    c, v = c.to(device), v.to(device)
    pinv_v = torch.linalg.pinv(v) if direction == "curve-to-dense" else v

    a_set = set(a_keys)
    modules = {_strip_known_prefix(module_prefix(k)) for k in a_keys}
    modules |= {_strip_known_prefix(k[: -len(diff_suffix(k))]) for k in diff_keys}
    weight_suffix = ".adaln_proj.linear.weight"
    model_weight = {_strip_known_prefix(k[: -len(weight_suffix)])
                    for k in model_header if k.endswith(weight_suffix)}
    model_bias = {_strip_known_prefix(k[: -len(".adaln_proj.linear.bias")])
                  for k in model_header if k.endswith(".adaln_proj.linear.bias")}
    # Judge only when the checkpoint exposes modules we can line up with the
    # LoRA: an unresolvable key style must be skipped, not blocked.
    matched = bool(modules) and bool(modules & (model_weight | model_bias))
    if matched:
        absent = sorted(modules - model_weight - model_bias)
        if absent:
            raise ValueError(f"{model.name} has no {absent[0]}.adaln_proj.linear "
                             f"({len(absent)} of {len(modules)} AdaLN modules missing); "
                             "wrong partition, layer range or key style?")
        unbalanced = sorted(modules - model_bias)
        if unbalanced:
            raise ValueError(f"{model.name} has {len(unbalanced)} AdaLN module(s) without a "
                             f"bias (e.g. {unbalanced[0]}.adaln_proj.linear); ComfyUI "
                             "would drop diff_b silently")
    skip = set()
    for key in a_keys:
        prefix = module_prefix(key)
        skip.add(b_key_for(key, src_header))
        skip.update(bias_suffixes_for(prefix, src_header))
        skip.add(prefix + DIFF_SUFFIX)
        if direction != "dense-to-curve" or mode == "deltas":
            skip.update(prefix + s for s in ALPHA_SUFFIXES)
    for key in diff_keys:
        skip.update(bias_suffixes_for(key[: -len(diff_suffix(key))], src_header))
    keys = [k for k in sorted(src_header) if k not in skip]
    if io_order == "source":
        keys.sort(key=lambda k: src_header[k]["data_offsets"][0])
    elif io_order != "key":
        raise ValueError(f"unknown io_order: {io_order}")

    out_header = build_output_header(
        src_header, keys, a_set, diff_keys, direction, mode, v.shape[0], v.shape[1]
    )
    emits_deltas = direction == "dense-to-curve" and (bool(diff_keys) or mode == "deltas")
    src_meta.update({
        "conversion": "h3_lora_rebase_v1",
        "algorithm": "adaln_affine_lstsq_with_diff_b",
        "direction": direction,
        "output_mode": "deltas" if emits_deltas else "factors",
        "table_hash": table_digest,
        "basis_residual": basis_meta.get("residual", "unknown"),
        "basis_source": Path(str(basis_meta.get("source", basis or grid or "unknown"))).name,
        "projected_adaln_count": str(len(a_keys)),
        "source_file": src.name,
    })
    out_header["__metadata__"] = src_meta
    header_json = json.dumps(out_header, separators=(",", ":"), ensure_ascii=False).encode()
    header_json += b" " * ((8 - len(header_json) % 8) % 8)

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")
    try:
        with safe_open(src, framework="pt") as fsrc, partial.open("wb", buffering=4 << 20) as fh:
            fh.write(struct.pack("<Q", len(header_json)))
            fh.write(header_json)
            for key in keys:
                for _name, tensor in write_pieces(key, fsrc, src_header, a_set, diff_keys,
                                                  direction, mode, c, v, pinv_v, device,
                                                  orig_for_new):
                    write_tensor(fh, tensor)
        verify_output(partial, len(out_header) - 1, full=verify_full)
        os.replace(partial, out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return {"table_hash": table_digest, "table_family": table_family(table_digest),
            "adaln": len(a_keys), "deltas": len(diff_keys), "direction": direction,
            "tensors": len(out_header) - 1, "residual": basis_meta.get("residual"),
            "alpha_ignored": bool(meta_alpha) and not has_tensor_alpha,
            "adaln_unmatched": bool(modules) and not matched}
