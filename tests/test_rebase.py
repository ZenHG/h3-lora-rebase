"""Synthetic round-trip tests. No large checkpoints, no GPU required."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from h3_lora_rebase.detect import inspect as inspect_lora
from h3_lora_rebase.rebase import model_table_hash, rebase, solve_basis

ROWS = 1025
DENSE = 16
CURVE = 4
RANK = 2
OUT = 8
PREFIX = "diffusion_model.blocks.0.adaln_proj.linear"
A_KEY = f"{PREFIX}.lora_A.weight"
B_KEY = f"{PREFIX}.lora_B.weight"
DOWN_KEY = f"{PREFIX}.lora_down.weight"
UP_KEY = f"{PREFIX}.lora_up.weight"
ALPHA_KEY = f"{PREFIX}.alpha"
BIAS_KEY = f"{PREFIX}.diff_b"


class RebaseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        torch.manual_seed(7)
        self.table = torch.randn(ROWS, CURVE, dtype=torch.float32)
        c0 = torch.randn(DENSE, dtype=torch.float32)
        v0 = torch.randn(DENSE, CURVE, dtype=torch.float32)
        self.grid = c0 + self.table @ v0.T
        self.c, self.v, self.residual = solve_basis(self.table, self.grid)
        self.assertLess(self.residual, 1e-4)
        self.a = torch.randn(RANK, DENSE, dtype=torch.float32)
        self.b = torch.randn(OUT, RANK, dtype=torch.float32)
        self.alpha = torch.tensor(2.0)
        self.model = self.root / "pruned.safetensors"
        self.basis = self.root / "basis.safetensors"
        self.lora = self.root / "dense.safetensors"
        save_file({"adaln_t_table": self.table}, self.model)
        digest = model_table_hash(self.model)
        save_file({"c": self.c, "V": self.v}, self.basis,
                  metadata={"table_hash": digest, "residual": repr(self.residual)})
        save_file({A_KEY: self.a, B_KEY: self.b, ALPHA_KEY: self.alpha}, self.lora)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, name: str, direction: str = "dense-to-curve", mode: str = "factors") -> Path:
        out = self.root / name
        rebase(self.lora, out, self.model, self.basis, None, direction, mode, torch.device("cpu"))
        return out

    def test_forward_shapes_and_metadata(self) -> None:
        out = self._run("curve.safetensors")
        st = load_file(out)
        self.assertEqual(tuple(st[A_KEY].shape), (RANK, CURVE))
        self.assertEqual(tuple(st[B_KEY].shape), (OUT, RANK))
        self.assertEqual(tuple(st[BIAS_KEY].shape), (OUT,))
        with safe_open(out, framework="pt") as fh:
            meta = dict(fh.metadata() or {})
        self.assertEqual(meta["conversion"], "h3_lora_rebase_v1")

    def test_delta_equivalence(self) -> None:
        out = self._run("curve.safetensors")
        st = load_file(out)
        scale = float(self.alpha.item()) / RANK
        expected = scale * (self.grid @ self.a.T @ self.b.T)
        actual = scale * (self.table @ st[A_KEY].float().T @ st[B_KEY].float().T)
        actual = actual + st[BIAS_KEY].float()
        rel = (expected - actual).norm() / expected.norm()
        self.assertLess(float(rel), 1e-4)

    def test_reverse_roundtrip(self) -> None:
        curve = self._run("curve.safetensors")
        self.lora = curve
        back = self._run("back.safetensors", "curve-to-dense")
        st = load_file(back)
        scale = float(self.alpha.item()) / RANK
        # Reverse targets pruned-side effect: dense grid minus the basis offset.
        expected = scale * ((self.grid - self.c) @ self.a.T @ self.b.T)
        actual = self.grid @ st[A_KEY].float().T @ st[B_KEY].float().T + st[BIAS_KEY].float()
        rel = (expected - actual).norm() / expected.norm()
        self.assertLess(float(rel), 1e-4)

    def test_deltas_mode(self) -> None:
        out = self._run("deltas.safetensors", mode="deltas")
        st = load_file(out)
        self.assertIn(f"{PREFIX}.diff", st)
        self.assertNotIn(A_KEY, st)
        expected = (self.grid @ self.a.T @ self.b.T) * (float(self.alpha.item()) / RANK)
        actual = self.table @ st[f"{PREFIX}.diff"].float().T + st[BIAS_KEY].float()
        self.assertLess(float((expected - actual).norm() / expected.norm()), 1e-4)


    def test_lora_down_up_convention(self) -> None:
        save_file({DOWN_KEY: self.a, UP_KEY: self.b, ALPHA_KEY: self.alpha},
                  self.root / "lycoris.safetensors")
        self.lora = self.root / "lycoris.safetensors"
        out = self._run("lycoris_curve.safetensors")
        st = load_file(out)
        self.assertEqual(tuple(st[DOWN_KEY].shape), (RANK, CURVE))
        self.assertIn(UP_KEY, st)
        self.assertIn(BIAS_KEY, st)


    def test_inspect_verdicts(self) -> None:
        dense = inspect_lora(self.lora, CURVE)
        self.assertEqual(dense.verdict, "rebase-needed")
        self.assertEqual(dense.layout, "lora")
        curve = self._run("curve.safetensors")
        self.assertEqual(inspect_lora(curve, CURVE).verdict, "already-curve")
        native = self.root / "native.safetensors"
        save_file({A_KEY: torch.randn(RANK, CURVE), B_KEY: self.b}, native)
        self.assertEqual(inspect_lora(native, CURVE).verdict, "native-curve")
        empty = self.root / "empty.safetensors"
        save_file({"other.weight": self.a}, empty)
        self.assertEqual(inspect_lora(empty, CURVE).verdict, "no-adaln")
        dora = self.root / "dora.safetensors"
        save_file({A_KEY: self.a, B_KEY: self.b,
                   f"{PREFIX}.lora_magnitude_vector": torch.ones(OUT)}, dora)
        self.assertEqual(inspect_lora(dora, CURVE).verdict, "unsupported")

    def test_inspect_peft_and_lycoris_key_styles(self) -> None:
        peft = self.root / "peft.safetensors"
        save_file({
            f"base_model.model.{A_KEY[:-len('.weight')]}.default.weight": self.a,
            f"base_model.model.{B_KEY[:-len('.weight')]}.default.weight": self.b,
        }, peft)
        report = inspect_lora(peft, CURVE)
        self.assertEqual(report.layout, "peft")
        self.assertEqual(report.key_style, "peft")
        self.assertEqual(report.verdict, "rebase-needed")
        lycoris = self.root / "lycoris_inspect.safetensors"
        save_file({DOWN_KEY: self.a, UP_KEY: self.b}, lycoris)
        lreport = inspect_lora(lycoris, CURVE)
        self.assertEqual(lreport.layout, "lycoris")
        self.assertEqual(lreport.verdict, "rebase-needed")

    def test_auto_direction(self) -> None:
        forward = self.root / "auto_curve.safetensors"
        rebase(self.lora, forward, self.model, self.basis, None,
               "auto", "factors", torch.device("cpu"))
        st = load_file(forward)
        self.assertEqual(tuple(st[A_KEY].shape), (RANK, CURVE))
        back = self.root / "auto_back.safetensors"
        rebase(forward, back, self.model, self.basis, None,
               "auto", "factors", torch.device("cpu"))
        self.assertEqual(tuple(load_file(back)[A_KEY].shape), (RANK, DENSE))

    def test_basis_dir_and_grid_dir(self) -> None:
        basis_dir = self.root / "basis_dir"
        grid_dir = self.root / "grid_dir"
        basis_dir.mkdir()
        grid_dir.mkdir()
        (basis_dir / "basis.safetensors").write_bytes(self.basis.read_bytes())
        save_file({"silu_t_emb_grid": self.grid}, grid_dir / "grid.safetensors")
        out = self.root / "from_dir.safetensors"
        rebase(self.lora, out, self.model, None, None, "dense-to-curve", "factors",
               torch.device("cpu"), basis_dir, grid_dir)
        self.assertEqual(tuple(load_file(out)[A_KEY].shape), (RANK, CURVE))
        out2 = self.root / "from_grid.safetensors"
        rebase(self.lora, out2, self.model, None, None, "dense-to-curve", "factors",
               torch.device("cpu"), None, grid_dir)
        self.assertEqual(tuple(load_file(out2)[A_KEY].shape), (RANK, CURVE))

    def test_metadata_alpha(self) -> None:
        src = self.root / "meta_alpha.safetensors"
        save_file({A_KEY: self.a, B_KEY: self.b}, src,
                  metadata={"alpha": repr(float(self.alpha.item()))})
        out = self.root / "meta_alpha_curve.safetensors"
        rebase(src, out, self.model, self.basis, None, "dense-to-curve", "factors",
               torch.device("cpu"))
        bias = load_file(out)[BIAS_KEY].float()
        expected = (float(self.alpha.item()) / RANK) * (self.b @ (self.a @ self.c))
        self.assertLess(float((bias - expected).norm() / expected.norm()), 1e-5)

    def test_prefix_rename(self) -> None:
        src = self.root / "diffusers_style.safetensors"
        save_file({"transformer.blocks.0.adaln_proj.linear.lora_A.weight": self.a.clone(),
                   "transformer.blocks.0.adaln_proj.linear.lora_B.weight": self.b.clone(),
                   "transformer.blocks.0.attn.to_q.lora_A.weight": self.a.clone(),
                   "transformer.blocks.0.attn.to_q.lora_B.weight": self.b.clone()}, src)
        out = self.root / "renamed.safetensors"
        rebase(src, out, self.model, self.basis, None, "auto", "factors",
               torch.device("cpu"), None, None,
               (("transformer.", "diffusion_model."),))
        st = load_file(out)
        self.assertIn(A_KEY, st)
        self.assertIn("diffusion_model.blocks.0.attn.to_q.lora_A.weight", st)
        self.assertNotIn("transformer.blocks.0.adaln_proj.linear.lora_A.weight", st)

    def test_delta_input(self) -> None:
        delta = torch.randn(OUT, DENSE, dtype=torch.float32)
        src = self.root / "delta_input.safetensors"
        save_file({f"{PREFIX}.diff": delta}, src)
        out = self.root / "delta_curve.safetensors"
        rebase(src, out, self.model, self.basis, None,
               "auto", "factors", torch.device("cpu"))
        st = load_file(out)
        self.assertEqual(tuple(st[f"{PREFIX}.diff"].shape), (OUT, CURVE))
        rel = ((self.grid @ delta.T)
               - (self.table @ st[f"{PREFIX}.diff"].float().T + st[BIAS_KEY].float())).norm()
        rel /= (self.grid @ delta.T).norm()
        self.assertLess(float(rel), 1e-4)


if __name__ == "__main__":
    unittest.main()
