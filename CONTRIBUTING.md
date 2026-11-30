# Contributing

Issues and pull requests are welcome.

## Setup

```bash
pip install -e ".[dev]"
```

## Checks

Both must pass before a PR:

```bash
python -m ruff check .
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

`PYTHONPATH=src` lets the tests run without installing the package.

## Tests

Tests are synthetic: they build a small table and grid in a temp directory, so no
checkpoint or GPU is needed. If you add support for a new key layout, add a test
that names the real key shape — prefix-rewrite bugs hide behind simplified keys.

## Scope

Keep the tool to AdaLN layout conversion. Key renaming that does not change the
math is already handled by ComfyUI itself; restructuring fused QKV or SwiGLU
would change rank and is deliberately out of scope.
