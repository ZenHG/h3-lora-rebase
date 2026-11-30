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

`PYTHONPATH=src` lets the tests run without installing the package. Never pipe a
gate into `tail` or `head`: the pipe swallows the exit code and a red gate reads as
green.

`tests/test_hygiene.py` is part of that suite. It fails if a tracked file or a recent
commit message contains a credential or a local machine path, and prints the
location only — never the matched value. Once pushed, such a value cannot be
withdrawn, so the check is "keep it out" rather than "clean it up".

## Tests

Tests are synthetic: they build a small table and grid in a temp directory, so no
checkpoint or GPU is needed. If you add support for a new key layout, add a test
that names the real key shape — prefix-rewrite bugs hide behind simplified keys.

## Scope

Keep the tool to AdaLN layout conversion. Key renaming that does not change the
math is already handled by ComfyUI itself; restructuring fused QKV or SwiGLU
would change rank and is deliberately out of scope.

## Publishing

The order is fixed: gates green → push → tag → CI green on the tag → GitHub
Release → upload. A red CI means no Release and no upload.

- **PyPI versions are immutable.** A bad `0.1.0` cannot be replaced, only yanked
  and followed by `0.1.1`. Build from a `git archive` of the tagged commit, never
  from a dirty tree — `SOURCES.txt` records whatever was in the tree at build time.
- **Upload over Trusted Publishing (OIDC), not a stored token,** so there is no API
  key to leak or rotate.
- **If this ever ships as a ComfyUI node,** the Comfy Registry flags packages that
  touch the environment or spawn processes. Keep `src/` free of `os.environ`,
  `subprocess`, `eval`/`exec` and `shell=True`.

