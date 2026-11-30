"""Guard against credentials and local machine paths leaking into the repository.

A published repository cannot forget something it has already pushed: rotating the
value is the only remedy. So the check is "keep it out", and it runs in CI.
Reports the location only, never the matched text.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".md", ".py", ".toml", ".txt", ".yml", ".yaml"}
MESSAGE_WINDOW = 50

PATTERNS = (
    ("secret", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("secret", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}")),
    ("drive path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:" + r"[\\/]")),
    ("home path", re.compile(r"/Users/[A-Za-z]|/home/[a-z]")),
)


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(("git", *args), cwd=ROOT, capture_output=True, text=True)


def scan(text: str) -> list[str]:
    return [label for label, pattern in PATTERNS if pattern.search(text)]


class HygieneTest(unittest.TestCase):
    def setUp(self) -> None:
        if git("rev-parse", "--is-inside-work-tree").returncode:
            self.skipTest("not a git checkout")

    def test_tracked_files_are_clean(self) -> None:
        files = git("ls-files").stdout.splitlines()
        self.assertTrue(files, "no tracked files")
        hits = []
        for rel in files:
            path = ROOT / rel
            if path.suffix.lower() not in TEXT_SUFFIXES or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            hits += [f"{rel}: {label}" for label in scan(text)]
        self.assertEqual(hits, [], "credential or local path in a tracked file")

    def test_recent_commit_messages_are_clean(self) -> None:
        log = git("log", f"-n{MESSAGE_WINDOW}", "--format=%h%x00%B%x01").stdout
        hits = []
        for record in log.split("\x01"):
            sha, _, body = record.partition("\x00")
            if body.strip():
                hits += [f"commit {sha.strip()}: {label}" for label in scan(body)]
        self.assertEqual(hits, [], "credential or local path in a commit message")
