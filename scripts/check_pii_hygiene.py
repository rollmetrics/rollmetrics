#!/usr/bin/env python3
"""Generic PII, local-path, and secret hygiene gate for RollMetrics (pre-commit + CI).

No personal names, emails, or project IDs are stored in this file. Custom private
terms are loaded from `ROLLMETRICS_OWNER_EMAIL`, `ROLLMETRICS_PII_TERMS`, or
`~/.config/rollmetrics/pii_terms.txt`.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_FILES = {
    ".github/workflows/ci.yml",
    "scripts/check_pii_hygiene.py",
    "scripts/export_public_oss_repo.sh",
}

SKIP_EXTS = (".sqlite", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".mov", ".npz", ".pt")

BLOCKED_BASENAMES = (
    re.compile(r"^\.env$"),
    re.compile(r"^cookies\.txt$"),
    re.compile(r"^token\.json$"),
    re.compile(r"^credentials\.json$"),
    re.compile(r"^client_secret_.*\.json$"),
    re.compile(r"^cta_curriculum\.jsonl$"),
)

GENERIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("oauth-client-id", re.compile(r"\b\d{10,}-[a-z0-9]{10,}\.apps\.googleusercontent\.com\b", re.I)),
    ("google-api-key", re.compile(r"AIza[0-9A-Za-z_-]{30,}")),
    ("google-oauth-secret", re.compile(r"GOCSPX-[0-9A-Za-z_-]{20,}")),
    ("github-token", re.compile(r"\bgh[po]_[A-Za-z0-9]{20,}\b")),
    ("private-key-header", re.compile(r"BEGIN (RSA|EC|OPENSSH|PRIVATE) KEY")),
    ("local-home-path", re.compile(r"/(?:Users|home)/(?!test/)[A-Za-z0-9._-]+/")),
    (
        "consumer-email",
        re.compile(r"\b(?!outsider@gmail\.com\b)[A-Za-z0-9._%+-]+@(?:gmail|yahoo|hotmail|icloud)\.com\b", re.I),
    ),
]

DEFAULT_TERMS_FILE = Path.home() / ".config" / "rollmetrics" / "pii_terms.txt"


def _load_private_terms() -> list[tuple[str, re.Pattern[str]]]:
    raw_terms: list[str] = []

    owner_email = os.environ.get("ROLLMETRICS_OWNER_EMAIL", "").strip()
    if owner_email:
        raw_terms.append(owner_email)

    env_terms = os.environ.get("ROLLMETRICS_PII_TERMS", "").strip()
    if env_terms:
        raw_terms.extend(part.strip() for part in re.split(r"[,\n]+", env_terms) if part.strip())

    terms_file = Path(os.environ.get("ROLLMETRICS_PII_TERMS_FILE", str(DEFAULT_TERMS_FILE)))
    if terms_file.is_file():
        for line in terms_file.read_text(encoding="utf-8").splitlines():
            cleaned = line.split("#", 1)[0].strip()
            if cleaned:
                raw_terms.append(cleaned)

    compiled: list[tuple[str, re.Pattern[str]]] = []
    seen: set[str] = set()
    for term in raw_terms:
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        escaped = re.escape(term)
        if term.isalnum():
            rx = re.compile(rf"\b{escaped}\b", re.I)
        else:
            rx = re.compile(escaped, re.I)
        compiled.append(("private-term", rx))
    return compiled


def _git_files(staged: bool) -> list[str]:
    if staged:
        cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"]
    else:
        cmd = ["git", "ls-files"]
    return [p for p in subprocess.check_output(cmd, text=True).splitlines() if p]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check tracked or staged files for PII and secrets.")
    parser.add_argument("--staged", action="store_true", help="Scan only git-staged files.")
    args = parser.parse_args(argv)

    patterns = _load_private_terms() + GENERIC_PATTERNS
    hits: list[str] = []

    for rel in _git_files(staged=args.staged):
        name = Path(rel).name
        if any(rx.match(name) for rx in BLOCKED_BASENAMES):
            hits.append(f"blocked-filename: {rel}")
            continue
        if rel in SKIP_FILES or rel.endswith(SKIP_EXTS):
            continue
        path = Path(rel)
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        for label, rx in patterns:
            if rx.search(text):
                hits.append(f"{label}: {rel}")

    if hits:
        print("PII/secret hygiene gate FAILED:\n" + "\n".join(hits), file=sys.stderr)
        return 1
    print("PII/secret hygiene gate PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
