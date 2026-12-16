"""Secret hygiene check: ensure zero hardcoded tokens, API keys, or proxy URLs anywhere in repo."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_SECRET_PATTERNS = [
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI / Anthropic style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub PAT", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b")),
    ("Hardcoded ngrok / trycloudflare tunnel", re.compile(r"https?://[a-z0-9.-]+\.(?:ngrok-free\.app|ngrok\.io|trycloudflare\.com)")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]

SCANNED_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".jsonl", ".ipynb", ".md", ".toml"}


def test_no_hardcoded_secrets_or_tunnel_urls():
    violations: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SCANNED_SUFFIXES:
            continue
        if any(part in {".git", ".venv", "__pycache__", ".pytest_cache", "runs"} for part in path.parts):
            continue
        if path.name == "test_secret_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in FORBIDDEN_SECRET_PATTERNS:
            if pattern.search(text):
                violations.append(f"{path.relative_to(REPO_ROOT)}: matched {label}")
    assert violations == [], f"Secret hygiene violations found: {violations}"
