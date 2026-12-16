"""Versioned JSONL dataset loader with SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rageval.schemas import EvalCase


def compute_file_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dataset_hash(dataset_path: Path | str, expected_sha256: str | None = None) -> tuple[bool, str]:
    """Verify dataset SHA-256 against `expected_sha256` or sibling `<name>.sha256` file."""
    p = Path(dataset_path)
    actual = compute_file_sha256(p)
    target = expected_sha256
    if target is None:
        sidecar = p.with_suffix(".sha256")
        if sidecar.exists():
            target = sidecar.read_text(encoding="utf-8").strip().split()[0]
    if target is None:
        return True, actual
    return actual.lower() == target.strip().lower(), actual


def load_dataset(
    dataset_path: Path | str,
    *,
    expected_sha256: str | None = None,
    strict_hash: bool = True,
) -> tuple[list[EvalCase], str]:
    """Load frozen JSONL evaluation cases and verify SHA-256 integrity."""
    p = Path(dataset_path)
    ok, digest = verify_dataset_hash(p, expected_sha256=expected_sha256)
    if strict_hash and not ok:
        raise ValueError(
            f"SHA-256 mismatch for frozen dataset {p.name}: actual={digest}, expected={expected_sha256 or 'sidecar'}"
        )

    cases: list[EvalCase] = []
    with open(p, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {p}: {exc}") from exc
            cases.append(EvalCase.from_dict(obj))
    return cases, digest


def save_frozen_dataset(cases: list[EvalCase], output_path: Path | str) -> tuple[Path, str]:
    """Write evaluation cases as canonical JSONL and emit a sibling `.sha256` hash file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    digest = compute_file_sha256(out)
    sidecar = out.with_suffix(".sha256")
    sidecar.write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    return out, digest
