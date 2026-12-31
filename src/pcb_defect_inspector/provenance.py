"""Provenance metadata embedded in every benchmark result JSON.

A result is only reproducible if it records which code, which inputs and
which arguments produced it. This module collects that information without
adding dependencies.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def provenance(
    arguments: dict[str, Any] | None = None,
    *,
    command: str | None = None,
    dataset: dict[str, Any] | None = None,
    seed: int | list[int] | None = None,
) -> dict[str, Any]:
    """Collect git commit, exact command, package versions, dataset info, seed, and arguments."""

    import shlex

    status = _git("status", "--porcelain", "--untracked-files=no")
    resolved_command = command if command is not None else shlex.join(sys.argv)
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": resolved_command,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            name: _version(name)
            for name in ("pcb-defect-inspector", "numpy", "Pillow", "onnxruntime")
        },
        "dataset": dataset,
        "seed": seed,
        "arguments": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in (arguments or {}).items()
        },
    }
