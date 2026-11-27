"""Fingerprint the implementation and experiment configurations."""

import hashlib
from pathlib import Path


def rescue_source_fingerprint():
    root = Path(__file__).resolve().parents[2]
    paths = [
        path
        for folder in ("pursuit_rl", "configs", "scripts")
        for path in (root / folder).rglob("*")
        if path.is_file() and path.suffix in (".py", ".yaml", ".json", ".sh")
    ]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
