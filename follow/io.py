"""Atomic run metadata, tables and checkpoints."""

import json
import csv
import hashlib
import torch


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock(path, value):
    content = json.dumps(value, sort_keys=True, indent=2)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(
                f"Changed configuration, code or weights: {path}. Select another --out."
            )
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.replace(path)
