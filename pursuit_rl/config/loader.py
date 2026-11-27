"""Read YAML defaults and named stage overrides."""

import copy
from pathlib import Path
import yaml
from .schema import DEFAULT, validate


def _document(path, seen=None):
    path = Path(path).expanduser().resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError(f"Configuration inheritance cycle: {path}")
    seen.add(path)
    doc = yaml.safe_load(path.read_text(encoding="utf8"))
    if doc is None:
        doc = {}
    if not isinstance(doc, dict):
        raise ValueError("Configuration must be a map")
    parent = doc.pop("extends", None)
    documents = _document(path.parent / parent, seen) if parent else []
    return documents + [doc]


def load_config(path=None):
    config = copy.deepcopy(DEFAULT)
    for document in _document(path) if path else []:
        _apply_overrides(config, document)
    _resolve_device(config)
    validate(config)
    return config


def _apply_overrides(config, document):
    if not isinstance(document, dict):
        raise ValueError("Configuration overrides must be a map")
    document = copy.deepcopy(document)
    stages = document.pop("stages", {})
    if not isinstance(stages, dict):
        raise ValueError("stages must map stage names to overrides")
    _merge(config, document)
    for name, changes in stages.items():
        matches = [s for s in config["curriculum"] if s["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous stage: {name}")
        matches[0].setdefault("initial_geometry", "random")
        _merge(matches[0], changes, f"stages.{name}.")


def _resolve_device(config):
    if config["device"] == "auto":
        import torch

        config["device"] = "cuda" if torch.cuda.is_available() else "cpu"


def _merge(dst, src, path=""):
    if not isinstance(src, dict):
        raise ValueError(f'Expected configuration map: {path or "root"}')
    for k, v in src.items():
        if k not in dst:
            raise ValueError(f"Unknown config key: {path}{k}")
        if isinstance(dst[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f"Expected map: {path}{k}")
            _merge(dst[k], v, path + k + ".")
        else:
            if isinstance(dst[k], list) and not isinstance(v, list):
                raise ValueError(f"Expected list: {path}{k}")
            dst[k] = v
