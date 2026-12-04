"""Tiny YAML config loader with attribute-free dict access."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> dict:
    with open(DEFAULT_PATH) as f:
        cfg = yaml.safe_load(f)
    if path is not None and Path(path).resolve() != DEFAULT_PATH:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f))
    cfg["model"]["num_classes"] = len(cfg["model"]["class_names"])
    return cfg
