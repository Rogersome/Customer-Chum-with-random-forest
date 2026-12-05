"""Loads config.yaml. Percent strings such as "15%" become 0.15."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"


def _convert(v):
    if isinstance(v, dict):
        return {k: _convert(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_convert(x) for x in v]
    if isinstance(v, str) and v.strip().endswith("%"):
        try:
            return float(v.strip()[:-1]) / 100.0
        except ValueError:
            return v
    return v


def load(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return _convert(yaml.safe_load(f))


def with_overrides(cfg: dict, overrides: dict) -> dict:
    """Copy of cfg with dotted-key overrides, e.g. {"strategies.calm.stop_atrs": 2.4}."""
    out = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        node = out
        *path, last = dotted.split(".")
        for key in path:
            node = node[key]
        if last not in node:
            raise KeyError(f"unknown setting {dotted}")
        node[last] = value
    return out
