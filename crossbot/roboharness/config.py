"""One YAML file defines an experiment. `extends:` merges a base file (deep merge, child wins); paths are resolved
relative to the repository root; ~ is expanded."""
from __future__ import annotations
import copy, os
from pathlib import Path
from typing import Any, Dict
import yaml

ROOT = Path(__file__).resolve().parents[2]


def deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path: os.PathLike) -> Dict[str, Any]:
    p = Path(path); p = p if p.is_absolute() else ROOT / p
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if cfg.get("extends"):
        base = load_config(Path(cfg["extends"]) if Path(cfg["extends"]).is_absolute() else p.parent / cfg["extends"])
        cfg = deep_merge(base, {k: v for k, v in cfg.items() if k != "extends"})
    cfg["_config_path"] = str(p)
    return cfg


def resolve(path: str) -> Path:
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else ROOT / p
