"""
File: black_box/common/config.py — YAML configuration for all pipelines.

All three scripts (baseline, hybrid, eval/plot) read a single YAML config.
Individual values may be overridden from the CLI via repeated --set flags:

    python -m black_box.baseline.main --config configs/smoke.yaml \
        --set runtime.num_samples=10 \
        --set attack.att_iter=500 \
        --set paths.results_dir=runs/my_test

The config is a nested structure of dataclasses — see Config below. Unknown
keys raise ValueError so typos fail loudly rather than silently no-op.
"""

from __future__ import annotations

import dataclasses
import os
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import yaml


# --------------------------------------------------------------------- schema


@dataclass
class ModelCfg:
    """How to load one model (target or surrogate)."""

    backend: str = "torchvision"            # 'torchvision' | 'transformers'
    name: str = "inception_v3"              # torchvision arch or HF model id
    image_size: Optional[int] = None        # override auto-detected size
    trust_remote_code: bool = False         # HF models that need it


@dataclass
class PathsCfg:
    data_dir: str = "imagenette2-320/val"
    results_dir: str = "runs/default"
    plots_dir: Optional[str] = None         # defaults to results_dir/plots
    baseline_pt: str = "baseline.pt"
    hybrid_pt: str = "hybrid.pt"


@dataclass
class RuntimeCfg:
    cuda_visible_devices: Optional[str] = None
    seed: int = 42
    num_samples: int = 50
    log_every: int = 50
    quiet: bool = False
    hide_tqdm: bool = False


@dataclass
class AttackCfg:
    eps: float = 0.05
    order: str = "inf"                      # 'inf' | '2'
    targeted: bool = False
    att_iter: int = 1000
    att_lr: float = 0.01
    grad_est_batch_size: int = 25
    delta: float = 0.01
    q_limit: int = 50000
    beta1: float = 0.99
    sensing_type: str = "gaussian"          # 'gaussian' | 'sphere'


@dataclass
class WhiteBoxCfg:
    eps: Optional[float] = None             # None -> attack.eps
    iter: int = 20
    lr: float = 0.1
    beta1: float = 0.99
    batch: int = 8


@dataclass
class HybridCfg:
    extra_noise: bool = False


@dataclass
class Config:
    paths: PathsCfg = field(default_factory=PathsCfg)
    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)
    attack: AttackCfg = field(default_factory=AttackCfg)
    white_box: WhiteBoxCfg = field(default_factory=WhiteBoxCfg)
    hybrid: HybridCfg = field(default_factory=HybridCfg)
    target_model: ModelCfg = field(
        default_factory=lambda: ModelCfg(name="inception_v3")
    )
    surrogate_model: ModelCfg = field(
        default_factory=lambda: ModelCfg(name="resnet50")
    )


# ------------------------------------------------------------- coercion utils


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Cannot coerce {v!r} to bool")


def _coerce(value: Any, hint: Any) -> Any:
    """Coerce a YAML/CLI scalar to the annotated type. Handles Optional[X]."""
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)

    if origin is typing.Union and type(None) in args:
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in ("", "null", "none"):
            return None
        non_none = [a for a in args if a is not type(None)]
        return _coerce(value, non_none[0])

    if hint is bool:
        return _to_bool(value)
    if hint is int:
        return int(value)
    if hint is float:
        return float(value)
    if hint is str:
        return str(value)
    return value


def _dc_from_dict(cls, d: dict):
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = [k for k in d if k not in known]
    if unknown:
        raise ValueError(f"Unknown keys in {cls.__name__}: {unknown}")
    kwargs = {name: _coerce(d[name], hints[name]) for name in d}
    return cls(**kwargs)


# ------------------------------------------------------------- override merge


def _set_path(d: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    target = d
    for k in keys[:-1]:
        if k not in target or not isinstance(target[k], dict):
            target[k] = {}
        target = target[k]
    target[keys[-1]] = value


def _parse_cli_overrides(items: List[str]) -> dict:
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        _set_path(out, key.strip(), value.strip())
    return out


def _deep_merge(base: dict, overrides: dict) -> None:
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


# ------------------------------------------------------------------ main API


def load_config(
    path: Optional[str] = None,
    overrides: Optional[List[str]] = None,
) -> Config:
    """Read YAML, apply --set overrides, build Config, apply runtime env."""
    raw: dict = {}
    if path:
        with open(path, "r") as fh:
            loaded = yaml.safe_load(fh)
            if loaded:
                raw = loaded

    if overrides:
        _deep_merge(raw, _parse_cli_overrides(overrides))

    cfg = Config(
        paths=_dc_from_dict(PathsCfg, raw.get("paths", {})),
        runtime=_dc_from_dict(RuntimeCfg, raw.get("runtime", {})),
        attack=_dc_from_dict(AttackCfg, raw.get("attack", {})),
        white_box=_dc_from_dict(WhiteBoxCfg, raw.get("white_box", {})),
        hybrid=_dc_from_dict(HybridCfg, raw.get("hybrid", {})),
        target_model=_dc_from_dict(
            ModelCfg, {"name": "inception_v3", **raw.get("target_model", {})}
        ),
        surrogate_model=_dc_from_dict(
            ModelCfg, {"name": "resnet50", **raw.get("surrogate_model", {})}
        ),
    )
    _apply_runtime_env(cfg.runtime)
    _finalize_paths(cfg.paths)
    return cfg


def _apply_runtime_env(rt: RuntimeCfg) -> None:
    """Set CUDA_VISIBLE_DEVICES BEFORE any CUDA call (torch.cuda.is_available)."""
    if rt.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(rt.cuda_visible_devices)


def _finalize_paths(paths: PathsCfg) -> None:
    if paths.plots_dir is None:
        paths.plots_dir = str(Path(paths.results_dir) / "plots")


def baseline_output(cfg: Config) -> Path:
    results = Path(cfg.paths.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    return results / cfg.paths.baseline_pt


def hybrid_output(cfg: Config) -> Path:
    results = Path(cfg.paths.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    return results / cfg.paths.hybrid_pt


def plots_dir(cfg: Config) -> Path:
    p = Path(cfg.paths.plots_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_yaml(cfg: Config) -> str:
    return yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False)
