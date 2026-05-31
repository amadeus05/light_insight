"""Backward-compatible facade over split config modules.

Layout:
    configs/env.py           — ENV layer (secrets, paths, ACTIVE_MODEL selector)
    configs/runtime.py       — MODEL runtime (filled by apply_model_config)
    configs/engine/          — ENGINE layer (shared infrastructure)
    configs/loader.py        — load / apply / validate
    configs/contract.py      — schema and documentation
    configs/models/          — MODEL profiles
    configs/feature_sets.py  — feature column sets
"""

from configs.engine import *  # noqa: F403
from configs.loader import apply_model_config as _apply_model_config
from configs.loader import (
    effective_max_label_horizon,
    ensure_model_config_loaded,
    get_artifact_defaults,
    get_walk_forward_defaults,
    is_model_config_loaded,
    load_model_config,
    resolve_feature_set,
)
import configs.env as _env
import configs.runtime as _runtime

__all__ = [
    "apply_model_config",
    "effective_max_label_horizon",
    "ensure_model_config_loaded",
    "get_artifact_defaults",
    "get_walk_forward_defaults",
    "is_model_config_loaded",
    "load_model_config",
    "resolve_feature_set",
]


def _sync_public_state() -> None:
    module = globals()
    for source in (_env, _runtime):
        for name in dir(source):
            if name.isupper():
                module[name] = getattr(source, name)


def apply_model_config(model_name: str | None = None) -> dict:
    model = _apply_model_config(model_name)
    _sync_public_state()
    return model


def __getattr__(name: str):
    if hasattr(_env, name):
        return getattr(_env, name)
    if hasattr(_runtime, name):
        return getattr(_runtime, name)
    raise AttributeError(f"module 'config' has no attribute {name!r}")


def __dir__():
    names = set(globals())
    names.update(n for n in dir(_env) if n.isupper())
    names.update(n for n in dir(_runtime) if n.isupper())
    return sorted(names)


apply_model_config(_env.ACTIVE_MODEL)
