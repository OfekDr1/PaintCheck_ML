"""Configuration loading and seeding utilities for PaintCheck_ML.

Kept deliberately light (stdlib + optional numpy/torch) so any stage of the
pipeline can import it without pulling in the ML stack. PyYAML is imported
lazily inside :func:`load_config`, so importing this module still works on a
machine that has not installed the project dependencies yet.
"""

import random
from pathlib import Path
from typing import Any, Mapping, Optional, Union

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "load_config",
    "cfg_get",
    "repo_root",
    "paths",
    "set_global_seed",
]

PathLike = Union[str, Path]


def repo_root() -> Path:
    """Absolute path of the repository root (parent of ``src/``)."""
    return Path(__file__).resolve().parent.parent


DEFAULT_CONFIG_PATH = repo_root() / "configs" / "default.yaml"


def _import_yaml():
    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "PyYAML is required to load PaintCheck configs; install it with "
            "`pip install pyyaml`."
        ) from exc
    return yaml


def _read_yaml(path: Path) -> dict:
    yaml = _import_yaml()
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"top-level config in {path} must be a mapping, got {type(data).__name__}")
    return data


def _deep_merge(base: dict, override: Mapping) -> dict:
    """Recursively merge ``override`` onto ``base``; override wins at leaves.

    Mappings are merged key by key, everything else (lists, scalars) is
    replaced wholesale by the override value.
    """
    result = dict(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, Mapping)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(
    path: Optional[PathLike] = None,
    overrides: Optional[Union[PathLike, Mapping[str, Any]]] = None,
) -> dict:
    """Load the project config as a plain nested ``dict``.

    Parameters
    ----------
    path:
        YAML file to load. Defaults to ``configs/default.yaml`` at the repo root.
    overrides:
        Optional path to a second YAML file that is deep-merged on top of
        ``path`` (override wins at leaf level). A mapping is also accepted for
        convenience, which is deep-merged the same way.
    """
    config_path = Path(path).expanduser() if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute() and not config_path.exists():
        # Support callers passing repo-relative paths from another cwd.
        candidate = repo_root() / config_path
        if candidate.exists():
            config_path = candidate
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")

    cfg = _read_yaml(config_path)

    if overrides is None:
        return cfg

    if isinstance(overrides, Mapping):
        override_dict = dict(overrides)
    else:
        override_path = Path(overrides).expanduser()
        if not override_path.is_absolute():
            candidate = (repo_root() / override_path)
            if not override_path.exists() and candidate.exists():
                override_path = candidate
        override_path = override_path.resolve()
        if not override_path.is_file():
            raise FileNotFoundError(f"override config not found: {override_path}")
        override_dict = _read_yaml(override_path)

    return _deep_merge(cfg, override_dict)


def cfg_get(cfg: dict, dotted_key: str, default: Any = None) -> Any:
    """Traverse ``cfg`` with a dotted key, e.g. ``cfg_get(cfg, "vision.lr")``.

    Returns ``default`` if any level along the path is missing.
    """
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def paths(cfg: dict) -> dict:
    """Resolve every entry under ``cfg["paths"]`` to an absolute ``Path``.

    Relative values are interpreted relative to :func:`repo_root`; values that
    are already absolute are normalised and kept.
    """
    resolved: dict = {}
    for key, value in (cfg.get("paths") or {}).items():
        p = Path(value).expanduser()
        resolved[key] = p if p.is_absolute() else (repo_root() / p)
    return resolved


def set_global_seed(seed: int) -> None:
    """Seed Python ``random``, numpy, and torch (the latter two if installed)."""
    random.seed(seed)

    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        np.random.seed(seed)

    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
