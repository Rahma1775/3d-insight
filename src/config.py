"""Configuration loader supporting both local and Kaggle GPU environments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def detect_environment(configured_env: str = "local") -> str:
    """Resolve active environment ('local' or 'kaggle').

    Priority:
    1. Explicit ``VISION3D_ENV`` environment variable.
    2. If ``configured_env == 'auto'``, check Kaggle runtime markers.
    3. Otherwise use ``configured_env``.
    """
    override = os.environ.get("VISION3D_ENV", "").strip().lower()
    if override in {"local", "kaggle"}:
        return override

    env = configured_env.strip().lower()
    if env == "auto":
        is_kaggle = (
            "KAGGLE_KERNEL_RUN_TYPE" in os.environ
            or Path("/kaggle/working").exists()
        )
        return "kaggle" if is_kaggle else "local"

    if env not in {"local", "kaggle"}:
        raise ValueError(f"Unsupported environment '{configured_env}'. Expected 'local', 'kaggle', or 'auto'.")
    return env


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve relative paths against ``base_dir`` (default: project root), leaving absolute paths intact."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / p).resolve()


def load_settings(
    config_path: str | Path | None = None,
    env: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Load YAML configuration and attach resolved paths for the active environment.

    Parameters
    ----------
    config_path : str | Path | None
        Path to ``settings.yaml``. Defaults to ``<project_root>/config/settings.yaml``.
    env : str | None
        Optional explicit environment override (``'local'`` or ``'kaggle'``).
    base_dir : Path | None
        Optional base directory for resolving relative paths (useful in tests).

    Returns
    -------
    dict[str, Any]
        Parsed configuration with ``active_env`` and ``paths`` populated as ``Path`` objects.
    """
    cfg_file = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    active_env = env.strip().lower() if env is not None else detect_environment(raw.get("environment", "local"))
    if active_env not in raw.get("environments", {}):
        raise ValueError(f"Environment '{active_env}' is not defined in {cfg_file}")

    env_cfg = raw["environments"][active_env]
    root = base_dir if base_dir is not None else PROJECT_ROOT

    # Resolve dataset root, checking Kaggle fallbacks when in kaggle mode
    dataset_root = resolve_path(env_cfg["dataset_root"], base_dir=root)
    if active_env == "kaggle" and not dataset_root.exists():
        for candidate in env_cfg.get("fallback_dataset_roots", []):
            candidate_path = resolve_path(candidate, base_dir=root)
            if candidate_path.exists():
                dataset_root = candidate_path
                break

    paths = {
        "project_root": root.resolve(),
        "dataset_root": dataset_root,
        "rendered_dir": resolve_path(env_cfg["rendered_dir"], base_dir=root),
        "processed_dir": resolve_path(env_cfg["processed_dir"], base_dir=root),
        "checkpoints_dir": resolve_path(env_cfg["checkpoints_dir"], base_dir=root),
        "outputs_dir": resolve_path(env_cfg["outputs_dir"], base_dir=root),
    }

    raw["active_env"] = active_env
    raw["active_env_config"] = env_cfg
    raw["paths"] = paths
    return raw
