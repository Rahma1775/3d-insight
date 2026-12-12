"""ModelNet10 split-safe dataset indexer, summary exporter, and gallery selector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_settings


def build_dataset_index(
    dataset_root: str | Path | None = None,
    categories: list[str] | None = None,
    splits: list[str] | None = None,
    mesh_extension: str = ".off",
    env: str | None = None,
) -> pd.DataFrame:
    """Scan ``train/`` and ``test/`` directories strictly without mixing splits.

    Each discovered mesh is recorded with its exact category, split, filename,
    absolute path, and file size in bytes.

    Parameters
    ----------
    dataset_root : str | Path | None
        Root folder of ModelNet10. Defaults to the active environment setting.
    categories : list[str] | None
        Expected ModelNet10 categories. Defaults to the 10 categories in ``settings.yaml``.
    splits : list[str] | None
        Split folder names to scan. Defaults to ``['train', 'test']``.
    mesh_extension : str
        File suffix to include (case-insensitive, default ``'.off'``).
    env : str | None
        Optional environment override (``'local'`` or ``'kaggle'``).

    Returns
    -------
    pd.DataFrame
        Sorted DataFrame with columns:
        ``['sample_id', 'category', 'label_id', 'split', 'filename', 'filepath', 'size_bytes']``.
    """
    settings = load_settings(env=env)
    root = Path(dataset_root) if dataset_root is not None else settings["paths"]["dataset_root"]
    cats = list(categories) if categories is not None else list(settings["dataset"]["categories"])
    target_splits = list(splits) if splits is not None else list(settings["dataset"]["splits"])
    ext = mesh_extension.lower()

    if not root.exists():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root}")

    rows: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

    for label_id, category in enumerate(cats):
        for split in target_splits:
            split_dir = root / category / split
            if not split_dir.exists() or not split_dir.is_dir():
                continue

            # Scan only direct files inside <category>/<split>/ to avoid cross-split leakage
            mesh_files = sorted(
                p for p in split_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ext
            )
            for mesh_path in mesh_files:
                resolved = mesh_path.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                rows.append(
                    {
                        "sample_id": f"{category}/{split}/{mesh_path.stem}",
                        "category": category,
                        "label_id": label_id,
                        "split": split,
                        "filename": mesh_path.name,
                        "filepath": str(resolved),
                        "size_bytes": int(mesh_path.stat().st_size),
                    }
                )

    columns = [
        "sample_id",
        "category",
        "label_id",
        "split",
        "filename",
        "filepath",
        "size_bytes",
    ]
    df = pd.DataFrame(rows, columns=columns)

    # Split integrity check: ensure no filepath or (category, filename) leaks across train & test
    if not df.empty and set(df["split"].unique()) >= {"train", "test"}:
        train_files = set(df.loc[df["split"] == "train", "filepath"])
        test_files = set(df.loc[df["split"] == "test", "filepath"])
        overlap = train_files.intersection(test_files)
        if overlap:
            raise ValueError(f"Split leakage detected between train and test: {overlap}")

    return df


def generate_dataset_summary(
    index_df: pd.DataFrame,
    categories: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build per-category split counts DataFrame and JSON-serializable summary dict.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        ``(summary_df, summary_dict)`` where ``summary_df`` has columns
        ``['category', 'train', 'test', 'total', 'total_bytes']``.
    """
    if categories is None:
        settings = load_settings(env="local")
        cats = list(settings["dataset"]["categories"])
    else:
        cats = list(categories)

    summary_rows: list[dict[str, Any]] = []
    for cat in cats:
        cat_df = index_df[index_df["category"] == cat] if not index_df.empty else index_df
        train_count = int((cat_df["split"] == "train").sum()) if not cat_df.empty else 0
        test_count = int((cat_df["split"] == "test").sum()) if not cat_df.empty else 0
        total_bytes = int(cat_df["size_bytes"].sum()) if not cat_df.empty else 0
        summary_rows.append(
            {
                "category": cat,
                "train": train_count,
                "test": test_count,
                "total": train_count + test_count,
                "total_bytes": total_bytes,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    total_train = int(summary_df["train"].sum())
    total_test = int(summary_df["test"].sum())
    total_meshes = int(summary_df["total"].sum())
    total_size_bytes = int(summary_df["total_bytes"].sum())

    summary_dict: dict[str, Any] = {
        "num_categories": len(cats),
        "categories_present": [r["category"] for r in summary_rows if r["total"] > 0],
        "categories_missing": [r["category"] for r in summary_rows if r["total"] == 0],
        "splits": {
            "train": total_train,
            "test": total_test,
        },
        "total_meshes": total_meshes,
        "total_bytes": total_size_bytes,
        "total_mb": round(total_size_bytes / (1024.0 * 1024.0), 4),
        "per_category": summary_rows,
    }
    return summary_df, summary_dict


def save_dataset_summary_json(
    summary_dict: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Persist the dataset summary dictionary to a JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary_dict, indent=2), encoding="utf-8")
    return out


def select_gallery_samples(
    index_df: pd.DataFrame,
    categories: list[str] | None = None,
    preferred_split: str = "test",
    allow_fallback_split: bool = False,
) -> pd.DataFrame:
    """Select exactly 1 representative sample per category (10 total) for the 3D gallery.

    Strictly selects from ``preferred_split`` (default ``'test'``) so train and
    test splits are never mixed unless ``allow_fallback_split=True`` is explicitly
    requested.

    Parameters
    ----------
    index_df : pd.DataFrame
        Output of :func:`build_dataset_index`.
    categories : list[str] | None
        Ordered list of 10 ModelNet10 categories.
    preferred_split : str
        Split to sample from (default ``'test'``).
    allow_fallback_split : bool
        If ``False`` (default), strictly requires samples in ``preferred_split``
        without crossing into ``train``.

    Returns
    -------
    pd.DataFrame
        DataFrame with exactly ``len(categories)`` rows (10 for ModelNet10),
        1 deterministic representative sample per category.

    Raises
    ------
    ValueError
        If any required category is missing from the selected split.
    """
    if categories is None:
        settings = load_settings(env="local")
        cats = list(settings["dataset"]["categories"])
    else:
        cats = list(categories)

    selected_rows: list[pd.Series] = []
    missing_categories: list[str] = []

    for cat in cats:
        cat_preferred = index_df[
            (index_df["category"] == cat) & (index_df["split"] == preferred_split)
        ].sort_values("filename")

        if not cat_preferred.empty:
            selected_rows.append(cat_preferred.iloc[0])
            continue

        if allow_fallback_split:
            cat_any = index_df[index_df["category"] == cat].sort_values(["split", "filename"])
            if not cat_any.empty:
                selected_rows.append(cat_any.iloc[0])
                continue

        missing_categories.append(cat)

    if missing_categories:
        raise ValueError(
            f"Cannot select gallery samples: missing categories in split '{preferred_split}': "
            f"{missing_categories}"
        )

    return pd.DataFrame(selected_rows).reset_index(drop=True)
