"""ModelNet10 Kaggle downloader and lightweight local synthetic sample generator.

Storage safety rule:
- Never download the full ModelNet10 dataset automatically in local mode.
- Local development uses 10 lightweight synthetic `.off` meshes (<50 KB total)
  generated via `create_local_dev_samples()`.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from src.config import load_settings


# ---------------------------------------------------------------------------
# Lightweight procedural 3D primitives for synthetic local dev meshes
# ---------------------------------------------------------------------------

def _box_mesh(
    min_corner: tuple[float, float, float],
    max_corner: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Create a triangulated axis-aligned box (8 vertices, 12 triangles)."""
    x0, y0, z0 = min_corner
    x1, y1, z1 = max_corner
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # top (+z)
            [0, 1, 5], [0, 5, 4],  # front (-y)
            [2, 3, 7], [2, 7, 6],  # back (+y)
            [0, 4, 7], [0, 7, 3],  # left (-x)
            [1, 2, 6], [1, 6, 5],  # right (+x)
        ],
        dtype=np.int64,
    )
    return verts, faces


def _cylinder_mesh(
    radius: float = 0.5,
    height: float = 1.0,
    segments: int = 16,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed triangulated cylinder along the Z axis."""
    cx, cy, cz = center
    z0, z1 = cz - height / 2.0, cz + height / 2.0
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)

    bottom_ring = np.column_stack([xs, ys, np.full(segments, z0)])
    top_ring = np.column_stack([xs, ys, np.full(segments, z1)])
    bottom_center = np.array([[cx, cy, z0]])
    top_center = np.array([[cx, cy, z1]])

    verts = np.vstack([bottom_ring, top_ring, bottom_center, top_center])
    b_idx = 2 * segments
    t_idx = 2 * segments + 1

    faces: list[list[int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        # Side quad -> 2 triangles
        faces.append([i, nxt, segments + nxt])
        faces.append([i, segments + nxt, segments + i])
        # Bottom cap
        faces.append([b_idx, nxt, i])
        # Top cap
        faces.append([t_idx, segments + i, segments + nxt])

    return verts, np.asarray(faces, dtype=np.int64)


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Combine multiple (vertices, faces) parts into a single mesh."""
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    offset = 0
    for v, f in parts:
        all_verts.append(v)
        all_faces.append(f + offset)
        offset += len(v)
    return np.vstack(all_verts), np.vstack(all_faces)


def _generate_category_geometry(category: str) -> tuple[np.ndarray, np.ndarray]:
    """Generate a lightweight, recognizable synthetic 3D mesh for a ModelNet10 category."""
    if category == "bathtub":
        # Wide basin floor + 4 raised walls
        return _merge_parts([
            _box_mesh((-1.0, -0.5, 0.0), (1.0, 0.5, 0.15)),
            _box_mesh((-1.0, -0.5, 0.15), (1.0, -0.38, 0.65)),
            _box_mesh((-1.0, 0.38, 0.15), (1.0, 0.5, 0.65)),
            _box_mesh((-1.0, -0.38, 0.15), (-0.88, 0.38, 0.65)),
            _box_mesh((0.88, -0.38, 0.15), (1.0, 0.38, 0.65)),
        ])
    if category == "bed":
        # Mattress base + tall headboard + pillow
        return _merge_parts([
            _box_mesh((-1.0, -0.7, 0.0), (1.0, 0.7, 0.45)),
            _box_mesh((-1.0, -0.7, 0.45), (-0.85, 0.7, 1.15)),
            _box_mesh((-0.8, -0.5, 0.45), (-0.45, 0.5, 0.62)),
        ])
    if category == "chair":
        # Seat + backrest + 4 legs
        return _merge_parts([
            _box_mesh((-0.45, -0.45, 0.45), (0.45, 0.45, 0.55)),
            _box_mesh((-0.45, -0.45, 0.55), (-0.35, 0.45, 1.15)),
            _box_mesh((-0.45, -0.45, 0.0), (-0.35, -0.35, 0.45)),
            _box_mesh((0.35, -0.45, 0.0), (0.45, -0.35, 0.45)),
            _box_mesh((-0.45, 0.35, 0.0), (-0.35, 0.45, 0.45)),
            _box_mesh((0.35, 0.35, 0.0), (0.45, 0.45, 0.45)),
        ])
    if category == "desk":
        # Wide desktop + left drawer pedestal + right side panel
        return _merge_parts([
            _box_mesh((-1.0, -0.5, 0.7), (1.0, 0.5, 0.8)),
            _box_mesh((-0.95, -0.45, 0.0), (-0.45, 0.45, 0.7)),
            _box_mesh((0.85, -0.45, 0.0), (0.95, 0.45, 0.7)),
        ])
    if category == "dresser":
        # Tall cabinet body + 3 drawer front strips
        return _merge_parts([
            _box_mesh((-0.6, -0.35, 0.0), (0.6, 0.35, 1.2)),
            _box_mesh((-0.52, 0.35, 0.12), (0.52, 0.40, 0.40)),
            _box_mesh((-0.52, 0.35, 0.48), (0.52, 0.40, 0.76)),
            _box_mesh((-0.52, 0.35, 0.84), (0.52, 0.40, 1.12)),
        ])
    if category == "monitor":
        # Flat screen + neck + circular-ish stand base
        return _merge_parts([
            _box_mesh((-0.7, -0.05, 0.35), (0.7, 0.05, 1.15)),
            _box_mesh((-0.08, -0.06, 0.06), (0.08, 0.06, 0.35)),
            _cylinder_mesh(radius=0.35, height=0.06, segments=16, center=(0.0, 0.0, 0.03)),
        ])
    if category == "night_stand":
        # Compact bedside table with top overhang & 2 drawers
        return _merge_parts([
            _box_mesh((-0.4, -0.35, 0.0), (0.4, 0.35, 0.65)),
            _box_mesh((-0.44, -0.38, 0.65), (0.44, 0.38, 0.72)),
            _box_mesh((-0.34, 0.35, 0.1), (0.34, 0.39, 0.32)),
            _box_mesh((-0.34, 0.35, 0.38), (0.34, 0.39, 0.60)),
        ])
    if category == "sofa":
        # Long couch base + backrest + left/right armrests
        return _merge_parts([
            _box_mesh((-1.1, -0.45, 0.0), (1.1, 0.45, 0.42)),
            _box_mesh((-1.1, -0.45, 0.42), (1.1, -0.25, 0.95)),
            _box_mesh((-1.1, -0.45, 0.42), (-0.9, 0.45, 0.72)),
            _box_mesh((0.9, -0.45, 0.42), (1.1, 0.45, 0.72)),
        ])
    if category == "table":
        # Circular/octagonal tabletop + central pedestal + 4 feet
        return _merge_parts([
            _cylinder_mesh(radius=0.85, height=0.08, segments=20, center=(0.0, 0.0, 0.76)),
            _cylinder_mesh(radius=0.12, height=0.72, segments=12, center=(0.0, 0.0, 0.36)),
            _box_mesh((-0.45, -0.06, 0.0), (0.45, 0.06, 0.06)),
            _box_mesh((-0.06, -0.45, 0.0), (0.06, 0.45, 0.06)),
        ])
    if category == "toilet":
        # Pedestal + cylindrical bowl + rear rectangular cistern tank
        return _merge_parts([
            _cylinder_mesh(radius=0.22, height=0.35, segments=14, center=(0.0, 0.05, 0.175)),
            _cylinder_mesh(radius=0.32, height=0.18, segments=16, center=(0.0, 0.1, 0.42)),
            _box_mesh((-0.32, -0.35, 0.42), (0.32, -0.10, 1.05)),
        ])

    # Fallback generic prism for any custom category
    return _box_mesh((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))


def write_off_file(
    filepath: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> Path:
    """Write vertices and triangular faces to a standard ASCII ``.off`` file."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = ["OFF", f"{len(vertices)} {len(faces)} 0"]
    for v in vertices:
        lines.append(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for f in faces:
        lines.append(f"3 {int(f[0])} {int(f[1])} {int(f[2])}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def create_local_dev_samples(
    dataset_root: str | Path | None = None,
    categories: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate 10 lightweight synthetic `.off` meshes (1 per ModelNet10 category).

    Files are placed in ``<dataset_root>/<category>/test/<category>_0001.off``
    using <50 KB total disk space so local UI and unit tests run without
    downloading the full ModelNet10 archive.

    Parameters
    ----------
    dataset_root : str | Path | None
        Target ModelNet10 root directory. Defaults to local setting in ``config/settings.yaml``.
    categories : list[str] | None
        Category names to generate. Defaults to the 10 ModelNet10 categories from settings.
    overwrite : bool
        If ``False`` and a sample file already exists, preserve it.

    Returns
    -------
    dict[str, Any]
        Summary containing ``dataset_root``, ``created_files``, ``skipped_files``,
        ``total_files``, and ``total_bytes``.
    """
    settings = load_settings(env="local")
    root = Path(dataset_root) if dataset_root is not None else settings["paths"]["dataset_root"]
    cats = categories if categories is not None else settings["dataset"]["categories"]

    created_files: list[Path] = []
    skipped_files: list[Path] = []
    total_bytes = 0

    for category in cats:
        test_dir = root / category / "test"
        test_dir.mkdir(parents=True, exist_ok=True)
        mesh_path = test_dir / f"{category}_0001.off"

        if mesh_path.exists() and not overwrite:
            skipped_files.append(mesh_path)
            total_bytes += mesh_path.stat().st_size
            continue

        verts, faces = _generate_category_geometry(category)
        write_off_file(mesh_path, verts, faces)
        created_files.append(mesh_path)
        total_bytes += mesh_path.stat().st_size

    return {
        "dataset_root": root,
        "created_files": created_files,
        "skipped_files": skipped_files,
        "total_files": len(created_files) + len(skipped_files),
        "total_bytes": total_bytes,
    }


# ---------------------------------------------------------------------------
# Explicit Kaggle-only full ModelNet10 download / extraction helper
# ---------------------------------------------------------------------------

def extract_modelnet10_archive(
    zip_path: str | Path,
    extract_to: str | Path,
) -> Path:
    """Extract a ModelNet10 ``.zip`` archive safely (skipping ``__MACOSX``).

    Returns the resolved ``ModelNet10`` root directory.
    """
    archive = Path(zip_path)
    if not archive.exists():
        raise FileNotFoundError(f"ModelNet10 archive not found: {archive}")

    dest = Path(extract_to)
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            if member.filename.startswith("__MACOSX/") or "/__MACOSX/" in member.filename:
                continue
            # Prevent Zip Slip path traversal
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"Unsafe path in archive: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src_fh, target.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)

    modelnet_dir = dest / "ModelNet10"
    return modelnet_dir if modelnet_dir.exists() else dest


def download_modelnet10(
    target_dir: str | Path | None = None,
    env: str | None = None,
    force: bool = False,
    remove_archive: bool = False,
) -> Path:
    """Download and extract the full ModelNet10 dataset (intended for Kaggle GPU).

    This function is **never** called automatically. By default, it refuses to
    run when ``allow_full_download`` is ``False`` (local mode) to protect local
    disk space unless ``force=True`` is explicitly provided.

    Parameters
    ----------
    target_dir : str | Path | None
        Parent directory where ``ModelNet10.zip`` is downloaded and extracted.
    env : str | None
        Environment override (``'kaggle'`` or ``'local'``).
    force : bool
        Override the local-storage safety guardrail if explicitly desired.
    remove_archive : bool
        Delete ``ModelNet10.zip`` after successful extraction to save disk space.

    Returns
    -------
    Path
        Path to the extracted ``ModelNet10`` root directory.
    """
    settings = load_settings(env=env)
    allow_download = bool(settings["active_env_config"].get("allow_full_download", False))

    if not allow_download and not force:
        raise RuntimeError(
            "Full ModelNet10 download is disabled in 'local' mode to protect disk space. "
            "Run on Kaggle GPU (env='kaggle'), use create_local_dev_samples() for local development, "
            "or pass force=True to override."
        )

    url = settings["dataset"]["download_url"]
    if target_dir is not None:
        dest_parent = Path(target_dir)
    else:
        dest_parent = settings["paths"]["dataset_root"].parent

    dest_parent.mkdir(parents=True, exist_ok=True)
    archive_path = dest_parent / "ModelNet10.zip"

    if not archive_path.exists():
        urllib.request.urlretrieve(url, archive_path)

    extracted_root = extract_modelnet10_archive(archive_path, dest_parent)
    if remove_archive and archive_path.exists():
        archive_path.unlink()

    return extracted_root
