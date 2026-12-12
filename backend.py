"""3D Vision Intelligence Studio — Core Backend Processing Engine.

All computer vision, 3D geometry, rendering, probabilistic modeling, and deep learning
inference logic lives here, completely decoupled from the Streamlit UI.

Sections Implemented:
- 2D Multi-View Renderer (PyVista off-screen RGB, grayscale, binary mask)
- Section 1 & 2: Mathematical Morphology (Basic & Advanced)
- Section 3: 3D Processing (Open3D — strictly non-destructive copies)
- Section 4: Geometric Shape Analysis (Vectorized NumPy)
- Section 5: Phong Illumination (Analytical NumPy + PyVista off-screen)
- Section 6: Markov Models & Viewpoint Prediction (Synthetic Camera-Orbiting Paths)
- Section 7: SIFT & SURF Feature Detection + Multi-Viewpoint Comparison
- Section 8: Deep Learning Inference (Custom ResNet18 Multi-View Soft Voting)
"""

from __future__ import annotations

import copy
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as T
from PIL import Image
from skimage.morphology import thin as skimage_thin

# Limit PyTorch CPU intra-op threads to prevent CPU throttling on Streamlit Cloud
try:
    torch.set_num_threads(1)
except Exception:  # pragma: no cover
    pass

try:
    import open3d as o3d

    OPEN3D_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - lightweight cloud mode
    o3d = None  # type: ignore[assignment]
    OPEN3D_AVAILABLE = False

try:
    import pyvista as pv

    PYVISTA_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - lightweight cloud mode
    pv = None  # type: ignore[assignment]
    PYVISTA_AVAILABLE = False

# Re-export Phase 2 dataset utilities for convenient backend access
from src.data.loader import (
    SimplePointCloud,
    SimpleTriangleMesh,
    build_triangle_mesh,
    extract_mesh_data,
    extract_unique_edges,
    get_mesh_stats,
    load_off_mesh,
    normalize_mesh,
)

# ---------------------------------------------------------------------------
# Transparent SURF availability check (never fake SURF)
# ---------------------------------------------------------------------------
try:
    import mahotas
    from mahotas.features import surf as mahotas_surf

    SURF_AVAILABLE: bool = True
    SURF_STATUS_MESSAGE: str = (
        f"SURF is available via mahotas {getattr(mahotas, '__version__', 'installed')}."
    )
except Exception as _mahotas_exc:  # pragma: no cover - environment-dependent
    mahotas = None  # type: ignore[assignment]
    mahotas_surf = None  # type: ignore[assignment]
    SURF_AVAILABLE = False
    SURF_STATUS_MESSAGE = (
        "SURF is unavailable in this environment: OpenCV removed patented SURF from modern "
        f"builds and optional 'mahotas' could not be imported ({_mahotas_exc}). "
        "SIFT (OpenCV) is fully operational; install a compatible mahotas wheel or C++ "
        "build toolchain to enable SURF."
    )


# =============================================================================
# === 2D MULTI-VIEW RENDERER ===
# =============================================================================

CANONICAL_VIEWPOINT_NAMES: tuple[str, ...] = (
    "Front",
    "Back",
    "Left",
    "Right",
    "Top",
    "Bottom",
)


def open3d_to_pyvista(mesh: o3d.geometry.TriangleMesh) -> pv.PolyData:
    """Convert an Open3D ``TriangleMesh`` into a PyVista ``PolyData`` without mutating input."""
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    tris = np.asarray(mesh.triangles, dtype=np.int64).copy()
    if verts.size == 0 or tris.size == 0:
        raise ValueError("Cannot convert an empty Open3D mesh to PyVista PolyData.")

    # PyVista face encoding: [3, i0, i1, i2, 3, j0, j1, j2, ...]
    prefix = np.full((len(tris), 1), 3, dtype=np.int64)
    pv_faces = np.hstack([prefix, tris]).ravel()
    return pv.PolyData(verts, pv_faces)


def get_canonical_camera(
    viewpoint: str,
    distance: float = 2.8,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return ``(camera_pos, focal_point, view_up)`` for one of the 6 canonical viewpoints."""
    if distance <= 0:
        raise ValueError(f"Camera distance must be positive, got {distance}.")

    key = viewpoint.strip().capitalize()
    focal = (0.0, 0.0, 0.0)
    mapping = {
        "Front": ((0.0, -distance, 0.0), focal, (0.0, 0.0, 1.0)),
        "Back": ((0.0, distance, 0.0), focal, (0.0, 0.0, 1.0)),
        "Left": ((-distance, 0.0, 0.0), focal, (0.0, 0.0, 1.0)),
        "Right": ((distance, 0.0, 0.0), focal, (0.0, 0.0, 1.0)),
        "Top": ((0.0, 0.0, distance), focal, (0.0, 1.0, 0.0)),
        "Bottom": ((0.0, 0.0, -distance), focal, (0.0, -1.0, 0.0)),
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported viewpoint '{viewpoint}'. Choose from {CANONICAL_VIEWPOINT_NAMES}."
        )
    return mapping[key]


def _safe_up_vector(
    cam_pos: np.ndarray,
    focal_point: np.ndarray,
    preferred_up: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[float, float, float]:
    """Ensure camera view-up is not collinear with the viewing direction."""
    view_dir = cam_pos - focal_point
    norm = float(np.linalg.norm(view_dir))
    if norm == 0.0:
        return preferred_up
    view_unit = view_dir / norm
    up_arr = np.asarray(preferred_up, dtype=np.float64)
    up_arr = up_arr / max(float(np.linalg.norm(up_arr)), 1e-12)
    if abs(float(np.dot(view_unit, up_arr))) > 0.99:
        # Pick an orthogonal fallback axis
        return (0.0, 0.0, 1.0) if abs(view_unit[2]) < 0.9 else (0.0, 1.0, 0.0)
    return (float(up_arr[0]), float(up_arr[1]), float(up_arr[2]))


def _background_to_rgb_uint8(background: str | tuple[int, int, int]) -> np.ndarray:
    """Convert common background specification to uint8 RGB triplet."""
    if isinstance(background, str):
        bg = background.strip().lower()
        if bg == "black":
            return np.array([0, 0, 0], dtype=np.uint8)
        if bg == "white":
            return np.array([255, 255, 255], dtype=np.uint8)
    if isinstance(background, (tuple, list)) and len(background) == 3:
        arr = np.asarray(background, dtype=np.float64)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return np.array([0, 0, 0], dtype=np.uint8)


def render_mesh_view(
    mesh: o3d.geometry.TriangleMesh,
    viewpoint: str = "Front",
    image_size: tuple[int, int] = (256, 256),
    color: str | tuple[float, float, float] = (0.72, 0.78, 0.88),
    background: str | tuple[int, int, int] = "black",
    camera_distance: float = 2.8,
    normalize: bool = True,
) -> dict[str, Any]:
    """Render an RGB image, grayscale image, and exact binary silhouette mask from an Open3D mesh.

    Operates strictly on a normalized copy when ``normalize=True`` so the input
    Open3D mesh is never mutated.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``viewpoint``, ``camera_position``, ``rgb`` (H, W, 3 uint8),
        ``grayscale`` (H, W uint8), and ``binary_mask`` (H, W uint8 in {0, 255}).
    """
    working_mesh = normalize_mesh(mesh, center_method="centroid", target_scale=1.0) if normalize else copy.deepcopy(mesh)
    pv_mesh = open3d_to_pyvista(working_mesh)

    cam_pos, focal_point, view_up = get_canonical_camera(viewpoint, distance=camera_distance)

    pl = pv.Plotter(off_screen=True, window_size=[int(image_size[0]), int(image_size[1])])
    try:
        pl.set_background(background)
        pl.remove_all_lights()
        pl.add_mesh(
            pv_mesh,
            color=color,
            smooth_shading=True,
            ambient=0.25,
            diffuse=0.70,
            specular=0.35,
            specular_power=25.0,
        )

        # Primary key light offset from camera + subtle fill light for crisp 3D depth cues
        cam_vec = np.asarray(cam_pos, dtype=np.float64)
        up_vec = np.asarray(view_up, dtype=np.float64)
        right_vec = np.cross(up_vec, cam_vec)
        r_norm = float(np.linalg.norm(right_vec))
        right_unit = right_vec / r_norm if r_norm > 1e-8 else np.array([1.0, 0.0, 0.0])

        key_light_pos = cam_vec + 0.9 * right_unit + 0.9 * up_vec
        fill_light_pos = cam_vec - 1.1 * right_unit - 0.5 * up_vec

        pl.add_light(
            pv.Light(
                position=tuple(key_light_pos.tolist()),
                focal_point=focal_point,
                color="white",
                intensity=0.95,
                light_type="scene light",
            )
        )
        pl.add_light(
            pv.Light(
                position=tuple(fill_light_pos.tolist()),
                focal_point=focal_point,
                color="white",
                intensity=0.35,
                light_type="scene light",
            )
        )

        pl.camera_position = [cam_pos, focal_point, view_up]
        raw_img = pl.screenshot(transparent_background=True, return_img=True)
    finally:
        pl.close()

    raw_arr = np.asarray(raw_img, dtype=np.uint8)
    if raw_arr.ndim == 3 and raw_arr.shape[2] == 4:
        alpha = raw_arr[:, :, 3]
        fg_mask = alpha > 0
        binary_mask = np.where(fg_mask, 255, 0).astype(np.uint8)

        bg_rgb = _background_to_rgb_uint8(background)
        alpha_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
        rgb = np.clip(
            np.round(raw_arr[:, :, :3].astype(np.float32) * alpha_f + bg_rgb.astype(np.float32) * (1.0 - alpha_f)),
            0,
            255,
        ).astype(np.uint8)
    else:
        rgb = raw_arr[:, :, :3].copy()
        gray_tmp = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        binary_mask = np.where(gray_tmp > 0, 255, 0).astype(np.uint8)

    grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    return {
        "viewpoint": viewpoint.strip().capitalize(),
        "camera_position": [cam_pos, focal_point, view_up],
        "rgb": rgb,
        "grayscale": grayscale,
        "binary_mask": binary_mask,
    }


def render_multiview_set(
    mesh: o3d.geometry.TriangleMesh,
    viewpoints: list[str] | tuple[str, ...] | None = None,
    image_size: tuple[int, int] = (256, 256),
    color: str | tuple[float, float, float] = (0.72, 0.78, 0.88),
    background: str | tuple[int, int, int] = "black",
    camera_distance: float = 2.8,
    normalize: bool = True,
) -> dict[str, dict[str, Any]]:
    """Render all requested viewpoints (default: all 6 canonical views) from an Open3D mesh."""
    target_views = tuple(viewpoints) if viewpoints is not None else CANONICAL_VIEWPOINT_NAMES
    # Normalize once on a copy so all 6 views share exact scale & centering
    prepared = normalize_mesh(mesh, center_method="centroid", target_scale=1.0) if normalize else copy.deepcopy(mesh)

    results: dict[str, dict[str, Any]] = {}
    for vp in target_views:
        rendered = render_mesh_view(
            prepared,
            viewpoint=vp,
            image_size=image_size,
            color=color,
            background=background,
            camera_distance=camera_distance,
            normalize=False,
        )
        results[rendered["viewpoint"]] = rendered
    return results


# =============================================================================
# === SECTION 1 & 2: MATHEMATICAL MORPHOLOGY ===
# =============================================================================

def _to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an RGB/BGR or 2D image cleanly to a 2D ``uint8`` grayscale array."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {arr.shape}.")

    if arr.dtype == np.bool_:
        return (arr.astype(np.uint8)) * 255
    if np.issubdtype(arr.dtype, np.floating):
        if arr.max() <= 1.0 and arr.min() >= 0.0:
            return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return arr.astype(np.uint8, copy=False)


def _to_binary_01(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Convert a 2D/RGB image or binary mask into a strict ``{0, 1}`` ``uint8`` array."""
    arr = np.asarray(image)
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8)
    if arr.ndim == 2 and arr.max() <= 1 and arr.min() >= 0 and np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.uint8, copy=True)
    gray = _to_grayscale_uint8(arr)
    _, binary_01 = cv2.threshold(gray, int(threshold), 1, cv2.THRESH_BINARY)
    return binary_01.astype(np.uint8)


def create_structuring_element(
    shape: str = "rect",
    kernel_size: int = 5,
) -> np.ndarray:
    """Create a 2D morphological structuring element.

    Parameters
    ----------
    shape : str
        One of ``'ones'``, ``'rect'``, ``'ellipse'``, ``'cross'``.
    kernel_size : int
        Positive integer size ``(k, k)``.
    """
    k = int(kernel_size)
    if k < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}.")

    s = shape.strip().lower()
    if s == "ones":
        return np.ones((k, k), dtype=np.uint8)
    if s == "rect":
        return cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    if s == "ellipse":
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if s == "cross":
        return cv2.getStructuringElement(cv2.MORPH_CROSS, (k, k))
    raise ValueError(f"Unsupported structuring element shape '{shape}'. Use 'ones', 'rect', 'ellipse', or 'cross'.")


def matrix_to_img(mat: np.ndarray) -> np.ndarray:
    """Map a ternary ``{0, 1, -1}`` matrix to displayable ``uint8`` (1=black, 0=white, -1=gray)."""
    arr = np.asarray(mat)
    img = np.full(arr.shape, 255, dtype=np.uint8)
    img[arr == 1] = 0
    img[arr == 0] = 255
    img[arr == -1] = 127
    return img


def apply_dilation(
    image: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ones",
    iterations: int = 1,
) -> np.ndarray:
    """Section 1: Apply morphological dilation on a binary, grayscale, or RGB image."""
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}.")
    kernel = create_structuring_element(shape=kernel_shape, kernel_size=kernel_size)
    src = np.asarray(image, dtype=np.uint8)
    return cv2.dilate(src, kernel, iterations=int(iterations))


def apply_erosion(
    image: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ones",
    iterations: int = 1,
) -> np.ndarray:
    """Section 1: Apply morphological erosion on a binary, grayscale, or RGB image."""
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}.")
    kernel = create_structuring_element(shape=kernel_shape, kernel_size=kernel_size)
    src = np.asarray(image, dtype=np.uint8)
    return cv2.erode(src, kernel, iterations=int(iterations))


def apply_basic_morphology(
    image: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ones",
    iterations: int = 1,
) -> dict[str, Any]:
    """Section 1 bundle: run dilation and erosion with shared structuring element."""
    arr = np.asarray(image)
    is_binary = arr.ndim == 2 and set(np.unique(arr).tolist()).issubset({0, 1, 255})
    input_mode = "binary" if is_binary else ("grayscale" if arr.ndim == 2 else "rgb")

    kernel = create_structuring_element(shape=kernel_shape, kernel_size=kernel_size)
    src = arr.astype(np.uint8)
    dilated = cv2.dilate(src, kernel, iterations=int(iterations))
    eroded = cv2.erode(src, kernel, iterations=int(iterations))
    return {
        "input_mode": input_mode,
        "kernel_shape": kernel_shape,
        "kernel_size": int(kernel_size),
        "iterations": int(iterations),
        "kernel": kernel,
        "original": src,
        "dilated": dilated,
        "eroded": eroded,
    }


def apply_hit_or_miss(
    binary_image: np.ndarray,
    kernel: np.ndarray | None = None,
    threshold: int = 127,
) -> dict[str, Any]:
    """Section 2 (Binary): Manual Hit-or-Miss transform via B1/B2 erosion intersection.

    Parameters
    ----------
    binary_image : np.ndarray
        Binary image/mask (values ``{0, 1}`` or ``{0, 255}``; grayscale inputs are
        binarized via ``threshold``).
    kernel : np.ndarray | None
        Ternary ``int8`` structuring element with ``1`` (foreground), ``0`` (background),
        and ``-1`` (don't care). Defaults to a 3x3 cross/corner pattern if omitted.
    """
    A = _to_binary_01(binary_image, threshold=threshold)
    if kernel is None:
        K = np.array(
            [
                [-1, 1, -1],
                [1, 1, 0],
                [-1, 0, -1],
            ],
            dtype=np.int8,
        )
    else:
        K = np.asarray(kernel, dtype=np.int8)
        if K.ndim != 2:
            raise ValueError(f"Hit-or-Miss kernel must be 2D, got shape {K.shape}.")
        if not set(np.unique(K).tolist()).issubset({-1, 0, 1}):
            raise ValueError("Hit-or-Miss kernel values must be in {-1, 0, 1}.")

    B1 = (K == 1).astype(np.uint8)
    B2 = (K == 0).astype(np.uint8)

    # If B1 or B2 has all zeros, handle cleanly without OpenCV empty-kernel error
    if B1.any():
        erosion_fg = cv2.erode(A, B1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        erosion_fg = np.ones_like(A, dtype=np.uint8)

    if B2.any():
        erosion_bg = cv2.erode((1 - A).astype(np.uint8), B2, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        erosion_bg = np.ones_like(A, dtype=np.uint8)

    hitmiss_01 = cv2.bitwise_and(erosion_fg, erosion_bg)

    return {
        "input_type": "binary",
        "binary_input": (A * 255).astype(np.uint8),
        "kernel": K,
        "B1": B1,
        "B2": B2,
        "hitmiss_01": hitmiss_01,
        "hitmiss_255": (hitmiss_01 * 255).astype(np.uint8),
        "num_matches": int(hitmiss_01.sum()),
    }


def apply_white_tophat(
    grayscale_image: np.ndarray,
    kernel_size: int = 15,
    kernel_shape: str = "rect",
) -> np.ndarray:
    """Section 2 (Grayscale): White Top-Hat transform (original minus opening)."""
    gray = _to_grayscale_uint8(grayscale_image)
    kernel = create_structuring_element(shape=kernel_shape, kernel_size=kernel_size)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)


def apply_black_hat(
    grayscale_image: np.ndarray,
    kernel_size: int = 15,
    kernel_shape: str = "rect",
) -> np.ndarray:
    """Section 2 (Grayscale): Black Top-Hat transform (closing minus original)."""
    gray = _to_grayscale_uint8(grayscale_image)
    kernel = create_structuring_element(shape=kernel_shape, kernel_size=kernel_size)
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)


def apply_thinning(
    binary_image: np.ndarray,
    threshold: int = 127,
    max_num_iter: int | None = None,
) -> np.ndarray:
    """Section 2 (Binary): Morphological thinning / skeletonization via scikit-image."""
    binary_01 = _to_binary_01(binary_image, threshold=threshold).astype(bool)
    thinned_bool = skimage_thin(binary_01, max_num_iter=max_num_iter)
    return (thinned_bool.astype(np.uint8)) * 255


def apply_thickening(
    binary_image: np.ndarray,
    threshold: int = 127,
    max_num_iter: int | None = None,
) -> np.ndarray:
    """Section 2 (Binary): Morphological thickening via dual inverse thinning."""
    binary_01 = _to_binary_01(binary_image, threshold=threshold).astype(bool)
    thickened_bool = ~skimage_thin(~binary_01, max_num_iter=max_num_iter)
    return (thickened_bool.astype(np.uint8)) * 255


def apply_advanced_morphology(
    grayscale_image: np.ndarray,
    binary_mask: np.ndarray | None = None,
    tophat_kernel_size: int = 15,
    tophat_kernel_shape: str = "rect",
    hitmiss_kernel: np.ndarray | None = None,
    threshold: int = 127,
    thin_max_iter: int | None = None,
) -> dict[str, Any]:
    """Section 2 bundle: clearly separates grayscale ops (Top-Hat/Black-Hat) from binary ops (Hit-or-Miss/Thin/Thicken)."""
    gray = _to_grayscale_uint8(grayscale_image)
    bin_source = binary_mask if binary_mask is not None else gray
    bin_255 = (_to_binary_01(bin_source, threshold=threshold) * 255).astype(np.uint8)

    white_tophat = apply_white_tophat(gray, kernel_size=tophat_kernel_size, kernel_shape=tophat_kernel_shape)
    black_hat = apply_black_hat(gray, kernel_size=tophat_kernel_size, kernel_shape=tophat_kernel_shape)
    hitmiss = apply_hit_or_miss(bin_255, kernel=hitmiss_kernel, threshold=threshold)
    thinned = apply_thinning(bin_255, threshold=threshold, max_num_iter=thin_max_iter)
    thickened = apply_thickening(bin_255, threshold=threshold, max_num_iter=thin_max_iter)

    return {
        "grayscale_input": gray,
        "binary_input": bin_255,
        "grayscale_ops": {
            "white_tophat": white_tophat,
            "black_hat": black_hat,
        },
        "binary_ops": {
            "hit_or_miss": hitmiss["hitmiss_255"],
            "hit_or_miss_matches": hitmiss["num_matches"],
            "hit_or_miss_kernel": hitmiss["kernel"],
            "thinning": thinned,
            "thickening": thickened,
        },
    }


# =============================================================================
# === SECTION 3: 3D PROCESSING (OPEN3D) ===
# =============================================================================

def compute_mesh_normals(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Return a deep copy of ``mesh`` with computed triangle and vertex normals."""
    mesh_copy = copy.deepcopy(mesh)
    if len(mesh_copy.vertices) == 0 or len(mesh_copy.triangles) == 0:
        raise ValueError("Cannot compute normals on an empty mesh.")
    mesh_copy.compute_triangle_normals()
    mesh_copy.compute_vertex_normals()
    return mesh_copy


def paint_mesh_uniform(
    mesh: o3d.geometry.TriangleMesh,
    rgb_color: tuple[float, float, float] = (1.0, 0.706, 0.0),
) -> o3d.geometry.TriangleMesh:
    """Return a deep copy of ``mesh`` painted with a uniform RGB color in ``[0, 1]``."""
    color_arr = np.asarray(rgb_color, dtype=np.float64)
    if color_arr.shape != (3,) or np.any(color_arr < 0.0) or np.any(color_arr > 1.0):
        raise ValueError(f"rgb_color must be a 3-tuple in [0, 1], got {rgb_color}.")
    mesh_copy = copy.deepcopy(mesh)
    mesh_copy.paint_uniform_color(color_arr.tolist())
    return mesh_copy


def sample_point_cloud_uniform(
    mesh: o3d.geometry.TriangleMesh,
    number_of_points: int = 2048,
    seed: int | None = 42,
) -> o3d.geometry.PointCloud:
    """Uniformly sample a point cloud from a deep copy of ``mesh`` (non-destructive)."""
    n_pts = int(number_of_points)
    if n_pts < 1:
        raise ValueError(f"number_of_points must be >= 1, got {number_of_points}.")
    mesh_copy = compute_mesh_normals(mesh)
    if OPEN3D_AVAILABLE and o3d is not None and isinstance(mesh_copy, o3d.geometry.TriangleMesh):
        if seed is not None and hasattr(o3d.utility, "random") and hasattr(o3d.utility.random, "seed"):
            o3d.utility.random.seed(int(seed))
        pcd = mesh_copy.sample_points_uniformly(number_of_points=n_pts)
    else:
        pcd = mesh_copy.sample_points_uniformly(number_of_points=n_pts, seed=seed)
    if not pcd.has_normals():
        pcd.estimate_normals()
    return pcd


def voxel_downsample_point_cloud(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float = 0.05,
) -> tuple[o3d.geometry.PointCloud, dict[str, Any]]:
    """Voxel-downsample a deep copy of ``pcd`` and return before/after statistics."""
    vs = float(voxel_size)
    if vs <= 0.0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}.")

    pcd_copy = copy.deepcopy(pcd)
    before_count = int(len(pcd_copy.points))
    if before_count == 0:
        raise ValueError("Cannot voxel-downsample an empty point cloud.")

    down_pcd = pcd_copy.voxel_down_sample(voxel_size=vs)
    after_count = int(len(down_pcd.points))
    reduction_ratio = 1.0 - (after_count / before_count)

    stats = {
        "voxel_size": vs,
        "before_points": before_count,
        "after_points": after_count,
        "reduction_ratio": float(reduction_ratio),
        "reduction_percent": round(float(reduction_ratio * 100.0), 2),
    }
    return down_pcd, stats


def simplify_mesh_quadric(
    mesh: o3d.geometry.TriangleMesh,
    target_number_of_triangles: int | None = None,
    reduction_ratio: float = 0.5,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Simplify a deep copy of ``mesh`` via quadric decimation and report before/after stats."""
    mesh_copy = compute_mesh_normals(mesh)
    before_stats = get_mesh_stats(mesh_copy)
    before_faces = before_stats["num_faces"]

    if target_number_of_triangles is None:
        if not (0.0 < reduction_ratio < 1.0):
            raise ValueError(f"reduction_ratio must be in (0, 1), got {reduction_ratio}.")
        target_tris = max(4, int(round(before_faces * (1.0 - reduction_ratio))))
    else:
        target_tris = max(4, int(target_number_of_triangles))

    simplified = mesh_copy.simplify_quadric_decimation(target_number_of_triangles=target_tris)
    simplified.remove_unreferenced_vertices()
    simplified.compute_triangle_normals()
    simplified.compute_vertex_normals()

    after_stats = get_mesh_stats(simplified)
    actual_reduction = 1.0 - (after_stats["num_faces"] / before_faces)

    comparison = {
        "target_triangles": target_tris,
        "before": {
            "num_vertices": before_stats["num_vertices"],
            "num_edges": before_stats["num_edges"],
            "num_faces": before_stats["num_faces"],
            "surface_area": before_stats["surface_area"],
        },
        "after": {
            "num_vertices": after_stats["num_vertices"],
            "num_edges": after_stats["num_edges"],
            "num_faces": after_stats["num_faces"],
            "surface_area": after_stats["surface_area"],
        },
        "triangle_reduction_percent": round(float(actual_reduction * 100.0), 2),
    }
    return simplified, comparison


def process_3d_pipeline(
    mesh: o3d.geometry.TriangleMesh,
    number_of_points: int = 2048,
    voxel_size: float = 0.05,
    simplification_ratio: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full Section 3 pipeline non-destructively on copies and compare before/after stats."""
    mesh_with_normals = compute_mesh_normals(mesh)
    pcd_uniform = sample_point_cloud_uniform(mesh_with_normals, number_of_points=number_of_points, seed=seed)
    pcd_downsampled, voxel_stats = voxel_downsample_point_cloud(pcd_uniform, voxel_size=voxel_size)
    simplified_mesh, simplification_stats = simplify_mesh_quadric(
        mesh_with_normals, reduction_ratio=simplification_ratio
    )
    return {
        "mesh_with_normals": mesh_with_normals,
        "point_cloud": pcd_uniform,
        "downsampled_point_cloud": pcd_downsampled,
        "simplified_mesh": simplified_mesh,
        "voxel_stats": voxel_stats,
        "simplification_stats": simplification_stats,
    }


# =============================================================================
# === SECTION 4: GEOMETRIC SHAPE ANALYSIS ===
# =============================================================================

def chain_face_vertices(
    face_edges: tuple[str, ...] | list[str],
    edges_map: dict[str, tuple[str, str]],
) -> list[str]:
    """Chain unordered edge names into an ordered closed vertex loop (from Section 4 Lab)."""
    segs = [edges_map[e] for e in face_edges]
    if len(segs) < 3:
        raise ValueError("A face requires at least 3 edges.")
    order = list(segs[0])
    remaining = segs[1:]
    while remaining:
        for seg in remaining:
            if seg[0] == order[-1]:
                order.append(seg[1])
                remaining.remove(seg)
                break
            if seg[1] == order[-1]:
                order.append(seg[0])
                remaining.remove(seg)
                break
        else:
            raise ValueError("Edges do not form a connected chain.")
    if order[0] != order[-1]:
        raise ValueError("Edges do not form a closed loop.")
    return order[:-1]


def generate_regular_ngon(
    n_sides: int = 6,
    radius: float = 10.0,
    center: tuple[float, float] = (0.0, 0.0),
    rotation_rad: float = 0.0,
) -> dict[str, np.ndarray]:
    """Vectorized parametric regular n-gon generator with translate, scale, and rotate."""
    n = int(n_sides)
    if n < 3:
        raise ValueError(f"A polygon requires at least 3 sides, got {n_sides}.")
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}.")

    idx = np.arange(n, dtype=np.int64)
    theta = (2.0 * np.pi * idx / n) + float(rotation_rad)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x = float(center[0]) + float(radius) * cos_t
    y = float(center[1]) + float(radius) * sin_t
    return {
        "i": idx,
        "theta": theta,
        "cos": cos_t,
        "sin": sin_t,
        "x": x,
        "y": y,
    }


def compute_edge_lengths(vertices: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Vectorized Euclidean lengths for an ``(E, 2)`` unique edge array."""
    verts = np.asarray(vertices, dtype=np.float64)
    edge_idx = np.asarray(edges, dtype=np.int64)
    if edge_idx.size == 0:
        return np.empty((0,), dtype=np.float64)
    diffs = verts[edge_idx[:, 1]] - verts[edge_idx[:, 0]]
    return np.linalg.norm(diffs, axis=1)


def compute_triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Vectorized triangle areas using 3D cross products: ``0.5 * ||(B - A) x (C - A)||``."""
    verts = np.asarray(vertices, dtype=np.float64)
    face_idx = np.asarray(faces, dtype=np.int64)
    if face_idx.size == 0:
        return np.empty((0,), dtype=np.float64)
    v0 = verts[face_idx[:, 0]]
    v1 = verts[face_idx[:, 1]]
    v2 = verts[face_idx[:, 2]]
    cross_prod = np.cross(v1 - v0, v2 - v0)
    return 0.5 * np.linalg.norm(cross_prod, axis=1)


def _distribution_summary(values: np.ndarray) -> dict[str, float]:
    """Compute descriptive summary statistics for a 1D numeric distribution."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"min": 0.0, "q25": 0.0, "median": 0.0, "mean": 0.0, "q75": 0.0, "max": 0.0, "std": 0.0}
    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "min": float(arr.min()),
        "q25": float(q25),
        "median": float(median),
        "mean": float(arr.mean()),
        "q75": float(q75),
        "max": float(arr.max()),
        "std": float(arr.std()),
    }


def analyze_mesh_geometry(
    mesh_or_vertices: o3d.geometry.TriangleMesh | np.ndarray,
    faces: np.ndarray | None = None,
) -> dict[str, Any]:
    """Section 4: Vectorized geometric shape analysis directly from mesh coordinates.

    Accepts either an Open3D ``TriangleMesh`` or ``(vertices, faces)`` NumPy arrays.
    """
    if hasattr(mesh_or_vertices, "vertices") and hasattr(mesh_or_vertices, "triangles"):
        extracted = extract_mesh_data(mesh_or_vertices)
        verts = extracted["vertices"]
        tris = extracted["faces"]
        edges = extracted["edges"]
    else:
        if faces is None:
            raise ValueError("When passing raw vertices, 'faces' must also be provided.")
        verts = np.asarray(mesh_or_vertices, dtype=np.float64)
        tris = np.asarray(faces, dtype=np.int64)
        if verts.size == 0 or tris.size == 0:
            raise ValueError("Vertices and faces must be non-empty.")
        edges = extract_unique_edges(tris)

    edge_lengths = compute_edge_lengths(verts, edges)
    triangle_areas = compute_triangle_areas(verts, tris)
    total_surface_area = float(triangle_areas.sum())

    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    bbox_dims = bbox_max - bbox_min
    centroid = verts.mean(axis=0)
    bounding_radius = float(np.linalg.norm(verts - centroid, axis=1).max())

    n_v = int(len(verts))
    n_e = int(len(edges))
    n_f = int(len(tris))

    return {
        "num_vertices": n_v,
        "num_edges": n_e,
        "num_faces": n_f,
        "euler_characteristic": n_v - n_e + n_f,
        "unique_edges": edges,
        "edge_lengths": edge_lengths,
        "edge_length_stats": _distribution_summary(edge_lengths),
        "triangle_areas": triangle_areas,
        "triangle_area_stats": _distribution_summary(triangle_areas),
        "total_surface_area": total_surface_area,
        "centroid": centroid.tolist(),
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "bbox_dimensions": {
            "width_x": float(bbox_dims[0]),
            "depth_y": float(bbox_dims[1]),
            "height_z": float(bbox_dims[2]),
        },
        "bbox_volume": float(np.prod(bbox_dims)),
        "bounding_radius": bounding_radius,
    }


# =============================================================================
# === SECTION 5: PHONG ILLUMINATION ===
# =============================================================================

def normalize_vector(v: np.ndarray | tuple[float, ...]) -> np.ndarray:
    """Normalize a 1D vector ``(3,)`` or batch of 2D vectors ``(N, 3)`` to unit length."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            return np.zeros_like(arr)
        return arr / norm
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms <= 1e-12, 1.0, norms)
    return np.where(norms <= 1e-12, 0.0, arr / safe_norms)


def phong_illumination_point(
    point: np.ndarray | tuple[float, float, float],
    normal: np.ndarray | tuple[float, float, float],
    cam_pos: np.ndarray | tuple[float, float, float],
    light_pos: np.ndarray | tuple[float, float, float],
    I_E: tuple[float, float, float] = (0.0, 0.0, 0.0),
    I_A: tuple[float, float, float] = (1.0, 1.0, 1.0),
    I_L: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ka: float = 0.2,
    kd: float = 0.7,
    ks: float = 0.8,
    shininess: float = 30.0,
) -> dict[str, Any]:
    """Analytical NumPy Phong Illumination solver at a single 3D surface point.

    Equation: ``I = I_E + ka * I_A + kd * max(N.L, 0) * I_L + ks * max(V.R, 0)^n * I_L``
    (Fixes the missing ``np`` in ``max(.dot(V, R), 0)`` from ``SEC_6.ipynb``.)
    """
    p = np.asarray(point, dtype=np.float64)
    N = normalize_vector(normal)
    L = normalize_vector(np.asarray(light_pos, dtype=np.float64) - p)
    V = normalize_vector(np.asarray(cam_pos, dtype=np.float64) - p)

    nl_raw = float(np.dot(N, L))
    R = 2.0 * nl_raw * N - L
    R = normalize_vector(R)

    N_dot_L = max(nl_raw, 0.0)
    V_dot_R = max(float(np.dot(V, R)), 0.0) if N_dot_L > 0.0 else 0.0

    ie_arr = np.asarray(I_E, dtype=np.float64)
    ia_arr = np.asarray(I_A, dtype=np.float64)
    il_arr = np.asarray(I_L, dtype=np.float64)

    emissive_term = ie_arr
    ambient_term = float(ka) * ia_arr
    diffuse_term = float(kd) * N_dot_L * il_arr
    specular_term = float(ks) * (V_dot_R ** float(shininess)) * il_arr
    total = emissive_term + ambient_term + diffuse_term + specular_term

    return {
        "N": N,
        "L": L,
        "V": V,
        "R": R,
        "N_dot_L": N_dot_L,
        "V_dot_R": V_dot_R,
        "emissive": emissive_term,
        "ambient": ambient_term,
        "diffuse": diffuse_term,
        "specular": specular_term,
        "total": total,
    }


def phong_illumination_batch(
    points: np.ndarray,
    normals: np.ndarray,
    cam_pos: np.ndarray | tuple[float, float, float],
    light_pos: np.ndarray | tuple[float, float, float],
    I_E: tuple[float, float, float] = (0.0, 0.0, 0.0),
    I_A: tuple[float, float, float] = (1.0, 1.0, 1.0),
    I_L: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ka: float = 0.2,
    kd: float = 0.7,
    ks: float = 0.8,
    shininess: float = 30.0,
) -> dict[str, np.ndarray]:
    """Vectorized analytical NumPy Phong Illumination solver for ``(N, 3)`` points & normals."""
    pts = np.asarray(points, dtype=np.float64)
    N = normalize_vector(normals)
    L = normalize_vector(np.asarray(light_pos, dtype=np.float64)[None, :] - pts)
    V = normalize_vector(np.asarray(cam_pos, dtype=np.float64)[None, :] - pts)

    nl_raw = np.sum(N * L, axis=1, keepdims=True)
    R = normalize_vector(2.0 * nl_raw * N - L)

    N_dot_L = np.maximum(nl_raw, 0.0)
    V_dot_R = np.where(N_dot_L > 0.0, np.maximum(np.sum(V * R, axis=1, keepdims=True), 0.0), 0.0)

    ie_arr = np.asarray(I_E, dtype=np.float64)[None, :]
    ia_arr = np.asarray(I_A, dtype=np.float64)[None, :]
    il_arr = np.asarray(I_L, dtype=np.float64)[None, :]

    emissive = np.broadcast_to(ie_arr, (len(pts), 3)).copy()
    ambient = np.broadcast_to(float(ka) * ia_arr, (len(pts), 3)).copy()
    diffuse = float(kd) * N_dot_L * il_arr
    specular = float(ks) * (V_dot_R ** float(shininess)) * il_arr
    total = emissive + ambient + diffuse + specular

    return {
        "emissive": emissive,
        "ambient": ambient,
        "diffuse": diffuse,
        "specular": specular,
        "total": total,
    }


def _prepare_pyvista_geometry(
    geometry: o3d.geometry.TriangleMesh | pv.PolyData | None,
    normalize: bool = True,
) -> pv.PolyData:
    """Prepare a PyVista PolyData from an Open3D/Simple mesh, PyVista mesh, or default unit sphere."""
    if not PYVISTA_AVAILABLE or pv is None:
        raise RuntimeError("PyVista is not installed in this environment; use render_mesh_view_phong_np instead.")
    if geometry is None:
        return pv.Sphere(radius=1.0, theta_resolution=90, phi_resolution=90)
    if hasattr(geometry, "vertices") and hasattr(geometry, "triangles"):
        mesh_copy = normalize_mesh(geometry, center_method="centroid", target_scale=1.0) if normalize else copy.deepcopy(geometry)
        return open3d_to_pyvista(mesh_copy)
    if isinstance(geometry, pv.PolyData):
        return geometry.copy(deep=True)
    raise TypeError(f"Unsupported geometry type '{type(geometry).__name__}'. Expected TriangleMesh, PyVista PolyData, or None.")


def render_phong_image(
    geometry: o3d.geometry.TriangleMesh | pv.PolyData | None = None,
    ka: float = 0.2,
    kd: float = 0.7,
    ks: float = 0.8,
    shininess: float = 30.0,
    color: str | tuple[float, float, float] = "royalblue",
    light_pos: tuple[float, float, float] = (-3.0, 1.0, 3.0),
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 3.5),
    focal_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    image_size: tuple[int, int] = (320, 320),
    background: str = "black",
    smooth_shading: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Render a single off-screen Phong-lit RGB image via PyVista with custom scene light."""
    pv_mesh = _prepare_pyvista_geometry(geometry, normalize=normalize)
    clamped_shininess = float(np.clip(shininess, 0.0, 128.0))  # PyVista/VTK valid range

    cam_arr = np.asarray(cam_pos, dtype=np.float64)
    focal_arr = np.asarray(focal_point, dtype=np.float64)
    up_vec = _safe_up_vector(cam_arr, focal_arr)

    pl = pv.Plotter(off_screen=True, window_size=[int(image_size[0]), int(image_size[1])])
    try:
        pl.set_background(background)
        pl.remove_all_lights()
        pl.add_mesh(
            pv_mesh,
            color=color,
            smooth_shading=smooth_shading,
            ambient=float(np.clip(ka, 0.0, 1.0)),
            diffuse=float(np.clip(kd, 0.0, 1.0)),
            specular=float(np.clip(ks, 0.0, 1.0)),
            specular_power=clamped_shininess,
        )
        pl.add_light(
            pv.Light(
                position=tuple(float(x) for x in light_pos),
                focal_point=tuple(float(x) for x in focal_point),
                color="white",
                light_type="scene light",
            )
        )
        pl.camera_position = [
            tuple(float(x) for x in cam_pos),
            tuple(float(x) for x in focal_point),
            up_vec,
        ]
        img = pl.screenshot(return_img=True)
    finally:
        pl.close()

    return np.asarray(img, dtype=np.uint8)[:, :, :3]


def render_phong_decomposition(
    geometry: o3d.geometry.TriangleMesh | pv.PolyData | None = None,
    ka: float = 0.2,
    kd: float = 0.7,
    ks: float = 0.8,
    shininess: float = 30.0,
    color: str | tuple[float, float, float] = "royalblue",
    light_pos: tuple[float, float, float] = (-3.0, 1.0, 3.0),
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 3.5),
    focal_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    image_size: tuple[int, int] = (320, 320),
    background: str = "black",
    smooth_shading: bool = True,
    normalize: bool = True,
) -> dict[str, np.ndarray]:
    """Render separate Ambient, Diffuse, Specular, and Combined Phong images off-screen."""
    pv_mesh = _prepare_pyvista_geometry(geometry, normalize=normalize)

    common = dict(
        geometry=pv_mesh,
        shininess=shininess,
        color=color,
        light_pos=light_pos,
        cam_pos=cam_pos,
        focal_point=focal_point,
        image_size=image_size,
        background=background,
        smooth_shading=smooth_shading,
        normalize=False,
    )

    return {
        "Ambient": render_phong_image(ka=ka, kd=0.0, ks=0.0, **common),
        "Diffuse": render_phong_image(ka=0.0, kd=kd, ks=0.0, **common),
        "Specular": render_phong_image(ka=0.0, kd=0.0, ks=ks, **common),
        "Combined": render_phong_image(ka=ka, kd=kd, ks=ks, **common),
    }


# =============================================================================
# === SECTION 6: MARKOV MODELS & VIEWPOINT PREDICTION ===
# =============================================================================

VIEWPOINT_STATES: list[str] = ["Front", "Back", "Left", "Right", "Top", "Bottom"]

# Controlled synthetic camera-orbiting transition prior around a static 3D CAD object.
# Models smooth horizontal 90-degree orbital sweeps (Front -> Right -> Back -> Left)
# interspersed with Top overview checks and occasional Bottom base inspections.
_SYNTHETIC_ORBIT_PRIOR = np.array(
    [
        # Front, Back,  Left,  Right, Top,   Bottom
        [0.08,  0.05,  0.27,  0.40,  0.16,  0.04],  # From Front
        [0.06,  0.08,  0.42,  0.24,  0.16,  0.04],  # From Back
        [0.42,  0.26,  0.08,  0.04,  0.15,  0.05],  # From Left
        [0.24,  0.42,  0.04,  0.08,  0.17,  0.05],  # From Right
        [0.35,  0.18,  0.18,  0.20,  0.05,  0.04],  # From Top
        [0.34,  0.18,  0.20,  0.20,  0.04,  0.04],  # From Bottom
    ],
    dtype=np.float64,
)

_VIEWPOINT_INSPECTION_EXPLANATIONS: dict[tuple[str, str], str] = {
    ("Front", "Right"): "Orbiting 90° clockwise from Front to Right exposes side-profile depth, leg/arm geometry, and foreshortened surfaces hidden head-on.",
    ("Front", "Left"): "Orbiting 90° counter-clockwise from Front to Left reveals lateral silhouette structure and checks left-right symmetry against the frontal view.",
    ("Front", "Top"): "Elevating from Front to Top reveals the object's overall 2D footprint, surface layout, and spatial compactness.",
    ("Right", "Back"): "Continuing the horizontal orbit from Right to Back uncovers rear panels, backrests, and structural supports occluded from the front.",
    ("Right", "Front"): "Returning from Right to Front re-anchors frontal semantic features after inspecting lateral depth.",
    ("Back", "Left"): "Continuing the orbit from Back to Left completes coverage of the opposite lateral profile to verify bilateral symmetry.",
    ("Back", "Right"): "Stepping from Back to Right cross-checks rear-to-side junctions and corner geometry.",
    ("Left", "Front"): "Completing the 360° horizontal orbit from Left back to Front closes the inspection loop and confirms frontal identity.",
    ("Left", "Back"): "Rotating from Left to Back inspects rear geometry and resolves occlusions behind the left profile.",
    ("Top", "Front"): "Descending from Top to Front pairs the top-down footprint with vertical height and frontal silhouette cues.",
    ("Top", "Right"): "Descending from Top to Right links overhead dimensions with lateral elevation and side-profile structure.",
    ("Bottom", "Front"): "Returning from Bottom to Front transitions from base/support inspection back to primary frontal recognition cues.",
}


def _describe_viewpoint_transition(current_state: str, next_state: str) -> str:
    """Return a concise 3D inspection explanation for a viewpoint transition."""
    if current_state == next_state:
        return (
            f"Staying on the {current_state} viewpoint allows closer re-examination of fine surface "
            "details, lighting cues, or keypoints before moving the camera."
        )
    if (current_state, next_state) in _VIEWPOINT_INSPECTION_EXPLANATIONS:
        return _VIEWPOINT_INSPECTION_EXPLANATIONS[(current_state, next_state)]
    if next_state == "Top":
        return (
            f"Transitioning from {current_state} to Top provides an overhead orthographic perspective "
            "that clarifies the object's footprint and horizontal symmetry."
        )
    if next_state == "Bottom":
        return (
            f"Transitioning from {current_state} to Bottom inspects underneath supports, base contacts, "
            "and underside geometry invisible from upper viewpoints."
        )
    return (
        f"Transitioning from {current_state} to {next_state} adds an orthogonal/complementary camera "
        "angle that reduces self-occlusion and disambiguates 3D shape structure."
    )


def generate_synthetic_viewpoint_sequences(
    num_sequences: int = 20,
    seq_length: int = 30,
    seed: int = 42,
    states: list[str] | None = None,
) -> dict[str, Any]:
    """Generate controlled synthetic camera-orbiting viewpoint sequences around a static 3D CAD model.

    IMPORTANT: These sequences are **controlled synthetic camera inspection paths**
    generated from a structured orbital prior around a static 3D object — they are
    **NOT** real-world physical object motion traces.

    Parameters
    ----------
    num_sequences : int
        Number of synthetic camera inspection sessions to generate (>= 1).
    seq_length : int
        Number of viewpoints per sequence (>= 2).
    seed : int
        Random seed for deterministic reproducibility.
    states : list[str] | None
        Ordered viewpoint state list. Defaults to ``VIEWPOINT_STATES``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``sequences`` (``list[list[str]]``), ``states``,
        ``num_sequences``, ``seq_length``, ``seed``, ``is_synthetic=True``,
        and explicit ``disclaimer`` metadata.
    """
    n_seq = int(num_sequences)
    s_len = int(seq_length)
    if n_seq < 1:
        raise ValueError(f"num_sequences must be >= 1, got {num_sequences}.")
    if s_len < 2:
        raise ValueError(f"seq_length must be >= 2 to form transitions, got {seq_length}.")

    state_list = list(states) if states is not None else list(VIEWPOINT_STATES)
    if state_list == VIEWPOINT_STATES:
        prior = _SYNTHETIC_ORBIT_PRIOR
    else:
        # Generic smooth ring prior for custom state spaces
        k = len(state_list)
        if k < 2:
            raise ValueError("State space must contain at least 2 states.")
        prior = np.full((k, k), 0.1 / max(k - 2, 1), dtype=np.float64)
        for i in range(k):
            prior[i, i] = 0.1
            prior[i, (i + 1) % k] = 0.55
            prior[i, (i - 1) % k] = 0.25
        prior = prior / prior.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(int(seed))
    k = len(state_list)
    sequences: list[list[str]] = []

    for _ in range(n_seq):
        # Start most inspection sessions on Front or another horizontal view
        if k == 6 and state_list == VIEWPOINT_STATES:
            curr = int(rng.choice(k, p=[0.40, 0.12, 0.16, 0.16, 0.10, 0.06]))
        else:
            curr = int(rng.integers(0, k))

        seq = [state_list[curr]]
        for _ in range(s_len - 1):
            curr = int(rng.choice(k, p=prior[curr]))
            seq.append(state_list[curr])
        sequences.append(seq)

    return {
        "sequences": sequences,
        "states": state_list,
        "num_sequences": n_seq,
        "seq_length": s_len,
        "total_transitions": n_seq * (s_len - 1),
        "seed": int(seed),
        "is_synthetic": True,
        "source": "synthetic_camera_orbit_prior",
        "disclaimer": (
            "Synthetic camera-orbiting inspection paths around a static 3D CAD model "
            "(NOT real-world physical motion)."
        ),
    }


def validate_transition_matrix(
    transition_matrix: np.ndarray | list[list[float]],
    states: list[str] | None = None,
    atol: float = 1e-6,
) -> np.ndarray:
    """Strictly validate a Markov transition probability matrix.

    Fixes the ``sec7.ipynb`` Cell 2 bug (which summed row 1 twice and only checked
    the grand total) by verifying:
    1. 2D square matrix matching ``len(states)``.
    2. All entries are finite and within ``[0.0, 1.0]``.
    3. **Every individual row** sums to ``1.0`` within ``atol``.
    """
    P = np.asarray(transition_matrix, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] == 0:
        raise ValueError(f"Transition matrix must be a non-empty square 2D array, got shape {P.shape}.")

    if states is not None and len(states) != P.shape[0]:
        raise ValueError(
            f"Transition matrix shape {P.shape} does not match state count ({len(states)})."
        )

    if not np.all(np.isfinite(P)):
        raise ValueError("Transition matrix contains NaN or infinite values.")

    if np.any(P < -atol) or np.any(P > 1.0 + atol):
        raise ValueError(
            f"Transition probabilities must lie in [0, 1]; found range [{P.min():.6f}, {P.max():.6f}]."
        )

    row_sums = P.sum(axis=1)
    invalid_rows = np.where(~np.isclose(row_sums, 1.0, atol=atol))[0]
    if len(invalid_rows) > 0:
        details = ", ".join(
            f"row {int(r)} ({states[int(r)] if states is not None else r}) sum={row_sums[int(r)]:.6f}"
            for r in invalid_rows
        )
        raise ValueError(f"Each transition matrix row must sum to 1.0 (atol={atol}): {details}.")

    return P


def compute_transition_counts(
    sequences: list[list[str]] | dict[str, Any],
    states: list[str] | None = None,
) -> np.ndarray:
    """Count pairwise transitions ``(s_t -> s_{t+1})`` into a ``(K, K)`` integer count matrix."""
    if isinstance(sequences, dict) and "sequences" in sequences:
        seq_list = sequences["sequences"]
        if states is None and "states" in sequences:
            states = sequences["states"]
    else:
        seq_list = sequences

    state_list = list(states) if states is not None else list(VIEWPOINT_STATES)
    state_to_idx = {s: i for i, s in enumerate(state_list)}
    k = len(state_list)
    counts = np.zeros((k, k), dtype=np.int64)

    for seq_idx, seq in enumerate(seq_list):
        if len(seq) < 2:
            continue
        for step_idx in range(len(seq) - 1):
            src = seq[step_idx]
            dst = seq[step_idx + 1]
            if src not in state_to_idx:
                raise ValueError(f"Unknown state '{src}' in sequence {seq_idx} at step {step_idx}.")
            if dst not in state_to_idx:
                raise ValueError(f"Unknown state '{dst}' in sequence {seq_idx} at step {step_idx + 1}.")
            counts[state_to_idx[src], state_to_idx[dst]] += 1

    return counts


def compute_transition_matrix(
    counts_or_sequences: np.ndarray | list[list[str]] | dict[str, Any],
    states: list[str] | None = None,
    laplace_smoothing: float = 0.0,
) -> np.ndarray:
    """Compute a strictly row-normalized Markov transition probability matrix.

    Accepts either a ``(K, K)`` transition count matrix OR raw viewpoint sequences
    (including the dictionary returned by ``generate_synthetic_viewpoint_sequences``).
    """
    state_list = list(states) if states is not None else list(VIEWPOINT_STATES)

    if isinstance(counts_or_sequences, dict) or (
        isinstance(counts_or_sequences, list)
        and len(counts_or_sequences) > 0
        and isinstance(counts_or_sequences[0], (list, tuple))
        and len(counts_or_sequences[0]) > 0
        and isinstance(counts_or_sequences[0][0], str)
    ):
        counts = compute_transition_counts(counts_or_sequences, states=state_list)
    else:
        counts = np.asarray(counts_or_sequences, dtype=np.float64)

    if counts.ndim != 2 or counts.shape[0] != counts.shape[1]:
        raise ValueError(f"Transition counts must be a square 2D array, got shape {counts.shape}.")
    if np.any(counts < 0):
        raise ValueError("Transition counts cannot be negative.")
    if laplace_smoothing < 0.0:
        raise ValueError(f"laplace_smoothing must be >= 0, got {laplace_smoothing}.")

    smoothed = counts.astype(np.float64) + float(laplace_smoothing)
    row_sums = smoothed.sum(axis=1, keepdims=True)
    zero_rows = np.where(row_sums.ravel() <= 0.0)[0]
    if len(zero_rows) > 0:
        bad = [state_list[int(r)] if int(r) < len(state_list) else str(r) for r in zero_rows]
        raise ValueError(
            f"States {bad} have zero outgoing transitions; provide more sequences or set laplace_smoothing > 0."
        )

    matrix = smoothed / row_sums
    return validate_transition_matrix(matrix, states=state_list)


def predict_next_viewpoint(
    current_state: str,
    transition_matrix: np.ndarray | list[list[float]],
    states: list[str] | None = None,
) -> dict[str, Any]:
    """Predict the most probable next viewpoint from ``current_state`` with full distribution.

    Returns the top predicted viewpoint, the complete probability distribution sorted
    descending, and a concise explanation of how transitioning to that viewpoint
    improves 3D object inspection.
    """
    state_list = list(states) if states is not None else list(VIEWPOINT_STATES)
    P = validate_transition_matrix(transition_matrix, states=state_list)

    if current_state not in state_list:
        raise ValueError(f"Unknown current_state '{current_state}'. Valid states: {state_list}.")

    idx = state_list.index(current_state)
    probs = P[idx]
    order = np.argsort(-probs, kind="stable")

    distribution = [
        {"viewpoint": state_list[int(j)], "probability": float(probs[int(j)])}
        for j in order
    ]
    top_view = distribution[0]["viewpoint"]
    top_prob = distribution[0]["probability"]

    return {
        "current_state": current_state,
        "most_probable_next": top_view,
        "top_probability": top_prob,
        "distribution": distribution,
        "explanation": _describe_viewpoint_transition(current_state, top_view),
    }


def forecast_viewpoint_sequence(
    start_state: str,
    steps: int,
    transition_matrix: np.ndarray | list[list[float]],
    states: list[str] | None = None,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Forecast a multi-step viewpoint sequence using a validated Markov chain.

    Clean, bug-free generalization of ``activity_forecast`` from ``sec7.ipynb``:
    samples strictly from ``transition_matrix[curr_idx]`` and multiplies exact
    transition probabilities (fixing the hardcoded probability mismatch bug in ``sec7.ipynb``).
    """
    n_steps = int(steps)
    if n_steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}.")

    state_list = list(states) if states is not None else list(VIEWPOINT_STATES)
    P = validate_transition_matrix(transition_matrix, states=state_list)

    if start_state not in state_list:
        raise ValueError(f"Unknown start_state '{start_state}'. Valid states: {state_list}.")

    rng = np.random.default_rng(seed)
    curr_idx = state_list.index(start_state)
    sequence = [start_state]
    transitions: list[dict[str, Any]] = []
    seq_prob = 1.0
    log_prob = 0.0

    for step_num in range(1, n_steps + 1):
        row_probs = P[curr_idx]
        next_idx = int(rng.choice(len(state_list), p=row_probs))
        step_prob = float(row_probs[next_idx])

        transitions.append(
            {
                "step": step_num,
                "from": state_list[curr_idx],
                "to": state_list[next_idx],
                "probability": step_prob,
            }
        )
        seq_prob *= step_prob
        log_prob += float(np.log(max(step_prob, 1e-300)))
        curr_idx = next_idx
        sequence.append(state_list[curr_idx])

    return {
        "start_state": start_state,
        "end_state": sequence[-1],
        "steps": n_steps,
        "sequence": sequence,
        "transitions": transitions,
        "sequence_probability": float(seq_prob),
        "log_probability": float(log_prob),
        "seed": seed,
    }


def transition_matrix_to_dataframe(
    transition_matrix: np.ndarray | list[list[float]],
    states: list[str] | None = None,
    round_decimals: int | None = 4,
) -> pd.DataFrame:
    """Convert a validated transition matrix into a heatmap-ready ``pd.DataFrame``."""
    state_list = list(states) if states is not None else list(VIEWPOINT_STATES)
    P = validate_transition_matrix(transition_matrix, states=state_list)
    df = pd.DataFrame(P, index=state_list, columns=state_list)
    df.index.name = "From Viewpoint"
    df.columns.name = "To Viewpoint"
    if round_decimals is not None:
        return df.round(int(round_decimals))
    return df


def build_viewpoint_markov_model(
    num_sequences: int = 20,
    seq_length: int = 30,
    seed: int = 42,
    laplace_smoothing: float = 0.0,
) -> dict[str, Any]:
    """Convenience builder returning synthetic camera sequences, counts, matrix, and heatmap DataFrame."""
    synth = generate_synthetic_viewpoint_sequences(
        num_sequences=num_sequences,
        seq_length=seq_length,
        seed=seed,
    )
    counts = compute_transition_counts(synth)
    matrix = compute_transition_matrix(counts, states=synth["states"], laplace_smoothing=laplace_smoothing)
    heatmap_df = transition_matrix_to_dataframe(matrix, states=synth["states"])
    return {
        "states": synth["states"],
        "is_synthetic": synth["is_synthetic"],
        "disclaimer": synth["disclaimer"],
        "sequences": synth["sequences"],
        "total_transitions": synth["total_transitions"],
        "transition_counts": counts,
        "transition_matrix": matrix,
        "heatmap_df": heatmap_df,
    }


# =============================================================================
# === SECTION 7: SIFT & SURF FEATURE DETECTION ===
# =============================================================================

def detect_sift_features(
    image: np.ndarray,
    contrast_threshold: float = 0.04,
    nfeatures: int = 0,
    edge_threshold: float = 10.0,
    sigma: float = 1.6,
) -> dict[str, Any]:
    """Detect SIFT keypoints and 128-D descriptors using OpenCV with rich keypoint rendering."""
    gray = _to_grayscale_uint8(image)
    sift = cv2.SIFT_create(
        nfeatures=int(nfeatures),
        contrastThreshold=float(contrast_threshold),
        edgeThreshold=float(edge_threshold),
        sigma=float(sigma),
    )
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    annotated = cv2.drawKeypoints(
        gray,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    responses = np.array([kp.response for kp in keypoints], dtype=np.float64) if keypoints else np.empty((0,))
    sizes = np.array([kp.size for kp in keypoints], dtype=np.float64) if keypoints else np.empty((0,))

    return {
        "algorithm": "SIFT",
        "available": True,
        "contrast_threshold": float(contrast_threshold),
        "nfeatures": int(nfeatures),
        "keypoints": keypoints,
        "descriptors": descriptors,
        "num_keypoints": len(keypoints),
        "descriptor_shape": tuple(descriptors.shape) if descriptors is not None else (0, 128),
        "mean_response": float(responses.mean()) if responses.size > 0 else 0.0,
        "mean_size": float(sizes.mean()) if sizes.size > 0 else 0.0,
        "annotated_image": annotated_rgb,
    }


def detect_surf_features(
    image: np.ndarray,
    nr_octaves: int = 4,
    nr_scales: int = 6,
    initial_step_size: int = 2,
    threshold: float = 0.1,
) -> dict[str, Any]:
    """Detect SURF keypoints via ``mahotas`` if available; otherwise report unavailability honestly.

    Never fakes SURF using SIFT/ORB if ``mahotas`` is not installed.
    """
    if not SURF_AVAILABLE or mahotas_surf is None:
        return {
            "algorithm": "SURF",
            "available": False,
            "status": SURF_STATUS_MESSAGE,
            "keypoints": None,
            "descriptors": None,
            "num_keypoints": 0,
            "descriptor_shape": None,
            "annotated_image": None,
        }

    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim == 3 and arr.shape[2] == 3:
        gray = mahotas.colors.rgb2grey(arr)
    else:
        gray = arr.astype(np.float64)

    points = mahotas_surf.surf(
        gray,
        nr_octaves=int(nr_octaves),
        nr_scales=int(nr_scales),
        initial_step_size=int(initial_step_size),
        threshold=float(threshold),
    )

    vis = cv2.cvtColor(_to_grayscale_uint8(arr), cv2.COLOR_GRAY2RGB)
    for pt in points:
        y, x = int(round(pt[0])), int(round(pt[1]))
        scale = max(2, int(round(pt[2] * 3)))
        cv2.circle(vis, (x, y), scale, (255, 50, 50), 1, lineType=cv2.LINE_AA)

    descriptors = points[:, 5:] if points.ndim == 2 and points.shape[1] > 5 else None
    return {
        "algorithm": "SURF",
        "available": True,
        "status": SURF_STATUS_MESSAGE,
        "keypoints": points,
        "descriptors": descriptors,
        "num_keypoints": int(len(points)),
        "descriptor_shape": tuple(descriptors.shape) if descriptors is not None else (0, 64),
        "annotated_image": vis,
    }


def match_sift_descriptors(
    des1: np.ndarray | None,
    des2: np.ndarray | None,
    ratio_thresh: float = 0.75,
) -> list[cv2.DMatch]:
    """Match two SIFT descriptor sets with Brute-Force L2 + Lowe's ratio test."""
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn_matches = bf.knnMatch(des1, des2, k=2)
    good_matches: list[cv2.DMatch] = []
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < float(ratio_thresh) * n.distance:
                good_matches.append(m)
    return good_matches


def compare_multiview_keypoints(
    views_dict: dict[str, dict[str, Any] | np.ndarray],
    contrast_threshold: float = 0.04,
    nfeatures: int = 0,
    include_surf: bool = True,
    ratio_thresh: float = 0.75,
) -> dict[str, Any]:
    """Run SIFT (and SURF if available) across multiple viewpoints and compute pairwise SIFT matches.

    Parameters
    ----------
    views_dict : dict[str, dict[str, Any] | np.ndarray]
        Mapping of ``viewpoint_name -> render_mesh_view(...) dict`` OR raw image ndarray.
    """
    per_view: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    view_names = list(views_dict.keys())

    for name, payload in views_dict.items():
        img = payload["grayscale"] if isinstance(payload, dict) and "grayscale" in payload else payload
        sift_res = detect_sift_features(
            img,
            contrast_threshold=contrast_threshold,
            nfeatures=nfeatures,
        )
        surf_res = detect_surf_features(img) if include_surf else None

        per_view[name] = {
            "sift": sift_res,
            "surf": surf_res,
        }
        summary_rows.append(
            {
                "viewpoint": name,
                "sift_keypoints": sift_res["num_keypoints"],
                "sift_mean_response": round(sift_res["mean_response"], 5),
                "surf_available": surf_res["available"] if surf_res is not None else False,
                "surf_keypoints": surf_res["num_keypoints"] if (surf_res is not None and surf_res["available"]) else None,
            }
        )

    # Pairwise SIFT match matrix across viewpoints
    pairwise_matches: dict[str, int] = {}
    for i in range(len(view_names)):
        for j in range(i + 1, len(view_names)):
            v1, v2 = view_names[i], view_names[j]
            d1 = per_view[v1]["sift"]["descriptors"]
            d2 = per_view[v2]["sift"]["descriptors"]
            matches = match_sift_descriptors(d1, d2, ratio_thresh=ratio_thresh)
            pairwise_matches[f"{v1} <-> {v2}"] = len(matches)

    return {
        "per_view": per_view,
        "summary": summary_rows,
        "pairwise_sift_matches": pairwise_matches,
        "surf_available": SURF_AVAILABLE,
        "surf_status": SURF_STATUS_MESSAGE,
    }


# =============================================================================
# === SECTION 8: DEEP LEARNING INFERENCE (RESNET18) ===
# =============================================================================

MODELNET10_CLASSES: list[str] = [
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet",
]

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class CustomModelNetResNet18(nn.Module):
    """Customized ResNet18 classifier for ModelNet10 multi-view 3D object recognition.

    Uses pure PyTorch + ``torchvision.models.resnet18`` (optional ImageNet weights
    as base feature extractor only — zero Hugging Face or pre-trained ModelNet10
    models) with a custom multi-layer classification head:
        ``Dropout(0.3) -> Linear(512, 256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.3) -> Linear(256, num_classes)``
    """

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        dropout_p: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.dropout_p = float(dropout_p)

        weights = tv_models.ResNet18_Weights.DEFAULT if self.pretrained else None
        self.backbone = tv_models.resnet18(weights=weights)
        in_features = int(self.backbone.fc.in_features)  # 512 for ResNet18

        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=self.dropout_p),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(256, self.num_classes),
        )

    def freeze_backbone(self) -> None:
        """Stage 1 fine-tuning: freeze all ResNet18 backbone layers; train custom head only."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def unfreeze_stage2(self, layers: tuple[str, ...] = ("layer3", "layer4")) -> None:
        """Stage 2 fine-tuning: keep early stem/layer1/layer2 frozen, unfreeze layer3, layer4, and custom head."""
        self.freeze_backbone()
        for layer_name in layers:
            module = getattr(self.backbone, layer_name, None)
            if module is None:
                raise ValueError(f"Backbone has no submodule named '{layer_name}'.")
            for param in module.parameters():
                param.requires_grad = True

    def unfreeze_all(self) -> None:
        """Unfreeze all backbone and head parameters (e.g., training from scratch)."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def count_parameters(self) -> dict[str, int]:
        """Return total, trainable, and frozen parameter counts for transparency."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        return {"total": int(total), "trainable": int(trainable), "frozen": int(frozen)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def get_inference_transform(image_size: int = 224) -> T.Compose:
    """Standard ImageNet-normalized evaluation transform matching Kaggle training."""
    size = int(image_size)
    return T.Compose(
        [
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_trained_classifier(
    checkpoint_path: str | Path = "checkpoints/best_resnet18.pth",
    device: str = "cpu",
) -> dict[str, Any]:
    """Load a trained ``CustomModelNetResNet18`` checkpoint safely.

    If ``checkpoint_path`` does not exist yet (e.g., before importing weights from
    Kaggle GPU), returns ``loaded=False`` and ``model=None`` with a clear status
    message — NEVER fabricates predictions or falls back to untrained weights.
    """
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        return {
            "loaded": False,
            "model": None,
            "class_names": list(MODELNET10_CLASSES),
            "checkpoint_path": str(ckpt_file),
            "metadata": {},
            "status": (
                f"Trained checkpoint not found at '{ckpt_file}'. "
                "Train the model on Kaggle GPU using kaggle_train_resnet18.ipynb and place "
                "'best_resnet18.pth' inside checkpoints/ to enable live 3D classification."
            ),
        }

    payload = torch.load(ckpt_file, map_location=torch.device(device), weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        class_names = list(payload.get("class_names", MODELNET10_CLASSES))
        arch_meta = dict(payload.get("architecture", {}))
        dropout_p = float(arch_meta.get("dropout_p", 0.3))
        metadata = {k: v for k, v in payload.items() if k != "model_state_dict"}
    else:
        state_dict = payload
        class_names = list(MODELNET10_CLASSES)
        dropout_p = 0.3
        metadata = {}

    model = CustomModelNetResNet18(
        num_classes=len(class_names),
        pretrained=False,  # Weights come strictly from our saved ModelNet10 checkpoint
        dropout_p=dropout_p,
    )
    model.load_state_dict(state_dict)
    model.to(torch.device(device))
    model.eval()

    return {
        "loaded": True,
        "model": model,
        "class_names": class_names,
        "checkpoint_path": str(ckpt_file),
        "metadata": metadata,
        "status": f"Loaded CustomModelNetResNet18 checkpoint from '{ckpt_file}' ({len(class_names)} classes).",
    }


def aggregate_multiview_soft_voting(
    view_logits: torch.Tensor | np.ndarray,
    class_names: list[str] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Aggregate per-view logits ``(V, C)`` via Multi-View Soft Voting (mean softmax probabilities)."""
    classes = list(class_names) if class_names is not None else list(MODELNET10_CLASSES)
    logits_tensor = (
        view_logits.detach().cpu().float()
        if isinstance(view_logits, torch.Tensor)
        else torch.as_tensor(view_logits, dtype=torch.float32)
    )
    if logits_tensor.ndim != 2:
        raise ValueError(f"Expected 2D view_logits of shape (V, C), got {tuple(logits_tensor.shape)}.")
    if logits_tensor.shape[1] != len(classes):
        raise ValueError(
            f"Logits class dimension ({logits_tensor.shape[1]}) does not match class_names ({len(classes)})."
        )

    per_view_probs = torch.softmax(logits_tensor, dim=-1)
    mean_probs = per_view_probs.mean(dim=0)

    k = min(int(top_k), len(classes))
    top_vals, top_idxs = torch.topk(mean_probs, k=k)
    top_predictions = [
        {"label": classes[int(idx)], "probability": float(val)}
        for val, idx in zip(top_vals.tolist(), top_idxs.tolist())
    ]

    pred_idx = int(top_idxs[0].item())
    all_probs = {classes[i]: float(mean_probs[i].item()) for i in range(len(classes))}

    return {
        "predicted_label": classes[pred_idx],
        "predicted_index": pred_idx,
        "confidence": float(mean_probs[pred_idx].item()),
        "top_5": top_predictions,
        "all_probabilities": all_probs,
        "per_view_probabilities": per_view_probs.numpy(),
    }


def predict_3d_object(
    mesh: o3d.geometry.TriangleMesh,
    model: nn.Module | None,
    class_names: list[str] | None = None,
    device: str = "cpu",
    image_size: int = 224,
) -> dict[str, Any]:
    """Classify a 3D Open3D mesh via 6-view off-screen rendering + Multi-View Soft Voting.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Input 3D mesh (rendered non-destructively via Phase 3 renderer).
    model : nn.Module | None
        Loaded ``CustomModelNetResNet18`` in eval mode. Raises ``ValueError`` if ``None``
        (never fabricates predictions when a trained checkpoint is absent).
    class_names : list[str] | None
        Ordered ModelNet10 class names.
    device : str
        Torch device string (default ``'cpu'`` locally).
    image_size : int
        Render & input resolution (default ``224`` matching ResNet18).
    """
    if model is None:
        raise ValueError(
            "Cannot run 3D object inference because no trained ResNet18 checkpoint is loaded."
        )

    classes = list(class_names) if class_names is not None else list(MODELNET10_CLASSES)
    rendered_views = render_multiview_set(
        mesh,
        viewpoints=CANONICAL_VIEWPOINT_NAMES,
        image_size=(int(image_size), int(image_size)),
        normalize=True,
    )

    transform = get_inference_transform(image_size=image_size)
    view_tensors: list[torch.Tensor] = []
    ordered_views = list(CANONICAL_VIEWPOINT_NAMES)
    for vp in ordered_views:
        pil_img = Image.fromarray(rendered_views[vp]["rgb"], mode="RGB")
        view_tensors.append(transform(pil_img))

    batch = torch.stack(view_tensors, dim=0).to(torch.device(device))

    model.eval()
    with torch.no_grad():
        logits = model(batch)

    voting = aggregate_multiview_soft_voting(logits, class_names=classes, top_k=5)

    per_view_summary: dict[str, dict[str, Any]] = {}
    for idx, vp in enumerate(ordered_views):
        vp_probs = voting["per_view_probabilities"][idx]
        best_i = int(np.argmax(vp_probs))
        per_view_summary[vp] = {
            "predicted_label": classes[best_i],
            "confidence": float(vp_probs[best_i]),
        }

    return {
        "predicted_label": voting["predicted_label"],
        "predicted_index": voting["predicted_index"],
        "confidence": voting["confidence"],
        "top_5": voting["top_5"],
        "all_probabilities": voting["all_probabilities"],
        "per_view_predictions": per_view_summary,
        "rendered_views": rendered_views,
    }


# =============================================================================
# === SECTION 9: 3D INSIGHT PRODUCTION ENGINES ===
# =============================================================================

PHONG_BASE_COLOR_RGB: np.ndarray = np.array([0.72, 0.78, 0.88], dtype=np.float32)

MORPHOLOGY_OPERATIONS: tuple[str, ...] = (
    "Dilation",
    "Erosion",
    "Hit-or-Miss",
    "Top-Hat",
    "Black-Hat",
    "Thinning",
    "Thickening",
)

VIEWPOINT_STATE_DESCRIPTIONS: dict[str, str] = {
    "Front": "Canonical frontal elevation (0, -d, 0) — captures primary silhouette and facade.",
    "Back": "Rear elevation (0, +d, 0) — reveals structural backing, supports, and symmetry.",
    "Left": "Left lateral profile (-d, 0, 0) — exposes depth profile, armrests, and overhang.",
    "Right": "Right lateral profile (+d, 0, 0) — confirms bilateral symmetry or asymmetry.",
    "Top": "Overhead plan view (0, 0, +d) — reveals footprint geometry and horizontal surfaces.",
    "Bottom": "Underside view (0, 0, -d) — exposes base supports, legs, and structural frame.",
}


def discover_sample_off_meshes(
    search_roots: tuple[str | Path, ...] = (
        "data/raw/ModelNet10",
        "kaggle_output/extracted/sample_modelnet10",
    ),
) -> dict[str, Path]:
    """Discover sample ModelNet10 ``.off`` meshes ordered cleanly by category and filename."""
    catalog: dict[str, Path] = {}
    seen_stems: set[str] = set()
    for root in search_roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for off_path in sorted(root_path.rglob("*.off")):
            # Derive category from parent folders (e.g. .../chair/test/chair_0001.off -> chair)
            parts = off_path.parts
            cat = off_path.parent.parent.name if off_path.parent.name in ("train", "test") else off_path.parent.name
            label = f"{cat} / {off_path.name}"
            key = f"{cat}/{off_path.stem}"
            if key not in seen_stems:
                seen_stems.add(key)
                catalog[label] = off_path
    return catalog


def load_off_from_bytes(raw_bytes: bytes, filename: str = "uploaded.off") -> o3d.geometry.TriangleMesh:
    """Load an uploaded ``.off`` file payload into a validated Open3D ``TriangleMesh``."""
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".off", delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(raw_bytes)
        return load_off_mesh(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _normalize_vertices_np(verts: np.ndarray) -> np.ndarray:
    centered = verts.astype(np.float32) - verts.astype(np.float32).mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    max_norm = float(norms.max()) if norms.size > 0 else 0.0
    if max_norm > 1e-8:
        centered = centered / max_norm
    return centered


def render_mesh_view_phong_np(
    mesh_or_verts: o3d.geometry.TriangleMesh | np.ndarray,
    faces: np.ndarray | None = None,
    viewpoint: str = "Front",
    image_size: int = 224,
    distance: float = 2.8,
    fov_deg: float = 40.0,
    ka: float = 0.25,
    kd: float = 0.70,
    ks: float = 0.35,
    shininess: float = 25.0,
    light_dir: tuple[float, float, float] | np.ndarray | None = None,
    surface_color: tuple[float, float, float] = (0.72, 0.78, 0.88),
    max_faces: int = 15000,
    normalize: bool = True,
    return_components: bool = False,
) -> dict[str, Any]:
    """Pure NumPy + OpenCV Painter's Algorithm Phong software renderer.

    Domain-matched to ``kaggle_train_3d_insight.ipynb`` when ``light_dir=None``
    (key + fill two-light studio setup), and supports interactive single-light
    direction + ambient/diffuse/specular/shininess decomposition when ``light_dir``
    is provided. Zero OpenGL / PyVista / Xvfb dependencies.
    """
    t0 = time.perf_counter()
    size = int(image_size)
    if hasattr(mesh_or_verts, "vertices") and hasattr(mesh_or_verts, "triangles"):
        verts = np.asarray(mesh_or_verts.vertices, dtype=np.float32)
        tris = np.asarray(mesh_or_verts.triangles, dtype=np.int32)
    else:
        verts = np.asarray(mesh_or_verts, dtype=np.float32)
        if faces is None:
            raise ValueError("faces must be provided when passing a raw vertex array.")
        tris = np.asarray(faces, dtype=np.int32)

    if normalize and verts.shape[0] > 0:
        verts = _normalize_vertices_np(verts)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        gray = np.zeros((size, size), dtype=np.uint8)
        return {
            "rgb": canvas,
            "grayscale": gray,
            "binary_mask": gray.copy(),
            "viewpoint": viewpoint,
            "render_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    cam_pos_t, focal_t, up_t = get_canonical_camera(viewpoint, distance=float(distance))
    cam_pos = np.asarray(cam_pos_t, dtype=np.float32)
    focal = np.asarray(focal_t, dtype=np.float32)
    up_hint = np.asarray(up_t, dtype=np.float32)

    forward = focal - cam_pos
    forward = forward / (np.linalg.norm(forward) + 1e-8)
    right = np.cross(forward, up_hint)
    r_norm = float(np.linalg.norm(right))
    right = (right / r_norm) if r_norm >= 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    true_up = np.cross(right, forward)
    true_up = true_up / (np.linalg.norm(true_up) + 1e-8)

    rel = verts - cam_pos[None, :]
    x_cam = rel @ right
    y_cam = rel @ true_up
    z_cam = rel @ forward

    f_px = (0.5 * size) / np.tan(np.deg2rad(float(fov_deg) * 0.5))
    z_safe = np.maximum(z_cam, 0.1)
    u = (f_px * (x_cam / z_safe) + 0.5 * size).astype(np.float32)
    v = (-f_px * (y_cam / z_safe) + 0.5 * size).astype(np.float32)

    f0, f1, f2 = tris[:, 0], tris[:, 1], tris[:, 2]
    v0, v1, v2 = verts[f0], verts[f1], verts[f2]
    depths = (z_cam[f0] + z_cam[f1] + z_cam[f2]) * (1.0 / 3.0)
    in_front = depths > 0.15
    if not np.any(in_front):
        gray = np.zeros((size, size), dtype=np.uint8)
        return {
            "rgb": canvas,
            "grayscale": gray,
            "binary_mask": gray.copy(),
            "viewpoint": viewpoint,
            "render_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if not np.all(in_front):
        f0, f1, f2 = f0[in_front], f1[in_front], f2[in_front]
        v0, v1, v2 = v0[in_front], v1[in_front], v2[in_front]
        depths = depths[in_front]

    tri_u0, tri_v0 = u[f0], v[f0]
    tri_u1, tri_v1 = u[f1], v[f1]
    tri_u2, tri_v2 = u[f2], v[f2]
    screen_area2 = np.abs(
        (tri_u1 - tri_u0) * (tri_v2 - tri_v0) - (tri_u2 - tri_u0) * (tri_v1 - tri_v0)
    )

    keep = screen_area2 >= 0.15
    if not np.any(keep):
        keep = np.ones_like(screen_area2, dtype=bool)
    if int(keep.sum()) > int(max_faces):
        valid_idx = np.flatnonzero(keep)
        top_local = np.argpartition(screen_area2[valid_idx], -int(max_faces))[-int(max_faces):]
        sel = valid_idx[top_local]
    else:
        sel = np.flatnonzero(keep)

    v0, v1, v2 = v0[sel], v1[sel], v2[sel]
    depths = depths[sel]
    tri_u0, tri_v0 = tri_u0[sel], tri_v0[sel]
    tri_u1, tri_v1 = tri_u1[sel], tri_v1[sel]
    tri_u2, tri_v2 = tri_u2[sel], tri_v2[sel]

    normals = np.cross(v1 - v0, v2 - v0)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)

    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    view_dir = cam_pos[None, :] - centroids
    view_dir = view_dir / np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)

    # Orient normals toward viewer to handle inconsistent ModelNet10 winding cleanly
    flip = (np.einsum("ij,ij->i", normals, view_dir) < 0.0).astype(np.float32)
    normals = normals * (1.0 - 2.0 * flip[:, None])

    base_col = np.asarray(surface_color, dtype=np.float32)
    ka_f, kd_f, ks_f, shin_f = float(ka), float(kd), float(ks), max(float(shininess), 1.0)

    if light_dir is None:
        # Exact 2-light studio configuration used during Kaggle training
        key_pos = cam_pos + 0.9 * right + 0.9 * true_up
        fill_pos = cam_pos - 1.1 * right - 0.5 * true_up
        key_dir = key_pos[None, :] - centroids
        key_dir = key_dir / np.maximum(np.linalg.norm(key_dir, axis=1, keepdims=True), 1e-8)
        fill_dir = fill_pos[None, :] - centroids
        fill_dir = fill_dir / np.maximum(np.linalg.norm(fill_dir, axis=1, keepdims=True), 1e-8)

        ndotl_key = np.clip(np.einsum("ij,ij->i", normals, key_dir), 0.0, 1.0)
        ndotl_fill = np.clip(np.einsum("ij,ij->i", normals, fill_dir), 0.0, 1.0)
        half_key = key_dir + view_dir
        half_key = half_key / np.maximum(np.linalg.norm(half_key, axis=1, keepdims=True), 1e-8)
        spec_key = np.power(np.clip(np.einsum("ij,ij->i", normals, half_key), 0.0, 1.0), shin_f)

        ambient_term = np.full(len(normals), ka_f, dtype=np.float32)
        diffuse_term = kd_f * (0.95 * ndotl_key + 0.35 * ndotl_fill)
        spec_term = ks_f * 0.95 * spec_key
    else:
        # Interactive single directional light in camera-aligned world coordinates
        ld = np.asarray(light_dir, dtype=np.float32)
        ld_norm = float(np.linalg.norm(ld))
        ld_unit = (ld / ld_norm) if ld_norm > 1e-8 else np.array([0.5, -0.7, 0.5], dtype=np.float32)
        ndotl = np.clip(np.einsum("ij,j->i", normals, ld_unit), 0.0, 1.0)
        half_vec = ld_unit[None, :] + view_dir
        half_vec = half_vec / np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-8)
        spec_val = np.power(np.clip(np.einsum("ij,ij->i", normals, half_vec), 0.0, 1.0), shin_f)

        ambient_term = np.full(len(normals), ka_f, dtype=np.float32)
        diffuse_term = kd_f * ndotl
        spec_term = ks_f * spec_val

    rgb_combined = np.clip(
        base_col[None, :] * (ambient_term + diffuse_term)[:, None] + spec_term[:, None],
        0.0,
        1.0,
    )
    rgb_u8 = (rgb_combined * 255.0).astype(np.uint8)

    order = np.argsort(-depths)
    pts = np.stack(
        [
            np.stack([tri_u0, tri_v0], axis=-1),
            np.stack([tri_u1, tri_v1], axis=-1),
            np.stack([tri_u2, tri_v2], axis=-1),
        ],
        axis=1,
    )
    pts_int = np.rint(pts[order]).astype(np.int32)
    colors_sorted = rgb_u8[order]

    for poly, col in zip(pts_int, colors_sorted):
        cv2.fillConvexPoly(canvas, poly, (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_AA)

    gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
    binary_mask = ((gray > 15).astype(np.uint8)) * 255

    result: dict[str, Any] = {
        "rgb": canvas,
        "grayscale": gray,
        "binary_mask": binary_mask,
        "viewpoint": viewpoint,
        "render_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if return_components:
        amb_canvas = np.zeros((size, size, 3), dtype=np.uint8)
        diff_canvas = np.zeros((size, size, 3), dtype=np.uint8)
        spec_canvas = np.zeros((size, size, 3), dtype=np.uint8)

        amb_u8 = (np.clip(base_col[None, :] * ambient_term[:, None], 0.0, 1.0) * 255.0).astype(np.uint8)[order]
        diff_u8 = (np.clip(base_col[None, :] * diffuse_term[:, None], 0.0, 1.0) * 255.0).astype(np.uint8)[order]
        spec_u8 = (np.clip(np.repeat(spec_term[:, None], 3, axis=1), 0.0, 1.0) * 255.0).astype(np.uint8)[order]

        for poly, ca, cd, cs in zip(pts_int, amb_u8, diff_u8, spec_u8):
            cv2.fillConvexPoly(amb_canvas, poly, (int(ca[0]), int(ca[1]), int(ca[2])), lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(diff_canvas, poly, (int(cd[0]), int(cd[1]), int(cd[2])), lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(spec_canvas, poly, (int(cs[0]), int(cs[1]), int(cs[2])), lineType=cv2.LINE_AA)

        result["ambient_rgb"] = amb_canvas
        result["diffuse_rgb"] = diff_canvas
        result["specular_rgb"] = spec_canvas

    return result


def render_multiview_phong_np(
    mesh: o3d.geometry.TriangleMesh,
    viewpoints: tuple[str, ...] | list[str] = CANONICAL_VIEWPOINT_NAMES,
    image_size: int = 224,
    **kwargs: Any,
) -> dict[str, dict[str, Any]]:
    """Render all canonical viewpoints using the fast pure NumPy + OpenCV Phong renderer."""
    verts = _normalize_vertices_np(np.asarray(mesh.vertices, dtype=np.float32))
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    views: dict[str, dict[str, Any]] = {}
    for vp in viewpoints:
        views[vp] = render_mesh_view_phong_np(
            verts,
            faces=tris,
            viewpoint=vp,
            image_size=image_size,
            normalize=False,
            **kwargs,
        )
    return views


def apply_morphology_operation(
    image: np.ndarray,
    operation: str,
    kernel_size: int = 5,
    kernel_shape: str = "rect",
    threshold: int = 30,
) -> dict[str, Any]:
    """Unified dispatcher for all 7 required morphological operations.

    Supports: ``Dilation``, ``Erosion``, ``Hit-or-Miss``, ``Top-Hat``,
    ``Black-Hat``, ``Thinning``, ``Thickening``.
    """
    ksize = int(kernel_size)
    if ksize < 3:
        ksize = 3
    if ksize % 2 == 0:
        ksize += 1

    gray = _to_grayscale_uint8(image)
    bin_255 = (_to_binary_01(gray, threshold=threshold) * 255).astype(np.uint8)
    op_key = operation.strip()

    extra: dict[str, Any] = {}
    if op_key == "Dilation":
        mode = "binary"
        inp = bin_255
        out = apply_dilation(bin_255, kernel_size=ksize, kernel_shape=kernel_shape)
    elif op_key == "Erosion":
        mode = "binary"
        inp = bin_255
        out = apply_erosion(bin_255, kernel_size=ksize, kernel_shape=kernel_shape)
    elif op_key == "Hit-or-Miss":
        mode = "binary"
        inp = bin_255
        # Upper-boundary / silhouette transition detector matching apply_hit_or_miss convention:
        # 1 = foreground, 0 = background, -1 = don't care
        hm_kernel = np.full((ksize, ksize), -1, dtype=np.int8)
        mid = ksize // 2
        hm_kernel[mid, mid] = 1
        hm_kernel[-1, mid] = 1
        hm_kernel[0, mid] = 0
        res = apply_hit_or_miss(bin_255, kernel=hm_kernel, threshold=threshold)
        out = res["hitmiss_255"]
        extra["num_matches"] = res["num_matches"]
    elif op_key == "Top-Hat":
        mode = "grayscale"
        inp = gray
        out = apply_white_tophat(gray, kernel_size=ksize, kernel_shape=kernel_shape)
    elif op_key == "Black-Hat":
        mode = "grayscale"
        inp = gray
        out = apply_black_hat(gray, kernel_size=ksize, kernel_shape=kernel_shape)
    elif op_key == "Thinning":
        mode = "binary"
        inp = bin_255
        # Scale iteration budget smoothly with kernel_size (larger kernel -> deeper skeletonization)
        max_iter = max(2, ksize) if ksize < 15 else None
        out = apply_thinning(bin_255, threshold=threshold, max_num_iter=max_iter)
        extra["max_iter"] = max_iter if max_iter is not None else "full skeleton"
    elif op_key == "Thickening":
        mode = "binary"
        inp = bin_255
        max_iter = max(1, ksize // 2)
        out = apply_thickening(bin_255, threshold=threshold, max_num_iter=max_iter)
        extra["max_iter"] = max_iter
    else:
        raise ValueError(f"Unsupported morphology operation '{operation}'. Choose from {MORPHOLOGY_OPERATIONS}.")

    fg_before = int((inp > 15).sum())
    fg_after = int((out > 15).sum())

    return {
        "operation": op_key,
        "mode": mode,
        "kernel_size": ksize,
        "kernel_shape": kernel_shape,
        "input_gray": gray,
        "input_binary": bin_255,
        "input_display": inp,
        "output": out,
        "foreground_before": fg_before,
        "foreground_after": fg_after,
        "delta_pixels": fg_after - fg_before,
        "extra": extra,
    }


def extract_and_match_viewpoints(
    img1: np.ndarray,
    img2: np.ndarray,
    view1_name: str = "Front",
    view2_name: str = "Right",
    contrast_threshold: float = 0.03,
    ratio_thresh: float = 0.75,
    max_draw: int = 40,
) -> dict[str, Any]:
    """Extract SIFT (with safe ORB fallback) keypoints on two viewpoints and match descriptors."""
    gray1 = _to_grayscale_uint8(img1)
    gray2 = _to_grayscale_uint8(img2)

    algorithm = "SIFT"
    try:
        detector = cv2.SIFT_create(contrastThreshold=float(contrast_threshold))
        kp1, des1 = detector.detectAndCompute(gray1, None)
        kp2, des2 = detector.detectAndCompute(gray2, None)
        norm_type = cv2.NORM_L2
    except Exception:
        algorithm = "ORB (Fallback)"
        detector = cv2.ORB_create(nfeatures=500)
        kp1, des1 = detector.detectAndCompute(gray1, None)
        kp2, des2 = detector.detectAndCompute(gray2, None)
        norm_type = cv2.NORM_HAMMING

    vis1 = cv2.cvtColor(
        cv2.drawKeypoints(gray1, kp1, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS),
        cv2.COLOR_BGR2RGB,
    )
    vis2 = cv2.cvtColor(
        cv2.drawKeypoints(gray2, kp2, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS),
        cv2.COLOR_BGR2RGB,
    )

    good_matches: list[cv2.DMatch] = []
    if des1 is not None and des2 is not None and len(des1) >= 2 and len(des2) >= 2:
        bf = cv2.BFMatcher(norm_type, crossCheck=False)
        knn = bf.knnMatch(des1, des2, k=2)
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < float(ratio_thresh) * pair[1].distance:
                good_matches.append(pair[0])
        good_matches.sort(key=lambda m: m.distance)

    drawn = cv2.drawMatches(
        cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGR),
        kp1,
        cv2.cvtColor(gray2, cv2.COLOR_GRAY2BGR),
        kp2,
        good_matches[: int(max_draw)],
        None,
        matchColor=(0, 229, 255),
        singlePointColor=(120, 140, 160),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    matches_rgb = cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)

    min_kp = min(len(kp1), len(kp2))
    match_ratio = (len(good_matches) / min_kp) if min_kp > 0 else 0.0
    mean_dist = float(np.mean([m.distance for m in good_matches])) if good_matches else 0.0

    return {
        "algorithm": algorithm,
        "view1_name": view1_name,
        "view2_name": view2_name,
        "num_kp1": len(kp1),
        "num_kp2": len(kp2),
        "descriptor_dim": int(des1.shape[1]) if des1 is not None else 0,
        "num_good_matches": len(good_matches),
        "match_ratio": round(match_ratio, 4),
        "mean_match_distance": round(mean_dist, 2),
        "vis1_rgb": vis1,
        "vis2_rgb": vis2,
        "matches_rgb": matches_rgb,
    }


# ---------------------------------------------------------------------------
# All 4 Trained 3D INSIGHT Model Architectures (Matching Kaggle Checkpoints)
# ---------------------------------------------------------------------------

class CustomCNN(nn.Module):
    """4-block CNN built from scratch with BatchNorm, ReLU, AdaptiveAvgPool, and Dropout."""

    def __init__(self, num_classes: int = 10, dropout_p: float = 0.30) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.dropout_p = float(dropout_p)

        def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(128, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class CustomModelNetMobileNetV3Small(nn.Module):
    """Customized MobileNetV3-Small classifier matching Kaggle ``best_mobilenetv3_small.pth``."""

    def __init__(self, num_classes: int = 10, pretrained: bool = False, dropout_p: float = 0.30) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.dropout_p = float(dropout_p)

        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if self.pretrained else None
        self.backbone = tv_models.mobilenet_v3_small(weights=weights)
        in_features = int(self.backbone.classifier[0].in_features)
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_p),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(256, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class CustomModelNetEfficientNetB0(nn.Module):
    """Customized EfficientNet-B0 classifier matching Kaggle ``best_efficientnet_b0.pth``."""

    def __init__(self, num_classes: int = 10, pretrained: bool = False, dropout_p: float = 0.30) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.dropout_p = float(dropout_p)

        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if self.pretrained else None
        self.backbone = tv_models.efficientnet_b0(weights=weights)
        in_features = int(self.backbone.classifier[1].in_features)
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_p),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(256, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "MobileNetV3_Small": {
        "display_name": "MobileNetV3_Small (Best — 92.84% Obj Acc, 4.25 MB)",
        "ckpt_file": "best_mobilenetv3_small.pth",
        "fallback_ckpt": "best_model.pth",
        "builder": lambda nc, dp: CustomModelNetMobileNetV3Small(num_classes=nc, pretrained=False, dropout_p=dp),
    },
    "ResNet18": {
        "display_name": "ResNet18 (92.62% Obj Acc, 43.23 MB)",
        "ckpt_file": "best_resnet18.pth",
        "fallback_ckpt": None,
        "builder": lambda nc, dp: CustomModelNetResNet18(num_classes=nc, pretrained=False, dropout_p=dp),
    },
    "EfficientNet_B0": {
        "display_name": "EfficientNet_B0 (91.96% Obj Acc, 16.85 MB)",
        "ckpt_file": "best_efficientnet_b0.pth",
        "fallback_ckpt": None,
        "builder": lambda nc, dp: CustomModelNetEfficientNetB0(num_classes=nc, pretrained=False, dropout_p=dp),
    },
    "CustomCNN": {
        "display_name": "CustomCNN — Scratch (89.76% Obj Acc, 4.64 MB)",
        "ckpt_file": "best_customcnn.pth",
        "fallback_ckpt": None,
        "builder": lambda nc, dp: CustomCNN(num_classes=nc, dropout_p=dp),
    },
}


def load_model_checkpoint(
    model_name: str = "MobileNetV3_Small",
    checkpoints_dir: str | Path = "checkpoints",
    device: str = "cpu",
) -> dict[str, Any]:
    """Load any of the 4 trained 3D INSIGHT models cleanly from ``checkpoints/``."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(MODEL_SPECS.keys())}.")

    spec = MODEL_SPECS[model_name]
    ckpt_dir = Path(checkpoints_dir)
    ckpt_path = ckpt_dir / spec["ckpt_file"]
    if not ckpt_path.exists() and spec.get("fallback_ckpt"):
        ckpt_path = ckpt_dir / spec["fallback_ckpt"]

    if not ckpt_path.exists():
        return {
            "loaded": False,
            "model": None,
            "model_name": model_name,
            "class_names": list(MODELNET10_CLASSES),
            "checkpoint_path": str(ckpt_path),
            "checkpoint_mb": 0.0,
            "total_params": 0,
            "metadata": {},
            "status": f"Checkpoint not found at '{ckpt_path}'.",
        }

    payload = torch.load(ckpt_path, map_location=torch.device(device), weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        class_names = list(payload.get("class_names", MODELNET10_CLASSES))
        arch_meta = dict(payload.get("architecture", {}))
        dropout_p = float(arch_meta.get("dropout_p", 0.30))
        metadata = {k: v for k, v in payload.items() if k != "model_state_dict"}
    else:
        state_dict = payload
        class_names = list(MODELNET10_CLASSES)
        dropout_p = 0.30
        metadata = {}

    model = spec["builder"](len(class_names), dropout_p)
    model.load_state_dict(state_dict)
    model.to(torch.device(device))
    model.eval()

    total_params = int(sum(p.numel() for p in model.parameters()))
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    return {
        "loaded": True,
        "model": model,
        "model_name": model_name,
        "class_names": class_names,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_mb": ckpt_mb,
        "total_params": total_params,
        "metadata": metadata,
        "status": f"Loaded {model_name} ({total_params / 1e6:.2f}M params, {ckpt_mb:.2f} MB) from '{ckpt_path}'.",
    }


def predict_3d_object_multimodel(
    mesh: o3d.geometry.TriangleMesh,
    model_bundle: dict[str, Any],
    device: str = "cpu",
    image_size: int = 224,
) -> dict[str, Any]:
    """Run 6-view Phong rendering + dual-level (View-Level & Object-Level) inference."""
    if not model_bundle or not model_bundle.get("loaded") or model_bundle.get("model") is None:
        raise ValueError("Cannot run inference: model checkpoint is not loaded.")

    model: nn.Module = model_bundle["model"]
    classes: list[str] = list(model_bundle.get("class_names", MODELNET10_CLASSES))
    ordered_views = list(CANONICAL_VIEWPOINT_NAMES)

    t_render0 = time.perf_counter()
    rendered_views = render_multiview_phong_np(
        mesh,
        viewpoints=ordered_views,
        image_size=int(image_size),
    )
    render_ms = (time.perf_counter() - t_render0) * 1000.0

    transform = get_inference_transform(image_size=int(image_size))
    view_tensors = [
        transform(Image.fromarray(rendered_views[vp]["rgb"], mode="RGB"))
        for vp in ordered_views
    ]
    batch = torch.stack(view_tensors, dim=0).to(torch.device(device))

    model.eval()
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        logits = model(batch)
    inference_total_ms = (time.perf_counter() - t_inf0) * 1000.0
    inference_per_view_ms = inference_total_ms / len(ordered_views)

    voting = aggregate_multiview_soft_voting(logits, class_names=classes, top_k=5)

    view_level_rows: list[dict[str, Any]] = []
    agree_count = 0
    for idx, vp in enumerate(ordered_views):
        vp_probs = voting["per_view_probabilities"][idx]
        order = np.argsort(-vp_probs)
        top1_i, top2_i = int(order[0]), int(order[1])
        pred_lbl = classes[top1_i]
        if pred_lbl == voting["predicted_label"]:
            agree_count += 1
        view_level_rows.append(
            {
                "viewpoint": vp,
                "predicted_label": pred_lbl,
                "confidence": float(vp_probs[top1_i]),
                "runner_up": classes[top2_i],
                "runner_up_conf": float(vp_probs[top2_i]),
                "agrees_with_object": pred_lbl == voting["predicted_label"],
            }
        )

    return {
        "model_name": model_bundle.get("model_name", "Unknown"),
        "object_prediction": {
            "predicted_label": voting["predicted_label"],
            "confidence": voting["confidence"],
            "consensus": f"{agree_count}/{len(ordered_views)} views agree",
            "agree_count": agree_count,
            "total_views": len(ordered_views),
            "top_5": voting["top_5"],
            "all_probabilities": voting["all_probabilities"],
        },
        "view_level_predictions": view_level_rows,
        "rendered_views": rendered_views,
        "timing": {
            "render_6views_ms": round(render_ms, 2),
            "inference_total_ms": round(inference_total_ms, 2),
            "inference_per_view_ms": round(inference_per_view_ms, 2),
            "end_to_end_ms": round(render_ms + inference_total_ms, 2),
        },
    }
