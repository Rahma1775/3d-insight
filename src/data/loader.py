"""Robust ModelNet10 `.off` mesh loader, extractor, and normalizer using Open3D."""

from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import open3d as o3d

    OPEN3D_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - Streamlit Cloud lightweight mode
    o3d = None  # type: ignore[assignment]
    OPEN3D_AVAILABLE = False


class SimplePointCloud:
    """Lightweight pure-NumPy point cloud fallback when Open3D is not installed."""

    def __init__(self, points: np.ndarray, normals: np.ndarray | None = None) -> None:
        self.points = np.asarray(points, dtype=np.float64)
        self.normals = np.asarray(normals, dtype=np.float64) if normals is not None else np.empty((0, 3), dtype=np.float64)

    def has_normals(self) -> bool:
        return self.normals.shape == self.points.shape and len(self.points) > 0

    def estimate_normals(self) -> None:
        if len(self.points) > 0 and not self.has_normals():
            # Simple outward radial estimate from centroid
            centered = self.points - self.points.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(centered, axis=1, keepdims=True)
            self.normals = centered / np.maximum(norms, 1e-8)

    def voxel_down_sample(self, voxel_size: float) -> "SimplePointCloud":
        pts = np.asarray(self.points, dtype=np.float64)
        if len(pts) == 0:
            return SimplePointCloud(pts)
        keys = np.floor(pts / float(voxel_size)).astype(np.int64)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        n_voxels = int(inv.max()) + 1
        sums = np.zeros((n_voxels, 3), dtype=np.float64)
        counts = np.bincount(inv, minlength=n_voxels).astype(np.float64)
        np.add.at(sums, inv, pts)
        down_pts = sums / counts[:, None]
        return SimplePointCloud(down_pts)


class SimpleTriangleMesh:
    """Lightweight pure-NumPy triangle mesh fallback when Open3D is not installed."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64).copy()
        self.triangles = np.asarray(triangles, dtype=np.int32).copy()
        self.triangle_normals = np.empty((0, 3), dtype=np.float64)
        self.vertex_normals = np.empty((0, 3), dtype=np.float64)

    def compute_triangle_normals(self) -> None:
        if len(self.triangles) == 0:
            return
        v0 = self.vertices[self.triangles[:, 0]]
        v1 = self.vertices[self.triangles[:, 1]]
        v2 = self.vertices[self.triangles[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        self.triangle_normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)

    def compute_vertex_normals(self) -> None:
        self.compute_triangle_normals()
        vn = np.zeros_like(self.vertices, dtype=np.float64)
        for col in range(3):
            np.add.at(vn, self.triangles[:, col], self.triangle_normals)
        self.vertex_normals = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    def get_surface_area(self) -> float:
        if len(self.triangles) == 0:
            return 0.0
        v0 = self.vertices[self.triangles[:, 0]]
        v1 = self.vertices[self.triangles[:, 1]]
        v2 = self.vertices[self.triangles[:, 2]]
        return float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())

    def is_watertight(self) -> bool:
        if len(self.triangles) == 0:
            return False
        edges = np.vstack([
            self.triangles[:, [0, 1]],
            self.triangles[:, [1, 2]],
            self.triangles[:, [2, 0]],
        ])
        sorted_edges = np.sort(edges, axis=1)
        _, counts = np.unique(sorted_edges, axis=0, return_counts=True)
        return bool(np.all(counts == 2))

    def paint_uniform_color(self, color: list[float]) -> None:
        self._uniform_color = list(color)

    def sample_points_uniformly(self, number_of_points: int = 2048, seed: int | None = 42) -> SimplePointCloud:
        rng = np.random.default_rng(seed)
        v0 = self.vertices[self.triangles[:, 0]]
        v1 = self.vertices[self.triangles[:, 1]]
        v2 = self.vertices[self.triangles[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        total_area = float(areas.sum())
        probs = (areas / total_area) if total_area > 1e-12 else np.full(len(areas), 1.0 / len(areas))
        tri_idx = rng.choice(len(self.triangles), size=int(number_of_points), p=probs)
        r1 = np.sqrt(rng.random(int(number_of_points)))[:, None]
        r2 = rng.random(int(number_of_points))[:, None]
        pts = (1.0 - r1) * v0[tri_idx] + (r1 * (1.0 - r2)) * v1[tri_idx] + (r1 * r2) * v2[tri_idx]
        pcd = SimplePointCloud(pts)
        pcd.estimate_normals()
        return pcd

    def simplify_quadric_decimation(self, target_number_of_triangles: int) -> "SimpleTriangleMesh":
        n_target = max(1, min(int(target_number_of_triangles), len(self.triangles)))
        idx = np.linspace(0, len(self.triangles) - 1, n_target, dtype=np.int64)
        return SimpleTriangleMesh(self.vertices.copy(), self.triangles[idx].copy())

    def remove_unreferenced_vertices(self) -> None:
        if len(self.triangles) == 0:
            return
        used, inv = np.unique(self.triangles.ravel(), return_inverse=True)
        self.vertices = self.vertices[used]
        self.triangles = inv.reshape(-1, 3).astype(np.int32)


def build_triangle_mesh(vertices: np.ndarray, triangles: np.ndarray) -> Any:
    """Create an Open3D TriangleMesh if available, else a pure-NumPy SimpleTriangleMesh."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    if OPEN3D_AVAILABLE and o3d is not None:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        mesh.triangles = o3d.utility.Vector3iVector(tris)
        mesh.compute_vertex_normals()
        return mesh
    mesh = SimpleTriangleMesh(verts, tris)
    mesh.compute_vertex_normals()
    return mesh


def _parse_off_tokens(raw_text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse ASCII OFF text handling ModelNet10 header quirks and n-gon faces.

    Handles:
    - Standard header: ``OFF\\n<n_verts> <n_faces> <n_edges>``
    - ModelNet10 glued header: ``OFF123 456 0`` (no newline/space after ``OFF``)
    - Single-line header: ``OFF 123 456 0``
    - Blank lines and ``#`` comment lines
    - Triangular faces (``3 i j k``) and polygonal faces (fan-triangulated)
    """
    lines: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            lines.append(line)

    if not lines:
        raise ValueError("OFF file is empty.")

    first = lines[0]
    if not first.upper().startswith("OFF"):
        raise ValueError(f"Invalid OFF header: expected 'OFF', got '{first[:20]}'.")

    remainder = first[3:].strip()
    if remainder:
        header_parts = remainder.split()
        data_start = 1
    else:
        if len(lines) < 2:
            raise ValueError("OFF file missing vertex/face count line.")
        header_parts = lines[1].split()
        data_start = 2

    if len(header_parts) < 2:
        raise ValueError(f"Invalid OFF counts line: '{' '.join(header_parts)}'.")

    try:
        n_verts = int(header_parts[0])
        n_faces = int(header_parts[1])
    except ValueError as exc:
        raise ValueError(f"Non-integer OFF counts: '{' '.join(header_parts)}'.") from exc

    if n_verts <= 0 or n_faces <= 0:
        raise ValueError(f"Mesh must be non-empty (got {n_verts} vertices, {n_faces} faces).")

    if len(lines) < data_start + n_verts + n_faces:
        raise ValueError(
            f"Truncated OFF file: expected at least {data_start + n_verts + n_faces} lines, "
            f"found {len(lines)}."
        )

    # Parse vertices
    vert_lines = lines[data_start : data_start + n_verts]
    vertices = np.empty((n_verts, 3), dtype=np.float64)
    for idx, vline in enumerate(vert_lines):
        parts = vline.split()
        if len(parts) < 3:
            raise ValueError(f"Malformed vertex at index {idx}: '{vline}'.")
        vertices[idx] = (float(parts[0]), float(parts[1]), float(parts[2]))

    if not np.all(np.isfinite(vertices)):
        raise ValueError("Mesh contains NaN or infinite vertex coordinates.")

    # Parse faces (fan-triangulate polygons with >3 vertices)
    face_lines = lines[data_start + n_verts : data_start + n_verts + n_faces]
    triangles: list[tuple[int, int, int]] = []
    for fidx, fline in enumerate(face_lines):
        parts = fline.split()
        if not parts:
            continue
        k = int(parts[0])
        if k < 3 or len(parts) < k + 1:
            raise ValueError(f"Malformed face at index {fidx}: '{fline}'.")
        indices = [int(x) for x in parts[1 : k + 1]]
        if any(i < 0 or i >= n_verts for i in indices):
            raise ValueError(f"Face {fidx} contains out-of-range vertex index: {indices}.")
        for j in range(1, k - 1):
            triangles.append((indices[0], indices[j], indices[j + 1]))

    if not triangles:
        raise ValueError("OFF file yielded zero valid triangles.")

    return vertices, np.asarray(triangles, dtype=np.int32)


def _needs_header_sanitization(filepath: Path) -> bool:
    """Check whether an OFF file has a non-standard header (e.g. ``OFF123 456 0``)."""
    with filepath.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                return True
            return line != "OFF"
    return True


def load_off_mesh(filepath: str | Path) -> o3d.geometry.TriangleMesh:
    """Load and validate a ModelNet10 ``.off`` mesh as an Open3D ``TriangleMesh``.

    Automatically handles ModelNet10 ``OFF<V> <F> 0`` glued headers and polygonal
    faces without modifying the source file on disk.

    Parameters
    ----------
    filepath : str | Path
        Path to the ``.off`` mesh file.

    Returns
    -------
    o3d.geometry.TriangleMesh
        Validated Open3D mesh with computed vertex normals.

    Raises
    ------
    FileNotFoundError
        If ``filepath`` does not exist.
    ValueError
        If the file is empty, malformed, has non-finite coordinates, or yields
        zero vertices/triangles.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Mesh file is empty: {path}")

    mesh: Any
    if not OPEN3D_AVAILABLE or o3d is None:
        verts, tris = _parse_off_tokens(path.read_text(encoding="utf-8", errors="replace"))
        mesh = SimpleTriangleMesh(verts, tris)
    elif not _needs_header_sanitization(path):
        mesh = o3d.io.read_triangle_mesh(str(path))
        if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            # Fallback to robust parser in case of comments or n-gon formatting
            verts, tris = _parse_off_tokens(path.read_text(encoding="utf-8", errors="replace"))
            mesh = _build_sanitized_o3d_mesh(verts, tris)
    else:
        verts, tris = _parse_off_tokens(path.read_text(encoding="utf-8", errors="replace"))
        mesh = _build_sanitized_o3d_mesh(verts, tris)

    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    tris_np = np.asarray(mesh.triangles, dtype=np.int32)

    if verts_np.size == 0 or tris_np.size == 0:
        raise ValueError(f"Loaded mesh from '{path}' is empty (0 vertices or 0 triangles).")
    if not np.all(np.isfinite(verts_np)):
        raise ValueError(f"Loaded mesh from '{path}' contains non-finite vertex coordinates.")

    mesh.compute_vertex_normals()
    return mesh


def _build_sanitized_o3d_mesh(
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> o3d.geometry.TriangleMesh:
    """Write sanitized standard OFF to a temporary file and read via Open3D."""
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".off",
            encoding="utf-8",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write("OFF\n")
            tmp.write(f"{len(vertices)} {len(triangles)} 0\n")
            for v in vertices:
                tmp.write(f"{v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
            for t in triangles:
                tmp.write(f"3 {int(t[0])} {int(t[1])} {int(t[2])}\n")

        mesh = o3d.io.read_triangle_mesh(tmp_path)
        if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            # Direct Open3D construction safety fallback
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(vertices)
            mesh.triangles = o3d.utility.Vector3iVector(triangles)
        return mesh
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def extract_unique_edges(faces: np.ndarray) -> np.ndarray:
    """Extract sorted unique undirected edges ``(E, 2)`` from triangle faces ``(F, 3)``."""
    faces_arr = np.asarray(faces, dtype=np.int64)
    if faces_arr.ndim != 2 or faces_arr.shape[1] != 3:
        raise ValueError(f"Expected faces of shape (F, 3), got {faces_arr.shape}.")
    if len(faces_arr) == 0:
        return np.empty((0, 2), dtype=np.int64)

    e0 = faces_arr[:, [0, 1]]
    e1 = faces_arr[:, [1, 2]]
    e2 = faces_arr[:, [2, 0]]
    all_edges = np.vstack([e0, e1, e2])
    sorted_edges = np.sort(all_edges, axis=1)
    unique_edges = np.unique(sorted_edges, axis=0)
    return unique_edges


def extract_mesh_data(mesh: o3d.geometry.TriangleMesh) -> dict[str, np.ndarray]:
    """Extract independent NumPy copies of vertices, faces, and unique edges."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.triangles, dtype=np.int64).copy()
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Cannot extract data from an empty mesh.")
    edges = extract_unique_edges(faces)
    return {
        "vertices": vertices,
        "faces": faces,
        "edges": edges,
    }


def get_mesh_stats(mesh: o3d.geometry.TriangleMesh) -> dict[str, Any]:
    """Compute basic geometric and topological statistics for an Open3D mesh."""
    data = extract_mesh_data(mesh)
    verts = data["vertices"]
    faces = data["faces"]
    edges = data["edges"]

    centroid = verts.mean(axis=0)
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    bbox_extent = bbox_max - bbox_min
    bounding_radius = float(np.linalg.norm(verts - centroid, axis=1).max())
    surface_area = float(mesh.get_surface_area())

    n_v = int(len(verts))
    n_e = int(len(edges))
    n_f = int(len(faces))

    return {
        "num_vertices": n_v,
        "num_edges": n_e,
        "num_faces": n_f,
        "euler_characteristic": n_v - n_e + n_f,
        "surface_area": surface_area,
        "centroid": centroid.tolist(),
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "bbox_extent": bbox_extent.tolist(),
        "bounding_radius": bounding_radius,
        "is_watertight": bool(mesh.is_watertight()),
    }


def normalize_mesh(
    mesh: o3d.geometry.TriangleMesh,
    center_method: str = "centroid",
    target_scale: float = 1.0,
) -> o3d.geometry.TriangleMesh:
    """Return a centered and uniformly scaled COPY of ``mesh`` without modifying the original.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Input Open3D triangle mesh (left untouched).
    center_method : str
        ``'centroid'`` (subtract mean vertex position) or ``'bbox'`` (subtract
        bounding-box midpoint).
    target_scale : float
        Target maximum vertex distance from the origin (unit sphere = ``1.0``).

    Returns
    -------
    o3d.geometry.TriangleMesh
        Normalized deep copy of the input mesh.
    """
    if target_scale <= 0:
        raise ValueError(f"target_scale must be positive, got {target_scale}.")

    mesh_copy = copy.deepcopy(mesh)
    verts = np.asarray(mesh_copy.vertices, dtype=np.float64).copy()
    if len(verts) == 0:
        raise ValueError("Cannot normalize an empty mesh.")

    method = center_method.strip().lower()
    if method == "centroid":
        center = verts.mean(axis=0)
    elif method == "bbox":
        center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    else:
        raise ValueError(f"Unsupported center_method '{center_method}'. Use 'centroid' or 'bbox'.")

    centered = verts - center
    max_norm = float(np.linalg.norm(centered, axis=1).max())
    if max_norm <= 0.0:
        raise ValueError("Cannot normalize a degenerate mesh with zero spatial extent.")

    normalized_verts = (centered / max_norm) * float(target_scale)
    if OPEN3D_AVAILABLE and o3d is not None and isinstance(mesh_copy, o3d.geometry.TriangleMesh):
        mesh_copy.vertices = o3d.utility.Vector3dVector(normalized_verts)
    else:
        mesh_copy.vertices = normalized_verts
    mesh_copy.compute_vertex_normals()
    return mesh_copy
