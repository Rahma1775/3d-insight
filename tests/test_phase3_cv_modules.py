"""Phase 3 Unit Tests — Core CV Modules & 2D View Renderer in backend.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import backend as bk
from src.data.downloader import create_local_dev_samples
from src.data.loader import load_off_mesh


@pytest.fixture(scope="module")
def sample_mesh(tmp_path_factory: pytest.TempPathFactory):
    """Load a synthetic chair mesh once for Phase 3 tests."""
    root = tmp_path_factory.mktemp("modelnet_phase3") / "ModelNet10"
    create_local_dev_samples(dataset_root=root, overwrite=True)
    return load_off_mesh(root / "chair" / "test" / "chair_0001.off")


@pytest.fixture(scope="module")
def sample_views(sample_mesh):
    """Render all 6 canonical views once (reused across morphology and SIFT/SURF tests)."""
    return bk.render_multiview_set(sample_mesh, image_size=(160, 160))


# ---------------------------------------------------------------------------
# 1. 2D Multi-View Renderer Tests (PyVista off-screen)
# ---------------------------------------------------------------------------

def test_multiview_renderer_renders_all_6_views_non_destructively(sample_mesh, sample_views) -> None:
    verts_before = np.asarray(sample_mesh.vertices).copy()
    single = bk.render_mesh_view(sample_mesh, viewpoint="Front", image_size=(128, 128))
    np.testing.assert_array_equal(np.asarray(sample_mesh.vertices), verts_before)

    assert single["rgb"].shape == (128, 128, 3)
    assert single["rgb"].dtype == np.uint8
    assert single["grayscale"].shape == (128, 128)
    assert single["binary_mask"].shape == (128, 128)
    assert set(np.unique(single["binary_mask"]).tolist()).issubset({0, 255})
    assert single["binary_mask"].sum() > 0  # object is visible

    assert tuple(sample_views.keys()) == bk.CANONICAL_VIEWPOINT_NAMES
    for vp, data in sample_views.items():
        assert data["rgb"].shape == (160, 160, 3)
        assert data["grayscale"].shape == (160, 160)
        assert data["binary_mask"].shape == (160, 160)
        assert int((data["binary_mask"] == 255).sum()) > 50


# ---------------------------------------------------------------------------
# 2. Section 1 & 2: Mathematical Morphology Tests
# ---------------------------------------------------------------------------

def test_section1_basic_morphology_dilation_and_erosion(sample_views) -> None:
    mask = sample_views["Front"]["binary_mask"]
    res = bk.apply_basic_morphology(mask, kernel_size=5, kernel_shape="rect", iterations=1)

    assert res["input_mode"] == "binary"
    assert res["dilated"].shape == mask.shape
    assert res["eroded"].shape == mask.shape
    # Dilation expands foreground pixels; erosion shrinks them
    assert int(res["dilated"].sum()) >= int(mask.sum()) >= int(res["eroded"].sum())

    # Structuring elements validation
    for shape in ("ones", "rect", "ellipse", "cross"):
        k = bk.create_structuring_element(shape=shape, kernel_size=7)
        assert k.shape == (7, 7)


def test_section2_hit_or_miss_exact_notebook_example() -> None:
    # Exact binary matrix A and ternary kernel from Sec_2.ipynb Cell 1
    A = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 0, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 0, 1, 1, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    kernel = np.array([[-1, -1, -1], [1, 0, 1]], dtype=np.int8)

    res = bk.apply_hit_or_miss(A, kernel=kernel)
    assert res["input_type"] == "binary"
    assert res["hitmiss_01"].shape == A.shape
    # Matches the horizontal [1, 0, 1] gaps at rows 2 and 3, col 4
    assert res["num_matches"] >= 2
    assert res["hitmiss_01"][2, 4] == 1
    assert res["hitmiss_01"][3, 4] == 1

    vis = bk.matrix_to_img(kernel)
    assert vis[0, 0] == 127 and vis[1, 0] == 0 and vis[1, 1] == 255


def test_section2_advanced_morphology_separates_grayscale_and_binary(sample_views) -> None:
    gray = sample_views["Front"]["grayscale"]
    mask = sample_views["Front"]["binary_mask"]

    adv = bk.apply_advanced_morphology(
        grayscale_image=gray,
        binary_mask=mask,
        tophat_kernel_size=15,
    )
    assert adv["grayscale_ops"]["white_tophat"].shape == gray.shape
    assert adv["grayscale_ops"]["black_hat"].shape == gray.shape
    assert adv["binary_ops"]["thinning"].shape == mask.shape
    assert adv["binary_ops"]["thickening"].shape == mask.shape
    assert adv["binary_ops"]["hit_or_miss"].shape == mask.shape

    # Thinning reduces foreground pixels; thickening expands or preserves them
    orig_fg = int((mask > 0).sum())
    thin_fg = int((adv["binary_ops"]["thinning"] > 0).sum())
    thick_fg = int((adv["binary_ops"]["thickening"] > 0).sum())
    assert 0 < thin_fg < orig_fg
    assert thick_fg >= orig_fg


# ---------------------------------------------------------------------------
# 3. Section 3: 3D Processing (Open3D — strictly on deep copies)
# ---------------------------------------------------------------------------

def test_section3_open3d_processing_is_non_destructive_and_computes_stats(sample_mesh) -> None:
    orig_verts = np.asarray(sample_mesh.vertices).copy()
    orig_tris = np.asarray(sample_mesh.triangles).copy()
    orig_has_colors = sample_mesh.has_vertex_colors()

    painted = bk.paint_mesh_uniform(sample_mesh, (1.0, 0.706, 0.0))
    assert painted.has_vertex_colors()
    assert sample_mesh.has_vertex_colors() == orig_has_colors

    pipe = bk.process_3d_pipeline(
        sample_mesh,
        number_of_points=1000,
        voxel_size=0.1,
        simplification_ratio=0.4,
        seed=42,
    )

    # Original mesh completely untouched
    np.testing.assert_array_equal(np.asarray(sample_mesh.vertices), orig_verts)
    np.testing.assert_array_equal(np.asarray(sample_mesh.triangles), orig_tris)

    assert pipe["mesh_with_normals"].has_vertex_normals()
    assert pipe["mesh_with_normals"].has_triangle_normals()
    assert len(pipe["point_cloud"].points) == 1000
    assert 0 < len(pipe["downsampled_point_cloud"].points) < 1000
    assert pipe["voxel_stats"]["before_points"] == 1000
    assert pipe["voxel_stats"]["after_points"] == len(pipe["downsampled_point_cloud"].points)
    assert pipe["voxel_stats"]["reduction_percent"] > 0.0

    simp_stats = pipe["simplification_stats"]
    assert simp_stats["before"]["num_faces"] == len(orig_tris)
    assert simp_stats["after"]["num_faces"] < simp_stats["before"]["num_faces"]
    assert simp_stats["triangle_reduction_percent"] > 0.0


# ---------------------------------------------------------------------------
# 4. Section 4: Geometric Shape Analysis (Vectorized NumPy)
# ---------------------------------------------------------------------------

def test_section4_geometric_analysis_matches_exact_cube_and_lab_helpers(sample_mesh) -> None:
    # Exact 2x2x2 cube: 8 vertices, 18 unique edges, 12 triangles, surface area = 24.0, volume = 8.0
    cube_verts = np.array(
        [
            [0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
            [0, 0, 2], [2, 0, 2], [2, 2, 2], [0, 2, 2],
        ],
        dtype=np.float64,
    )
    cube_faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    geo = bk.analyze_mesh_geometry(cube_verts, cube_faces)
    assert geo["num_vertices"] == 8
    assert geo["num_edges"] == 18
    assert geo["num_faces"] == 12
    assert geo["euler_characteristic"] == 2
    assert np.isclose(geo["total_surface_area"], 24.0, atol=1e-6)
    assert np.isclose(geo["bbox_volume"], 8.0, atol=1e-6)
    assert np.isclose(geo["edge_length_stats"]["min"], 2.0, atol=1e-6)
    assert np.isclose(geo["edge_length_stats"]["max"], np.sqrt(8.0), atol=1e-6)

    # Also works directly on Open3D mesh
    mesh_geo = bk.analyze_mesh_geometry(sample_mesh)
    assert mesh_geo["total_surface_area"] > 0.0
    assert len(mesh_geo["edge_lengths"]) == mesh_geo["num_edges"]
    assert len(mesh_geo["triangle_areas"]) == mesh_geo["num_faces"]

    # Regular n-gon helper (Sec4_Lab Exercise 2.1: N=6, R=10)
    hex_poly = bk.generate_regular_ngon(n_sides=6, radius=10.0)
    assert len(hex_poly["x"]) == 6
    assert np.isclose(hex_poly["x"][0], 10.0, atol=1e-6)
    assert np.isclose(hex_poly["y"][0], 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Section 5: Phong Illumination (Analytical NumPy + PyVista Off-Screen)
# ---------------------------------------------------------------------------

def test_section5_analytical_phong_matches_lecture_triangle_example() -> None:
    # Exact lecture triangle from SEC_6.ipynb Cell 15-17 (verifies np.dot bug is fixed)
    points = np.array([[0, 2, -2], [-1, -1, 1], [1, -1, 1]], dtype=float)
    centroid = points.mean(axis=0)
    normal = np.cross(points[1] - points[0], points[2] - points[0])  # (0, 6, 6)

    res = bk.phong_illumination_point(
        point=centroid,
        normal=normal,
        cam_pos=(0, 0, 4),
        light_pos=(0, 2, 1),
        I_E=(0.15, 0.15, 0.15),
        I_A=(0.0, 0.66, 0.66),
        I_L=(0.66, 0.66, 0.66),
        ka=0.5,
        kd=0.6,
        ks=0.4,
        shininess=10.0,
    )
    np.testing.assert_allclose(res["total"], [0.6122, 0.9422, 0.9422], atol=1e-3)

    # Vectorized batch solver must match single-point solver identically
    batch = bk.phong_illumination_batch(
        points=centroid[None, :],
        normals=normal[None, :],
        cam_pos=(0, 0, 4),
        light_pos=(0, 2, 1),
        I_E=(0.15, 0.15, 0.15),
        I_A=(0.0, 0.66, 0.66),
        I_L=(0.66, 0.66, 0.66),
        ka=0.5,
        kd=0.6,
        ks=0.4,
        shininess=10.0,
    )
    np.testing.assert_allclose(batch["total"][0], res["total"], atol=1e-10)


def test_section5_pyvista_phong_decomposition_renders_4_distinct_images(sample_mesh) -> None:
    decomp = bk.render_phong_decomposition(
        geometry=sample_mesh,
        ka=0.25,
        kd=0.70,
        ks=0.80,
        shininess=40.0,
        light_pos=(-3.0, 1.5, 3.0),
        cam_pos=(0.0, -3.0, 1.2),
        image_size=(160, 160),
    )
    assert set(decomp.keys()) == {"Ambient", "Diffuse", "Specular", "Combined"}
    for name, img in decomp.items():
        assert img.shape == (160, 160, 3)
        assert img.dtype == np.uint8
        assert img.max() > 0, f"{name} render unexpectedly all black"

    # Combined should differ from isolated Ambient-only render
    assert not np.array_equal(decomp["Ambient"], decomp["Combined"])


# ---------------------------------------------------------------------------
# 6. Section 7: SIFT & SURF Feature Detection + Multi-Viewpoint Comparison
# ---------------------------------------------------------------------------

def test_section7_sift_filtering_and_surf_transparent_status(sample_views) -> None:
    front_gray = sample_views["Front"]["grayscale"]

    sift_default = bk.detect_sift_features(front_gray, contrast_threshold=0.02)
    sift_strict = bk.detect_sift_features(front_gray, contrast_threshold=0.15)

    assert sift_default["available"] is True
    assert sift_default["num_keypoints"] > 0
    assert sift_default["descriptors"].shape == (sift_default["num_keypoints"], 128)
    assert sift_default["annotated_image"].shape == (160, 160, 3)
    # Higher contrastThreshold keeps equal or fewer keypoints
    assert sift_strict["num_keypoints"] <= sift_default["num_keypoints"]

    surf_res = bk.detect_surf_features(front_gray)
    assert surf_res["algorithm"] == "SURF"
    assert surf_res["available"] is bk.SURF_AVAILABLE
    assert isinstance(surf_res["status"], str) and len(surf_res["status"]) > 0
    if bk.SURF_AVAILABLE:
        assert surf_res["annotated_image"].shape == (160, 160, 3)
    else:
        # Must NEVER fake SURF when mahotas is absent
        assert surf_res["keypoints"] is None
        assert surf_res["num_keypoints"] == 0


def test_section7_multiview_keypoint_comparison(sample_views) -> None:
    subset = {k: sample_views[k] for k in ("Front", "Left", "Top")}
    comp = bk.compare_multiview_keypoints(subset, contrast_threshold=0.03)

    assert len(comp["summary"]) == 3
    assert set(comp["per_view"].keys()) == {"Front", "Left", "Top"}
    # 3 viewpoints -> 3 unique pairs
    assert len(comp["pairwise_sift_matches"]) == 3
    assert comp["surf_available"] is bk.SURF_AVAILABLE
