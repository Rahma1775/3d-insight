"""Phase 2 Unit Tests — Dataset Pipeline (Config, Downloader, Loader, Indexer)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.config import load_settings
from src.data.dataset_index import (
    build_dataset_index,
    generate_dataset_summary,
    save_dataset_summary_json,
    select_gallery_samples,
)
from src.data.downloader import (
    create_local_dev_samples,
    download_modelnet10,
    extract_modelnet10_archive,
)
from src.data.loader import (
    extract_mesh_data,
    extract_unique_edges,
    get_mesh_stats,
    load_off_mesh,
    normalize_mesh,
)

EXPECTED_CATEGORIES = [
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


@pytest.fixture()
def synthetic_dataset_root(tmp_path: Path) -> Path:
    """Create a fresh temporary 10-sample ModelNet10 dev dataset for isolated tests."""
    root = tmp_path / "ModelNet10"
    create_local_dev_samples(dataset_root=root, overwrite=True)
    return root


# ---------------------------------------------------------------------------
# 1. Configuration Tests (local & kaggle modes)
# ---------------------------------------------------------------------------

def test_settings_local_and_kaggle_modes() -> None:
    local_cfg = load_settings(env="local")
    kaggle_cfg = load_settings(env="kaggle")

    assert local_cfg["active_env"] == "local"
    assert kaggle_cfg["active_env"] == "kaggle"
    assert local_cfg["dataset"]["categories"] == EXPECTED_CATEGORIES
    assert len(local_cfg["dataset"]["categories"]) == 10

    # Local mode storage guardrails
    assert local_cfg["active_env_config"]["allow_full_download"] is False
    assert str(local_cfg["paths"]["dataset_root"]).replace("\\", "/").endswith("data/raw/ModelNet10")

    # Kaggle mode paths
    assert kaggle_cfg["active_env_config"]["allow_full_download"] is True
    assert "kaggle" in str(kaggle_cfg["paths"]["dataset_root"]).lower()
    assert "kaggle" in str(kaggle_cfg["paths"]["checkpoints_dir"]).lower()
    assert "kaggle" in str(kaggle_cfg["paths"]["outputs_dir"]).lower()


# ---------------------------------------------------------------------------
# 2. Downloader & Synthetic Local Sample Generator Tests
# ---------------------------------------------------------------------------

def test_local_download_guardrail_blocks_full_download() -> None:
    with pytest.raises(RuntimeError, match="disabled in 'local' mode"):
        download_modelnet10(env="local")


def test_create_local_dev_samples_generates_10_lightweight_meshes(tmp_path: Path) -> None:
    root = tmp_path / "ModelNet10"
    result = create_local_dev_samples(dataset_root=root, overwrite=True)

    assert result["total_files"] == 10
    assert len(result["created_files"]) == 10
    assert len(result["skipped_files"]) == 0
    # Must stay strictly well below 5 MB disk budget
    assert 0 < result["total_bytes"] < 5 * 1024 * 1024

    for cat in EXPECTED_CATEGORIES:
        sample_file = root / cat / "test" / f"{cat}_0001.off"
        assert sample_file.exists(), f"Missing synthetic sample for {cat}"

    # Second call with overwrite=False preserves existing files
    second = create_local_dev_samples(dataset_root=root, overwrite=False)
    assert len(second["created_files"]) == 0
    assert len(second["skipped_files"]) == 10


def test_extract_modelnet10_archive_skips_macosx(tmp_path: Path) -> None:
    archive_path = tmp_path / "ModelNet10.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("ModelNet10/chair/test/chair_0001.off", "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")
        zf.writestr("__MACOSX/ModelNet10/chair/test/._chair_0001.off", "junk")

    extracted = extract_modelnet10_archive(archive_path, tmp_path / "out")
    assert (extracted / "chair" / "test" / "chair_0001.off").exists()
    assert not (tmp_path / "out" / "__MACOSX").exists()


# ---------------------------------------------------------------------------
# 3. Robust Open3D `.off` Loader, Stats, and Non-Destructive Normalization
# ---------------------------------------------------------------------------

def test_load_all_10_synthetic_samples_with_open3d(synthetic_dataset_root: Path) -> None:
    for cat in EXPECTED_CATEGORIES:
        mesh_path = synthetic_dataset_root / cat / "test" / f"{cat}_0001.off"
        mesh = load_off_mesh(mesh_path)
        data = extract_mesh_data(mesh)
        stats = get_mesh_stats(mesh)

        assert data["vertices"].ndim == 2 and data["vertices"].shape[1] == 3
        assert data["faces"].ndim == 2 and data["faces"].shape[1] == 3
        assert data["edges"].ndim == 2 and data["edges"].shape[1] == 2
        assert stats["num_vertices"] == len(data["vertices"]) > 0
        assert stats["num_faces"] == len(data["faces"]) > 0
        assert stats["num_edges"] == len(data["edges"]) > 0
        assert stats["surface_area"] > 0.0
        assert stats["bounding_radius"] > 0.0
        assert mesh.has_vertex_normals()


def test_load_off_handles_glued_modelnet10_header_and_quads(tmp_path: Path) -> None:
    # Classic ModelNet10 header bug: "OFF8 6 0" with quad faces and comments
    glued_off = (
        "OFF8 6 0\n"
        "# unit cube with glued OFF header and quad faces\n"
        "0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
        "0 0 1\n1 0 1\n1 1 1\n0 1 1\n"
        "4 0 3 2 1\n"
        "4 4 5 6 7\n"
        "4 0 1 5 4\n"
        "4 2 3 7 6\n"
        "4 0 4 7 3\n"
        "4 1 2 6 5\n"
    )
    mesh_file = tmp_path / "glued_cube.off"
    mesh_file.write_text(glued_off, encoding="utf-8")
    original_bytes = mesh_file.read_bytes()

    mesh = load_off_mesh(mesh_file)
    stats = get_mesh_stats(mesh)

    # 8 vertices, 6 quads -> 12 triangles, 18 unique edges, Euler V - E + F = 2
    assert stats["num_vertices"] == 8
    assert stats["num_faces"] == 12
    assert stats["num_edges"] == 18
    assert stats["euler_characteristic"] == 2
    assert np.isclose(stats["surface_area"], 6.0, atol=1e-5)
    # Original file on disk must remain untouched
    assert mesh_file.read_bytes() == original_bytes


def test_load_off_rejects_empty_and_invalid_meshes(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.off"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_off_mesh(empty_file)

    zero_mesh = tmp_path / "zero.off"
    zero_mesh.write_text("OFF\n0 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_off_mesh(zero_mesh)

    nan_mesh = tmp_path / "nan.off"
    nan_mesh.write_text("OFF\n3 1 0\n0 0 0\nnan 0 0\n0 1 0\n3 0 1 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_off_mesh(nan_mesh)

    with pytest.raises(FileNotFoundError):
        load_off_mesh(tmp_path / "does_not_exist.off")


def test_normalize_mesh_preserves_original_and_scales_copy(synthetic_dataset_root: Path) -> None:
    chair_path = synthetic_dataset_root / "chair" / "test" / "chair_0001.off"
    original = load_off_mesh(chair_path)
    original_verts_before = np.asarray(original.vertices).copy()

    norm_centroid = normalize_mesh(original, center_method="centroid", target_scale=1.0)
    norm_bbox = normalize_mesh(original, center_method="bbox", target_scale=2.0)

    # Original mesh must NEVER be modified
    np.testing.assert_array_equal(np.asarray(original.vertices), original_verts_before)

    # Centroid-normalized copy: centroid at origin, max norm == 1.0
    v_c = np.asarray(norm_centroid.vertices)
    np.testing.assert_allclose(v_c.mean(axis=0), np.zeros(3), atol=1e-6)
    assert np.isclose(np.linalg.norm(v_c, axis=1).max(), 1.0, atol=1e-6)

    # BBox-normalized copy: bbox midpoint at origin, max norm == 2.0
    v_b = np.asarray(norm_bbox.vertices)
    bbox_mid = 0.5 * (v_b.min(axis=0) + v_b.max(axis=0))
    np.testing.assert_allclose(bbox_mid, np.zeros(3), atol=1e-6)
    assert np.isclose(np.linalg.norm(v_b, axis=1).max(), 2.0, atol=1e-6)


def test_extract_unique_edges_deduplicates_shared_edges() -> None:
    # Two triangles sharing edge (0, 2) -> 5 unique edges total
    faces = np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int64)
    edges = extract_unique_edges(faces)
    assert edges.shape == (5, 2)


# ---------------------------------------------------------------------------
# 4. Dataset Indexer, Split Separation, Summary & Gallery Selector Tests
# ---------------------------------------------------------------------------

def test_dataset_index_keeps_train_and_test_splits_separate(synthetic_dataset_root: Path) -> None:
    # Add 2 train samples to verify train/test separation without mixing
    for cat in ["chair", "table"]:
        train_dir = synthetic_dataset_root / cat / "train"
        train_dir.mkdir(parents=True, exist_ok=True)
        src_mesh = synthetic_dataset_root / cat / "test" / f"{cat}_0001.off"
        (train_dir / f"{cat}_train_0001.off").write_text(src_mesh.read_text(encoding="utf-8"), encoding="utf-8")

    index_df = build_dataset_index(dataset_root=synthetic_dataset_root)

    assert len(index_df) == 12
    assert set(index_df["split"].unique()) == {"train", "test"}
    assert (index_df["split"] == "train").sum() == 2
    assert (index_df["split"] == "test").sum() == 10

    train_paths = set(index_df.loc[index_df["split"] == "train", "filepath"])
    test_paths = set(index_df.loc[index_df["split"] == "test", "filepath"])
    assert train_paths.isdisjoint(test_paths)

    # Summary DataFrame and JSON persistence
    summary_df, summary_dict = generate_dataset_summary(index_df)
    assert len(summary_df) == 10
    assert summary_dict["splits"]["train"] == 2
    assert summary_dict["splits"]["test"] == 10
    assert summary_dict["total_meshes"] == 12
    assert summary_dict["categories_missing"] == []

    json_out = synthetic_dataset_root.parent / "dataset_summary.json"
    saved = save_dataset_summary_json(summary_dict, json_out)
    loaded_json = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded_json["total_meshes"] == 12
    assert loaded_json["splits"] == {"train": 2, "test": 10}


def test_select_gallery_samples_returns_exactly_10_from_single_split(synthetic_dataset_root: Path) -> None:
    index_df = build_dataset_index(dataset_root=synthetic_dataset_root)
    gallery_df = select_gallery_samples(index_df, preferred_split="test")

    assert len(gallery_df) == 10
    assert list(gallery_df["category"]) == EXPECTED_CATEGORIES
    assert set(gallery_df["split"].unique()) == {"test"}

    # Strictly requesting 'train' when only 'test' exists must fail (never silently mix splits)
    with pytest.raises(ValueError, match="missing categories in split 'train'"):
        select_gallery_samples(index_df, preferred_split="train", allow_fallback_split=False)
