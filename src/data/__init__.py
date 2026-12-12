"""Dataset pipeline package for ModelNet10 ingestion, loading, and indexing."""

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

__all__ = [
    "build_dataset_index",
    "create_local_dev_samples",
    "download_modelnet10",
    "extract_mesh_data",
    "extract_modelnet10_archive",
    "extract_unique_edges",
    "generate_dataset_summary",
    "get_mesh_stats",
    "load_off_mesh",
    "normalize_mesh",
    "save_dataset_summary_json",
    "select_gallery_samples",
]
