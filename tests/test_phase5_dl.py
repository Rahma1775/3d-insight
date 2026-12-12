"""Phase 5 Unit Tests — Custom ResNet18 Architecture, Multi-View Soft Voting & Kaggle Notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import backend as bk
from src.data.downloader import create_local_dev_samples
from src.data.loader import load_off_mesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_NOTEBOOK_PATH = PROJECT_ROOT / "kaggle_train_resnet18.ipynb"


@pytest.fixture(scope="module")
def sample_mesh(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("modelnet_phase5") / "ModelNet10"
    create_local_dev_samples(dataset_root=root, overwrite=True)
    return load_off_mesh(root / "monitor" / "test" / "monitor_0001.off")


def test_custom_resnet18_head_architecture_exact_layers() -> None:
    model = bk.CustomModelNetResNet18(num_classes=10, pretrained=False, dropout_p=0.3)
    head = model.backbone.fc

    assert isinstance(head, nn.Sequential)
    assert len(head) == 6
    assert isinstance(head[0], nn.Dropout) and np.isclose(head[0].p, 0.3)
    assert isinstance(head[1], nn.Linear) and head[1].in_features == 512 and head[1].out_features == 256
    assert isinstance(head[2], nn.BatchNorm1d) and head[2].num_features == 256
    assert isinstance(head[3], nn.ReLU)
    assert isinstance(head[4], nn.Dropout) and np.isclose(head[4].p, 0.3)
    assert isinstance(head[5], nn.Linear) and head[5].in_features == 256 and head[5].out_features == 10


def test_two_stage_freeze_and_unfreeze_parameter_toggles() -> None:
    model = bk.CustomModelNetResNet18(num_classes=10, pretrained=False)

    # Full unfrozen baseline
    model.unfreeze_all()
    all_counts = model.count_parameters()
    assert all_counts["frozen"] == 0
    assert all_counts["trainable"] == all_counts["total"] > 11_000_000

    # Stage 1: freeze backbone, train custom head only
    model.freeze_backbone()
    s1_counts = model.count_parameters()
    head_params = sum(p.numel() for p in model.backbone.fc.parameters())
    assert s1_counts["trainable"] == head_params
    assert s1_counts["frozen"] == all_counts["total"] - head_params
    assert all(not p.requires_grad for p in model.backbone.layer1.parameters())
    assert all(not p.requires_grad for p in model.backbone.layer3.parameters())
    assert all(not p.requires_grad for p in model.backbone.layer4.parameters())
    assert all(p.requires_grad for p in model.backbone.fc.parameters())

    # Stage 2: unfreeze layer3 + layer4 + custom head; keep earlier layers frozen
    model.unfreeze_stage2(("layer3", "layer4"))
    s2_counts = model.count_parameters()
    assert s1_counts["trainable"] < s2_counts["trainable"] < all_counts["total"]
    assert all(not p.requires_grad for p in model.backbone.conv1.parameters())
    assert all(not p.requires_grad for p in model.backbone.layer1.parameters())
    assert all(not p.requires_grad for p in model.backbone.layer2.parameters())
    assert all(p.requires_grad for p in model.backbone.layer3.parameters())
    assert all(p.requires_grad for p in model.backbone.layer4.parameters())
    assert all(p.requires_grad for p in model.backbone.fc.parameters())


def test_dummy_forward_pass_output_shape() -> None:
    model = bk.CustomModelNetResNet18(num_classes=10, pretrained=False)
    model.eval()
    dummy_batch = torch.randn(6, 3, 224, 224)
    with torch.no_grad():
        logits = model(dummy_batch)
    assert logits.shape == (6, 10)
    assert torch.isfinite(logits).all()


def test_multiview_soft_voting_aggregation_exact_math() -> None:
    # 6 views strongly favoring class index 2 ('chair'), with 1 noisy view favoring class 5 ('monitor')
    logits = np.zeros((6, 10), dtype=np.float32)
    logits[:5, 2] = 6.0
    logits[5, 5] = 4.0

    result = bk.aggregate_multiview_soft_voting(logits, class_names=bk.MODELNET10_CLASSES, top_k=5)
    assert result["predicted_label"] == "chair"
    assert result["predicted_index"] == 2
    assert 0.5 < result["confidence"] <= 1.0
    assert len(result["top_5"]) == 5
    assert result["top_5"][0]["label"] == "chair"
    assert result["top_5"][1]["label"] == "monitor"
    assert np.isclose(sum(result["all_probabilities"].values()), 1.0, atol=1e-5)


def test_missing_checkpoint_handled_gracefully_without_faking_predictions(tmp_path: Path, sample_mesh) -> None:
    missing_ckpt = tmp_path / "does_not_exist_best_resnet18.pth"
    loaded = bk.load_trained_classifier(missing_ckpt, device="cpu")

    assert loaded["loaded"] is False
    assert loaded["model"] is None
    assert "not found" in loaded["status"].lower()

    # Calling predict_3d_object with model=None must raise (never fabricate predictions)
    with pytest.raises(ValueError, match="no trained ResNet18 checkpoint"):
        bk.predict_3d_object(sample_mesh, model=loaded["model"], class_names=loaded["class_names"])


def test_checkpoint_roundtrip_and_end_to_end_predict_3d_object(tmp_path: Path, sample_mesh) -> None:
    # Save a temporary untrained checkpoint to verify load_trained_classifier + predict_3d_object end-to-end
    temp_model = bk.CustomModelNetResNet18(num_classes=10, pretrained=False, dropout_p=0.3)
    ckpt_path = tmp_path / "best_resnet18.pth"
    torch.save(
        {
            "model_state_dict": temp_model.state_dict(),
            "class_names": bk.MODELNET10_CLASSES,
            "architecture": {"name": "CustomModelNetResNet18", "dropout_p": 0.3},
        },
        ckpt_path,
    )

    loaded = bk.load_trained_classifier(ckpt_path, device="cpu")
    assert loaded["loaded"] is True
    assert isinstance(loaded["model"], bk.CustomModelNetResNet18)
    assert loaded["class_names"] == bk.MODELNET10_CLASSES

    pred = bk.predict_3d_object(sample_mesh, model=loaded["model"], class_names=loaded["class_names"], device="cpu")
    assert pred["predicted_label"] in bk.MODELNET10_CLASSES
    assert 0.0 <= pred["confidence"] <= 1.0
    assert len(pred["top_5"]) == 5
    assert set(pred["rendered_views"].keys()) == set(bk.CANONICAL_VIEWPOINT_NAMES)
    assert set(pred["per_view_predictions"].keys()) == set(bk.CANONICAL_VIEWPOINT_NAMES)
    assert np.isclose(sum(pred["all_probabilities"].values()), 1.0, atol=1e-5)


def test_kaggle_notebook_json_validity_and_academic_compliance() -> None:
    assert KAGGLE_NOTEBOOK_PATH.exists(), f"Missing {KAGGLE_NOTEBOOK_PATH}"
    nb = json.loads(KAGGLE_NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 10

    full_code = []
    for idx, cell in enumerate(nb["cells"]):
        assert cell["cell_type"] in {"markdown", "code"}
        src = "".join(cell.get("source", []))
        if cell["cell_type"] == "code":
            # Every Python code cell must parse as valid Python syntax
            ast.parse(src, filename=f"kaggle_train_resnet18.ipynb:cell_{idx}")
            full_code.append(src)

    combined = "\n".join(full_code)
    # Academic compliance: ZERO Hugging Face imports, pure PyTorch + torchvision resnet18
    assert "transformers" not in combined
    assert "huggingface_hub" not in combined
    assert "CustomModelNetResNet18" in combined
    assert "CosineAnnealingLR" in combined
    assert "best_resnet18.pth" in combined
    assert "kaggle_export.zip" in combined
    assert "train_ids.isdisjoint(val_ids)" in combined
    assert "train_ids.isdisjoint(test_ids)" in combined
