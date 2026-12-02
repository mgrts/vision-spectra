"""Tests for the low-rank adaptation experiment (run_lora_adaptation)."""

from __future__ import annotations

import math

import pytest
import timm
import torch
from torch import nn

from vision_spectra.experiments.run_lora_adaptation import (
    RESULT_FIELDS,
    AdaptationConfig,
    LoRALinear,
    _append_row,
    _done_keys,
    build_model_from_payload,
    count_trainable,
    evaluate,
    lr_factor,
    prepare_for_adaptation,
    train_adaptation,
    update_statistics,
)


def _tiny_vit(num_classes: int = 3) -> nn.Module:
    return timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=False,
        num_classes=num_classes,
        in_chans=3,
        img_size=28,
        patch_size=4,
        embed_dim=64,
        depth=2,
        num_heads=2,
        drop_path_rate=0.1,
    )


def _loader(n: int = 32, num_classes: int = 4):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 3, 28, 28, generator=g)
    y = torch.randint(0, num_classes, (n, 1), generator=g)  # MedMNIST-style (N, 1) labels
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=8)


class TestLoRALinear:
    def test_starts_as_the_base_layer(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(12, 20)
        layer = LoRALinear(base, rank=3)
        x = torch.randn(5, 7, 12)
        assert torch.allclose(layer(x), base(x))
        assert float(layer.delta().abs().max()) == 0.0
        trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
        assert trainable == {"lora_a", "lora_b"}

    def test_update_has_the_requested_rank(self) -> None:
        torch.manual_seed(0)
        layer = LoRALinear(nn.Linear(12, 20), rank=3)
        with torch.no_grad():
            layer.lora_b.normal_()
        delta = layer.delta()
        assert delta.shape == (20, 12)
        assert int(torch.linalg.matrix_rank(delta)) == 3
        x = torch.randn(4, 12)
        assert torch.allclose(layer(x), layer.base(x) + x @ delta.T, atol=1e-5)

    def test_rejects_rank_zero(self) -> None:
        with pytest.raises(ValueError):
            LoRALinear(nn.Linear(4, 4), rank=0)


class TestPrepare:
    def test_probe_trains_only_the_new_head(self) -> None:
        model = _tiny_vit()
        adapters = prepare_for_adaptation(model, num_classes=7, rank=0)
        assert adapters == []
        assert model.head.out_features == 7
        assert count_trainable(model) == 64 * 7 + 7

    def test_lora_adds_adapters_to_every_matrix(self) -> None:
        model = _tiny_vit()
        adapters = prepare_for_adaptation(model, num_classes=7, rank=2)
        assert len(adapters) == 2 * 4  # qkv, proj, fc1, fc2 in each of two blocks
        assert {name.rsplit(".", 1)[1] for name, _ in adapters} == {"qkv", "proj", "fc1", "fc2"}
        expected = sum(2 * (a.base.in_features + a.base.out_features) for _, a in adapters)
        assert count_trainable(model) == expected + 64 * 7 + 7
        # the frozen backbone still runs and the adapters start as a no-op
        assert model(torch.randn(2, 3, 28, 28)).shape == (2, 7)

    def test_full_trains_everything(self) -> None:
        model = _tiny_vit()
        assert prepare_for_adaptation(model, num_classes=7, rank=4, full=True) == []
        assert count_trainable(model) == sum(p.numel() for p in model.parameters())

    def test_payload_roundtrip(self) -> None:
        src = _tiny_vit()
        payload = {
            "state_dict": src.state_dict(),
            "num_classes": 3,
            "image_size": 28,
            "patch_size": 4,
            "embed_dim": 64,
            "depth": 2,
            "num_heads": 2,
        }
        rebuilt = build_model_from_payload(payload)
        x = torch.randn(2, 3, 28, 28)
        src.eval()
        rebuilt.eval()
        assert torch.allclose(src(x), rebuilt(x))


class TestTraining:
    def test_training_moves_adapters_and_leaves_the_base_untouched(self) -> None:
        torch.manual_seed(0)
        model = _tiny_vit()
        adapters = prepare_for_adaptation(model, num_classes=4, rank=2)
        before = {n: a.base.weight.clone() for n, a in adapters}
        cfg = AdaptationConfig("w192_path", 42, "bloodmnist", rank=2, epochs=2, warmup_epochs=1)
        out = train_adaptation(model, _loader(), cfg, torch.device("cpu"))
        assert out["total_steps"] == 8 and math.isfinite(out["train_loss_final"])
        for name, adapter in adapters:
            assert torch.equal(adapter.base.weight, before[name])
        assert any(float(a.lora_b.abs().max()) > 0 for _, a in adapters)
        stats = update_statistics(adapters)
        assert stats["delta_num_matrices"] == 2 * 6  # Q, K, V split out of the fused qkv
        assert 1.0 <= stats["delta_stable_rank_mean"] <= 2.0 + 1e-6
        assert stats["delta_head_enrichment_mean"] > 0 and stats["delta_rel_norm_mean"] > 0
        assert 0.0 <= evaluate(model, _loader(), torch.device("cpu")) <= 100.0

    def test_statistics_empty_without_adapters(self) -> None:
        assert update_statistics([]) == {}

    def test_lr_factor(self) -> None:
        assert lr_factor(0, 100, 10) == pytest.approx(0.1)
        assert lr_factor(9, 100, 10) == pytest.approx(1.0)
        assert lr_factor(10, 100, 10) == pytest.approx(1.0)
        assert lr_factor(99, 100, 10) < 0.01

    def test_config_labels(self) -> None:
        assert AdaptationConfig("b", 1, "bloodmnist", rank=0).mode == "probe"
        assert AdaptationConfig("b", 1, "bloodmnist", rank=8).label == "r8"
        assert AdaptationConfig("b", 1, "bloodmnist", rank=8, full=True).label == "full"


def test_results_csv_resume(tmp_path) -> None:
    path = tmp_path / "out" / "lora.csv"
    row = {k: "" for k in RESULT_FIELDS} | {
        "base_tag": "w192_path",
        "base_seed": 42,
        "dataset_name": "bloodmnist",
        "label": "r4",
        "epochs": 20,
        "test_accuracy": 90.0,
    }
    assert _done_keys(path) == set()
    _append_row(path, row)
    _append_row(path, row | {"label": "r0", "delta_stable_rank_mean": ""})
    assert _done_keys(path) == {
        ("w192_path", "42", "bloodmnist", "r4", "20"),
        ("w192_path", "42", "bloodmnist", "r0", "20"),
    }
    assert path.read_text().splitlines()[0].split(",") == list(RESULT_FIELDS)
