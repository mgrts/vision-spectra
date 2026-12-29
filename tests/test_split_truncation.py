"""Rank truncation per matrix family (probe B5) against the existing truncation code."""

from __future__ import annotations

import numpy as np
import pytest
import timm
import torch

from vision_spectra.metrics import split_truncation as st
from vision_spectra.metrics.tail_truncation import (
    drop_top_singular_values,
    truncate_weight_matrix,
)


@pytest.fixture
def model() -> torch.nn.Module:
    torch.manual_seed(0)
    return timm.create_model(
        "vit_tiny_patch16_224", img_size=32, embed_dim=48, depth=2, num_heads=3, num_classes=5
    ).eval()


def _rank(weight: torch.Tensor) -> int:
    """Rank of a stored (single-precision) matrix, above its rounding noise."""
    s = torch.linalg.svdvals(weight.detach().double())
    return int((s > 1e-4 * s[0]).sum())


def _state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in model.state_dict().items()}


class TestDecomposition:
    def test_six_matrices_per_block_with_the_fused_matrix_split(self, model):
        matrices = st.decompose(model)
        assert len(matrices) == 12
        assert [m.family for m in matrices[:6]] == list(st.FAMILIES)
        qkv = model.blocks[0].attn.qkv.weight.detach().double().numpy()
        for i, matrix in enumerate(matrices[:3]):
            rebuilt = (matrix.u * matrix.s) @ matrix.vt
            assert np.allclose(rebuilt, qkv[i * 48 : (i + 1) * 48], atol=1e-10)
            assert matrix.parameter is model.blocks[0].attn.qkv.weight
        assert matrices[4].s.shape == (48,) and matrices[4].u.shape == (192, 48)

    def test_parity_with_tail_truncation_on_fixed_inputs(self, model):
        matrices = st.decompose(model)
        for matrix in (matrices[1], matrices[4], matrices[5]):
            weight = matrix.parameter.detach()[matrix.rows].double().numpy()
            n = len(matrix.s)
            for rank in (1, 7, 24, n):
                theirs, info = truncate_weight_matrix(
                    weight, retention_ratio=rank / n, mode="bulk"
                )
                assert info["truncated_rank"] == rank
                assert np.allclose(st.keep_top(matrix, rank), theirs, atol=1e-10)
            for count in (0, 1, 4, n + 5):
                theirs, _ = drop_top_singular_values(weight, count)
                assert np.allclose(st.drop_top(matrix, count), theirs, atol=1e-10)

    def test_rank_limits(self, model):
        matrix = st.decompose(model)[3]
        full = matrix.parameter.detach().double().numpy()
        assert np.allclose(st.keep_top(matrix, 10_000), full, atol=1e-10)
        assert np.linalg.matrix_rank(st.keep_top(matrix, 0)) == 1
        assert np.linalg.matrix_rank(st.keep_top(matrix, 5)) == 5
        assert np.linalg.matrix_rank(st.drop_top(matrix, 10_000)) == 1


class TestReplacement:
    def test_only_the_family_changes_and_the_weights_come_back(self, model):
        before = _state(model)
        matrices = st.decompose(model)
        with st.replaced(matrices, "key", lambda m: st.keep_top(m, 2)):
            during = _state(model)
            for index in range(2):
                name = f"blocks.{index}.attn.qkv.weight"
                assert torch.equal(during[name][:48], before[name][:48])
                assert torch.equal(during[name][96:], before[name][96:])
                assert _rank(during[name][48:96]) == 2
            changed = {k for k in before if not torch.equal(before[k], during[k])}
            assert changed == {"blocks.0.attn.qkv.weight", "blocks.1.attn.qkv.weight"}
        after = _state(model)
        assert all(torch.equal(before[k], after[k]) for k in before)

    def test_all_families_and_restore_after_an_error(self, model):
        before = _state(model)
        matrices = st.decompose(model)
        with (
            pytest.raises(RuntimeError),
            st.replaced(matrices, st.ALL, lambda m: st.keep_top(m, 1)),
        ):
            assert _rank(model.blocks[1].mlp.fc1.weight) == 1
            assert _rank(model.blocks[0].attn.qkv.weight) == 3
            raise RuntimeError("stop")
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
        with (
            pytest.raises(ValueError, match="unknown family"),
            st.replaced(matrices, "qkv", st.keep_top),
        ):
            pass


class TestProfiles:
    def test_full_rank_reproduces_the_model(self, model):
        x = torch.randn(4, 3, 32, 32)
        reference = model(x)
        matrices = st.decompose(model)
        seen = {}

        def evaluate() -> float:
            seen[len(seen)] = model(x).detach().clone()
            return float(len(seen))

        ranks = st.rank_grid(48)
        assert ranks == (1, 2, 4, 8, 16, 32, 48)
        profile = st.rank_profile(matrices, evaluate, ranks, families=("out", st.ALL))
        assert set(profile) == {"out", st.ALL} and set(profile["out"]) == set(ranks)
        assert torch.allclose(seen[len(ranks) - 1], reference, atol=1e-4)  # out at rank 48
        assert torch.allclose(seen[2 * len(ranks) - 1], reference, atol=1e-4)  # all at rank 48
        assert not torch.allclose(seen[len(ranks)], reference, atol=1e-4)  # all at rank 1
        drop = st.head_drop_profile(matrices, evaluate, counts=(1, 2), families=("fc2",))
        assert set(drop["fc2"]) == {1, 2}
        assert torch.allclose(model(x), reference)

    def test_rank_grid_ends_at_the_width(self):
        assert st.rank_grid(384)[-3:] == (192, 256, 384)
        assert st.rank_grid(768)[-3:] == (384, 512, 768)
        assert st.rank_grid(100)[-2:] == (96, 100)

    @pytest.mark.parametrize(
        ("profile", "expected"),
        [
            ({1: 10.0, 2: 50.0, 4: 89.5, 8: 90.0}, 4),
            ({1: 10.0, 2: 89.6, 4: 80.0, 8: 90.0}, 8),  # a dip above moves the answer up
            ({1: 90.0, 2: 90.0, 4: 90.0, 8: 90.0}, 1),
            ({1: 10.0, 2: 20.0, 4: 30.0, 8: 40.0}, 8),  # nothing reaches the tolerance
            ({1: 89.0, 2: 91.0, 4: 90.0, 8: 90.0}, 1),  # exactly at the tolerance counts
        ],
    )
    def test_required_rank(self, profile, expected):
        assert st.required_rank(profile, reference=90.0, tolerance=1.0) == expected
