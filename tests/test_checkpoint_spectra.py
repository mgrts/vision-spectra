"""Tests for the checkpoint-spectra runner and the descriptors on stored singular values."""

from __future__ import annotations

import csv
from pathlib import Path

import mlflow
import numpy as np
import pytest
import timm
from scipy.linalg import svd

from vision_spectra.experiments import run_checkpoint_spectra as rcs
from vision_spectra.metrics import spectral
from vision_spectra.metrics import spectrum_descriptors as sd
from vision_spectra.metrics.extraction import extract_qkv_weights
from vision_spectra.utils.provenance import config_hash, file_sha256, git_state

TINY = {"width": 8, "mlp": 32, "depth": 2}
AUGS = ("none", "light0", "light1", "medium1", "medium2", "strong1", "strong2")


@pytest.fixture(autouse=True)
def tiny_arch(monkeypatch):
    """Shrink S/16 to a 2-block, width-8 model so files and SVDs are small."""
    monkeypatch.setitem(rcs.ARCHITECTURES, "S/16", TINY)
    return TINY


@pytest.fixture(autouse=True)
def restore_tracking_uri():
    """Leave the MLflow tracking URI as the test found it."""
    previous = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(previous)


def _write_augreg_npz(path: Path, seed: int = 0, width: int = 8, heads: int = 2) -> dict:
    """A ``vit_jax``-style checkpoint for the tiny architecture; returns the 2D matrices."""
    rng = np.random.default_rng(seed)
    arrays, flat = {}, {}
    for block in range(TINY["depth"]):
        prefix = f"Transformer/encoderblock_{block}"
        for name in ("query", "key", "value"):
            kernel = rng.standard_normal((width, heads, width // heads)).astype(np.float32)
            arrays[f"{prefix}/MultiHeadDotProductAttention_1/{name}/kernel"] = kernel
            arrays[f"{prefix}/MultiHeadDotProductAttention_1/{name}/bias"] = np.zeros(
                (heads, width // heads), dtype=np.float32
            )
            flat[f"b{block:02d}_{name}"] = kernel.reshape(width, width)
        out = rng.standard_normal((heads, width // heads, width)).astype(np.float32)
        arrays[f"{prefix}/MultiHeadDotProductAttention_1/out/kernel"] = out
        flat[f"b{block:02d}_out"] = out.reshape(width, width)
        fc1 = rng.standard_normal((width, TINY["mlp"])).astype(np.float32)
        fc2 = rng.standard_normal((TINY["mlp"], width)).astype(np.float32)
        arrays[f"{prefix}/MlpBlock_3/Dense_0/kernel"] = fc1
        arrays[f"{prefix}/MlpBlock_3/Dense_1/kernel"] = fc2
        arrays[f"{prefix}/LayerNorm_0/scale"] = np.ones(width, dtype=np.float32)
        flat[f"b{block:02d}_fc1"], flat[f"b{block:02d}_fc2"] = fc1, fc2
    arrays["head/kernel"] = rng.standard_normal((width, 3)).astype(np.float32)
    np.savez(path, **arrays)
    return flat


def _write_index(path: Path, archs=("S/16",), drop_last: bool = False) -> None:
    """A fake AugReg index: the balanced 3 x 28 grid, each checkpoint listed twice."""
    rows = []
    for arch in archs:
        for cell, epochs in (("i1k", "300.0"), ("i21k_30", "30.0"), ("i21k", "300.0")):
            for aug in AUGS:
                for wd in ("0.03", "0.1"):
                    for do in ("0.0", "0.1"):
                        name = f"{arch.replace('/', '_')}-{cell}-{aug}-wd_{wd}-do_{do}"
                        row = {
                            "name": arch,
                            "ds": cell,
                            "epochs": epochs,
                            "lr": "0.001",
                            "aug": aug,
                            "wd": wd,
                            "do": do,
                            "sd": do,
                            "filename": name,
                        }
                        rows += [{**row, "adapt_ds": "cifar100"}, {**row, "adapt_ds": "pets"}]
    if drop_last:
        rows = rows[:-2]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TestDescriptorParity:
    """descriptor_sv(svd(W)) must equal the matrix-based descriptor of spectral.py."""

    @pytest.mark.parametrize("shape", [(64, 64), (48, 192), (192, 48), (10, 10)])
    @pytest.mark.parametrize("seed", [0, 1])
    def test_matches_spectral_module(self, shape, seed):
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(shape) @ np.diag(np.linspace(3.0, 0.2, shape[1]))
        s = svd(w, compute_uv=False)
        assert sd.hill_alpha_sv(s) == pytest.approx(spectral.power_law_alpha_hill(w), rel=1e-12)
        assert sd.stable_rank_sv(s) == pytest.approx(spectral.stable_rank(w), rel=1e-12)
        assert sd.rank_decay_slope_sv(s) == pytest.approx(spectral.alpha_exponent(w), rel=1e-10)
        assert sd.spectral_entropy_sv(s) == pytest.approx(spectral.spectral_entropy(w), rel=1e-12)

    def test_explicit_count_matches_spectral_module(self):
        w = np.random.default_rng(5).standard_normal((96, 96))
        s = svd(w, compute_uv=False)
        for k in (5, 10, 19):
            expected = spectral.power_law_alpha_hill(w, k=k)
            assert sd.hill_alpha_sv(s, k=k) == pytest.approx(expected, rel=1e-12)

    def test_too_few_values_give_nan(self):
        s = np.array([3.0, 2.0, 1.0])
        assert np.isnan(sd.hill_alpha_sv(s)) and np.isnan(sd.rank_decay_slope_sv(s))

    def test_tail_count_rule(self):
        assert sd.tail_count(384) == 38 and sd.tail_count(768) == 76
        assert sd.tail_count(192) == 19 and sd.tail_count(48) == 5
        assert sd.tail_count(384, 0.05) == 19 and sd.tail_count(384, 0.20) == 76

    def test_hill_and_stable_rank_are_scale_free(self):
        s = svd(np.random.default_rng(2).standard_normal((64, 64)), compute_uv=False)
        assert sd.hill_alpha_sv(7.0 * s) == pytest.approx(sd.hill_alpha_sv(s))
        assert sd.stable_rank_sv(7.0 * s) == pytest.approx(sd.stable_rank_sv(s))

    def test_normalised_entropy_is_one_for_flat_spectrum(self):
        assert sd.spectral_entropy_sv(np.ones(32), normalised=True) == pytest.approx(1.0)


class TestExtraction:
    def test_augreg_npz_reshapes_per_head_kernels(self, tmp_path):
        flat = _write_augreg_npz(tmp_path / "ckpt.npz")
        got = rcs.matrices_from_augreg_npz(tmp_path / "ckpt.npz", "S/16")
        assert set(got) == set(flat) and len(got) == TINY["depth"] * 6
        for name, matrix in flat.items():
            np.testing.assert_array_equal(got[name], matrix)

    def test_augreg_npz_with_wrong_width_is_rejected(self, tmp_path):
        _write_augreg_npz(tmp_path / "ckpt.npz", width=16)
        with pytest.raises(rcs.CheckpointShapeError):
            rcs.matrices_from_augreg_npz(tmp_path / "ckpt.npz", "S/16")

    def test_timm_split_matches_existing_extraction(self):
        model = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=False,
            img_size=16,
            patch_size=8,
            embed_dim=TINY["width"],
            depth=TINY["depth"],
            num_heads=2,
            num_classes=3,
        )
        state = {k: v.numpy() for k, v in model.state_dict().items()}
        got = rcs.matrices_from_timm_state_dict(state, "S/16")
        assert len(got) == TINY["depth"] * 6
        family = {"q": "query", "k": "key", "v": "value"}
        for info in extract_qkv_weights(model):
            np.testing.assert_array_equal(
                got[f"b{info.layer_idx:02d}_{family[info.matrix_type]}"], info.weight
            )
        np.testing.assert_array_equal(got["b01_fc1"], state["blocks.1.mlp.fc1.weight"])
        np.testing.assert_array_equal(got["b00_out"], state["blocks.0.attn.proj.weight"])

    def test_missing_block_is_rejected(self):
        state = {"blocks.0.attn.qkv.weight": np.zeros((24, 8), dtype=np.float32)}
        with pytest.raises(rcs.CheckpointShapeError):
            rcs.matrices_from_timm_state_dict(state, "S/16")

    def test_singular_values_are_float64_and_sorted(self, tmp_path):
        _write_augreg_npz(tmp_path / "ckpt.npz")
        values = rcs.singular_values(rcs.matrices_from_augreg_npz(tmp_path / "ckpt.npz", "S/16"))
        for s in values.values():
            assert s.dtype == np.float64 and s.size == 8 and np.all(np.diff(s) <= 0)

    def test_control_shapes_and_reproducibility(self):
        a = rcs.control_singular_values("S/16", (1, 2))
        b = rcs.control_singular_values("S/16", (1, 2))
        assert set(a) == {"square_s1", "mlp_s1", "square_s2", "mlp_s2"}
        assert all(v.size == 8 for v in a.values())
        np.testing.assert_array_equal(a["mlp_s2"], b["mlp_s2"])


class TestInventory:
    def test_balanced_grid_is_read_recipe_by_recipe(self, tmp_path):
        _write_index(tmp_path / "index.csv", archs=("S/16", "B/16"))
        specs = rcs.build_augreg_specs(tmp_path / "index.csv", ("S/16",))
        assert len(specs) == 84 and {s.arch for s in specs} == {"S/16"}
        assert len({s.id for s in specs}) == 84
        # the three cells of one recipe come together, in the order of AUGREG_CELLS
        first = specs[:3]
        assert len({s.factors["recipe"] for s in first}) == 1
        assert [s.factors["cell"] for s in first] == list(rcs.AUGREG_CELLS)
        assert specs[0].recipe["data_set"].value == "ImageNet-1k"
        assert specs[1].recipe["data_set"].value == "ImageNet-21k"
        assert specs[1].recipe["epochs"].value == "30"
        assert specs[0].recipe["steps"].value == ""  # not published: left empty
        assert all(v.source for k, v in specs[0].recipe.items() if v.value)

    def test_unbalanced_grid_raises(self, tmp_path):
        _write_index(tmp_path / "index.csv", drop_last=True)
        with pytest.raises(ValueError, match="balanced"):
            rcs.build_augreg_specs(tmp_path / "index.csv", ("S/16",))

    def test_inventory_table_has_a_source_for_every_value(self, tmp_path):
        _write_index(tmp_path / "index.csv")
        specs = rcs.build_augreg_specs(tmp_path / "index.csv", ("S/16",))
        rcs.write_inventory(specs, tmp_path / "inventory.csv")
        with (tmp_path / "inventory.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        assert {r["id"] for r in rows} == {s.id for s in specs}
        valued = [r for r in rows if r["value"] and r["field"] != "location"]
        assert valued and all(r["source"] for r in valued)

    def test_second_tier_yaml(self, tmp_path):
        path = tmp_path / "second_tier.yaml"
        path.write_text(
            "checkpoints:\n"
            "  - id: demo\n"
            "    arch: S/16\n"
            "    format: timm_safetensors\n"
            "    location: timm/demo\n"
            "    recipe:\n"
            "      optimizer: {value: AdamW, source: 'paper, section 4'}\n"
            "      steps: {}\n"
        )
        (spec,) = rcs.load_second_tier(path)
        assert spec.collection == "second_tier" and spec.recipe["steps"].value == ""
        path.write_text(
            path.read_text() + "  - id: demo\n    arch: S/16\n"
            "    format: timm_safetensors\n    location: timm/demo\n"
        )
        with pytest.raises(ValueError, match="duplicate"):
            rcs.load_second_tier(path)

    def test_unknown_field_is_rejected(self):
        with pytest.raises(ValueError):
            rcs.CheckpointSpec(
                id="x",
                collection="augreg",
                arch="S/16",
                format="augreg_npz",
                location="u",
                learning_rate="1e-3",
            )


def _spec(checkpoint_id: str, source: Path) -> rcs.CheckpointSpec:
    return rcs.CheckpointSpec(
        id=checkpoint_id,
        collection="augreg",
        arch="S/16",
        format="augreg_npz",
        location=source.as_uri(),
        factors={"cell": "i1k", "recipe": "none|wd0.03|do0.0"},
    )


class TestRun:
    def test_run_logs_then_skips_finished(self, tmp_path):
        sources = tmp_path / "remote"
        sources.mkdir()
        specs = []
        for i in range(2):
            _write_augreg_npz(sources / f"c{i}.npz", seed=i)
            specs.append(_spec(f"c{i}", sources / f"c{i}.npz"))
        mlflow.set_tracking_uri(str(tmp_path / "mlruns"))

        first = rcs.run_collection(specs, "augreg", tmp_path / "ckpt")
        assert first["ran"] == 2 and first["skipped"] == 0 and not first["failures"]
        second = rcs.run_collection(specs, "augreg", tmp_path / "ckpt")
        assert second["ran"] == 0 and second["skipped"] == 2

        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name("checkpoints_augreg")
        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 2
        run = next(r for r in runs if r.data.params["checkpoint_id"] == "c0")
        params = run.data.params
        assert params["config_hash"] == config_hash(specs[0].run_config())
        assert params["file_sha256"] == file_sha256(sources / "c0.npz")
        assert params["git_commit"] == git_state()["git_commit"]
        assert {"git_dirty", "device", "seed", "factor_cell", "file_bytes"} <= set(params)
        assert run.data.metrics["wall_time_s"] > 0 and run.data.metrics["n_matrices"] == 12
        local = client.download_artifacts(run.info.run_id, "singular_values.npz", str(tmp_path))
        with np.load(local) as stored:
            assert len(stored.files) == 12 and stored["b00_query"].dtype == np.float64

    def test_limit_and_failure_are_reported_and_retried(self, tmp_path):
        sources = tmp_path / "remote"
        sources.mkdir()
        _write_augreg_npz(sources / "good.npz")
        _write_augreg_npz(sources / "bad.npz", width=16)
        specs = [_spec("bad", sources / "bad.npz"), _spec("good", sources / "good.npz")]
        mlflow.set_tracking_uri(str(tmp_path / "mlruns"))

        limited = rcs.run_collection(specs, "augreg", tmp_path / "ckpt", limit=1)
        assert limited["ran"] == 0 and [f[0] for f in limited["failures"]] == ["bad"]
        full = rcs.run_collection(specs, "augreg", tmp_path / "ckpt")
        assert full["ran"] == 1 and full["skipped"] == 0  # the failed run is not "finished"
        assert [f[0] for f in full["failures"]] == ["bad"]

    def test_control_is_logged_once(self, tmp_path):
        mlflow.set_tracking_uri(str(tmp_path / "mlruns"))
        assert rcs.run_control(("S/16",), seeds=(1, 2)) == 1
        assert rcs.run_control(("S/16",), seeds=(1, 2)) == 0
        assert rcs.run_control(("S/16",), seeds=(1, 2, 3)) == 1  # another config, another run

    def test_download_copies_local_file(self, tmp_path):
        source = tmp_path / "a.bin"
        source.write_bytes(b"spectra" * 100)
        rcs.download(source.as_uri(), tmp_path / "out" / "b.bin")
        assert (tmp_path / "out" / "b.bin").read_bytes() == source.read_bytes()

    def test_download_refuses_other_schemes(self, tmp_path):
        with pytest.raises(ValueError, match="https"):
            rcs.download("ftp://example.org/a.bin", tmp_path / "a.bin")


class TestProvenance:
    def test_config_hash_is_order_independent_and_sensitive(self):
        assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
        assert config_hash({"a": 1}) != config_hash({"a": 2})

    def test_git_state_keys(self):
        state = git_state()
        assert set(state) == {"git_commit", "git_dirty"}
        assert state["git_dirty"] in {"true", "false", "unknown"}


class TestCommittedSecondTier:
    """The committed list: it loads, and no recipe value stands without a source."""

    def test_every_value_has_a_source(self):
        specs = rcs.load_second_tier()
        assert len(specs) >= 10 and {s.arch for s in specs} == {"S/16", "B/16"}
        required = {
            "steps",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "optimizer",
            "data_set",
            "resolution",
            "patch_size",
        }
        for spec in specs:
            assert required <= set(spec.recipe), spec.id
            assert len(spec.revision) == 40 and spec.licence.value and spec.licence.source, spec.id
            for name, item in spec.recipe.items():
                assert item.source or not item.value, (spec.id, name)
