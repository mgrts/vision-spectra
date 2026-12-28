"""Tests for the Track A report: contrasts, ratio, variance shares and the end-to-end build."""

from __future__ import annotations

import itertools
import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from vision_spectra.analysis import checkpoint_report as cr
from vision_spectra.experiments import run_checkpoint_spectra as rcs
from vision_spectra.metrics import paired

AUGS = ("none", "light0", "light1", "medium1", "medium2", "strong1", "strong2")
TINY = {"width": 8, "mlp": 32, "depth": 2}


def _grid(effect_data: float, effect_steps: float, noise: float = 0.01, seed: int = 0):
    """Long table of one architecture and descriptor with known additive effects."""
    rng = np.random.default_rng(seed)
    rows = []
    for aug, wd, do in itertools.product(AUGS, ("0.03", "0.1"), ("0.0", "0.1")):
        base = 3.0 + 0.05 * AUGS.index(aug) + (0.02 if wd == "0.1" else 0.0)
        for cell in cr.CELLS:
            value = base + effect_data * (cell != "i1k") + effect_steps * (cell == "i21k")
            rows.append(
                {
                    "arch": "S/16",
                    "scope": "model",
                    "descriptor": "hill",
                    "checkpoint_id": f"{cell}-{aug}-{wd}-{do}",
                    "cell": cell,
                    "aug": aug,
                    "wd": wd,
                    "do": do,
                    "recipe": f"{aug}|wd{wd}|do{do}",
                    "value": value + noise * rng.standard_normal(),
                }
            )
    return pd.DataFrame(rows)


class TestContrasts:
    def test_known_effects_are_recovered(self):
        table = cr.augreg_contrasts(_grid(0.05, -0.50)).set_index("contrast")
        assert (table["n_recipes"] == 28).all()
        assert table.loc["C_data", "mean_diff"] == pytest.approx(0.05, abs=0.01)
        assert table.loc["C_steps", "mean_diff"] == pytest.approx(-0.50, abs=0.01)
        assert table.loc["C_both", "mean_diff"] == pytest.approx(-0.45, abs=0.01)
        for name in table.index:
            assert table.loc[name, "ci_low"] < table.loc[name, "mean_diff"]
            assert table.loc[name, "mean_diff"] < table.loc[name, "ci_high"]
        assert table.loc["C_steps", "n_positive"] == 0

    def test_p_values_only_for_tested_contrasts(self):
        table = cr.augreg_contrasts(_grid(0.05, -0.50)).set_index("contrast")
        assert (
            np.isnan(table.loc["C_both", "p_signflip"])
            and table.loc["C_both", "test_family"] == ""
        )
        assert table.loc["C_steps", "p_signflip"] == pytest.approx(2 / 2**28)
        assert (table.loc[["C_data", "C_steps"], "test_family"] == "A1").all()

    def test_matches_direct_computation(self):
        grid = _grid(0.05, -0.50, noise=0.05, seed=3)
        pivot = grid.pivot(index="recipe", columns="cell", values="value")
        diff = (pivot["i21k_30"] - pivot["i1k"]).to_numpy()
        row = cr.augreg_contrasts(grid).set_index("contrast").loc["C_data"]
        assert row["mean_diff"] == pytest.approx(diff.mean())
        assert (row["ci_low"], row["ci_high"]) == pytest.approx(paired.bootstrap_ci(diff))
        assert row["p_signflip"] == pytest.approx(paired.signflip_p(diff))

    def test_holm_families_have_the_protocol_sizes(self):
        parts = []
        for arch, descriptor, scope in itertools.product(
            ("S/16", "B/16"), cr.PRIMARY, ("model", *cr.FAMILIES)
        ):
            parts.append(
                _grid(0.05, -0.5, seed=len(parts)).assign(
                    arch=arch, descriptor=descriptor, scope=scope
                )
            )
        table = cr.augreg_contrasts(pd.concat(parts))
        assert (table["test_family"] == "A1").sum() == 8
        assert (table["test_family"] == "A2").sum() == 48
        tested = table[table["test_family"] != ""]
        assert (tested["p_holm"] >= tested["p_signflip"]).all()
        a1 = table[table["test_family"] == "A1"]
        assert a1["p_holm"].to_numpy() == pytest.approx(paired.holm(a1["p_signflip"].to_numpy()))

    def test_secondary_descriptors_get_intervals_but_no_p_values(self):
        table = cr.augreg_contrasts(_grid(0.05, -0.5).assign(descriptor="rank_decay_slope"))
        assert table["p_signflip"].isna().all() and table["ci_low"].notna().all()

    def test_incomplete_recipes_are_left_out(self):
        grid = _grid(0.05, -0.5)
        table = cr.augreg_contrasts(grid.iloc[3:])  # the first recipe loses all three cells
        assert (table["n_recipes"] == 27).all()


class TestRatio:
    def test_small_data_effect(self):
        row = cr.augreg_ratio(_grid(0.05, -0.50)).iloc[0]
        assert row["ratio"] == pytest.approx(0.1, abs=0.02)
        assert row["h1_supported"] and row["data_effect_small"]
        assert row["n_data_smaller"] == 28

    def test_data_effect_as_large_as_length_effect(self):
        row = cr.augreg_ratio(_grid(0.50, -0.50)).iloc[0]
        assert row["ratio"] == pytest.approx(1.0, abs=0.05)
        assert not row["h1_supported"] and not row["data_effect_small"]

    def test_supported_but_not_small(self):
        row = cr.augreg_ratio(_grid(0.25, -0.50)).iloc[0]
        assert row["h1_supported"] and not row["data_effect_small"]


class TestVarianceShares:
    def test_sums_of_squares_of_a_known_design(self):
        design = pd.DataFrame(
            [{"a": a, "b": b, "value": 2.0 * a + 1.0 * b} for a in (0, 1) for b in (0, 1, 2)]
        )
        ss = cr.main_effect_shares(design, ["a", "b"])
        assert ss["ss_a"] == pytest.approx(6.0)  # 6 points, +-1 around the mean
        assert ss["ss_b"] == pytest.approx(4.0)  # levels -1, 0, +1, two points each
        assert ss["ss_total"] == pytest.approx(10.0)
        assert ss["ss_residual"] == pytest.approx(0.0, abs=1e-12)

    def test_interaction_goes_to_the_residual(self):
        design = pd.DataFrame(
            [{"a": a, "b": b, "value": float(a * b)} for a in (0, 1) for b in (0, 1)]
        )
        ss = cr.main_effect_shares(design, ["a", "b"])
        assert ss["ss_residual"] == pytest.approx(0.25)

    def test_shares_and_h2_conditions(self):
        shares = cr.augreg_variance_shares(_grid(0.05, -0.50, noise=0.0))
        assert set(shares["sub_design"]) == {"data", "steps"}
        assert shares["balanced"].all() and (shares["n_checkpoints"] == 56).all()
        share_columns = [f"share_{n}" for n in ("cell", "aug", "wd", "do", "residual")]
        assert shares[share_columns].sum(axis=1).to_numpy() == pytest.approx(1.0)
        by = shares.set_index("sub_design")
        assert by.loc["data", "ss_cell"] == pytest.approx(56 * 0.025**2)
        assert by.loc["steps", "ss_cell"] == pytest.approx(56 * 0.25**2)
        verdict = cr.h2_verdicts(shares).iloc[0]
        # augmentation spans 0.3 in this grid: more than the data step of 0.05
        assert verdict["recipe_exceeds_data"] and verdict["length_exceeds_data"]

    def test_h2_not_supported_when_data_dominates(self):
        verdict = cr.h2_verdicts(cr.augreg_variance_shares(_grid(2.0, 0.01, noise=0.0))).iloc[0]
        assert not verdict["recipe_exceeds_data"] and not verdict["length_exceeds_data"]

    def test_partial_design_is_flagged(self):
        shares = cr.augreg_variance_shares(_grid(0.05, -0.5).iloc[6:])
        assert not shares["balanced"].any()


class TestDescriptorTables:
    def test_relative_stable_rank_is_zero_on_average_for_the_control(self, monkeypatch):
        monkeypatch.setitem(rcs.ARCHITECTURES, "S/16", TINY)
        values = rcs.control_singular_values("S/16", (1, 2, 3))
        run = cr.LoadedRun("gaussian", "control", "S/16", {}, values)
        control = cr.control_table([run])
        assert len(control) == 6
        means = control.groupby("kind")["rel_stable_rank"].mean()
        assert means.to_numpy() == pytest.approx(0.0, abs=1e-12)
        reference = cr.control_reference(control)
        model = reference[(reference["scope"] == "model") & (reference["descriptor"] == "hill")]
        kinds = control.groupby("kind")["hill"].mean()
        assert model["control_mean"].iloc[0] == pytest.approx(
            (2 * kinds["square"] + kinds["mlp"]) / 3
        )

    def test_model_mean_is_the_mean_over_all_matrices(self):
        matrices = pd.DataFrame(
            [
                {
                    "collection": "augreg",
                    "checkpoint_id": "c",
                    "arch": "S/16",
                    "block": b,
                    "family": f,
                    **{d: float(i) for d in (*cr.DESCRIPTORS, "stable_rank")},
                }
                for i, (b, f) in enumerate(itertools.product(range(2), cr.FAMILIES))
            ]
        )
        values = cr.checkpoint_values(matrices)
        model = values[(values["scope"] == "model") & (values["descriptor"] == "hill")]
        assert model["value"].iloc[0] == pytest.approx(5.5)
        query = values[(values["scope"] == "query") & (values["descriptor"] == "hill")]
        assert query["value"].iloc[0] == pytest.approx(3.0)  # matrices 0 and 6
        assert set(values["scope"]) == {"model", *cr.FAMILIES}


def _tiny_checkpoint(path, scale: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    arrays = {}
    for block in range(TINY["depth"]):
        prefix = f"Transformer/encoderblock_{block}"
        spectrum = np.linspace(1.0 + scale, 0.2, 8)
        for name in ("query", "key", "value"):
            kernel = rng.standard_normal((8, 8)) * spectrum
            arrays[f"{prefix}/MultiHeadDotProductAttention_1/{name}/kernel"] = kernel.reshape(
                8, 2, 4
            )
        out = rng.standard_normal((8, 8)) * spectrum
        arrays[f"{prefix}/MultiHeadDotProductAttention_1/out/kernel"] = out.reshape(2, 4, 8)
        arrays[f"{prefix}/MlpBlock_3/Dense_0/kernel"] = rng.standard_normal((8, 32))
        arrays[f"{prefix}/MlpBlock_3/Dense_1/kernel"] = rng.standard_normal((32, 8))
    np.savez(path, **arrays)


class TestEndToEnd:
    @pytest.fixture
    def store(self, tmp_path, monkeypatch):
        monkeypatch.setitem(rcs.ARCHITECTURES, "S/16", TINY)
        previous = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(str(tmp_path / "mlruns"))
        yield tmp_path
        mlflow.set_tracking_uri(previous)

    def _specs(self, root, recipes):
        specs = []
        for i, (aug, wd, do) in enumerate(recipes):
            for j, cell in enumerate(cr.CELLS):
                name = f"{cell}-{aug}-{wd}-{do}"
                _tiny_checkpoint(root / f"{name}.npz", scale=2.0 * j, seed=10 * i + j)
                specs.append(
                    rcs.CheckpointSpec(
                        id=name,
                        collection="augreg",
                        arch="S/16",
                        format="augreg_npz",
                        location=(root / f"{name}.npz").as_uri(),
                        factors={
                            "cell": cell,
                            "aug": aug,
                            "wd": wd,
                            "do": do,
                            "sd": do,
                            "recipe": f"{aug}|wd{wd}|do{do}",
                        },
                    )
                )
        return specs

    def test_full_grid_builds_every_table_and_figure(self, store):
        remote = store / "remote"
        remote.mkdir()
        recipes = list(itertools.product(AUGS, ("0.03", "0.1"), ("0.0", "0.1")))
        specs = self._specs(remote, recipes)
        rcs.run_control(("S/16",), seeds=(1, 2, 3))
        result = rcs.run_collection(specs, "augreg", store / "ckpt")
        assert result["ran"] == 84 and not result["failures"]

        out = store / "report"
        status = cr.generate_report(out, [s.id for s in specs], [])
        assert status["complete"] and status["augreg_finished"] == 84
        assert status["complete_recipes_min"] == 28
        for name in (
            "augreg_contrasts",
            "augreg_ratio",
            "augreg_variance_shares",
            "augreg_h2",
            "augreg_design_matrix",
            "descriptors_per_matrix",
            "descriptors_per_checkpoint",
            "control",
            "control_reference",
            "exclusions",
        ):
            assert (out / f"{name}.csv").exists(), name
        for name in (
            "augreg_cells",
            "augreg_contrasts_by_family",
            "augreg_tail_sensitivity",
            "augreg_variance_shares",
        ):
            assert (out / f"{name}.pdf").stat().st_size > 0, name
        assert json.loads((out / "status.json").read_text())["complete"]
        summary = (out / "summary.md").read_text()
        assert "PARTIAL" not in summary and "family A1" in summary

        contrasts = pd.read_csv(
            out / "augreg_contrasts.csv", keep_default_na=False, na_values=[""]
        )
        assert (contrasts["test_family"] == "A1").sum() == 4  # one architecture here
        assert (contrasts["test_family"] == "A2").sum() == 24
        design = pd.read_csv(out / "augreg_design_matrix.csv")
        assert len(design) == 28 and (design[list(cr.CELLS)] == 1).all().all()
        matrices = pd.read_csv(out / "descriptors_per_matrix.csv")
        assert len(matrices) == 84 * 12
        # the model-mean value in the wide table is the mean over that checkpoint's matrices
        wide = pd.read_csv(out / "descriptors_per_checkpoint.csv").set_index("checkpoint_id")
        one = matrices[matrices["checkpoint_id"] == specs[0].id]
        assert wide.loc[specs[0].id, "hill"] == pytest.approx(one["hill"].mean())
        assert wide.loc[specs[0].id, "rel_stable_rank"] == pytest.approx(
            one["rel_stable_rank"].mean()
        )

    def test_partial_collection_is_marked(self, store):
        remote = store / "remote"
        remote.mkdir()
        specs = self._specs(remote, [("none", "0.03", "0.0"), ("light0", "0.03", "0.0")])
        rcs.run_control(("S/16",), seeds=(1, 2))
        rcs.run_collection(specs[:5], "augreg", store / "ckpt")
        out = store / "report"
        status = cr.generate_report(out, [s.id for s in specs], [])
        assert not status["complete"] and status["complete_recipes_min"] == 1
        assert "PARTIAL" in (out / "summary.md").read_text()
        exclusions = pd.read_csv(out / "exclusions.csv")
        assert list(exclusions["checkpoint_id"]) == [specs[5].id]

    def test_missing_control_is_an_error(self, store):
        with pytest.raises(RuntimeError, match="control"):
            cr.generate_report(store / "report", [], [])
