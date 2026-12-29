"""Track B report: contrasts, families and completeness on a tiny logged design."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch

from tests.largevit_helpers import tiny_cell, write_dataset
from vision_spectra.analysis import largevit_report as rep
from vision_spectra.experiments import run_largevit as lv
from vision_spectra.metrics import paired

SEEDS = [42, 142, 242]


def _design() -> list:
    cells = []
    for short, dataset, classes in (("path", "pathmnist", 9), ("oct", "octmnist", 4)):
        common = {"seeds": SEEDS, "group": "B1"}
        cells.append(
            tiny_cell(
                dataset,
                classes,
                scenario=f"s16_{short}_s",
                total_steps=4,
                log_steps=(0, 2, 4),
                **common,
            )
        )
        cells.append(
            tiny_cell(
                dataset,
                classes,
                scenario=f"s16_{short}_quarter",
                total_steps=1,
                warmup_steps=1,
                log_steps=(0, 1),
                **{**common, "group": "B2"},
            )
        )
    cells.append(
        tiny_cell(
            "pathmnist",
            9,
            scenario="s16_path_lrhalf",
            total_steps=4,
            log_steps=(0, 4),
            learning_rate=5e-4,
            seeds=SEEDS[:2],
            group="B3",
        )
    )
    return cells


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("trackb")
    data_root = root / "data"
    write_dataset(data_root, "pathmnist", classes=9, channels=3)
    write_dataset(data_root, "octmnist", classes=4, channels=1, n_train=60)
    cells = _design()
    device = torch.device("cpu")
    results = lv.run_set(
        cells, device, root / "mlruns", data_root, root / "resume", loader_workers=0
    )
    assert all(r["status"] == "finished" for r in results)
    probes = []
    for cell in cells:
        if cell.name.endswith("_s"):
            probes += lv.truncate_cell(cell, device, root / "mlruns", data_root, eval_images=12)
    status = rep.generate_report(root / "report", root / "mlruns", cells)
    return {
        "root": root,
        "cells": cells,
        "results": results,
        "probes": probes,
        "status": status,
        "data_root": data_root,
    }


def _csv(store: dict, name: str) -> pd.DataFrame:
    return pd.read_csv(
        store["root"] / "report" / f"{name}.csv", keep_default_na=False, na_values=[""]
    )


def _logged(store: dict, cell: str, seed: int, key: str) -> float:
    client = mlflow.tracking.MlflowClient(str(store["root"] / "mlruns"))
    run_id = next(r["run_id"] for r in store["results"] if r["cell"] == cell and r["seed"] == seed)
    return client.get_metric_history(run_id, key)[-1].value


class TestEndToEnd:
    def test_report_is_partial_with_its_reasons(self, store):
        status = store["status"]
        assert not status["complete"]
        assert status["runs_listed"] == status["runs_finished"] == 14
        assert status["p_values"] == {"B-H1": 4, "B-LR": 2, "B-OPT": 0, "B-H3": 7}
        text = " ".join(status["reasons"])
        assert "family B-LR has 2 of 8" in text and "family B-OPT has 0 of 4" in text
        assert "Gaussian control" in text and "not finished" not in text
        written = json.loads((store["root"] / "report" / "status.json").read_text())
        assert written["reasons"] == status["reasons"]
        summary = (store["root"] / "report" / "summary.md").read_text()
        assert "Status: PARTIAL" in summary and "C_data(S)" in summary and "p_floor" in summary

    def test_final_descriptors_equal_what_the_runner_logged(self, store):
        final = _csv(store, "final_descriptors")
        model = final[final["scope"] == "model"]
        for cell in ("s16_path_s", "s16_oct_quarter"):
            for seed in SEEDS:
                for descriptor, key in (
                    ("hill", "spectra/hill_mean"),
                    ("rel_stable_rank_change", "spectra/rel_stable_rank_change_mean"),
                    ("rank_decay_slope", "spectra/rank_decay_slope_mean"),
                ):
                    value = model[
                        (model["cell"] == cell)
                        & (model["seed"] == seed)
                        & (model["descriptor"] == descriptor)
                    ]["value"].iloc[0]
                    assert value == pytest.approx(_logged(store, cell, seed, key), rel=1e-9)
        families = final[(final["scope"] == "fc2") & (final["descriptor"] == "hill")]
        value = families[(families["cell"] == "s16_oct_s") & (families["seed"] == 42)]["value"]
        assert value.iloc[0] == pytest.approx(_logged(store, "s16_oct_s", 42, "spectra/fc2/hill"))
        gaussian = model[model["descriptor"] == "rel_stable_rank"]["value"]
        assert gaussian.isna().all()  # no control for a width of 48

    def test_contrasts_are_paired_differences_of_the_logged_values(self, store):
        contrasts = _csv(store, "contrasts")
        hill = {
            (cell.name, seed): _logged(store, cell.name, seed, "spectra/hill_mean")
            for cell in store["cells"]
            for seed in cell.seeds
        }
        data = np.array([hill["s16_path_s", s] - hill["s16_oct_s", s] for s in SEEDS])
        steps = np.array(
            [
                0.5 * (hill["s16_path_s", s] - hill["s16_path_quarter", s])
                + 0.5 * (hill["s16_oct_s", s] - hill["s16_oct_quarter", s])
                for s in SEEDS
            ]
        )

        def row(name: str) -> pd.Series:
            hit = contrasts[
                (contrasts["descriptor"] == "hill")
                & (contrasts["scope"] == "model")
                & (contrasts["contrast"] == name)
            ]
            assert len(hit) == 1
            return hit.iloc[0]

        for name, diff in (("C_data(S)", data), ("C_steps", steps)):
            got = row(name)
            assert got["n_seeds"] == 3 and got["test_family"] == "B-H1"
            assert got["mean_diff"] == pytest.approx(diff.mean(), rel=1e-9)
            assert got["p_signflip"] == pytest.approx(paired.signflip_p(diff))
            assert got["p_floor"] == pytest.approx(0.25)
            low, high = paired.bootstrap_ci(diff)
            assert (got["ci_low"], got["ci_high"]) == pytest.approx((low, high))
        lr = row("lrhalf-S(path)")
        assert lr["n_seeds"] == 2 and lr["test_family"] == "B-LR"
        assert row("lrhalf-S(oct)")["n_seeds"] == 0
        assert np.isnan(row("C_long")["mean_diff"]) and pd.isna(row("C_long")["test_family"])

        family = contrasts[contrasts["test_family"] == "B-H1"]
        assert len(family) == 4 and set(family["descriptor"]) == set(rep.PRIMARY)
        assert (family["p_holm"] >= family["p_signflip"] - 1e-12).all()
        assert family["p_holm"].tolist() == pytest.approx(
            paired.holm(family["p_signflip"].to_numpy()).tolist()
        )
        outside = contrasts[
            (contrasts["scope"] != "model") | ~contrasts["descriptor"].isin(rep.PRIMARY)
        ]
        assert (outside["test_family"].isna() | (outside["test_family"] == "")).all()

        ratio = _csv(store, "ratio")
        primary = ratio[(ratio["descriptor"] == "hill") & ratio["primary"]].iloc[0]
        expected, low, high = paired.ratio_bootstrap_ci(data, steps)
        assert primary["n_seeds"] == 3
        assert primary["ratio"] == pytest.approx(abs(data.mean()) / abs(steps.mean()))
        assert primary["ratio"] == pytest.approx(expected)
        assert bool(primary["h1_supported"]) == bool(np.isfinite(high) and high < 1.0)

    def test_probe_tables_and_the_h3_family(self, store):
        assert [p["status"] for p in store["probes"]] == ["finished"] * 6
        required = _csv(store, "required_rank")
        assert len(required) == 6 * 7 and set(required["scope"]) == set(rep.PROBE_SCOPES)
        assert set(required["required_rank"]) <= {1, 2, 4, 8, 16, 32, 48}
        profile = _csv(store, "rank_profile")
        full = profile[profile["rank"] == 48]
        assert np.allclose(full["accuracy"], full["reference_accuracy"])
        head = _csv(store, "head_drop")
        assert set(head["n_removed"]) == {1, 2, 4, 8}
        # the floor is the share of the largest class among the probe images, per data set
        floors = head.groupby("cell")["constant_prediction_accuracy"].first()
        for probe in store["probes"]:
            assert floors[probe["cell"]] == pytest.approx(probe["constant_prediction_accuracy"])
        assert 100.0 / 9 <= floors["s16_path_s"] <= 100.0 and floors["s16_oct_s"] >= 25.0
        defined = head.dropna(subset=["share_above_constant"])
        expected = (defined["accuracy"] - defined["constant_prediction_accuracy"]) / (
            defined["reference_accuracy"] - defined["constant_prediction_accuracy"]
        )
        assert np.allclose(defined["share_above_constant"], expected)
        h3 = _csv(store, "h3_contrasts")
        assert len(h3) == 7 and (h3["n_seeds"] == 3).all() and h3["primary"].sum() == 1
        table = required[required["scope"] == "all"].pivot(
            index="seed", columns="cell", values="log2_required_rank"
        )
        diff = (table["s16_path_s"] - table["s16_oct_s"]).to_numpy()
        got = h3[h3["scope"] == "all"].iloc[0]
        assert got["mean_diff"] == pytest.approx(diff.mean())
        # the probe is logged once: a second call does nothing
        cell = next(c for c in store["cells"] if c.name == "s16_path_s")
        again = lv.truncate_cell(
            cell, torch.device("cpu"), store["root"] / "mlruns", store["data_root"], eval_images=12
        )
        assert [p["status"] for p in again] == ["skipped"] * 3

    def test_trajectory_cells_and_figures(self, store):
        trajectory = _csv(store, "trajectory")
        part = trajectory[
            (trajectory["cell"] == "s16_path_s")
            & (trajectory["descriptor"] == "rel_stable_rank_change")
        ]
        assert part["step"].tolist() == [0, 2, 4] and (part["count"] == 3).all()
        assert part["mean"].iloc[0] == pytest.approx(0.0)
        cells = _csv(store, "cells")
        assert cells["finished"].tolist() == [3, 3, 3, 3, 2]
        assert cells["test_accuracy_mean"].notna().all()
        runs = _csv(store, "runs")
        assert len(runs) == 14 and runs["config_hash"].nunique() == 14
        folder = store["root"] / "report"
        for name in (
            "fig_trajectories",
            "fig_contrasts",
            "fig_rank_profile",
            "fig_tail_sensitivity",
        ):
            assert (folder / f"{name}.png").stat().st_size > 5_000
            assert (folder / f"{name}.pdf").exists()


class TestContrastEngine:
    def _final(self) -> pd.DataFrame:
        rows = []
        values = {
            "s16_path_s": [1.0, 2.0, 3.0],
            "s16_oct_s": [0.5, 2.5, 2.0],
            "s16_path_quarter": [2.0, 4.0, np.nan],
            "s16_oct_quarter": [1.0, 3.0, 5.0],
            "b16_path_s": [9.0, np.nan, np.nan],
        }
        for cell, column in values.items():
            for seed, value in zip((42, 142, 242), column, strict=True):
                if np.isfinite(value):
                    for descriptor in rep.PRIMARY:
                        rows.append(
                            {
                                "cell": cell,
                                "seed": seed,
                                "scope": "model",
                                "descriptor": descriptor,
                                "value": value,
                            }
                        )
        return pd.DataFrame(rows)

    def test_a_contrast_uses_the_seeds_that_have_every_cell(self):
        table = rep.role_table(self._final(), "hill", "model")
        assert set(table.columns) == {"path_s", "oct_s", "path_quarter", "oct_quarter"}
        by_name = {c.name: c for c in rep.contrast_definitions()}
        assert rep.evaluate_contrast(table, by_name["C_data(S)"]).tolist() == [0.5, -0.5, 1.0]
        steps = rep.evaluate_contrast(table, by_name["C_steps"])
        assert steps.tolist() == [0.5 * (1 - 2) + 0.5 * (0.5 - 1), 0.5 * (2 - 4) + 0.5 * (2.5 - 3)]
        assert rep.evaluate_contrast(table, by_name["C_long"]).size == 0
        assert rep.evaluate_contrast(pd.DataFrame(), by_name["C_data(S)"]).size == 0

    def test_all_zero_differences_have_p_value_one(self):
        assert rep.exact_signflip_p(np.zeros(8)) == 1.0
        assert np.isnan(rep.exact_signflip_p(np.zeros(1)))
        diff = np.array([1.0, 2.0, 3.0, 0.5, 1.5, 2.5, 1.0, 2.0])
        assert rep.exact_signflip_p(diff) == paired.signflip_p(diff) == pytest.approx(2 / 256)

    def test_definitions_match_the_protocol_families(self):
        definitions = rep.contrast_definitions()
        names = [c.name for c in definitions]
        assert len(names) == len(set(names))
        sizes = {family: 0 for family in ("B-H1", "B-LR", "B-OPT")}
        for contrast in definitions:
            if contrast.family:
                sizes[contrast.family] += len(rep.PRIMARY)
            assert sum(w for w, _ in contrast.terms) == pytest.approx(0.0)
        assert sizes == {k: v for k, v in rep.FAMILY_SIZES.items() if k != "B-H3"}
        assert rep.FAMILY_SIZES["B-H3"] == len(rep.PROBE_SCOPES)
        assert rep.role_of("s16_path_4s") == "path_4s" and rep.role_of("b16_path_s") is None

    def test_a_failed_cell_takes_its_contrasts_with_it(self):
        contrasts = rep.spectral_contrasts(self._final(), failed_cells={"s16_oct_s"})
        row = contrasts[
            (contrasts["descriptor"] == "hill")
            & (contrasts["scope"] == "model")
            & (contrasts["contrast"] == "C_data(S)")
        ].iloc[0]
        assert row["n_seeds"] == 0 and np.isnan(row["p_signflip"])
        kept = contrasts[
            (contrasts["descriptor"] == "hill")
            & (contrasts["scope"] == "model")
            & (contrasts["contrast"] == "C_steps(path)")
        ].iloc[0]
        assert kept["n_seeds"] == 2

    def test_failed_cells_are_those_with_more_than_half_excluded(self):
        cells = _design()
        exclusions = pd.DataFrame(
            {
                "cell": ["s16_path_s", "s16_path_s", "s16_oct_s", "s16_path_lrhalf"],
                "seed": [42, 142, 42, 42],
                "reason": "",
                "step": "",
            }
        )
        assert rep.failed_cells_of(cells, exclusions) == {"s16_path_s"}
        assert rep.failed_cells_of(cells, exclusions.iloc[:0]) == set()

    def test_equivalence_uses_the_margin_on_both_sides(self):
        def final(diffs: list[float]) -> pd.DataFrame:
            rows = []
            for seed, diff in enumerate(diffs):
                for cell, value in (("s16_path_s", diff), ("s16_oct_s", 0.0)):
                    rows.append(
                        {
                            "cell": cell,
                            "seed": seed,
                            "scope": "model",
                            "descriptor": "rel_stable_rank_change",
                            "value": value,
                        }
                    )
            return pd.DataFrame(rows)

        near = rep.equivalence_table(final([0.001, -0.002, 0.003, 0.0, -0.001, 0.002]), set())
        assert bool(near["equivalent"].iloc[0]) and near["n_seeds"].iloc[0] == 6
        far = rep.equivalence_table(final([0.05, 0.06, 0.04, 0.05, 0.07, 0.05]), set())
        assert not bool(far["equivalent"].iloc[0])
        wide = rep.equivalence_table(final([0.2, -0.2, 0.1, -0.1, 0.15, -0.15]), set())
        assert not bool(wide["equivalent"].iloc[0])
        assert not bool(rep.equivalence_table(final([0.0]), set())["equivalent"].iloc[0])

    def test_completeness_counts_missing_runs_and_probes(self):
        cells = _design()
        runs = pd.DataFrame({"cell": ["s16_path_s"], "seed": [42]})
        empty = pd.DataFrame(columns=["cell", "seed", "reason", "step"])
        contrasts = pd.DataFrame({"test_family": ["B-H1"], "p_signflip": [0.5]})
        h3 = pd.DataFrame({"test_family": [], "p_signflip": []})
        complete, reasons, status = rep.completeness(cells, runs, empty, contrasts, h3, {}, {})
        assert not complete and status["runs_finished"] == 1 and status["runs_listed"] == 14
        text = " ".join(reasons)
        assert "13 of 14 runs are not finished" in text
        assert "1 final models of B1 and B6 have no probe" in text
        assert "family B-H1 has 1 of 4" in text


def test_report_on_an_empty_store_is_partial_and_does_not_fail(tmp_path: Path):
    status = rep.generate_report(tmp_path / "report", tmp_path / "mlruns", _design())
    assert not status["complete"] and status["runs_finished"] == 0 and status["figures"] == 0
    assert "14 of 14 runs are not finished" in status["reasons"][0]
    assert "Status: PARTIAL" in (tmp_path / "report" / "summary.md").read_text()


def test_report_reads_a_store_copied_from_another_machine(store, tmp_path, monkeypatch):
    """The absolute artifact paths in a copied store point nowhere; the report must not care."""
    moved = tmp_path / "copied_store"
    shutil.copytree(store["root"] / "mlruns", moved)

    def refuse(*_args, **_kwargs):
        raise AssertionError("the artifact was not looked up inside the store")

    monkeypatch.setattr(mlflow.artifacts, "download_artifacts", refuse)
    status = rep.generate_report(tmp_path / "report", moved, store["cells"])
    assert status["runs_finished"] == 14 and status["probes"] == 6
    assert status["p_values"] == store["status"]["p_values"]
    here = pd.read_csv(tmp_path / "report" / "contrasts.csv")
    there = pd.read_csv(store["root"] / "report" / "contrasts.csv")
    pd.testing.assert_frame_equal(here, there)


def test_runs_on_two_kinds_of_device_keep_the_report_partial(store):
    runs = pd.read_csv(store["root"] / "report" / "runs.csv")
    assert set(runs["device"]) == {"cpu"}
    runs.loc[0, "device"] = "cuda"
    empty = pd.DataFrame(columns=["cell", "seed"])
    frame = pd.DataFrame(columns=["test_family", "p_signflip"])
    _, reasons, _ = rep.completeness(store["cells"], runs, empty, frame, frame, {}, {})
    assert "runs were made on more than one kind of device (cpu, cuda)" in reasons
