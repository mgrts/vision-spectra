"""Tables and figures of Track B of the large-ViT study, rebuilt from the logged runs.

Everything here follows section 8 of ``docs/PROTOCOL_LARGE_VIT.md``: the descriptors are
measured on the final model of each run, the unit is the seed, every contrast is a mean
paired difference with a BCa interval and an exact sign-flip p-value, and Holm correction is
applied within the families B-H1, B-LR, B-OPT and B-H3. ``summary.md`` is written from the
same tables, so no number is typed by hand. The report is marked PARTIAL, with the reasons,
until every run of the design is finished or excluded.

The singular values are read from the ``spectra/step_*.npz`` artifacts of the experiments
``largevit_{cell}``; the probe of section 8.6 from ``largevit_truncation``; the Gaussian
control from ``checkpoints_control`` (Track A). The descriptors are those of
``metrics/spectrum_descriptors.py``. ``hill`` is the Hill tail index and
``rank_decay_slope`` the rank-decay slope; they are different quantities.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from loguru import logger

from vision_spectra.analysis.checkpoint_report import (
    BLUE,
    FAMILIES,
    FAMILY_KIND,
    HILL_RULE_LABEL,
    HILL_RULES,
    INK,
    MUTED,
    ORANGE,
    RC,
    _fmt,
    _markdown_table,
    _save,
    control_table,
    load_collection,
)
from vision_spectra.experiments.run_largevit import (
    TRUNCATION_EXPERIMENT,
    artifact_path,
    experiment_name,
    latest_finished_runs,
    matches_design,
)
from vision_spectra.experiments.run_spectral_analysis import ScenarioConfig, build_study_set
from vision_spectra.metrics import paired
from vision_spectra.metrics.spectrum_descriptors import (
    hill_alpha_sv,
    rank_decay_slope_sv,
    spectral_entropy_sv,
    stable_rank_sv,
)
from vision_spectra.settings import MLRUNS_DIR, PROJECT_ROOT

OUTPUT_DIR = PROJECT_ROOT / "references" / "figures" / "large_vit" / "track_b"

PRIMARY: tuple[str, ...] = ("hill", "rel_stable_rank_change")
SECONDARY: tuple[str, ...] = (
    "rel_stable_rank",
    "rank_decay_slope",
    "entropy_norm",
    *(name for name in HILL_RULES if name != "hill"),
)
DESCRIPTORS: tuple[str, ...] = (*PRIMARY, *SECONDARY)
DESCRIPTOR_LABEL: dict[str, str] = {
    "hill": "Hill tail index (10 % tail)",
    "rel_stable_rank_change": "relative change of stable rank (vs step 0)",
    "rel_stable_rank": "relative stable rank (vs Gaussian control)",
    "rank_decay_slope": "rank-decay slope",
    "entropy_norm": "normalised spectral entropy",
}
SCOPES: tuple[str, ...] = ("model", *FAMILIES)
DATA: tuple[str, ...] = ("path", "oct")
DATA_LABEL = {"path": "PathMNIST", "oct": "OCTMNIST"}
ARCH_BY_WIDTH = {384: "S/16", 768: "B/16"}
FAMILY_SIZES = {"B-H1": 4, "B-LR": 8, "B-OPT": 4, "B-H3": 7}
SMALL_RATIO = 0.25
EQUIVALENCE_MARGIN = 0.03
PROBE_SCOPES: tuple[str, ...] = ("all", *FAMILIES)


# =============================================================================
# Loading
# =============================================================================


@dataclass
class LoadedRun:
    """One finished run with the singular values of every stored step."""

    cell: str
    seed: int
    run_id: str
    params: dict[str, str]
    metrics: dict[str, float]
    steps: dict[int, dict[str, np.ndarray]] = field(repr=False)


def _load_steps(run: Any) -> dict[int, dict[str, np.ndarray]]:
    folder = artifact_path(run, "spectra")
    steps: dict[int, dict[str, np.ndarray]] = {}
    for path in sorted(folder.glob("step_*.npz")):
        match = re.fullmatch(r"step_(\d+)\.npz", path.name)
        if match:
            with np.load(path) as archive:
                steps[int(match.group(1))] = {name: archive[name] for name in archive.files}
    return steps


def load_runs(configs: list[ScenarioConfig]) -> list[LoadedRun]:
    """The latest finished run per seed of every cell, for the seeds of the design."""
    loaded = []
    for cell in configs:
        for seed, run in sorted(latest_finished_runs(cell).items()):
            if seed in cell.seeds:
                loaded.append(
                    LoadedRun(
                        cell=cell.name,
                        seed=seed,
                        run_id=run.info.run_id,
                        params=dict(run.data.params),
                        metrics=dict(run.data.metrics),
                        steps=_load_steps(run),
                    )
                )
    return loaded


def diverged_runs(configs: list[ScenarioConfig]) -> pd.DataFrame:
    """Runs excluded under section 8.9: the training loss became non-finite."""
    client = mlflow.tracking.MlflowClient()
    rows = []
    for cell in configs:
        experiment = client.get_experiment_by_name(experiment_name(cell.name))
        if experiment is None:
            continue
        finished = set(latest_finished_runs(cell))
        for run in client.search_runs([experiment.experiment_id], max_results=5000):
            if not matches_design(cell, run):
                continue
            seed = int(run.data.params["seed"])
            if run.data.tags.get("exclusion") == "diverged" and seed not in finished:
                rows.append(
                    {
                        "cell": cell.name,
                        "seed": seed,
                        "reason": "training loss not finite",
                        "step": run.data.tags.get("diverged_at_step", ""),
                    }
                )
    frame = pd.DataFrame(rows, columns=["cell", "seed", "reason", "step"])
    return frame.drop_duplicates(["cell", "seed"]).reset_index(drop=True)


def control_stable_ranks() -> dict[tuple[str, str], float]:
    """Mean stable rank of the Gaussian control per (architecture, matrix shape)."""
    runs = load_collection("control")
    if not runs:
        return {}
    table = control_table(runs)
    means = table.groupby(["arch", "kind"])["stable_rank"].mean()
    return {(str(arch), str(kind)): float(value) for (arch, kind), value in means.items()}


# =============================================================================
# Descriptors
# =============================================================================


def _strict_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()) if array.size and np.all(np.isfinite(array)) else float("nan")


def _matrix_descriptors(s: np.ndarray, initial: float, control: float) -> dict[str, float]:
    stable = stable_rank_sv(s)
    out = {name: hill_alpha_sv(s, **rule) for name, rule in HILL_RULES.items()}
    out["rel_stable_rank_change"] = stable / initial - 1.0
    out["rel_stable_rank"] = stable / control - 1.0
    out["rank_decay_slope"] = rank_decay_slope_sv(s)
    out["entropy_norm"] = spectral_entropy_sv(s, normalised=True)
    return out


def descriptor_table(
    runs: list[LoadedRun],
    configs: list[ScenarioConfig],
    control: dict[tuple[str, str], float],
) -> pd.DataFrame:
    """Long table: one row per run, stored step, scope (model or family) and descriptor."""
    width = {c.name: c.embed_dim for c in configs}
    rows = []
    for run in runs:
        if 0 not in run.steps:
            logger.warning(f"{run.cell} seed {run.seed}: no spectra at step 0, run left out")
            continue
        arch = ARCH_BY_WIDTH.get(width[run.cell], "")
        initial = {name: stable_rank_sv(s) for name, s in run.steps[0].items()}
        for step, values in sorted(run.steps.items()):
            per_matrix = {
                name: _matrix_descriptors(
                    s,
                    initial[name],
                    control.get((arch, FAMILY_KIND[name.split("_", 1)[1]]), float("nan")),
                )
                for name, s in values.items()
            }
            for scope in SCOPES:
                members = [
                    d for n, d in per_matrix.items() if scope == "model" or n.endswith(f"_{scope}")
                ]
                for descriptor in DESCRIPTORS:
                    rows.append(
                        {
                            "cell": run.cell,
                            "seed": run.seed,
                            "step": step,
                            "scope": scope,
                            "descriptor": descriptor,
                            "value": _strict_mean([m[descriptor] for m in members]),
                        }
                    )
    return pd.DataFrame(rows, columns=["cell", "seed", "step", "scope", "descriptor", "value"])


def final_table(descriptors: pd.DataFrame, configs: list[ScenarioConfig]) -> pd.DataFrame:
    """The rows of the last step of each cell (section 8.4)."""
    last = {c.name: c.total_steps for c in configs}
    if descriptors.empty:
        return descriptors.copy()
    mask = descriptors["step"] == descriptors["cell"].map(last)
    return descriptors[mask].drop(columns="step").reset_index(drop=True)


def runs_table(runs: list[LoadedRun]) -> pd.DataFrame:
    rows = [
        {
            "cell": run.cell,
            "seed": run.seed,
            "val_accuracy": run.metrics.get("final/val_accuracy", np.nan),
            "test_accuracy": run.metrics.get("final/test_accuracy", np.nan),
            "images_per_s": run.metrics.get("images_per_s", np.nan),
            "wall_time_h": run.metrics.get("wall_time_s", np.nan) / 3600.0,
            "device": run.params.get("device", ""),
            "device_name": run.params.get("device_name", ""),
            "torch": run.params.get("torch", ""),
            "precision": run.params.get("precision", ""),
            "git_commit": run.params.get("git_commit", "")[:10],
            "git_dirty": run.params.get("git_dirty", ""),
            "config_hash": run.params.get("config_hash", ""),
        }
        for run in runs
    ]
    return pd.DataFrame(rows)


def cell_summary(
    final: pd.DataFrame, runs: pd.DataFrame, configs: list[ScenarioConfig]
) -> pd.DataFrame:
    """Per cell: finished seeds, mean and SD of the primary descriptors and the accuracy."""
    rows = []
    for cell in configs:
        row: dict[str, Any] = {"cell": cell.name, "group": cell.group, "seeds": len(cell.seeds)}
        mine = runs[runs["cell"] == cell.name] if not runs.empty else runs
        row["finished"] = int(len(mine))
        for descriptor in PRIMARY:
            values = (
                final[
                    (final["cell"] == cell.name)
                    & (final["scope"] == "model")
                    & (final["descriptor"] == descriptor)
                ]["value"]
                if not final.empty
                else pd.Series(dtype=float)
            )
            row[f"{descriptor}_mean"] = values.mean() if len(values) else np.nan
            row[f"{descriptor}_sd"] = values.std(ddof=1) if len(values) > 1 else np.nan
        for column in ("val_accuracy", "test_accuracy"):
            values = mine[column].dropna() if len(mine) else pd.Series(dtype=float)
            row[f"{column}_mean"] = values.mean() if len(values) else np.nan
            row[f"{column}_sd"] = values.std(ddof=1) if len(values) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# Contrasts (section 8.5)
# =============================================================================


@dataclass(frozen=True)
class Contrast:
    """A weighted sum of cells, evaluated seed by seed. Roles are ``{data}_{variant}``."""

    name: str
    family: str
    terms: tuple[tuple[float, str], ...]


def _data_contrast(variant: str, label: str, family: str = "") -> Contrast:
    return Contrast(
        f"C_data({label})", family, ((1.0, f"path_{variant}"), (-1.0, f"oct_{variant}"))
    )


def _mean_step_contrast(name: str, later: str, earlier: str, family: str = "") -> Contrast:
    terms = tuple((w, f"{d}_{v}") for d in DATA for w, v in ((0.5, later), (-0.5, earlier)))
    return Contrast(name, family, terms)


def contrast_definitions() -> list[Contrast]:
    out = [
        _data_contrast("s", "S", "B-H1"),
        _mean_step_contrast("C_steps", "s", "quarter", "B-H1"),
        *(Contrast(f"C_steps({d})", "", ((1.0, f"{d}_s"), (-1.0, f"{d}_quarter"))) for d in DATA),
        _mean_step_contrast("C_long", "4s", "s"),
        *(Contrast(f"C_long({d})", "", ((1.0, f"{d}_4s"), (-1.0, f"{d}_s"))) for d in DATA),
        _data_contrast("quarter", "S/4"),
        _data_contrast("4s", "4S"),
        _data_contrast("lrhalf", "lrhalf"),
        _data_contrast("lrdouble", "lrdouble"),
        _data_contrast("sgd", "sgd"),
    ]
    for d in DATA:
        for variant in ("lrhalf", "lrdouble"):
            out.append(
                Contrast(f"{variant}-S({d})", "B-LR", ((1.0, f"{d}_{variant}"), (-1.0, f"{d}_s")))
            )
    for d in DATA:
        out.append(Contrast(f"sgd-S({d})", "B-OPT", ((1.0, f"{d}_sgd"), (-1.0, f"{d}_s"))))
    return out


def role_of(cell: str, arch: str = "s16") -> str | None:
    """``s16_path_quarter`` -> ``path_quarter``; ``None`` for cells of another architecture."""
    prefix = f"{arch}_"
    return cell[len(prefix) :] if cell.startswith(prefix) else None


def role_table(
    final: pd.DataFrame, descriptor: str, scope: str, arch: str = "s16"
) -> pd.DataFrame:
    """Seeds in rows, roles in columns, for one descriptor and scope."""
    if final.empty:
        return pd.DataFrame()
    part = final[(final["descriptor"] == descriptor) & (final["scope"] == scope)].copy()
    part["role"] = part["cell"].map(lambda c: role_of(c, arch))
    part = part.dropna(subset=["role"])
    return part.pivot_table(index="seed", columns="role", values="value", aggfunc="first")


def evaluate_contrast(table: pd.DataFrame, contrast: Contrast) -> np.ndarray:
    """Paired values of a contrast over the seeds that have every cell it needs."""
    roles = [role for _, role in contrast.terms]
    if table.empty or any(role not in table.columns for role in roles):
        return np.array([], dtype=np.float64)
    complete = table[roles].dropna()
    return sum(w * complete[role] for w, role in contrast.terms).to_numpy(dtype=np.float64)


def exact_signflip_p(diff: np.ndarray) -> float:
    """``paired.signflip_p``, with the value 1 when every difference is zero.

    The required rank lives on a coarse grid, so a contrast can be zero in every seed. Every
    sign pattern then ties with the observed one and the exact p-value is 1;
    ``paired.signflip_p`` returns NaN there.
    """
    if diff.size >= 2 and np.all(diff == 0):
        return 1.0
    return paired.signflip_p(diff) if diff.size else float("nan")


def _contrast_row(diff: np.ndarray) -> dict[str, Any]:
    if diff.size >= 2:
        low, high, method = paired.bootstrap_ci_with_method(diff)
    else:
        low, high, method = float("nan"), float("nan"), "none"
    return {
        "n_seeds": int(diff.size),
        "mean_diff": float(diff.mean()) if diff.size else np.nan,
        "ci_low": low,
        "ci_high": high,
        "ci_method": method,
        "n_positive": int((diff > 0).sum()),
        "p_signflip": exact_signflip_p(diff),
        "p_floor": 2.0 / 2.0**diff.size if diff.size else np.nan,
    }


def _apply_holm(table: pd.DataFrame) -> pd.DataFrame:
    table["p_holm"] = np.nan
    for family in sorted(set(table["test_family"]) - {""}):
        mask = (table["test_family"] == family) & table["p_signflip"].notna()
        if mask.any():
            table.loc[mask, "p_holm"] = paired.holm(table.loc[mask, "p_signflip"].to_numpy())
    return table


def spectral_contrasts(final: pd.DataFrame, failed_cells: set[str]) -> pd.DataFrame:
    """Every contrast of section 8.5 for every descriptor and scope.

    P-values enter a family only for the primary descriptors as model means. The cells in
    ``failed_cells`` (more than half of the seeds excluded) take their contrasts with them.
    """
    usable = final[~final["cell"].isin(failed_cells)] if not final.empty else final
    rows = []
    for descriptor in DESCRIPTORS:
        for scope in SCOPES:
            table = role_table(usable, descriptor, scope)
            for contrast in contrast_definitions():
                tested = descriptor in PRIMARY and scope == "model" and contrast.family
                rows.append(
                    {
                        "descriptor": descriptor,
                        "scope": scope,
                        "contrast": contrast.name,
                        "test_family": contrast.family if tested else "",
                        **_contrast_row(evaluate_contrast(table, contrast)),
                    }
                )
    return _apply_holm(pd.DataFrame(rows))


def ratio_table(final: pd.DataFrame, failed_cells: set[str]) -> pd.DataFrame:
    """``R = |mean C_data(S)| / |mean step contrast|`` with its bootstrap interval."""
    usable = final[~final["cell"].isin(failed_cells)] if not final.empty else final
    by_name = {c.name: c for c in contrast_definitions()}
    rows = []
    for descriptor in PRIMARY:
        for scope in SCOPES:
            table = role_table(usable, descriptor, scope)
            for denominator in ("C_steps", "C_long"):
                needed = sorted(
                    {r for name in ("C_data(S)", denominator) for _, r in by_name[name].terms}
                )
                if table.empty or any(role not in table.columns for role in needed):
                    complete = pd.DataFrame()
                else:
                    complete = table[needed].dropna()
                c_data = evaluate_contrast(complete, by_name["C_data(S)"])
                c_steps = evaluate_contrast(complete, by_name[denominator])
                if c_data.size >= 2:
                    ratio, low, high = paired.ratio_bootstrap_ci(c_data, c_steps)
                else:
                    ratio, low, high = float("nan"), float("nan"), float("nan")
                rows.append(
                    {
                        "descriptor": descriptor,
                        "scope": scope,
                        "denominator": denominator,
                        "primary": denominator == "C_steps" and scope == "model",
                        "n_seeds": int(c_data.size),
                        "ratio": ratio,
                        "ci_low": low,
                        "ci_high": high,
                        "h1_supported": bool(np.isfinite(high) and high < 1.0),
                        "data_effect_small": bool(np.isfinite(high) and high < SMALL_RATIO),
                    }
                )
    return pd.DataFrame(rows)


def equivalence_table(final: pd.DataFrame, failed_cells: set[str]) -> pd.DataFrame:
    """90 % interval of ``C_data(S)`` for the relative stable rank against the margin."""
    usable = final[~final["cell"].isin(failed_cells)] if not final.empty else final
    table = role_table(usable, "rel_stable_rank_change", "model")
    diff = evaluate_contrast(table, _data_contrast("s", "S"))
    if diff.size >= 2:
        low, high = paired.bootstrap_ci(diff, confidence_level=0.90)
    else:
        low, high = float("nan"), float("nan")
    inside = bool(np.isfinite(low) and low > -EQUIVALENCE_MARGIN and high < EQUIVALENCE_MARGIN)
    return pd.DataFrame(
        [
            {
                "descriptor": "rel_stable_rank_change",
                "contrast": "C_data(S)",
                "n_seeds": int(diff.size),
                "mean_diff": float(diff.mean()) if diff.size else np.nan,
                "ci90_low": low,
                "ci90_high": high,
                "margin": EQUIVALENCE_MARGIN,
                "equivalent": inside,
            }
        ]
    )


def trajectory_table(descriptors: pd.DataFrame) -> pd.DataFrame:
    """Mean, minimum and maximum over seeds of the primary descriptors at every stored step."""
    if descriptors.empty:
        return pd.DataFrame()
    part = descriptors[(descriptors["scope"] == "model") & descriptors["descriptor"].isin(PRIMARY)]
    grouped = part.groupby(["cell", "descriptor", "step"])["value"]
    return grouped.agg(["mean", "min", "max", "count"]).reset_index()


def vit_b_table(final: pd.DataFrame, configs: list[ScenarioConfig]) -> pd.DataFrame:
    """ViT-B beside ViT-S for the same seed and data set (section 8.7); no test."""
    rows = []
    if final.empty:
        return pd.DataFrame()
    model = final[(final["scope"] == "model") & final["descriptor"].isin(PRIMARY)]
    for cell in (c for c in configs if c.name.startswith("b16_")):
        twin = "s16_" + cell.name[len("b16_") :]
        for seed in cell.seeds:
            for descriptor in PRIMARY:

                def value(name: str, seed: int = seed, descriptor: str = descriptor) -> float:
                    hit = model[
                        (model["cell"] == name)
                        & (model["seed"] == seed)
                        & (model["descriptor"] == descriptor)
                    ]["value"]
                    return float(hit.iloc[0]) if len(hit) else float("nan")

                rows.append(
                    {
                        "data": cell.dataset_name,
                        "seed": seed,
                        "descriptor": descriptor,
                        "vit_s": value(twin),
                        "vit_b": value(cell.name),
                    }
                )
    return pd.DataFrame(rows)


def precision_table(final: pd.DataFrame, configs: list[ScenarioConfig]) -> pd.DataFrame:
    """Single precision minus mixed precision for the B1 pair of seed 42, if it was run."""
    rows = []
    if final.empty:
        return pd.DataFrame()
    model = final[final["scope"] == "model"]
    for cell in (c for c in configs if c.name.endswith("_s_fp32")):
        twin = cell.name[: -len("_fp32")]
        for descriptor in DESCRIPTORS:
            part = model[model["descriptor"] == descriptor]
            wide = part.pivot_table(index="seed", columns="cell", values="value", aggfunc="first")
            if cell.name in wide.columns and twin in wide.columns:
                both = wide[[cell.name, twin]].dropna()
                for seed, (single, mixed) in both.iterrows():
                    rows.append(
                        {
                            "cell": twin,
                            "seed": seed,
                            "descriptor": descriptor,
                            "fp32": single,
                            "amp": mixed,
                            "difference": single - mixed,
                        }
                    )
    return pd.DataFrame(rows)


# =============================================================================
# Probe B5 (section 8.6)
# =============================================================================


def load_probes(runs: list[LoadedRun]) -> dict[tuple[str, int], dict[str, Any]]:
    """The probe of every run, if one was logged for exactly that run."""
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(TRUNCATION_EXPERIMENT)
    if experiment is None:
        return {}
    current = {run.run_id: (run.cell, run.seed) for run in runs}
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for probe in client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
        max_results=5000,
    ):
        key = current.get(probe.data.params.get("source_run_id", ""))
        if key is not None:
            path = artifact_path(probe, "probe.json")
            out[key] = json.loads(Path(path).read_text())
    return out


def probe_tables(
    probes: dict[tuple[str, int], dict[str, Any]], configs: list[ScenarioConfig]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Required ranks, rank profiles and head-drop profiles as long tables."""
    uniform = {c.name: 100.0 / c.num_classes for c in configs}
    required, profile, head = [], [], []
    for (cell, seed), probe in sorted(probes.items()):
        reference = float(probe["reference_accuracy"])
        floor = float(probe.get("constant_prediction_accuracy", uniform[cell]))
        for scope, rank in probe["required_rank"].items():
            required.append(
                {
                    "cell": cell,
                    "seed": seed,
                    "scope": scope,
                    "required_rank": int(rank),
                    "log2_required_rank": float(np.log2(rank)),
                }
            )
        for scope, values in probe["rank_profile"].items():
            for rank, accuracy in values.items():
                profile.append(
                    {
                        "cell": cell,
                        "seed": seed,
                        "scope": scope,
                        "rank": int(rank),
                        "accuracy": float(accuracy),
                        "reference_accuracy": reference,
                    }
                )
        for scope, values in probe["head_drop_profile"].items():
            for count, accuracy in values.items():
                above = reference - floor
                head.append(
                    {
                        "cell": cell,
                        "seed": seed,
                        "scope": scope,
                        "n_removed": int(count),
                        "accuracy": float(accuracy),
                        "reference_accuracy": reference,
                        "constant_prediction_accuracy": floor,
                        "share_above_constant": (float(accuracy) - floor) / above
                        if above > 0
                        else np.nan,
                    }
                )
    return (
        pd.DataFrame(
            required, columns=["cell", "seed", "scope", "required_rank", "log2_required_rank"]
        ),
        pd.DataFrame(profile),
        pd.DataFrame(head),
    )


def h3_contrasts(required: pd.DataFrame, failed_cells: set[str]) -> pd.DataFrame:
    """``log2 r(path) - log2 r(oct)`` at S, for all matrices and per family (B-H3)."""
    contrast = _data_contrast("s", "S", "B-H3")
    rows = []
    usable = required[~required["cell"].isin(failed_cells)] if not required.empty else required
    for scope in PROBE_SCOPES:
        part = usable[usable["scope"] == scope].copy() if not usable.empty else usable
        if part.empty:
            table = pd.DataFrame()
        else:
            part["role"] = part["cell"].map(role_of)
            table = part.dropna(subset=["role"]).pivot_table(
                index="seed", columns="role", values="log2_required_rank", aggfunc="first"
            )
        rows.append(
            {
                "descriptor": "log2_required_rank",
                "scope": scope,
                "contrast": contrast.name,
                "test_family": "B-H3",
                "primary": scope == "all",
                **_contrast_row(evaluate_contrast(table, contrast)),
            }
        )
    return _apply_holm(pd.DataFrame(rows))


# =============================================================================
# Figures
# =============================================================================

STEP_TICKS = (0, 250, 1_000, 4_000, 17_500, 70_000, 280_000)
STEP_TICK_LABEL = {
    0: "0",
    250: "250",
    1_000: "1k",
    4_000: "4k",
    17_500: "17.5k",
    70_000: "70k",
    280_000: "280k",
}
BUDGET_STYLE = {"quarter": (":", "S/4"), "s": ("-", "S"), "4s": ("--", "4S")}
DATA_COLOUR = {"path": BLUE, "oct": ORANGE}


def figure_trajectories(trajectory: pd.DataFrame, output_dir: Path) -> list[Path]:
    """The two primary descriptors against the optimiser step, for the B1 and B2 cells."""
    if trajectory.empty:
        return []
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
        drawn = False
        for ax, descriptor in zip(axes, PRIMARY, strict=True):
            for data in DATA:
                for variant, (style, _) in BUDGET_STYLE.items():
                    part = trajectory[
                        (trajectory["cell"] == f"s16_{data}_{variant}")
                        & (trajectory["descriptor"] == descriptor)
                    ].sort_values("step")
                    if part.empty:
                        continue
                    drawn = True
                    ax.plot(part["step"], part["mean"], style, color=DATA_COLOUR[data], lw=2)
                    ax.fill_between(
                        part["step"],
                        part["min"],
                        part["max"],
                        color=DATA_COLOUR[data],
                        alpha=0.12,
                        lw=0,
                    )
            ax.set_xscale("symlog", linthresh=250)
            top = float(trajectory["step"].max())
            ticks = [t for t in STEP_TICKS if t <= top]
            ax.set_xticks(ticks, [STEP_TICK_LABEL.get(t, str(t)) for t in ticks])
            ax.minorticks_off()
            ax.set_xlabel("optimiser step")
            ax.set_title(DESCRIPTOR_LABEL[descriptor], fontsize=9, loc="left")
        handles = [
            plt.Line2D([], [], color=DATA_COLOUR[d], lw=2, label=DATA_LABEL[d]) for d in DATA
        ]
        handles += [
            plt.Line2D([], [], color=MUTED, lw=2, ls=style, label=f"budget {label}")
            for style, label in BUDGET_STYLE.values()
        ]
        fig.legend(
            handles=handles, fontsize=8, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08)
        )
        fig.suptitle(
            "ViT-S/16: model means over seeds, band = range over seeds",
            fontsize=9,
            x=0.01,
            y=1.03,
            ha="left",
        )
        if not drawn:
            plt.close(fig)
            return []
        return _save(fig, output_dir, "fig_trajectories")


def figure_contrasts(contrasts: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Mean paired differences with their intervals, model means of the primary descriptors."""
    part = contrasts[(contrasts["scope"] == "model") & contrasts["descriptor"].isin(PRIMARY)]
    part = part[part["n_seeds"] >= 2]
    if part.empty:
        return []
    with plt.rc_context(RC):
        names = list(dict.fromkeys(part["contrast"]))
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.28 * len(names) + 1.4), sharey=True)
        for ax, descriptor in zip(axes, PRIMARY, strict=True):
            rows = part[part["descriptor"] == descriptor].set_index("contrast").reindex(names)
            y = np.arange(len(names))[::-1]
            colours = [INK if f else MUTED for f in rows["test_family"].fillna("") != ""]
            ax.hlines(y, rows["ci_low"], rows["ci_high"], colors=colours, lw=2)
            ax.scatter(rows["mean_diff"], y, c=colours, s=22, zorder=3)
            ax.axvline(0.0, color=MUTED, lw=0.8)
            ax.set_yticks(
                y,
                [
                    f"{name} (n={int(n) if np.isfinite(n) else 0})"
                    for name, n in zip(names, rows["n_seeds"], strict=True)
                ],
                fontsize=8,
            )
            ax.set_title(DESCRIPTOR_LABEL[descriptor], fontsize=9, loc="left")
            ax.set_xlabel("mean paired difference, 95 % BCa interval")
        fig.suptitle(
            "Contrasts of the final models (dark: in a Holm family; grey: reported without one)",
            fontsize=9,
            x=0.01,
            y=1.03,
            ha="left",
        )
        return _save(fig, output_dir, "fig_contrasts")


def figure_tail_sensitivity(contrasts: pd.DataFrame, output_dir: Path) -> list[Path]:
    """``C_data(S)`` and ``C_steps`` of the Hill index under every tail rule."""
    part = contrasts[
        (contrasts["scope"] == "model")
        & contrasts["descriptor"].isin(HILL_RULES)
        & contrasts["contrast"].isin(["C_data(S)", "C_steps"])
        & (contrasts["n_seeds"] >= 2)
    ]
    if part.empty:
        return []
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        rules = [rule for rule in HILL_RULES if rule in set(part["descriptor"])]
        for offset, (name, colour) in zip(
            (-0.12, 0.12), (("C_data(S)", BLUE), ("C_steps", ORANGE)), strict=True
        ):
            rows = part[part["contrast"] == name].set_index("descriptor").reindex(rules)
            x = np.arange(len(rules)) + offset
            ax.vlines(x, rows["ci_low"], rows["ci_high"], color=colour, lw=2)
            ax.scatter(x, rows["mean_diff"], color=colour, s=22, zorder=3, label=name)
        ax.axhline(0.0, color=MUTED, lw=0.8)
        ax.set_xticks(np.arange(len(rules)), [HILL_RULE_LABEL[r] for r in rules])
        ax.set_xlabel("tail used by the Hill estimator")
        ax.set_ylabel("mean paired difference")
        ax.legend(fontsize=8)
        ax.set_title("Hill tail index: sensitivity to the tail rule", fontsize=9, loc="left")
        return _save(fig, output_dir, "fig_tail_sensitivity")


def figure_rank_profile(profile: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Accuracy against the rank kept, all families truncated together, B1 cells."""
    if profile.empty:
        return []
    part = profile[
        (profile["scope"] == "all") & profile["cell"].isin([f"s16_{d}_s" for d in DATA])
    ]
    if part.empty:
        return []
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for data in DATA:
            rows = part[part["cell"] == f"s16_{data}_s"]
            stats = rows.groupby("rank")["accuracy"].agg(["mean", "min", "max"]).reset_index()
            if stats.empty:
                continue
            ax.plot(
                stats["rank"],
                stats["mean"],
                color=DATA_COLOUR[data],
                lw=2,
                marker="o",
                ms=4,
                label=DATA_LABEL[data],
            )
            ax.fill_between(
                stats["rank"],
                stats["min"],
                stats["max"],
                color=DATA_COLOUR[data],
                alpha=0.12,
                lw=0,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("rank kept in every block matrix")
        ax.set_ylabel("validation accuracy, %")
        ax.legend(fontsize=8)
        ax.set_title(
            "ViT-S/16 at S steps: accuracy after rank truncation (band = range over seeds)",
            fontsize=9,
            loc="left",
        )
        return _save(fig, output_dir, "fig_rank_profile")


# =============================================================================
# Completeness and summary
# =============================================================================


def failed_cells_of(configs: list[ScenarioConfig], exclusions: pd.DataFrame) -> set[str]:
    """Cells with more than half of their seeds excluded (section 8.9)."""
    counts = exclusions.groupby("cell")["seed"].nunique() if not exclusions.empty else {}
    return {c.name for c in configs if counts.get(c.name, 0) > len(c.seeds) / 2}


def completeness(
    configs: list[ScenarioConfig],
    runs: pd.DataFrame,
    exclusions: pd.DataFrame,
    contrasts: pd.DataFrame,
    h3: pd.DataFrame,
    probes: dict[tuple[str, int], dict[str, Any]],
    control: dict[tuple[str, str], float],
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    finished = set(zip(runs["cell"], runs["seed"], strict=True)) if not runs.empty else set()
    excluded = (
        set(zip(exclusions["cell"], exclusions["seed"], strict=True))
        if not exclusions.empty
        else set()
    )
    listed = [(c.name, seed) for c in configs for seed in c.seeds]
    missing = [job for job in listed if job not in finished and job not in excluded]
    if missing:
        reasons.append(f"{len(missing)} of {len(listed)} runs are not finished")
    counts: dict[str, int] = {}
    for family, size in FAMILY_SIZES.items():
        source = h3 if family == "B-H3" else contrasts
        have = int(((source["test_family"] == family) & source["p_signflip"].notna()).sum())
        counts[family] = have
        if have != size:
            reasons.append(f"family {family} has {have} of {size} p-values")
    need_probe = [
        job
        for job in finished
        if job[0].endswith("_s") and (job[0].startswith("s16_") or job[0].startswith("b16_"))
    ]
    devices = sorted(set(runs["device"])) if "device" in runs.columns else []
    if len(devices) > 1:
        reasons.append(
            "runs were made on more than one kind of device (" + ", ".join(devices) + ")"
        )
    without = [job for job in need_probe if job not in probes]
    if without:
        reasons.append(f"{len(without)} final models of B1 and B6 have no probe")
    for arch in sorted({ARCH_BY_WIDTH.get(c.embed_dim, "") for c in configs}):
        if not arch or (arch, "square") not in control or (arch, "mlp") not in control:
            reasons.append(f"no Gaussian control for architecture {arch or 'unknown'}")
    status = {
        "complete": not reasons,
        "reasons": reasons,
        "runs_listed": len(listed),
        "runs_finished": len([job for job in listed if job in finished]),
        "runs_excluded": len([job for job in listed if job in excluded and job not in finished]),
        "p_values": counts,
        "probes": len(probes),
    }
    return not reasons, reasons, status


def _contrast_view(
    table: pd.DataFrame, family: str | None, descriptors: tuple[str, ...]
) -> pd.DataFrame:
    part = table[(table["scope"] == "model") & table["descriptor"].isin(descriptors)]
    part = (
        part[part["test_family"] == family]
        if family is not None
        else part[part["test_family"] == ""]
    )
    columns = [
        "descriptor",
        "contrast",
        "n_seeds",
        "mean_diff",
        "ci_low",
        "ci_high",
        "n_positive",
        "p_signflip",
        "p_floor",
    ]
    if family is not None:
        columns.append("p_holm")
    return part[columns].reset_index(drop=True)


def _summary_markdown(
    status: dict[str, Any],
    cells: pd.DataFrame,
    contrasts: pd.DataFrame,
    ratios: pd.DataFrame,
    equivalence: pd.DataFrame,
    h3: pd.DataFrame,
    vit_b: pd.DataFrame,
    precision: pd.DataFrame,
    exclusions: pd.DataFrame,
    failed: set[str],
) -> str:
    lines = ["# Track B: controlled training of ViT-S/16 and ViT-B/16 at 224 pixels", ""]
    if status["complete"]:
        lines.append("Status: COMPLETE.")
    else:
        lines.append("Status: PARTIAL. Nothing below is a result until the report is complete.")
        lines += [f"- {reason}" for reason in status["reasons"]]
    lines += [
        "",
        f"Runs: {status['runs_finished']} of {status['runs_listed']} finished, "
        f"{status['runs_excluded']} excluded. Probes: {status['probes']}.",
        "",
        "Written from the tables in this folder by `vision-spectra largevit report`. Definitions "
        "and families: `docs/PROTOCOL_LARGE_VIT.md`, section 8. `hill` is the Hill tail index; "
        "the rank-decay slope is a different quantity and is in `contrasts.csv` under its own "
        "name.",
        "",
        "## Cells",
        "",
        _markdown_table(cells),
        "",
        "## H1: data effect against step effect (final models)",
        "",
        _markdown_table(ratios[ratios["scope"] == "model"].drop(columns=["scope"])),
        "",
        "H1 is supported for a descriptor when the upper end of the interval of the ratio is "
        f"below 1; the data effect is called small below {SMALL_RATIO}. The primary ratio has "
        "`C_steps` in the denominator.",
        "",
        "Family B-H1:",
        "",
        _markdown_table(_contrast_view(contrasts, "B-H1", PRIMARY)),
        "",
        "Equivalence of the relative change of stable rank at S (90 % interval against the "
        "margin):",
        "",
        _markdown_table(equivalence),
        "",
        "## Learning rate (B-LR) and optimiser (B-OPT)",
        "",
        "With n seeds the exact sign-flip p-value cannot be below 2 / 2^n (`p_floor`): 0.0625 "
        "for five seeds. A contrast with five seeds cannot be significant at 0.05 and is read "
        "from its interval.",
        "",
        _markdown_table(_contrast_view(contrasts, "B-LR", PRIMARY)),
        "",
        _markdown_table(_contrast_view(contrasts, "B-OPT", PRIMARY)),
        "",
        "## Contrasts reported without a family",
        "",
        _markdown_table(_contrast_view(contrasts, None, PRIMARY)),
        "",
        "## H3: directions needed for the accuracy (B-H3)",
        "",
        _markdown_table(
            h3[
                [
                    "scope",
                    "primary",
                    "n_seeds",
                    "mean_diff",
                    "ci_low",
                    "ci_high",
                    "n_positive",
                    "p_signflip",
                    "p_holm",
                ]
            ]
        ),
        "",
        "The contrast is `log2 r(path) - log2 r(oct)` of the required rank at S. H3 is read "
        "together with `C_data(S)` above (protocol, section 8.6).",
        "",
        "## ViT-B/16 (one seed, descriptive)",
        "",
        _markdown_table(vit_b) if not vit_b.empty else "No ViT-B run is finished.",
        "",
    ]
    if not precision.empty:
        lines += ["## Precision", "", _markdown_table(precision), ""]
    lines += ["## Exclusions", ""]
    if exclusions.empty:
        lines.append("No run was excluded.")
    else:
        lines.append(_markdown_table(exclusions))
        if failed:
            lines.append("")
            lines.append(
                "Cells reported as failed (more than half of the seeds excluded): "
                + ", ".join(sorted(failed))
                + "."
            )
    lines += [
        "",
        "## Limits",
        "",
        "- Two data sets, both medical images at one resolution; a difference between them is "
        "a difference between these two data sets.",
        "- ViT-B has one seed per cell and no test.",
        "- Runs on MPS and CUDA are not bit-reproducible.",
        "- Tail indices of ViT-S and ViT-B are not compared with each other.",
        "",
    ]
    return "\n".join(lines)


def generate_report(
    output_dir: Path = OUTPUT_DIR,
    tracking_dir: Path = MLRUNS_DIR,
    configs: list[ScenarioConfig] | None = None,
) -> dict[str, Any]:
    """Rebuild every Track B table and figure; return the status that is also written."""
    mlflow.set_tracking_uri(str(tracking_dir))
    configs = configs if configs is not None else build_study_set("largevit")
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(configs)
    control = control_stable_ranks()
    descriptors = descriptor_table(runs, configs, control)
    final = final_table(descriptors, configs)
    run_rows = runs_table(runs)
    exclusions = diverged_runs(configs)
    failed = failed_cells_of(configs, exclusions)

    contrasts = spectral_contrasts(final, failed)
    ratios = ratio_table(final, failed)
    equivalence = equivalence_table(final, failed)
    trajectory = trajectory_table(descriptors)
    probes = load_probes(runs)
    required, profile, head = probe_tables(probes, configs)
    h3 = h3_contrasts(required, failed)
    cells = cell_summary(final, run_rows, configs)
    vit_b = vit_b_table(final, configs)
    precision = precision_table(final, configs)

    complete, reasons, status = completeness(
        configs, run_rows, exclusions, contrasts, h3, probes, control
    )
    tables = {
        "runs": run_rows,
        "cells": cells,
        "final_descriptors": final,
        "trajectory": trajectory,
        "contrasts": contrasts,
        "ratio": ratios,
        "equivalence": equivalence,
        "required_rank": required,
        "rank_profile": profile,
        "head_drop": head,
        "h3_contrasts": h3,
        "vit_b": vit_b,
        "precision": precision,
        "exclusions": exclusions,
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    figures: list[Path] = []
    figures += figure_trajectories(trajectory, output_dir)
    figures += figure_contrasts(contrasts, output_dir)
    figures += figure_tail_sensitivity(contrasts, output_dir)
    figures += figure_rank_profile(profile, output_dir)
    status["tables"] = len(tables)
    status["figures"] = len(figures)
    (output_dir / "status.json").write_text(json.dumps(status, indent=2))
    (output_dir / "summary.md").write_text(
        _summary_markdown(
            status, cells, contrasts, ratios, equivalence, h3, vit_b, precision, exclusions, failed
        )
    )
    logger.info(
        f"Track B report: {'COMPLETE' if complete else 'PARTIAL'} ({_fmt(len(runs), 0)} runs)"
    )
    for reason in reasons:
        logger.info(f"  {reason}")
    return status
