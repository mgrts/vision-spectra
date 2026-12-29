"""Tables and figures of Track A (spectra of public checkpoints) from logged runs.

Reads the ``checkpoints_*`` MLflow experiments written by
``vision_spectra.experiments.run_checkpoint_spectra`` and rebuilds every table and figure of
the observational analysis. The analysis is the one frozen in ``docs/PROTOCOL_LARGE_VIT.md``
(sections 2 to 6); the section numbers in the comments below refer to it.

Nothing here is typed by hand: the summary file is written from the same tables.

Two quantities are kept apart, as everywhere in this repository: ``hill*`` columns are Hill
tail indices of the eigenvalue density (``pl_alpha_hill``), ``rank_decay_slope`` is the slope
of ``log sigma`` on ``log rank`` (``alpha_exponent``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import numpy as np
import pandas as pd
from loguru import logger

from vision_spectra.metrics import paired
from vision_spectra.metrics.spectrum_descriptors import (
    hill_alpha_sv,
    rank_decay_slope_sv,
    spectral_entropy_sv,
    stable_rank_sv,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FAMILIES: tuple[str, ...] = ("query", "key", "value", "out", "fc1", "fc2")
FAMILY_KIND: dict[str, str] = {
    "query": "square",
    "key": "square",
    "value": "square",
    "out": "square",
    "fc1": "mlp",
    "fc2": "mlp",
}
FAMILY_LABEL: dict[str, str] = {
    "model": "all matrices",
    "query": "query",
    "key": "key",
    "value": "value",
    "out": "attention output",
    "fc1": "MLP, first",
    "fc2": "MLP, second",
}

# Section 2: primary and secondary descriptors.
PRIMARY: tuple[str, ...] = ("hill", "rel_stable_rank")
HILL_RULES: dict[str, dict[str, Any]] = {
    "hill_f05": {"fraction": 0.05},
    "hill": {"fraction": 0.10},
    "hill_f20": {"fraction": 0.20},
    "hill_k5": {"k": 5},
    "hill_k10": {"k": 10},
    "hill_k19": {"k": 19},
    "hill_k38": {"k": 38},
}
HILL_RULE_LABEL: dict[str, str] = {
    "hill_f05": "5 %",
    "hill": "10 %",
    "hill_f20": "20 %",
    "hill_k5": "k = 5",
    "hill_k10": "k = 10",
    "hill_k19": "k = 19",
    "hill_k38": "k = 38",
}
SECONDARY: tuple[str, ...] = (
    "rank_decay_slope",
    "entropy_norm",
    *(name for name in HILL_RULES if name != "hill"),
)
DESCRIPTORS: tuple[str, ...] = (*PRIMARY, *SECONDARY)
DESCRIPTOR_LABEL: dict[str, str] = {
    "hill": "Hill tail index (10 % tail)",
    "rel_stable_rank": "Relative stable rank",
    "rank_decay_slope": "Rank-decay slope",
    "entropy_norm": "Spectral entropy / log r",
    **{k: f"Hill tail index ({v})" for k, v in HILL_RULE_LABEL.items() if k != "hill"},
}

DIFFERENCE_LABEL: dict[str, str] = {
    "hill": "Hill tail index (10 % tail)",
    "rel_stable_rank": "relative stable rank",
}

# Section 3: cells and contrasts of the AugReg grid.
CELLS: tuple[str, ...] = ("i1k", "i21k_30", "i21k")
CELL_LABEL: dict[str, str] = {
    "i1k": "ImageNet-1k\n300 epochs",
    "i21k_30": "ImageNet-21k\n30 epochs",
    "i21k": "ImageNet-21k\n300 epochs",
}
CONTRASTS: dict[str, tuple[str, str]] = {
    "C_data": ("i21k_30", "i1k"),
    "C_steps": ("i21k", "i21k_30"),
    "C_both": ("i21k", "i1k"),
}
TESTED_CONTRASTS: tuple[str, ...] = ("C_data", "C_steps")
SUB_DESIGNS: dict[str, tuple[str, str]] = {
    "data": ("i1k", "i21k_30"),
    "steps": ("i21k_30", "i21k"),
}
RECIPE_FACTORS: tuple[str, ...] = ("aug", "wd", "do")
N_RECIPES = 28
EXCLUDED = "excluded (protocol, section 6)"
SMALL_RATIO = 0.25

# Figure inks: three categorical slots that stay apart under colour-vision deficiency,
# two text inks and a recessive grid.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
RC: dict[str, Any] = {
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
}


# =============================================================================
# Loading
# =============================================================================


@dataclass
class LoadedRun:
    """One finished checkpoint run with its stored singular values."""

    checkpoint_id: str
    collection: str
    arch: str
    params: dict[str, str]
    singular_values: dict[str, np.ndarray] = field(repr=False)


def load_collection(collection: str) -> list[LoadedRun]:
    """Finished runs of ``checkpoints_{collection}``, the latest one per checkpoint."""
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(f"checkpoints_{collection}")
    if experiment is None:
        return []
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
        max_results=5000,
    )
    latest = {r.data.params.get("checkpoint_id", r.info.run_id): r for r in runs}
    loaded = []
    for checkpoint_id, run in sorted(latest.items()):
        path = mlflow.artifacts.download_artifacts(
            artifact_uri=f"{run.info.artifact_uri}/singular_values.npz"
        )
        with np.load(path) as archive:
            values = {name: archive[name] for name in archive.files}
        loaded.append(
            LoadedRun(
                checkpoint_id=checkpoint_id,
                collection=collection,
                arch=run.data.params.get("arch", ""),
                params=dict(run.data.params),
                singular_values=values,
            )
        )
    return loaded


# =============================================================================
# Descriptors
# =============================================================================


def _descriptors(s: np.ndarray, control_stable_rank: float) -> dict[str, float]:
    stable = stable_rank_sv(s)
    out = {name: hill_alpha_sv(s, **rule) for name, rule in HILL_RULES.items()}
    out["stable_rank"] = stable
    out["rel_stable_rank"] = stable / control_stable_rank - 1.0
    out["rank_decay_slope"] = rank_decay_slope_sv(s)
    out["entropy_norm"] = spectral_entropy_sv(s, normalised=True)
    return out


def control_table(control_runs: list[LoadedRun]) -> pd.DataFrame:
    """Descriptors of the Gaussian matrices (section 4): one row per arch, kind and seed."""
    rows = []
    for run in control_runs:
        by_kind: dict[str, list[tuple[str, np.ndarray]]] = {}
        for name, s in run.singular_values.items():
            kind, seed = name.split("_s")
            by_kind.setdefault(kind, []).append((seed, s))
        for kind, items in by_kind.items():
            reference = float(np.mean([stable_rank_sv(s) for _, s in items]))
            for seed, s in items:
                rows.append(
                    {"arch": run.arch, "kind": kind, "seed": seed, **_descriptors(s, reference)}
                )
    return pd.DataFrame(rows)


def matrix_table(runs: list[LoadedRun], control: pd.DataFrame) -> pd.DataFrame:
    """One row per checkpoint and block matrix with every descriptor."""
    reference = control.groupby(["arch", "kind"])["stable_rank"].mean().to_dict()
    rows = []
    for run in runs:
        for name, s in run.singular_values.items():
            block, family = name.split("_", 1)
            key = (run.arch, FAMILY_KIND[family])
            if key not in reference:
                raise ValueError(
                    f"no Gaussian control for {key}; run `checkpoints run --set control`"
                )
            rows.append(
                {
                    "collection": run.collection,
                    "checkpoint_id": run.checkpoint_id,
                    "arch": run.arch,
                    "block": int(block[1:]),
                    "family": family,
                    "n_singular_values": int(s.size),
                    **_descriptors(s, reference[key]),
                }
            )
    return pd.DataFrame(rows)


def checkpoint_values(matrices: pd.DataFrame) -> pd.DataFrame:
    """Long table: the mean of each descriptor per checkpoint, over all matrices and per family."""
    columns = [*DESCRIPTORS, "stable_rank"]
    keys = ["collection", "checkpoint_id", "arch"]

    def strict_mean(series: pd.Series) -> float:
        # A matrix without a value makes the mean undefined; it is never skipped.
        return float(np.mean(series.to_numpy(dtype=float)))

    model = matrices.groupby(keys)[columns].agg(strict_mean).assign(scope="model")
    family = matrices.groupby([*keys, "family"])[columns].agg(strict_mean).reset_index("family")
    family = family.rename(columns={"family": "scope"})
    wide = pd.concat([model, family]).reset_index()
    return wide.melt(
        id_vars=[*keys, "scope"], value_vars=columns, var_name="descriptor", value_name="value"
    )


def control_reference(control: pd.DataFrame) -> pd.DataFrame:
    """What each descriptor returns on Gaussian matrices, per architecture and scope."""
    columns = [*DESCRIPTORS, "stable_rank"]
    by_kind = control.groupby(["arch", "kind"])[columns].agg(["mean", "std"])
    rows = []
    for arch in sorted(control["arch"].unique()):
        square, mlp = by_kind.loc[(arch, "square")], by_kind.loc[(arch, "mlp")]
        for descriptor in columns:
            for family in FAMILIES:
                source = square if FAMILY_KIND[family] == "square" else mlp
                rows.append(
                    {
                        "arch": arch,
                        "scope": family,
                        "descriptor": descriptor,
                        "control_mean": source[(descriptor, "mean")],
                        "control_sd": source[(descriptor, "std")],
                    }
                )
            # Four of the six families are square: the model mean weights the shapes 2 to 1.
            rows.append(
                {
                    "arch": arch,
                    "scope": "model",
                    "descriptor": descriptor,
                    "control_mean": (2 * square[(descriptor, "mean")] + mlp[(descriptor, "mean")])
                    / 3,
                    "control_sd": np.nan,
                }
            )
    return pd.DataFrame(rows)


# =============================================================================
# AugReg grid: contrasts, ratio, variance shares (section 3)
# =============================================================================


def augreg_factors(runs: list[LoadedRun]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "checkpoint_id": r.checkpoint_id,
                "cell": r.params["factor_cell"],
                "aug": r.params["factor_aug"],
                "wd": r.params["factor_wd"],
                "do": r.params["factor_do"],
                "recipe": r.params["factor_recipe"],
            }
            for r in runs
        ]
    )


def _recipe_by_cell(values: pd.DataFrame) -> pd.DataFrame:
    """Recipes x cells for one architecture, scope and descriptor (NaN where a cell is missing).

    ``pivot`` raises if a recipe has two checkpoints in one cell, so recipes cannot be
    paired wrongly.
    """
    table = values.pivot(index="recipe", columns="cell", values="value")
    return table.reindex(columns=list(CELLS))


def augreg_contrasts(values: pd.DataFrame) -> pd.DataFrame:
    """Mean paired difference, BCa interval and sign-flip p-value of every contrast.

    ``values`` is the long checkpoint table of the AugReg collection joined with its
    factors. P-values are computed for the two tested contrasts of the primary descriptors
    only and Holm-corrected within family A1 (model means) and A2 (matrix families).
    """
    rows = []
    for (arch, scope, descriptor), group in values.groupby(["arch", "scope", "descriptor"]):
        if descriptor not in DESCRIPTORS:
            continue
        table = _recipe_by_cell(group)
        for contrast, (minuend, subtrahend) in CONTRASTS.items():
            # A contrast uses every recipe that has both of its cells.
            diff = (table[minuend] - table[subtrahend]).dropna().to_numpy()
            low, high, ci_method = paired.bootstrap_ci_with_method(diff)
            tested = descriptor in PRIMARY and contrast in TESTED_CONTRASTS
            rows.append(
                {
                    "arch": arch,
                    "descriptor": descriptor,
                    "scope": scope,
                    "contrast": contrast,
                    "n_recipes": int(diff.size),
                    "mean_diff": float(diff.mean()) if diff.size else np.nan,
                    "ci_low": low,
                    "ci_high": high,
                    "ci_method": ci_method,
                    "n_positive": int((diff > 0).sum()),
                    "p_signflip": paired.signflip_p(diff) if tested else np.nan,
                    "test_family": ("A1" if scope == "model" else "A2") if tested else "",
                }
            )
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for family in ("A1", "A2"):
        mask = out["test_family"] == family
        if mask.any():
            out.loc[mask, "p_holm"] = paired.holm(out.loc[mask, "p_signflip"].to_numpy())
    order = {name: i for i, name in enumerate(["model", *FAMILIES])}
    out["_scope"] = out["scope"].map(order)
    out["_descriptor"] = out["descriptor"].map({d: i for i, d in enumerate(DESCRIPTORS)})
    out = out.sort_values(["arch", "_descriptor", "_scope", "contrast"], kind="stable")
    return out.drop(columns=["_scope", "_descriptor"]).reset_index(drop=True)


def augreg_ratio(values: pd.DataFrame) -> pd.DataFrame:
    """``R = |mean C_data| / |mean C_steps|`` with its bootstrap interval (section 3.2)."""
    rows = []
    for (arch, scope, descriptor), group in values.groupby(["arch", "scope", "descriptor"]):
        if descriptor not in PRIMARY:
            continue
        table = _recipe_by_cell(group).dropna()  # the ratio needs all three cells of a recipe
        c_data = (table["i21k_30"] - table["i1k"]).to_numpy()
        c_steps = (table["i21k"] - table["i21k_30"]).to_numpy()
        ratio, low, high = paired.ratio_bootstrap_ci(c_data, c_steps)
        rows.append(
            {
                "arch": arch,
                "descriptor": descriptor,
                "scope": scope,
                "n_recipes": int(c_data.size),
                "ratio": ratio,
                "ci_low": low,
                "ci_high": high,
                "n_data_smaller": int((np.abs(c_data) < np.abs(c_steps)).sum()),
                "h1_supported": bool(np.isfinite(high) and high < 1.0),
                "data_effect_small": bool(np.isfinite(high) and high < SMALL_RATIO),
            }
        )
    return pd.DataFrame(rows)


def main_effect_shares(design: pd.DataFrame, factors: list[str]) -> dict[str, float]:
    """Main-effect sums of squares of a balanced design and the remainder.

    Returns ``{"ss_total", "ss_<factor>"..., "ss_residual"}``; the residual holds every
    interaction, since the grid has one checkpoint per cell.
    """
    y = design["value"].to_numpy(dtype=float)
    grand = y.mean()
    out = {"ss_total": float(((y - grand) ** 2).sum())}
    for factor in factors:
        levels = design.groupby(factor)["value"].agg(["mean", "size"])
        out[f"ss_{factor}"] = float((levels["size"] * (levels["mean"] - grand) ** 2).sum())
    out["ss_residual"] = out["ss_total"] - sum(out[f"ss_{f}"] for f in factors)
    return out


def augreg_variance_shares(values: pd.DataFrame) -> pd.DataFrame:
    """Sums of squares and shares in the data and the steps sub-design (section 3.3)."""
    factors = ["cell", *RECIPE_FACTORS]
    rows = []
    for (arch, descriptor), group in values[values["scope"] == "model"].groupby(
        ["arch", "descriptor"]
    ):
        if descriptor not in PRIMARY:
            continue
        for sub_design, cells in SUB_DESIGNS.items():
            design = group[group["cell"].isin(cells)]
            # A sub-design uses the recipes that have both of its cells, so the cell factor
            # stays orthogonal to the recipe when a checkpoint is excluded.
            per_recipe = design.groupby("recipe")["cell"].nunique()
            design = design[design["recipe"].isin(per_recipe[per_recipe == len(cells)].index)]
            if design.empty:
                continue
            counts = design.groupby(factors).size()
            n_recipes = int(design["recipe"].nunique())
            balanced = n_recipes == N_RECIPES and len(counts) == len(design) == 2 * N_RECIPES
            ss = main_effect_shares(design, factors)
            total = ss["ss_total"] or np.nan
            recipe_means = design.groupby("recipe")["value"].mean()
            row = {
                "arch": arch,
                "descriptor": descriptor,
                "sub_design": sub_design,
                "n_checkpoints": len(design),
                "n_recipes": n_recipes,
                "balanced": balanced,
                "ss_total": ss["ss_total"],
                # Between-recipe sum of squares: exact whether or not the three recipe
                # factors are balanced against each other; it also holds their interactions.
                "ss_between_recipes": float(
                    (len(cells) * (recipe_means - design["value"].mean()) ** 2).sum()
                ),
            }
            for name in (*factors, "residual"):
                row[f"ss_{name}"] = ss[f"ss_{name}"]
                row[f"share_{name}"] = ss[f"ss_{name}"] / total
            row["ss_recipe"] = sum(ss[f"ss_{f}"] for f in RECIPE_FACTORS)
            row["share_recipe"] = row["ss_recipe"] / total
            row["share_between_recipes"] = row["ss_between_recipes"] / total
            rows.append(row)
    return pd.DataFrame(rows)


def h2_verdicts(shares: pd.DataFrame) -> pd.DataFrame:
    """The two conditions of H2 on the grid, per architecture and descriptor."""
    rows = []
    for (arch, descriptor), group in shares.groupby(["arch", "descriptor"]):
        by_design = group.set_index("sub_design")
        if not {"data", "steps"} <= set(by_design.index):
            continue
        data, steps = by_design.loc["data"], by_design.loc["steps"]
        rows.append(
            {
                "arch": arch,
                "descriptor": descriptor,
                "n_recipes_data_design": int(data["n_recipes"]),
                "n_recipes_steps_design": int(steps["n_recipes"]),
                "ss_recipe_in_data_design": data["ss_recipe"],
                "ss_between_recipes_in_data_design": data["ss_between_recipes"],
                "ss_data_set": data["ss_cell"],
                "ss_training_length": steps["ss_cell"],
                "recipe_exceeds_data": bool(data["ss_recipe"] > data["ss_cell"]),
                "length_exceeds_data": bool(steps["ss_cell"] > data["ss_cell"]),
                "balanced": bool(data["balanced"] and steps["balanced"]),
            }
        )
    return pd.DataFrame(rows)


def augreg_design_matrix(factors: pd.DataFrame, arch_of: dict[str, str]) -> pd.DataFrame:
    """Number of checkpoints in every cell of the grid, per architecture."""
    table = factors.assign(arch=factors["checkpoint_id"].map(arch_of))
    counts = table.groupby(["arch", "aug", "wd", "do", "cell"]).size().unstack("cell")
    return counts.reindex(columns=list(CELLS)).fillna(0).astype(int).reset_index()


# =============================================================================
# Figures
# =============================================================================


def _save(fig: plt.Figure, output_dir: Path, name: str) -> list[Path]:
    paths = [output_dir / f"{name}.pdf", output_dir / f"{name}.png"]
    for path in paths:
        fig.savefig(path)
    plt.close(fig)
    return paths


def _fmt(value: float, digits: int = 3) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def figure_cells(
    values: pd.DataFrame, contrasts: pd.DataFrame, reference: pd.DataFrame, output_dir: Path
) -> list[Path]:
    """Every recipe across the three cells: the data step and the length step side by side."""
    archs = sorted(values["arch"].unique())
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            len(PRIMARY), len(archs), figsize=(3.6 * len(archs), 2.9 * len(PRIMARY)), squeeze=False
        )
        for row, descriptor in enumerate(PRIMARY):
            for col, arch in enumerate(archs):
                ax = axes[row][col]
                group = values[
                    (values["arch"] == arch)
                    & (values["scope"] == "model")
                    & (values["descriptor"] == descriptor)
                ]
                table = _recipe_by_cell(group).dropna()
                x = np.arange(len(CELLS))
                for _, line in table.iterrows():
                    ax.plot(x, line.to_numpy(), color=NEUTRAL, linewidth=0.7, zorder=2)
                ax.plot(
                    x,
                    table.mean().to_numpy(),
                    color=BLUE,
                    linewidth=2,
                    marker="o",
                    markersize=5,
                    zorder=3,
                    label=f"mean of {len(table)} recipes",
                )
                ref = reference[
                    (reference["arch"] == arch)
                    & (reference["scope"] == "model")
                    & (reference["descriptor"] == descriptor)
                ]["control_mean"]
                if len(ref):
                    ax.axhline(float(ref.iloc[0]), color=MUTED, linewidth=0.8, linestyle="--")
                    ax.annotate(
                        "Gaussian matrices",
                        (x[-1], float(ref.iloc[0])),
                        xytext=(0, -9),
                        textcoords="offset points",
                        ha="right",
                        fontsize=7,
                        color=MUTED,
                    )
                stats = contrasts[
                    (contrasts["arch"] == arch)
                    & (contrasts["scope"] == "model")
                    & (contrasts["descriptor"] == descriptor)
                ].set_index("contrast")
                for name, position, label in (("C_data", 0.5, "data"), ("C_steps", 1.5, "length")):
                    if name in stats.index:
                        s = stats.loc[name]
                        ax.annotate(
                            f"{label}: {s['mean_diff']:+.3f}\n"
                            f"[{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]",
                            (position, 1.0),
                            xycoords=("data", "axes fraction"),
                            xytext=(0, 4),
                            textcoords="offset points",
                            ha="center",
                            va="bottom",
                            fontsize=7,
                        )
                ax.set_xticks(x, [CELL_LABEL[c] for c in CELLS], fontsize=7.5)
                ax.set_xlim(-0.3, len(CELLS) - 0.7)
                ax.grid(axis="x", visible=False)
                if col == 0:
                    ax.set_ylabel(DESCRIPTOR_LABEL[descriptor])
                ax.set_title(f"ViT-{arch}", loc="left", fontsize=9, pad=26)
                if row == 0 and col == 0:
                    ax.legend(loc="best", fontsize=7)
        fig.tight_layout()
        return _save(fig, output_dir, "augreg_cells")


def _forest(ax: plt.Axes, table: pd.DataFrame, labels: list[str], key: str) -> None:
    """Mean and interval of C_data and C_steps for every row of ``labels``."""
    y = np.arange(len(labels))[::-1]
    for contrast, colour, offset, name in (
        ("C_data", BLUE, 0.16, "data: ImageNet-21k x 30 minus ImageNet-1k x 300"),
        ("C_steps", ORANGE, -0.16, "length: ImageNet-21k x 300 minus x 30"),
    ):
        part = table[table["contrast"] == contrast].set_index(key).reindex(labels)
        mean = part["mean_diff"].to_numpy(dtype=float)
        low, high = part["ci_low"].to_numpy(dtype=float), part["ci_high"].to_numpy(dtype=float)
        ax.errorbar(
            mean,
            y + offset,
            xerr=[mean - low, high - mean],
            fmt="o" if contrast == "C_data" else "s",
            color=colour,
            markersize=4.5,
            linewidth=1.4,
            label=name,
        )
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.grid(axis="y", visible=False)


def figure_families(contrasts: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Both contrasts for all matrices and for each matrix family."""
    archs = sorted(contrasts["arch"].unique())
    scopes = ["model", *FAMILIES]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            len(PRIMARY), len(archs), figsize=(3.8 * len(archs), 2.7 * len(PRIMARY)), squeeze=False
        )
        for row, descriptor in enumerate(PRIMARY):
            for col, arch in enumerate(archs):
                ax = axes[row][col]
                table = contrasts[
                    (contrasts["arch"] == arch) & (contrasts["descriptor"] == descriptor)
                ]
                _forest(ax, table, scopes, "scope")
                ax.set_yticks(np.arange(len(scopes))[::-1], [FAMILY_LABEL[s] for s in scopes])
                if col:
                    ax.tick_params(labelleft=False)
                ax.set_title(f"ViT-{arch}", loc="left", fontsize=9)
                ax.set_xlabel(f"Difference in {DIFFERENCE_LABEL[descriptor]}")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", ncol=1, fontsize=8, bbox_to_anchor=(0.5, 1.07)
        )
        fig.tight_layout()
        return _save(fig, output_dir, "augreg_contrasts_by_family")


def figure_tail_sensitivity(contrasts: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Both contrasts of the model-mean Hill index under every tail rule."""
    archs = sorted(contrasts["arch"].unique())
    rules = list(HILL_RULES)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(archs), figsize=(3.8 * len(archs), 3.0), squeeze=False)
        for col, arch in enumerate(archs):
            ax = axes[0][col]
            table = contrasts[
                (contrasts["arch"] == arch)
                & (contrasts["scope"] == "model")
                & (contrasts["descriptor"].isin(rules))
            ]
            _forest(ax, table, rules, "descriptor")
            ax.set_yticks(np.arange(len(rules))[::-1], [HILL_RULE_LABEL[r] for r in rules])
            if col == 0:
                ax.set_ylabel("Tail used by the Hill estimator")
            else:
                ax.tick_params(labelleft=False)
            ax.set_title(f"ViT-{arch}", loc="left", fontsize=9)
            ax.set_xlabel("Difference in Hill tail index")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", ncol=1, fontsize=8, bbox_to_anchor=(0.5, 1.14)
        )
        fig.tight_layout()
        return _save(fig, output_dir, "augreg_tail_sensitivity")


def figure_variance_shares(shares: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Share of the total sum of squares held by each factor, per sub-design."""
    segments = (
        ("share_cell", BLUE, "data set (data design) or training length (length design)"),
        ("share_aug", ORANGE, "augmentation"),
        ("share_wd", AQUA, "weight decay"),
        ("share_do", YELLOW, "dropout and stochastic depth"),
        ("share_residual", NEUTRAL, "interactions"),
    )
    archs = sorted(shares["arch"].unique())
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(archs), figsize=(4.2 * len(archs), 2.6), squeeze=False)
        for col, arch in enumerate(archs):
            ax = axes[0][col]
            part = shares[shares["arch"] == arch]
            rows = [(d, s) for d in PRIMARY for s in SUB_DESIGNS]
            indexed = part.set_index(["descriptor", "sub_design"])
            labels = []
            for i, (descriptor, sub_design) in enumerate(rows[::-1]):
                labels.append(
                    f"{'Hill' if descriptor == 'hill' else 'Stable rank'}, "
                    f"{'data' if sub_design == 'data' else 'length'} design"
                )
                if (descriptor, sub_design) not in indexed.index:
                    continue
                left = 0.0
                for column, colour, name in segments:
                    width = float(indexed.loc[(descriptor, sub_design), column])
                    ax.barh(
                        i,
                        width,
                        left=left,
                        height=0.55,
                        color=colour,
                        edgecolor="white",
                        linewidth=1.5,
                        label=name if i == 0 else None,
                    )
                    if width >= 0.08:
                        ax.text(
                            left + width / 2,
                            i,
                            f"{width:.0%}",
                            ha="center",
                            va="center",
                            fontsize=7,
                            color=INK,
                        )
                    left += width
            ax.set_yticks(range(len(rows)), labels)
            if col:
                ax.tick_params(labelleft=False)
            ax.set_xlim(0, 1)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.grid(axis="y", visible=False)
            ax.set_title(f"ViT-{arch}", loc="left", fontsize=9)
            ax.set_xlabel("Share of the total sum of squares")
        handles, labels_ = axes[0][0].get_legend_handles_labels()
        fig.legend(
            handles, labels_, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.22)
        )
        fig.tight_layout()
        return _save(fig, output_dir, "augreg_variance_shares")


def _place_labels(ax: Any, points: list[tuple[float, float, str]], fontsize: float) -> None:
    """Label points so that no label covers a marker or another label.

    Each label tries four positions around its point (right or left, above or below) and
    takes the first whose box is free; the last candidate is used if none is.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    markers = [ax.transData.transform((x, y)) for x, y, _ in points]
    frame = ax.get_window_extent(renderer)
    taken: list[Any] = []
    candidates = [(5, 4, "left"), (5, -9, "left"), (-5, 4, "right"), (-5, -9, "right")]
    for x, y, text in sorted(points, key=lambda p: -p[1]):
        for dx, dy, align in candidates:
            label = ax.annotate(
                text,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                fontsize=fontsize,
            )
            box = label.get_window_extent(renderer).expanded(1.04, 1.15)
            free = (
                frame.x0 <= box.x0
                and box.x1 <= frame.x1
                and not any(box.overlaps(other) for other in taken)
                and not any(box.contains(mx, my) for mx, my in markers)
            )
            if free or (dx, dy, align) == candidates[-1]:
                taken.append(box)
                break
            label.remove()


def figure_second_tier(wide: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Second-tier checkpoints over the AugReg grid, in the plane of the two descriptors."""
    archs = sorted(wide["arch"].unique())
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(archs), figsize=(4.6 * len(archs), 3.8), squeeze=False)
        handles: dict[str, Any] = {}
        for col, arch in enumerate(archs):
            ax = axes[0][col]
            part = wide[wide["arch"] == arch]
            grid = part[part["collection"] == "augreg"]
            other = part[part["collection"] == "second_tier"]
            if len(grid):
                handles["AugReg grid"] = ax.scatter(
                    grid["hill"],
                    grid["rel_stable_rank"],
                    s=14,
                    color=NEUTRAL,
                    edgecolors="white",
                    linewidths=0.5,
                )
            handles["other training methods"] = ax.scatter(
                other["hill"],
                other["rel_stable_rank"],
                s=30,
                color=BLUE,
                edgecolors="white",
                linewidths=0.8,
                zorder=3,
            )
            ax.margins(x=0.14, y=0.10)
            ax.set_xlabel(DESCRIPTOR_LABEL["hill"])
            if col == 0:
                ax.set_ylabel(DESCRIPTOR_LABEL["rel_stable_rank"])
            n_grid = f", {len(grid)} of the AugReg grid" if len(grid) else ""
            ax.set_title(
                f"ViT-{arch[0]} block shapes: {len(other)} checkpoints{n_grid}",
                loc="left",
                fontsize=9,
            )
        fig.legend(
            list(handles.values()),
            list(handles),
            loc="lower center",
            ncol=len(handles),
            fontsize=7,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        for col, arch in enumerate(archs):
            other = wide[(wide["arch"] == arch) & (wide["collection"] == "second_tier")]
            points = [
                (float(r["hill"]), float(r["rel_stable_rank"]), str(r["label"]))
                for _, r in other.iterrows()
            ]
            _place_labels(axes[0][col], points, fontsize=6.5)
        return _save(fig, output_dir, "second_tier")


# =============================================================================
# Report
# =============================================================================


def _markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, bool | np.bool_):
            return "yes" if value else "no"
        if isinstance(value, float | np.floating):
            if not np.isfinite(value):
                return ""
            return f"{value:.2e}" if 0 < abs(value) < 10**-digits else f"{value:.{digits}f}"
        return str(value)

    head = "| " + " | ".join(frame.columns) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.to_numpy()]
    return "\n".join([head, rule, *body])


def _summary_markdown(
    status: dict[str, Any],
    contrasts: pd.DataFrame,
    ratio: pd.DataFrame,
    shares: pd.DataFrame,
    verdicts: pd.DataFrame,
    reference: pd.DataFrame,
    exclusions: pd.DataFrame,
    tier: pd.DataFrame | None = None,
) -> str:
    lines = [
        "# Track A: spectra of public checkpoints",
        "",
        "Written by `vision-spectra checkpoints report` from the logged runs. Protocol:",
        "`docs/PROTOCOL_LARGE_VIT.md`. Observational: recipes are matched settings, not seeds.",
        "",
        f"AugReg checkpoints with a finished run: {status['augreg_finished']} of "
        f"{status['augreg_listed']}"
        + (
            f" ({status['augreg_excluded']} excluded under section 6 of the protocol, listed "
            "at the end)"
            if status.get("augreg_excluded")
            else ""
        )
        + f". Second tier: {status['second_tier_finished']} of "
        f"{status['second_tier_listed']}.",
    ]
    if status.get("augreg_excluded"):
        lines += [
            "",
            "An excluded checkpoint takes its recipe out of the contrasts and the sub-design "
            "that need its cell; `n_recipes` in every table is the number of recipes used. "
            "Where a sub-design has fewer than 28 recipes, augmentation, weight decay and "
            "dropout are not exactly balanced against each other and their sums of squares "
            "are those of the level means, each without adjustment for the other two; the "
            "between-recipe share does not depend on this.",
        ]
    if not status["complete"]:
        lines += [
            "",
            "**PARTIAL: the collection is not complete ("
            + "; ".join(status["incomplete_because"])
            + "). The tables below use the recipes present, the Holm correction counts only "
            "the tests present, and nothing here is a result yet.**",
        ]
    primary = contrasts[
        (contrasts["scope"] == "model") & (contrasts["descriptor"].isin(PRIMARY))
    ].drop(columns=["scope"])
    lines += ["", "## Contrasts of the primary descriptors, model means (family A1)", ""]
    lines.append(_markdown_table(primary))
    lines += ["", "## Ratio of the data effect to the length effect (H1, observational)", ""]
    lines.append(_markdown_table(ratio[ratio["scope"] == "model"].drop(columns=["scope"])))
    lines += ["", "## Variance shares (H2)", ""]
    share_columns = ["arch", "descriptor", "sub_design", "n_checkpoints", "n_recipes"]
    share_columns += [c for c in shares.columns if c.startswith("share_")]
    lines.append(_markdown_table(shares[share_columns]) if len(shares) else "No data.")
    lines += ["", _markdown_table(verdicts, digits=4) if len(verdicts) else ""]
    lines += ["", "## Per matrix family (family A2, secondary)", ""]
    families = contrasts[
        (contrasts["scope"] != "model")
        & (contrasts["descriptor"].isin(PRIMARY))
        & (contrasts["contrast"].isin(TESTED_CONTRASTS))
    ]
    lines.append(_markdown_table(families))
    lines += ["", "## Secondary descriptors, model means (intervals only)", ""]
    secondary = contrasts[
        (contrasts["scope"] == "model") & (contrasts["descriptor"].isin(SECONDARY))
    ].drop(columns=["scope", "p_signflip", "p_holm", "test_family"])
    lines.append(_markdown_table(secondary))
    lines += ["", "## Gaussian control, model-mean reference", ""]
    lines.append(
        _markdown_table(
            reference[reference["scope"] == "model"].drop(columns=["scope", "control_sd"]), 4
        )
    )
    if len(contrasts) and "ci_method" in contrasts:
        other = contrasts[~contrasts["ci_method"].isin(["BCa"])]
        lines += [
            "",
            f"Intervals: BCa for {len(contrasts) - len(other)} of {len(contrasts)} contrast "
            "rows; the others are listed with their kind in `augreg_contrasts.csv`.",
        ]
    if tier is not None and len(tier):
        lines += ["", "## Second tier (descriptive, no tests)", ""]
        columns = ["checkpoint_id", "arch", "objective", "data_set", *PRIMARY]
        lines.append(_markdown_table(tier[[c for c in columns if c in tier.columns]]))
        notes = tier["notes"].fillna("") if "notes" in tier else pd.Series([], dtype=str)
        n_scaled = int(notes.str.contains("LayerScale").sum())
        lines += [
            "",
            "Data, objective and recipe change together across these checkpoints, so a "
            "difference between two of them cannot be assigned to any one of the three.",
        ]
        if n_scaled:
            lines += [
                "",
                f"{n_scaled} of the {len(tier)} checkpoints have LayerScale (see the notes "
                "column of `second_tier_design_matrix.csv`). The spectra here are those of the "
                "stored matrices; in these models the map of the residual branch is the stored "
                "output matrix times a learned scale per channel, which the stored matrix does "
                "not include.",
            ]
    if status.get("unlisted_runs_ignored"):
        lines += [
            "",
            f"Finished runs of checkpoints outside the inventory, ignored: "
            f"{status['unlisted_runs_ignored']}.",
        ]
    lines += ["", "## Checkpoints without a finished run (excluded, failed or pending)", ""]
    lines.append(_markdown_table(exclusions) if len(exclusions) else "None.")
    return "\n".join(lines) + "\n"


def _exclusions(listed: dict[str, list[str]], finished: dict[str, set[str]]) -> pd.DataFrame:
    client = mlflow.tracking.MlflowClient()
    rows = []
    for collection, ids in listed.items():
        missing = [i for i in ids if i not in finished[collection]]
        if not missing:
            continue
        reasons: dict[str, tuple[str, str]] = {}
        experiment = client.get_experiment_by_name(f"checkpoints_{collection}")
        if experiment is not None:
            failed = client.search_runs(
                [experiment.experiment_id],
                filter_string="attributes.status = 'FAILED'",
                order_by=["attributes.start_time ASC"],
                max_results=5000,
            )
            for run in failed:  # oldest first, so the latest run of a checkpoint decides
                reasons[run.data.params.get("checkpoint_id", "")] = (
                    EXCLUDED if run.data.tags.get("exclusion") else "failed",
                    run.data.tags.get("failure_reason", "run failed; reason in the run log"),
                )
        for checkpoint_id in missing:
            status, reason = reasons.get(checkpoint_id, ("not processed", "not processed yet"))
            rows.append(
                {
                    "collection": collection,
                    "checkpoint_id": checkpoint_id,
                    "status": status,
                    "reason": reason,
                }
            )
    return pd.DataFrame(rows, columns=["collection", "checkpoint_id", "status", "reason"])


def expected_recipes(specs: list[Any], excluded: set[str]) -> dict[tuple[str, str, str], int]:
    """Recipes that have both cells of a pair once the excluded checkpoints are left out.

    Keys are ``(arch, cell, cell)`` for every pair of cells a contrast or a sub-design uses.
    """
    present: dict[tuple[str, str], set[str]] = {}
    for spec in specs:
        factors = getattr(spec, "factors", {}) or {}
        if spec.id in excluded or "cell" not in factors:
            continue
        present.setdefault((spec.arch, factors["cell"]), set()).add(factors.get("recipe", ""))
    out = {}
    for arch in sorted({arch for arch, _ in present}):
        for first, second in {*CONTRASTS.values(), *SUB_DESIGNS.values()}:
            both = present.get((arch, first), set()) & present.get((arch, second), set())
            out[(arch, first, second)] = len(both)
    return out


def generate_report(
    output_dir: Path,
    augreg_specs: list[Any] | None = None,
    second_tier_specs: list[Any] | None = None,
) -> dict[str, Any]:
    """Rebuild every table and figure of Track A in ``output_dir``. Returns a status dict.

    ``augreg_specs`` and ``second_tier_specs`` are the inventory (objects with ``id`` and
    ``arch``). Where an inventory is given, only its checkpoints enter the analysis: the
    sets are fixed (protocol, section 6), so a run of an unlisted checkpoint is ignored and
    counted. The status says why a report is not complete.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    control_runs = load_collection("control")
    if not control_runs:
        raise RuntimeError("no Gaussian control logged; run `checkpoints run --set control`")
    control = control_table(control_runs)
    reference = control_reference(control)

    tier_specs = {s.id: s for s in (second_tier_specs or [])}
    listed = {
        "augreg": [s.id for s in augreg_specs] if augreg_specs is not None else None,
        "second_tier": list(tier_specs) if second_tier_specs is not None else None,
    }
    loaded = {"augreg": load_collection("augreg"), "second_tier": load_collection("second_tier")}
    unlisted = 0
    for collection, ids in listed.items():
        if ids is not None:
            kept = [r for r in loaded[collection] if r.checkpoint_id in set(ids)]
            unlisted += len(loaded[collection]) - len(kept)
            loaded[collection] = kept
    augreg_runs, tier_runs = loaded["augreg"], loaded["second_tier"]
    runs = [*augreg_runs, *tier_runs]
    if not runs:
        raise RuntimeError("no finished checkpoint runs to report")
    without_control = sorted({r.arch for r in runs} - set(control["arch"]))
    if without_control:
        raise RuntimeError(
            f"no Gaussian control for {without_control}; run `checkpoints run --set control`"
        )

    matrices = matrix_table(runs, control)
    values = checkpoint_values(matrices)
    wide = values[values["scope"] == "model"].pivot(
        index=["collection", "checkpoint_id", "arch"], columns="descriptor", values="value"
    )
    wide = wide.reset_index()
    wide.columns.name = None

    listed_ids = {name: list(ids or []) for name, ids in listed.items()}
    finished = {
        "augreg": {r.checkpoint_id for r in augreg_runs},
        "second_tier": {r.checkpoint_id for r in tier_runs},
    }
    exclusions = _exclusions(listed_ids, finished)

    tables: dict[str, pd.DataFrame] = {
        "control": control,
        "control_reference": reference,
        "descriptors_per_matrix": matrices,
        "descriptors_per_checkpoint": wide,
        "exclusions": exclusions,
    }
    figures: list[Path] = []
    contrasts = ratio = shares = verdicts = pd.DataFrame()
    if augreg_runs:
        factors = augreg_factors(augreg_runs)
        grid = values[values["collection"] == "augreg"].merge(factors, on="checkpoint_id")
        contrasts = augreg_contrasts(grid)
        ratio = augreg_ratio(grid)
        shares = augreg_variance_shares(grid)
        verdicts = h2_verdicts(shares) if len(shares) else pd.DataFrame()
        arch_of = {r.checkpoint_id: r.arch for r in augreg_runs}
        tables |= {
            "augreg_contrasts": contrasts,
            "augreg_ratio": ratio,
            "augreg_variance_shares": shares,
            "augreg_h2": verdicts,
            "augreg_design_matrix": augreg_design_matrix(factors, arch_of),
        }
        if len(ratio) and ratio["n_recipes"].max() >= 2:
            figures += figure_cells(grid, contrasts, reference, output_dir)
            figures += figure_families(contrasts, output_dir)
            figures += figure_tail_sensitivity(contrasts, output_dir)
            if len(shares):
                figures += figure_variance_shares(shares, output_dir)
    if tier_runs:
        labelled = wide.assign(
            label=wide["checkpoint_id"].map(lambda i: getattr(tier_specs.get(i), "label", "") or i)
        )
        figures += figure_second_tier(labelled, output_dir)
        design_rows = []
        for run in tier_runs:
            spec = tier_specs.get(run.checkpoint_id)
            recipe = {k: v.value for k, v in spec.recipe.items()} if spec else {}
            design_rows.append(
                {
                    "checkpoint_id": run.checkpoint_id,
                    "arch": run.arch,
                    **recipe,
                    "notes": getattr(spec, "notes", ""),
                }
            )
        tables["second_tier_design_matrix"] = pd.DataFrame(design_rows).merge(
            wide[["checkpoint_id", *PRIMARY]], on="checkpoint_id"
        )

    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)

    # Completeness is judged on the primary descriptors: a secondary one can be undefined
    # for a shape (a fixed tail count above the number of singular values).
    listed_archs = sorted({s.arch for s in (augreg_specs or [])})
    primary_rows = (
        contrasts[contrasts["descriptor"].isin(PRIMARY)] if len(contrasts) else contrasts
    )
    n_complete = int(primary_rows["n_recipes"].min()) if len(primary_rows) else 0
    n_a1 = n_a2 = 0
    if len(contrasts):
        finite = contrasts["p_signflip"].notna()
        n_a1 = int((finite & (contrasts["test_family"] == "A1")).sum())
        n_a2 = int((finite & (contrasts["test_family"] == "A2")).sum())
    # Per architecture: 2 contrasts x 2 primary descriptors, on model means (A1) and on six
    # matrix families (A2); 2 descriptors x 2 sub-designs for the variance shares.
    expected_a1 = 4 * len(listed_archs)
    expected_a2 = 4 * len(FAMILIES) * len(listed_archs)
    excluded_ids = {
        collection: set(
            exclusions.loc[
                (exclusions["collection"] == collection) & (exclusions["status"] == EXCLUDED),
                "checkpoint_id",
            ]
        )
        for collection in listed_ids
    }
    # With no exclusion every pair of cells has the 28 recipes; an excluded checkpoint takes
    # its recipe out of the contrasts and the sub-design that need its cell.
    expected = expected_recipes(augreg_specs or [], excluded_ids["augreg"])
    reasons = []
    if not listed_ids["augreg"]:
        reasons.append("no AugReg inventory given")
    for collection, ids in listed_ids.items():
        missing = len(set(ids) - finished[collection] - excluded_ids[collection])
        if missing:
            reasons.append(
                f"{missing} listed {collection} checkpoint(s) neither finished nor excluded"
            )
    short = [
        f"{row.arch} {row.contrast}: {row.n_recipes} of {expected[key]}"
        for row in primary_rows.itertuples()
        if (key := (row.arch, *CONTRASTS[row.contrast])) in expected
        and row.n_recipes != expected[key]
    ]
    if short or not len(primary_rows):
        reasons.append(
            "a primary contrast lacks recipes (" + "; ".join(sorted(set(short))[:6]) + ")"
            if short
            else "no primary contrast"
        )
    if (n_a1, n_a2) != (expected_a1, expected_a2):
        reasons.append(
            f"families A1 and A2 hold {n_a1} and {n_a2} p-values, "
            f"expected {expected_a1} and {expected_a2}"
        )
    shares_ok = len(shares) == 4 * len(listed_archs) and all(
        row.n_recipes == expected.get((row.arch, *SUB_DESIGNS[row.sub_design]), -1)
        and row.n_checkpoints == 2 * row.n_recipes
        for row in shares.itertuples()
    )
    if not shares_ok:
        reasons.append("a variance-share sub-design is missing or lacks recipes")
    status = {
        "augreg_listed": len(listed_ids["augreg"]),
        "augreg_finished": len(finished["augreg"]),
        "augreg_excluded": len(excluded_ids["augreg"]),
        "second_tier_listed": len(listed_ids["second_tier"]),
        "second_tier_finished": len(finished["second_tier"]),
        "unlisted_runs_ignored": unlisted,
        "architectures": listed_archs,
        "complete_recipes_min": n_complete,
        "p_values_a1": n_a1,
        "p_values_a2": n_a2,
        "complete": not reasons,
        "incomplete_because": reasons,
        "figures": [p.name for p in figures],
        "tables": [f"{name}.csv" for name in tables],
    }
    (output_dir / "status.json").write_text(json.dumps(status, indent=2))
    (output_dir / "summary.md").write_text(
        _summary_markdown(
            status,
            contrasts,
            ratio,
            shares,
            verdicts,
            reference,
            exclusions,
            tables.get("second_tier_design_matrix"),
        )
    )
    logger.info(
        f"Track A report: {len(tables)} tables, {len(figures)} figure files in {output_dir}"
        + ("" if status["complete"] else " (PARTIAL)")
    )
    return status
