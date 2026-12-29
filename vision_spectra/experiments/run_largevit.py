"""Track B of the large-ViT study: step-based training of ViT-S/16 and ViT-B/16 at 224 pixels.

The cells are ``ScenarioConfig`` entries of the sets ``largevit`` and ``largevit-pilot``
(``run_spectral_analysis.build_study_set``); this module is their runner. It differs from
the epoch loop of the 28-pixel study in four ways, all fixed in
``docs/PROTOCOL_LARGE_VIT.md``, section 8:

- the budget is a number of optimiser steps, and the spectra are stored on one grid of
  steps for every cell;
- within a replicate (one seed) every cell has the same initial block weights, the same
  training positions per step, the same augmentation parameters per step and the same
  stochastic-depth seed per step;
- a run is identified by the hash of ``run_config``; a finished run with the same hash is
  skipped, and an interrupted run continues from its last local checkpoint in the same
  MLflow run;
- runs are logged to experiments ``largevit_{cell}``, apart from ``spectral_*`` and
  ``checkpoints_*``, so the figure readers of the other studies never see them.

The test split is evaluated once, at the last step of a run of the main set. Pilot and
timing runs do not read it.
"""

from __future__ import annotations

import copy
import json
import math
import platform
import tempfile
import time
import urllib.parse
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import typer
from loguru import logger
from mlflow.exceptions import MlflowException
from scipy.linalg import svd
from torch.utils.data import DataLoader

from vision_spectra.data import batch_augment
from vision_spectra.data.medmnist_large import (
    EvalBatches,
    LargeMedMNIST,
    TrainBatches,
    eval_subset,
    prepare,
)
from vision_spectra.experiments.run_spectral_analysis import (
    LARGEVIT_DATASETS,
    LARGEVIT_REFERENCE_STEPS,
    ScenarioConfig,
    build_study_set,
)
from vision_spectra.metrics import split_truncation
from vision_spectra.metrics.spectrum_descriptors import (
    hill_alpha_sv,
    rank_decay_slope_sv,
    spectral_entropy_sv,
    stable_rank_sv,
)
from vision_spectra.settings import (
    DATA_DIR,
    MLRUNS_DIR,
    RUNS_DIR,
    OptimizerConfig,
    OptimizerName,
    SchedulerName,
)
from vision_spectra.training.base import build_optimizer
from vision_spectra.utils.provenance import config_hash, git_state

app = typer.Typer(help="Track B of the large-ViT study: step-based runs at 224 pixels.")

RUNNER_VERSION = 1
FAMILIES: tuple[str, ...] = ("query", "key", "value", "out", "fc1", "fc2")
DATA_ROOT = DATA_DIR / "medmnist_224"
RESUME_ROOT = RUNS_DIR / "largevit"
DROP_PATH_RATE = 0.1
GRAD_CLIP_NORM = 1.0
EVAL_BATCH_SIZE = 256
TRAIN_LOG_EVERY = 100
CHECKPOINT_MINUTES = 10.0
MAIN_SET = "largevit"


class DivergedError(RuntimeError):
    """The training loss stopped being finite; the run is recorded and not repeated."""


# =============================================================================
# Pure pieces: schedule, seeds, model, spectra
# =============================================================================


def lr_factor(step: int, warmup_steps: int, total_steps: int, scheduler: str = "cosine") -> float:
    """Multiplier of the base learning rate for the update with 0-based index ``step``.

    Linear warm-up over the first ``warmup_steps`` updates, then a half cosine that reaches
    zero after the last update (``scheduler="none"`` keeps the rate constant).
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if scheduler == "none":
        return 1.0
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def step_seed(seed: int, step: int) -> int:
    """Seed of the global generator for one update (stochastic depth), from ``(seed, step)``."""
    return (int(seed) * 1_000_003 + int(step)) * 16 + 1


def create_model(config: ScenarioConfig, seed: int) -> torch.nn.Module:
    """The timm ViT of a cell, with block weights that depend on the seed only.

    The backbone is built without a classifier, so the generator has produced the same
    numbers for every number of classes when the blocks are initialised; the classifier is
    initialised afterwards from its own generator (truncated normal, standard deviation
    0.02, zero bias, as timm does for its linear layers).
    """
    import timm

    if config.image_size % config.patch_size != 0:
        raise ValueError(
            f"{config.name}: image size {config.image_size} is not a multiple of the patch "
            f"size {config.patch_size}"
        )
    torch.manual_seed(seed)
    model = timm.create_model(
        config.timm_model,
        pretrained=False,
        num_classes=0,
        img_size=config.image_size,
        patch_size=config.patch_size,
        embed_dim=config.embed_dim,
        depth=config.depth,
        drop_path_rate=DROP_PATH_RATE,
    )
    patch = model.patch_embed.patch_size
    if (
        len(model.blocks) != config.depth
        or model.embed_dim != config.embed_dim
        or tuple(patch) != (config.patch_size, config.patch_size)
    ):
        raise ValueError(
            f"{config.timm_model} has depth {len(model.blocks)}, width {model.embed_dim}, patch "
            f"{tuple(patch)}; the cell {config.name} says {config.depth}, {config.embed_dim}, "
            f"{config.patch_size}"
        )
    head = torch.nn.Linear(config.embed_dim, config.num_classes)
    generator = torch.Generator().manual_seed(int(seed) * 1_000_003 + 0x4EAD)
    torch.nn.init.trunc_normal_(head.weight, std=0.02, generator=generator)
    torch.nn.init.zeros_(head.bias)
    model.head = head
    model.num_classes = config.num_classes
    return model


def block_matrices(model: torch.nn.Module) -> dict[str, np.ndarray]:
    """The six matrices of every block as ``{"b00_query": array, ...}``.

    Same names and the same split of the fused matrix (rows: query, key, value) as
    ``run_checkpoint_spectra.matrices_from_timm_state_dict``; a test holds the two together.
    """
    out: dict[str, np.ndarray] = {}
    for index, block in enumerate(model.blocks):
        qkv = block.attn.qkv.weight.detach().to("cpu", torch.float32).numpy()
        width = qkv.shape[1]
        for i, family in enumerate(("query", "key", "value")):
            out[f"b{index:02d}_{family}"] = qkv[i * width : (i + 1) * width]
        for family, layer in (
            ("out", block.attn.proj),
            ("fc1", block.mlp.fc1),
            ("fc2", block.mlp.fc2),
        ):
            out[f"b{index:02d}_{family}"] = layer.weight.detach().to("cpu", torch.float32).numpy()
    return out


def singular_values(matrices: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Singular values of every matrix in double precision, largest first."""
    return {
        name: svd(np.asarray(m, dtype=np.float64), compute_uv=False)
        for name, m in matrices.items()
    }


def _strict_mean(values: list[float]) -> float:
    """Mean that is NaN when a value is missing, as in the Track A report."""
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()) if array.size and np.all(np.isfinite(array)) else float("nan")


def spectral_summary(
    values: dict[str, np.ndarray], initial_stable_rank: dict[str, float]
) -> dict[str, float]:
    """Descriptors of one snapshot: model means and means per matrix family.

    ``rel_stable_rank_change`` is ``stable_rank / initial_stable_rank - 1`` per matrix, the
    definition of the published article. ``hill`` is the Hill tail index at the default 10 %
    tail and ``rank_decay_slope`` is the rank-decay slope: two different quantities.
    """
    per: dict[str, dict[str, float]] = {}
    for name, s in values.items():
        rank = stable_rank_sv(s)
        per[name] = {
            "hill": hill_alpha_sv(s),
            "stable_rank": rank,
            "rel_stable_rank_change": rank / initial_stable_rank[name] - 1.0,
            "rank_decay_slope": rank_decay_slope_sv(s),
            "entropy_norm": spectral_entropy_sv(s, normalised=True),
        }
    descriptors = ("hill", "stable_rank", "rel_stable_rank_change", "rank_decay_slope")
    out: dict[str, float] = {}
    for descriptor in (*descriptors, "entropy_norm"):
        out[f"{descriptor}_mean"] = _strict_mean([p[descriptor] for p in per.values()])
    for family in FAMILIES:
        members = [p for name, p in per.items() if name.endswith(f"_{family}")]
        for descriptor in ("hill", "rel_stable_rank_change"):
            out[f"{family}/{descriptor}"] = _strict_mean([p[descriptor] for p in members])
    return out


# =============================================================================
# Run identity and MLflow
# =============================================================================


def run_config(config: ScenarioConfig, seed: int, data_md5: str) -> dict[str, Any]:
    """Everything that defines a run. Its hash decides whether a run is already finished."""
    return {
        "runner_version": RUNNER_VERSION,
        "cell": config.name,
        "study_set": config.study_set,
        "timm_model": config.timm_model,
        "embed_dim": config.embed_dim,
        "depth": config.depth,
        "image_size": config.image_size,
        "patch_size": config.patch_size,
        "dataset": config.dataset_name,
        "data_md5": data_md5,
        "num_classes": config.num_classes,
        "train_size": config.train_subsample,
        "batch_size": config.batch_size,
        "optimizer": config.optimizer,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "momentum": config.momentum,
        "scheduler": config.scheduler,
        "total_steps": config.total_steps,
        "warmup_steps": config.warmup_steps,
        "log_steps": list(config.log_steps),
        "precision": config.precision,
        "drop_path_rate": DROP_PATH_RATE,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "adam_betas": list(OptimizerConfig().betas),
        "augmentation": batch_augment.settings(),
        "seed": int(seed),
    }


def experiment_name(cell: str) -> str:
    return f"largevit_{cell}"


def _experiment_id(cell: str) -> str:
    name = experiment_name(cell)
    experiment = mlflow.get_experiment_by_name(name)
    return experiment.experiment_id if experiment else mlflow.create_experiment(name)


def matches_design(config: ScenarioConfig, run: Any) -> bool:
    """Whether a logged run is a run of ``config`` as the code defines the cell now.

    A cell name alone is not enough: after a change of the recipe, of the precision or of
    ``RUNNER_VERSION`` the store still holds finished runs under the same name. The hash is
    rebuilt from the present cell and the data version the run logged.
    """
    params = run.data.params
    try:
        seed = int(params["seed"])
    except (KeyError, ValueError):
        return False
    expected = config_hash(run_config(config, seed, params.get("data_md5", "")))
    return bool(params.get("config_hash") == expected)


def closed_hashes(cell: str) -> dict[str, str]:
    """``{config_hash: "finished" | "diverged"}`` of the runs that are not to be repeated."""
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name(cell))
    if experiment is None:
        return {}
    out: dict[str, str] = {}
    for run in client.search_runs([experiment.experiment_id], max_results=5000):
        key = run.data.params.get("config_hash")
        if key is None:
            continue
        if run.info.status == "FINISHED":
            out[key] = "finished"
        elif run.data.tags.get("exclusion") == "diverged":
            out.setdefault(key, "diverged")
    return out


def _environment_params(device: torch.device) -> dict[str, str]:
    import timm

    name = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor()
    return {
        **git_state(),
        "device": device.type,
        "device_name": name or "unknown",
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
    }


def _log_snapshot(values: dict[str, np.ndarray], completed: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"step_{completed:07d}.npz"
        np.savez_compressed(path, **values)  # type: ignore[arg-type]
        mlflow.log_artifact(str(path), artifact_path="spectra")


def _log_final_model(model: torch.nn.Module, config: ScenarioConfig, seed: int, key: str) -> None:
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "timm_model": config.timm_model,
        "num_classes": config.num_classes,
        "image_size": config.image_size,
        "cell": config.name,
        "seed": int(seed),
        "config_hash": key,
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "final.pt"
        torch.save(payload, path)
        mlflow.log_artifact(str(path), artifact_path="model")


# =============================================================================
# Evaluation and training
# =============================================================================


def _autocast(device: torch.device, precision: str) -> Any:
    enabled = precision == "amp"
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def evaluate(
    model: torch.nn.Module,
    data: LargeMedMNIST,
    split: str,
    device: torch.device,
    precision: str = "fp32",
    indices: np.ndarray | None = None,
    num_workers: int = 0,
) -> dict[str, float]:
    """Accuracy (per cent) and mean cross-entropy of ``model`` on a split."""
    loader = DataLoader(
        EvalBatches(data, split, EVAL_BATCH_SIZE, indices),
        batch_size=None,
        shuffle=False,
        num_workers=num_workers,
    )
    return evaluate_batches(model, loader, device, precision)


@torch.no_grad()
def evaluate_batches(
    model: torch.nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    precision: str = "fp32",
) -> dict[str, float]:
    """Accuracy and loss over ``uint8`` batches, e.g. ones kept in memory for the probe."""
    was_training = model.training
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for images, labels in batches:
        labels = labels.to(device)
        with _autocast(device, precision):
            logits = model(batch_augment.prepare_eval(images.to(device)))
        loss_sum += float(
            torch.nn.functional.cross_entropy(logits.float(), labels, reduction="sum")
        )
        correct += int((logits.argmax(dim=1) == labels).sum())
        total += int(labels.numel())
    model.train(was_training)
    return {"accuracy": 100.0 * correct / max(1, total), "loss": loss_sum / max(1, total)}


def _resume_path(config: ScenarioConfig, seed: int, key: str, root: Path) -> Path:
    return root / config.name / f"seed_{seed}_{key}" / "resume.pt"


def _save_resume(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run_cell(
    config: ScenarioConfig,
    seed: int,
    device: torch.device,
    output_dir: Path = MLRUNS_DIR,
    data_root: Path = DATA_ROOT,
    resume_root: Path = RESUME_ROOT,
    evaluate_test: bool | None = None,
    loader_workers: int = 2,
    checkpoint_minutes: float = CHECKPOINT_MINUTES,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Train one (cell, seed) run, or continue it, and log it to MLflow.

    The test split is read by the last step of a run of the main set and by nothing else;
    ``evaluate_test`` overrides that only in tests.
    ``stop_after_steps`` ends the call after that many updates of this call without
    finishing the run; it exists for the tests of the resume path. Returns a summary with
    ``status`` in ``finished``, ``skipped``, ``interrupted`` and ``diverged``.
    """
    if config.total_steps is None or not config.timm_model:
        raise ValueError(f"{config.name} is not a step-based cell")
    if config.precision == "amp" and device.type != "cuda":
        raise ValueError("mixed precision is defined for CUDA only; this device is " + device.type)
    total_steps = config.total_steps
    if evaluate_test is None:
        evaluate_test = config.study_set == MAIN_SET
    data = LargeMedMNIST.open(config.dataset_name, data_root)
    if data.n_classes != config.num_classes:
        raise ValueError(f"{config.name}: {data.n_classes} classes in the data")
    described = run_config(config, seed, data.source_md5)
    key = config_hash(described)

    mlflow.set_tracking_uri(str(output_dir))
    closed = closed_hashes(config.name)
    if key in closed:
        return {"cell": config.name, "seed": seed, "status": "skipped", "reason": closed[key]}

    model = create_model(config, seed).to(device)
    optimizer = build_optimizer(
        model,
        OptimizerConfig(
            name=OptimizerName(config.optimizer),
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            momentum=config.momentum,
            scheduler=SchedulerName.NONE,
        ),
    )
    scaler = torch.amp.GradScaler("cuda") if config.precision == "amp" else None

    resume_path = _resume_path(config, seed, key, resume_root)
    completed, elapsed, train_seconds, run_id = 0, 0.0, 0.0, None
    initial_stable_rank: dict[str, float] = {}
    last: dict[str, float] = {}
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state.get("device", device.type) != device.type:
            raise ValueError(
                f"{config.name} seed {seed} was started on {state['device']}; a run is "
                f"continued on the kind of device it was started on, not on {device.type}"
            )
        try:
            mlflow.get_run(str(state["run_id"]))
        except MlflowException as err:
            raise ValueError(
                f"{resume_path} continues MLflow run {state['run_id']}, which is not in "
                f"{output_dir}; use the store the run was started in, or delete the file to "
                "start the run again"
            ) from err
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        completed, elapsed = int(state["completed"]), float(state["elapsed"])
        train_seconds, run_id = float(state["train_seconds"]), str(state["run_id"])
        initial_stable_rank = dict(state["initial_stable_rank"])
        last = {name: float(value) for name, value in state.get("last", {}).items()}
        logger.info(f"{config.name} seed {seed}: continuing from step {completed}")

    # Step 0 is always measured: the relative change of the stable rank refers to it.
    log_steps = set(config.log_steps) | {0, total_steps}
    started = time.time()
    last_saved = started
    window_loss, window_count = 0.0, 0

    def snapshot(done: int) -> dict[str, float]:
        values = singular_values(block_matrices(model))
        if not initial_stable_rank:
            initial_stable_rank.update({n: stable_rank_sv(s) for n, s in values.items()})
        summary = spectral_summary(values, initial_stable_rank)
        _log_snapshot(values, done)
        for name, value in summary.items():
            if np.isfinite(value):
                mlflow.log_metric(f"spectra/{name}", value, step=done)
        val = evaluate(model, data, "val", device, config.precision, num_workers=loader_workers)
        mlflow.log_metric("val/accuracy", val["accuracy"], step=done)
        mlflow.log_metric("val/loss", val["loss"], step=done)
        return {**summary, "val_accuracy": val["accuracy"], "val_loss": val["loss"]}

    def save_resume() -> None:
        _save_resume(
            resume_path,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "completed": completed,
                "elapsed": elapsed + time.time() - started,
                "train_seconds": train_seconds,
                "run_id": run_id,
                "initial_stable_rank": initial_stable_rank,
                "last": {name: float(value) for name, value in last.items()},
                "device": device.type,
                "config_hash": key,
            },
        )

    start_kwargs: dict[str, Any] = (
        {"run_id": run_id}
        if run_id
        else {"experiment_id": _experiment_id(config.name), "run_name": f"seed_{seed}"}
    )
    status = "finished"
    with mlflow.start_run(**start_kwargs) as run:
        run_id = run.info.run_id
        if "config_hash" not in run.data.params:
            # The resume file comes first, so that a stop from here on continues this run
            # and leaves no second run with the same configuration. The hash is logged
            # last: readers recognise a run by it.
            save_resume()
            mlflow.log_params({k: str(v) for k, v in described.items()})
            mlflow.log_params(_environment_params(device))
            mlflow.log_param("config_json", json.dumps(described, sort_keys=True)[:6000])
            mlflow.set_tags({"cell": config.name, "group": config.group, "seed": str(seed)})
            mlflow.log_param("config_hash", key)
        else:
            state_now = {**git_state(), "device": device.type}
            mlflow.set_tag(f"resumed/step_{completed:07d}", json.dumps(state_now, sort_keys=True))
        if completed == 0 and not initial_stable_rank:
            last = snapshot(0)
            save_resume()

        model.train()
        loader = DataLoader(
            TrainBatches(
                data,
                seed,
                config.train_subsample or data.size("train"),
                config.batch_size,
                first_step=completed,
                last_step=total_steps,
            ),
            batch_size=None,
            shuffle=False,
            num_workers=loader_workers,
            persistent_workers=False,
        )
        tick = time.time()
        for done_here, (images, labels) in enumerate(loader, start=1):
            step = completed
            rate = config.learning_rate * lr_factor(
                step, config.warmup_steps, total_steps, config.scheduler
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            torch.manual_seed(step_seed(seed, step))
            inputs = batch_augment.augment(
                images.to(device), batch_augment.step_generator(seed, step, 0)
            )
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, config.precision):
                loss = torch.nn.functional.cross_entropy(model(inputs), labels)
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                mlflow.set_tags({"exclusion": "diverged", "diverged_at_step": str(step)})
                resume_path.unlink(missing_ok=True)
                raise DivergedError(f"{config.name} seed {seed}: loss not finite at step {step}")
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()
            completed += 1
            window_loss += loss_value
            window_count += 1

            if completed % TRAIN_LOG_EVERY == 0 or completed == total_steps:
                mlflow.log_metric("train/loss", window_loss / window_count, step=completed)
                mlflow.log_metric("train/lr", rate, step=completed)
                window_loss, window_count = 0.0, 0
            if completed in log_steps:
                train_seconds += time.time() - tick
                last = snapshot(completed)
                save_resume()
                last_saved = time.time()
                tick = time.time()
            elif time.time() - last_saved > 60.0 * checkpoint_minutes:
                train_seconds += time.time() - tick
                save_resume()
                last_saved = time.time()
                tick = time.time()
            if stop_after_steps is not None and done_here >= stop_after_steps:
                break
        train_seconds += time.time() - tick

        if completed < total_steps:
            save_resume()
            status = "interrupted"
            mlflow.end_run(status="KILLED")
        else:
            elapsed_total = elapsed + time.time() - started
            images_seen = total_steps * config.batch_size
            if "val_accuracy" not in last:  # a resume file written before the last snapshot
                last = snapshot(completed)
            logged = mlflow.get_run(run_id).data.metrics
            if "final/val_accuracy" not in logged:
                mlflow.log_metric("final/val_accuracy", last["val_accuracy"])
            if "final/test_accuracy" in logged:  # stopped after the test split was read
                last["test_accuracy"] = float(logged["final/test_accuracy"])
            elif evaluate_test:
                test = evaluate(
                    model, data, "test", device, config.precision, num_workers=loader_workers
                )
                mlflow.log_metric("final/test_loss", test["loss"])
                mlflow.log_metric("final/test_accuracy", test["accuracy"])
                last["test_accuracy"] = test["accuracy"]
            mlflow.log_metric("wall_time_s", elapsed_total)
            mlflow.log_metric("train_time_s", train_seconds)
            mlflow.log_metric("images_per_s", images_seen / max(train_seconds, 1e-9))
            if config.save_checkpoint:
                _log_final_model(model, config, seed, key)
            resume_path.unlink(missing_ok=True)
    return {
        "cell": config.name,
        "seed": seed,
        "status": status,
        "completed": completed,
        "config_hash": key,
        "run_id": run_id,
        "train_seconds": train_seconds,
        "images_per_s": completed * config.batch_size / max(train_seconds, 1e-9),
        **{k: v for k, v in last.items() if "/" not in k},
    }


def run_tier(cell: ScenarioConfig) -> int:
    """0: B1 and the quarter-budget cells (H1 and H3); 1: B3, B4, B6; 2: the 4S cells."""
    if (cell.total_steps or 0) > LARGEVIT_REFERENCE_STEPS:
        return 2
    return 0 if cell.group in ("B1", "B2") else 1


def run_order(configs: list[ScenarioConfig]) -> list[tuple[ScenarioConfig, int]]:
    """(cell, seed) jobs by tier, then replicate by replicate (protocol, section 8.9).

    If the budget ends early, the primary contrasts are complete first and every tier is
    left with whole replicates.
    """
    jobs = [
        (run_tier(cell), seed, index, cell)
        for index, cell in enumerate(configs)
        for seed in cell.seeds
    ]
    return [(cell, seed) for _, seed, _, cell in sorted(jobs, key=lambda job: job[:3])]


def run_set(
    configs: list[ScenarioConfig],
    device: torch.device,
    output_dir: Path = MLRUNS_DIR,
    data_root: Path = DATA_ROOT,
    resume_root: Path = RESUME_ROOT,
    seeds: list[int] | None = None,
    loader_workers: int = 2,
) -> list[dict[str, Any]]:
    """Run every (cell, seed) of a set in the order of ``run_order``.

    A run that fails does not stop the sweep; a run that diverges is recorded and not
    repeated.
    """
    jobs = [job for job in run_order(configs) if seeds is None or job[1] in seeds]
    results: list[dict[str, Any]] = []
    for number, (cell, seed) in enumerate(jobs, start=1):
        logger.info(f"[{number}/{len(jobs)}] {cell.name} seed {seed}")
        try:
            result = run_cell(
                cell,
                seed,
                device,
                output_dir,
                data_root,
                resume_root,
                evaluate_test=cell.study_set == MAIN_SET,
                loader_workers=loader_workers,
            )
        except DivergedError as err:
            result = {"cell": cell.name, "seed": seed, "status": "diverged", "reason": str(err)}
        except Exception as err:  # one failed run must not end the sweep
            logger.exception(f"{cell.name} seed {seed} failed")
            result = {"cell": cell.name, "seed": seed, "status": "failed", "reason": repr(err)}
        results.append(result)
        logger.info(f"  -> {result['status']}")
    return results


# =============================================================================
# Probe B5: rank truncation of the final models
# =============================================================================

TRUNCATION_EXPERIMENT = "largevit_truncation"
PROBE_VERSION = 1
PROBE_EVAL_IMAGES = 4_000
PROBE_EVAL_SEED = 20270101
PROBE_TOLERANCE = 1.0  # percentage points of validation accuracy


def latest_finished_runs(config: ScenarioConfig) -> dict[int, Any]:
    """The latest FINISHED run of a cell for every seed, among the runs of its present design."""
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name(config.name))
    if experiment is None:
        return {}
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
        max_results=5000,
    )
    return {int(run.data.params["seed"]): run for run in runs if matches_design(config, run)}


def artifact_path(run: Any, relative: str) -> Path:
    """Local path of an artifact of a run, found inside the store when the store is local.

    The file store records absolute artifact paths, which stop being valid when a store is
    copied from the machine that made it. The layout below the store is fixed, so the file
    is looked up there first and MLflow is asked only if it is not found.
    """
    uri = mlflow.get_tracking_uri()
    if uri.startswith("file:"):
        root: Path | None = Path(urllib.parse.unquote(urllib.parse.urlparse(uri).path))
    else:
        root = None if "://" in uri else Path(uri)
    if root is not None:
        local = root / run.info.experiment_id / run.info.run_id / "artifacts" / relative
        if local.exists():
            return local
    return Path(
        mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path=relative)
    )


def load_final_model(config: ScenarioConfig, run: Any) -> torch.nn.Module:
    """The final model of a finished run, rebuilt from its ``model/final.pt``."""
    path = artifact_path(run, "model/final.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = create_model(config, int(payload["seed"]))
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def probe_model(
    model: torch.nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    precision: str = "fp32",
    tolerance: float = PROBE_TOLERANCE,
) -> dict[str, Any]:
    """Rank and head-drop profiles of one model on batches held in memory."""
    model = model.to(device)

    def accuracy() -> float:
        return evaluate_batches(model, batches, device, precision)["accuracy"]

    reference = accuracy()
    matrices = split_truncation.decompose(model)
    ranks = split_truncation.rank_grid(model.embed_dim)
    by_rank = split_truncation.rank_profile(matrices, accuracy, ranks)
    by_drop = split_truncation.head_drop_profile(matrices, accuracy)
    required = {
        family: split_truncation.required_rank(profile, reference, tolerance)
        for family, profile in by_rank.items()
    }
    restored = accuracy()
    if abs(restored - reference) > 1e-9:
        raise RuntimeError("the probe did not restore the weights of the model")
    return {
        "reference_accuracy": reference,
        "rank_profile": by_rank,
        "head_drop_profile": by_drop,
        "required_rank": required,
        "tolerance": tolerance,
    }


def truncate_cell(
    config: ScenarioConfig,
    device: torch.device,
    output_dir: Path = MLRUNS_DIR,
    data_root: Path = DATA_ROOT,
    eval_images: int = PROBE_EVAL_IMAGES,
) -> list[dict[str, Any]]:
    """Probe every finished run of a cell; a probe that is already logged is skipped."""
    mlflow.set_tracking_uri(str(output_dir))
    data = LargeMedMNIST.open(config.dataset_name, data_root)
    indices = eval_subset(data.size("val"), eval_images, PROBE_EVAL_SEED)
    batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    done = closed_hashes("truncation")
    experiment_id = _experiment_id("truncation")
    results = []
    for seed, run in sorted(latest_finished_runs(config).items()):
        described = {
            "probe_version": PROBE_VERSION,
            "cell": config.name,
            "seed": seed,
            "source_run_id": run.info.run_id,
            "source_config_hash": run.data.params.get("config_hash", ""),
            "eval_split": "val",
            "eval_images": int(len(indices)),
            "eval_seed": PROBE_EVAL_SEED,
            "tolerance": PROBE_TOLERANCE,
            "ranks": list(split_truncation.rank_grid(config.embed_dim)),
            "head_drop_counts": list(split_truncation.HEAD_DROP_COUNTS),
            "precision": config.precision,
        }
        key = config_hash(described)
        if key in done:
            results.append({"cell": config.name, "seed": seed, "status": "skipped"})
            continue
        if batches is None:
            batches = [
                EvalBatches(data, "val", EVAL_BATCH_SIZE, indices)[i]
                for i in range(-(-len(indices) // EVAL_BATCH_SIZE))
            ]
        began = time.time()
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"{config.name}_seed_{seed}"):
            mlflow.log_params({k: str(v) for k, v in described.items()})
            mlflow.log_params({"config_hash": key, **_environment_params(device)})
            mlflow.set_tags({"cell": config.name, "group": config.group, "seed": str(seed)})
            outcome = probe_model(load_final_model(config, run), batches, device, config.precision)
            # The accuracy of always answering the largest class of the probe images: the
            # floor against which the head-drop profile is read (OCTMNIST is not balanced).
            counts = np.bincount(data.labels["val"][indices], minlength=data.n_classes)
            outcome["constant_prediction_accuracy"] = 100.0 * float(counts.max() / counts.sum())
            mlflow.log_metric("reference_accuracy", outcome["reference_accuracy"])
            mlflow.log_metric(
                "constant_prediction_accuracy", outcome["constant_prediction_accuracy"]
            )
            for family, profile in outcome["rank_profile"].items():
                for rank, value in profile.items():
                    mlflow.log_metric(f"rank/{family}_acc", value, step=rank)
                mlflow.log_metric(f"required_rank/{family}", outcome["required_rank"][family])
            for family, profile in outcome["head_drop_profile"].items():
                for count, value in profile.items():
                    mlflow.log_metric(f"headdrop/{family}_acc", value, step=count)
            mlflow.log_dict(outcome, "probe.json")
            mlflow.log_metric("wall_time_s", time.time() - began)
        results.append({"cell": config.name, "seed": seed, "status": "finished", **outcome})
    return results


# =============================================================================
# Timing and projection
# =============================================================================


def timing_cell(config: ScenarioConfig, steps: int) -> ScenarioConfig:
    """A copy of a cell cut to ``steps`` updates, for measuring throughput only."""
    cell = copy.deepcopy(config)
    cell.scenario = f"{config.name}_timing"
    cell.total_steps = steps
    cell.log_steps = (0, steps)
    cell.save_checkpoint = False
    cell.study_set = "largevit-timing"
    cell.group = "timing"
    return cell


def project_hours(
    configs: list[ScenarioConfig],
    images_per_s: dict[int, float],
    snapshot_seconds: dict[int, float],
) -> dict[str, float]:
    """GPU-hours of a set from measured throughput and snapshot cost, per model width."""
    train, overhead, runs = 0.0, 0.0, 0
    for cell in configs:
        steps = cell.total_steps or 0
        per_run = steps * cell.batch_size / images_per_s[cell.embed_dim]
        extra = (len(set(cell.log_steps) | {steps}) + 1) * snapshot_seconds[cell.embed_dim]
        train += len(cell.seeds) * per_run
        overhead += len(cell.seeds) * extra
        runs += len(cell.seeds)
    return {
        "runs": float(runs),
        "train_hours": train / 3600.0,
        "snapshot_hours": overhead / 3600.0,
        "total_hours": (train + overhead) / 3600.0,
    }


# =============================================================================
# CLI
# =============================================================================


def _device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _select(study_set: str, cells_csv: str) -> list[ScenarioConfig]:
    configs = build_study_set(study_set)
    if cells_csv.strip():
        wanted = {c.strip() for c in cells_csv.split(",") if c.strip()}
        unknown = wanted - {c.name for c in configs}
        if unknown:
            raise typer.BadParameter(f"unknown cells {sorted(unknown)} for set {study_set!r}")
        configs = [c for c in configs if c.name in wanted]
    return configs


@app.command("cells")
def cells_command(study_set: str = typer.Option(MAIN_SET, "--set")) -> None:
    """List the cells of a set with their budgets and seeds."""
    configs = build_study_set(study_set)
    for cell in configs:
        typer.echo(
            f"{cell.name:20s} {cell.group:10s} {cell.dataset_name:10s} steps={cell.total_steps:>6} "
            f"lr={cell.learning_rate:g} {cell.optimizer:5s} {cell.precision} "
            f"seeds={len(cell.seeds)}"
        )
    typer.echo(f"{len(configs)} cells, {sum(len(c.seeds) for c in configs)} runs")


@app.command("prepare-data")
def prepare_data_command(
    data_root: Path = typer.Option(DATA_ROOT, "--data-root"),
    datasets: str = typer.Option(",".join(d[1] for d in LARGEVIT_DATASETS), "--datasets"),
) -> None:
    """Download (if needed), check and unpack the 224-pixel files of MedMNIST+."""
    for name in [d.strip() for d in datasets.split(",") if d.strip()]:
        manifest = prepare(name, data_root)
        shape = manifest["arrays"]["train_images"]["shape"]
        typer.echo(f"{name}: train {shape}, MD5 {manifest['source_md5']}")


@app.command("run")
def run_command(
    study_set: str = typer.Option(MAIN_SET, "--set", help="largevit or largevit-pilot"),
    cells_csv: str = typer.Option("", "--cells", help="comma-separated cell names"),
    seeds_csv: str = typer.Option("", "--seeds", help="only these seeds of the cells' lists"),
    device: str = typer.Option("auto", "--device"),
    output_dir: Path = typer.Option(MLRUNS_DIR, "--output", "-o", help="MLflow store"),
    data_root: Path = typer.Option(DATA_ROOT, "--data-root"),
    loader_workers: int = typer.Option(2, "--loader-workers"),
) -> None:
    """Run a set; finished runs are skipped and interrupted runs continue."""
    configs = _select(study_set, cells_csv)
    seeds = [int(s) for s in seeds_csv.split(",") if s.strip()] or None
    results = run_set(
        configs,
        _device(device),
        output_dir,
        data_root,
        seeds=seeds,
        loader_workers=loader_workers,
    )
    counts: dict[str, int] = {}
    for result in results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    typer.echo(", ".join(f"{n} {status}" for status, n in sorted(counts.items())))
    for result in results:
        if result["status"] in ("failed", "diverged"):
            typer.echo(
                f"  {result['status'].upper()} {result['cell']} seed {result['seed']}: "
                f"{result.get('reason', '')}"
            )
    if counts.get("failed"):
        raise typer.Exit(code=1)


@app.command("truncate")
def truncate_command(
    cells_csv: str = typer.Option(
        "s16_path_s,s16_oct_s,b16_path_s,b16_oct_s", "--cells", help="cells whose models to probe"
    ),
    device: str = typer.Option("auto", "--device"),
    output_dir: Path = typer.Option(MLRUNS_DIR, "--output", "-o"),
    data_root: Path = typer.Option(DATA_ROOT, "--data-root"),
) -> None:
    """Probe B5 on the final models of finished runs (validation images only)."""
    for cell in _select(MAIN_SET, cells_csv):
        for result in truncate_cell(cell, _device(device), output_dir, data_root):
            required = result.get("required_rank", {}).get("all", "")
            typer.echo(f"{result['cell']} seed {result['seed']}: {result['status']} {required}")


@app.command("time")
def time_command(
    steps: int = typer.Option(300, "--steps", help="updates per timing run"),
    dataset: str = typer.Option("octmnist", "--dataset"),
    device: str = typer.Option("auto", "--device"),
    output_dir: Path = typer.Option(MLRUNS_DIR, "--output", "-o"),
    data_root: Path = typer.Option(DATA_ROOT, "--data-root"),
    loader_workers: int = typer.Option(2, "--loader-workers"),
    precision: str = typer.Option("", "--precision", help="fp32 or amp; default: the set's"),
) -> None:
    """Measure throughput on this machine and project the whole main set from it.

    Runs the ViT-S and ViT-B pilot cells of one data set for ``--steps`` updates each. It
    reads training and validation data only.
    """
    resolved = _device(device)
    pilots = {
        c.embed_dim: c
        for c in build_study_set("largevit-pilot")
        if c.dataset_name == dataset and c.optimizer == "adamw"
    }
    speed: dict[int, float] = {}
    snapshot: dict[int, float] = {}
    for width, pilot in sorted(pilots.items()):
        cell = timing_cell(pilot, steps)
        if precision:
            cell.precision = precision
        cell.scenario = f"{cell.name}_{resolved.type}_{cell.precision}_{int(time.time())}"
        began = time.time()
        result = run_cell(
            cell, pilot.seeds[0], resolved, output_dir, data_root, loader_workers=loader_workers
        )
        wall = time.time() - began
        speed[width] = result["images_per_s"]
        snapshot[width] = max(0.0, wall - result["train_seconds"]) / 2.0
        typer.echo(
            f"{pilot.model_name}: {speed[width]:.1f} images/s over {steps} steps, "
            f"{snapshot[width]:.1f} s per snapshot with validation"
        )
    main = build_study_set(MAIN_SET)
    projection = project_hours(main, speed, snapshot)
    typer.echo(
        f"main set on {resolved.type} ({precision or main[0].precision}): "
        f"{projection['runs']:.0f} runs, {projection['train_hours']:.1f} h of training and "
        f"{projection['snapshot_hours']:.1f} h of snapshots, {projection['total_hours']:.1f} h"
    )


@app.command("report")
def report_command(
    output_dir: Path = typer.Option(None, "--output-dir", help="default: the Track B folder"),
    tracking_dir: Path = typer.Option(MLRUNS_DIR, "--mlruns", help="MLflow store"),
) -> None:
    """Rebuild every Track B table and figure from the logged runs."""
    from vision_spectra.analysis import largevit_report

    status = largevit_report.generate_report(
        output_dir or largevit_report.OUTPUT_DIR, tracking_dir
    )
    typer.echo(
        f"{'COMPLETE' if status['complete'] else 'PARTIAL'}: {status['runs_finished']} of "
        f"{status['runs_listed']} runs, {status['tables']} tables, {status['figures']} figure files"
    )
    for reason in status["reasons"]:
        typer.echo(f"  {reason}")
