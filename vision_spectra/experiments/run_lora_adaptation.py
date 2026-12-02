"""Low-rank adaptation of the study's final checkpoints to a downstream MedMNIST task.

The spectral study argues that the low-dimensional structure of a trained weight matrix is set
by how long the model was trained more than by its data. This module tests one practical
reading of that statement: take base models that differ in training length (about 1k against
70k optimizer steps) and in training data (synthetic shapes against PathMNIST), freeze them,
and adapt each to a new task through LoRA updates of rank ``r`` on every attention and MLP
matrix, next to a linear probe (``r = 0``) and full fine-tuning. The question is whether the
accuracy reached at a given adapter rank follows the base model's training length, its data,
or both.

Each adaptation run also records where the learned update lies in the singular basis of the
frozen matrix: the stable rank of ``ΔW = B A`` and the share of its energy in the head block
(top tenth of singular directions), relative to the isotropic share, the same statistic the
gradient probe of the study uses.

Usage::

    vision-spectra lora run --bases w192_syn,w192_pathshort,w192_synlong,w192_path \\
        --datasets bloodmnist,dermamnist --ranks 0,1,2,4,8,16 --full --seeds 42,142,242 \\
        --device mps --results references/manuscript/v2/analysis/lora_results.csv
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import torch
import typer
from rich.console import Console
from torch import nn
from torch.nn import functional as F  # noqa: N812

from vision_spectra.experiments.run_spectral_analysis import DeviceChoice
from vision_spectra.settings import DATA_DIR, MLRUNS_DIR, resolve_device, set_seed

console = Console()
app = typer.Typer(help="Low-rank adaptation of the study checkpoints to a downstream task")

HEAD_FRACTION = 0.1  # head = top tenth of singular directions, at least five (as in the study)
TARGET_MODULES = ("qkv", "proj", "fc1", "fc2")
DOWNSTREAM_CLASSES = {"bloodmnist": 8, "dermamnist": 7, "pathmnist": 9}


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a trainable rank-``r`` update ``scaling * B A``.

    ``B`` starts at zero, so the wrapped layer initially computes exactly what the base layer
    computes. ``scaling = alpha / r`` with ``alpha = r`` by default, i.e. a scaling of one at
    every rank, so the same learning rate is used across ranks.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.base = base
        self.rank = rank
        self.scaling = (alpha if alpha is not None else float(rank)) / rank
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * F.linear(F.linear(x, self.lora_a), self.lora_b)

    @torch.no_grad()
    def delta(self) -> torch.Tensor:
        """The learned update ``ΔW`` in the layout of ``base.weight`` (out × in)."""
        return self.scaling * (self.lora_b @ self.lora_a)


@dataclass
class AdaptationConfig:
    """One adaptation run: a base checkpoint, a downstream dataset and an adapter setting."""

    base_tag: str  # study cell of the base model, e.g. "w192_path"
    base_seed: int  # seed of the base run (also seeds the adaptation)
    dataset_name: str  # downstream MedMNIST dataset
    rank: int = 4  # LoRA rank; 0 = linear probe (new head only)
    full: bool = False  # full fine-tuning: every parameter trainable, ``rank`` ignored
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3  # adapters and head
    full_learning_rate: float = 1e-4  # full fine-tuning uses the study's base rate
    weight_decay: float = 0.0
    warmup_epochs: int = 1
    targets: tuple[str, ...] = TARGET_MODULES

    @property
    def mode(self) -> str:
        return "full" if self.full else ("probe" if self.rank == 0 else "lora")

    @property
    def label(self) -> str:
        return "full" if self.full else f"r{self.rank}"


def find_base_checkpoint(base_tag: str, seed: int, mlruns_dir: Path) -> Path:
    """Path of ``model/final.pt`` of the latest finished run of ``spectral_{base_tag}`` with
    the given seed (the same latest-run-per-seed rule the figure readers use)."""
    client = mlflow.tracking.MlflowClient(tracking_uri=str(mlruns_dir))
    experiment = client.get_experiment_by_name(f"spectral_{base_tag}")
    if experiment is None:
        raise FileNotFoundError(f"no MLflow experiment spectral_{base_tag} in {mlruns_dir}")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"params.seed = '{seed}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    for run in runs:
        path = (
            Path(mlruns_dir)
            / experiment.experiment_id
            / run.info.run_id
            / "artifacts"
            / "model"
            / "final.pt"
        )
        if path.exists():
            return path
    raise FileNotFoundError(f"no final.pt for spectral_{base_tag} seed {seed} in {mlruns_dir}")


def build_model_from_payload(payload: dict[str, Any]) -> nn.Module:
    """Rebuild the study ViT from a ``final.pt`` payload and load its weights."""
    import timm

    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=False,
        num_classes=int(payload["num_classes"]),
        in_chans=3,
        img_size=int(payload["image_size"]),
        patch_size=int(payload["patch_size"]),
        embed_dim=int(payload["embed_dim"]),
        depth=int(payload["depth"]),
        num_heads=int(payload["num_heads"]),
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    return model


def prepare_for_adaptation(
    model: nn.Module,
    num_classes: int,
    rank: int,
    full: bool = False,
    targets: tuple[str, ...] = TARGET_MODULES,
) -> list[tuple[str, LoRALinear]]:
    """Give ``model`` a fresh ``num_classes`` head and set what is trainable.

    ``full`` trains everything. Otherwise the backbone is frozen, the new head is trained, and
    for ``rank > 0`` every ``targets`` linear layer of every block gets a ``LoRALinear``.
    Returns the adapters as ``(name, module)`` pairs.
    """
    model.reset_classifier(num_classes)  # type: ignore[operator]
    if full:
        for p in model.parameters():
            p.requires_grad_(True)
        return []
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.head.parameters():  # type: ignore[union-attr]
        p.requires_grad_(True)
    adapters: list[tuple[str, LoRALinear]] = []
    if rank > 0:
        for i, block in enumerate(model.blocks):  # type: ignore[arg-type, union-attr]
            for owner_name, owner in (("attn", block.attn), ("mlp", block.mlp)):
                for target in targets:
                    layer = getattr(owner, target, None)
                    if isinstance(layer, nn.Linear):
                        wrapped = LoRALinear(layer, rank)
                        setattr(owner, target, wrapped)
                        adapters.append((f"blocks.{i}.{owner_name}.{target}", wrapped))
    return adapters


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _matrix_parts(name: str, weight: torch.Tensor, delta: torch.Tensor):
    """Yield ``(name, W, ΔW)``; the fused ``attn.qkv`` is split into Q, K and V as in the
    study's weight extraction."""
    if name.endswith("attn.qkv"):
        d = weight.shape[0] // 3
        for j, part in enumerate("qkv"):
            sl = slice(j * d, (j + 1) * d)
            yield f"{name[:-3]}{part}", weight[sl], delta[sl]
    else:
        yield name, weight, delta


@torch.no_grad()
def update_statistics(adapters: list[tuple[str, LoRALinear]]) -> dict[str, float]:
    """Where the learned updates lie relative to the frozen matrices, averaged over matrices:
    the stable rank of ``ΔW``, its Frobenius norm relative to ``W``, and the share of its
    energy in the head block of the singular basis of ``W`` divided by the isotropic share
    ``h² / (m n)``. SVD in float64 on the CPU."""
    stable_ranks, rel_norms, enrichments = [], [], []
    for name, adapter in adapters:
        weight = adapter.base.weight.detach().cpu().double()
        delta = adapter.delta().cpu().double()
        for _, w, dw in _matrix_parts(name, weight, delta):
            energy = float((dw**2).sum())
            if energy <= 0.0:
                continue
            m, n = w.shape
            u, _, vh = torch.linalg.svd(w, full_matrices=False)
            h = max(5, int(HEAD_FRACTION * min(m, n)))
            head = u[:, :h].T @ dw @ vh[:h].T
            spectral = float(torch.linalg.matrix_norm(dw, ord=2)) ** 2
            stable_ranks.append(energy / spectral)
            rel_norms.append(math.sqrt(energy / float((w**2).sum())))
            enrichments.append((float((head**2).sum()) / energy) / (h * h / (m * n)))
    if not stable_ranks:
        return {}
    k = len(stable_ranks)
    return {
        "delta_stable_rank_mean": sum(stable_ranks) / k,
        "delta_rel_norm_mean": sum(rel_norms) / k,
        "delta_head_enrichment_mean": sum(enrichments) / k,
        "delta_num_matrices": float(k),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    """Top-1 accuracy (%) over a loader."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if labels.dim() > 1:
            labels = labels.squeeze(-1)
        correct += int((model(images).argmax(1) == labels).sum())
        total += int(labels.numel())
    return 100.0 * correct / max(1, total)


def lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warm-up to one, then cosine decay to zero, per optimizer step (0-based)."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train_adaptation(
    model: nn.Module,
    train_loader,
    config: AdaptationConfig,
    device: torch.device,
) -> dict[str, float]:
    """Train the trainable parameters of ``model`` with AdamW; returns loss summaries."""
    params = [p for p in model.parameters() if p.requires_grad]
    base_lr = config.full_learning_rate if config.full else config.learning_rate
    optimizer = torch.optim.AdamW(params, lr=base_lr, weight_decay=config.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = steps_per_epoch * config.warmup_epochs
    criterion = nn.CrossEntropyLoss()
    step = 0
    epoch_loss = float("nan")
    first_epoch_loss = float("nan")
    for epoch in range(config.epochs):
        model.train()
        running, seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            if labels.dim() > 1:
                labels = labels.squeeze(-1)
            for group in optimizer.param_groups:
                group["lr"] = base_lr * lr_factor(step, total_steps, warmup_steps)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            step += 1
            running += float(loss) * labels.numel()
            seen += int(labels.numel())
        epoch_loss = running / max(1, seen)
        if epoch == 0:
            first_epoch_loss = epoch_loss
    return {
        "train_loss_first_epoch": first_epoch_loss,
        "train_loss_final": epoch_loss,
        "total_steps": float(total_steps),
    }


def run_adaptation(
    config: AdaptationConfig,
    device: torch.device,
    mlruns_dir: Path = MLRUNS_DIR,
    data_dir: Path = DATA_DIR,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Adapt one base checkpoint to one downstream dataset and evaluate on its test split."""
    from vision_spectra.data import get_dataset
    from vision_spectra.settings import DatasetConfig, DatasetName

    started = time.time()
    set_seed(config.base_seed)
    checkpoint = find_base_checkpoint(config.base_tag, config.base_seed, mlruns_dir)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model_from_payload(payload)
    num_classes = DOWNSTREAM_CLASSES[config.dataset_name]
    adapters = prepare_for_adaptation(model, num_classes, config.rank, config.full, config.targets)
    model.to(device)

    dataset = get_dataset(
        DatasetConfig(
            name=DatasetName(config.dataset_name), batch_size=config.batch_size, num_workers=0
        ),
        data_dir=data_dir,
    )
    train_loader = dataset.get_train_loader()
    summary = train_adaptation(model, train_loader, config, device)
    row: dict[str, Any] = {
        **{k: v for k, v in asdict(config).items() if k != "targets"},
        "mode": config.mode,
        "label": config.label,
        "base_dataset": payload["dataset"],
        "base_test_accuracy": float(payload["test_accuracy"]),
        "trainable_params": count_trainable(model),
        "val_accuracy": evaluate(model, dataset.get_val_loader(), device),
        "test_accuracy": evaluate(model, dataset.get_test_loader(), device),
        **summary,
        **update_statistics(adapters),
        "seconds": time.time() - started,
    }
    if log_mlflow:
        mlflow.set_tracking_uri(str(mlruns_dir))
        mlflow.set_experiment(f"lora_{config.base_tag}_{config.dataset_name}")
        with mlflow.start_run(run_name=f"seed_{config.base_seed}_{config.label}"):
            mlflow.log_params(
                {k: v for k, v in row.items() if isinstance(v, str | int | bool)}
                | {"seed": config.base_seed, "base_checkpoint": str(checkpoint)}
            )
            mlflow.log_metrics(
                {f"final/{k}": float(v) for k, v in row.items() if isinstance(v, float) and v == v}
            )
    return row


RESULT_KEY = ("base_tag", "base_seed", "dataset_name", "label", "epochs")
RESULT_FIELDS = (
    "base_tag",
    "base_seed",
    "base_dataset",
    "base_test_accuracy",
    "dataset_name",
    "mode",
    "label",
    "rank",
    "full",
    "epochs",
    "batch_size",
    "learning_rate",
    "full_learning_rate",
    "weight_decay",
    "warmup_epochs",
    "trainable_params",
    "total_steps",
    "train_loss_first_epoch",
    "train_loss_final",
    "val_accuracy",
    "test_accuracy",
    "delta_stable_rank_mean",
    "delta_rel_norm_mean",
    "delta_head_enrichment_mean",
    "delta_num_matrices",
    "seconds",
)


def _done_keys(results: Path) -> set[tuple[str, ...]]:
    if not results.exists():
        return set()
    with results.open() as fh:
        return {tuple(str(r[k]) for k in RESULT_KEY) for r in csv.DictReader(fh)}


def _append_row(results: Path, row: dict[str, Any]) -> None:
    results.parent.mkdir(parents=True, exist_ok=True)
    new = not results.exists()
    with results.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS, extrasaction="ignore", restval="")
        if new:
            writer.writeheader()
        writer.writerow(row)


@app.command("run")
def run(
    bases: str = typer.Option(
        "w192_syn,w192_pathshort,w192_synlong,w192_path",
        "--bases",
        help="Comma-separated study cells whose final checkpoints are adapted",
    ),
    datasets: str = typer.Option("bloodmnist,dermamnist", "--datasets"),
    ranks: str = typer.Option("0,1,2,4,8,16", "--ranks", help="LoRA ranks; 0 = linear probe"),
    full: bool = typer.Option(True, "--full/--no-full", help="Also run full fine-tuning"),
    seeds: str = typer.Option("42,142,242", "--seeds", help="Base-run seeds"),
    epochs: int = typer.Option(20, "--epochs"),
    device: DeviceChoice = typer.Option(DeviceChoice.AUTO, "--device"),
    output_dir: Path = typer.Option(MLRUNS_DIR, "--output", "-o", help="MLflow store"),
    results: Path = typer.Option(
        None, "--results", help="CSV to append one row per run to; finished rows are skipped"
    ),
) -> None:
    """Adapt every base × seed to every dataset at every rank, the linear probe included."""
    resolved = resolve_device(device.value)
    rank_list = [int(x) for x in ranks.split(",") if x.strip()]
    settings: list[tuple[int, bool]] = [(r, False) for r in rank_list]
    if full:
        settings.append((0, True))
    done = _done_keys(results) if results is not None else set()
    jobs = [
        AdaptationConfig(
            base_tag=b, base_seed=int(s), dataset_name=d, rank=r, full=f, epochs=epochs
        )
        for d in (x.strip() for x in datasets.split(",") if x.strip())
        for b in (x.strip() for x in bases.split(",") if x.strip())
        for s in (x.strip() for x in seeds.split(",") if x.strip())
        for r, f in settings
    ]
    console.print(f"[bold]{len(jobs)} adaptation runs[/bold] on {resolved}")
    for i, job in enumerate(jobs, 1):
        key = tuple(str(getattr(job, k)) for k in RESULT_KEY)
        if key in done:
            continue
        row = run_adaptation(job, resolved, mlruns_dir=output_dir)
        if results is not None:
            _append_row(results, row)
        console.print(
            f"  [{i}/{len(jobs)}] {job.base_tag} seed {job.base_seed} → {job.dataset_name} "
            f"{job.label}: test {row['test_accuracy']:.2f}%  ({row['seconds']:.0f}s)"
        )


if __name__ == "__main__":
    app()
