"""Weight spectra of public ViT checkpoints (Track A of the large-ViT study).

For every checkpoint of a fixed inventory the runner obtains the file, extracts the six
block matrices of each transformer block (query, key, value, attention output, the two MLP
matrices), computes their singular values in double precision and logs them to MLflow. No
model is built and no data is needed. Every descriptor, table and figure is derived later
from the stored singular values (``vision_spectra.analysis.checkpoint_report``).

Collections
-----------
``augreg``       the pre-trained checkpoints of "How to train your ViT?" (Steiner et al.),
                 read from ``gs://vit_models/augreg/index.csv``: per architecture a balanced
                 grid of 3 (data and length) x 7 (augmentation) x 2 (weight decay) x 2
                 (dropout and stochastic depth).
``second_tier``  checkpoints of other training methods, listed with the source of every
                 recipe value in ``configs/large_vit/second_tier.yaml``.
``control``      Gaussian matrices of the same shapes, the untrained reference.

MLflow experiments are ``checkpoints_{collection}``; the prefix differs from ``spectral_`` on
purpose, so the figure readers of the training study never pick these runs up.

A run is identified by a hash of its full specification. A checkpoint whose hash already has
a finished run is skipped, so the command can be stopped and started again at any point.
Each run logs the specification, git commit and dirty flag, the SHA-256 and size of the
checkpoint file, the device and the wall time.

The protocol of the analysis is ``docs/PROTOCOL_LARGE_VIT.md``.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import platform
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import mlflow
import numpy as np
import scipy
import typer
import yaml
from loguru import logger
from pydantic import Field
from scipy.linalg import svd

from vision_spectra.metrics.spectrum_descriptors import hill_alpha_sv, stable_rank_sv
from vision_spectra.settings import CONFIGS_DIR, DATA_DIR, MLRUNS_DIR, _StrictModel
from vision_spectra.utils.provenance import config_hash, file_sha256, git_state

app = typer.Typer(help="Weight spectra of public ViT checkpoints (large-ViT study, Track A)")

# Bump when the extraction or the stored format changes: it is part of the run hash.
EXTRACTION_VERSION = 1

FAMILIES: tuple[str, ...] = ("query", "key", "value", "out", "fc1", "fc2")
# Block-matrix dimensions per architecture: embedding width, MLP width, depth.
ARCHITECTURES: dict[str, dict[str, int]] = {
    "S/16": {"width": 384, "mlp": 1536, "depth": 12},
    "B/16": {"width": 768, "mlp": 3072, "depth": 12},
}
COLLECTIONS: tuple[str, ...] = ("augreg", "second_tier", "control")

AUGREG_BASE_URL = "https://storage.googleapis.com/vit_models/augreg"
AUGREG_INDEX_URL = f"{AUGREG_BASE_URL}/index.csv"
AUGREG_PAPER = "Steiner et al., How to train your ViT?, TMLR 2022, arXiv:2106.10270"
# Data-and-length cells of the grid, as the index names them, and their size per architecture.
AUGREG_CELLS: tuple[str, ...] = ("i1k", "i21k_30", "i21k")
AUGREG_GRID_SIZE = 84
# Recipe values that are the same for every pre-trained checkpoint (section 3.4 of the paper).
AUGREG_CONSTANTS: dict[str, str] = {
    "optimizer": "Adam (beta1 0.9, beta2 0.999)",
    "batch_size": "4096",
    "schedule": "linear warm-up 10k steps, cosine decay",
    "grad_clip": "global norm 1",
    "resolution": "224",
    "patch_size": "16",
}

CHECKPOINT_DIR = DATA_DIR / "checkpoints"
SECOND_TIER_YAML = CONFIGS_DIR / "large_vit" / "second_tier.yaml"

CONTROL_SEEDS: tuple[int, ...] = tuple(range(20261229, 20261239))


class CheckpointShapeError(ValueError):
    """The file does not hold the block matrices of the stated architecture."""


# =============================================================================
# Specification
# =============================================================================


class SourcedValue(_StrictModel):
    """One recipe value with where it was read. Empty value = not published."""

    value: str = ""
    source: str = ""
    note: str = ""


class CheckpointSpec(_StrictModel):
    """One checkpoint of the inventory."""

    id: str = Field(min_length=1)
    collection: Literal["augreg", "second_tier"]
    arch: Literal["S/16", "B/16"]
    format: Literal["augreg_npz", "timm_safetensors"]
    location: str = Field(description="URL of the file, or the Hugging Face repository id")
    filename: str = Field(default="", description="File inside the repository, if any")
    revision: str = Field(default="", description="Commit of the repository, if pinned")
    label: str = Field(default="", description="Short name for figures")
    licence: SourcedValue = Field(default_factory=SourcedValue)
    factors: dict[str, str] = Field(default_factory=dict, description="Design factors")
    recipe: dict[str, SourcedValue] = Field(default_factory=dict)
    notes: str = ""

    def run_config(self) -> dict[str, Any]:
        """What identifies a run of this checkpoint (hashed for skip-if-finished)."""
        config: dict[str, Any] = {
            "id": self.id,
            "collection": self.collection,
            "arch": self.arch,
            "format": self.format,
            "location": self.location,
            "filename": self.filename,
            "extraction_version": EXTRACTION_VERSION,
        }
        if self.revision:  # absent for unpinned files, so their hashes do not change
            config["revision"] = self.revision
        return config


# =============================================================================
# Inventory
# =============================================================================


def _augreg_recipe(row: dict[str, str]) -> dict[str, SourcedValue]:
    index = f"{AUGREG_INDEX_URL} (columns ds, epochs, lr, aug, wd, do, sd)"
    paper = f"{AUGREG_PAPER}, section 3.4"
    data_set = "ImageNet-1k" if row["ds"] == "i1k" else "ImageNet-21k"
    recipe = {
        "data_set": SourcedValue(value=data_set, source=index),
        "epochs": SourcedValue(value=str(int(float(row["epochs"]))), source=index),
        "steps": SourcedValue(
            note="not published. At batch 4096, 300 epochs of ImageNet-1k (1.3M images, "
            "paper section 3.1) are about 95k steps; 30 epochs of ImageNet-21k are about 95k "
            "with the 13M images of section 4.3 and about 103k with the 'approximately 14 "
            "million' of section 3.1. The paper calls the two the same compute budget"
        ),
        "learning_rate": SourcedValue(value=row["lr"], source=index, note="peak"),
        "weight_decay": SourcedValue(
            value=row["wd"],
            source=index,
            note="decoupled, multiplied by the learning rate (paper, section 3.3)",
        ),
        "augmentation": SourcedValue(value=row["aug"], source=index),
        "dropout": SourcedValue(value=row["do"], source=index),
        "stochastic_depth": SourcedValue(value=row["sd"], source=index),
        "objective": SourcedValue(value="supervised classification", source=paper),
    }
    for key, value in AUGREG_CONSTANTS.items():
        recipe[key] = SourcedValue(value=value, source=paper)
    return recipe


def build_augreg_specs(index_path: Path, archs: tuple[str, ...]) -> list[CheckpointSpec]:
    """Pre-trained AugReg checkpoints of ``archs`` from the index, ordered recipe by recipe.

    The index repeats a pre-trained checkpoint once per fine-tuning made from it; the unique
    values of its ``filename`` column are the pre-trained checkpoints. Raises if the grid of
    an architecture is not the balanced 3 x 28 design the protocol assumes.
    """
    unique: dict[str, dict[str, str]] = {}
    with index_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["name"] in archs:
                unique.setdefault(row["filename"], row)

    specs: list[CheckpointSpec] = []
    for arch in archs:
        rows = [r for r in unique.values() if r["name"] == arch]
        cells = Counter(r["ds"] for r in rows)
        recipes = Counter((r["aug"], r["wd"], r["do"], r["sd"]) for r in rows)
        pairs = Counter((r["aug"], r["wd"], r["do"], r["ds"]) for r in rows)
        balanced = (
            len(rows) == AUGREG_GRID_SIZE
            and set(cells) == set(AUGREG_CELLS)
            and len(set(cells.values())) == 1
            and set(recipes.values()) == {len(AUGREG_CELLS)}
            and set(pairs.values()) == {1}  # one checkpoint per recipe and cell
            and all(r["do"] == r["sd"] for r in rows)  # dropout and stochastic depth are tied
        )
        if not balanced:
            raise ValueError(
                f"AugReg grid for {arch} is not the balanced 3 x 28 design: "
                f"{len(rows)} checkpoints, cells {dict(cells)}"
            )
        rows.sort(key=lambda r: (r["aug"], r["wd"], r["do"], AUGREG_CELLS.index(r["ds"])))
        for row in rows:
            specs.append(
                CheckpointSpec(
                    id=row["filename"],
                    collection="augreg",
                    arch=arch,  # type: ignore[arg-type]
                    format="augreg_npz",
                    location=f"{AUGREG_BASE_URL}/{row['filename']}.npz",
                    licence=SourcedValue(
                        value="Apache-2.0",
                        source="https://github.com/google-research/vision_transformer (LICENSE)",
                    ),
                    factors={
                        "cell": row["ds"],
                        "aug": row["aug"],
                        "wd": row["wd"],
                        "do": row["do"],
                        "sd": row["sd"],
                        "recipe": f"{row['aug']}|wd{row['wd']}|do{row['do']}",
                    },
                    recipe=_augreg_recipe(row),
                )
            )
    return specs


def load_second_tier(path: Path = SECOND_TIER_YAML) -> list[CheckpointSpec]:
    """Checkpoints of the second tier from the committed YAML list."""
    with path.open() as handle:
        raw = yaml.safe_load(handle) or {}
    specs = [
        CheckpointSpec(collection="second_tier", **entry) for entry in raw.get("checkpoints", [])
    ]
    ids = [s.id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate checkpoint ids in {path}")
    return specs


def write_inventory(specs: list[CheckpointSpec], path: Path) -> None:
    """Long table: one row per checkpoint and field, with the source of the value."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "collection", "arch", "field", "value", "source", "note"])
        for spec in specs:
            head = [spec.id, spec.collection, spec.arch]
            writer.writerow([*head, "location", spec.location, "", spec.filename])
            writer.writerow(
                [*head, "licence", spec.licence.value, spec.licence.source, spec.licence.note]
            )
            for key, item in spec.recipe.items():
                writer.writerow([*head, key, item.value, item.source, item.note])


# =============================================================================
# Files
# =============================================================================


def _remote_size_and_md5(url: str, opener: Any, timeout: float) -> tuple[int | None, str | None]:
    """Size and base64 MD5 of the remote object, from a HEAD request.

    Google Cloud Storage sends the MD5 in ``x-goog-hash``; other servers may send neither.
    """
    request = urllib.request.Request(url, method="HEAD")
    with opener(request, timeout=timeout) as response:
        length = response.headers.get("Content-Length")
        md5 = None
        for header in response.headers.get_all("x-goog-hash") or []:
            for item in header.split(","):
                if item.strip().startswith("md5="):
                    md5 = item.strip()[len("md5=") :]
    return (int(length) if length else None), md5


def _md5_base64(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)  # transfer checksum, as the server sends it
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return base64.b64encode(digest.digest()).decode("ascii")


def verify_file(
    url: str, path: Path, opener: Any = urllib.request.urlopen, timeout: float = 60.0
) -> str | None:
    """Compare a local file with the remote object. ``None`` if they agree, else the reason."""
    total, md5 = _remote_size_and_md5(url, opener, timeout)
    if total is None:
        return "the server reports no size"
    size = path.stat().st_size
    if size != total:
        return f"size {size}, remote {total}"
    if md5 is not None and _md5_base64(path) != md5:
        return "MD5 differs from the remote object"
    return None


def download(
    url: str,
    dest: Path,
    retries: int = 40,
    timeout: float = 60.0,
    opener: Any = urllib.request.urlopen,
    pause: float = 2.0,
) -> None:
    """Download ``url`` to ``dest``, resuming a partial file after an interruption.

    The size of the remote object (and its MD5, where the server sends one) is read first.
    The file is written to ``dest`` + ``.part``, a dropped or stalled connection is retried
    with a ``Range`` request from the last byte received, and the part becomes ``dest`` only
    when its size equals the remote size and its MD5 matches. A part that is longer than the
    remote object, or fails the checksum, is discarded and fetched again. A server that
    reports no size is refused: completeness could not be checked.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if url.startswith("file://"):
        shutil.copyfile(urllib.request.url2pathname(url[len("file://") :]), part)
        part.replace(dest)
        return
    if not url.startswith("https://"):
        raise ValueError(f"only https and file URLs are downloaded, got {url!r}")
    last_error: Exception | None = None
    total: int | None = None
    md5: str | None = None
    for attempt in range(retries):
        try:
            if total is None:
                # The scheme is https: checked above.
                total, md5 = _remote_size_and_md5(url, opener, timeout)
                if total is None:
                    raise ValueError(f"{url} reports no size; the download cannot be checked")
            have = part.stat().st_size if part.exists() else 0
            if have > total:
                part.unlink()
                have = 0
            if have < total:
                headers = {"Range": f"bytes={have}-"} if have else {}
                request = urllib.request.Request(url, headers=headers)
                with opener(request, timeout=timeout) as response:  # nosec B310
                    if have and response.status != 206:  # the range was ignored: start over
                        have = 0
                    with part.open("ab" if have else "wb") as handle:
                        shutil.copyfileobj(response, handle, length=1 << 20)
            size = part.stat().st_size
            if size == total:
                if md5 is None or _md5_base64(part) == md5:
                    part.replace(dest)
                    return
                part.unlink()
                last_error = OSError("MD5 of the downloaded file differs from the remote object")
            else:
                last_error = OSError(f"incomplete: {size} of {total} bytes")
        except ValueError:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
            last_error = err
        wait = min(60.0, pause * (attempt + 1))
        logger.warning(f"download interrupted ({last_error}); retrying in {wait:.0f}s")
        time.sleep(wait)
    raise OSError(f"could not download {url}: {last_error}")


def obtain_file(spec: CheckpointSpec, checkpoint_dir: Path) -> Path:
    """Local path of the checkpoint file, downloading it if it is not there yet."""
    if spec.format == "augreg_npz":
        dest = checkpoint_dir / "augreg" / f"{spec.id}.npz"
        if not dest.exists():
            download(spec.location, dest)
        return dest
    if spec.location.startswith("file://"):
        return Path(urllib.request.url2pathname(spec.location[len("file://") :]))
    # timm ships huggingface_hub and safetensors as dependencies.
    from huggingface_hub import hf_hub_download

    local_dir = checkpoint_dir / "hf" / spec.location.replace("/", "__")
    return Path(
        hf_hub_download(
            repo_id=spec.location,
            filename=spec.filename or "model.safetensors",
            revision=spec.revision or None,
            local_dir=local_dir,
        )
    )


# =============================================================================
# Extraction
# =============================================================================


def _expected_shapes(arch: str) -> dict[str, tuple[int, int]]:
    """Shape of each family as a set of two dimensions (orientation is irrelevant to the SVD)."""
    dims = ARCHITECTURES[arch]
    width, mlp = dims["width"], dims["mlp"]
    square = (width, width)
    return {
        "query": square,
        "key": square,
        "value": square,
        "out": square,
        "fc1": (width, mlp),
        "fc2": (width, mlp),
    }


def _check_shapes(matrices: dict[str, np.ndarray], arch: str) -> None:
    depth = ARCHITECTURES[arch]["depth"]
    expected = _expected_shapes(arch)
    wanted = {f"b{block:02d}_{family}" for block in range(depth) for family in FAMILIES}
    if set(matrices) != wanted:
        missing = sorted(wanted - set(matrices))[:4]
        extra = sorted(set(matrices) - wanted)[:4]
        raise CheckpointShapeError(
            f"expected {len(wanted)} block matrices for {arch}, found {len(matrices)} "
            f"(missing {missing}, unexpected {extra})"
        )
    for name, matrix in matrices.items():
        family = name.split("_", 1)[1]
        if matrix.ndim != 2 or tuple(sorted(matrix.shape)) != tuple(sorted(expected[family])):
            raise CheckpointShapeError(
                f"{name} has shape {matrix.shape}, expected {expected[family]} for {arch}"
            )


_AUGREG_KEY = re.compile(
    r"^Transformer/encoderblock_(\d+)/"
    r"(?:MultiHeadDotProductAttention_\d+/(query|key|value|out)|MlpBlock_\d+/(Dense_[01]))/kernel$"
)


def matrices_from_augreg_npz(path: Path, arch: str) -> dict[str, np.ndarray]:
    """Block matrices of a ``vit_jax`` checkpoint, as ``{"b00_query": array, ...}``.

    The attention kernels are stored per head, ``(width, heads, head_dim)`` for query, key
    and value and ``(heads, head_dim, width)`` for the output projection; they are reshaped
    to ``(width, width)``. Query, key and value are separate arrays in this format.
    """
    width = ARCHITECTURES[arch]["width"]
    matrices: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            match = _AUGREG_KEY.match(key)
            if not match:
                continue
            block, attention, dense = int(match.group(1)), match.group(2), match.group(3)
            kernel = archive[key]
            if attention in ("query", "key", "value"):
                family, matrix = attention, kernel.reshape(kernel.shape[0], -1)
            elif attention == "out":
                family, matrix = "out", kernel.reshape(-1, kernel.shape[-1])
            else:
                family, matrix = ("fc1" if dense == "Dense_0" else "fc2"), kernel
            if attention and matrix.shape != (width, width):
                raise CheckpointShapeError(
                    f"{key} reshapes to {matrix.shape}, expected {(width, width)} for {arch}"
                )
            matrices[f"b{block:02d}_{family}"] = matrix
    _check_shapes(matrices, arch)
    return matrices


_TIMM_KEY = re.compile(r"^blocks\.(\d+)\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2)\.weight$")
_TIMM_FAMILY = {"attn.proj": "out", "mlp.fc1": "fc1", "mlp.fc2": "fc2"}


def matrices_from_timm_state_dict(
    state: dict[str, np.ndarray], arch: str
) -> dict[str, np.ndarray]:
    """Block matrices of a timm ViT state dict, as ``{"b00_query": array, ...}``.

    timm stores query, key and value as one matrix of shape ``(3 * width, width)``; its
    three row blocks are, in this order, query, key and value (the same split as
    ``metrics.extraction.extract_qkv_weights``).
    """
    width = ARCHITECTURES[arch]["width"]
    matrices: dict[str, np.ndarray] = {}
    for key, value in state.items():
        match = _TIMM_KEY.match(key)
        if not match:
            continue
        block, module = int(match.group(1)), match.group(2)
        weight = np.asarray(value)
        if module == "attn.qkv":
            if weight.shape != (3 * width, width):
                raise CheckpointShapeError(
                    f"{key} has shape {weight.shape}, expected {(3 * width, width)} for {arch}"
                )
            for i, family in enumerate(("query", "key", "value")):
                matrices[f"b{block:02d}_{family}"] = weight[i * width : (i + 1) * width]
        else:
            matrices[f"b{block:02d}_{_TIMM_FAMILY[module]}"] = weight
    _check_shapes(matrices, arch)
    return matrices


def load_matrices(spec: CheckpointSpec, path: Path) -> dict[str, np.ndarray]:
    """Block matrices of a checkpoint file in either supported format."""
    if spec.format == "augreg_npz":
        return matrices_from_augreg_npz(path, spec.arch)
    from safetensors.numpy import load_file

    return matrices_from_timm_state_dict(load_file(str(path)), spec.arch)


def singular_values(matrices: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Singular values of every matrix, in double precision, largest first."""
    return {
        name: svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
        for name, matrix in matrices.items()
    }


def control_singular_values(arch: str, seeds: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Singular values of Gaussian matrices with the shapes of ``arch``.

    Keys are ``"{kind}_s{seed}"`` with kind ``square`` (query, key, value, output) or
    ``mlp`` (both MLP matrices: a matrix and its transpose share their singular values).
    """
    dims = ARCHITECTURES[arch]
    shapes = {"square": (dims["width"], dims["width"]), "mlp": (dims["mlp"], dims["width"])}
    out: dict[str, np.ndarray] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for kind, shape in shapes.items():
            out[f"{kind}_s{seed}"] = svd(rng.standard_normal(shape), compute_uv=False)
    return out


# =============================================================================
# MLflow
# =============================================================================


def experiment_name(collection: str) -> str:
    return f"checkpoints_{collection}"


def _experiment_id(collection: str) -> str:
    """Id of the collection's experiment, created on first use.

    Runs are started with this id instead of ``mlflow.set_experiment``, so the runner does
    not change MLflow's process-wide active experiment.
    """
    name = experiment_name(collection)
    experiment = mlflow.get_experiment_by_name(name)
    return experiment.experiment_id if experiment else mlflow.create_experiment(name)


def _finished_hashes(client: mlflow.tracking.MlflowClient, collection: str) -> set[str]:
    experiment = client.get_experiment_by_name(experiment_name(collection))
    if experiment is None:
        return set()
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        max_results=5000,
    )
    return {r.data.params["config_hash"] for r in runs if "config_hash" in r.data.params}


def _environment_params() -> dict[str, str]:
    return {
        **git_state(),
        "device": "cpu",
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "extraction_version": str(EXTRACTION_VERSION),
    }


def _log_singular_values(values: dict[str, np.ndarray], config: dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "singular_values.npz"
        np.savez_compressed(npz, **values)  # type: ignore[arg-type]
        cfg = Path(tmp) / "config.json"
        cfg.write_text(json.dumps(config, indent=2, sort_keys=True))
        mlflow.log_artifact(str(npz))
        mlflow.log_artifact(str(cfg))


class CheckpointExcludedError(ValueError):
    """The published file is not a usable model (protocol, section 6): excluded, not retried."""


def non_finite_matrices(matrices: dict[str, np.ndarray]) -> list[str]:
    """Names of the matrices that hold a NaN or an infinite entry."""
    return [name for name, matrix in matrices.items() if not np.isfinite(matrix).all()]


def _excluded_reasons(client: mlflow.tracking.MlflowClient, collection: str) -> dict[str, str]:
    """``config_hash`` -> reason for the checkpoints a previous run excluded."""
    experiment = client.get_experiment_by_name(experiment_name(collection))
    if experiment is None:
        return {}
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FAILED'",
        max_results=5000,
    )
    return {
        r.data.params["config_hash"]: r.data.tags.get("failure_reason", "")
        for r in runs
        if "config_hash" in r.data.params and r.data.tags.get("exclusion")
    }


def process_checkpoint(
    spec: CheckpointSpec, checkpoint_dir: Path, experiment_id: str, keep_files: bool = True
) -> dict[str, float]:
    """Obtain one checkpoint, compute its singular values and log them as one MLflow run."""
    started = time.perf_counter()
    with mlflow.start_run(experiment_id=experiment_id, run_name=spec.id[:200]):
        mlflow.log_params(
            {
                "checkpoint_id": spec.id[:500],
                "collection": spec.collection,
                "arch": spec.arch,
                "format": spec.format,
                "location": spec.location[:500],
                "config_hash": config_hash(spec.run_config()),
                "seed": "none",
                **_environment_params(),
                **{f"factor_{k}": v for k, v in spec.factors.items()},
                **{f"recipe_{k}": v.value[:500] for k, v in spec.recipe.items()},
            }
        )
        try:
            path = obtain_file(spec, checkpoint_dir)
            downloaded = time.perf_counter()
            matrices = load_matrices(spec, path)
            broken = non_finite_matrices(matrices)
            if broken:
                # The run that produced the file diverged: there is no spectrum to compute.
                # The file is kept, with its hash, as the evidence for the exclusion.
                mlflow.set_tag("exclusion", "non_finite_weights")
                mlflow.log_params(
                    {"file_sha256": file_sha256(path), "file_bytes": str(path.stat().st_size)}
                )
                raise CheckpointExcludedError(
                    f"{len(broken)} of {len(matrices)} block matrices in the published file "
                    "hold non-finite entries"
                )
        except Exception as err:
            # Kept on the failed run so the report can list the exclusion with its reason.
            mlflow.set_tag("failure_reason", f"{type(err).__name__}: {err}"[:500])
            if isinstance(err, zipfile.BadZipFile | EOFError) and spec.format == "augreg_npz":
                # A damaged local copy, not a property of the checkpoint: fetch it again.
                (checkpoint_dir / "augreg" / f"{spec.id}.npz").unlink(missing_ok=True)
            raise
        mlflow.log_params(
            {"file_sha256": file_sha256(path), "file_bytes": str(path.stat().st_size)}
        )
        values = singular_values(matrices)
        computed = time.perf_counter()
        _log_singular_values(values, {**spec.model_dump(), "run_config": spec.run_config()})
        timing = {
            "download_time_s": downloaded - started,
            "svd_time_s": computed - downloaded,
            "wall_time_s": time.perf_counter() - started,
        }
        mlflow.log_metrics(
            {
                **timing,
                "pl_alpha_hill_mean": float(np.mean([hill_alpha_sv(s) for s in values.values()])),
                "stable_rank_mean": float(np.mean([stable_rank_sv(s) for s in values.values()])),
                "n_matrices": float(len(values)),
            }
        )
    if not keep_files and spec.format == "augreg_npz":
        path.unlink(missing_ok=True)
    return timing


def run_control(archs: tuple[str, ...], seeds: tuple[int, ...] = CONTROL_SEEDS) -> int:
    """Log the Gaussian reference spectra, one run per architecture. Returns runs made."""
    client = mlflow.tracking.MlflowClient()
    done = _finished_hashes(client, "control")
    experiment_id = _experiment_id("control")
    made = 0
    for arch in archs:
        config = {
            "id": f"gaussian_{arch}",
            "arch": arch,
            "seeds": list(seeds),
            "extraction_version": EXTRACTION_VERSION,
        }
        digest = config_hash(config)
        if digest in done:
            continue
        started = time.perf_counter()
        with mlflow.start_run(
            experiment_id=experiment_id, run_name=f"gaussian_{arch.replace('/', '_')}"
        ):
            mlflow.log_params(
                {
                    "checkpoint_id": config["id"],
                    "collection": "control",
                    "arch": arch,
                    "config_hash": digest,
                    "seed": ",".join(str(s) for s in seeds),
                    **_environment_params(),
                }
            )
            _log_singular_values(control_singular_values(arch, seeds), config)
            mlflow.log_metric("wall_time_s", time.perf_counter() - started)
        made += 1
    return made


def run_collection(
    specs: list[CheckpointSpec],
    collection: str,
    checkpoint_dir: Path,
    limit: int | None = None,
    keep_files: bool = True,
) -> dict[str, Any]:
    """Process the checkpoints of one collection that do not have a finished run yet."""
    client = mlflow.tracking.MlflowClient()
    done = _finished_hashes(client, collection)
    known = _excluded_reasons(client, collection)
    excluded = [(s.id, known[h]) for s in specs if (h := config_hash(s.run_config())) in known]
    todo = [s for s in specs if config_hash(s.run_config()) not in done | set(known)]
    skipped = len(specs) - len(todo) - len(excluded)
    if limit is not None:
        todo = todo[:limit]
    experiment_id = _experiment_id(collection)
    logger.info(f"{collection}: {len(specs)} listed, {skipped} finished, {len(todo)} to run")
    failures: list[tuple[str, str]] = []
    timings: list[dict[str, float]] = []
    for i, spec in enumerate(todo, start=1):
        try:
            timing = process_checkpoint(spec, checkpoint_dir, experiment_id, keep_files=keep_files)
        except CheckpointExcludedError as err:
            logger.warning(f"[{i}/{len(todo)}] {spec.id}: excluded, {err}")
            excluded.append((spec.id, f"{type(err).__name__}: {err}"))
            continue
        except Exception as err:  # one unreadable checkpoint must not stop the sweep
            # The failed run stays in MLflow with status FAILED; it is retried next time.
            logger.error(f"[{i}/{len(todo)}] {spec.id}: {type(err).__name__}: {err}")
            failures.append((spec.id, f"{type(err).__name__}: {err}"))
            continue
        timings.append(timing)
        logger.info(
            f"[{i}/{len(todo)}] {spec.id}: download {timing['download_time_s']:.0f}s, "
            f"SVD {timing['svd_time_s']:.1f}s"
        )
    return {
        "ran": len(timings),
        "skipped": skipped,
        "failures": failures,
        "excluded": excluded,
        "timings": timings,
    }


# =============================================================================
# CLI
# =============================================================================


def _parse_archs(archs: str) -> tuple[str, ...]:
    parsed = tuple(a.strip() for a in archs.split(",") if a.strip())
    unknown = [a for a in parsed if a not in ARCHITECTURES]
    if unknown:
        raise typer.BadParameter(
            f"unknown architecture {unknown}; choose from {list(ARCHITECTURES)}"
        )
    return parsed


def _augreg_index(checkpoint_dir: Path) -> Path:
    path = checkpoint_dir / "augreg" / "index.csv"
    if not path.exists():
        logger.info(f"fetching {AUGREG_INDEX_URL}")
        download(AUGREG_INDEX_URL, path)
    return path


def collect_specs(
    collection: str, archs: tuple[str, ...], checkpoint_dir: Path, second_tier: Path
) -> list[CheckpointSpec]:
    if collection == "augreg":
        return build_augreg_specs(_augreg_index(checkpoint_dir), archs)
    if collection == "second_tier":
        return [s for s in load_second_tier(second_tier) if s.arch in archs]
    raise ValueError(f"no checkpoint list for collection {collection!r}")


@app.command("inventory")
def inventory_command(
    archs: str = typer.Option("S/16,B/16", "--archs"),
    output: Path = typer.Option(
        Path("references/figures/large_vit/track_a/inventory.csv"), "--output", "-o"
    ),
    checkpoint_dir: Path = typer.Option(CHECKPOINT_DIR, "--checkpoint-dir"),
    second_tier: Path = typer.Option(SECOND_TIER_YAML, "--second-tier"),
) -> None:
    """Write the checkpoint inventory: every recipe value with its source."""
    selected = _parse_archs(archs)
    specs = collect_specs("augreg", selected, checkpoint_dir, second_tier)
    if second_tier.exists():
        specs += collect_specs("second_tier", selected, checkpoint_dir, second_tier)
    write_inventory(specs, output)
    counts = Counter((s.collection, s.arch) for s in specs)
    for (collection, arch), n in sorted(counts.items()):
        typer.echo(f"{collection:12s} {arch}: {n} checkpoints")
    typer.echo(f"inventory written to {output}")


@app.command("run")
def run_command(
    collection: str = typer.Option("augreg", "--set", help=f"One of {COLLECTIONS}"),
    archs: str = typer.Option("S/16,B/16", "--archs"),
    limit: int | None = typer.Option(None, "--limit", help="Process at most N checkpoints"),
    keep_files: bool = typer.Option(True, "--keep-files/--delete-files"),
    checkpoint_dir: Path = typer.Option(CHECKPOINT_DIR, "--checkpoint-dir"),
    second_tier: Path = typer.Option(SECOND_TIER_YAML, "--second-tier"),
    output_dir: Path = typer.Option(MLRUNS_DIR, "--output", "-o", help="MLflow store"),
) -> None:
    """Compute and log the singular values of one collection. Finished checkpoints are skipped."""
    if collection not in COLLECTIONS:
        raise typer.BadParameter(f"unknown set {collection!r}; choose from {COLLECTIONS}")
    selected = _parse_archs(archs)
    mlflow.set_tracking_uri(str(output_dir))
    if collection == "control":
        typer.echo(f"control: {run_control(selected)} run(s) logged")
        return
    specs = collect_specs(collection, selected, checkpoint_dir, second_tier)
    started = time.perf_counter()
    result = run_collection(specs, collection, checkpoint_dir, limit=limit, keep_files=keep_files)
    elapsed = time.perf_counter() - started
    typer.echo(
        f"{collection}: ran {result['ran']}, skipped {result['skipped']} finished, "
        f"{len(result['failures'])} failed, {len(result['excluded'])} excluded, "
        f"{elapsed / 60:.1f} min"
    )
    for checkpoint_id, reason in result["failures"]:
        typer.echo(f"  FAILED {checkpoint_id}: {reason}")
    for checkpoint_id, reason in result["excluded"]:
        typer.echo(f"  EXCLUDED {checkpoint_id}: {reason}")
    remaining = (
        len(specs)
        - result["skipped"]
        - result["ran"]
        - len(result["failures"])
        - len(result["excluded"])
    )
    if result["timings"] and remaining > 0:
        per = float(np.mean([t["wall_time_s"] for t in result["timings"]]))
        typer.echo(
            f"  {remaining} left; at {per:.0f}s per checkpoint about {remaining * per / 3600:.1f} h"
        )
    if result["failures"]:
        raise typer.Exit(code=1)


@app.command("verify")
def verify_command(
    archs: str = typer.Option("S/16,B/16", "--archs"),
    checkpoint_dir: Path = typer.Option(CHECKPOINT_DIR, "--checkpoint-dir"),
    second_tier: Path = typer.Option(SECOND_TIER_YAML, "--second-tier"),
) -> None:
    """Compare every local AugReg file with the remote object (size and MD5)."""
    specs = collect_specs("augreg", _parse_archs(archs), checkpoint_dir, second_tier)
    checked, bad = 0, []
    for spec in specs:
        path = checkpoint_dir / "augreg" / f"{spec.id}.npz"
        if not path.exists():
            continue
        reason = verify_file(spec.location, path)
        checked += 1
        if reason:
            bad.append((spec.id, reason))
            typer.echo(f"MISMATCH {spec.id}: {reason}")
    typer.echo(f"{checked} local files checked, {len(bad)} differ from the remote object")
    if bad:
        raise typer.Exit(code=1)


@app.command("report")
def report_command(
    output: Path = typer.Option(
        Path("references/figures/large_vit/track_a"), "--output", "-o", help="Output directory"
    ),
    archs: str = typer.Option("S/16,B/16", "--archs"),
    checkpoint_dir: Path = typer.Option(CHECKPOINT_DIR, "--checkpoint-dir"),
    second_tier: Path = typer.Option(SECOND_TIER_YAML, "--second-tier"),
    mlruns: Path = typer.Option(MLRUNS_DIR, "--mlruns", help="MLflow store to read"),
) -> None:
    """Rebuild every table and figure of Track A from the logged runs."""
    from vision_spectra.analysis.checkpoint_report import generate_report

    selected = _parse_archs(archs)
    mlflow.set_tracking_uri(str(mlruns))
    augreg = collect_specs("augreg", selected, checkpoint_dir, second_tier)
    tier = (
        collect_specs("second_tier", selected, checkpoint_dir, second_tier)
        if (second_tier.exists())
        else []
    )
    write_inventory([*augreg, *tier], output / "inventory.csv")
    status = generate_report(output, augreg, tier)
    typer.echo(
        f"AugReg {status['augreg_finished']}/{status['augreg_listed']}, second tier "
        f"{status['second_tier_finished']}/{status['second_tier_listed']}; "
        f"{len(status['tables'])} tables and {len(status['figures'])} figure files in {output}"
    )
    if not status["complete"]:
        typer.echo("PARTIAL, nothing in this report is a result yet:")
        for reason in status["incomplete_because"]:
            typer.echo(f"  - {reason}")


if __name__ == "__main__":
    app()
