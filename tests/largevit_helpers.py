"""Tiny data sets and cells shared by the tests of the Track B runner and report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vision_spectra.data import medmnist_large as large
from vision_spectra.experiments.run_spectral_analysis import ScenarioConfig

SIZE = 32


def write_dataset(root: Path, name: str, classes: int, channels: int, n_train: int = 48) -> None:
    rng = np.random.default_rng(len(name))
    folder = root / name
    folder.mkdir(parents=True)
    arrays = {}
    for split, n in (("train", n_train), ("val", 16), ("test", 12)):
        shape = (n, SIZE, SIZE, 3) if channels == 3 else (n, SIZE, SIZE)
        images = rng.integers(0, 256, size=shape, dtype=np.uint8)
        labels = (np.arange(n) % classes).reshape(-1, 1).astype(np.uint8)
        np.save(folder / f"{split}_images.npy", images)
        np.save(folder / f"{split}_labels.npy", labels)
        arrays[f"{split}_images"] = {"shape": list(shape), "dtype": "uint8"}
    manifest = {
        "manifest_version": large.MANIFEST_VERSION,
        "name": name,
        "source_md5": f"md5-of-{name}",
        "n_channels": channels,
        "n_classes": classes,
        "arrays": arrays,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))


def tiny_cell(dataset: str = "pathmnist", classes: int = 9, **overrides) -> ScenarioConfig:
    fields = {
        "scenario": f"tiny_{dataset}",
        "model_name": "vit_tiny_patch16_224",
        "embed_dim": 48,
        "depth": 2,
        "dataset_name": dataset,
        "num_samples": None,
        "num_classes": classes,
        "epochs": 0,
        "batch_size": 8,
        "learning_rate": 1e-3,
        "seeds": [42],
        "log_epochs": [],
        "description": "test cell",
        "train_subsample": 48,
        "save_checkpoint": True,
        "study_set": "largevit",
        "timm_model": "vit_tiny_patch16_224",
        "image_size": SIZE,
        "patch_size": 16,
        "total_steps": 6,
        "warmup_steps": 2,
        "log_steps": (0, 2, 6),
        "group": "test",
    }
    fields.update(overrides)
    return ScenarioConfig(**fields)
