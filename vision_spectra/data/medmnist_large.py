"""MedMNIST+ at 224 pixels as memory-mapped arrays, with a paired batch order (Track B).

The 224-pixel files of MedMNIST+ (Zenodo record 10519652, version 3.0) are compressed
``.npz`` archives of up to 12.6 GB whose training array does not fit in memory on a laptop.
``prepare`` checks the archive against the MD5 published in ``medmnist.INFO``, streams every
member to its own ``.npy`` file and writes a manifest; ``LargeMedMNIST`` then opens the
arrays with ``numpy.load(mmap_mode="r")``.

The batch order is a pure function of ``(seed, step)``: every cell of a replicate uses the
same positions in a training subset of one common size, so two data sets trained with the
same seed see the same sequence of positions, and a run that is resumed continues the
sequence it started.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

IMAGE_SIZE = 224
SPLITS: tuple[str, ...] = ("train", "val", "test")
ZENODO_RECORD = "10519652"
MANIFEST_VERSION = 1


class DataPreparationError(RuntimeError):
    """The source archive is missing, damaged or not the published file."""


def source_info(name: str) -> dict[str, Any]:
    """Address, MD5 and sizes of the 224-pixel archive, as published in ``medmnist.INFO``."""
    import medmnist

    info = medmnist.INFO[name]
    return {
        "name": name,
        "url": info[f"url_{IMAGE_SIZE}"],
        "md5": info[f"MD5_{IMAGE_SIZE}"],
        "n_channels": int(info["n_channels"]),
        "n_classes": len(info["label"]),
        "n_samples": {split: int(info["n_samples"][split]) for split in SPLITS},
        "license": info["license"],
        "task": info["task"],
    }


def file_md5(path: Path, chunk_size: int = 1 << 22) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


SEGMENT_BYTES = 16 * 1024 * 1024
DOWNLOAD_CONNECTIONS = 12


def _fetch_range(url: str, start: int, end: int, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
        if response.status != 206:
            raise OSError(f"status {response.status} for a range request")
        data = response.read()
    if len(data) != end - start + 1:
        raise OSError(f"{len(data)} bytes for a range of {end - start + 1}")
    return bytes(data)


def download_archive(
    url: str,
    dest: Path,
    connections: int = DOWNLOAD_CONNECTIONS,
    segment_bytes: int = SEGMENT_BYTES,
    timeout: float = 45.0,
    retries: int = 200,
) -> Path:
    """Download ``url`` to ``dest`` in ranges over several connections; resumable.

    Zenodo limits the rate of each connection, so one stream of a 12.6 GB file takes many
    hours. The file is written into ``dest.part`` segment by segment and the finished
    segments are listed in ``dest.part.json``; a later call fetches only the missing ones.
    The caller checks the MD5 of the result.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    state_path = dest.with_name(dest.name + ".part.json")
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head, timeout=timeout) as response:  # nosec B310
        total = int(response.headers["Content-Length"])

    done: set[int] = set()
    if part.exists() and state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("total") == total and state.get("segment_bytes") == segment_bytes:
            done = set(state["done"])
    if not done:
        with part.open("wb") as handle:
            handle.truncate(total)
    count = -(-total // segment_bytes)
    lock = threading.Lock()

    def fetch(index: int) -> None:
        start = index * segment_bytes
        end = min(total, start + segment_bytes) - 1
        last: Exception | None = None
        for attempt in range(retries):
            try:
                data = _fetch_range(url, start, end, timeout)
            except (OSError, http.client.HTTPException) as err:  # incl. a cut connection
                last = err
                time.sleep(min(30.0, 0.5 * (attempt + 1)))
                continue
            with lock:
                with part.open("r+b") as handle:
                    handle.seek(start)
                    handle.write(data)
                done.add(index)
                state_path.write_text(
                    json.dumps(
                        {"total": total, "segment_bytes": segment_bytes, "done": sorted(done)}
                    )
                )
                if len(done) % 32 == 0:
                    logger.info(f"{dest.name}: {len(done)} of {count} segments")
            return
        raise DataPreparationError(f"could not download bytes {start}-{end} of {url}: {last}")

    missing = [index for index in range(count) if index not in done]
    with ThreadPoolExecutor(max_workers=max(1, connections)) as pool:
        list(pool.map(fetch, missing))
    part.replace(dest)
    state_path.unlink(missing_ok=True)
    return dest


def _extract_member(archive: zipfile.ZipFile, member: str, dest: Path) -> dict[str, Any]:
    """Stream one ``.npy`` member of the archive to ``dest`` and return its shape and dtype."""
    tmp = dest.with_name(dest.name + ".tmp")
    with archive.open(member) as source, tmp.open("wb") as handle:
        shutil.copyfileobj(source, handle, length=1 << 24)
    tmp.replace(dest)
    array = np.load(dest, mmap_mode="r")
    return {"shape": list(array.shape), "dtype": str(array.dtype)}


def prepare(name: str, root: Path, download: bool = True) -> dict[str, Any]:
    """Make ``root/{name}/{split}_{images,labels}.npy`` and the manifest; return the manifest.

    Nothing is done when the manifest already names the published MD5 and every array file
    is present. The archive is kept: it is the object the MD5 refers to.
    """
    info = source_info(name)
    out_dir = root / name
    manifest_path = out_dir / "manifest.json"
    members = [f"{split}_{kind}" for split in SPLITS for kind in ("images", "labels")]
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("source_md5") == info["md5"]
            and manifest.get("manifest_version") == MANIFEST_VERSION
            and all((out_dir / f"{m}.npy").exists() for m in members)
        ):
            return manifest

    archive_path = root / f"{name}_{IMAGE_SIZE}.npz"
    if not archive_path.exists():
        if not download:
            raise DataPreparationError(f"{archive_path} is missing")
        logger.info(f"downloading {info['url']}")
        download_archive(info["url"], archive_path)
    md5 = file_md5(archive_path)
    if md5 != info["md5"]:
        raise DataPreparationError(
            f"{archive_path} has MD5 {md5}, the published value is {info['md5']}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for member in members:
            logger.info(f"{name}: extracting {member}")
            arrays[member] = _extract_member(archive, f"{member}.npy", out_dir / f"{member}.npy")
    for split in SPLITS:
        n = arrays[f"{split}_images"]["shape"][0]
        if n != info["n_samples"][split] or arrays[f"{split}_labels"]["shape"][0] != n:
            raise DataPreparationError(f"{name} {split}: {n} images, expected {info['n_samples']}")
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "source_url": info["url"],
        "source_md5": info["md5"],
        "zenodo_record": ZENODO_RECORD,
        "license": info["license"],
        "n_channels": info["n_channels"],
        "n_classes": info["n_classes"],
        "arrays": arrays,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


class _Labels(dict):  # type: ignore[type-arg]
    """Labels per split, read from disk when a split is first asked for."""

    def __init__(self, folder: Path) -> None:
        super().__init__()
        self.folder = folder

    def __missing__(self, split: str) -> np.ndarray:
        if split not in SPLITS:
            raise KeyError(split)
        values = np.asarray(np.load(self.folder / f"{split}_labels.npy"))
        self[split] = values.reshape(-1).astype(np.int64)
        return self[split]  # type: ignore[no-any-return]


@dataclass
class LargeMedMNIST:
    """Memory-mapped splits of one prepared data set."""

    name: str
    n_classes: int
    n_channels: int
    source_md5: str
    image_paths: dict[str, Path]
    images: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]

    @classmethod
    def open(cls, name: str, root: Path) -> LargeMedMNIST:
        manifest_path = root / name / "manifest.json"
        if not manifest_path.exists():
            raise DataPreparationError(
                f"{manifest_path} is missing; run `vision-spectra largevit prepare-data`"
            )
        manifest = json.loads(manifest_path.read_text())
        image_paths = {s: root / name / f"{s}_images.npy" for s in SPLITS}
        images = {s: np.load(path, mmap_mode="r") for s, path in image_paths.items()}
        labels = _Labels(root / name)
        return cls(
            name=name,
            n_classes=int(manifest["n_classes"]),
            n_channels=int(manifest["n_channels"]),
            source_md5=str(manifest["source_md5"]),
            image_paths=image_paths,
            images=images,
            labels=labels,
        )

    def size(self, split: str) -> int:
        return int(self.images[split].shape[0])


def train_subset(seed: int, n_total: int, n_keep: int) -> np.ndarray:
    """Indices of the training images a replicate uses, ``n_keep`` of ``n_total``.

    All of them, in file order, when ``n_keep == n_total``; otherwise a subset drawn without
    replacement from a generator that depends on the seed only.
    """
    if n_keep > n_total:
        raise ValueError(f"cannot keep {n_keep} of {n_total} training images")
    if n_keep == n_total:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.default_rng([int(seed), 0x5B5E7])
    return np.sort(rng.choice(n_total, size=n_keep, replace=False)).astype(np.int64)


def epoch_positions(seed: int, epoch: int, n: int) -> np.ndarray:
    """Permutation of ``range(n)`` for one pass, a function of ``(seed, epoch)`` only."""
    return np.random.default_rng([int(seed), 0xBA7C4, int(epoch)]).permutation(n)


def batch_positions(seed: int, step: int, n: int, batch_size: int) -> np.ndarray:
    """Positions (into the training subset) of the batch used by optimiser step ``step``.

    A pass has ``n // batch_size`` full batches; the remainder of each pass is not used.
    """
    per_epoch = n // batch_size
    if per_epoch < 1:
        raise ValueError(f"batch size {batch_size} exceeds the {n} training images")
    epoch, index = divmod(int(step), per_epoch)
    return epoch_positions(seed, epoch, n)[index * batch_size : (index + 1) * batch_size]


class _MappedImages:
    """Opens the image file in the process that reads it.

    A memory map is not sent to a worker process (pickling one copies the whole array), so
    the data sets below keep the path and open the file on first use.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._array: np.ndarray | None = None

    def array(self) -> np.ndarray:
        if self._array is None:
            self._array = np.load(self.path, mmap_mode="r")
        return self._array

    def __getstate__(self) -> dict[str, Any]:
        return {"path": self.path, "_array": None}


class TrainBatches(Dataset):
    """Item ``i`` is the whole batch of optimiser step ``first_step + i``, as ``uint8``.

    Used with ``DataLoader(batch_size=None)``, so workers read whole batches from the
    memory-mapped file. Images come back as ``(B, H, W, C)`` with ``C`` 1 or 3.
    """

    def __init__(
        self,
        data: LargeMedMNIST,
        seed: int,
        n_keep: int,
        batch_size: int,
        first_step: int,
        last_step: int,
    ) -> None:
        self.images = _MappedImages(data.image_paths["train"])
        self.labels = data.labels["train"]
        self.subset = train_subset(seed, data.size("train"), n_keep)
        self.seed = seed
        self.batch_size = batch_size
        self.first_step = first_step
        self.last_step = last_step

    def __len__(self) -> int:
        return max(0, self.last_step - self.first_step)

    def indices(self, step: int) -> np.ndarray:
        positions = batch_positions(self.seed, step, len(self.subset), self.batch_size)
        return self.subset[positions]

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        indices = self.indices(self.first_step + item)
        return _read(self.images.array(), self.labels, indices)


class EvalBatches(Dataset):
    """Consecutive batches of a split (or of the given indices), without augmentation."""

    def __init__(
        self,
        data: LargeMedMNIST,
        split: str,
        batch_size: int,
        indices: np.ndarray | None = None,
    ) -> None:
        self.images = _MappedImages(data.image_paths[split])
        self.labels = data.labels[split]
        self.order = np.arange(data.size(split)) if indices is None else np.asarray(indices)
        self.batch_size = batch_size

    def __len__(self) -> int:
        return -(-len(self.order) // self.batch_size)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= item < len(self):
            raise IndexError(item)
        chunk = self.order[item * self.batch_size : (item + 1) * self.batch_size]
        return _read(self.images.array(), self.labels, chunk)


def _read(
    images: np.ndarray, labels: np.ndarray, indices: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    order = np.argsort(indices, kind="stable")  # ascending file offsets for the reads
    batch = np.empty((len(indices), *images.shape[1:]), dtype=images.dtype)
    batch[order] = images[indices[order]]
    if batch.ndim == 3:
        batch = batch[..., None]
    return torch.from_numpy(batch), torch.from_numpy(labels[indices])


def eval_subset(n_total: int, n_keep: int, seed: int = 20270101) -> np.ndarray:
    """A fixed subset of a split for the truncation probe (all of it if it is small)."""
    if n_keep >= n_total:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=n_keep, replace=False)).astype(np.int64)
