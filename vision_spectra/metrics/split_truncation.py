"""Rank truncation per matrix family, with the fused attention matrix split (Track B, B5).

``tail_truncation.py`` truncates the fused ``attn.qkv`` matrix as one matrix in its
required-rank probe and repeats the SVD in every call. Here every block matrix is
decomposed once, the query, key and value rows of the fused matrix are separate matrices
(as in the extraction), and two profiles are read from the same decomposition:

- ``rank_profile``: accuracy when the matrices of one family, in every block, are replaced
  by their best approximation of rank ``r`` (Eckart-Young: the ``r`` largest singular values
  are kept). This removes the SMALLEST singular values. It measures how many directions the
  accuracy needs; it is not an ablation of the heavy tail.
- ``head_drop_profile``: accuracy when the ``n`` LARGEST singular values of the same
  matrices are set to zero. This is the ablation of the leading directions.

The low-rank matrices are the same as those of ``tail_truncation.truncate_weight_matrix``
(mode ``"bulk"``) and ``tail_truncation.drop_top_singular_values``; the tests hold them
together on fixed inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import svd

FAMILIES: tuple[str, ...] = ("query", "key", "value", "out", "fc1", "fc2")
ALL = "all"
RANK_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768)
HEAD_DROP_COUNTS: tuple[int, ...] = (1, 2, 4, 8)


@dataclass
class MatrixSVD:
    """One block matrix: where it lives in the model and its decomposition."""

    family: str
    block: int
    parameter: torch.nn.Parameter
    rows: slice
    u: np.ndarray
    s: np.ndarray
    vt: np.ndarray


def _targets(model: torch.nn.Module) -> Iterator[tuple[str, int, torch.nn.Parameter, slice]]:
    for index, block in enumerate(model.blocks):
        qkv = block.attn.qkv.weight
        width = qkv.shape[1]
        for i, family in enumerate(("query", "key", "value")):
            yield family, index, qkv, slice(i * width, (i + 1) * width)
        yield "out", index, block.attn.proj.weight, slice(None)
        yield "fc1", index, block.mlp.fc1.weight, slice(None)
        yield "fc2", index, block.mlp.fc2.weight, slice(None)


def decompose(model: torch.nn.Module) -> list[MatrixSVD]:
    """SVD of the six matrices of every block, in double precision, computed once."""
    out: list[MatrixSVD] = []
    for family, index, parameter, rows in _targets(model):
        weight = parameter.detach()[rows].to("cpu", torch.float64).numpy()
        u, s, vt = svd(weight, full_matrices=False)
        out.append(MatrixSVD(family, index, parameter, rows, u, s, vt))
    return out


def keep_top(matrix: MatrixSVD, rank: int) -> np.ndarray:
    """Best approximation of rank ``rank`` (at least 1, at most the full rank)."""
    k = int(max(1, min(rank, len(matrix.s))))
    return (matrix.u[:, :k] * matrix.s[:k]) @ matrix.vt[:k]


def drop_top(matrix: MatrixSVD, count: int) -> np.ndarray:
    """The matrix without its ``count`` largest singular values (at least one is kept)."""
    n = int(max(0, min(count, len(matrix.s) - 1)))
    return (matrix.u[:, n:] * matrix.s[n:]) @ matrix.vt[n:]


def _selected(matrices: list[MatrixSVD], family: str) -> list[MatrixSVD]:
    if family == ALL:
        return matrices
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    return [m for m in matrices if m.family == family]


@contextmanager
def replaced(
    matrices: list[MatrixSVD], family: str, transform: Callable[[MatrixSVD], np.ndarray]
) -> Iterator[None]:
    """Write ``transform(matrix)`` into the model for one family, restore on exit."""
    chosen = _selected(matrices, family)
    saved: dict[int, tuple[torch.nn.Parameter, torch.Tensor]] = {}
    try:
        with torch.no_grad():
            for matrix in chosen:
                parameter = matrix.parameter
                if id(parameter) not in saved:
                    saved[id(parameter)] = (parameter, parameter.detach().clone())
                new = torch.from_numpy(transform(matrix)).to(parameter.device, parameter.dtype)
                parameter[matrix.rows] = new
        yield
    finally:
        with torch.no_grad():
            for parameter, original in saved.values():
                parameter.copy_(original)


def rank_grid(width: int, grid: tuple[int, ...] = RANK_GRID) -> tuple[int, ...]:
    """Ranks tried for a model of this width; the full rank is always the last."""
    return tuple(sorted({r for r in grid if r < width} | {width}))


def rank_profile(
    matrices: list[MatrixSVD],
    evaluate: Callable[[], float],
    ranks: tuple[int, ...],
    families: tuple[str, ...] = (*FAMILIES, ALL),
) -> dict[str, dict[int, float]]:
    """``{family: {rank: accuracy}}`` with the family's matrices cut to ``rank``."""
    out: dict[str, dict[int, float]] = {}
    for family in families:
        out[family] = {}
        for rank in ranks:
            with replaced(matrices, family, lambda m, r=rank: keep_top(m, r)):
                out[family][rank] = float(evaluate())
    return out


def head_drop_profile(
    matrices: list[MatrixSVD],
    evaluate: Callable[[], float],
    counts: tuple[int, ...] = HEAD_DROP_COUNTS,
    families: tuple[str, ...] = (*FAMILIES, ALL),
) -> dict[str, dict[int, float]]:
    """``{family: {n: accuracy}}`` with the ``n`` largest singular values removed."""
    out: dict[str, dict[int, float]] = {}
    for family in families:
        out[family] = {}
        for count in counts:
            with replaced(matrices, family, lambda m, n=count: drop_top(m, n)):
                out[family][count] = float(evaluate())
    return out


def required_rank(profile: dict[int, float], reference: float, tolerance: float) -> int:
    """Smallest rank of the grid from which the accuracy stays within the tolerance.

    The answer is the smallest ``r`` such that every grid rank ``>= r`` has an accuracy of
    at least ``reference - tolerance`` (accuracies in per cent, tolerance in percentage
    points). A dip at a larger rank therefore moves the answer above the dip. If even the
    largest rank fails, that rank is returned: it is the matrix itself up to rounding.
    """
    ranks = sorted(profile)
    answer = ranks[-1]
    for rank in reversed(ranks):
        if profile[rank] >= reference - tolerance:
            answer = rank
        else:
            break
    return answer
