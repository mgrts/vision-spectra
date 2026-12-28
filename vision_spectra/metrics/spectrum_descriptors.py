"""Spectral descriptors computed from stored singular values.

``vision_spectra.metrics.spectral`` computes each descriptor from a weight matrix and runs
its own SVD. The checkpoint study stores the singular values once and derives every
descriptor, at every tail fraction, from them. The functions here repeat the definitions of
``spectral.py`` step for step on a vector of singular values, so that for any matrix ``W``

    descriptor_sv(svd(W)) == descriptor(W)

(``tests/test_checkpoint_spectra.py`` checks this). ``spectral.py`` itself is not changed.

The equality holds for float64 matrices and the default arguments, and for an explicit tail
count ``k`` between 2 and the number of positive eigenvalues. Outside that range
``hill_alpha_sv`` returns ``nan``, where ``spectral.power_law_alpha_hill`` silently uses a
different count (all eigenvalues for ``k > n``). The entropy agrees to the last bit only
without zero singular values (they add exact zeros to the sum in a different order).

Two different quantities, as everywhere in this repository:

* ``hill_alpha_sv`` is the Hill tail index of the eigenvalue density (``pl_alpha_hill``).
* ``rank_decay_slope_sv`` is the slope of ``log sigma_i`` against ``log i`` (``alpha_exponent``).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import entropy as scipy_entropy

DEFAULT_TAIL_FRACTION = 0.10
MIN_TAIL_COUNT = 5
MIN_EIGENVALUES = 8


def tail_count(n: int, fraction: float = DEFAULT_TAIL_FRACTION) -> int:
    """Number of largest eigenvalues the Hill estimator uses for ``n`` eigenvalues.

    ``max(5, int(fraction * n))``, capped at ``max(5, n - 1)``: the rule of
    ``spectral.power_law_alpha_hill`` at its default fraction of 10 %.
    """
    k = max(MIN_TAIL_COUNT, int(fraction * n))
    return min(k, max(MIN_TAIL_COUNT, n - 1))


def hill_alpha_sv(
    singular_values: np.ndarray,
    k: int | None = None,
    fraction: float = DEFAULT_TAIL_FRACTION,
) -> float:
    """Hill tail index ``1 + 1/H`` on the ``k`` largest squared singular values.

    ``k`` wins over ``fraction`` when given. ``nan`` with fewer than eight positive
    eigenvalues, with ``k`` outside ``[2, n]``, or when the Hill statistic is not positive.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    lambdas = s**2
    lambdas = lambdas[np.isfinite(lambdas) & (lambdas > 0)]
    n = lambdas.size
    if n < MIN_EIGENVALUES:
        return np.nan
    if k is None:
        k = tail_count(n, fraction)
    if k < 2 or k > n:
        return np.nan
    tail = np.sort(lambdas)[::-1][:k]
    xmin = tail[-1]
    if xmin <= 0 or np.any(tail <= 0):
        return np.nan
    hill = np.log(tail / xmin).mean()
    if hill <= 0 or not np.isfinite(hill):
        return np.nan
    return float(1.0 + 1.0 / hill)


def stable_rank_sv(singular_values: np.ndarray) -> float:
    """Stable rank ``sum(sigma_i^2) / sigma_1^2``."""
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[np.isfinite(s) & (s >= 0)]
    if s.size == 0:
        return np.nan
    s_max = s.max()
    if s_max <= 0 or not np.isfinite(s_max):
        return np.nan
    return float(np.sum(s**2)) / float(s_max**2)


def rank_decay_slope_sv(singular_values: np.ndarray) -> float:
    """Negative OLS slope of ``log sigma_i`` on ``log i`` over ranks 10 % to 60 %.

    This is ``alpha_exponent``, a rank-decay slope. It is not a tail index.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[np.isfinite(s) & (s > 0)]
    s = np.sort(s)[::-1]
    m = s.size
    if m < MIN_EIGENVALUES:
        return np.nan
    start = max(1, int(0.10 * m))
    end = min(max(start + 6, int(0.60 * m)), m)
    if end - start < 2:
        return np.nan
    ranks = np.arange(1, m + 1, dtype=np.float64)
    try:
        slope, _ = np.polyfit(np.log(ranks[start:end]), np.log(s[start:end]), 1)
    except Exception:
        return np.nan
    return float(-slope)


def spectral_entropy_sv(singular_values: np.ndarray, normalised: bool = False) -> float:
    """Shannon entropy of ``sigma_i^2 / sum(sigma^2)``; divided by ``log r`` if ``normalised``."""
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[np.isfinite(s) & (s >= 0)]
    if s.size == 0:
        return np.nan
    p = s**2
    total = p.sum()
    if total <= 0 or not np.isfinite(total):
        return np.nan
    value = float(scipy_entropy(p / total))
    if normalised:
        return value / float(np.log(s.size)) if s.size > 1 else np.nan
    return value
