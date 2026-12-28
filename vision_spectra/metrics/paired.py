"""Distribution-free statistics for paired replicates.

``bootstrap_ci``, ``signflip_p`` and ``holm`` are ported from ``skewed_sequences/stats.py``
of https://github.com/mgrts/skewed-sequences at commit
``bcafa703887ca86b8342f8e9ec889376307d6a74``. Their results are unchanged for the inputs the
original handles exactly (``tests/test_paired.py`` checks them against values produced by the
original file). One thing differs: above ``MAX_ENUM_N`` paired differences the original falls
back to Monte Carlo, while ``signflip_p`` here stays exact up to ``MAX_EXACT_N`` by counting
sign patterns with a meet-in-the-middle split, and only then uses Monte Carlo.

``ratio_bootstrap_ci`` is new: a percentile interval for the ratio of two mean paired effects
measured on the same replicates.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import bootstrap as _bootstrap

N_BOOT = 10_000
BOOT_SEED = 20261016
# Enumerate every sign pattern up to this n (2**16 patterns), as the original does.
MAX_ENUM_N = 16
# Exact by meet-in-the-middle up to this n (two halves of at most 2**20 sums each).
MAX_EXACT_N = 40
N_MONTE_CARLO = 100_000
# Relative tolerance of the ">=" comparison, so the identity pattern always counts.
_REL_TOL = 1e-9


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float).ravel()
    return x[np.isfinite(x)]


def bootstrap_ci(
    x, n_boot: int = N_BOOT, seed: int = BOOT_SEED, confidence_level: float = 0.95
) -> tuple[float, float]:
    """BCa bootstrap interval ``(low, high)`` of the mean of ``x``.

    Returns ``(nan, nan)`` for fewer than two values and ``(mean, mean)`` when every value
    is the same (the interval is then a point and the BCa acceleration is undefined). The
    resampling uses a fixed seed so the reported numbers are reproducible.
    """
    low, high, _ = bootstrap_ci_with_method(x, n_boot, seed, confidence_level)
    return low, high


def bootstrap_ci_with_method(
    x, n_boot: int = N_BOOT, seed: int = BOOT_SEED, confidence_level: float = 0.95
) -> tuple[float, float, str]:
    """``bootstrap_ci`` plus the kind of interval returned.

    The kind is ``"BCa"``, ``"percentile"`` (BCa was undefined for the sample), ``"point"``
    (all values equal) or ``"none"`` (fewer than two values).
    """
    x = _clean(x)
    if x.size < 2:
        return np.nan, np.nan, "none"
    if np.ptp(x) == 0:
        m = float(x.mean())
        return m, m, "point"
    method = "BCa"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _bootstrap(
            (x,),
            np.mean,
            axis=-1,
            vectorized=True,
            confidence_level=confidence_level,
            n_resamples=n_boot,
            method="BCa",
            rng=np.random.default_rng(seed),
        )
        low, high = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if not (np.isfinite(low) and np.isfinite(high)):  # BCa undefined: percentile
            method = "percentile"
            res = _bootstrap(
                (x,),
                np.mean,
                axis=-1,
                vectorized=True,
                confidence_level=confidence_level,
                n_resamples=n_boot,
                method="percentile",
                rng=np.random.default_rng(seed),
            )
            low, high = float(res.confidence_interval.low), float(res.confidence_interval.high)
    return low, high, method


def _signed_sums(d: np.ndarray) -> np.ndarray:
    """All ``2**len(d)`` values of ``sum(s_i * d_i)`` over sign vectors ``s``."""
    sums = np.zeros(1)
    for value in d:
        sums = np.concatenate((sums + value, sums - value))
    return sums


def _signflip_exact_split(d: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value by a meet-in-the-middle count.

    The signed sums of the two halves of ``d`` are enumerated separately; for each sum of
    the first half the sorted sums of the second half give, by bisection, the number of
    patterns whose total stays strictly inside ``(-t, t)``. Everything else is at least as
    extreme as the observed sum.
    """
    n = d.size
    threshold = abs(d.sum()) - _REL_TOL * np.abs(d).sum()
    first = _signed_sums(d[: n // 2])
    second = np.sort(_signed_sums(d[n // 2 :]))
    upper = np.searchsorted(second, threshold - first, side="left")
    lower = np.searchsorted(second, -threshold - first, side="right")
    inside = int(np.clip(upper - lower, 0, None).sum())
    total = 2**n
    return float((total - inside) / total)


def signflip_p(
    diff,
    max_enum_n: int = MAX_ENUM_N,
    max_exact_n: int = MAX_EXACT_N,
    n_mc: int = N_MONTE_CARLO,
    seed: int = BOOT_SEED,
) -> float:
    """Two-sided sign-flip permutation p-value for a zero mean of the paired differences.

    Exact for ``n <= max_exact_n``: full enumeration of the ``2**n`` sign patterns up to
    ``max_enum_n`` (the original code path), a meet-in-the-middle count above it. Monte Carlo
    with a fixed seed beyond ``max_exact_n``. ``nan`` for fewer than two differences or when
    they are all zero. The smallest attainable value is ``2 / 2**n``.

    One difference from the original: a pattern counts as at least as extreme as the observed
    one within ``1e-9 * sum(|d|)``, not within ``1e-9`` of the observed sum. The two agree
    unless the observed sum is zero or of the size of rounding error, where the relative
    form loses patterns that tie with the observed one (the true p-value is then 1).
    """
    d = _clean(diff)
    n = d.size
    if n < 2 or np.all(d == 0):
        return np.nan
    if max_enum_n < n <= max_exact_n:
        return _signflip_exact_split(d)
    threshold = abs(d.sum()) - _REL_TOL * np.abs(d).sum()
    if n <= max_enum_n:
        patterns = np.arange(2**n, dtype=np.int64)[:, None] >> np.arange(n, dtype=np.int64)
        signs = (patterns & 1) * 2 - 1  # (2**n, n) of +-1, every pattern once
    else:
        signs = np.random.default_rng(seed).choice((-1, 1), size=(n_mc, n))
    # ">=" with a tolerance so the identity pattern always counts: the matrix product
    # reproduces the observed sum only up to rounding, at any scale of ``d``.
    extreme = np.abs(signs @ d) >= threshold
    if n > max_enum_n:  # Monte Carlo: the observed pattern counts, so the value is never 0
        return float((extreme.sum() + 1) / (extreme.size + 1))
    return float(np.mean(extreme))


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input; NaN stays NaN).

    The family size is the number of finite p-values. Adjusted values are monotone in the
    raw ones and capped at 1.
    """
    p = np.asarray(pvals, dtype=float).ravel()
    out = np.full(p.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    m = finite.size
    if m == 0:
        return out
    order = finite[np.argsort(p[finite], kind="stable")]
    adjusted = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out[order] = np.maximum.accumulate(adjusted)
    return out


def ratio_bootstrap_ci(
    numerator,
    denominator,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    confidence_level: float = 0.95,
) -> tuple[float, float, float]:
    """``|mean(numerator)| / |mean(denominator)|`` with a percentile bootstrap interval.

    The two arguments are paired effects on the same replicates; a resample draws
    replicates, so both effects of a replicate stay together. Returns
    ``(ratio, low, high)``; ``nan`` when the inputs differ in length, hold fewer than two
    replicates, or the denominator mean is zero. A resample whose denominator mean is zero
    counts as an infinite ratio, and the ends are order statistics (no interpolation), the
    lower one rounded down and the upper one up.
    """
    num = np.asarray(numerator, dtype=float).ravel()
    den = np.asarray(denominator, dtype=float).ravel()
    if num.size != den.size:
        return np.nan, np.nan, np.nan
    keep = np.isfinite(num) & np.isfinite(den)
    num, den = num[keep], den[keep]
    n = num.size
    if n < 2 or den.mean() == 0:
        return np.nan, np.nan, np.nan
    ratio = abs(num.mean()) / abs(den.mean())
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    den_means = np.abs(den[idx].mean(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.abs(num[idx].mean(axis=1)) / den_means
    ratios = np.where(np.isnan(ratios), np.inf, ratios)
    tail = (1 - confidence_level) / 2
    low = np.quantile(ratios, tail, method="lower")
    high = np.quantile(ratios, 1 - tail, method="higher")
    return float(ratio), float(low), float(high)
