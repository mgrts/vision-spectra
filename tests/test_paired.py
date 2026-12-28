"""Tests for vision_spectra.metrics.paired (BCa interval, sign-flip test, Holm, ratio)."""

import numpy as np
import pytest

from vision_spectra.metrics import paired

# Fixed inputs and the values returned for them by skewed_sequences/stats.py of
# mgrts/skewed-sequences at commit bcafa703887ca86b8342f8e9ec889376307d6a74.
A = [
    0.30123,
    0.598746,
    0.025862,
    -0.590592,
    -0.154671,
    -0.691647,
    0.360144,
    1.640215,
    -0.192207,
    -0.320475,
]
B = [2.382404, 1.806494, 1.629187, 0.463916, 0.240437]
C = [
    -0.533723,
    0.235632,
    0.178376,
    0.006535,
    -1.15838,
    -0.169346,
    0.07575,
    0.156654,
    -0.665068,
    -0.138877,
    -0.38926,
    -0.304419,
    0.630449,
    -0.303767,
]
ORIGINAL = {
    "ci_a": (-0.21507568933051527, 0.6320355795983984),
    "ci_b": (0.5983442, 1.9659352),
    "ci_c_90": (-0.3766938315396887, 0.0048748548968587605),
    "p_a": 0.703125,
    "p_b": 0.0625,
    "p_c": 0.178955078125,
    "holm": [0.09, 0.04, np.nan, 0.5, 0.09],
}


class TestParityWithOriginal:
    def test_bootstrap_ci(self):
        assert paired.bootstrap_ci(A) == pytest.approx(ORIGINAL["ci_a"], rel=1e-12)
        assert paired.bootstrap_ci(B) == pytest.approx(ORIGINAL["ci_b"], rel=1e-12)
        got = paired.bootstrap_ci(C, confidence_level=0.90)
        assert got == pytest.approx(ORIGINAL["ci_c_90"], rel=1e-12)

    def test_signflip_p(self):
        assert paired.signflip_p(A) == ORIGINAL["p_a"]
        assert paired.signflip_p(B) == ORIGINAL["p_b"]
        assert paired.signflip_p(C) == ORIGINAL["p_c"]

    def test_holm(self):
        got = paired.holm([0.04, 0.01, np.nan, 0.5, 0.03])
        assert got == pytest.approx(ORIGINAL["holm"], nan_ok=True)


class TestBootstrapCI:
    def test_contains_mean_and_is_reproducible(self):
        x = np.linspace(0.1, 1.0, 10)
        low, high = paired.bootstrap_ci(x)
        assert low < x.mean() < high
        assert (low, high) == paired.bootstrap_ci(x)
        assert (low, high) != paired.bootstrap_ci(x, seed=1)

    def test_degenerate_inputs(self):
        assert np.isnan(paired.bootstrap_ci([1.0])).all()
        assert paired.bootstrap_ci([2.0, 2.0, 2.0]) == (2.0, 2.0)
        assert np.isnan(paired.bootstrap_ci([np.nan, 1.0])).all()


class TestSignFlipP:
    def test_hand_checked_examples(self):
        assert paired.signflip_p([1, 2, 3, 4]) == pytest.approx(2 / 16)
        assert paired.signflip_p([1, 1, 1, 1, 1]) == pytest.approx(2 / 32)
        assert paired.signflip_p([0, 1, 2]) == pytest.approx(0.5)
        assert paired.signflip_p([-1, 1, -1, 1]) == pytest.approx(1.0)

    def test_nan_for_degenerate(self):
        assert np.isnan(paired.signflip_p([0.0, 0.0, 0.0]))
        assert np.isnan(paired.signflip_p([1.0]))

    @pytest.mark.parametrize("n", [5, 9, 12, 15])
    def test_split_count_equals_enumeration(self, n):
        d = np.random.default_rng(n).normal(0.3, 1.0, size=n)
        enumerated = paired.signflip_p(d)
        split = paired.signflip_p(d, max_enum_n=1)
        assert split == enumerated

    def test_split_count_handles_ties_and_zeros(self):
        for d in ([1, 1, 1, 1, 1], [0, 1, 2], [-1, 1, -1, 1], [2, 2, -1, 0, 3, 3]):
            assert paired.signflip_p(d, max_enum_n=1) == paired.signflip_p(d)

    def test_floor_at_n28(self):
        assert paired.signflip_p(np.full(28, 0.3)) == pytest.approx(2 / 2**28)

    def test_scale_free_above_enumeration(self):
        d = np.random.default_rng(0).normal(0.2, 1.0, size=20)
        assert paired.signflip_p(d * 1e-12) == paired.signflip_p(d * 1e12)

    def test_monte_carlo_branch_is_close_to_exact(self):
        d = np.random.default_rng(3).normal(0.4, 1.0, size=20)
        exact = paired.signflip_p(d)
        mc = paired.signflip_p(d, max_enum_n=1, max_exact_n=1, n_mc=50_000)
        assert mc == pytest.approx(exact, abs=0.01)


class TestHolm:
    def test_step_down(self):
        assert paired.holm([0.002, 0.03, 0.2]) == pytest.approx([0.006, 0.06, 0.2])

    def test_all_nan(self):
        assert np.isnan(paired.holm([np.nan])).all()


class TestRatioBootstrap:
    def test_known_ratio(self):
        rng = np.random.default_rng(1)
        den = rng.normal(4.0, 0.2, size=28)
        num = rng.normal(1.0, 0.2, size=28)
        ratio, low, high = paired.ratio_bootstrap_ci(num, den)
        assert ratio == pytest.approx(abs(num.mean()) / abs(den.mean()))
        assert low < ratio < high < 0.5

    def test_sign_of_effects_is_ignored(self):
        num, den = np.array([1.0, 1.2, 0.8, 1.1]), np.array([4.0, 4.2, 3.9, 4.1])
        assert paired.ratio_bootstrap_ci(-num, den) == paired.ratio_bootstrap_ci(num, -den)

    def test_degenerate(self):
        assert np.isnan(paired.ratio_bootstrap_ci([1.0], [2.0])).all()
        assert np.isnan(paired.ratio_bootstrap_ci([1.0, 2.0], [1.0, -1.0])).all()
        assert np.isnan(paired.ratio_bootstrap_ci([1.0, 2.0], [1.0])).all()


def _exact_signflip_integers(d: list[int]) -> float:
    """Exact two-sided sign-flip p-value for integers, by counting sums (no floats)."""
    counts = {0: 1}
    for value in d:
        nxt: dict[int, int] = {}
        for total, c in counts.items():
            nxt[total + value] = nxt.get(total + value, 0) + c
            nxt[total - value] = nxt.get(total - value, 0) + c
        counts = nxt
    observed = abs(sum(d))
    extreme = sum(c for total, c in counts.items() if abs(total) >= observed)
    return extreme / 2 ** len(d)


class TestReviewCases:
    """Cases an independent review of this module found untested."""

    def test_zero_sum_gives_one_on_both_exact_paths(self):
        d = [-0.4, 0.2, -0.5, 0.2, 0.2, 0.3]  # sums to zero up to rounding
        assert paired.signflip_p(d) == 1.0
        assert paired.signflip_p(d, max_enum_n=1) == 1.0

    @pytest.mark.parametrize("n", [17, 24, 31])
    def test_split_count_against_integer_reference(self, n):
        d = np.random.default_rng(n).integers(-4, 7, size=n).tolist()  # many ties and zeros
        if sum(d) == 0 or not any(d):
            d[0] += 1
        assert paired.signflip_p(d) == _exact_signflip_integers(d)

    @pytest.mark.parametrize("n", [6, 11, 15])
    def test_enumeration_against_integer_reference(self, n):
        d = np.random.default_rng(100 + n).integers(-3, 5, size=n).tolist()
        if not any(d):
            d[0] = 1
        assert paired.signflip_p(d) == _exact_signflip_integers(d)

    def test_holm_is_capped_at_one(self):
        assert paired.holm([0.6, 0.7, 0.9]) == pytest.approx([1.0, 1.0, 1.0])

    def test_ratio_resamples_both_effects_together(self):
        den = np.random.default_rng(4).normal(2.0, 1.0, size=28)
        ratio, low, high = paired.ratio_bootstrap_ci(0.3 * den, den)
        # proportional effects: any joint resample has the same ratio
        assert (ratio, low, high) == pytest.approx((0.3, 0.3, 0.3))

    def test_ratio_keeps_resamples_with_a_zero_denominator(self):
        _, _, high = paired.ratio_bootstrap_ci([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, 1.0])
        assert high == np.inf

    def test_interval_kind_is_reported(self):
        assert paired.bootstrap_ci_with_method(A)[2] == "BCa"
        assert paired.bootstrap_ci_with_method([2.0, 2.0])[2] == "point"
        assert paired.bootstrap_ci_with_method([2.0])[2] == "none"
        assert paired.bootstrap_ci_with_method(A)[:2] == paired.bootstrap_ci(A)
