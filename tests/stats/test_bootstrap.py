import numpy as np
import pandas as pd

from abex.stats.bootstrap import bootstrap_bca_ci, bootstrap_ci, permutation_test


def test_bootstrap_ci_excludes_zero_for_known_effect():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.normal(0, 1, 300))
    treatment = pd.Series(rng.normal(0.5, 1, 300))
    result = bootstrap_ci(control, treatment, n_resamples=2000, random_state=42)
    assert result.ci_low > 0


def test_bootstrap_ci_includes_zero_for_null_effect():
    rng = np.random.default_rng(1)
    control = pd.Series(rng.normal(0, 1, 300))
    treatment = pd.Series(rng.normal(0, 1, 300))
    result = bootstrap_ci(control, treatment, n_resamples=2000, random_state=42)
    assert result.ci_low < 0 < result.ci_high


def test_bootstrap_ci_deterministic_with_fixed_seed():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.normal(0, 1, 100))
    treatment = pd.Series(rng.normal(0.3, 1, 100))
    r1 = bootstrap_ci(control, treatment, n_resamples=500, random_state=7)
    r2 = bootstrap_ci(control, treatment, n_resamples=500, random_state=7)
    assert r1.ci_low == r2.ci_low
    assert r1.ci_high == r2.ci_high


def test_permutation_test_catches_known_effect():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.normal(0, 1, 300))
    treatment = pd.Series(rng.normal(0.5, 1, 300))
    result = permutation_test(control, treatment, n_permutations=2000, random_state=42)
    assert result.p_value < 0.05


def test_permutation_test_no_false_positive_on_null_effect():
    rng = np.random.default_rng(1)
    control = pd.Series(rng.normal(0, 1, 300))
    treatment = pd.Series(rng.normal(0, 1, 300))
    result = permutation_test(control, treatment, n_permutations=2000, random_state=42)
    assert result.p_value > 0.05


def test_bca_ci_excludes_zero_for_known_effect():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.normal(0, 1, 300))
    treatment = pd.Series(rng.normal(0.5, 1, 300))
    result = bootstrap_bca_ci(control, treatment, n_resamples=2000, random_state=42)
    assert result.ci_low > 0


def test_bca_ci_includes_zero_for_null_effect():
    rng = np.random.default_rng(1)
    control = pd.Series(rng.normal(0, 1, 300))
    treatment = pd.Series(rng.normal(0, 1, 300))
    result = bootstrap_bca_ci(control, treatment, n_resamples=2000, random_state=42)
    assert result.ci_low < 0 < result.ci_high


def test_bca_matches_percentile_on_symmetric_data():
    """No bias and no skew to correct: the two intervals should agree."""
    rng = np.random.default_rng(2)
    control = pd.Series(rng.normal(0, 1, 500))
    treatment = pd.Series(rng.normal(0, 1, 500))
    bca = bootstrap_bca_ci(control, treatment, n_resamples=4000, random_state=5)
    plain = bootstrap_ci(control, treatment, n_resamples=4000, random_state=5)
    width = plain.ci_high - plain.ci_low
    assert abs(bca.ci_low - plain.ci_low) < 0.1 * width
    assert abs(bca.ci_high - plain.ci_high) < 0.1 * width


def test_bca_shifts_the_interval_on_a_skewed_sample():
    """A heavy right tail pushes the bootstrap distribution off centre, and
    the interval has to move with it — that is the whole reason for BCa."""
    rng = np.random.default_rng(3)
    control = pd.Series(rng.lognormal(0, 2.0, 200))
    treatment = pd.Series(rng.lognormal(0, 2.0, 200))
    bca = bootstrap_bca_ci(control, treatment, n_resamples=4000, random_state=5)
    plain = bootstrap_ci(control, treatment, n_resamples=4000, random_state=5)
    assert (bca.ci_low, bca.ci_high) != (plain.ci_low, plain.ci_high)


def test_bca_ci_is_deterministic_with_fixed_seed():
    rng = np.random.default_rng(4)
    control = pd.Series(rng.lognormal(0, 1.5, 200))
    treatment = pd.Series(rng.lognormal(0, 1.5, 200))
    first = bootstrap_bca_ci(control, treatment, n_resamples=1000, random_state=7)
    second = bootstrap_bca_ci(control, treatment, n_resamples=1000, random_state=7)
    assert (first.ci_low, first.ci_high) == (second.ci_low, second.ci_high)


def test_bca_falls_back_on_a_constant_sample():
    flat = pd.Series(np.full(100, 3.0))
    result = bootstrap_bca_ci(flat, flat, n_resamples=500, random_state=1)
    assert result.ci_low == result.ci_high == 0.0
