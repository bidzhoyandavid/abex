"""The detector is checked against cases whose answer is known in advance.

Synthetic data is the point here rather than a shortcut: on a real dataset
nobody knows what the true false positive rate is, so it cannot say whether
the measurement is right.
"""

import time

import numpy as np
import pandas as pd
import pytest

from abex.validation.calibration import aa_welch_fpr, bootstrap_diff_shape


def normal(n: int, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(100, 15, n)), pd.Series(rng.normal(100, 15, n))


def heavy_tailed(n: int, sigma: float = 2.2, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """Revenue-shaped: most of the mass small, a thin tail carrying the total."""
    rng = np.random.default_rng(seed)
    return (
        pd.Series(rng.lognormal(0, sigma, n)),
        pd.Series(rng.lognormal(0, sigma, n)),
    )


def test_welch_is_calibrated_on_well_behaved_data():
    control, treatment = normal(1_000)
    result = aa_welch_fpr(control, treatment, n_permutations=1_000, random_state=1)
    assert result.ci_low < 0.05 < result.ci_high
    assert not result.subsampled


def test_an_unbalanced_heavy_tail_is_anti_conservative():
    """The point of the whole module: the nominal 5% is not what you get."""
    rng = np.random.default_rng(0)
    control = pd.Series(rng.lognormal(0, 2.2, 30))
    treatment = pd.Series(rng.lognormal(0, 2.2, 270))
    result = aa_welch_fpr(control, treatment, n_permutations=1_000, random_state=1)
    assert result.fpr > 0.10
    assert result.ci_low > 0.05


def test_the_same_skew_is_harmless_when_the_groups_are_balanced():
    """Skewness is not the verdict — the design is half of it. Identical
    distribution, split evenly instead of 1:9, and the test behaves."""
    control, treatment = heavy_tailed(150)
    result = aa_welch_fpr(control, treatment, n_permutations=1_000, random_state=1)
    assert result.fpr <= 0.05


def test_a_large_sample_narrows_the_gap_on_an_unbalanced_design():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.lognormal(0, 1.5, 2_000))
    treatment = pd.Series(rng.lognormal(0, 1.5, 18_000))
    result = aa_welch_fpr(control, treatment, n_permutations=500, random_state=1)
    assert result.fpr < 0.08


def test_split_stays_proportional_for_an_unbalanced_design():
    rng = np.random.default_rng(3)
    control = pd.Series(rng.normal(0, 1, 200))
    treatment = pd.Series(rng.normal(0, 1, 800))
    result = aa_welch_fpr(control, treatment, n_permutations=200, random_state=1)
    assert (result.n_control, result.n_treatment) == (200, 800)


def test_subsampling_is_reported():
    control, treatment = normal(3_000)
    result = aa_welch_fpr(control, treatment, n_permutations=50, cap=1_000, random_state=1)
    assert result.subsampled
    assert result.n_control + result.n_treatment == 1_000


def test_calibration_is_reproducible():
    control, treatment = heavy_tailed(200)
    first = aa_welch_fpr(control, treatment, n_permutations=300, random_state=7)
    second = aa_welch_fpr(control, treatment, n_permutations=300, random_state=7)
    assert first.fpr == second.fpr


def test_constant_data_never_rejects():
    flat = pd.Series(np.full(200, 5.0))
    result = aa_welch_fpr(flat, flat, n_permutations=100, random_state=1)
    assert result.fpr == 0.0


@pytest.mark.parametrize(
    "bad", [dict(alpha=0), dict(alpha=1), dict(n_permutations=0), dict(n_permutations=1.5)]
)
def test_bad_arguments_are_refused(bad):
    control, treatment = normal(50)
    with pytest.raises((TypeError, ValueError)):
        aa_welch_fpr(control, treatment, **bad)


def test_too_few_observations_is_refused():
    with pytest.raises(ValueError):
        aa_welch_fpr(pd.Series([1.0]), pd.Series([1.0, 2.0]))


def test_bootstrap_shape_is_symmetric_when_the_clt_has_worked():
    control, treatment = normal(1_000)
    shape = bootstrap_diff_shape(control, treatment, n_resamples=2_000, random_state=1)
    assert abs(shape.skewness) < 0.3


def test_bootstrap_shape_sees_the_skew_once_the_sample_holds_the_tail():
    control, treatment = heavy_tailed(20_000)
    shape = bootstrap_diff_shape(control, treatment, n_resamples=2_000, random_state=1)
    assert abs(shape.skewness) > 0.3


def test_bootstrap_shape_understates_the_skew_at_small_n():
    """Why this is a diagnostic and not a gate: a bootstrap can only redraw
    what the sample contains, and a small sample of a heavy tail has not met
    it yet — so the estimator looks better behaved than it is."""
    small = bootstrap_diff_shape(*heavy_tailed(60), n_resamples=2_000, random_state=1)
    large = bootstrap_diff_shape(*heavy_tailed(20_000), n_resamples=2_000, random_state=1)
    assert abs(small.skewness) < abs(large.skewness)


def test_calibration_on_a_large_sample_fits_the_budget():
    control, treatment = heavy_tailed(100_000)
    started = time.perf_counter()
    aa_welch_fpr(control, treatment, n_permutations=1_000, random_state=1)
    assert time.perf_counter() - started < 60
