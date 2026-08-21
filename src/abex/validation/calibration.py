"""Is the analytic test actually calibrated on this data?

A skewness threshold answers that by proxy. This module answers it directly:
shuffle the group labels on the real observations, where by construction there
is no effect, and count how often the test still calls one. At `alpha=0.05` a
trustworthy test fires about 5% of the time; 9% means it is lying about its
own error rate, and that is a measurement rather than a guess.

What it finds is not what a skewness rule predicts. On *balanced* groups Welch
survives severe skew — the two groups are skewed the same way and it cancels,
and the measured rate comes out at or below nominal. What breaks it is
imbalance: at the same lognormal skew, 150/150 gives an FPR of 1.7% while
30/270 gives 16%. No threshold on the metric's skewness distinguishes those
two, because the metric is identical; the difference is in the design.

`bootstrap_diff_shape` is a diagnostic, not a second gate. The bootstrap can
only redraw values the sample already contains, so at small n — where the
sample has not yet met the tail — it reports a symmetric distribution that the
estimator does not actually have. It is worth reading once the answer is known
(a skewed sampling distribution is why the fallback is BCa rather than a
percentile interval), and not worth deciding on.

Only Welch is calibrated here, and deliberately so. A generic `test_fn` would
have to run in a Python loop, and a thousand scipy calls over a hundred
thousand rows is minutes; the closed-form Welch statistic vectorises to
seconds. It is also the only method whose calibration is in question — a rank
test makes no normality claim, and proportions have their own exact fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from abex.stats import _permute

# Number of permutations. 1000 puts the standard error of a 5% FPR estimate at
# ~0.7pp, which is enough to tell 5% from 9% and not enough to tell 5% from 6%
# — matching what the decision downstream actually needs.
DEFAULT_PERMUTATIONS = 1_000
DEFAULT_RESAMPLES = 2_000

# Above this many observations the check runs on a random subsample. The cost
# is `n_permutations * n` either way, and past this point the wait is worse
# than the loss of precision. Recorded in the result: a subsampled check sees
# a smaller n than the analysis will, so it errs towards "not calibrated" —
# safe, because the fallback is a bootstrap rather than a wrong answer.
N_CAP = 200_000


@dataclass(frozen=True)
class AACalibration:
    """How often the test fires when there is nothing to find."""

    fpr: float
    ci_low: float
    ci_high: float
    alpha: float
    n_permutations: int
    n_control: int
    n_treatment: int
    subsampled: bool
    random_state: int


@dataclass(frozen=True)
class BootstrapShape:
    """Shape of the sampling distribution of the mean difference."""

    skewness: float
    excess_kurtosis: float
    n_resamples: int
    subsampled: bool
    random_state: int


def _clean(name: str, values: pd.Series) -> np.ndarray:
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(values).__name__}")
    arr = values.dropna().to_numpy(dtype=float)
    if len(arr) < 2:
        raise ValueError(f"{name} needs at least 2 non-null observations, got {len(arr)}")
    return arr


def _check_ints(**values: int) -> None:
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}")
        if value <= 0:
            raise ValueError(f"{name} must be positive")


def _cap(arr: np.ndarray, cap: int, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    if len(arr) <= cap:
        return arr, False
    return rng.choice(arr, size=cap, replace=False), True


def aa_welch_fpr(
    control: pd.Series,
    treatment: pd.Series,
    alpha: float = 0.05,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    random_state: int = 0,
    cap: int = N_CAP,
) -> AACalibration:
    """False positive rate of Welch's t-test on relabelled copies of this data.

    Parameters
    ----------
    control, treatment : pd.Series
        The two groups as they will be analysed. Nulls are dropped; the pooled
        values are then relabelled at random, so the split sizes are kept but
        the grouping carries no information.
    alpha : float, default 0.05
        The level the test claims to hold. Must be in `(0, 1)`.
    n_permutations : int, default 1000
        Relabellings to draw.
    random_state : int, default 0
        Seed, for reproducibility.
    cap : int, default 200_000
        Pooled observations above which the check runs on a subsample.

    Returns
    -------
    AACalibration
        Observed `fpr` with a Wilson interval, and the inputs it was measured
        under. An interval well above `alpha` means the analytic test is
        anti-conservative here.

    Raises
    ------
    TypeError, ValueError
        On wrong argument types, an `alpha` outside `(0, 1)`, a non-positive
        `n_permutations`, or a group with fewer than two non-null values.
    """
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise TypeError(f"alpha must be a number, got {type(alpha).__name__}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    _check_ints(n_permutations=n_permutations, cap=cap)

    control_arr = _clean("control", control)
    treatment_arr = _clean("treatment", treatment)

    rng = np.random.default_rng(random_state)
    pooled = np.concatenate([control_arr, treatment_arr])
    share = len(control_arr) / len(pooled)
    pooled, subsampled = _cap(pooled, cap, rng)

    total = len(pooled)
    # The split is kept proportional rather than at the original sizes: after
    # a subsample the original ones may not fit, and an unbalanced design
    # calibrates differently from a balanced one.
    n_c = int(round(share * total))
    n_c = min(max(n_c, 2), total - 2)

    statistic, degrees = _permute.permuted_welch(pooled, n_c, n_permutations, rng)
    p_values = 2 * sps.t.sf(np.abs(statistic), degrees)
    rejections = int((p_values < alpha).sum())
    fpr = rejections / n_permutations
    low, high = _wilson(rejections, n_permutations)
    return AACalibration(
        fpr=float(fpr),
        ci_low=float(low),
        ci_high=float(high),
        alpha=float(alpha),
        n_permutations=n_permutations,
        n_control=n_c,
        n_treatment=total - n_c,
        subsampled=subsampled,
        random_state=random_state,
    )


def _wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval — the normal one collapses to zero width at 0 successes,
    which is precisely where a calibration check needs an interval."""
    if trials == 0:
        return 0.0, 1.0
    phat = successes / trials
    denom = 1 + z**2 / trials
    centre = (phat + z**2 / (2 * trials)) / denom
    half = z * np.sqrt(phat * (1 - phat) / trials + z**2 / (4 * trials**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_diff_shape(
    control: pd.Series,
    treatment: pd.Series,
    n_resamples: int = DEFAULT_RESAMPLES,
    random_state: int = 0,
    cap: int = N_CAP,
) -> BootstrapShape:
    """Skewness and excess kurtosis of the bootstrapped mean difference.

    Parameters
    ----------
    control, treatment : pd.Series
        The two groups. Nulls are dropped; each group is resampled with
        replacement at its own size.
    n_resamples : int, default 2000
        Bootstrap resamples to draw.
    random_state : int, default 0
        Seed, for reproducibility.
    cap : int, default 200_000
        Per-group observations above which the check runs on a subsample.

    Returns
    -------
    BootstrapShape
        Shape of the resampled differences. Near zero on both counts means the
        CLT has done its work and a normal-theory interval is honest, however
        skewed the raw values are.

    Raises
    ------
    TypeError, ValueError
        On wrong argument types, a non-positive `n_resamples`, or a group with
        fewer than two non-null values.
    """
    _check_ints(n_resamples=n_resamples, cap=cap)
    control_arr = _clean("control", control)
    treatment_arr = _clean("treatment", treatment)

    rng = np.random.default_rng(random_state)
    control_arr, c_cut = _cap(control_arr, cap, rng)
    treatment_arr, t_cut = _cap(treatment_arr, cap, rng)
    n_c, n_t = len(control_arr), len(treatment_arr)

    diffs = np.empty(n_resamples)
    filled = 0
    for size in _permute.chunk_sizes(n_resamples, n_c + n_t):
        c = control_arr[rng.integers(0, n_c, (size, n_c))].mean(axis=1)
        t = treatment_arr[rng.integers(0, n_t, (size, n_t))].mean(axis=1)
        diffs[filled : filled + size] = t - c
        filled += size

    return BootstrapShape(
        skewness=float(sps.skew(diffs)),
        excess_kurtosis=float(sps.kurtosis(diffs)),
        n_resamples=n_resamples,
        subsampled=bool(c_cut or t_cut),
        random_state=random_state,
    )
