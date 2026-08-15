import numpy as np
import pandas as pd
import pytest

from abex.stats.analytic_ci import proportions_ci, t_test_ci
from abex.stats.frequentist import t_test, z_test_proportions_from_series

ALPHA = 0.05


def _ci_excludes_zero(ci: tuple[float, float]) -> bool:
    low, high = ci
    return low > 0 or high < 0


@pytest.mark.parametrize("seed", range(20))
def test_t_test_ci_agrees_with_p_value(seed: int) -> None:
    rng = np.random.default_rng(seed)
    control = pd.Series(rng.normal(0, 1, 60))
    # Effect size chosen so decisions land near the boundary across seeds.
    treatment = pd.Series(rng.normal(0.35, 1, 60))

    result = t_test(control, treatment)
    ci = t_test_ci(control, treatment, alpha=ALPHA)

    assert (result.p_value < ALPHA) == _ci_excludes_zero(ci)


@pytest.mark.parametrize("seed", range(20))
def test_proportions_ci_agrees_with_p_value(seed: int) -> None:
    rng = np.random.default_rng(seed)
    control = pd.Series((rng.random(200) < 0.10).astype(int))
    treatment = pd.Series((rng.random(200) < 0.16).astype(int))

    result = z_test_proportions_from_series(control, treatment)
    ci = proportions_ci(control, treatment, alpha=ALPHA)

    assert (result.p_value < ALPHA) == _ci_excludes_zero(ci)


def test_t_test_ci_matches_scipy_reference() -> None:
    control = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    treatment = pd.Series([2.0, 3.0, 4.0, 5.0, 8.0])
    low, high = t_test_ci(control, treatment, alpha=0.05, equal_var=False)
    # Reference computed independently via scipy's own Welch-Satterthwaite df
    # (scipy.stats.ttest_ind's `df` output) and t.ppf, pinning the formula.
    assert low == pytest.approx(-1.5460991865191187, abs=1e-9)
    assert high == pytest.approx(4.346099186519119, abs=1e-9)
