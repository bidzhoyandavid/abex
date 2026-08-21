import numpy as np
import pandas as pd
import pytest

from abex.stats.frequentist import mann_whitney
from abex.stats.rank_ci import hodges_lehmann_shift


def test_shift_recovers_a_known_offset():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.normal(0, 1, 400))
    treatment = pd.Series(rng.normal(2, 1, 400))
    result = hodges_lehmann_shift(control, treatment)
    assert abs(result.shift - 2) < 0.2


def test_the_interval_agrees_with_the_test_when_it_rejects():
    """Смысл интервала именно в этом: он накрывает ноль тогда и только тогда,
    когда тест не отвергает гипотезу."""
    rng = np.random.default_rng(1)
    control = pd.Series(rng.lognormal(0, 1, 300))
    treatment = pd.Series(rng.lognormal(0.5, 1, 300))
    assert mann_whitney(control, treatment).p_value < 0.05
    result = hodges_lehmann_shift(control, treatment)
    assert result.ci_low > 0


def test_the_interval_agrees_with_the_test_when_it_does_not():
    rng = np.random.default_rng(2)
    control = pd.Series(rng.lognormal(0, 1, 300))
    treatment = pd.Series(rng.lognormal(0, 1, 300))
    assert mann_whitney(control, treatment).p_value > 0.05
    result = hodges_lehmann_shift(control, treatment)
    assert result.ci_low < 0 < result.ci_high


def test_a_mean_interval_would_have_disagreed():
    """Тот случай, ради которого всё: скошенная метрика, ранговый тест уверенно
    значим, а интервал разницы средних накрывает ноль."""
    rng = np.random.default_rng(5)
    control = pd.Series(rng.lognormal(0, 2.5, 400))
    treatment = pd.Series(rng.lognormal(0.5, 2.5, 400))
    assert mann_whitney(control, treatment).p_value < 0.01

    from abex.stats.analytic_ci import t_test_ci

    mean_low, mean_high = t_test_ci(control, treatment)
    assert mean_low < 0 < mean_high

    shift = hodges_lehmann_shift(control, treatment)
    assert shift.ci_low > 0


def test_tiny_groups_get_no_interval():
    values = pd.Series([1.0, 2.0, 3.0])
    result = hodges_lehmann_shift(values, values)
    assert result.ci_low is None and result.ci_high is None
    assert result.shift == 0.0


def test_large_inputs_switch_to_sampled_pairs():
    rng = np.random.default_rng(3)
    control = pd.Series(rng.normal(0, 1, 6_000))
    treatment = pd.Series(rng.normal(0.5, 1, 6_000))
    result = hodges_lehmann_shift(control, treatment, random_state=1)
    assert result.sampled
    assert abs(result.shift - 0.5) < 0.1


def test_sampling_is_reproducible():
    rng = np.random.default_rng(4)
    control = pd.Series(rng.normal(0, 1, 6_000))
    treatment = pd.Series(rng.normal(0.5, 1, 6_000))
    first = hodges_lehmann_shift(control, treatment, random_state=9)
    second = hodges_lehmann_shift(control, treatment, random_state=9)
    assert (first.shift, first.ci_low) == (second.shift, second.ci_low)


@pytest.mark.parametrize("bad_alpha", [0, 1, "0.05"])
def test_bad_alpha_is_refused(bad_alpha):
    values = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises((TypeError, ValueError)):
        hodges_lehmann_shift(values, values, alpha=bad_alpha)


def test_empty_group_is_refused():
    with pytest.raises(ValueError):
        hodges_lehmann_shift(pd.Series([], dtype=float), pd.Series([1.0]))
