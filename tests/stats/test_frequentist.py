import numpy as np
import pandas as pd
import pytest

from abex.stats.frequentist import (
    anova_oneway,
    kruskal_wallis,
    mann_whitney,
    studentized_permutation_test,
    t_test,
    wilcoxon_signed_rank,
    z_test_proportions,
)


def test_t_test_catches_known_effect():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.normal(0, 1, 500))
    treatment = pd.Series(rng.normal(0.5, 1, 500))
    result = t_test(control, treatment)
    assert result.p_value < 0.05


def test_t_test_no_false_positive_on_null_effect():
    rng = np.random.default_rng(1)
    control = pd.Series(rng.normal(0, 1, 500))
    treatment = pd.Series(rng.normal(0, 1, 500))
    result = t_test(control, treatment)
    assert result.p_value > 0.05


def test_z_test_proportions_catches_known_effect():
    result = z_test_proportions(control_successes=100, control_n=1000, treatment_successes=160, treatment_n=1000)
    assert result.p_value < 0.05


def test_z_test_proportions_null_effect():
    result = z_test_proportions(control_successes=100, control_n=1000, treatment_successes=102, treatment_n=1000)
    assert result.p_value > 0.05


def test_mann_whitney_catches_known_effect():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.exponential(1.0, 500))
    treatment = pd.Series(rng.exponential(1.0, 500) + 1.0)
    result = mann_whitney(control, treatment)
    assert result.p_value < 0.05


def test_wilcoxon_paired_catches_known_effect():
    rng = np.random.default_rng(0)
    control = pd.Series(rng.normal(0, 1, 200))
    treatment = control + 0.8
    result = wilcoxon_signed_rank(control, treatment)
    assert result.p_value < 0.05


def test_kruskal_wallis_requires_three_groups():
    a = pd.Series([1, 2, 3])
    b = pd.Series([4, 5, 6])
    try:
        kruskal_wallis(a, b)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_anova_catches_known_effect_across_three_groups():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 200))
    b = pd.Series(rng.normal(0, 1, 200))
    c = pd.Series(rng.normal(1, 1, 200))
    result = anova_oneway(a, b, c)
    assert result.p_value < 0.05


def test_studentized_permutation_agrees_with_welch_on_clean_data():
    """Same statistic, and on normal data the same reference distribution —
    so the two p-values should not meaningfully differ."""
    rng = np.random.default_rng(0)
    control = pd.Series(rng.normal(0, 1, 400))
    treatment = pd.Series(rng.normal(0.3, 1, 400))
    permutation = studentized_permutation_test(control, treatment, n_permutations=4000, random_state=1)
    analytic = t_test(control, treatment)
    assert abs(permutation.p_value - analytic.p_value) < 0.02


def test_studentized_permutation_holds_its_level_where_welch_does_not():
    """The reason this method exists: a heavy tail split 1:9. Welch overfires,
    the permutation reference does not."""
    runs = 150
    welch_hits = permutation_hits = 0
    for i in range(runs):
        rng = np.random.default_rng(1000 + i)
        control = pd.Series(rng.lognormal(0, 2.2, 300))
        treatment = pd.Series(rng.lognormal(0, 2.2, 2700))
        welch_hits += t_test(control, treatment).p_value < 0.05
        permutation_hits += (
            studentized_permutation_test(
                control, treatment, n_permutations=400, random_state=i
            ).p_value
            < 0.05
        )
    assert welch_hits / runs > 0.07
    assert permutation_hits / runs < 0.07


def test_studentized_permutation_finds_a_real_effect():
    rng = np.random.default_rng(2)
    control = pd.Series(rng.lognormal(0, 1.0, 500))
    treatment = pd.Series(rng.lognormal(0.4, 1.0, 500))
    result = studentized_permutation_test(control, treatment, n_permutations=2000, random_state=1)
    assert result.p_value < 0.01
    assert result.statistic > 0


def test_studentized_permutation_p_value_is_never_zero():
    """No finite number of relabellings justifies a p-value of exactly 0."""
    rng = np.random.default_rng(3)
    control = pd.Series(rng.normal(0, 1, 200))
    treatment = pd.Series(rng.normal(10, 1, 200))
    result = studentized_permutation_test(control, treatment, n_permutations=200, random_state=1)
    assert result.p_value > 0


def test_studentized_permutation_is_deterministic():
    rng = np.random.default_rng(4)
    control = pd.Series(rng.lognormal(0, 1.5, 150))
    treatment = pd.Series(rng.lognormal(0, 1.5, 150))
    first = studentized_permutation_test(control, treatment, n_permutations=500, random_state=9)
    second = studentized_permutation_test(control, treatment, n_permutations=500, random_state=9)
    assert first.p_value == second.p_value


@pytest.mark.parametrize("bad", [dict(n_permutations=0), dict(n_permutations=1.5)])
def test_studentized_permutation_refuses_bad_arguments(bad):
    values = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises((TypeError, ValueError)):
        studentized_permutation_test(values, values, **bad)


def test_studentized_permutation_needs_two_observations():
    with pytest.raises(ValueError):
        studentized_permutation_test(pd.Series([1.0]), pd.Series([1.0, 2.0]))
