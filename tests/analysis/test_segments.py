import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from abex.analysis.segments import segment_effects
from abex.stats.multiple_testing import benjamini_hochberg


def _units(seed: int, effects: dict[str, float], n: int = 2000) -> pd.DataFrame:
    """Per-unit rows: the treatment shifts the mean by `effects[segment]`."""
    rng = np.random.default_rng(seed)
    frames = []
    for name, effect in effects.items():
        for group, shift in (("control", 0.0), ("treatment", effect)):
            frames.append(
                pd.DataFrame(
                    {
                        "value": rng.normal(10 + shift, 2, n),
                        "group": group,
                        "segment": name,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_effect_inside_one_segment_only_and_segments_differ():
    data = _units(1, {"android": 0.0, "ios": 1.0})
    report = segment_effects(
        data,
        value="value",
        group="group",
        segment="segment",
        control="control",
        treatment="treatment",
    )
    by_name = {item.segment: item for item in report.segments}
    assert not by_name["android"].significant
    assert by_name["ios"].significant
    assert by_name["ios"].ci_low < 1.0 < by_name["ios"].ci_high
    assert report.heterogeneity_p < 0.001


def test_same_effect_everywhere_gives_no_heterogeneity():
    data = _units(2, {"a": 0.5, "b": 0.5, "c": 0.5})
    report = segment_effects(
        data,
        value="value",
        group="group",
        segment="segment",
        control="control",
        treatment="treatment",
    )
    assert all(item.significant for item in report.segments)
    assert report.heterogeneity_p > 0.01


def test_matches_scipy_welch_and_the_correction():
    data = _units(3, {"a": 0.0, "b": 0.2, "c": 0.4}, n=300)
    report = segment_effects(
        data,
        value="value",
        group="group",
        segment="segment",
        control="control",
        treatment="treatment",
    )
    expected = []
    for name in ("a", "b", "c"):
        inside = data[data.segment == name]
        expected.append(
            sps.ttest_ind(
                inside.loc[inside.group == "treatment", "value"],
                inside.loc[inside.group == "control", "value"],
                equal_var=False,
            ).pvalue
        )
    assert [item.p_value for item in report.segments] == pytest.approx(expected)
    adjusted = benjamini_hochberg(expected).adjusted_p_values
    assert [item.p_adjusted for item in report.segments] == pytest.approx(adjusted)


def test_proportions_use_the_z_test():
    rng = np.random.default_rng(4)
    data = pd.DataFrame(
        {
            "value": np.concatenate([rng.binomial(1, 0.10, 5000), rng.binomial(1, 0.13, 5000)]),
            "group": ["c"] * 5000 + ["t"] * 5000,
            "segment": "all",
        }
    )
    report = segment_effects(
        data,
        value="value",
        group="group",
        segment="segment",
        control="c",
        treatment="t",
        method="z_proportions",
    )
    item = report.segments[0]
    successes = [int(data.value[:5000].sum()), int(data.value[5000:].sum())]
    p_pool = sum(successes) / 10000
    se = (p_pool * (1 - p_pool) * (2 / 5000)) ** 0.5
    z = (successes[1] / 5000 - successes[0] / 5000) / se
    assert item.p_value == pytest.approx(2 * sps.norm.sf(abs(z)))
    assert np.isnan(report.heterogeneity_p)


def test_small_segments_are_skipped_and_missing_segments_dropped():
    data = _units(5, {"big": 0.0})
    tiny = pd.DataFrame(
        {
            "value": [1.0, 2.0, 3.0],
            "group": ["control", "treatment", "treatment"],
            "segment": "tiny",
        }
    )
    lost = pd.DataFrame(
        {"value": [1.0, 2.0], "group": ["control", "treatment"], "segment": [None, np.nan]}
    )
    report = segment_effects(
        pd.concat([data, tiny, lost], ignore_index=True),
        value="value",
        group="group",
        segment="segment",
        control="control",
        treatment="treatment",
    )
    assert [item.segment for item in report.segments] == ["big"]
    assert report.skipped == ["tiny"]
    assert report.dropped_rows == 2


def test_nothing_to_test():
    data = pd.DataFrame({"value": [1.0], "group": ["control"], "segment": ["a"]})
    report = segment_effects(
        data,
        value="value",
        group="group",
        segment="segment",
        control="control",
        treatment="treatment",
    )
    assert report.segments == [] and report.skipped == ["a"]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"value": "nope"}, ValueError),
        ({"method": "anova"}, ValueError),
        ({"correction": "holm"}, ValueError),
        ({"alpha": 1.5}, ValueError),
        ({"min_units": 1}, ValueError),
    ],
)
def test_rejects_bad_arguments(kwargs, error):
    base = {
        "value": "value",
        "group": "group",
        "segment": "segment",
        "control": "control",
        "treatment": "treatment",
    }
    with pytest.raises(error):
        segment_effects(_units(6, {"a": 0.0}, n=10), **{**base, **kwargs})


def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        segment_effects([1, 2], value="v", group="g", segment="s", control=0, treatment=1)
