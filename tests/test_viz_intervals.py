"""Forest-плот: блоки сравнений.

Интересное здесь не в том, что plotly рисует точки, а в том, что две пары
сравнения не читаются как один список: одинаковые имена метрик не склеиваются
в одну строку, а блоки отделены чертой и подписаны.
"""

from __future__ import annotations

import pytest

from abex.viz import plot_confidence_interval


def estimate(metric: str, group: str | None = None) -> dict:
    item = {"metric": metric, "estimate": 0.01, "ci_low": -0.01, "ci_high": 0.03}
    if group is not None:
        item["group"] = group
    return item


def test_the_same_metric_in_two_groups_stays_two_rows():
    """На категориальной оси одноимённые метрики схлопнулись бы в одну строку."""
    figure = plot_confidence_interval(
        [estimate("revenue", "b vs control"), estimate("revenue", "c vs control")]
    )
    assert list(figure.layout.yaxis.ticktext) == ["revenue", "revenue"]
    assert len({trace.y[0] for trace in figure.data}) == 2


def test_rows_of_one_comparison_go_together():
    figure = plot_confidence_interval(
        [
            estimate("revenue", "b vs control"),
            estimate("revenue", "c vs control"),
            estimate("signups", "b vs control"),
        ]
    )
    assert list(figure.layout.yaxis.ticktext) == ["revenue", "signups", "revenue"]


def test_each_block_is_captioned():
    figure = plot_confidence_interval(
        [estimate("revenue", "b vs control"), estimate("revenue", "c vs control")]
    )
    captions = [note.text for note in figure.layout.annotations]
    assert captions == ["<b>b vs control</b>", "<b>c vs control</b>"]


def test_one_comparison_draws_no_block_furniture():
    """Подпись и черта на единственном блоке — шум: делить нечего."""
    figure = plot_confidence_interval([estimate("revenue", "b vs control")])
    assert figure.layout.annotations == ()
    # Единственная фигура — линия нуля.
    assert len(figure.layout.shapes) == 1


def test_ungrouped_estimates_still_work():
    figure = plot_confidence_interval([estimate("revenue"), estimate("signups")])
    assert list(figure.layout.yaxis.ticktext) == ["revenue", "signups"]
    assert figure.layout.annotations == ()


def test_nothing_to_draw_is_an_error_not_an_empty_plot():
    with pytest.raises(ValueError):
        plot_confidence_interval([{"metric": "revenue", "estimate": None}])
