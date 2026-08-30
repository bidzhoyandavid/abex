"""Confidence intervals for the treatment effect.

A CI plot is the honest counterpart to a p-value: it shows the size of the
effect and the uncertainty around it, and whether the interval crosses zero.
"""

from __future__ import annotations

from typing import Any

from abex.viz._common import apply_layout, require_plotly

NO_EFFECT_COLOR = "#94A3B8"
SIGNIFICANT_COLOR = "#10B981"
INCONCLUSIVE_COLOR = "#6366F1"
GROUP_LINE_COLOR = "#CBD5E1"
GROUP_BAND_COLOR = "rgba(148, 163, 184, 0.07)"
GROUP_TITLE_COLOR = "#475569"
GROUP_GAP = 1.0  # пустая строка между блоками — место под подпись группы
_UNSET = object()


def plot_confidence_interval(
    estimates: list[dict],
    title: str = "Эффект и 95% доверительный интервал",
) -> Any:
    """Horizontal CI plot, one row per metric.

    Parameters
    ----------
    estimates : list[dict]
        One entry per metric with keys `metric` (str), `estimate` (float),
        `ci_low` (float) and `ci_high` (float); optional `significant` (bool)
        colours the row. An optional `group` (str) splits the rows into named
        blocks — rows of one group are drawn together, separated from the next
        block by a rule and a caption, so two comparisons no longer interleave.
        Entries missing an estimate or either bound are
        skipped — a metric whose CI could not be computed has nothing to draw.
    title : str, default "Эффект и 95% доверительный интервал"
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure

    Raises
    ------
    TypeError
        If `estimates` is not a list of dicts, or `title` is not a str.
    ValueError
        If no entry has a complete estimate and interval.
    ImportError
        If plotly is not installed (`pip install 'abex[viz]'`).
    """
    go = require_plotly()
    if not isinstance(estimates, list):
        raise TypeError(f"estimates must be a list, got {type(estimates).__name__}")
    if not isinstance(title, str):
        raise TypeError(f"title must be a str, got {type(title).__name__}")

    rows = []
    for index, item in enumerate(estimates):
        if not isinstance(item, dict):
            raise TypeError(f"estimates[{index}] must be a dict, got {type(item).__name__}")
        estimate, low, high = item.get("estimate"), item.get("ci_low"), item.get("ci_high")
        if estimate is None or low is None or high is None:
            continue
        rows.append(item)

    if not rows:
        raise ValueError("no estimate has a complete confidence interval")

    # Порядок групп — по первому появлению: строки приходят в порядке спеки,
    # и подписи должны идти так же от прогона к прогону.
    order: list[str | None] = []
    for item in rows:
        group = item.get("group")
        if group not in order:
            order.append(group)
    rows.sort(key=lambda item: order.index(item.get("group")))
    grouped = len([group for group in order if group is not None]) > 1

    # Ось Y числовая, а не категориальная: одна и та же метрика встречается в
    # каждой группе, и категории с одинаковым именем plotly склеил бы в одну
    # строку. Первая строка сверху — блоки читаются сверху вниз.
    # Между блоками — пустая строка: в неё встаёт подпись группы, иначе она
    # легла бы поверх последней строки предыдущего блока.
    positions: list[float] = []
    cursor = 0.0
    previous: Any = _UNSET
    for item in rows:
        if previous is not _UNSET and item.get("group") != previous:
            cursor -= GROUP_GAP
        positions.append(cursor)
        cursor -= 1.0
        previous = item.get("group")
    top, bottom = max(positions), min(positions)
    # Подпись верхнего блока стоит над его первой строкой — ей нужно место.
    headroom = GROUP_GAP if grouped else 0.0

    figure = go.Figure()
    for position, item in zip(positions, rows):
        estimate = float(item["estimate"])
        low, high = float(item["ci_low"]), float(item["ci_high"])
        significant = item.get("significant")
        color = (
            SIGNIFICANT_COLOR
            if significant is True
            else NO_EFFECT_COLOR
            if significant is False
            else INCONCLUSIVE_COLOR
        )
        figure.add_trace(
            go.Scatter(
                x=[estimate],
                y=[position],
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [high - estimate],
                    "arrayminus": [estimate - low],
                    "color": color,
                },
                mode="markers",
                marker={"size": 10, "color": color},
                name=str(item.get("metric", "")),
                showlegend=False,
                hovertemplate=(
                    f"{item.get('metric', '')}"
                    f"{'<br>' + str(item['group']) if item.get('group') else ''}"
                    f"<br>эффект %{{x:.4g}}<br>CI [{low:.4g}; {high:.4g}]<extra></extra>"
                ),
            )
        )

    figure.update_yaxes(
        tickmode="array",
        tickvals=positions,
        ticktext=[str(item.get("metric", "")) for item in rows],
        range=[bottom - 0.5, top + 0.5 + headroom],
        showgrid=False,
    )

    if grouped:
        _draw_groups(figure, rows, positions)

    # Zero is the decision line: an interval crossing it means "no proven effect".
    figure.add_vline(x=0, line_dash="dash", line_color="#EF4444")
    figure.update_xaxes(tickformat=".1%")
    apply_layout(figure, title, x_title="Разница относительно контроля", y_title="")

    # Ширину под подписи метрик считает сам plotly: фиксированное поле либо
    # обрезает длинные имена, либо съедает половину узкого контейнера.
    figure.update_yaxes(automargin=True)
    return figure


def _draw_groups(figure: Any, rows: list[dict], positions: list[float]) -> None:
    """Полоса, черта и подпись на каждый блок сравнения.

    Одной подписи мало: строки идут вплотную, и без фона глаз всё равно читает
    их как один список. Полоса задаёт границу блока, черта — стык блоков.
    """
    blocks: list[tuple[str, float, float]] = []
    for position, item in zip(positions, rows):
        name = str(item.get("group") or "")
        if blocks and blocks[-1][0] == name:
            blocks[-1] = (name, blocks[-1][1], position)
        else:
            blocks.append((name, position, position))

    for index, (name, top, bottom) in enumerate(blocks):
        if index % 2 == 1:
            figure.add_shape(
                type="rect",
                xref="paper",
                x0=0,
                x1=1,
                yref="y",
                y0=bottom - 0.5,
                y1=top + 0.5,
                fillcolor=GROUP_BAND_COLOR,
                line_width=0,
                layer="below",
            )
        if index > 0:
            figure.add_shape(
                type="line",
                xref="paper",
                x0=0,
                x1=1,
                yref="y",
                y0=top + 0.5 + GROUP_GAP / 2,
                y1=top + 0.5 + GROUP_GAP / 2,
                line={"color": GROUP_LINE_COLOR, "width": 1},
            )
        figure.add_annotation(
            xref="paper",
            x=0,
            xanchor="left",
            yref="y",
            y=top + 0.5,
            yanchor="bottom",
            text=f"<b>{name}</b>",
            showarrow=False,
            font={"size": 12, "color": GROUP_TITLE_COLOR},
            align="left",
        )
