"""The tolerance report's interactive plots (stage 6 of the report redesign): the yield curve as
a chart (``charts.py``: read-out on hover, click to keep it), and the ranked errors as bars that
link to the holder table (``assets/tolerance.js``). Every value comes from the tolerance result,
as for the matplotlib figures of ``tolerance_figures`` (which remain for scripts)."""

from __future__ import annotations

import html

import numpy as np

from raycrafter import palette
from raycrafter.core.tolerance_analyses import ToleranceResult
from raycrafter.report.charts import DASH_DOT, DASHED, DOTTED, SOLID, Chart, Reference, Series
from raycrafter.report.tolerance_figures import (
    COMPENSATED,
    DESIGN,
    DIFFRACTION_LIMITED_STREHL,
    FINE_ALIGNMENT,
    RANKED_ROWS,
    REFOCUS_ONLY,
    short_name,
)


def yield_chart(result: ToleranceResult) -> Chart | None:
    """The share of builds whose worst Strehl ratio is at least each value (a step curve, drawn
    with its corners so that the read-out is the share at that value). None without a Monte Carlo."""
    monte_carlo = result.monte_carlo
    if monte_carlo is None:
        return None
    fine = result.fine_alignment
    label = "with compensators" if fine is None else "coarse alignment only"
    curves = [(monte_carlo.worst_strehl, COMPENSATED, SOLID, label)]
    if fine is not None:
        curves.append((fine.worst_strehl, FINE_ALIGNMENT, DASH_DOT, "fine alignment"))
    if monte_carlo.refocus_only_worst_strehl is not None:
        curves.append((monte_carlo.refocus_only_worst_strehl, REFOCUS_ONLY, DASHED, "refocus only"))
    series, lowest = [], DIFFRACTION_LIMITED_STREHL
    for values, colour, style, label in curves:
        ordered = np.sort(np.asarray(values, dtype=float))
        share = 100.0 * (1.0 - np.arange(ordered.size) / ordered.size)
        # Each corner twice: the share holds from one build's value to the next.
        x = np.repeat(ordered, 2)[1:]
        y = np.repeat(share, 2)[:-1]
        series.append(Series(label, x, y, colour, style, 2.0))
        lowest = min(lowest, float(np.percentile(ordered, 2)))
    design = float(result.nominal_compensated.worst_strehl)
    return Chart(
        "Worst Strehl ratio over the field",
        "Share of builds at least this good (%)",
        (max(0.0, lowest - 0.02), min(1.0, max(design, lowest) + 0.02)),
        (0.0, 102.0),
        series,
        [
            Reference(design, True, DESIGN, DOTTED, 1.2, "the design"),
            Reference(
                DIFFRACTION_LIMITED_STREHL, True, palette.FAINT, SOLID, 1.0, "diffraction-limited"
            ),
        ],
        aspect=0.6,
        name="tolerance_yield",
    )


def ranked_html(result: ToleranceResult) -> str:
    """The costliest errors as bars, each alone at its tolerance: the drop of the worst Strehl
    ratio with compensators and, with a shimmed gap, with refocus alone. Each row carries
    ``data-element`` and ``data-error``, which ``assets/tolerance.js`` uses to find the same
    error in the holder table."""
    if result.compensator_gaps:
        rows = sorted(
            result.sensitivity, key=lambda row: min(row.strehl_change, row.refocus_only_change)
        )[:RANKED_ROWS]
    else:
        rows = result.ranked()[:RANKED_ROWS]
    drops = [-row.strehl_change for row in rows]
    if result.compensator_gaps:
        drops += [-row.refocus_only_change for row in rows]
    largest = max(drops, default=0.0)
    scale = 100.0 / largest if largest > 0.0 else 0.0
    body = []
    for row in rows:
        name = short_name(row.term.name, row.term.tolerance, row.term.error)
        bars = [("with compensators", COMPENSATED, -row.strehl_change)]
        if result.compensator_gaps:
            bars.append(("refocus only", REFOCUS_ONLY, -row.refocus_only_change))
        lines = "".join(
            f'<span class="bar" title="{label}: drop {drop:.4f}">'
            f'<i style="width:{max(drop, 0.0) * scale:.1f}%;background:{colour}"></i>'
            f"<b>{drop:.3f}</b></span>"
            for label, colour, drop in bars
        )
        holder_error = html.escape(row.term.error.replace("_y_", "_x_"))  # the table has x only
        body.append(
            f'<li class="rank" tabindex="0" data-element="{row.term.element_index}" '
            f'data-error="{holder_error}"><span class="name">{html.escape(name)}</span>'
            f'<span class="bars">{lines}</span></li>'
        )
    legend = ""
    if result.compensator_gaps:
        legend = (
            '<p class="bar-legend"><span style="background:%s"></span>with compensators '
            '<span style="background:%s"></span>refocus only</p>' % (COMPENSATED, REFOCUS_ONLY)
        )
    return (
        '<div class="ranked"><p class="axis-label">Drop of the worst Strehl ratio, each error '
        f"alone at its tolerance. Click one to find it in the holder table.</p>{legend}"
        f"<ol>{''.join(body)}</ol></div>"
    )
