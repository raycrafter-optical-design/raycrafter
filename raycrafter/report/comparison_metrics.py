"""The summary table at the top of the comparison page (stage 7 of the report redesign): the key
numbers of each design in a row, each column's difference from the first design, and the best
of each row marked. Every number is a core result for the design (the same ones the design
report's header shows), and "best" is marked only where one direction is plainly better (a smaller
spot, a higher Strehl ratio or transmission); for a focal length or f-number there is none."""

from __future__ import annotations

import html
import math
from dataclasses import dataclass

from raycrafter.core import analysis, availability
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState
from raycrafter.report.report_header import worst_strehl

LOWER, HIGHER = "lower", "higher"  # which way is better; None for neither


@dataclass(frozen=True)
class Metric:
    """One number of one design: its value (NaN where the design has none) and how it reads."""

    value: float
    text: str


@dataclass(frozen=True)
class MetricRow:
    """A row of the table: its name, unit, the way that is better (or None) and decimals."""

    name: str
    unit: str
    better: str | None
    decimals: int


ROWS = (
    MetricRow("Effective focal length", "mm", None, 2),
    MetricRow("Back focal length", "mm", None, 2),
    MetricRow("f-number", "", None, 2),
    MetricRow("RMS spot radius (selected field)", "µm", LOWER, 2),
    MetricRow("RMS radius over the Airy radius", "×", LOWER, 2),
    MetricRow("Worst Strehl ratio over the field", "", HIGHER, 3),
    MetricRow("Transmission", "%", HIGHER, 1),
)
NAMES = [row.name for row in ROWS]


def design_metrics(state: OpticalState) -> dict[str, float]:
    """The table's numbers for one design, by row name; a number the design has none of is
    left out (an afocal system has no focal length, a design with no lens has nothing)."""
    if not state.lenses:
        return {}
    model = OpticalModel(add_default_lens=False)
    model.state = state
    fast_trace = model.trace_fast()
    collimation = compute_collimation(state)
    summary, f_number = availability.first_order(state, fast_trace.summary, collimation)
    values: dict[str, float] = {}
    if summary is not None and math.isfinite(summary.effective_focal_length):
        values["Effective focal length"] = summary.effective_focal_length
        values["Back focal length"] = summary.back_focal_length
    if f_number is not None and math.isfinite(f_number.f_number):
        values["f-number"] = f_number.f_number
    spot = fast_trace.spot
    if spot.has_light:
        values["RMS spot radius (selected field)"] = spot.rms_radius * 1000.0
        airy = analysis.airy_radius(spot)
        if airy is not None and not collimation.is_collimated:
            values["RMS radius over the Airy radius"] = spot.rms_radius / airy
    worst = worst_strehl(model.compute_wavefront_vs_field())
    if worst is not None and math.isfinite(worst[0]):
        values["Worst Strehl ratio over the field"] = worst[0]
    transmission = model.compute_transmission()
    if not transmission.unavailable_reason and math.isfinite(float(transmission.total)):
        values["Transmission"] = 100.0 * float(transmission.total)
    return values


def best_columns(row: MetricRow, values: list[float | None]) -> set[int]:
    """The columns that hold the best value of a row (ties all count); none where no direction
    is better, or fewer than two designs have a value."""
    found = [(index, value) for index, value in enumerate(values) if value is not None]
    if row.better is None or len(found) < 2:
        return set()
    pick = min if row.better == LOWER else max
    best = pick(value for _index, value in found)
    if all(value == best for _index, value in found):
        return set()  # all alike: none is better
    return {index for index, value in found if math.isclose(value, best, rel_tol=1e-9)}


def delta_text(row: MetricRow, value: float, reference: float) -> str:
    """The difference from the first design, e.g. "+3.20 (+4.1%)" (no percentage from zero)."""
    difference = value - reference
    text = f"{difference:+.{row.decimals}f}"
    if reference != 0.0:
        text += f" ({100.0 * difference / abs(reference):+.1f}%)"
    return text


def summary_table_html(names: list[str], metrics: list[dict[str, float]]) -> str:
    """The summary: a row for each number some design has, a column for each design (the first
    is the reference the others' differences are from), the best of a row marked."""
    heads = "".join(f"<th>{html.escape(name)}</th>" for name in names)
    rows = []
    for row in ROWS:
        values: list[float | None] = [each.get(row.name) for each in metrics]
        if all(value is None for value in values):
            continue
        best = best_columns(row, values)
        cells = []
        for index, value in enumerate(values):
            if value is None:
                cells.append('<td class="none">–</td>')
                continue
            number = f"{value:.{row.decimals}f}" + (f" {row.unit}" if row.unit else "")
            delta = ""
            first = values[0]
            if index > 0 and first is not None:
                delta = f'<span class="delta">{html.escape(delta_text(row, value, first))}</span>'
            mark = (
                '<span class="best-mark" title="the best of this row">best</span>'
                if index in best
                else ""
            )
            cls = ' class="best"' if index in best else ""
            cells.append(f"<td{cls}><b>{html.escape(number)}</b>{mark}{delta}</td>")
        direction = {LOWER: "lower is better", HIGHER: "higher is better"}.get(row.better or "", "")
        hint = f" <small>{direction}</small>" if direction else ""
        rows.append(f"<tr><th>{html.escape(row.name)}{hint}</th>{''.join(cells)}</tr>")
    return (
        '<div class="table-scroll"><table class="data summary">'
        f"<thead><tr><th></th>{heads}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        '<p class="summary-note">Differences are from the first design. Best is marked only where one '
        "direction is better; the spot is for the selected field.</p>"
    )
