"""Overlays for the comparison page (stage 7): the same curve of every design on one pair of
axes, a colour for each design. Each curve is the design's own chart (``chart_specs``, from core
results), recoloured and named after its design; nothing is computed here."""

from __future__ import annotations

from dataclasses import replace

from raycrafter import palette
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState
from raycrafter.report import chart_specs
from raycrafter.report.charts import DASHED, Chart, Series


def merge(
    charts: list[tuple[str, Chart | None]], keep: tuple[str, ...] | None, name: str
) -> Chart | None:
    """One chart from several designs'. ``keep`` lists the labels of the series to take from each
    (all the first series' kind if None: its first series only). Axis ranges are the widest any
    needs. None if no design has the chart."""
    series: list[Series] = []
    ranges = [chart for _name, chart in charts if chart is not None]
    if not ranges:
        return None
    first = ranges[0]
    for number, (design_name, chart) in enumerate(charts):
        if chart is None:
            continue
        taken = [each for each in chart.series if keep is None or each.label in keep]
        taken = taken[:1] if keep is None else taken
        colour = palette.design_colour(number)
        for each in taken:
            many = len(taken) > 1
            label = f"{design_name}: {each.label}" if many else design_name
            style = DASHED if many and each.label == "sagittal" else each.style
            series.append(
                replace(each, label=label, colour=colour, style=style, marker="", hollow=None)
            )
    return Chart(
        first.x_label,
        first.y_label,
        (min(chart.x_range[0] for chart in ranges), max(chart.x_range[1] for chart in ranges)),
        (min(chart.y_range[0] for chart in ranges), max(chart.y_range[1] for chart in ranges)),
        series,
        [],
        independent=first.independent,
        aspect=first.aspect,
        name=name,
    )


def overlay_charts(names: list[str], states: list[OpticalState]) -> list[tuple[str, Chart]]:
    """The overlays that at least one design can draw, as (title, chart): the MTF (sagittal
    dashed), the through-focus RMS radius and the RMS radius against field angle (the first
    wavelength of each)."""
    through: list[tuple[str, Chart | None]] = []
    mtfs: list[tuple[str, Chart | None]] = []
    fields: list[tuple[str, Chart | None]] = []
    for name, state in zip(names, states):
        if not state.lenses:
            through.append((name, None))
            mtfs.append((name, None))
            fields.append((name, None))
            continue
        model = OpticalModel(add_default_lens=False)
        model.state = state
        through.append(
            (name, chart_specs.through_focus_chart(model.compute_through_focus(model.trace_fast())))
        )
        mtfs.append((name, chart_specs.mtf_chart(model.compute_mtf())))
        fields.append((name, chart_specs.rms_vs_field_chart(model.compute_rms_vs_field())))
    wanted = (
        ("MTF", merge(mtfs, ("tangential", "sagittal"), "overlay_mtf")),
        ("Through-focus", merge(through, ("RMS radius",), "overlay_through_focus")),
        ("RMS spot radius against field angle", merge(fields, None, "overlay_rms_vs_field")),
    )
    return [(title, chart) for title, chart in wanted if chart is not None]
