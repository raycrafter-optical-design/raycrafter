"""Overlays for the comparison page (stage 7): the same curve of every design on one pair of
axes, a colour for each design. Each curve is the design's own chart (``chart_specs``, from core
results), recoloured and named after its design.

A curve of the spot against field angle is dashed where it is not to be taken as the others are:
where a rim or an aperture cuts off part of the beam, which makes a spot smaller, and where a
black box's fit goes further than its vendor's own file. A line under the chart says which and
from where."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from raycrafter import palette
from raycrafter.core.black_box_notes import lights_past_vendor_field
from raycrafter.core.field_sweep import RmsVsFieldResult, swung_to_angle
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
        if keep is None:  # its first curve, both parts of it where it is partly dashed
            taken = [each for each in taken if each.label == taken[0].label]
        colour = palette.design_colour(number)
        for each in taken:
            many = len({each.label for each in taken}) > 1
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


def doubtful_places(
    name: str, state: OpticalState, result: RmsVsFieldResult
) -> tuple[np.ndarray, list[str]]:
    """Where a design's spot against field angle is to be dashed (module docstring), and the
    lines that say why, for its first wavelength, whose curve is drawn."""
    angles = result.angles_deg
    cut = result.vignetted[0]
    notes = []
    if cut.any():
        first = int(np.argmax(cut))
        least = int(np.nanargmin(result.through[0]))
        notes.append(
            f"{name}: part of the beam is cut off from {angles[first]:.1f}\u00b0; "
            f"{100.0 * result.through[0][least]:.0f} % of the rays arrive at "
            f"{angles[least]:.1f}\u00b0."
        )
    swept = [
        replace(
            swung_to_angle(state, state.selected_field, float(angle)),
            wavelength_nm=result.wavelengths_nm[0],
        )
        for angle in angles
    ]
    past = lights_past_vendor_field(state, swept)
    extrapolated = np.array([each is not None for each in past])
    if extrapolated.any():
        box, limit = next(each for each in past if each is not None)
        notes.append(
            f"{name}: beyond {limit:g}\u00b0 the model of the {box} goes further than its "
            "maker's own file, so it is not to be relied on there."
        )
    return cut | extrapolated, notes


def split_dashed(chart: Chart, doubtful: np.ndarray) -> Chart:
    """The chart with its first series solid where all is well and dashed where ``doubtful``,
    both under one name. The dashed part starts at the last good point, so that there is no gap."""
    if not doubtful.any():
        return chart
    whole = chart.series[0]
    y = np.asarray(whole.y, dtype=float)
    dashed = doubtful.copy()
    dashed[:-1] |= doubtful[1:]
    dashed[1:] |= doubtful[:-1]
    parts = [
        replace(whole, y=np.where(doubtful, np.nan, y)),
        replace(whole, y=np.where(dashed, y, np.nan), style=DASHED),
    ]
    return replace(chart, series=[*parts, *chart.series[1:]])


def overlay_charts(
    names: list[str], states: list[OpticalState]
) -> list[tuple[str, Chart, list[str]]]:
    """The overlays that at least one design can draw, as (title, chart, lines to say under it):
    the through-focus RMS radius and the RMS radius against field angle (the first wavelength of
    each). The MTF is left to the side-by-side table: two curves a design are too many on one
    pair of axes."""
    through: list[tuple[str, Chart | None]] = []
    fields: list[tuple[str, Chart | None]] = []
    said: list[str] = []
    for name, state in zip(names, states):
        if not state.focusing_elements:
            through.append((name, None))
            fields.append((name, None))
            continue
        model = OpticalModel(empty=True)
        model.state = state
        through.append((name, chart_specs.through_focus_chart(model.compute_through_focus())))
        result = model.compute_rms_vs_field()
        chart = chart_specs.rms_vs_field_chart(result)
        if chart is not None:
            doubtful, notes = doubtful_places(name, state, result)
            # ``merge`` takes a design's first series; split after it has recoloured it
            said += notes
            chart = replace(chart, series=split_dashed(chart, doubtful).series)
        fields.append((name, chart))
    wanted: tuple[tuple[str, Chart | None, list[str]], ...] = (
        ("Through-focus", merge(through, ("RMS radius",), "overlay_through_focus"), []),
        ("RMS spot radius against field angle", merge(fields, None, "overlay_rms_vs_field"), said),
    )
    return [(title, chart, notes) for title, chart, notes in wanted if chart is not None]
