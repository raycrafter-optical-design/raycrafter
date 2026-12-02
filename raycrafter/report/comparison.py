"""A page comparing named designs side by side (#81).

One column per design, one row per readout or plot, so the same plot of every design is in
one row. Each row's plots share their axis limits, so a sharper spot looks smaller. A plot
with nothing to show (e.g. distortion with every field on the axis) is left out, and so is a
row with none. A click on a plot shows it large; the arrow keys then step through the
designs (``assets/compare.js``). Like the report, the page is one self-contained HTML file,
and it is built in the report's worker process (``raycrafter.report.report_process``), never
in the window's.

It has no Qt code.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from raycrafter.core import analysis, availability
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.plot_geometry import (
    collimation_text,
    f_number_text,
    focal_length_text,
    magnification_text,
    rms_radius_text,
)
from raycrafter.core.state import OpticalState, state_from_dict, state_to_dict
from raycrafter.report import figures
from raycrafter.report.viewer_3d import read_asset

# The plots compared, in order, with their row titles.
COMPARED_PLOTS = (
    ("ray_diagram", "Ray diagram"),
    ("spot_diagram", "Spot diagram"),
    ("focal_rays", "Rays at focus"),
    ("through_focus", "Through-focus"),
    ("mtf", "MTF"),
    ("ray_fan", "Ray fan"),
    ("field_curvature", "Field curvature"),
    ("rms_vs_field", "RMS spot radius against field angle"),
    ("grid_distortion", "Grid distortion"),
    ("distortion", "Distortion"),
)

PAGE_STYLE = """
.compare { overflow-x: auto; margin-top: 24px; }
.compare table { border-collapse: separate; border-spacing: 12px 0; }
.compare th, .compare td { vertical-align: top; min-width: 360px; max-width: 520px; }
.compare th.row { min-width: 120px; text-align: left; font-size: 13px; color: var(--muted);
  font-weight: 600; padding-top: 14px; }
.compare thead th { text-align: left; padding-bottom: 8px; }
.compare thead h2 { margin: 0; font-size: 18px; }
.compare thead p { margin: 2px 0 0; font-size: 13px; color: var(--muted); font-weight: 400; }
.compare td { background: var(--card); border: 1px solid var(--faint); border-radius: 10px;
  padding: 8px; }
.compare tr + tr td, .compare tr + tr th { padding-top: 8px; }
.compare td.number { font-size: 15px; font-variant-numeric: tabular-nums; }
.compare tbody tr { height: 1px; }
.compare td.plot { cursor: zoom-in; }
.compare td.missing { color: var(--muted); font-size: 13px; background: none; border-style: dashed; }
#enlarged { position: fixed; inset: 0; background: rgba(33, 37, 41, 0.55); display: flex;
  align-items: center; justify-content: center; z-index: 10; }
#enlarged[hidden] { display: none; }
#enlarged .enlarged-box { position: relative; background: var(--card); border-radius: 14px;
  padding: 16px 20px 30px; width: 75vw; max-width: 75vw; max-height: 90vh;
  box-shadow: 0 8px 40px rgba(0, 0, 0, 0.25); }
#enlarged .enlarged-title { margin: 0 0 8px; font-size: 18px; font-weight: 620; }
#enlarged .enlarged-plot svg { display: block; width: 100%; height: auto; max-height: 75vh; }
#enlarged .enlarged-hint { position: absolute; right: 18px; bottom: 8px; font-size: 13px;
  color: var(--muted); }
"""
FOCAL_RAYS_HEIGHT_SCALE = 2.0  # the rays at focus are drawn twice as tall as in the report


@dataclass
class ComparedDesign:
    """One column of the page: a design's name, note and bench."""

    name: str
    note: str
    state: OpticalState


def comparison_request(designs: list[ComparedDesign]) -> dict:
    """The designs as data that can be sent to the report's worker process."""
    return {
        "comparison": [
            {"name": each.name, "note": each.note, "state": state_to_dict(each.state)}
            for each in designs
        ]
    }


def build_comparison_from_data(data: dict) -> str:
    """The page for ``comparison_request`` data."""
    designs = [
        ComparedDesign(each["name"], each["note"], state_from_dict(each["state"]))
        for each in data["comparison"]
    ]
    return build_comparison_html(designs)


def summary_rows(state: OpticalState) -> dict[str, str]:
    """The readouts compared, by row title, as text for one design."""
    if not state.lenses:
        return {"Elements": "no lens"}
    fast_trace = analysis.trace_fast(state)
    rows = {"Elements": ", ".join(element.name for element in state.elements)}
    collimation = compute_collimation(state)
    summary, f_number = availability.first_order(state, fast_trace.summary, collimation)
    if summary is not None:
        rows["EFL"] = focal_length_text(summary.effective_focal_length, 2)
        rows["BFL"] = focal_length_text(summary.back_focal_length, 2)
        if summary.magnification is not None:
            rows["Magnification"] = magnification_text(summary.magnification)
    if f_number is not None:
        rows["f-number"] = f_number_text(f_number)
    rows["RMS radius (selected field)"] = rms_radius_text(fast_trace.spot, "µm")
    airy = analysis.airy_radius(fast_trace.spot)
    if airy is not None:
        note = airy_note(state)  # in the value, so that compared designs share the row
        rows["Airy radius"] = f"{airy * 1000:.2f} µm" + (f" ({note})" if note else "")
    if collimation.is_collimated:
        rows["Output"] = collimation_text(collimation)
    return rows


def share_axis_limits(row: list[Figure]) -> None:
    """Give the plots of one row the same axis limits: the widest any of them needs.

    Plots with nothing drawn (e.g. "no light") keep their own limits.
    """
    axes = [figure.axes[0] for figure in row if figure.axes and _has_data(figure.axes[0])]
    if len(axes) < 2:
        return
    for get, set_limits in (("get_xlim", "set_xlim"), ("get_ylim", "set_ylim")):
        limits = np.array([getattr(each, get)() for each in axes])
        for each in axes:
            getattr(each, set_limits)(limits[:, 0].min(), limits[:, 1].max())


def _plot_cell(figure: Figure, title: str, design_name: str) -> str:
    """A cell with a plot, which a click enlarges (``assets/compare.js``)."""
    return (
        f'<td class="plot" data-plot="{html.escape(title)}" '
        f'data-design="{html.escape(design_name)}">{figures.figure_to_inline_svg(figure)}</td>'
    )


def _missing_cell(figure: Figure) -> str:
    """A cell saying why a design has no plot here, in place of an empty plot."""
    reason = figure.axes[0].get_title() if figure.axes else ""
    return f'<td class="missing">{html.escape(reason or "Nothing to show")}</td>'


def _has_data(axes: Axes) -> bool:
    """True if the plot draws data, not only lines across it such as the image plane."""
    for line in axes.lines:
        if line.get_transform() != axes.transData:
            continue  # e.g. axvline: data in one direction only
        x, y = (np.asarray(values, dtype=float) for values in line.get_data())
        if np.isfinite(x).any() and np.isfinite(y).any():
            return True
    return any(len(collection.get_offsets()) for collection in axes.collections)


def build_comparison_html(designs: list[ComparedDesign]) -> str:
    """The whole page: a column for each design.

    Raises
    ------
    ValueError
        If there are no designs.
    """
    if not designs:
        raise ValueError("There are no designs to compare")
    heads = "".join(
        f"<th><h2>{html.escape(each.name)}</h2><p>{html.escape(each.note)}</p></th>"
        for each in designs
    )
    summaries = [summary_rows(each.state) for each in designs]
    titles = list(dict.fromkeys(title for summary in summaries for title in summary))
    rows = [
        f'<tr><th class="row">{html.escape(title)}</th>'
        + "".join(
            f'<td class="number">{html.escape(summary.get(title, "–"))}</td>'
            for summary in summaries
        )
        + "</tr>"
        for title in titles
    ]
    for kind, title in COMPARED_PLOTS:
        row = [figures.draw_named_plot(each.state, kind) for each in designs]
        if kind == "focal_rays":
            for figure in row:
                width, height = figure.get_size_inches()
                figure.set_size_inches(width, height * FOCAL_RAYS_HEIGHT_SCALE)
        drawn = [bool(figure.axes) and _has_data(figure.axes[0]) for figure in row]
        if not any(drawn):
            continue  # no design has this plot: no row
        share_axis_limits(row)
        cells = "".join(
            _plot_cell(figure, title, each.name) if has_plot else _missing_cell(figure)
            for figure, has_plot, each in zip(row, drawn, designs)
        )
        rows.append(f'<tr><th class="row">{html.escape(title)}</th>{cells}</tr>')

    generated = datetime.now().strftime("%d %B %Y, %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Design comparison</title>
<style>{read_asset("report.css")}{PAGE_STYLE}</style>
</head>
<body>
<main style="max-width:none">
  <header>
    <h1>Design comparison</h1>
    <p class="when">Generated {generated} by RayCrafter. Plots in a row share their scales;
    single-field plots show each design's selected field.</p>
  </header>
  <div class="compare"><table>
    <thead><tr><th></th>{heads}</tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table></div>
</main>
<div id="enlarged" hidden><div class="enlarged-box">
  <p class="enlarged-title"></p><div class="enlarged-plot"></div>
  <span class="enlarged-hint">← → other designs · Esc closes</span>
</div></div>
<script>{read_asset("compare.js")}</script>
</body>
</html>
"""
