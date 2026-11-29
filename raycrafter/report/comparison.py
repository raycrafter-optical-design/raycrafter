"""A page comparing named designs side by side (#81).

One column per design, one row per readout or plot, so the same plot of every design is in
one row. Each row's plots share their axis limits, so a sharper spot looks smaller. Like the
report, the page is one self-contained HTML file, and it is built in the report's worker
process (``raycrafter.report.report_process``), never in the window's.

It has no Qt code.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from raycrafter.core import analysis
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.plot_geometry import (
    collimation_text,
    f_number_text,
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
"""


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
    summary = fast_trace.summary
    if summary is not None:
        rows["EFL"] = f"{summary.effective_focal_length:.2f} mm"
        rows["BFL"] = f"{summary.back_focal_length:.2f} mm"
        if summary.magnification is not None:
            rows["Magnification"] = magnification_text(summary.magnification)
    f_number = analysis.compute_f_number(state)
    if f_number is not None:
        rows["f-number"] = f_number_text(f_number)
    rows["RMS radius (selected field)"] = rms_radius_text(fast_trace.spot, "µm")
    airy = analysis.airy_radius(fast_trace.spot)
    if airy is not None:
        rows["Airy radius"] = f"{airy * 1000:.2f} µm"
    collimation = compute_collimation(state)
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
        share_axis_limits(row)
        cells = "".join(f"<td>{figures.figure_to_inline_svg(figure)}</td>" for figure in row)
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
</body>
</html>
"""
