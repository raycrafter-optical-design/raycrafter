"""A page comparing named designs side by side (#81).

One column per design, one row per readout or plot, so the same plot of every design is in
one row. Each row's plots share their axis limits, so a sharper spot looks smaller. A plot
with nothing to show (e.g. distortion with every field on the axis) is left out, and so is a
row with none. A click on a plot shows it large; the arrow keys then step through the
designs (``assets/compare.js``). A click on a row's title folds the row away, and again to open
it. The rays at focus are those of each design's largest field angle, the worst case, so they
are not the selected field's as in the window. Like the report, the page is one self-contained
HTML file, and it is built in the report's worker process (``raycrafter.report.report_process``),
never in the window's.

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
from raycrafter.core.collection import compute_collection
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.fields import largest_angle_field_index
from raycrafter.core.plot_geometry import (
    collimation_text,
    f_number_text,
    magnification_text,
)
from raycrafter.core.state import OpticalState, state_from_dict, state_to_dict
from raycrafter.report import (
    comparison_charts,
    comparison_metrics,
    figures,
    report_page,
    report_sections,
)
from raycrafter.report.charts import chart_html
from raycrafter.report.collection_report import headline_text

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
.compare { overflow: auto; max-height: 92vh; margin-top: 8px; }
.compare table { border-collapse: separate; border-spacing: 12px 0;
  width: max(100%, calc(140px + var(--n) * 330px)); table-layout: fixed; }
.compare col.label { width: 140px; }
.compare th, .compare td { vertical-align: top; }
.compare th.row { text-align: left; font-size: 13px; color: var(--page-muted);
  font-weight: 600; padding-top: 14px; position: sticky; left: 0; z-index: 1; background: var(--page-bg); }
.compare thead th { text-align: left; padding-bottom: 8px; position: sticky; top: 0; z-index: 2;
  background: var(--page-bg); }
.compare thead th:first-child { left: 0; z-index: 3; }
.compare thead h2 { margin: 0; font-size: 18px; color: var(--page-text); }
.compare thead p { margin: 2px 0 0; font-size: 13px; color: var(--page-muted); font-weight: 400; }
.compare td { background: var(--card); border: 1px solid var(--faint); border-radius: 10px;
  padding: 8px; color: var(--text); overflow-wrap: anywhere; }
.compare tr + tr td, .compare tr + tr th { padding-top: 8px; }
.compare td.number { font-size: 15px; font-variant-numeric: tabular-nums; }
.compare tbody tr { height: 1px; }
.compare td.plot { cursor: zoom-in; }
.compare .row-toggle { font: inherit; color: inherit; background: none; border: 0; padding: 0;
  cursor: pointer; text-align: left; }
.compare .row-toggle::before { content: "▾ "; }
.compare tr.folded .row-toggle::before { content: "▸ "; }
.compare tr.folded td { display: none; }
.compare td.missing { color: var(--muted); font-size: 13px; background: none; border-style: dashed; }
table.summary { margin-top: 0; font-size: 14px; background: var(--card); border-radius: 12px; }
table.summary th, table.summary td { padding: 8px 14px; border-bottom: 1px solid var(--faint); color: var(--text); }
table.summary thead th { color: var(--text); font-size: 15px; }
table.summary tbody th { font-weight: 500; color: var(--text-2); }
table.summary td b { font-weight: 650; }
table.summary td.best { background: var(--info-bg); }
table.summary .best-mark { display: block; width: fit-content; margin: 2px 0 1px; padding: 0 6px;
  border-radius: 999px; background: var(--green); color: #fff; font-size: 10.5px; text-transform: uppercase;
  letter-spacing: 0.05em; }
table.summary .delta { display: block; font-size: 12px; color: var(--muted); }
table.summary small { color: var(--muted); font-weight: 400; }
.summary-note { font-size: 12.5px; color: var(--page-muted); margin: 6px 2px 0; }
#enlarged { position: fixed; inset: 0; background: rgba(33, 37, 41, 0.55); display: flex;
  align-items: center; justify-content: center; z-index: 40; }
#enlarged[hidden] { display: none; }
#enlarged .enlarged-box { position: relative; background: var(--card); border-radius: 14px; color: var(--text);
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
    """The readouts compared, by row title, as text for one design.

    The two focal lengths share a row, as do the RMS and Airy radii of the selected field's
    spot, so that each number says what it is (e.g. "BFL = 12.00, EFL = 50.00 mm").
    """
    if not state.lenses:
        return {"Elements": "no lens"}
    fast_trace = analysis.trace_fast(state)
    rows = {"Elements": ", ".join(element.name for element in state.elements)}
    collimation = compute_collimation(state)
    summary, f_number = availability.first_order(state, fast_trace.summary, collimation)
    if summary is not None:
        rows["Focal lengths"] = (
            f"BFL = {_focal_length_number(summary.back_focal_length)}, "
            f"EFL = {_focal_length_number(summary.effective_focal_length)} mm"
        )
        if summary.magnification is not None:
            rows["Magnification"] = magnification_text(summary.magnification)
    if f_number is not None:
        rows["f-number"] = f_number_text(f_number)
    rows["Spot radius (selected field)"] = _spot_radius_text(state, fast_trace.spot)
    collection = compute_collection(state)
    if not collection.unavailable_reason:
        label = "Light delivered" if state.tissue_phantom is None else "Light delivered (ballistic)"
        rows[label] = headline_text(collection)
    if collimation.is_collimated:
        rows["Output"] = collimation_text(collimation)
    return rows


def _focal_length_number(focal_length_mm: float) -> str:
    """A focal length to two decimals, without its unit; "∞" for an afocal system."""
    return "∞" if np.isinf(focal_length_mm) else f"{focal_length_mm:.2f}"


def _spot_radius_text(state: OpticalState, spot: analysis.SpotResult) -> str:
    """The RMS radius and, where there is one, the Airy radius, in µm, e.g.
    "RMS = 1.23, Airy = 2.34 µm (uniform pupil)"."""
    if not spot.has_light:
        return "no light"
    text = f"RMS = {spot.rms_radius * 1000:.2f}"
    airy = analysis.airy_radius(spot)
    if airy is not None:
        text += f", Airy = {airy * 1000:.2f}"
    text += " µm"
    note = airy_note(state)  # in the text, so that compared designs share the row
    if airy is not None and note:
        text += f" ({note})"
    return text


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


def _row_title(title: str) -> str:
    """A row's title, a button: a click folds the row away (``assets/compare.js``)."""
    return (
        '<th class="row"><button type="button" class="row-toggle" aria-expanded="true">'
        f"{html.escape(title)}</button></th>"
    )


def _plot_figure(state: OpticalState, kind: str) -> Figure:
    """One design's figure for a row. The rays at focus are those of its largest field angle,
    the worst case, so that the rows show the same thing for every design."""
    if kind == "focal_rays":
        return figures.draw_focal_rays_of_field(state, largest_angle_field_index(state))
    return figures.draw_named_plot(state, kind)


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
        f"<tr>{_row_title(title)}"
        + "".join(
            f'<td class="number">{html.escape(summary.get(title, "–"))}</td>'
            for summary in summaries
        )
        + "</tr>"
        for title in titles
    ]
    for kind, title in COMPARED_PLOTS:
        row = [_plot_figure(each.state, kind) for each in designs]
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
        rows.append(f"<tr>{_row_title(title)}{cells}</tr>")

    names = [each.name for each in designs]
    metrics = [comparison_metrics.design_metrics(each.state) for each in designs]
    overlays = "".join(
        f'<div class="card span-3"><div class="card-head"><div><h2>{html.escape(title)}</h2>'
        f'<p class="sub">Every design on one pair of axes</p></div></div>'
        f"{chart_html(chart)}</div>"
        for title, chart in comparison_charts.overlay_charts(
            names, [each.state for each in designs]
        )
    )
    generated = datetime.now().strftime("%d %B %Y, %H:%M")
    count = len(designs)
    sections = (
        report_sections.part_html(
            "summary",
            "Summary",
            f"{count} designs",
            comparison_metrics.summary_table_html(names, metrics),
        )
        + (
            report_sections.part_html(
                "overlay", "Overlay", "", f'<div class="grid">{overlays}</div>'
            )
            if overlays
            else ""
        )
        + report_sections.part_html(
            "plots",
            "Side by side",
            "plots in a row share their scales",
            f'<div class="compare" style="--n:{count}"><table>'
            f'<colgroup><col class="label"></colgroup><thead><tr><th></th>{heads}</tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div>",
        )
        + """<div id="enlarged" hidden><div class="enlarged-box">
  <p class="enlarged-title"></p><div class="enlarged-plot"></div>
  <span class="enlarged-hint">← → other designs · Esc closes</span>
</div></div>"""
    )
    names_in_bar = (
        [("summary", "Summary")]
        + ([("overlay", "Overlay")] if overlays else [])
        + [("plots", "Side by side")]
    )
    header = f"""<header>
    <h1>Design comparison</h1>
    <p class="when">Generated {generated} by RayCrafter. Rays at focus show each design's largest field
    angle; the other single-field plots show its selected field. Click a row's title to fold the row
    away, a plot to see it large.</p>
  </header>"""
    return report_page.page_html(
        title="Design comparison",
        header=header,
        notes=f"<style>{PAGE_STYLE}</style>",
        sections=sections,
        section_names=names_in_bar,
        legend="",
        explanation_json="{}",
        scene_scripts="",
        scripts=("charts.js", "compare.js"),
        footer="Plots in a row share their scales, so a sharper spot looks smaller. "
        "Keys: j and k between sections, / to jump.",
    )
