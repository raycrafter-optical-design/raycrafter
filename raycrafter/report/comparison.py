"""A page comparing named designs side by side (#81).

One column per design, one row per readout or plot, so the same plot of every design is in
one row. Each row's plots share their axis limits (and the field curvature its unit), so a
sharper spot looks smaller; the rays at focus are drawn out over the whole shared z range. A
plot with nothing to show (e.g. distortion with every field on the axis) is left out, and so is
a row with none. Each figure is drawn at about the width of its column, so its text is read at
the size of the page's. A click on a plot shows it large; the arrow keys then step through the
designs (``assets/compare.js``). A row's title is a line of its own above it; a click on it
folds the row away, and again opens it. The rays at focus are those of each design's largest
field angle, the worst case, so they are not the selected field's as in the window. The
through-focus and RMS against field angle curves are in the overlay, every design on one pair
of axes, so they are not in the side-by-side table. Like the report, the page is one self-contained
HTML file, and it is built in the report's worker process (``raycrafter.report.report_process``),
never in the window's.

It has no Qt code.
"""

from __future__ import annotations

import copy
import html
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from raycrafter.core import analysis, availability, polarisation
from raycrafter.core.availability import collects_light
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.collection import compute_collection
from raycrafter.core.collection_scene import (
    CollectionScene,
    scene_from_plain,
    scene_to_plain,
)
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.field_names import scan_position_text
from raycrafter.core.fields import largest_angle_field_index
from raycrafter.core.focal_rays import FocalRaysResult, compute_focal_rays
from raycrafter.core.focus_curves import compute_field_curvature
from raycrafter.core.image_scene import ImageScene
from raycrafter.core.light_on_target import (
    compute_light_on_target,
    readout_text,
    says_something,
    title_text,
)
from raycrafter.core.own_focus import ignores_field_curvature
from raycrafter.core.plot_geometry import (
    chief_ray_angle_deg,
    collimation_text,
    f_number_text,
    largest_magnitude,
    magnification_text,
)
from raycrafter.core.scan_map import RMS_WAVEFRONT, compute_scan_map, top_of_scale
from raycrafter.core.scan_view import swept_sections
from raycrafter.core.section_view import X_SECTION, Y_SECTION
from raycrafter.core.spots import SpotResult, airy_ring
from raycrafter.core.state import OpticalState, state_from_dict, state_to_dict
from raycrafter.core.transmission import objective_to_leave_out
from raycrafter.report import (
    comparison_charts,
    comparison_collection,
    comparison_imaging,
    comparison_metrics,
    comparison_parts,
    comparison_rays,
    figures,
    phantom_report,
    report_page,
    report_sections,
)
from raycrafter.report.charts import chart_html
from raycrafter.report.collection_report import headline_text
from raycrafter.report.comparison_metrics import SearchFigures, figures_from_plain
from raycrafter.report.phantom_report import phantom_result, phantom_tile, usable
from raycrafter.report.scan_map_report import draw_scan_map

# The plots compared, in order, with their row titles. Through-focus and RMS against field angle
# are in the overlay (``comparison_charts``) instead.
COMPARED_PLOTS = (
    ("ray_diagram", "Ray diagram"),
    ("spot_diagram", "Spot diagram"),
    ("focal_rays", "Rays at focus"),
    ("mtf", "MTF"),
    ("ray_fan", "Ray fan"),
    ("field_curvature", "Field curvature"),
    ("grid_distortion", "Grid distortion"),
    ("distortion", "Distortion"),
    ("scan_map", "Quality over the scan"),
)

# Of these, those that the page of a search has as one chart for all designs
SHOWN_TOGETHER = ("field_curvature", "distortion")

# The figures are drawn at about the width of their column on a page of PAGE_WIDTH_PX, so that
# the browser scales their text by about TEXT_SCALE (matplotlib's 9 pt ticks become ~12 px).
PAGE_WIDTH_PX = 1216  # the page's content width: report.css's main, less its padding
COLUMN_GAP_PX = 12
CELL_PADDING_PX = 18  # a cell's padding and border, both sides
TEXT_SCALE = 1.33
SVG_POINTS_PER_INCH = 72
# Height over width of the figures that are not drawn at the report's shape: the rays at focus
# are a full-width strip there, and the MTF's near-square plot filled the screen (Rob 261214).
FIGURE_ASPECTS = {"focal_rays": 0.6, "mtf": 0.65 * 4.4 / 4.6}
# What the rays at focus say under them: shorter than the report's, to fit a column
FOCUS_X_LABEL = "from image plane (mm)"
# The ray diagram's rays (1.3 pt in the report) are thinner here, as the figure is drawn about
# half as wide, which makes every line look twice as thick.
RAY_LINE_WIDTH = 0.6

PAGE_STYLE = """
.compare { margin: 8px -12px 0; }  /* the table's outer spacing lies outside the page's edges */
.compare table { border-collapse: separate; border-spacing: 12px 0; table-layout: fixed; width: 100%; }
.compare th, .compare td { vertical-align: top; }
.compare thead th { text-align: left; padding: 8px 0; position: sticky; top: var(--bar-height, 44px);
  z-index: 2; background: var(--page-bg); border-bottom: 1px solid var(--page-rule); }
.compare thead h2 { margin: 0; font-size: 18px; color: var(--page-text); }
.compare thead p { margin: 2px 0 0; font-size: 13px; color: var(--page-muted); font-weight: 400; }
.compare tr.row-head th { text-align: left; padding: 22px 0 6px; }
.compare td { background: var(--card); border: 1px solid var(--faint); border-radius: 10px;
  padding: 8px; color: var(--text); overflow-wrap: anywhere; }
.compare td.readouts { background: none; border: 0; padding: 12px 0 0; }
.compare .readouts-panel { background: var(--card); border: 1px solid var(--faint); border-radius: 10px;
  padding: 10px 14px; height: 100%; }
.compare td.readouts p { margin: 0; padding: 3px 0; font-size: 14.5px; font-variant-numeric: tabular-nums; }
.compare td.readouts .readout-name { color: var(--muted); margin-right: 6px; }
.compare td.readouts .readout-name::after { content: ":"; }
.compare td.plot { cursor: zoom-in; }
.compare td.plot svg { display: block; width: 100%; height: auto; }
.compare .row-toggle { display: flex; align-items: center; gap: 8px; font: inherit; font-size: 16px;
  font-weight: 620; color: var(--page-text); background: none; border: 0; padding: 0; cursor: pointer;
  text-align: left; }
.compare .row-toggle::before { content: "\\25BC"; font-size: 14px; line-height: 1; width: 20px;
  text-align: center; color: var(--accent); transition: transform .15s ease; }
.compare tbody.folded .row-toggle::before { transform: rotate(-90deg); }
.compare tbody.folded tr.row-cells { display: none; }
.compare .stacked-name { margin: 0; font-size: 13px; font-weight: 620; }
.compare .row-note { margin: 0 0 6px; font-size: 12.5px; font-weight: 400; color: var(--page-muted);
  display: flex; flex-wrap: wrap; gap: 4px 18px; align-items: center; }
.compare .key { display: inline-flex; align-items: center; gap: 6px; }
.compare .key i { display: inline-block; width: 18px; border-top: 2px solid; }
.compare tbody.folded .row-note { display: none; }
.compare td.missing { color: var(--muted); font-size: 13px; background: none; border-style: dashed; }
.chart-notes { font-size: 12.5px; color: var(--muted); margin-top: 6px; }
.chart-notes p { margin: 2px 0; }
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


# Where a plot is shown large (``assets/compare.js``)
ENLARGED = """<div id="enlarged" hidden><div class="enlarged-box">
  <p class="enlarged-title"></p><div class="enlarged-plot"></div>
  <span class="enlarged-hint">← → other designs · Esc closes</span>
</div></div>"""


@dataclass
class ComparedDesign:
    """One column of the page: a design's name, note and bench, and what a search knows of it. ``judged`` is
    the design as the search judged it, where that is another: without the user's scan mirror, whose place is
    then the source plane, and in every colour."""

    name: str
    note: str
    state: OpticalState
    figures: SearchFigures | None = None
    judged: OpticalState | None = None


def comparison_request(
    designs: list[ComparedDesign],
    searched_for: str = "",
    scene: CollectionScene | ImageScene | None = None,
) -> dict:
    """The designs, and what they were searched for (``build_comparison_html``), as data that can
    be sent to the report's worker process."""
    return {
        "searched_for": searched_for,
        "scene": scene_to_plain(scene) if isinstance(scene, CollectionScene) else None,
        "image_scene": asdict(scene) if isinstance(scene, ImageScene) else None,
        "comparison": [
            {
                "name": each.name,
                "note": each.note,
                "state": state_to_dict(each.state),
                "figures": each.figures and asdict(each.figures),
                "judged": None if each.judged is None else state_to_dict(each.judged),
            }
            for each in designs
        ],
    }


def build_comparison_from_data(data: dict) -> str:
    """The page for ``comparison_request`` data."""
    designs = [
        ComparedDesign(
            each["name"],
            each["note"],
            state_from_dict(each["state"]),
            each["figures"] and figures_from_plain(each["figures"]),
            None if each.get("judged") is None else state_from_dict(each["judged"]),
        )
        for each in data["comparison"]
    ]
    scene, image_scene = data.get("scene"), data.get("image_scene")
    if image_scene is not None:
        return build_comparison_html(designs, data["searched_for"], ImageScene(**image_scene))
    return build_comparison_html(
        designs, data["searched_for"], None if scene is None else scene_from_plain(scene)
    )


def summary_rows(state: OpticalState) -> dict[str, str]:
    """The readouts compared, by row title, as text for one design.

    The two focal lengths share a row, as do the RMS and Airy radii of the selected field's
    spot, so that each number says what it is (e.g. "BFL = 12.00, EFL = 50.00 mm").
    """
    if not state.focusing_elements:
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
        if collects_light(state):
            # What such a design is for comes first; figures of an image say nothing of it
            for name in (
                "Spot radius (selected field)",
                "Focal lengths",
                "Magnification",
                "f-number",
            ):
                rows.pop(name, None)
            scattered = phantom_result(state)
            if usable(scattered):
                assert scattered is not None
                text = phantom_tile(scattered)[0]
                rows = {
                    comparison_metrics.LIGHT_COLLECTED: f"{text} of the light collected",
                    **rows,
                }
            elif scattered is not None:
                rows = {comparison_metrics.BALLISTIC_COLLECTED: headline_text(collection), **rows}
            else:
                rows = {comparison_metrics.LIGHT_COLLECTED: headline_text(collection), **rows}
        else:
            rows[label] = headline_text(collection)
    if says_something(state):  # the same for beams (#592)
        light = compute_light_on_target(state)
        rows[title_text(light)] = readout_text(light).removeprefix(title_text(light)).strip()
    if polarisation.is_followed(state):  # (#592) the angle of a plate shows nowhere else
        # As the glass and coating losses beside it, without the objective's
        polarised = polarisation.compute_polarisation(
            state, leave_out=objective_to_leave_out(state)
        )
        rows[polarisation.SHARE_NAME] = polarisation.share_words(
            polarised.share, polarised.share_range
        )
    if collimation.is_collimated:
        rows["Output"] = collimation_text(collimation)
    return rows


def _colour_note(designs: list[ComparedDesign]) -> str:
    """That the figure in practice covers every colour, where a bench has one of them only (a
    scan mirror takes one wavelength at a time); "" otherwise."""
    for each in designs:
        if each.figures is None or each.figures.practice is None:
            continue
        shown = sorted({light.wavelength_nm for light in each.state.fields})
        if len(shown) == 1 and each.figures.colour_count > 1:
            return (
                f"{comparison_metrics.PRACTICE} is for the worst of all colours; the other "
                f"figures are for the wavelength shown, {shown[0]:g} nm."
            )
    return ""


def _focal_length_number(focal_length_mm: float) -> str:
    """A focal length to two decimals, without its unit; "∞" for an afocal system."""
    return "∞" if np.isinf(focal_length_mm) else f"{focal_length_mm:.2f}"


def _spot_radius_text(state: OpticalState, spot: SpotResult) -> str:
    """The RMS radius and, where there is one, the Airy radius, in µm, e.g.
    "RMS = 1.23, Airy = 2.34 µm", or "Equivalent Airy" with Gaussian light."""
    if not spot.has_light:
        return "no light"
    text = f"RMS = {spot.rms_radius * 1000:.2f}"
    airy = airy_ring(state, spot)  # an ellipse with a cylinder (#477)
    if airy is not None:
        # Named in the text, so that compared designs share the row
        kind = "Equivalent Airy" if airy_note(state) else "Airy"
        text += f", {kind} = {airy.text_um(2).removesuffix(' µm')}"
    return text + " µm"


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
        f'data-design="{html.escape(design_name)}">{figures.figure_to_inline_svg(figure, crop=False)}</td>'
    )


def _stacked_cells(row: list[Figure], title: str, names: list[str], drawn: list[bool]) -> str:
    """A row's plots one under the other, each across the page and headed by its design."""
    cells = []
    for figure, has_plot, name in zip(row, drawn, names):
        inside = figures.figure_to_inline_svg(figure, crop=False) if has_plot else "Nothing to show"
        cells.append(
            f'<td class="plot" colspan="{len(row)}" data-plot="{html.escape(title)}" '
            f'data-design="{html.escape(name)}"><p class="stacked-name">{html.escape(name)}</p>'
            f"{inside}</td>"
        )
    return '</tr><tr class="row-cells">'.join(cells)


def _row_html(title: str, column_count: int, cells: str, note: str = "") -> str:
    """One row of the table: its title on a line of its own, a button that folds the row away
    (``assets/compare.js``), what is said once for the whole row (``note``, as HTML), then its
    cells."""
    if note:
        note = f'<div class="row-note">{note}</div>'
    return (
        '<tbody class="row-group"><tr class="row-head">'
        f'<th colspan="{column_count}"><button type="button" class="row-toggle" '
        f'aria-expanded="true">{html.escape(title)}</button>{note}</th></tr>'
        f'<tr class="row-cells">{cells}</tr></tbody>'
    )


def _readouts_row(summaries: list[dict[str, str]]) -> str:
    """The readouts of every design (``summary_rows``), a panel each with one line per readout,
    named; a readout that a design does not have is left out of its panel. Not folded."""
    cells = "".join(
        '<td class="readouts"><div class="readouts-panel">'
        + "".join(
            f'<p><span class="readout-name">{html.escape(name)}</span> {html.escape(value)}</p>'
            for name, value in summary.items()
        )
        + "</div></td>"
        for summary in summaries
    )
    return f'<tbody class="readouts"><tr class="row-cells">{cells}</tr></tbody>'


def thin_rays(figure: Figure) -> None:
    """Draw the ray diagram's rays at ``RAY_LINE_WIDTH``; they are found by their field's gid
    (``linking``), which the lenses and planes do not have."""
    for line in figure.axes[0].lines:
        if (line.get_gid() or "").startswith("field-"):
            line.set_linewidth(RAY_LINE_WIDTH)


def _row_figures(states: list[OpticalState], kind: str) -> list[Figure]:
    """Every design's figure for one row.

    The rays at focus are those of each design's largest field angle, the worst case, so that
    the row shows the same thing for every design, and every design's rays are drawn over the
    z range of them all, so that none leaves part of the shared axis empty. The field curvature
    of every design is drawn from its own focus on the axis, so that the curves' shapes can be
    compared though the designs are focused differently, and in the unit of the largest shift
    among them, as the row's plots share their numbers. The maps over a scan share their colours.
    """
    if kind == "focal_rays":
        results = [compute_focal_rays(state, largest_angle_field_index(state)) for state in states]
        ranges = [result.z_range_mm for result in results if not result.unavailable_reason]
        z_range = (
            (min(each[0] for each in ranges), max(each[1] for each in ranges)) if ranges else None
        )
        drawn = [
            figures.draw_focal_rays(result, _focus_title(state, result), z_range, legend=False)
            for state, result in zip(states, results)
        ]
        for figure in drawn:  # "distance from image plane (mm)" is wider than a column
            figure.axes[0].set_xlabel(FOCUS_X_LABEL)
        return drawn
    if kind == "field_curvature":
        curvatures = [compute_field_curvature(state) for state in states]
        shifts = [
            largest_magnitude(
                each.tangential_shift - each.axial_shift_mm,
                each.sagittal_shift - each.axial_shift_mm,
            )
            for each in curvatures
            if not each.unavailable_reason
        ]
        largest_shift = max(shifts) if shifts else None
        drawn = [
            figures.draw_field_curvature(
                curvature,
                chief_ray_angle_deg(state, state.selected_field),
                largest_shift,
                zero_on_axis=True,
            )
            for state, curvature in zip(states, curvatures)
        ]
        for figure, curvature in zip(drawn, curvatures):
            if not curvature.unavailable_reason:
                figures.add_footnote(figure, curvature.scan_line)
        return drawn
    if kind == "scan_map":  # one scale of colours for the row, the largest wavefront error's
        maps = [compute_scan_map(state) for state in states]
        rms_top = max(top_of_scale(each, RMS_WAVEFRONT) for each in maps)
        width_inches = figure_width_inches(len(states))
        drawn = [draw_scan_map(each, True, width_inches, rms_top) for each in maps]
        for figure, each in zip(drawn, maps):
            if not each.unavailable_reason:
                figures.add_evaluation_caption(figure, each.evaluation_plane)
        return drawn
    choices = figures.PlotChoices(section=_compared_section(states))
    return [figures.draw_named_plot(state, kind, choices=choices) for state in states]


def _focus_key(states: list[OpticalState]) -> str:
    """The legend of the rays at focus, once for the row: each wavelength in its colour, as the
    designs have them, and what the lines across stand for."""
    found: dict[tuple[float, str], None] = {}
    for state in states:
        result = compute_focal_rays(state, largest_angle_field_index(state))
        if not result.unavailable_reason:
            for rays, colour in zip(result.wavelengths, result.colours):
                found[(rays.wavelength_nm, colour)] = None
    keys = [
        f'<span class="key"><i style="border-color: {colour}"></i>{wavelength_nm:g} nm</span>'
        for wavelength_nm, colour in sorted(found)
    ]
    keys.append(
        "<span>Green upright line: the image plane. Dashed: the best focus of each colour.</span>"
    )
    return "".join(keys)


def _take_footnotes(row: list[Figure], names: Sequence[str], drawn: Sequence[bool]) -> str:
    """Take the footnotes off a row's figures, which have no room for them at a column's width,
    and give them as the row's note, each once: after the names of the designs it is about, unless
    it is about all that have the plot (``drawn``)."""
    notes: dict[str, list[str]] = {}
    for figure, name, is_drawn in zip(row, names, drawn):
        for text in list(figure.texts):
            if text.get_position()[1] < 0.5:  # not a caption at the top
                if is_drawn and text.get_text():
                    notes.setdefault(text.get_text(), []).append(name)
                text.remove()
    lines = [
        note if len(about) >= sum(drawn) else f"{', '.join(about)}: {note}"
        for note, about in notes.items()
    ]
    return "".join(f"<span>{html.escape(line)}</span>" for line in lines)


def _focus_title(state: OpticalState, result: FocalRaysResult) -> str:
    """What the rays at focus are of. A beam that a scanning mirror turns is named by its scan
    angles: its own angle, which ``focus_label`` gives, is that before the mirror."""
    where = scan_position_text(state, state.fields[result.field_index])
    if where:
        return f"scan angle {where}"
    return figures.focus_label(state, result)


def _field_curvature_key(row: list[Figure]) -> str:
    """Take the legends off the field curvature plots, where they lie on the curves, and give
    one for the row."""
    keys: dict[str, str] = {}
    for figure in row:
        legend = figure.axes[0].get_legend() if figure.axes else None
        if legend is None:
            continue
        for line, text in zip(legend.get_lines(), legend.get_texts()):
            keys[text.get_text()] = to_hex(line.get_color())
        legend.remove()
    if not keys:
        return ""
    return "".join(
        f'<span class="key"><i style="border-color: {colour}"></i>{html.escape(name)}</span>'
        for name, colour in keys.items()
    ) + (
        "<span>Measured from each design's own focus on the axis. "
        "Green upright line: its image plane, where it is within the plot.</span>"
    )


def _compared_section(states: list[OpticalState]) -> str:
    """The section every design's ray diagram is drawn in, as the row shares its axes: from above
    if some scan in x and none in y, else from the side."""
    swept = {section for state in states for section in swept_sections(state)}
    return X_SECTION if swept == {X_SECTION} else Y_SECTION


def figure_width_inches(design_count: int) -> float:
    """The width to draw a figure at so that, at its column's width, its text is scaled by about
    ``TEXT_SCALE``."""
    column_px = (PAGE_WIDTH_PX - COLUMN_GAP_PX * (design_count - 1)) / design_count
    return (column_px - CELL_PADDING_PX) / TEXT_SCALE / SVG_POINTS_PER_INCH


CAPTION_ROOM_INCHES = 0.16  # above a plot, for the line that it is of the evaluation plane


def fit_to_column(figure: Figure, width_inches: float, aspect: float | None = None) -> None:
    """Redraw ``figure`` at ``width_inches``, keeping its shape (or with height over width
    ``aspect``), and lay out its margins again for the new size, so that no label is cut and a
    caption at the top (``figures.add_evaluation_caption``) has its own line."""
    width, height = figure.get_size_inches()
    figure.set_size_inches(width_inches, width_inches * (aspect or height / width))
    captioned = any(text.get_position()[1] > 0.5 for text in figure.texts)
    top = 1.0 - CAPTION_ROOM_INCHES / figure.get_figheight() if captioned else 1.0
    figure.set_layout_engine("tight", rect=(0.0, 0.0, 1.0, top))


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


def _chart_notes(notes: list[str]) -> str:
    """What is said under an overlay: why parts of its curves are dashed."""
    if not notes:
        return ""
    said = "".join(f"<p>{html.escape(note)}</p>" for note in notes)
    return f'<div class="chart-notes"><p>Dashed:</p>{said}</div>'


def _only_one(designs: list[ComparedDesign], notes: Sequence[str] | None) -> tuple[str, str, str]:
    """For the tolerance report of one design: its title, its line on where it is from, and its notes
    as HTML."""
    when = f"Generated {datetime.now():%d %B %Y, %H:%M} by RayCrafter."
    said = "".join(f"<li>{html.escape(note)}</li>" for note in notes or ())
    return (
        f"Tolerance report: {designs[0].name}",
        when,
        f'<ul class="notes">{said}</ul>' if said else "",
    )


def _collection_page(
    designs: list[ComparedDesign],
    searched_for: str,
    scene: CollectionScene,
    own_notes: Sequence[str] | None = None,
) -> str:
    """The page for paths that bring light to a detector (``comparison_collection``)."""
    states = [each.state for each in designs]
    studied = comparison_collection.study(
        [(each.name, each.note) for each in designs], states, scene
    )
    count = len(designs)
    row, note, stacked = comparison_rays.ray_diagram_row(
        states,
        _compared_section(states),
        figure_width_inches(count),
        figure_width_inches(1),
        [phantom_report.scattered_light_paths(state) for state in states]
        if scene.from_objective
        else None,
    )
    for figure in row:
        thin_rays(figure)
    if scene.from_objective:
        note = " ".join(
            filter(None, (note, "The band and the faint lines are the scattered light."))
        )
    title = "Ray diagrams"
    names = [f"{each.letter}: {each.name}" for each in studied]
    if stacked:
        cells = _stacked_cells(row, title, names, [True] * count)
    else:
        cells = "".join(_plot_cell(figure, title, name) for figure, name in zip(row, names))
    heads = "".join(f"<th>{each.heading}</th>" for each in studied)
    diagrams = (
        f'<div class="compare"><table><thead><tr>{heads}</tr></thead>'
        f"{_row_html(title, count, cells, html.escape(note))}</table></div>"
    )
    parts = comparison_collection.sections(studied, scene, diagrams)
    generated = datetime.now().strftime("%d %B %Y, %H:%M")
    title, origin, said = (
        (
            "Collection paths compared",
            f"Search: {searched_for}. Generated {generated} by RayCrafter.",
            "",
        )
        if own_notes is None
        else _only_one(designs, own_notes)
    )
    header = f"""<header>
    <h1>{html.escape(title)}</h1>
    <p class="when">{html.escape(comparison_collection.subject_line(scene))}</p>
    <p class="when">{html.escape(origin)}</p>{said}
  </header>"""
    return report_page.page_html(
        title=title,
        header=header,
        notes=f"<style>{PAGE_STYLE}{comparison_parts.STYLE}</style>",
        sections="".join(report_sections.part_html(*part) for part in parts) + ENLARGED,
        section_names=[(key, title) for key, title, _reading, _body in parts],
        legend="",
        explanation_json="{}",
        scene_scripts="",
        scripts=("charts.js", "compare.js"),
        footer=f"{html.escape(comparison_collection.footer(scene))} Keys: j and k between sections, / to jump.",
    )


def _plot_rows(
    names: list[str], states: list[OpticalState], plots: Sequence[tuple[str, str]]
) -> list[str]:
    """The rows of ``plots`` (of ``COMPARED_PLOTS``) side by side, as HTML; one that no design has is left
    out."""
    count = len(states)
    rows = []
    width_inches = figure_width_inches(count)
    for kind, title in plots:
        note, stacked = "", False
        if kind == "ray_diagram":
            row, note, stacked = comparison_rays.ray_diagram_row(
                states, _compared_section(states), width_inches, figure_width_inches(1)
            )
            note = html.escape(note)
        else:
            row = _row_figures(states, kind)
        drawn = [bool(figure.axes) and _has_data(figure.axes[0]) for figure in row]
        if not any(drawn):
            continue  # no design has this plot: no row
        if kind == "ray_diagram":  # drawn at the column's width and to one scale already
            for figure in row:
                thin_rays(figure)
        else:
            note = _take_footnotes(row, names, drawn)
            if kind == "focal_rays":
                note = _focus_key(states) + note
            elif kind == "field_curvature":
                note = _field_curvature_key(row) + note
            elif kind == "ray_fan":
                for figure in row:  # "image plane error (µm)" is higher than the plot
                    figure.axes[0].set_ylabel("error (µm)")
            for figure in row:
                fit_to_column(figure, width_inches, FIGURE_ASPECTS.get(kind))
            share_axis_limits(row)
        if stacked:
            cells = _stacked_cells(row, title, names, drawn)
        else:
            cells = "".join(
                _plot_cell(figure, title, name) if has_plot else _missing_cell(figure)
                for figure, has_plot, name in zip(row, drawn, names)
            )
        rows.append(_row_html(title, count, cells, note))
    return rows


def _imaging_page(
    designs: list[ComparedDesign],
    searched_for: str,
    scene: ImageScene,
    own_notes: Sequence[str] | None = None,
) -> str:
    """The page for designs judged by their image, with simulated builds (``comparison_imaging``)."""
    studied = comparison_imaging.study(
        [
            (each.name, each.note, each.state, each.judged or each.state, each.figures)
            for each in designs
            if each.figures is not None
        ],
        scene,
    )
    has_builds = all(each.figures.builds for each in studied)
    states = [each.state for each in designs]
    names = [f"{each.letter}: {each.name}" for each in studied]
    heads = "".join(f"<th>{each.heading}</th>" for each in studied)

    def side_by_side(plots: Sequence[tuple[str, str]], shown: list[OpticalState]) -> str:
        rows = "".join(_plot_rows(names, shown, plots))
        if not rows:
            return ""
        return f'<div class="compare"><table><thead><tr>{heads}</tr></thead>{rows}</table></div>'

    # The curves over the field are on the page already, all designs on one pair of axes
    others = [each for each in COMPARED_PLOTS[1:] if each[0] not in SHOWN_TOGETHER]
    if scene.is_parallel or scene.leaves_parallel:
        others = []  # plots of an image, and there is none
    imaged = states
    if scene.ends_at_mirror:  # as the search judged them, with an ideal lens that makes an image
        imaged = [each.judged or each.state for each in designs]
    parts = comparison_imaging.sections(
        studied, scene, side_by_side(COMPARED_PLOTS[:1], states), side_by_side(others, imaged)
    )
    generated = datetime.now().strftime("%d %B %Y, %H:%M")
    title = f"{searched_for[:1].upper()}{searched_for[1:]}: designs compared"
    said = ""
    if own_notes is not None:
        title, _when, said = _only_one(designs, own_notes)
    header = f"""<header>
    <h1>{html.escape(title)}</h1>
    <p class="when">{html.escape(comparison_imaging.subject_line(scene, has_builds))}</p>
    <p class="when">Generated {generated} by RayCrafter.</p>{said}
  </header>"""
    return report_page.page_html(
        title=title,
        header=header,
        notes=f"<style>{PAGE_STYLE}{comparison_parts.STYLE}</style>",
        sections="".join(report_sections.part_html(*part) for part in parts) + ENLARGED,
        section_names=[(key, name) for key, name, _reading, _body in parts],
        legend="",
        explanation_json="{}",
        scene_scripts="",
        scripts=("charts.js", "compare.js"),
        footer=(
            "Not in the simulated builds: poor surfaces, strain from a mount, and dirt. "
            * has_builds
        )
        + "Keys: j and k between sections, / to jump.",
    )


def _judged_as(judged: OpticalState, state: OpticalState) -> OpticalState:
    """``judged`` with field curvature and tilt counted or not as in ``state``."""
    judged = copy.copy(judged)
    judged.ignore_field_curvature = ignores_field_curvature(state)
    return judged


def build_comparison_html(
    designs: list[ComparedDesign],
    searched_for: str = "",
    scene: CollectionScene | ImageScene | None = None,
    own_notes: Sequence[str] | None = None,
) -> str:
    """The whole page: a column for each design.

    Parameters
    ----------
    designs : list of ComparedDesign
    searched_for : str
        For designs of the lens optimiser, the name of the search, as its window has it.
    scene : CollectionScene or ImageScene, optional
        For those of a search, what was asked for: they get a page of their own
        (``comparison_collection``, ``comparison_imaging``). A search that simulated no builds has the
        plain page, which says so.
    own_notes : sequence of str, optional
        For the tolerance report of the one design on the bench (``bench_tolerance``): what to say of it.

    Raises
    ------
    ValueError
        If there are no designs.
    """
    if not designs:
        raise ValueError("There are no designs to compare")
    alike, judged_so = comparison_metrics.judged_alike([each.state for each in designs])
    designs = [
        replace(each, state=state)
        if each.judged is None
        else replace(each, state=state, judged=_judged_as(each.judged, state))
        for each, state in zip(designs, alike)
    ]
    if isinstance(scene, CollectionScene):
        return _collection_page(designs, searched_for, scene, own_notes)
    if scene is not None and all(
        each.figures
        and (each.figures.builds or (scene.leaves_parallel and each.figures.practice is None))
        for each in designs
    ):
        return _imaging_page(designs, searched_for, scene, own_notes)
    count = len(designs)
    states = [each.state for each in designs]
    heads = "".join(
        f"<th><h2>{html.escape(each.name)}</h2><p>{html.escape(each.note)}</p></th>"
        for each in designs
    )
    summaries = [summary_rows(state) for state in states]
    if isinstance(scene, ImageScene) and scene.is_parallel:
        for each_summary in summaries:
            for name in ("Spot radius (selected field)", "Focal lengths", "f-number"):
                each_summary.pop(name, None)
    rows = [_readouts_row(summaries)]
    # Nothing of designs that are all there to collect light is judged as an image
    collects = all(collects_light(state) for state in states)
    # ... nor of beam expanders, whose light leaves parallel
    is_parallel = isinstance(scene, ImageScene) and scene.is_parallel
    no_image = collects or is_parallel
    rows += _plot_rows(
        [each.name for each in designs], states, COMPARED_PLOTS[:1] if no_image else COMPARED_PLOTS
    )

    names = [each.name for each in designs]
    metrics = [comparison_metrics.design_metrics(each.state) for each in designs]
    for found, each in zip(metrics, designs):
        if is_parallel:
            for name in comparison_metrics.OF_AN_IMAGE:
                found.pop(name, None)
        if each.figures is not None:
            comparison_metrics.add_search_figures(found, each.figures)
    overlays = "".join(
        f'<div class="card span-3"><div class="card-head"><div><h2>{html.escape(title)}</h2>'
        f'<p class="sub">Every design on one pair of axes</p></div></div>'
        f"{chart_html(chart)}{_chart_notes(notes)}</div>"
        for title, chart, notes in (
            [] if no_image else comparison_charts.overlay_charts(names, states)
        )
    )
    generated = datetime.now().strftime("%d %B %Y, %H:%M")
    sections = (
        report_sections.part_html(
            "summary",
            "Summary",
            f"{count} designs",
            comparison_metrics.summary_table_html(names, metrics, _colour_note(designs)),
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
            f'<div class="compare"><table><thead><tr>{heads}</tr></thead>'
            f"{''.join(rows)}</table></div>",
        )
        + ENLARGED
    )
    names_in_bar = (
        [("summary", "Summary")]
        + ([("overlay", "Overlay")] if overlays else [])
        + [("plots", "Side by side")]
    )
    shown = [each.figures for each in designs if each.figures is not None]
    has_practice = any(each.practice is not None for each in shown)
    unbuilt = len(shown) == count and all(
        not each.builds and each.practice is None and each.light_percent is None for each in shown
    )
    bare = [each.name for each in designs if each.figures and not each.figures.builds]
    how_judged = f'<p class="when">{html.escape(judged_so)}</p>' if judged_so else ""
    if scene is None and not unbuilt:
        no_builds = ""
    elif bare and len(bare) < count:
        no_builds = (
            f'<p class="when"><b>Not judged as built: {html.escape(", ".join(bare))}.</b> The search was '
            "ended before that, or could not do it (its notes say so). The page that shows the simulated builds "
            "needs them of every design: compare the others for it.</p>"
        )
    elif not has_practice:
        no_builds = (
            '<p class="when"><b>No builds were simulated for this search:</b> every figure is for parts '
            "that are exactly in their places.</p>"
        )
    else:
        no_builds = (
            '<p class="when"><b>These results are from an older RayCrafter,</b> which did not keep its '
            "simulated builds. Search again for the page that shows them.</p>"
        )
    searched = f'<p class="when">Search: {html.escape(searched_for)}</p>' if searched_for else ""
    header = f"""<header>
    <h1>Design comparison</h1>
    {searched}{how_judged}{no_builds}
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
