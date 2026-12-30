"""What the tolerance report shows of what was checked (#614): the design with an arrow for every
error each part was given, a table with a row for every part on the bench, and a warning that names
the lenses and mirrors that were taken as perfect.

It is there for a reader who does not know the design: a result that looks good because the part
that matters was never moved must show that at a glance. What was tried comes from
``core.tolerance_coverage``. Its words are kept few, as the report's notes explain them.
"""

from __future__ import annotations

import html
import textwrap
from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch
from matplotlib.transforms import offset_copy

from raycrafter import palette
from raycrafter.core.analysis import trace_fast
from raycrafter.core.assemblies import assembly_indices
from raycrafter.core.assembly_errors import first_element, is_body
from raycrafter.core.element_drawing import mirror_outline_mm
from raycrafter.core.perturbation import SOURCE_INDEX
from raycrafter.core.state import OpticalState, PlacedMirror
from raycrafter.core.tolerance_coverage import SHIMMED, CheckedPart
from raycrafter.core.tolerance_set import TOLERANCE_NAMES
from raycrafter.report.ray_diagram_figures import draw_ray_diagram
from raycrafter.report.tolerance_figures import STATUS_COLOURS, tolerance_text

MOVED = palette.TANGENTIAL
UNCHECKED = palette.WARNING_TEXT
STRIP_IN = 2.0  # the height of the strip of names and arrows below the bench
ARROWS_LEVEL = 0.76  # their middle, as a share of the strip's height
NAMES_LEVEL = 0.63  # the top of the names
MOST_NAMED_PARTS = 12  # with more, the strip has no room: the table alone names them
SHORT_WORDS = {
    "decentre_mm": "off centre",
    "tilt_deg": "tipped",
    "turn_deg": "turned",
    "gap_mm": "gap",
    "focal_length_percent": "focal length",
    "centre_thickness_mm": "thickness",
    "wedge_deg": "wedge",
}
COLUMN_WORDS = {
    "decentre_mm": "Off centre",
    "tilt_deg": "Tipped",
    "turn_deg": "Turned about the axis",
    "gap_mm": "Gap behind",
    "focal_length_percent": "Focal length",
    "centre_thickness_mm": "Centre thickness",
    "wedge_deg": "Wedge",
}


def draw_checked(
    state: OpticalState,
    parts: Sequence[CheckedPart],
    status: dict[int, str],
    shims: list[tuple[int, float]],
) -> Figure:
    """The design as the main report's ray diagram draws it, with every part named below it,
    under arrows for the ways it was moved. A lens or mirror taken as perfect is crossed and says
    NOT CHECKED.

    Parameters
    ----------
    state : OpticalState
        The design.
    parts : sequence of CheckedPart
        What was tried on each part (``tolerance_coverage.checked_parts``).
    status : dict
        By element index, the worst holder status of a part: "must" (its name is red) or "care"
        (orange); others are left out.
    shims : list of (int, float)
        Each shimmed gap's element index (the gap behind it) and the adjustment (± mm) that
        covers 95 % of builds (NaN if not known).
    """
    start, end = state.source_z, state.image_z
    margin = 0.04 * (end - start)
    tallest = max(
        [element.outside_semi_diameter_mm for element in state.lenses]
        + [_reach_mm(e) for e in state.elements if isinstance(e, PlacedMirror)],
        default=10.0,
    )
    low, high = -1.35 * tallest, 1.45 * tallest
    figure = draw_ray_diagram(
        state, trace_fast(state), ranges=((start - margin, end + margin), (low, high))
    )
    axes = figure.axes[0]
    _draw_shims(axes, state, shims, high - low)
    named = [part for part in parts if part.tried or part.bends_light]
    for part in named:
        z, bottom = _place(state, part)
        if part.is_unchecked_optic:
            _mark_unchecked(axes, z, bottom)
    if len(named) <= MOST_NAMED_PARTS:
        _draw_strip(figure, axes, state, named, status)
    return figure


def _reach_mm(mirror: PlacedMirror) -> float:
    return float(np.nanmax(np.abs(mirror_outline_mm(mirror)[1])))


def _place(state: OpticalState, part: CheckedPart) -> tuple[float, float]:
    """Where a part's arrows go: its middle (z) and its lower edge (y), in mm."""
    if part.element_index == SOURCE_INDEX:
        light = state.selected_field
        return state.source_z, -0.5 * getattr(light, "diameter_mm", 0.0)
    if is_body(part.element_index):
        members = assembly_indices(state, first_element(part.element_index))
        parts = [state.elements[member] for member in members]
        reach = max(getattr(each, "outside_semi_diameter_mm", 0.0) for each in parts)
        return 0.5 * (parts[0].z + parts[-1].back_z), -reach
    element = state.elements[part.element_index]
    reach = (
        _reach_mm(element)
        if isinstance(element, PlacedMirror)
        else getattr(element, "outside_semi_diameter_mm", 0.0)
    )
    return 0.5 * (element.z + element.back_z), -reach


def _mark_unchecked(axes, z: float, bottom: float) -> None:
    """A cross just below a part that could spoil the image and was taken as perfect."""
    ten_points_down = offset_copy(axes.transData, axes.figure, y=-10.0, units="points")
    axes.plot(
        [z], [bottom], "x", ms=9, mew=2.2, color=UNCHECKED, transform=ten_points_down, zorder=8
    )


def _draw_arrows(strip, middle: float, part: CheckedPart) -> None:
    """The arrows of one part, side by side above its name: up and down (crossed by one along the
    axis if it was moved that way too), and round."""

    def arrow(tail: tuple[float, float], tip: tuple[float, float], bend: float = 0.0) -> None:
        """One arrow with two heads, between offsets in points from the top of the column."""
        base = strip.transData.transform((middle, ARROWS_LEVEL))
        scale = strip.figure.dpi / 72.0
        ends = [
            strip.transData.inverted().transform(base + scale * np.array(point))
            for point in (tail, tip)
        ]
        strip.annotate(
            "",
            xy=ends[1],
            xytext=ends[0],
            arrowprops=dict(
                arrowstyle="<->",
                color=MOVED,
                lw=1.5,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=9,
                connectionstyle=f"arc3,rad={bend}",
            ),
        )

    if part.tolerance_of("decentre_mm") is not None:
        arrow((-14, -11), (-14, 11))
    if "decentre_z_mm" in part.tried:
        arrow((-25, 0), (-3, 0))
    if part.tolerance_of("tilt_deg") is not None:
        arrow((4, -5), (26, -5), bend=-0.8)


def _draw_strip(
    figure: Figure,
    axes,
    state: OpticalState,
    parts: list[CheckedPart],
    status: dict[int, str],
) -> None:
    """Below the bench, a column for each part: its name and how far it was moved each way, with a
    line up to the part."""
    old_height = figure.get_figheight()
    height = old_height + STRIP_IN
    box = axes.get_position()
    figure.set_figheight(height)
    axes.set_position(
        [
            box.x0,
            (box.y0 * old_height + STRIP_IN) / height,
            box.width,
            box.height * old_height / height,
        ]
    )
    strip = figure.add_axes((box.x0, 0.0, box.width, STRIP_IN / height))
    strip.set_axis_off()
    strip.set_xlim(0.0, len(parts))
    strip.set_ylim(0.0, 1.0)
    size = 8.5 if len(parts) <= 8 else 7.0
    letters = max(int(118 * box.width / len(parts) * 8.5 / size), 8)
    order = sorted(parts, key=lambda part: _place(state, part)[0])
    for column, part in enumerate(order):
        middle = column + 0.5
        colour = STATUS_COLOURS.get(status.get(part.element_index, ""), palette.TEXT)
        if part.is_unchecked_optic:
            colour = UNCHECKED
        else:
            _draw_arrows(strip, middle, part)
        name = textwrap.wrap(part.name, letters)[:2]
        strip.text(
            middle,
            NAMES_LEVEL,
            "\n".join(name),
            color=colour,
            fontsize=size + 0.5,
            fontweight="bold",
            ha="center",
            va="top",
        )
        lines = _amounts(part)
        strip.text(
            middle,
            NAMES_LEVEL - 0.085 * len(name) - 0.015,
            "\n".join(lines),
            color=UNCHECKED if part.is_unchecked_optic else MOVED,
            fontsize=size - 0.5,
            fontweight="bold" if part.is_unchecked_optic else "normal",
            ha="center",
            va="top",
            linespacing=1.25,
        )
        z, _bottom = _place(state, part)
        figure.add_artist(
            ConnectionPatch(
                (z, 0.0),
                (middle, 0.87),
                axes.get_xaxis_transform(),
                strip.transData,
                color=palette.FAINT,
                lw=0.8,
                zorder=0,
            )
        )
    axes.set_xlabel("")
    axes.tick_params(axis="x", labelbottom=False)


def _amounts(part: CheckedPart) -> list[str]:
    """How far a part was moved each way, a line each."""
    if part.is_unchecked_optic:
        return ["NOT CHECKED:", "taken as perfect"]
    lines = []
    for name in ("decentre_mm", "tilt_deg", "turn_deg", "gap_mm", "focal_length_percent"):
        size = part.tolerance_of(name)
        if size is not None:
            amount = tolerance_text(size, _error_of(part, name))
            lines.append(f"{SHORT_WORDS[name]} ±{amount}")
    made = [n for n in ("centre_thickness_mm", "wedge_deg") if part.tolerance_of(n) is not None]
    if made:
        lines.append(" and ".join(SHORT_WORDS[name] for name in made))
    return lines


def _error_of(part: CheckedPart, tolerance_name: str) -> str:
    """An error of this kind that was tried, for its unit (``tolerance_text``)."""
    stem, unit = tolerance_name.rsplit("_", 1)
    return next(error for error in part.tried if error.startswith(stem) and error.endswith(unit))


def _draw_shims(
    axes, state: OpticalState, shims: list[tuple[int, float]], height_mm: float
) -> None:
    """Each shimmed gap bracketed, with how far it must be adjustable."""
    for gap_index, adjustment_mm in shims:
        front, behind = state.elements[gap_index], state.elements[gap_index + 1]
        top = (
            max(
                getattr(front, "outside_semi_diameter_mm", 0.0),
                getattr(behind, "outside_semi_diameter_mm", 0.0),
            )
            + 0.05 * height_mm
        )
        axes.annotate(
            "",
            xy=(front.back_z, top),
            xytext=(behind.z, top),
            arrowprops=dict(arrowstyle="<->", color=STATUS_COLOURS["care"], lw=1.6),
            zorder=7,
        )
        label = (
            "compensator"
            if not np.isfinite(adjustment_mm)
            else f"compensator ±{adjustment_mm:.2f} mm"
        )
        axes.text(
            0.5 * (front.back_z + behind.z),
            top + 0.02 * height_mm,
            label,
            color=STATUS_COLOURS["care"],
            fontsize=9,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=7,
        )


def checked_table_html(parts: Sequence[CheckedPart]) -> str:
    """A row for every part on the bench: how far it was moved each way, what was not tried, and
    which parts were taken as perfect."""
    columns = [
        name
        for name in TOLERANCE_NAMES
        if any(part.tolerance_of(name) is not None or name in part.not_tried for part in parts)
    ]
    head = "".join(f"<th>{COLUMN_WORDS[name]}</th>" for name in columns)
    rows = []
    for part in parts:
        cells = []
        for name in columns:
            size = part.tolerance_of(name)
            if size is not None:
                amount = html.escape(tolerance_text(size, _error_of(part, name)))
                axes = _axes_words(part, name)
                cells.append(f'<td class="tried">✓ ±{amount}{axes}</td>')
            elif name in part.not_tried:
                reason = part.not_tried[name]
                word = "adjusted" if reason == SHIMMED else "not tried"
                kind = "" if reason == SHIMMED else ' class="untried"'
                cells.append(f'<td{kind} title="{html.escape(reason)}">{word}</td>')
            else:
                cells.append("<td>–</td>")
        label = f"<b>{html.escape(part.name)}</b><br>{html.escape(part.kind)}"
        row_class = ""
        if part.is_taken_as_perfect and part.reason:
            if part.is_unchecked_optic:
                row_class = ' class="unchecked"'
            label += f"<br><span>Taken as perfect: {html.escape(part.reason)}</span>"
        rows.append(f"<tr{row_class}><td>{label}</td>{''.join(cells)}</tr>")
    note = (
        "<ul class='notes'><li>✓: moved both ways by up to this much, in every simulated build. "
        "A dash: it means nothing for this part.</li></ul>"
    )
    return (
        '<div class="table-scroll"><table class="data numbers checked-table">'
        f"<thead><tr><th>Part</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        f"{note}"
    )


def _axes_words(part: CheckedPart, tolerance_name: str) -> str:
    """The directions an error was tried in, e.g. " in x, y, z"; "" where there is only one."""
    stem = tolerance_name.rsplit("_", 1)[0]
    axes = [axis for axis in "xyz" if any(e.startswith(f"{stem}_{axis}_") for e in part.tried)]
    if not axes:
        return ""
    word = "about" if tolerance_name in ("tilt_deg", "wedge_deg") else "in"
    return f" <small>{word} {', '.join(axes)}</small>"


def not_checked_words(parts: Sequence[CheckedPart]) -> str:
    """One sentence naming the lenses and mirrors taken as perfect; "" if there is none."""
    names = [part.name for part in parts if part.is_unchecked_optic]
    if not names:
        return ""
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return (
        f"Not checked: {listed} {'was' if len(names) == 1 else 'were'} taken as perfect, so this "
        "report says nothing about how well placed or made "
        f"{'it' if len(names) == 1 else 'they'} must be."
    )


def not_checked_html(parts: Sequence[CheckedPart]) -> str:
    """The warning above the report; "" if every lens and mirror was tried."""
    words = not_checked_words(parts)
    return f'<div class="live-banner not-checked">{html.escape(words)}</div>' if words else ""
