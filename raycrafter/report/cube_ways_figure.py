"""The light a beam splitter cube sends the other way, on the report's side view (#592).

The same stubs, arrows and percentages as the window's (``raycrafter.gui.cube_ways_marks``), from the
same calculation (``raycrafter.core.cube_ways``), drawn with matplotlib.
"""

from __future__ import annotations

from collections.abc import Sequence

from raycrafter import palette
from raycrafter.core.analysis import RayPaths
from raycrafter.core.cube_ways import (
    AWAY,
    CubeWaysDrawing,
    cube_ways,
    strength,
    ways_drawing,
)
from raycrafter.core.state import OpticalState

FONT_SIZE = 8.0
GAP_MM = 1.5  # between words and what they are beside
WORDS_WIDTH_MM = 12.0  # what "100%" takes at the scale of an ordinary bench
ABOVE_LENSES, UNDER_LABELS = 4.5, 5.8  # zorder of the stubs and of the words


def draw_cube_ways(
    axes,
    state: OpticalState,
    field_paths: list[RayPaths],
    alpha: float,
    colours: Sequence[str],
) -> None:
    """Draw what leaves each cube the other way, and the share going each way.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        The side view, in mm, its limits already set.
    state : OpticalState
        The bench.
    field_paths : list of RayPaths
        The rays drawn, for each field.
    alpha : float
        The opacity of the fields' rays, less than 1 while a teaching overlay fades them.
    colours : sequence of str
        The colour of each field's rays.
    """
    for drawing in ways_drawing(state, cube_ways(state), field_paths):
        shares = drawing.ways.field_shares
        for lines, colour, share in zip(drawing.lines, colours, shares):
            for z, y in lines:
                axes.plot(
                    z,
                    y,
                    color=colour,
                    linewidth=1.0,
                    linestyle=(0, (4.0, 3.0)),
                    alpha=alpha * strength(share),
                    zorder=ABOVE_LENSES,
                )
        selected = state.selected_field_index
        strong = alpha * strength(shares[selected])
        if strong > 0.0:
            _draw_direction(axes, drawing, colours[selected], strong)
        _draw_words(axes, state, drawing)


def _draw_direction(axes, drawing: CubeWaysDrawing, colour: str, alpha: float) -> None:
    """The arrow at the end of the stub, or the ring for light that leaves the page."""
    if drawing.aside is None:
        z, y = drawing.centre
        axes.plot(z, y, "o", ms=8, mfc=palette.PAPER, mec=colour, zorder=UNDER_LABELS)
        inner = "x" if drawing.out_of_page == AWAY else "."
        axes.plot(z, y, inner, ms=5, color=colour, zorder=UNDER_LABELS)
        return
    (_z0, z), (y0, y) = drawing.aside
    marker = "^" if y > y0 else "v"
    axes.plot(z, y, marker, ms=5, color=colour, alpha=alpha, mec="none", zorder=ABOVE_LENSES)


def _draw_words(axes, state: OpticalState, drawing: CubeWaysDrawing) -> None:
    """The two percentages: beside the end of the stub, and behind the cube on the other side of
    the light, or above its corner where the next element leaves no room."""
    style = dict(
        fontsize=FONT_SIZE,
        fontweight="semibold",
        color=palette.TEXT,
        zorder=UNDER_LABELS,
        bbox={"boxstyle": "round,pad=0.1", "facecolor": palette.PAPER, "edgecolor": "none"},
    )
    centre_z, centre_y = drawing.centre
    half_mm = drawing.half_cube_mm
    if drawing.aside is None:
        up = 1.0
        axes.text(
            centre_z, 4.0 * GAP_MM, drawing.ways.aside_text, ha="center", va="bottom", **style
        )
    else:
        (_z0, end_z), (start_y, end_y) = drawing.aside
        up = -1.0 if end_y > start_y else 1.0  # the side the stub is not on
        axes.text(
            end_z + drawing.half_width_mm + GAP_MM,
            end_y,
            drawing.ways.aside_text,
            ha="left",
            va="top" if up < 0.0 else "bottom",
            **style,
        )
    index = drawing.ways.element_index
    behind = [each.z for each in state.elements[index + 1 :]] + [state.image_z]
    back_z = centre_z + half_mm
    has_room = min(behind) - back_z > WORDS_WIDTH_MM
    axes.text(
        back_z + GAP_MM if has_room else back_z,
        centre_y + up * ((drawing.half_width_mm if has_room else half_mm) + GAP_MM),
        drawing.ways.ahead_text,
        ha="left" if has_room else "center",
        va="bottom" if up > 0.0 else "top",
        **style,
    )
