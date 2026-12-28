"""Where a side view's tags go: beside what they name, never over another tag, the light or a lens.

``place_tag`` is called once everything else is drawn. It tries places above and below the element,
nearest first, then to the sides and further out, and takes the first that is clear of everything on
the axes. A tag that had to go further out is joined to its element by a thin leader line. If no
place is clear (a crowded bench), the one over the least is taken, tags counting most.

A tag's place is kept in points from its element, so it stays beside it if the axes change size.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

FONT_SIZE = 9.0
CLEAR_PT = 4.0  # from the element to a tag right beside it, and round every tag
STEP_PT = 9.0  # between one try and the next further out
STEPS = 9
LEADER_FROM_PT = 9.0  # a tag further out than this gets a leader line
TAG_COST, LINE_COST, BODY_COST = 1000.0, 10.0, 5.0  # of covering a tag, a line, a filled body


def crosses(box: Bbox, points: np.ndarray) -> bool:
    """True if the line through ``points`` (n, 2) has a part in ``box``; a NaN point is a gap."""
    if len(points) < 2:
        return False
    start, step = points[:-1], np.diff(points, axis=0)
    low = np.array([box.x0, box.y0])
    high = np.array([box.x1, box.y1])
    with np.errstate(divide="ignore", invalid="ignore"):
        first, second = (low - start) / step, (high - start) / step
    enter, leave = np.fmin(first, second), np.fmax(first, second)
    still = step == 0.0  # along one of the box's sides: in its range all the way, or never
    inside = (start >= low) & (start <= high)
    enter = np.where(still, np.where(inside, -np.inf, np.inf), enter)
    leave = np.where(still, np.where(inside, np.inf, -np.inf), leave)
    enters = np.maximum(enter.max(axis=1), 0.0)
    leaves = np.minimum(leave.min(axis=1), 1.0)
    return bool(np.any(np.isfinite(step).all(axis=1) & (enters <= leaves)))


class DrawnThings:
    """What is on the axes, in pixels: the tags, the lines (rays, edges, planes) and the bodies."""

    def __init__(self, axes, renderer, ignored: tuple = ()) -> None:
        self.tags = [
            tag_box(text, renderer) for text in axes.texts if text.get_visible() and text.get_text()
        ]
        self.lines = [
            line.get_transform().transform(np.column_stack(line.get_data()).astype(float))
            for line in axes.lines
            if line not in ignored and line.get_visible()
        ]
        self.bodies = [
            patch.get_window_extent(renderer)
            for patch in axes.patches
            if isinstance(patch, Patch) and patch.get_facecolor()[3] > 0.0
        ]

    def cost(self, box: Bbox) -> float:
        """How bad it is to put a tag at ``box``; 0 if it is clear of everything."""
        return (
            TAG_COST * sum(box.overlaps(each) for each in self.tags)
            + LINE_COST * sum(crosses(box, each) for each in self.lines)
            + BODY_COST * sum(box.overlaps(each) for each in self.bodies)
        )


def tag_box(text: Text, renderer) -> Bbox:
    """The pixels a tag takes, its coloured box included."""
    if isinstance(text, Annotation):
        text.update_positions(renderer)
    box = Text.get_window_extent(text, renderer)  # an annotation's own would count its leader
    patch = text.get_bbox_patch()
    if patch is None:
        return box
    text.update_bbox_position_size(renderer)  # else only drawing the figure puts it in place
    return Bbox.union([box, patch.get_window_extent(renderer)])


def place_tag(
    axes, text: str, z_mm: float, extent_mm: tuple[float, float], colour: str, ignored: tuple = ()
) -> None:
    """Put a tag by an element.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        The side view, everything else drawn and its limits set.
    text : str
        The tag.
    z_mm : float
        Where the element is along the axis.
    extent_mm : tuple of float
        The lowest and highest point of the element as drawn (mm).
    colour : str
        The tag's box, as the element is drawn.
    ignored : tuple
        Lines a tag may cover (the optical axis).
    """
    renderer = FigureCanvasAgg(axes.figure).get_renderer()  # to measure the text
    pixels_per_pt = axes.figure.dpi / 72.0
    drawn = DrawnThings(axes, renderer, ignored)
    tag = axes.annotate(
        text,
        xy=(z_mm, extent_mm[1]),
        xytext=(0.0, CLEAR_PT),
        textcoords="offset points",
        color="white",
        fontsize=FONT_SIZE,
        ha="center",
        va="bottom",
        zorder=6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": colour, "edgecolor": "none"},
        arrowprops={"arrowstyle": "-", "color": colour, "linewidth": 0.9, "shrinkA": 0.0,
                    "shrinkB": 1.0},
    )  # fmt: skip
    tag.arrow_patch.set_visible(False)
    size = tag_box(tag, renderer)
    width_pt = size.width / pixels_per_pt
    view = axes.get_window_extent(renderer)
    best: tuple[float, float, float, bool] | None = None
    for step in range(STEPS):
        out_pt = CLEAR_PT + step * STEP_PT
        for sideways_pt in (0.0, -0.3 * width_pt, 0.3 * width_pt, -0.6 * width_pt, 0.6 * width_pt):
            for above in (True, False):
                box = _box_at(axes, size, z_mm, extent_mm, sideways_pt, out_pt, above)
                if not (view.x0 <= box.x0 and box.x1 <= view.x1):
                    continue
                if not (view.y0 <= box.y0 and box.y1 <= view.y1):
                    continue
                cost = drawn.cost(box) + 0.1 * step + 0.02 * abs(sideways_pt) / width_pt
                if best is None or cost < best[0]:
                    best = (cost, sideways_pt, out_pt, above)
        if best is not None and best[0] < BODY_COST:
            break  # clear, and nothing further out is better
    if best is None:
        return  # no room in the view at all: left where it is
    _cost, sideways_pt, out_pt, above = best
    tag.xy = (z_mm, extent_mm[1] if above else extent_mm[0])
    tag.set_position((sideways_pt, out_pt if above else -out_pt))
    tag.set_verticalalignment("bottom" if above else "top")
    tag.arrow_patch.set_visible(out_pt >= LEADER_FROM_PT)


def _box_at(
    axes,
    size: Bbox,
    z_mm: float,
    extent_mm: tuple[float, float],
    sideways_pt: float,
    out_pt: float,
    above: bool,
) -> Bbox:
    """The pixels a tag of ``size`` takes at a place, with a little room round it."""
    pixels_per_pt = axes.figure.dpi / 72.0
    room = 0.5 * CLEAR_PT * pixels_per_pt
    x, y = axes.transData.transform((z_mm, extent_mm[1] if above else extent_mm[0]))
    x += sideways_pt * pixels_per_pt
    edge = y + (1.0 if above else -1.0) * (out_pt * pixels_per_pt - room)
    low, high = (edge, edge + size.height + room) if above else (edge - size.height - room, edge)
    return Bbox.from_extents(x - 0.5 * size.width - room, low, x + 0.5 * size.width + room, high)
