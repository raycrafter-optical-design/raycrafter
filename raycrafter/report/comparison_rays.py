"""The comparison page's row of ray diagrams: each across its card, all at one scale.

The report's side view is drawn for a wide page and shows the whole axis, so at a quarter of the
width its lenses cannot be made out. Here every design starts a little before its first element
(the scan mirror, where it has one), all are drawn at the same mm per inch, and the figure is as
high as that needs. A long bench would then be a strip, so its heights are drawn larger than its
lengths, by the same factor for every design, and the row says so; a very long one goes one design
under the other, each as wide as the page, so that its lenses can still be made out. No lens has
its name stamped on it: the column is headed by it. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from raycrafter.core import analysis
from raycrafter.core.mirror_tags import mirror_tags
from raycrafter.core.scattered_paths import ScatteredPaths
from raycrafter.core.section_view import drawn_state
from raycrafter.core.state import OpticalState
from raycrafter.report import ray_diagram_figures

LEFT_IN, RIGHT_IN, BOTTOM_IN, TOP_IN = 0.56, 0.16, 0.42, 0.06  # the margins round the axes
LEAST_HEIGHT_IN = 1.3  # of the axes: lower than this, the lenses cannot be made out
# With more of the axis than this to an inch, lenses are thin bars: the diagrams then go one under
# the other, each as wide as the page.
MOST_MM_PER_IN = 150.0
ROOM_SHARE, LEAST_ROOM_MM = 0.04, 4.0  # of the drawn length, before and behind the design
HEADROOM = 1.12  # over the tallest element
TAG_IN = 0.24  # over that, for the "image" tag
HALF_TAG_IN = 0.24  # half the "image" tag's width, which stands on the image plane
HALF_MIRROR_TAG_IN = 0.36  # half a mirror's tag ("resonant"): room for it beside the first lens


def ray_diagram_row(
    states: list[OpticalState],
    section: str,
    column_in: float,
    page_in: float,
    scattered: Sequence[ScatteredPaths | None] | None = None,
) -> tuple[list[Figure], str, bool]:
    """Every design's ray diagram in ``section``, what the row says of its scale ("" if heights
    and lengths are drawn alike), and True if the figures are as wide as the page (``page_in``),
    one under the other, and not ``column_in`` wide side by side (module docstring). ``scattered``:
    each design's light of a tissue phantom, drawn under its rays."""
    traces = [analysis.trace_fast(state, fan_along=section) for state in states]
    extents = [_extent(state, trace, section) for state, trace in zip(states, traces, strict=True)]
    tagged = any(mirror_tags(state, section) for state in states)
    tag_in = HALF_MIRROR_TAG_IN if tagged else 0.0
    stacked = (
        _scale(extents, column_in, tag_in)[1] / (column_in - LEFT_IN - RIGHT_IN) > MOST_MM_PER_IN
    )
    width_in = page_in if stacked else column_in
    starts, length, height_in, stretch, half = _scale(extents, width_in, tag_in)
    size = (width_in, height_in + BOTTOM_IN + TOP_IN)
    margins = {
        "left": LEFT_IN / size[0],
        "right": 1.0 - RIGHT_IN / size[0],
        "bottom": BOTTOM_IN / size[1],
        "top": 1.0 - TOP_IN / size[1],
    }
    drawn = []
    light = [None] * len(states) if scattered is None else scattered
    for state, trace, start, paths in zip(states, traces, starts, light, strict=True):
        figure = ray_diagram_figures.draw_ray_diagram(
            state,
            trace,
            ranges=((start, start + length), (-half, half)),
            scattered=paths,
            section=section,
            size=size,
            margins=margins,
            stamps=False,
        )
        figure.axes[0].yaxis.set_major_locator(MaxNLocator(3))
        drawn.append(figure)
    note = "" if stretch < 1.05 else f"Heights are drawn {stretch:.1f} times larger than lengths."
    return drawn, note, stacked


def _scale(
    extents: list[tuple[float, float, float]], width_in: float, before_in: float = 0.0
) -> tuple[list[float], float, float, float, float]:
    """For figures ``width_in`` wide of designs with these extents (``_extent``): where each
    starts, the length they all show (mm), the height of the axes (inches), how many times larger
    heights are drawn than lengths, and the height shown above the axis (mm). ``before_in``: the
    least room before the first part, for a mirror's tag."""
    axes_width_in = width_in - LEFT_IN - RIGHT_IN
    longest = max(end - start for start, end, _half in extents)
    room = max(ROOM_SHARE * longest, LEAST_ROOM_MM)
    # Behind the image plane, its tag needs half its width
    tags_in = before_in + HALF_TAG_IN
    mm_of_tags = longest / (axes_width_in - tags_in)  # mm to the inch beside them
    before = max(room, before_in * mm_of_tags)
    behind = max(room, HALF_TAG_IN * mm_of_tags)
    starts = [start - before for start, _end, _half in extents]
    length = before + longest + behind
    tallest = HEADROOM * max(half for _start, _end, half in extents)
    mm_per_in = length / axes_width_in
    true_height_in = 2.0 * tallest / mm_per_in + TAG_IN
    height_in = max(true_height_in, LEAST_HEIGHT_IN)
    stretch = (height_in - TAG_IN) / (true_height_in - TAG_IN)
    half = tallest + TAG_IN * mm_per_in / stretch  # in mm, what the axes show above the axis
    return starts, length, height_in, stretch, half


def _extent(state: OpticalState, trace, section: str) -> tuple[float, float, float]:
    """Where the design starts and ends along the axis and how far from it its parts reach (mm),
    from what the side view draws of its elements, its image plane and its detector."""
    figure = ray_diagram_figures.draw_ray_diagram(state, trace, section=section, stamps=False)
    axes = figure.axes[0]
    z_values, heights = [], [0.0]
    for artist in [*axes.lines, *axes.patches, *axes.collections]:
        if not (artist.get_gid() or "").startswith("element-"):
            continue
        if isinstance(artist, Line2D):
            points = artist.get_xydata()
        elif isinstance(artist, Patch):  # a rectangle's path is a unit square until placed
            placed = artist.get_patch_transform()
            points = placed.transform(artist.get_path().vertices)
        else:
            points = np.concatenate([path.vertices for path in artist.get_paths()])
        points = np.asarray(points, dtype=float)
        points = points[np.isfinite(points).all(axis=1)]
        z_values += points[:, 0].tolist()
        heights += np.abs(points[:, 1]).tolist()
    drawn = drawn_state(state, section)
    start = min(z_values, default=drawn.source_z)
    end = max([drawn.image_z, *z_values])
    if drawn.detector is not None:
        heights.append(drawn.detector.half_height_mm)
    return start, end, max(heights)
