"""How the side view's rays are styled: their colour, width and smoothness.

Qt paints antialiased lines of any width but 1 px far more slowly (tens of times, for many
rays), and rays are repainted on every drag event. So rays are drawn without antialiasing
while the design is changing, and antialiased once it has settled (see
``SideView.set_rays_settled``). With up to MAX_ALWAYS_SMOOTH_RAYS the cost is small, so
they are always antialiased and do not change their look. With more than
MAX_SMOOTH_THICK_RAYS even the settled repaint (and each later one, e.g. as the pointer
moves over a lens) would stall the window, so then settled rays are 1 px wide, and
highlighted ones stay without antialiasing.
"""

from __future__ import annotations

import pyqtgraph as pg

from raycrafter.palette import FADED_RAY_ALPHA

RAY_WIDTH_PX = 1.3
HIGHLIGHTED_RAY_WIDTH_PX = 3.0  # the rays of the field selected in the bench viewer
THIN_RAY_WIDTH_PX = 1.0  # settled rays when there are too many to antialias when thicker
MAX_ALWAYS_SMOOTH_RAYS = 15  # in total, over all fields
MAX_SMOOTH_THICK_RAYS = 50  # in total, over all fields


def style_ray_curves(
    curves: list[pg.PlotCurveItem],
    colours: list[str],
    highlighted_indices: tuple[int | None, ...],
    ray_total: int,
    settled: bool,
    faded: bool = False,
) -> None:
    """Draw each field's rays in its colour, thicker (and on top) if highlighted.

    Parameters
    ----------
    curves : list of pg.PlotCurveItem
        One per field.
    colours : list of str
        Each field's hex colour.
    highlighted_indices : tuple of int or None
        The fields to draw thick (None entries are ignored).
    ray_total : int
        How many rays are drawn in all, which decides how smoothly (see above).
    settled : bool
        True once the design has stopped changing.
    faded : bool
        True to draw them pale, as while the teaching overlays are shown.
    """
    smooth = settled or ray_total <= MAX_ALWAYS_SMOOTH_RAYS
    too_many_to_thicken = ray_total > MAX_SMOOTH_THICK_RAYS
    for index, (colour, curve) in enumerate(zip(colours, curves)):
        highlighted = index in highlighted_indices
        width = HIGHLIGHTED_RAY_WIDTH_PX if highlighted else RAY_WIDTH_PX
        antialiased = smooth
        if smooth and too_many_to_thicken:
            if highlighted:
                antialiased = False
            else:
                width = THIN_RAY_WIDTH_PX
        curve.opts["antialias"] = antialiased
        pen_colour = pg.mkColor(colour)
        if faded:
            pen_colour.setAlphaF(FADED_RAY_ALPHA)
        curve.setPen(pg.mkPen(pen_colour, width=width))
        curve.setZValue(1 if highlighted else 0)
