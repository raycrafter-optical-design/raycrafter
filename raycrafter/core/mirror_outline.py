"""A flat mirror's polygon outline (#451): its checks, its clip test and its rim.

A scanner's mirror plate is a polygon (a rectangle with cut corners, say), measured from the
vendor's CAD (``lenscatalog.scanners``). ``PlacedMirror.outline_mm`` holds its vertices for
``MirrorShape.POLYGON``.

The axes. The vertices are ``(u, v)`` pairs in mm in the face's own axes, the ones
``fold_mirrors.face_axes`` returns and ``optic_apertures.face_outline`` clips in: ``u`` runs
across the tilt (along the line a scanning mirror turns about, so along its shaft), ``v``
along the tilt, positive towards the side the light turns to; the origin is where the path's
axis meets the face at rest. A ``RECTANGLE`` of width w and length l is therefore the polygon
(+-w/2, +-l/2). The face's axes are right-handed with the normal on the side the unfolded light
goes on to, so seen from the light's side (the front) they run clockwise: a catalogue outline
(counter-clockwise seen from the front, ``u x v`` the outward normal) takes ``v`` negated, or
``u``, to be written here. The vertices may run either way round, and the polygon need not be
centred on the origin.

Only convex outlines are accepted (every catalogue outline is), so a point is inside if it is
on the inner side of every edge: a test that is vectorised over the points (``contains``) and
costs a few array operations, as a rectangle's does.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

MIN_VERTICES = 3
# A polygon whose area is below this has no outline (mm^2).
MIN_AREA_MM2 = 1e-9
# A turn at a corner smaller than this (radians) is no corner: the vertex lies on its edge.
FLAT_CORNER_RAD = 1e-9


def check_polygon(vertices: Sequence[Sequence[float]]) -> tuple[tuple[float, float], ...]:
    """The vertices as a tuple of float pairs, if they make a convex polygon with an area.

    Parameters
    ----------
    vertices : sequence of (u, v)
        The corners in order, either way round (mm, in the face's axes: module docstring).

    Raises
    ------
    ValueError
        With the reason, if there are fewer than 3 vertices or a vertex is not a pair of finite
        numbers, if the polygon has no area, or if it is not convex (it turns both ways, or
        winds more than once, like a star).
    """
    try:
        points = tuple((float(u), float(v)) for u, v in vertices)
    except (TypeError, ValueError):
        raise ValueError(
            f"A polygon outline is a list of (u, v) pairs of numbers, not {vertices!r}"
        ) from None
    if len(points) < MIN_VERTICES:
        raise ValueError(f"A polygon outline needs at least 3 vertices, not {len(points)}")
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError("A polygon outline's vertices must be finite numbers of mm")
    area_mm2 = signed_area_mm2(points)
    if abs(area_mm2) < MIN_AREA_MM2:
        raise ValueError("A polygon outline has no area: its vertices lie on one line")
    sense = 1.0 if area_mm2 > 0.0 else -1.0
    corners = [point for index, point in enumerate(points) if point != points[index - 1]]
    total_turn_rad = 0.0
    for index in range(len(corners)):
        before, corner, after = (corners[(index + step) % len(corners)] for step in (-1, 0, 1))
        edge_in = (corner[0] - before[0], corner[1] - before[1])
        edge_out = (after[0] - corner[0], after[1] - corner[1])
        cross = edge_in[0] * edge_out[1] - edge_in[1] * edge_out[0]
        dot = edge_in[0] * edge_out[0] + edge_in[1] * edge_out[1]
        turn_rad = math.atan2(sense * cross, dot)
        if turn_rad < -FLAT_CORNER_RAD:
            raise ValueError(
                f"A polygon outline must be convex: vertex {index + 1} {corner} turns the "
                "other way from the rest"
            )
        total_turn_rad += turn_rad
    if abs(total_turn_rad - 2.0 * math.pi) > 1e-6:  # a star or a loop winds more than once
        raise ValueError("A polygon outline must be convex: its edges cross or wind round twice")
    return points


def signed_area_mm2(vertices: Sequence[Sequence[float]]) -> float:
    """The polygon's area (mm^2), positive if its vertices run counter-clockwise in (u, v)."""
    points = np.asarray(vertices, dtype=float)
    following = np.roll(points, -1, axis=0)
    return 0.5 * float(np.sum(points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]))


def half_extents_mm(vertices: Sequence[Sequence[float]]) -> tuple[float, float]:
    """How far the polygon reaches from the origin across the tilt (u) and along it (v), mm:
    the half sides of the smallest origin-centred rectangle that holds it."""
    points = np.abs(np.asarray(vertices, dtype=float))
    return float(points[:, 0].max()), float(points[:, 1].max())


def rim_uv_mm(vertices: Sequence[Sequence[float]]) -> np.ndarray:
    """The outline as a closed ring: n + 1 x 2 points (u, v), the first repeated at the end."""
    points = np.asarray(vertices, dtype=float)
    return np.vstack([points, points[:1]])


class ConvexOutline:
    """Tests points against a convex polygon, many at once (a trace's rays, every time).

    The edges are worked out once. A point is inside if its distance from every edge's line,
    measured towards the inside, is at least ``-tolerance_mm``: a point on an edge, or a
    rounding error outside it, is inside (``optic_apertures.RIM_TOLERANCE_MM``).

    Parameters
    ----------
    vertices : sequence of (u, v)
        A convex polygon, as ``check_polygon`` accepts.
    tolerance_mm : float
        How far outside an edge still counts as inside.
    """

    def __init__(self, vertices: Sequence[Sequence[float]], tolerance_mm: float = 0.0) -> None:
        points = np.asarray(check_polygon(vertices), dtype=float)
        if signed_area_mm2(points) < 0.0:
            points = points[::-1]  # counter-clockwise, so that the inside is to the left
        edges = np.roll(points, -1, axis=0) - points
        length = np.hypot(edges[:, 0], edges[:, 1])
        real = length > 0.0  # a repeated vertex has no edge
        points, edges, length = points[real], edges[real], length[real]
        # Each edge's inward unit normal (the left of its direction) and its offset: a point is
        # inside it if  normal . point - offset  is not below -tolerance.
        self.normals = np.column_stack([-edges[:, 1], edges[:, 0]]) / length[:, None]
        self.offsets = np.sum(self.normals * points, axis=1)
        self.tolerance_mm = float(tolerance_mm)

    def contains(self, u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
        """True for each point (u, v in mm; any shape) inside the polygon, to the tolerance."""
        u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        # (points, edges) distances inside each edge; NaN (a ray that missed) is outside.
        inside_each = (
            u[..., None] * self.normals[:, 0] + v[..., None] * self.normals[:, 1] - self.offsets
            >= -self.tolerance_mm
        )
        return np.all(inside_each, axis=-1)
