"""The geometry of an off-axis parabola (OAP, #376), in the mirror's own axes.

An OAP (``PlacedMirror`` with ``off_axis_deg`` > 0) is a round piece of a concave paraboloid,
the *parent*, cut away from the parent's axis. Its parent focal length is f_p
(``parent_focal_length_mm``) and its off-axis angle theta (``off_axis_deg``). Light that
arrives along the parent's axis is reflected to the parent focus, at the angle theta to the
axis; the axis of the path meets the face at the point P whose distance from the parent axis
is h = 2 f_p tan(theta / 2), and P is at the reflected focal length
RFL = 2 f_p / (1 + cos theta) from the focus. With ``collimates`` the mirror is used the other
way round: light from the focus arrives along the path and leaves along the parent's axis.

The mirror's own axes (the *local* axes) have their origin at P and are the path's axes in
front of the mirror: z along the light, x and y as on the bench. The face's tangent plane at P
has the unit normal n = sin(theta / 2) t - cos(theta / 2) z, with t = (cos turn, sin turn) the
direction the light turns to, which is the normal of a fold mirror at ``incidence_deg`` =
theta / 2. So the path's axis carries straight on, unfolded, as at a fold mirror: the traced
rays are mirrored through that plane after the reflection (``mirror_optiland``), and
``fold_path`` puts the legs where they are in space.

The *parent* axes are those in which the paraboloid is z = -(x^2 + y^2) / (4 f_p): its
vertex at the origin, its focus at (0, 0, -f_p), as Optiland's conic of radius -2 f_p (the
concave face as light along +z sees it). ``ParentFrame`` holds where they are in the local
axes.

The cut-out (``rim_local``) is a round cylinder of the mirror's diameter about the line
through P parallel to the parent's axis, as vendors make them and as Thorlabs' Zemax files
give the clear aperture (a circle in the parent's transverse plane, decentred to P).

This module has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from raycrafter.core.state import PlacedMirror

# The off-axis angle (degrees) of an OAP: above 0 (on axis, a parabolic mirror) and below the
# angle at which the face would be nearly edge-on to the light.
OFF_AXIS_RANGE_DEG = (0.5, 150.0)
RIM_POINTS = 64
FACE_RINGS = 12  # rings of the face mesh in the 3D view, out to the rim
AHEAD_MM = 1e-9  # a crossing more than this far along a ray is ahead of it


def reflected_focal_length_mm(parent_focal_length_mm: float, off_axis_deg: float) -> float:
    """The reflected focal length (mm) of an OAP: 2 f_p / (1 + cos theta)."""
    return 2.0 * parent_focal_length_mm / (1.0 + math.cos(math.radians(off_axis_deg)))


def parent_focal_length_mm(reflected_focal_length_mm: float, off_axis_deg: float) -> float:
    """The parent focal length (mm) of an OAP of this reflected focal length and angle."""
    return 0.5 * reflected_focal_length_mm * (1.0 + math.cos(math.radians(off_axis_deg)))


def off_axis_distance_mm(parent_focal_length_mm: float, off_axis_deg: float) -> float:
    """How far the point where the path meets the face is from the parent's axis (mm):
    2 f_p tan(theta / 2), the decentre of vendors' Zemax files."""
    return 2.0 * parent_focal_length_mm * math.tan(math.radians(0.5 * off_axis_deg))


@dataclass(frozen=True)
class ParentFrame:
    """Where the parent paraboloid is in the mirror's local axes (module docstring).

    Attributes
    ----------
    vertex : numpy.ndarray
        Shape (3,). The parent's vertex (mm, local axes).
    axes : numpy.ndarray
        Shape (3, 3). Its rows are the parent's x, y and z axes in local axes.
    focal_length_mm : float
        The parent focal length f_p.
    """

    vertex: np.ndarray
    axes: np.ndarray
    focal_length_mm: float

    def to_parent(self, points: np.ndarray) -> np.ndarray:
        """Points (n x 3, local axes) in the parent's axes."""
        return (np.asarray(points, dtype=float) - self.vertex) @ self.axes.T

    def from_parent(self, points: np.ndarray) -> np.ndarray:
        """Points (n x 3, parent axes) in local axes."""
        return np.asarray(points, dtype=float) @ self.axes + self.vertex

    @property
    def hit_point(self) -> np.ndarray:
        """P, where the path's axis meets the face, in the parent's axes."""
        return self.to_parent(np.zeros((1, 3)))[0]


def turn_direction(mirror: PlacedMirror) -> np.ndarray:
    """The unit vector t (local axes) of the direction the light turns to."""
    turn = math.radians(mirror.turn_deg)
    return np.array([math.cos(turn), math.sin(turn), 0.0])


def tangent_normal(mirror: PlacedMirror) -> np.ndarray:
    """The unit normal (local axes) of the face's tangent plane where the axis meets it:
    sin(theta / 2) t - cos(theta / 2) z, the plane the rays are mirrored through."""
    half = math.radians(0.5 * mirror.off_axis_deg)
    return math.sin(half) * turn_direction(mirror) - np.array([0.0, 0.0, math.cos(half)])


def parent_frame(mirror: PlacedMirror) -> ParentFrame:
    """The parent paraboloid of an OAP in its local axes (module docstring)."""
    theta = math.radians(mirror.off_axis_deg)
    focal_mm = mirror.parent_focal_length_mm
    reflected_mm = mirror.focal_length_mm
    along = np.array([0.0, 0.0, 1.0])
    # The reflected direction of the axis: the path's z mirrored in the tangent plane.
    reflected = math.sin(theta) * turn_direction(mirror) - math.cos(theta) * along
    if mirror.collimates:
        towards_focus = reflected  # vertex to focus: the light leaves along the parent axis
        focus = -reflected_mm * along
    else:
        towards_focus = -along  # the light arrives along the parent axis
        focus = reflected_mm * reflected
    vertex = focus - focal_mm * towards_focus
    parent_z = -towards_focus
    # Its x: the path's x (or y, if the axis is near x) made square to the axis, so that a
    # turn in x or y gives the frame a tilt about one axis only (as in a ZMX file).
    helper = np.array([1.0, 0.0, 0.0]) if abs(parent_z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    parent_x = helper - (helper @ parent_z) * parent_z
    parent_x /= np.linalg.norm(parent_x)
    parent_y = np.cross(parent_z, parent_x)
    return ParentFrame(vertex, np.vstack([parent_x, parent_y, parent_z]), focal_mm)


def face_z_mm(frame: ParentFrame, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The local z (mm) of the face on the lines through (x, y) along the local z axis: the
    crossing of the paraboloid nearest the point where the axis meets it (NaN for none)."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    start = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3)
    direction = np.broadcast_to(np.array([0.0, 0.0, 1.0]), start.shape)
    roots = _roots(frame, start, direction)
    nearness = [_squared_length(start + root[:, None] * direction) for root in roots]
    return np.where(nearness[0] <= nearness[1], *roots).reshape(x.shape)


def line_crossing(
    frame: ParentFrame,
    start: np.ndarray,
    direction: np.ndarray,
    rim_radius_mm: float = math.inf,
) -> np.ndarray:
    """The distance along each ray (start + s direction, local axes, n x 3) to where it meets
    the face; NaN where the line misses the paraboloid.

    In parent axes the paraboloid is x^2 + y^2 + 4 f_p z = 0, a quadratic in s with two roots.
    The ray meets the first crossing ahead of it (s > 0) that is inside the rim (within
    ``rim_radius_mm`` of P's line along the parent axis). If none ahead is, a crossing inside
    the rim behind the start is taken, the nearer one: a ray that starts on a plane through P
    (a source plane on the mirror) meets half the face behind that plane, as the unfolded path
    sees it. With neither, the first crossing ahead (outside the rim, so the outline blocks
    it), else the nearer behind.
    """
    start = np.asarray(start, dtype=float)
    direction = np.asarray(direction, dtype=float)
    roots = np.column_stack(_roots(frame, start, direction))  # n x 2, NaN where none
    hit = frame.hit_point
    inside = np.zeros(roots.shape, dtype=bool)
    for column in range(2):
        points = frame.to_parent(start + np.nan_to_num(roots[:, column])[:, None] * direction)
        reach = np.hypot(points[:, 0] - hit[0], points[:, 1] - hit[1])
        inside[:, column] = np.isfinite(roots[:, column]) & (reach <= rim_radius_mm)
    ahead = np.isfinite(roots) & (roots > AHEAD_MM)
    behind = np.isfinite(roots) & ~ahead
    choices = [
        np.where(ahead & inside, roots, np.inf).min(axis=1),
        np.where(behind & inside, roots, -np.inf).max(axis=1),
        np.where(ahead, roots, np.inf).min(axis=1),
        np.where(behind, roots, -np.inf).max(axis=1),
    ]
    result = np.full(len(roots), np.nan)
    for choice in reversed(choices):  # the first rule that gives a crossing wins
        result = np.where(np.isfinite(choice), choice, result)
    return result


def _roots(
    frame: ParentFrame, start: np.ndarray, direction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Both roots s of the line start + s direction (local axes) with the paraboloid
    (numerically stable form; a single root, and NaN, where the quadratic is linear)."""
    point = frame.to_parent(start)
    heading = np.asarray(direction, dtype=float) @ frame.axes.T
    four_f = 4.0 * frame.focal_length_mm
    a = heading[:, 0] ** 2 + heading[:, 1] ** 2
    b = 2.0 * (point[:, 0] * heading[:, 0] + point[:, 1] * heading[:, 1]) + four_f * heading[:, 2]
    c = point[:, 0] ** 2 + point[:, 1] ** 2 + four_f * point[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        discriminant = b * b - 4.0 * a * c
        root = np.sqrt(np.where(discriminant >= 0.0, discriminant, np.nan))
        q = -0.5 * (b + np.copysign(root, b))
        linear = np.abs(a) <= 1e-12 * np.maximum(np.abs(b), 1e-300)
        first = np.where(linear, -c / b, q / a)
        second = np.where(linear, np.nan, c / q)
    return first, second


def _squared_length(vectors: np.ndarray) -> np.ndarray:
    lengths = np.einsum("ij,ij->i", vectors, vectors)
    return np.where(np.isfinite(lengths), lengths, np.inf)


def surface_normal(frame: ParentFrame, points: np.ndarray) -> np.ndarray:
    """The unit normals (local axes, n x 3) of the face at points on it (local axes)."""
    point = frame.to_parent(points)
    gradient = np.column_stack(
        [
            point[:, 0] / (2.0 * frame.focal_length_mm),
            point[:, 1] / (2.0 * frame.focal_length_mm),
            np.ones(len(point)),
        ]
    )
    gradient /= np.linalg.norm(gradient, axis=1)[:, None]
    return gradient @ frame.axes


def rim_local(mirror: PlacedMirror, count: int = RIM_POINTS) -> np.ndarray:
    """The real face's rim (local axes, (count + 1) x 3, closed): where the round cylinder of
    the mirror's diameter about P's line along the parent axis meets the paraboloid."""
    frame = parent_frame(mirror)
    angle = np.linspace(0.0, 2.0 * np.pi, count + 1)
    return frame.from_parent(_on_face(frame, mirror.half_width_mm, angle))


def face_grid_local(
    mirror: PlacedMirror, rings: int = FACE_RINGS, count: int = RIM_POINTS
) -> np.ndarray:
    """Points of the real face (local axes): ``rings`` + 1 rings (the first the centre P) of
    ``count`` points each, out to the rim; shape (rings + 1, count, 3)."""
    frame = parent_frame(mirror)
    angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.stack(
        [
            frame.from_parent(_on_face(frame, mirror.half_width_mm * ring / rings, angle))
            for ring in range(rings + 1)
        ]
    )


def _on_face(frame: ParentFrame, radius_mm: float, angle: np.ndarray) -> np.ndarray:
    """Points of the paraboloid (parent axes) on the circle of this radius about P, seen
    along the parent's axis."""
    centre = frame.hit_point
    x = centre[0] + radius_mm * np.cos(angle)
    y = centre[1] + radius_mm * np.sin(angle)
    return np.column_stack([x, y, -(x * x + y * y) / (4.0 * frame.focal_length_mm)])


def unfolded(mirror: PlacedMirror, points: np.ndarray) -> np.ndarray:
    """Points (local axes, n x 3) mirrored through the tangent plane at P: where the unfolded
    path sees them (and where the traced rays are recorded on the face)."""
    normal = tangent_normal(mirror)
    points = np.asarray(points, dtype=float)
    return points - 2.0 * (points @ normal)[:, None] * normal


def stop_radius_mm(mirror: PlacedMirror) -> float:
    """The radius (mm) of the disc the fields fill when the OAP is the stop (#406).

    The stop of an OAP is a disc across the path at P, centred on the axis, as a Zemax file
    holds it (a flat stop surface at P); the rim (``rim_local``) trims what falls outside
    the face. For a focusing OAP the light arrives along the parent's axis, and the rim seen
    along it is the circle of the mirror's radius: the disc is that circle. A collimating
    OAP is met by light from the focus, which sees the rim as an off-centre ellipse in the
    plane at P (the rim is a plane curve, and seen from a point a plane curve is a conic):
    the disc is the smallest about the axis that holds it, so that the whole face is lit.
    Rays inside the disc but outside the rim are cut by the rim: about 28% of an on-axis
    point's at 90 degrees, by design. The numbers the stop sets (``stop.filled_stop``: a
    point's "set by stop" NA, a beam's diameter) describe the disc, not the light the face
    takes. The disc assumes the light comes from the focus (a focusing OAP's: from
    infinity, along the parent's axis); from elsewhere the rim is seen otherwise, and the
    disc may leave part of the face unlit or cut more.
    """
    if not mirror.collimates:
        return mirror.half_width_mm
    return _rim_seen_from_focus_mm(
        mirror.focal_length_mm, mirror.off_axis_deg, mirror.half_width_mm
    )


@functools.lru_cache(maxsize=64)
def _rim_seen_from_focus_mm(
    reflected_mm: float, off_axis_deg: float, half_width_mm: float
) -> float:
    """How far from the axis (mm) the rim of a collimating OAP reaches in the plane across the
    path at P, seen from the focus, ``reflected_mm`` in front of P (``stop_radius_mm``)."""
    mirror = PlacedMirror(
        z=0.0,
        incidence_deg=0.5 * off_axis_deg,
        turn_deg=0.0,
        radius_mm=2.0 * parent_focal_length_mm(reflected_mm, off_axis_deg),
        conic=-1.0,
        diameter_mm=2.0 * half_width_mm,
        off_axis_deg=off_axis_deg,
        collimates=True,
    )
    frame = parent_frame(mirror)

    def squared_reach(angle: np.ndarray) -> np.ndarray:
        rim = frame.from_parent(_on_face(frame, half_width_mm, angle))
        seen = rim[:, :2] * (reflected_mm / (reflected_mm + rim[:, 2]))[:, None]
        return np.sum(seen * seen, axis=1)

    # The farthest of many points round the rim, then the top of the parabola through it and
    # its neighbours, which leaves an error far below a nanometre.
    step = 2.0 * np.pi / 4096
    angles = np.arange(4096) * step
    best = angles[int(np.argmax(squared_reach(angles)))]
    before, middle, after = squared_reach(np.array([best - step, best, best + step]))
    curvature = before - 2.0 * middle + after
    shift = 0.5 * (before - after) / curvature if curvature < 0.0 else 0.0
    return math.sqrt(float(squared_reach(np.array([best + shift * step]))[0]))


def parent_axis_direction(mirror: PlacedMirror) -> np.ndarray:
    """The parent's axis (local axes): the unit vector from the vertex away from the face,
    towards the focus side."""
    return -parent_frame(mirror).axes[2]


def face_depth_range_mm(mirror: PlacedMirror) -> tuple[float, float]:
    """The lowest and highest parent z (mm) of the face: at its points furthest from and
    nearest to the parent's axis (0 if the cut-out holds the parent's vertex). Its back is
    made across the parent's axis behind the highest (``scene``, ``step_export``)."""
    frame = parent_frame(mirror)
    distance_mm = float(np.hypot(*frame.hit_point[:2]))
    radius_mm = mirror.half_width_mm
    nearest_mm = max(distance_mm - radius_mm, 0.0)
    furthest_mm = distance_mm + radius_mm
    scale = 4.0 * frame.focal_length_mm
    return -(furthest_mm**2) / scale, -(nearest_mm**2) / scale
