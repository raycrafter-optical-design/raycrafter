"""The first scanner's face as the beam sees it: its outline, and what of a beam it takes (#507).

A laser that overfills a scanner is cut by the face, foreshortened by the angle it is met at.
``raycrafter.core.scanners`` asks here for that shape: where a turned face's corners are as the
beam sees them (``corners_seen_mm``), the share of the beam's power that falls on it
(``power_on_face``, ``power_within``), and the ellipse to launch the rays over
(``launch_ellipse``) so that every corner is lit.

Points are (across, along) pairs in mm from the beam's centre, on a plane across the beam:
``across`` the tilt of the mirror and ``along`` it, the side the light turns to being positive.
An outline (``SeenOutline`` of a face with corners, ``SeenEllipse``) is convex, and holds the beam's
centre.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FACE_DIRECTIONS = 720  # directions round the beam's centre in ``power_within``
# A point this far outside an edge is still on the face: far more than rounding, far less than
# matters (the trace has its own, ``optic_apertures.RIM_TOLERANCE_MM``).
EDGE_TOLERANCE_MM = 1e-7


@dataclass(frozen=True)
class SeenOutline:
    """A straight-sided face as a beam sees it.

    ``corners_mm`` is n x 2, in order either way round. Each edge has an inward unit normal and
    the distance of its line from the beam's centre (positive: the centre is inside).
    """

    corners_mm: np.ndarray
    normals: np.ndarray
    distances_mm: np.ndarray

    @classmethod
    def from_corners(cls, corners_mm: np.ndarray) -> SeenOutline:
        """The outline with these corners (a convex polygon with an area)."""
        corners = np.asarray(corners_mm, dtype=float)
        following = np.roll(corners, -1, axis=0)
        edges = following - corners
        length = np.hypot(edges[:, 0], edges[:, 1])
        real = length > 0.0  # a repeated corner has no edge
        doubled_area = np.sum(corners[:, 0] * following[:, 1] - following[:, 0] * corners[:, 1])
        inward = math.copysign(1.0, doubled_area)  # the inside is left of an anticlockwise edge
        normals = inward * np.column_stack([-edges[real, 1], edges[real, 0]])
        normals /= length[real, None]
        return cls(corners, normals, -np.sum(normals * corners[real], axis=1))

    @property
    def holds_centre(self) -> bool:
        """Whether the beam's centre is on the face."""
        return bool(np.all(self.distances_mm > 0.0))

    def contains(self, across_mm: np.ndarray, along_mm: np.ndarray) -> np.ndarray:
        """True for each point on the face, its edge included."""
        inside_by = np.outer(across_mm, self.normals[:, 0]) + np.outer(along_mm, self.normals[:, 1])
        return np.all(inside_by + self.distances_mm >= -EDGE_TOLERANCE_MM, axis=1)

    def reach_mm(self, cosine: np.ndarray, sine: np.ndarray) -> np.ndarray:
        """How far the face goes from the beam's centre in each direction, given by the cosine
        (across) and sine (along) of its angle."""
        towards_edge = -(np.outer(cosine, self.normals[:, 0]) + np.outer(sine, self.normals[:, 1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = np.where(towards_edge > 0.0, self.distances_mm / towards_edge, np.inf)
        return reach.min(axis=1)

    def holds_disc(self, radius_mm: float) -> bool:
        """Whether a disc of this radius about the beam's centre is wholly on the face."""
        return bool(np.all(self.distances_mm >= radius_mm - EDGE_TOLERANCE_MM))


@dataclass(frozen=True)
class SeenEllipse:
    """An elliptical face as a beam sees it: its half axes, and how far along the tilt its middle
    is from the beam's centre. It answers as ``SeenOutline`` does."""

    half_across_mm: float
    half_along_mm: float
    middle_along_mm: float = 0.0

    @property
    def holds_centre(self) -> bool:
        """Whether the beam's centre is on the face."""
        return abs(self.middle_along_mm) < self.half_along_mm

    def contains(self, across_mm: np.ndarray, along_mm: np.ndarray) -> np.ndarray:
        """True for each point on the face, its edge included."""
        out = np.hypot(
            np.asarray(across_mm) / self.half_across_mm,
            (np.asarray(along_mm) - self.middle_along_mm) / self.half_along_mm,
        )
        return out <= 1.0 + EDGE_TOLERANCE_MM / min(self.half_across_mm, self.half_along_mm)

    def reach_mm(self, cosine: np.ndarray, sine: np.ndarray) -> np.ndarray:
        """How far the face goes from the beam's centre in each direction, given by the cosine
        (across) and sine (along) of its angle."""
        # The positive root t of (t cos / a)^2 + ((t sin - m) / b)^2 = 1.
        square = (cosine / self.half_across_mm) ** 2 + (sine / self.half_along_mm) ** 2
        middle = self.middle_along_mm * sine / self.half_along_mm**2
        rest = 1.0 - (self.middle_along_mm / self.half_along_mm) ** 2
        return (middle + np.sqrt(middle**2 + square * rest)) / square

    def holds_disc(self, radius_mm: float) -> bool:
        """Whether a disc of this radius about the beam's centre is wholly on the face."""
        angle = np.linspace(0.0, 2.0 * math.pi, FACE_DIRECTIONS + 1)  # both axes among them
        nearest_mm = self.reach_mm(np.cos(angle), np.sin(angle)).min()
        return bool(nearest_mm >= radius_mm - EDGE_TOLERANCE_MM)


def _met_from_middle_mm(incidence_deg: float, turned_deg: float, pivot_depth_mm: float) -> float:
    """Where a beam along the axis meets a turned face, in the face's own v (mm; 0 at rest):
    arguments as for ``corners_seen_mm``. (``scanner_optiland`` meets the same face ray by ray;
    ``test_scanner_face`` compares them.)"""
    turned = math.radians(turned_deg)
    met_at = math.radians(incidence_deg) + turned
    return pivot_depth_mm * ((math.cos(turned) - 1.0) * math.tan(met_at) - math.sin(turned))


def ellipse_seen(
    half_width_mm: float,
    half_length_mm: float,
    incidence_deg: float,
    turned_deg: float,
    pivot_depth_mm: float,
) -> SeenEllipse:
    """A turned elliptical face, of these half sizes across the tilt and along it, as a beam along
    the axis sees it. The other arguments are those of ``corners_seen_mm``."""
    foreshortening = math.cos(math.radians(incidence_deg + turned_deg))
    met_mm = _met_from_middle_mm(incidence_deg, turned_deg, pivot_depth_mm)
    return SeenEllipse(half_width_mm, half_length_mm * foreshortening, -met_mm * foreshortening)


def corners_seen_mm(
    face_corners_mm: np.ndarray, incidence_deg: float, turned_deg: float, pivot_depth_mm: float
) -> np.ndarray:
    """A turned face's corners as a beam along the axis sees them: n x 2, (across, along) in mm.

    Parameters
    ----------
    face_corners_mm : numpy.ndarray
        The corners in the face's own axes (u, v) (``mirror_outline``: u across the tilt, v
        along it, the origin where the axis meets the face at rest).
    incidence_deg : float
        The angle of incidence at rest.
    turned_deg : float
        How far the face is turned from rest: half the optical scan angle, positive where it
        increases the angle of incidence.
    pivot_depth_mm : float
        How far behind the face it turns. The turned face is then met off its origin.
    """
    corners = np.asarray(face_corners_mm, dtype=float)
    met_at = math.radians(incidence_deg + turned_deg)
    centre_v_mm = _met_from_middle_mm(incidence_deg, turned_deg, pivot_depth_mm)
    # u, v and the normal the light goes on along are right-handed, and so are along, -across
    # and the light's direction: u is minus ``across``.
    return np.column_stack([-corners[:, 0], (corners[:, 1] - centre_v_mm) * math.cos(met_at)])


def launch_ellipse(outline: SeenOutline | SeenEllipse, beam_reach_mm: float) -> tuple[float, float]:
    """The half axes (across, along; mm) of an ellipse about the beam's centre, within the beam,
    that holds all of the face the beam lights.

    With every corner inside the beam (a disc of radius ``beam_reach_mm``) it is the ellipse of
    the face's own proportions through its outermost corner: sqrt(2) times a rectangle's half
    sides, less for cut corners. Where that would stick out of the beam, the longer half axis
    is the beam's and the other as short as still holds every corner. With a corner outside
    the beam only the whole beam holds everything lit. The same goes for an elliptical face that
    is wider than the beam one way and narrower the other: the two edges cross. An elliptical face
    within the beam, moved off its centre by the turn about its pivot, gets a centred ellipse that
    just holds it.
    """
    if isinstance(outline, SeenEllipse):
        # The smallest ellipse of about the face's proportions, centred on the beam, that holds
        # the whole (shifted) face; the whole beam where that would stick out of it.
        across_mm = outline.half_across_mm
        along_mm = outline.half_along_mm + abs(outline.middle_along_mm)
        cosine, sine = _directions()
        reach_mm = outline.reach_mm(cosine, sine)
        scale = float(np.hypot(reach_mm * cosine / across_mm, reach_mm * sine / along_mm).max())
        if scale * max(across_mm, along_mm) > beam_reach_mm:
            return beam_reach_mm, beam_reach_mm
        return scale * across_mm, scale * along_mm
    corners = np.abs(outline.corners_mm)
    if np.hypot(corners[:, 0], corners[:, 1]).max() >= beam_reach_mm:
        return beam_reach_mm, beam_reach_mm
    half_across_mm, half_along_mm = corners.max(axis=0)
    scale = float(np.hypot(corners[:, 0] / half_across_mm, corners[:, 1] / half_along_mm).max())
    across_mm, along_mm = scale * float(half_across_mm), scale * float(half_along_mm)

    def other_axis_mm(own: np.ndarray, other: np.ndarray) -> float:
        """The other half axis, with the beam's for this one, through the outermost corner."""
        return float((other / np.sqrt(1.0 - (own / beam_reach_mm) ** 2)).max())

    if across_mm > beam_reach_mm and across_mm >= along_mm:
        return beam_reach_mm, other_axis_mm(corners[:, 0], corners[:, 1])
    if along_mm > beam_reach_mm:
        return other_axis_mm(corners[:, 1], corners[:, 0]), beam_reach_mm
    return across_mm, along_mm


def _directions() -> tuple[np.ndarray, np.ndarray]:
    """The cosine and sine of ``FACE_DIRECTIONS`` angles, evenly round the beam's centre."""
    theta = (np.arange(FACE_DIRECTIONS) + 0.5) * 2.0 * math.pi / FACE_DIRECTIONS
    return np.cos(theta), np.sin(theta)


def power_within(reach_mm: np.ndarray, beam_radius_mm: float, gaussian: bool) -> float:
    """The share of a round beam's power (0 to 1) within ``reach_mm`` of its centre, a distance
    for each of many directions spread evenly round it.

    The beam's radius is its 1/e^2 radius w for a Gaussian beam, else the edge of a uniform
    one. The power out to r in a thin wedge is 1 - exp(-2 r^2 / w^2) of the wedge's share for a
    Gaussian beam (min(r, R)^2 / R^2 for a uniform one), so the share is the mean of that over
    the directions.
    """
    if gaussian:
        return float(np.mean(1.0 - np.exp(-2.0 * reach_mm**2 / beam_radius_mm**2)))
    return float(np.mean(np.minimum(reach_mm, beam_radius_mm) ** 2) / beam_radius_mm**2)


def power_on_outline(
    outline: SeenOutline | SeenEllipse, beam_radius_mm: float, gaussian: bool
) -> float:
    """The share of a round beam's power (0 to 1) that falls on a face (``power_within``)."""
    return power_within(outline.reach_mm(*_directions()), beam_radius_mm, gaussian)


def power_on_face(
    beam_radius_mm: float,
    gaussian: bool,
    half_across_mm: float,
    half_along_mm: float,
    rectangular: bool,
) -> float:
    """The share of a round beam's power (0 to 1) that falls on an ellipse, or a rectangle,
    centred on it, with these half-widths (``power_within``). For a round face and a Gaussian
    beam it is 1 - exp(-2 / fill^2): 86.5 % at a fill of 1.
    """
    if beam_radius_mm <= 0.0:
        return 1.0
    cosine, sine = _directions()
    if rectangular:
        corners = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
        outline = SeenOutline.from_corners(corners * (half_across_mm, half_along_mm))
        return power_on_outline(outline, beam_radius_mm, gaussian)
    reach_mm = (half_across_mm * half_along_mm) / np.hypot(
        half_along_mm * cosine, half_across_mm * sine
    )
    return power_within(reach_mm, beam_radius_mm, gaussian)
