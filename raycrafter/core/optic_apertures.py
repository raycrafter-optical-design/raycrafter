"""Optiland's apertures for RayCrafter's elements: lens rims, irises, mirror faces and
obstructions.

Every rim is inclusive to ``RIM_TOLERANCE_MM`` (#390): a ray meant to sit exactly on it passes.
An obstruction (#374) is the reverse of an opening, so it is RayCrafter's own aperture, and
``obstructions_seen_through`` lets the reference rays through it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from optiland.optic import Optic
from optiland.physical_apertures import (
    BaseAperture,
    EllipticalAperture,
    RadialAperture,
    RectangularAperture,
)
from optiland.rays import RealRays
from optiland.surfaces import Surface

from raycrafter.core import mirror_outline, obstructions
from raycrafter.core.state import (
    MirrorShape,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.lenscatalog import cousa, whitebox

CLOSED_INNER_RADIUS_MM = 1.0  # any value above 0 makes a closed aperture block every ray

# Rims are inclusive, to this much (#390). A ray meant to sit exactly on a rim (a beam as wide
# as the iris or mirror) can land one rounding error outside it (1e-14 mm for 100 cos t); it
# must still pass. Far below anything physical, and above the rounding of any trace.
RIM_TOLERANCE_MM = 1e-9


class _InclusiveRim:
    """Mixin for an Optiland aperture that keeps its nominal size (which the ZMX export and
    the drawings read) but tests rays against one ``RIM_TOLERANCE_MM`` wider (#390).

    RayCrafter rebuilds its Optiland systems rather than scaling or serialising them, so these
    subclasses do not support Optiland's ``scale``, ``to_dict`` or ``from_dict``: scaling would
    leave the widened copy at the old size, and ``from_dict`` would call the wrong constructor.
    """

    _widened: BaseAperture

    def contains(self, x, y):
        """True for each point inside the rim, to ``RIM_TOLERANCE_MM``."""
        return self._widened.contains(x, y)


class _InclusiveRadial(_InclusiveRim, RadialAperture):
    def __init__(self, r_max: float) -> None:
        super().__init__(r_max=r_max)
        self._widened = RadialAperture(r_max=r_max + RIM_TOLERANCE_MM)


def plain_rim_radius_mm(aperture: BaseAperture | None) -> float | None:
    """The radius a ray is tested against by an ordinary round rim (``_InclusiveRadial``);
    infinite with no rim, None for an opening of any other shape, or one whose ``clip`` is
    replaced for a while (``grid_trace.apertures_seen_through``)."""
    if aperture is None:
        return np.inf
    if type(aperture) is _InclusiveRadial and "clip" not in vars(aperture):
        return float(aperture._widened.r_max)
    return None


@dataclass(frozen=True)
class Crossing:
    """Where each ray of a trace crossed one rim or obstruction: x and y (mm) in the
    surface's own coordinates, as its ``aperture`` tests them (``tested_points``)."""

    aperture: BaseAperture
    x: np.ndarray
    y: np.ndarray

    @property
    def is_obstruction(self) -> bool:
        """True for an obstruction (#374), False for a rim (an opening)."""
        return isinstance(self.aperture, ObstructionAperture)


class SeenThrough:
    """What stands in for an aperture's ``clip`` while it stops no ray
    (``grid_trace.apertures_seen_through``): it keeps in ``crossings`` where the rays crossed it.

    ``plain_radius_mm`` is the radius of an ordinary round rim, as ``plain_rim_radius_mm`` gives
    it; None for any other opening."""

    def __init__(self, aperture: BaseAperture, crossings: list[Crossing]) -> None:
        self.aperture, self.crossings = aperture, crossings
        self.plain_radius_mm = plain_rim_radius_mm(aperture)

    def __call__(self, rays: RealRays) -> None:
        self.crossings.append(Crossing(self.aperture, *tested_points(self.aperture, rays)))

    @staticmethod
    def on(aperture: BaseAperture | None) -> SeenThrough | None:
        """What stands in for this aperture's ``clip`` now; None if nothing of this kind does."""
        stand_in = None if aperture is None else vars(aperture).get("clip")
        return stand_in if isinstance(stand_in, SeenThrough) else None


class _InclusiveRectangle(_InclusiveRim, RectangularAperture):
    def __init__(self, x_min: float, x_max: float, y_min: float, y_max: float) -> None:
        super().__init__(x_min, x_max, y_min, y_max)
        tolerance = RIM_TOLERANCE_MM
        self._widened = RectangularAperture(
            x_min - tolerance, x_max + tolerance, y_min - tolerance, y_max + tolerance
        )


class RectangularOpening(_InclusiveRectangle):
    """The rectangular opening of a lens or window face or of an aperture (#365, #23), centred on
    the surface's own axes. A mirror's rectangular face is a plain ``_InclusiveRectangle``."""

    def __init__(self, rectangle_mm: tuple[float, float]) -> None:
        self.half_sides_mm = (rectangle_mm[0] / 2.0, rectangle_mm[1] / 2.0)
        self.seen_through = False  # set by ``rectangles_seen_through``
        half_width, half_height = self.half_sides_mm
        super().__init__(-half_width, half_width, -half_height, half_height)

    def contains(self, x, y):
        """As ``_InclusiveRim.contains``; every point while it is seen through."""
        if self.seen_through:
            return np.ones(np.broadcast(np.asarray(x), np.asarray(y)).shape, dtype=bool)
        return super().contains(x, y)


class _InclusiveEllipse(_InclusiveRim, EllipticalAperture):
    def __init__(self, a: float, b: float, offset_y: float = 0.0) -> None:
        super().__init__(a=a, b=b, offset_y=offset_y)
        self._widened = EllipticalAperture(
            a=a + RIM_TOLERANCE_MM, b=b + RIM_TOLERANCE_MM, offset_y=offset_y
        )


class _InclusivePolygon(BaseAperture):
    """Optiland's aperture for a convex polygon face (#451), inclusive to ``RIM_TOLERANCE_MM``.

    The vertices are in the face's own axes (``mirror_outline``). Like the other inclusive rims
    it does not support Optiland's ``scale``, ``to_dict`` or ``from_dict``.
    """

    def __init__(self, vertices: Sequence[Sequence[float]]) -> None:
        self.vertices = tuple(tuple(point) for point in vertices)
        self._outline = mirror_outline.ConvexOutline(self.vertices, RIM_TOLERANCE_MM)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """The box (mm) that holds the polygon: x_min, x_max, y_min, y_max."""
        points = np.asarray(self.vertices, dtype=float)
        return (
            float(points[:, 0].min()),
            float(points[:, 0].max()),
            float(points[:, 1].min()),
            float(points[:, 1].max()),
        )

    def contains(self, x, y):
        """True for each point inside the polygon, to ``RIM_TOLERANCE_MM``."""
        return self._outline.contains(x, y)

    def reach_over_edge_mm(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """How far each point is outside the nearest edge's line (mm), below 0 inside."""
        normals = self._outline.normals
        return (self._outline.offsets - np.stack([x, y], axis=-1) @ normals.T).max(axis=-1)

    def scale(self, scale_factor: float) -> None:
        """Not used: RayCrafter rebuilds the system rather than scaling it."""
        raise NotImplementedError("A polygon outline is not scaled")


def radial_aperture(r_max_mm: float) -> RadialAperture:
    """An Optiland round opening of this radius, inclusive to ``RIM_TOLERANCE_MM``."""
    return _InclusiveRadial(r_max_mm)


class PupilStop(_InclusiveRadial):
    """The stop of a lens where no part can be: a disc across the axis, a little way inside its
    first piece of glass, that light would cross if it went straight on (``cousa``, whose first
    face is hollow towards the light).

    It is the aperture of that first face. A ray is tested where its line in air, before the glass
    bends it, crosses the plane of the disc (``tested_points``); if the lens is turned round, its line
    after the glass. The face's own rim is wider than any light the disc passes, up to 14 degrees.

    Parameters
    ----------
    surface : optiland Surface
        The face, whose glass and shape bend the light that leaves by it.
    radius_mm : float
        Of the disc.
    behind_mm : float
        How far the disc is behind the vertex of the face, along the light (negative with the lens
        turned round).
    leaves : bool
        True if light leaves the glass by this face (the lens is turned round).
    """

    def __init__(self, surface: Surface, radius_mm: float, behind_mm: float, leaves: bool) -> None:
        super().__init__(radius_mm)
        self.surface, self.behind_mm, self.leaves = surface, behind_mm, leaves

    def clip(self, rays: RealRays) -> None:
        """Stop the rays beyond the disc."""
        rays.clip(~np.asarray(self.contains(*self.tested_points(rays)), dtype=bool))

    def tested_points(self, rays: RealRays) -> tuple[np.ndarray, np.ndarray]:
        """Where the rays, now on the face, cross the plane of the disc in air (x, y in mm)."""
        x, y, z = (np.asarray(each, dtype=float) for each in (rays.x, rays.y, rays.z))
        along = np.stack([np.asarray(each, dtype=float) for each in (rays.L, rays.M, rays.N)])
        if self.leaves:
            along = self._in_air_behind(rays, along)
        with np.errstate(invalid="ignore", divide="ignore"):
            step = (self.behind_mm - z) / along[2]
        return x + step * along[0], y + step * along[1]

    def _in_air_behind(self, rays: RealRays, along: np.ndarray) -> np.ndarray:
        """The directions once the face has bent the rays (Snell's law); NaN where none leave."""
        ratio = np.asarray(self.surface.material_pre.n(rays.w), dtype=float) / np.asarray(
            self.surface.material_post.n(rays.w), dtype=float
        )
        normal = np.stack(
            [np.asarray(each, dtype=float) for each in self.surface.geometry.surface_normal(rays)]
        )
        cosine = np.sum(normal * along, axis=0)
        normal, cosine = np.where(cosine < 0.0, -normal, normal), np.abs(cosine)
        with np.errstate(invalid="ignore"):
            cosine_after = np.sqrt(1.0 - ratio**2 * (1.0 - cosine**2))
        return ratio * along + (cosine_after - ratio * cosine) * normal


def tested_points(aperture: BaseAperture, rays: RealRays) -> tuple[np.ndarray, np.ndarray]:
    """The points an aperture's ``contains`` is asked about for rays that have met its surface: where
    they are on it (its own x and y, mm), or for a ``PupilStop`` where they cross the stop."""
    if isinstance(aperture, PupilStop):
        return aperture.tested_points(rays)
    return np.array(rays.x, dtype=float), np.array(rays.y, dtype=float)


def give_pupil_stop(faces: Sequence[Surface], lens: PlacedLens) -> None:
    """Put the stop of a catalogue lens whose stop is where no part can be (``cousa``) on its
    first face, of ``faces``, its surfaces in the order the light meets them; nothing for any other
    lens."""
    if not cousa.is_cousa(lens.part_number):
        return
    face, behind_mm = faces[0], cousa.INPUT_STOP_BEHIND_MM
    if lens.flipped:
        face, behind_mm = faces[-1], -behind_mm
    face.aperture = PupilStop(face, cousa.INPUT_STOP_RADIUS_MM, behind_mm, lens.flipped)


def input_stop_diameter_mm(lens: PlacedLens) -> float | None:
    """The diameter of the stop on a lens's input side: a black box's, where its vendor's file has
    one, or a catalogue design's that no surface of its is at (``give_pupil_stop``); else None."""
    if cousa.is_cousa(lens.part_number):
        return 2.0 * cousa.INPUT_STOP_RADIUS_MM
    return whitebox.input_stop_diameter_mm(lens.black_box)


def lens_aperture(lens: PlacedLens, semi_aperture_mm: float) -> BaseAperture:
    """Optiland's aperture for a lens surface of this clear radius: round, or the lens's
    rectangle (in the surface's own axes, which are turned with the lens)."""
    if lens.rectangle_mm is None:
        return radial_aperture(semi_aperture_mm)
    return RectangularOpening(lens.rectangle_mm)


def face_outline(mirror: PlacedMirror) -> BaseAperture:
    """Optiland's aperture for a fold mirror, in the face's own axes: x across the tilt and y
    along it (+y towards the side the light turns to, so an offset face's centre is at
    -``offset_mm``, as in ``fold_mirrors.rim_points``)."""
    if mirror.shape == MirrorShape.POLYGON:
        return _InclusivePolygon(mirror.outline_mm or ())
    half_width, half_length = mirror.half_width_mm, mirror.half_length_mm
    centre_y = -mirror.offset_mm
    if mirror.shape == MirrorShape.RECTANGLE:
        return _InclusiveRectangle(
            -half_width, half_width, centre_y - half_length, centre_y + half_length
        )
    free = mirror.shape in (MirrorShape.ELLIPSE, MirrorShape.ELLIPSE_FREE)
    if free or centre_y != 0.0:  # a round face off centre too
        return _InclusiveEllipse(a=half_width, b=half_length, offset_y=centre_y)
    return radial_aperture(half_width)


def reach_over_rim_mm(aperture: BaseAperture, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How far each point is outside an opening (mm), below 0 inside it: a measure that is smooth
    enough to follow back to the rim, though for an ellipse only close to the true distance.
    -inf for an obstruction, which is not an opening."""
    if isinstance(aperture, ObstructionAperture):
        return np.full(np.shape(x), -np.inf)
    if isinstance(aperture, RadialAperture) and aperture.r_min == 0:
        return np.hypot(x, y) - aperture.r_max
    if isinstance(aperture, EllipticalAperture):
        half_width, half_height = aperture.a, aperture.b
        across = np.hypot(
            (x - aperture.offset_x) / half_width, (y - aperture.offset_y) / half_height
        )
        return (across - 1.0) * min(half_width, half_height)
    if isinstance(aperture, RectangularAperture):
        beside = np.maximum(aperture.x_min - x, x - aperture.x_max)
        return np.maximum(beside, np.maximum(aperture.y_min - y, y - aperture.y_max))
    if isinstance(aperture, _InclusivePolygon):
        return aperture.reach_over_edge_mm(x, y)
    outside = ~np.asarray(aperture.contains(x, y), dtype=bool)
    return np.where(outside, np.inf, -np.inf)


class ObstructionAperture(BaseAperture):
    """Optiland's aperture for an obstruction (#374): it lets through every ray but those that
    meet the body or a vane (``obstructions.blocked``).

    Optiland's own apertures are openings; this is the reverse, with spider vanes, so it is
    RayCrafter's. ``r_max`` is the largest float, so that code reading a rim's radius (for a
    flat surface, which has no sag) finds one.
    """

    r_max = float(np.finfo(float).max)

    def __init__(self, obstruction: PlacedObstruction) -> None:
        self.obstruction = obstruction
        self.seen_through = False  # set by ``obstructions_seen_through``

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """The body's extent in x and y (mm); the vanes have no end."""
        half_width = self.obstruction.half_width_mm
        half_height = self.obstruction.half_height_mm
        x, y = self.obstruction.centre_x_mm, self.obstruction.centre_y_mm
        return x - half_width, x + half_width, y - half_height, y + half_height

    def contains(self, x, y):
        """True for each point the light gets through: not on the body or a vane."""
        if self.seen_through:
            return np.ones(np.broadcast(np.asarray(x), np.asarray(y)).shape, dtype=bool)
        # Inclusive like every rim: a ray exactly on the obstruction's edge passes, so the
        # tolerance shrinks the obstruction (it widens the openings).
        return ~obstructions.blocked(
            self.obstruction, np.asarray(x), np.asarray(y), shrink_mm=RIM_TOLERANCE_MM
        )

    def scale(self, scale_factor: float) -> None:
        """Not used: RayCrafter rebuilds the system rather than scaling it."""
        raise NotImplementedError("An obstruction is not scaled")


def take_off_own_outlines(optic: Optic) -> None:
    """Take the rectangles and obstructions off a system about to be written to a ZMX file.

    RayCrafter writes these into the file itself (``zmx_cylinders.write_rectangles``,
    ``zmx_obstructions.write_obscurations``), and Optiland's writer refuses an aperture type it
    does not know (from 0.7.1; before, it left it out). Any other unknown type is still refused,
    so that no clipping is lost without an error.
    """
    for surface in optic.surfaces.surfaces:
        if isinstance(surface.aperture, (_InclusiveRectangle, ObstructionAperture)):
            surface.aperture = None


def obstructions_seen_through(optic: Optic) -> contextlib.AbstractContextManager[None]:
    """Within this block, the system's obstructions block nothing (#374).

    For the rays that are references rather than light: chief rays (field curvature,
    distortion, telecentricity, the image heights of the summary) and the rays that find the
    pupils, the f-number and the glass path. A central obstruction blocks every chief ray, and
    Zemax traces those through obscurations too. The light itself (spots, wavefront, PSF, MTF,
    vignetting, detector) is always traced with them blocking.
    """
    return _seen_through(optic, ObstructionAperture)


def rectangles_seen_through(optic: Optic) -> contextlib.AbstractContextManager[None]:
    """Within this block, the rectangular lenses, windows and apertures of the system block
    nothing at their edges: to find whether they cut any of the light (#23)."""
    return _seen_through(optic, RectangularOpening)


@contextlib.contextmanager
def _seen_through(
    optic: Optic, kind: type[ObstructionAperture] | type[RectangularOpening]
) -> Iterator[None]:
    """Within this block, the system's apertures of this kind block nothing."""
    apertures = [
        surface.aperture
        for surface in optic.surfaces.surfaces
        if isinstance(surface.aperture, kind)
    ]
    for aperture in apertures:
        aperture.seen_through = True
    try:
        yield
    finally:
        for aperture in apertures:
            aperture.seen_through = False


def iris_opening(aperture: PlacedAperture) -> BaseAperture:
    """Optiland's aperture for a set iris, round or rectangular."""
    if aperture.rectangle_mm is not None:
        return RectangularOpening(aperture.rectangle_mm)
    assert aperture.diameter_mm is not None  # open ones have no surface
    if aperture.diameter_mm == 0.0:
        # r_max=0 alone would let a ray exactly on the axis through; asking for a radius of at
        # least CLOSED_INNER_RADIUS_MM as well leaves no ray that qualifies.
        return RadialAperture(r_max=0.0, r_min=CLOSED_INNER_RADIUS_MM)
    return radial_aperture(aperture.diameter_mm / 2.0)
