"""What an obstruction, a fold mirror's outline or a rectangular opening takes out of the light
of an image simulation that is made from one traced radius (#392, #23).

``image_simulation`` traces the scene's light along one radius and turns the results round the
axis. That holds for every surface that is the same all round the axis. It does not hold for
the shadow of a Newtonian's spider and offset diagonal, nor for the tilted outline of a fold
mirror, or the edges of a rectangular lens, window or aperture, that cut some of the light. But
none of these edges bends a ray (a mirror's path is traced unfolded, and a rectangular lens's
faces are the same all round the axis). So
the rays are traced as if nothing were stopped there, and where each goes is kept
(``shadows_recorded``). A ray of the picture then has its crossing turned round the axis with it,
as its landing point is, and is tested against the element as it stands on the bench.

A cell of the picture sends a few hundred rays, so each stands for a patch of the beam (about a
tenth of its radius), often far wider than a vane. A ray that was only stopped or let through
would make an even picture ripple by a ray at a time as the beam moves over the vanes. Each is
instead weighed by the share of its patch, a square of ``patch_mm`` along each side, that gets past
(``open_share``), as the PSF's grid is (``vane_shares``). What this blurs is the shadow's edges
in a wide blur, by a patch, which is all that so few rays resolve.

It has no Qt code.
"""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, replace

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays
from optiland.surfaces import Surface

from raycrafter.core import obstructions
from raycrafter.core.back_aperture import clear_rectangle_half_sides_mm
from raycrafter.core.fold_mirrors import face_axes
from raycrafter.core.mirror_outline import ConvexOutline
from raycrafter.core.plate_tilt import own_turn
from raycrafter.core.state import (
    AnyElement,
    MirrorShape,
    ObstructionShape,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    is_fold_mirror,
)

SMALLEST_PATCH_MM = 1e-6  # of a beam brought to a point on the element: in effect no patch

# Two components across the axis (x, y) of something that turns round it with a ray.
Across = tuple[np.ndarray, np.ndarray]


@dataclass
class Shadow(ABC):
    """Where the traced rays cross one element, which stops none of them."""

    # What is known of each ray there, each pair of the shape of the traced landing points
    # (channels, radii, rays). First where it crosses the plane across the axis at the
    # element's z (mm). Then, for a mirror, its slopes there (dx/dz, dy/dz).
    crossing: list[Across]

    @abstractmethod
    def open_share(self, crossing: list[Across], patch_mm: float) -> np.ndarray:
        """The share (0 to 1) of each ray's patch of the beam that gets past the element.
        ``crossing`` is that of the class, for any rays, turned round the axis with them."""

    @property
    def tables(self) -> list[np.ndarray]:
        """The arrays of ``crossing``, one after another."""
        return [each for pair in self.crossing for each in pair]

    def patch_mm(self, rays: int) -> float:
        """The side of the square of the beam that each of ``rays`` rays, spread evenly over it,
        stands for at the element: of the beam on the axis (the first radius), where it is a
        disc about the axis."""
        x_mm, y_mm = self.crossing[0]
        beam_radius_mm = float(np.hypot(x_mm[:, 0], y_mm[:, 0]).max())
        return max(beam_radius_mm * float(np.sqrt(np.pi / rays)), SMALLEST_PATCH_MM)

    def of_arrived(self, arrived: np.ndarray) -> Shadow:
        """This shadow with its rays, in the order traced, in the shape of ``arrived`` (which of
        them reach the image plane); 0 for those that do not."""
        crossing = [
            (
                np.where(arrived, x.reshape(arrived.shape), 0.0),
                np.where(arrived, y.reshape(arrived.shape), 0.0),
            )
            for x, y in self.crossing
        ]
        return replace(self, crossing=crossing)


@dataclass
class ObstructionShadow(Shadow):
    """The shadow of an obstruction's body and vanes."""

    obstruction: PlacedObstruction

    def open_share(self, crossing: list[Across], patch_mm: float) -> np.ndarray:
        """As ``Shadow.open_share``. The patch is taken square to each edge it meets, so the
        share is right on average over an edge, and exactly for a rectangular body."""
        obstruction = self.obstruction
        x = crossing[0][0] - obstruction.centre_x_mm
        y = crossing[0][1] - obstruction.centre_y_mm
        share = np.ones_like(x)
        if obstruction.has_body:
            half_sizes = obstruction.half_width_mm, obstruction.half_height_mm
            is_rectangle = obstruction.shape == ObstructionShape.RECTANGLE
            within = _within_rectangle if is_rectangle else _within_ellipse
            share -= within(x, y, *half_sizes, patch_mm)
        half_width = 0.5 * obstruction.vane_width_mm
        for angle in np.radians(obstructions.vane_angles_deg(obstruction)):
            along = x * np.cos(angle) + y * np.sin(angle)
            across = y * np.cos(angle) - x * np.sin(angle)
            beyond_centre = np.clip(0.5 + along / patch_mm, 0.0, 1.0)  # a vane starts there
            share *= 1.0 - beyond_centre * _overlap(across, half_width, patch_mm)
        return share


@dataclass
class MirrorOutline(Shadow):
    """The light a flat fold mirror's outline cuts off."""

    mirror: PlacedMirror

    def open_share(self, crossing: list[Across], patch_mm: float) -> np.ndarray:
        """As ``Shadow.open_share``: each ray is followed to the tilted face, and its place there
        is seen along the axis, foreshortened, so that a patch is as wide as across the beam."""
        mirror = self.mirror
        axes = face_axes(mirror)
        u, v, towards = _place_on_face(crossing, axes)
        foreshortened = float(axes[2, 2])  # the cosine of the incidence
        if mirror.shape == MirrorShape.POLYGON:
            corners = [
                (each_u, each_v * foreshortened) for each_u, each_v in mirror.outline_mm or ()
            ]
            share = _within_polygon(u, v * foreshortened, ConvexOutline(corners), patch_mm)
        else:
            half_sizes = mirror.half_width_mm, mirror.half_length_mm * foreshortened
            is_rectangle = mirror.shape == MirrorShape.RECTANGLE
            within = _within_rectangle if is_rectangle else _within_ellipse
            # An offset face's centre is back along the tilt (``optic_apertures.face_outline``).
            share = within(u, (v + mirror.offset_mm) * foreshortened, *half_sizes, patch_mm)
        return np.where(towards > 0.0, share, 0.0)  # nothing from a ray that meets its back


@dataclass
class RectangleEdges(Shadow):
    """The light that the edges of a rectangular aperture, lens or window cut off (#23), square to
    the axis. ``crossing`` is the ray's place on each of its faces in turn, on a curved face the
    place where it meets it."""

    half_sides_mm: tuple[float, float]  # along x and y, as the lens is turned on the bench

    def open_share(self, crossing: list[Across], patch_mm: float) -> np.ndarray:
        """As ``Shadow.open_share``. The faces have the same outline one behind the other, so the
        one that leaves the least of the patch decides."""
        shares = [_within_rectangle(x, y, *self.half_sides_mm, patch_mm) for x, y in crossing]
        return np.min(shares, axis=0)


@dataclass
class TiltedPlateEdges(Shadow):
    """The light that the edges of a tilted rectangular plate (#425) cut off.

    ``crossing`` is that of a mirror, at the plate's front face. How the plate bends the light
    does not turn round the axis with a ray, so each ray is refracted through it afresh, from
    face to face, to find its place on each."""

    half_sides_mm: tuple[float, float]  # along the face's own x and y
    axes: np.ndarray  # the plate's own, as the columns of a 3x3 matrix
    front_middle_mm: tuple[float, float]  # the middle of the front face, off the axis
    # Behind each face but the last: the index relative to that in front of the plate, and the
    # thickness (mm).
    layers: list[tuple[float, float]]

    def open_share(self, crossing: list[Across], patch_mm: float) -> np.ndarray:
        """As ``Shadow.open_share``: the face that leaves the least of the patch decides."""
        (x, y), (slope_x, slope_y) = crossing
        middle_x, middle_y = self.front_middle_mm
        u, v, towards = _place_on_face(
            [(x - middle_x, y - middle_y), (slope_x, slope_y)], self.axes
        )
        # The ray's direction along the faces: Snell's law divides it by each layer's index.
        length = np.sqrt(1.0 + slope_x**2 + slope_y**2)
        across, along = self.axes[:, 0], self.axes[:, 1]
        sine_u = (across[0] * slope_x + across[1] * slope_y + across[2]) / length
        sine_v = (along[0] * slope_x + along[1] * slope_y + along[2]) / length
        # A side along the tilt is seen foreshortened, so that a patch is as wide as across the
        # beam. A plate tilts about x or about y, so this is one of its two sides.
        seen_u, seen_v = float(np.hypot(*across[:2])), float(np.hypot(*along[:2]))
        half_u, half_v = self.half_sides_mm
        share = np.ones_like(u)
        for index, thickness_mm in [*self.layers, (1.0, 0.0)]:
            here = _within_rectangle(
                u * seen_u, v * seen_v, half_u * seen_u, half_v * seen_v, patch_mm
            )
            share = np.minimum(share, here)
            cosine = np.sqrt(1.0 - (sine_u**2 + sine_v**2) / index**2)
            u = u + thickness_mm * sine_u / index / cosine
            v = v + thickness_mm * sine_v / index / cosine
        return np.where(towards > 0.0, share, 0.0)  # nothing from a ray that meets its back


def _place_on_face(
    crossing: list[Across], axes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where rays that cross the plane across the axis at (x, y), with slopes (dx/dz, dy/dz),
    meet a tilted flat face through the middle of that plane: their place in the face's own axes
    (the columns of ``axes``: across, along, normal), and a number above 0 for a ray that meets
    its front."""
    (x, y), (slope_x, slope_y) = crossing
    across, along, normal = axes.T
    # (x + slope_x z, y + slope_y z, z) lies on the face, a plane through the origin here.
    towards = normal[2] + normal[0] * slope_x + normal[1] * slope_y
    with np.errstate(invalid="ignore", divide="ignore"):
        z = -(normal[0] * x + normal[1] * y) / towards
    x, y = x + slope_x * z, y + slope_y * z
    u = across[0] * x + across[1] * y + across[2] * z
    v = along[0] * x + along[1] * y + along[2] * z
    return u, v, towards


def _crossing_of_face(rays: RealRays, axes: np.ndarray) -> list[Across]:
    """From rays at a flat face, in the face's own axes (in which Optiland clips): their crossing
    of the plane across the axis through the middle of the face, along each ray, and their slopes
    there, in the bench's axes."""
    place = axes @ np.stack([np.array(getattr(rays, name), dtype=float) for name in "xyz"])
    heading = axes @ np.stack([np.array(getattr(rays, name), dtype=float) for name in "LMN"])
    with np.errstate(invalid="ignore", divide="ignore"):
        slope_x, slope_y = heading[0] / heading[2], heading[1] / heading[2]
    x, y = place[0] - slope_x * place[2], place[1] - slope_y * place[2]
    return [(x, y), (slope_x, slope_y)]


@contextlib.contextmanager
def shadows_recorded(
    state: OpticalState, optic: Optic, past: Collection[str]
) -> Iterator[list[Shadow]]:
    """Within this block some elements of ``optic`` (built from ``state``) stop no ray, and each
    gives a ``Shadow`` of the rays traced (one trace), in the list given: those named in ``past``,
    of "obstructions", "mirrors" (its flat fold mirrors) and "rectangles" (the edges of its
    rectangular lenses, windows and apertures).

    Optiland stops a ray by its surface's ``aperture.clip``; that method is replaced on each of
    these apertures for the block, as in ``vane_shares.obstructions_recorded``.
    """
    shadows: list[Shadow] = []

    def of_obstruction(obstruction: PlacedObstruction) -> Callable[[RealRays], None]:
        def clip(rays: RealRays) -> None:
            x, y = (np.array(getattr(rays, name), dtype=float) for name in "xy")
            shadows.append(ObstructionShadow([(x, y)], obstruction))

        return clip

    def of_mirror(mirror: PlacedMirror) -> Callable[[RealRays], None]:
        def clip(rays: RealRays) -> None:
            shadows.append(MirrorOutline(_crossing_of_face(rays, face_axes(mirror)), mirror))

        return clip

    def of_rectangle(element: AnyElement) -> Callable[[RealRays], None]:
        """For every face of a rectangular element square to the axis: the first makes the shadow
        and the others add their crossings to it."""
        half_sides_mm = clear_rectangle_half_sides_mm(element)
        assert half_sides_mm is not None
        turn = own_turn(element) if isinstance(element, PlacedLens) else np.eye(3)
        shadow = RectangleEdges([], half_sides_mm)

        def clip(rays: RealRays) -> None:
            u, v = (np.array(getattr(rays, name), dtype=float) for name in "xy")
            x, y = turn[0, 0] * u + turn[0, 1] * v, turn[1, 0] * u + turn[1, 1] * v
            if not shadow.crossing:
                shadows.append(shadow)
            shadow.crossing.append((x, y))

        return clip

    def of_tilted_plate(plate: PlacedLens, faces: list[Surface]) -> Callable[[RealRays], None]:
        """For the front face of a tilted rectangular plate."""
        assert plate.rectangle_mm is not None
        half_sides_mm = 0.5 * plate.rectangle_mm[0], 0.5 * plate.rectangle_mm[1]
        axes = own_turn(plate)
        system = faces[0].geometry.cs
        middle_mm = float(system.x), float(system.y)
        thicknesses = [each.thickness_after for each in plate.surfaces_in_use()[:-1]]

        def clip(rays: RealRays) -> None:
            x_y, slopes = _crossing_of_face(rays, axes)
            crossing = [(x_y[0] + middle_mm[0], x_y[1] + middle_mm[1]), slopes]
            # One index does for all the colours: their paths in a plate differ by microns.
            in_front = np.mean(faces[0].material_pre.n(rays.w))
            layers = [
                (float(np.mean(face.material_post.n(rays.w)) / in_front), thickness_mm)
                for face, thickness_mm in zip(faces, thicknesses)
            ]
            shadows.append(TiltedPlateEdges(crossing, half_sides_mm, axes, middle_mm, layers))

        return clip

    def of_later_face(_rays: RealRays) -> None:
        """Of a tilted plate: its front face's shadow says what is cut there."""

    replaced = []

    def replace_clip(surface: Surface, clip: Callable[[RealRays], None]) -> None:
        surface.aperture.clip = clip  # on the instance, over the class's method
        replaced.append(surface.aperture)

    for index, element in enumerate(state.elements):
        if not element.surface_count:
            continue
        first, last = state.surface_range(index)
        surfaces = optic.surfaces.surfaces[first : last + 1]
        if isinstance(element, PlacedObstruction):
            if "obstructions" in past:
                replace_clip(surfaces[0], of_obstruction(element))
        elif isinstance(element, PlacedMirror):
            if "mirrors" in past and is_fold_mirror(element):
                replace_clip(surfaces[0], of_mirror(element))
        elif "rectangles" in past:
            if clear_rectangle_half_sides_mm(element) is None:
                continue
            if isinstance(element, PlacedLens) and element.is_tilted:
                clips = [of_tilted_plate(element, surfaces), *[of_later_face] * len(surfaces[1:])]
            else:
                clips = [of_rectangle(element)] * len(surfaces)
            for surface, clip in zip(surfaces, clips):
                replace_clip(surface, clip)
    try:
        yield shadows
    finally:
        for aperture in replaced:
            del aperture.clip


def open_share_of_all(
    shadows: list[Shadow],
    tables: list[np.ndarray],
    arrived: np.ndarray,
    sine: np.ndarray,
    cosine: np.ndarray,
    rays: int,
) -> np.ndarray:
    """The share (0 to 1) of each ray's patch of the beam that gets past every one of ``shadows``.

    Parameters
    ----------
    shadows : list of Shadow
        In the order the light meets them.
    tables : list of numpy.ndarray
        Every shadow's ``tables``, one after another, interpolated for these rays.
    arrived : numpy.ndarray
        Interpolated in the same way from 1 for a traced ray that arrives and 0 for one that
        does not (whose tables are 0 too), so that a table over it is that of those that do.
    sine, cosine : numpy.ndarray
        Of the angle each ray is turned round the axis, from +y towards +x.
    rays : int
        How many a cell sends (``Shadow.patch_mm``).
    """
    share = np.ones(np.broadcast(arrived, sine).shape)
    remaining = iter(tables)
    with np.errstate(invalid="ignore", divide="ignore"):
        for shadow in shadows:
            crossing = []
            for _pair in shadow.crossing:
                x, y = next(remaining) / arrived, next(remaining) / arrived
                crossing.append((cosine * x + sine * y, cosine * y - sine * x))
            share *= shadow.open_share(crossing, shadow.patch_mm(rays))
    return np.where(arrived > 0.0, share, 0.0)


# --------------------------------------------- the share of a square patch inside an outline


def _overlap(place: np.ndarray, half_width: float, patch_mm: float) -> np.ndarray:
    """The share of a patch's side, centred at ``place``, within ``half_width`` of 0."""
    half_patch = 0.5 * patch_mm
    end = np.minimum(place + half_patch, half_width)
    start = np.maximum(place - half_patch, -half_width)
    return np.maximum(end - start, 0.0) / patch_mm


def _within_rectangle(
    x: np.ndarray, y: np.ndarray, half_width: float, half_height: float, patch_mm: float
) -> np.ndarray:
    return _overlap(x, half_width, patch_mm) * _overlap(y, half_height, patch_mm)


def _within_ellipse(
    x: np.ndarray, y: np.ndarray, half_width: float, half_height: float, patch_mm: float
) -> np.ndarray:
    """Of a disc or an ellipse: how far the point is outside the outline, to first order (exactly
    for a disc), and the outline taken as straight over the patch."""
    out = np.hypot(x / half_width, y / half_height)  # 1 on the outline
    slope = np.hypot(x / half_width**2, y / half_height**2)  # of ``out``, times ``out``
    with np.errstate(invalid="ignore", divide="ignore"):
        outside_mm = np.where(out > 0.0, (out - 1.0) * out / slope, -min(half_width, half_height))
    return np.clip(0.5 - outside_mm / patch_mm, 0.0, 1.0)


def _within_polygon(
    x: np.ndarray, y: np.ndarray, outline: ConvexOutline, patch_mm: float
) -> np.ndarray:
    """Of a convex polygon: the edge the point is least inside of decides."""
    inside_mm = np.full(np.shape(x), np.inf)
    for (normal_x, normal_y), offset in zip(outline.normals, outline.offsets):
        inside_mm = np.minimum(inside_mm, normal_x * x + normal_y * y - offset)
    return np.clip(0.5 + inside_mm / patch_mm, 0.0, 1.0)
