"""What an obstruction or a fold mirror's outline takes out of the light of an image simulation
that is made from one traced radius (#392).

``image_simulation`` traces the scene's light along one radius and turns the results round the
axis. That holds for every surface that is the same all round the axis. It does not hold for
the shadow of a Newtonian's spider and offset diagonal, nor for the tilted outline of a fold
mirror that cuts some of the light. But neither bends a ray (the path is traced unfolded). So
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
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import obstructions
from raycrafter.core.fold_mirrors import face_axes
from raycrafter.core.mirror_outline import ConvexOutline
from raycrafter.core.state import (
    MirrorShape,
    ObstructionShape,
    OpticalState,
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
        (x, y), (slope_x, slope_y) = crossing
        mirror = self.mirror
        across, along, normal = face_axes(mirror).T
        # (x + slope_x z, y + slope_y z, z) lies on the face, a plane through the origin here.
        towards = normal[2] + normal[0] * slope_x + normal[1] * slope_y
        with np.errstate(invalid="ignore", divide="ignore"):
            z = -(normal[0] * x + normal[1] * y) / towards
        x, y = x + slope_x * z, y + slope_y * z
        u = across[0] * x + across[1] * y + across[2] * z
        v = along[0] * x + along[1] * y + along[2] * z
        foreshortened = float(normal[2])  # the cosine of the incidence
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


@contextlib.contextmanager
def shadows_recorded(state: OpticalState, optic: Optic, mirrors: bool) -> Iterator[list[Shadow]]:
    """Within this block the obstructions of ``optic`` (built from ``state``) stop no ray, nor,
    with ``mirrors``, do its flat fold mirrors, and each gives a ``Shadow`` of the rays traced
    (one trace), in the list given.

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
            # From the face's own axes, in which Optiland clips, to the path's; then along the
            # ray to the plane across the axis through the middle of the face.
            axes = face_axes(mirror)
            place = axes @ np.stack([np.array(getattr(rays, name), dtype=float) for name in "xyz"])
            heading = axes @ np.stack(
                [np.array(getattr(rays, name), dtype=float) for name in "LMN"]
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                slope_x, slope_y = heading[0] / heading[2], heading[1] / heading[2]
            x, y = place[0] - slope_x * place[2], place[1] - slope_y * place[2]
            shadows.append(MirrorOutline([(x, y), (slope_x, slope_y)], mirror))

        return clip

    replaced = []
    for index, element in enumerate(state.elements):
        if not element.surface_count:
            continue
        aperture = optic.surfaces.surfaces[state.surface_range(index)[0]].aperture
        if isinstance(element, PlacedObstruction):
            aperture.clip = of_obstruction(element)  # on the instance, over the class's method
        elif mirrors and isinstance(element, PlacedMirror) and is_fold_mirror(element):
            aperture.clip = of_mirror(element)
        else:
            continue
        replaced.append(aperture)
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
