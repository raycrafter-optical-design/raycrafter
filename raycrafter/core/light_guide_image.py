"""The image of a light guide's core: its spot diagram as an extended source (#330).

A light guide (``raycrafter.core.light_guide``) is not one field but a disc of emitters, each
sending out a cone of its NA. Its spot diagram is therefore the image of the whole core: the
rays of points spread evenly over the core, at every wavelength, in their places on the image
plane rather than each about its own centroid (Rob, 261209).

``compute_core_image`` samples the core evenly by area (``core_sample_points``: 19 points of
a sunflower, as ``collection`` samples a disc, each holding the same area, so equal weights),
every point with its cone weighted by the beam profile as any of the guide's points is
(``beam_profile.ray_weights``). (A hexagonal grid with equal weights, used first, gave its rim
points too much: their share of the core is about a third of the centre's, and a uniform
0.2 mm core imaged 1:1 had an RMS radius 12% too large; log 261209.) It traces 19 spots per
wavelength: for the slow path. ``core_image_from_spots`` makes the same picture from spots
already traced, such as those of the guide's own points (the centre and the rim above and
below) on the fast path, which is what the spot diagram shows while something is dragged;
there each point weighs by the share of the core it stands for (``guide_point_shares``: the
centre the inner half of its area, each rim point half of the rest).

``compute_core_on_detector`` is the detector's view of the same points: where their light
lands and how much of it the detector takes, at each wavelength (``core_light_by_wavelength``
groups any points' light so, as the fast path's of the guide's own points).

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.analysis import DetectorLight, compute_detector, trace_spot
from raycrafter.core.collection import disc_points
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.spots import SpotResult
from raycrafter.core.state import AnyField, ObjectPoint, OpticalState

# How many points of the core ``compute_core_image`` traces, at each wavelength
CORE_POINT_COUNT = 19
# The share of the core a guide's own point stands for: its centre the inner half of the area
# (out to 1/sqrt(2) of the radius), each rim point (above, below) half of the outer half.
CENTRE_SHARE, RIM_SHARE = 0.5, 0.25


@dataclass
class CoreImage:
    """The image of the core at the image plane.

    Attributes
    ----------
    x_um, y_um : numpy.ndarray
        The drawn rays (``SpotResult.drawn``), in micrometres from the image's centroid.
    wavelength_nm : numpy.ndarray
        Each drawn ray's wavelength.
    rms_radius_um : float
        RMS radius of all the rays about the centroid, each by its weight; NaN with no light.
    centroid_x_mm, centroid_y_mm : float
        Where the centroid is on the image plane.
    point_count : int
        How many points of the core were traced, at each wavelength.
    """

    x_um: np.ndarray
    y_um: np.ndarray
    wavelength_nm: np.ndarray
    rms_radius_um: float
    centroid_x_mm: float
    centroid_y_mm: float
    point_count: int

    @property
    def has_light(self) -> bool:
        """True if any ray reaches the image plane."""
        return self.x_um.size > 0


def core_sample_points(radius_mm: float) -> list[tuple[float, float]]:
    """``CORE_POINT_COUNT`` points (x, y in mm) spread evenly by area over a core of this
    radius (``collection.disc_points``), each standing for the same share of it."""
    x_mm, y_mm = disc_points(radius_mm, CORE_POINT_COUNT, 0.0)
    return [(float(x) + 0.0, float(y) + 0.0) for x, y in zip(x_mm, y_mm, strict=True)]


def guide_point_shares(fields: list[AnyField]) -> list[float]:
    """The share of the core each of a guide's own points stands for (``CENTRE_SHARE``,
    ``RIM_SHARE``), for its fields; they add up to 1 at each wavelength."""
    return [
        CENTRE_SHARE if getattr(light, "height_y_mm", 0.0) == 0.0 else RIM_SHARE for light in fields
    ]


def core_points(state: OpticalState) -> list[ObjectPoint]:
    """Points spread evenly over the guide's core (``core_sample_points``), each with its NA,
    at every wavelength of its points, ordered by wavelength."""
    guide = state.light_guide
    assert guide is not None, "only a design with a light guide has a core"
    wavelengths = list(dict.fromkeys(light.wavelength_nm for light in state.fields))
    return [
        ObjectPoint(
            height_x_mm=x,
            height_y_mm=y,
            numerical_aperture=guide.numerical_aperture,
            wavelength_nm=wavelength,
        )
        for wavelength in wavelengths
        for x, y in core_sample_points(guide.diameter_mm / 2.0)
    ]


def compute_core_on_detector(state: OpticalState) -> list[DetectorLight]:
    """The core's light at the detector, one ``DetectorLight`` per wavelength (in the order of
    the guide's): where the rays of points over the whole core land, and the share of the
    light the detector takes. Not for the fast path.

    Raises
    ------
    ValueError
        If there is no detector.
    """
    points = core_points(state)
    return core_light_by_wavelength(
        compute_detector(replace(state, fields=list(points))),
        [point.wavelength_nm for point in points],
    )


def core_light_by_wavelength(
    light: list[DetectorLight], wavelengths_nm: list[float], shares: list[float] | None = None
) -> list[DetectorLight]:
    """The light of points of a guide (each at the wavelength given), one ``DetectorLight`` per
    wavelength: their rays together, and the mean of their fractions, each weighed by the share
    of the core its point stands for (``shares``; equal if left out, as for points sampled by
    equal areas; ``guide_point_shares`` for the guide's own points)."""
    if shares is None:
        shares = [1.0] * len(light)
    grouped = []
    for wavelength in dict.fromkeys(wavelengths_nm):
        mine = [
            (each, share)
            for each, nm, share in zip(light, wavelengths_nm, shares, strict=True)
            if nm == wavelength
        ]
        grouped.append(
            DetectorLight(
                x=np.concatenate([each.x for each, _ in mine]),
                y=np.concatenate([each.y for each, _ in mine]),
                fraction=float(
                    np.average([each.fraction for each, _ in mine], weights=[s for _, s in mine])
                ),
            )
        )
    return grouped


def compute_core_image(state: OpticalState) -> CoreImage:
    """The image of the design's light guide's core (``core_sample_points``, at every
    wavelength of its points). Traces ``CORE_POINT_COUNT`` spots per wavelength: not for the
    fast path."""
    optic = build_optic(state)
    points = core_points(state)
    spots = [trace_spot(state, point, optic) for point in points]
    per_wavelength = len(points) // len({point.wavelength_nm for point in points})
    return core_image_from_spots(spots, per_wavelength)


def core_image_from_spots(
    spots: list[SpotResult], point_count: int, shares: list[float] | None = None
) -> CoreImage:
    """The image the rays of these spots make together, each ray in its place; the spots are
    of ``point_count`` points of the core (at each wavelength), each weighed by the share of
    the core it stands for (``shares``; equal if left out, as for ``core_sample_points``;
    ``guide_point_shares`` for the guide's own points)."""
    if shares is None:
        shares = [1.0] * len(spots)
    position_x = np.concatenate([spot.position_x for spot in spots])
    position_y = np.concatenate([spot.position_y for spot in spots])
    weight = np.concatenate(
        [spot.weight * share for spot, share in zip(spots, shares, strict=True)]
    )
    drawn = np.concatenate([spot.drawn for spot in spots])
    wavelength_nm = np.concatenate(
        [np.full(spot.position_x.size, spot.wavelength_um * 1000.0) for spot in spots]
    )
    total = float(weight.sum())
    if position_x.size == 0 or total <= 0.0:
        empty = np.zeros(0)
        return CoreImage(empty, empty, empty, math.nan, math.nan, math.nan, point_count)
    centroid_x = float(np.sum(weight * position_x) / total)
    centroid_y = float(np.sum(weight * position_y) / total)
    squared = (position_x - centroid_x) ** 2 + (position_y - centroid_y) ** 2
    rms_mm = math.sqrt(float(np.sum(weight * squared) / total))
    return CoreImage(
        x_um=(position_x[drawn] - centroid_x) * 1000.0,
        y_um=(position_y[drawn] - centroid_y) * 1000.0,
        wavelength_nm=wavelength_nm[drawn],
        rms_radius_um=rms_mm * 1000.0,
        centroid_x_mm=centroid_x,
        centroid_y_mm=centroid_y,
        point_count=point_count,
    )
