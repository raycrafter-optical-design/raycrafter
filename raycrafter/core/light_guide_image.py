"""The image of a light guide's core: its spot diagram as an extended source (#330).

A light guide (``raycrafter.core.light_guide``) is not one field but a disc of emitters, each
sending out a cone of its NA. Its spot diagram is therefore the image of the whole core: the
rays of points spread evenly over the core, at every wavelength, in their places on the image
plane rather than each about its own centroid (Rob, 261209).

``compute_core_image`` samples the core on a hexagonal grid (``core_sample_points``: 19 points,
equal areas, so equal weights), every point with its cone weighted by the beam profile as any
of the guide's points is (``beam_profile.ray_weights``). It traces 19 spots per wavelength:
for the slow path. ``core_image_from_spots`` makes the same picture from spots already traced,
such as those of the guide's own points (the centre and the rim above and below) on the fast
path, which is what the spot diagram shows while something is dragged.

``compute_core_on_detector`` is the detector's view of the same points: where their light
lands and how much of it the detector takes, at each wavelength (``core_light_by_wavelength``
groups any points' light so, as the fast path's of the guide's own points).

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.analysis import DetectorLight, SpotResult, compute_detector, trace_spot
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.state import ObjectPoint, OpticalState

# The hexagonal grid's spacing, in core radii: 1, 6, 6 and 6 points at 0, 0.5, 0.87 and 1 radius.
GRID_SPACING = 0.5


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
    """Points (x, y in mm) spread evenly over a core of this radius: those of a hexagonal grid
    ``GRID_SPACING`` radii apart that lie in the core, the centre first."""
    spacing = GRID_SPACING
    steps = math.ceil(1.0 / spacing) + 1
    points = []
    for row in range(-steps, steps + 1):
        for column in range(-steps, steps + 1):
            x = (column + 0.5 * row) * spacing
            y = row * spacing * math.sqrt(3.0) / 2.0
            if math.hypot(x, y) <= 1.0 + 1e-9:
                points.append((x * radius_mm + 0.0, y * radius_mm + 0.0))
    points.sort(key=lambda point: math.hypot(*point))
    return points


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
    light: list[DetectorLight], wavelengths_nm: list[float]
) -> list[DetectorLight]:
    """The light of points of a guide (each at the wavelength given), one ``DetectorLight`` per
    wavelength: their rays together, and the mean of their shares (each point sends out as
    much light: the core is sampled by equal areas)."""
    grouped = []
    for wavelength in dict.fromkeys(wavelengths_nm):
        mine = [each for each, nm in zip(light, wavelengths_nm, strict=True) if nm == wavelength]
        grouped.append(
            DetectorLight(
                x=np.concatenate([each.x for each in mine]),
                y=np.concatenate([each.y for each in mine]),
                fraction=float(np.mean([each.fraction for each in mine])),
            )
        )
    return grouped


def compute_core_image(state: OpticalState) -> CoreImage:
    """The image of the design's light guide's core (``core_sample_points``, at every
    wavelength of its points). Traces 19 spots per wavelength: not for the fast path."""
    optic = build_optic(state)
    points = core_points(state)
    spots = [trace_spot(state, point, optic) for point in points]
    per_wavelength = len(points) // len({point.wavelength_nm for point in points})
    return core_image_from_spots(spots, per_wavelength)


def core_image_from_spots(spots: list[SpotResult], point_count: int) -> CoreImage:
    """The image the rays of these spots make together, each ray in its place; the spots are
    of ``point_count`` points of the core (at each wavelength)."""
    position_x = np.concatenate([spot.position_x for spot in spots])
    position_y = np.concatenate([spot.position_y for spot in spots])
    weight = np.concatenate([spot.weight for spot in spots])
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
