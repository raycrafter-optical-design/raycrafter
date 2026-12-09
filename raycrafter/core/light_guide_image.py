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

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from raycrafter.core.analysis import SpotResult, trace_spot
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


def compute_core_image(state: OpticalState) -> CoreImage:
    """The image of the design's light guide's core (``core_sample_points``, at every
    wavelength of its points). Traces 19 spots per wavelength: not for the fast path."""
    guide = state.light_guide
    assert guide is not None, "only a design with a light guide has a core to image"
    optic = build_optic(state)
    wavelengths = list(dict.fromkeys(light.wavelength_nm for light in state.fields))
    points = core_sample_points(guide.diameter_mm / 2.0)
    spots = [
        trace_spot(
            state,
            ObjectPoint(
                height_x_mm=x,
                height_y_mm=y,
                numerical_aperture=guide.numerical_aperture,
                wavelength_nm=wavelength,
            ),
            optic,
        )
        for wavelength in wavelengths
        for x, y in points
    ]
    return core_image_from_spots(spots, len(points))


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
