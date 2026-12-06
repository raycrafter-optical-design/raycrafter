"""The shape of the image surface: flat, a bowl (sphere) or a toroid (#191).

The image has two radii of curvature at its vertex, which is at ``image_z``:
``OpticalState.image_tangential_radius_mm`` in the y-z plane (the one the side view shows) and
``image_sagittal_radius_mm`` in the x-z plane. Each is positive with its centre beyond the image
(towards +z along the light's path), as for a lens surface; ``math.inf`` is flat in that plane.

Equal radii make a sphere. Unequal radii make a toroid as Zemax's ``TOROIDAL`` surface defines
it: the circle of the tangential radius in the y-z plane, turned about an axis parallel to y that
lies the sagittal radius beyond the vertex. With one radius flat that is a cylinder.

The image may also have a round clear opening (``OpticalState.image_semi_aperture_mm``,
``set_image_semi_aperture``), which the share of light that gets through counts and the ray fan
leaves rays outside of (not the spots, which show where every ray lands:
``inside_image_aperture``). The radii and the opening belong to
the image: moving the image, by hand, by autofocus or through focus, moves
the surface with its shape.

What this means for results:

- Spots, ray fans, wavefronts and so on are taken where the rays meet the surface, with x and y
  measured square to the axis, as Zemax does.
- "Through focus" and autofocus shift the surface along z, and each ray is taken to where it
  meets the shifted surface (``on_shifted_image``).
- Where a result is about *planes* behind the last lens (the rays drawn through focus, where
  scanned beams cross), each ray is first carried back to the plane through the vertex
  (``on_vertex_plane``).

It has no Qt code.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from raycrafter.core.state import OpticalState

# A smaller radius than this (either sign) is taken to be a mistake.
SMALLEST_IMAGE_RADIUS_MM = 1.0
OPENING_BAR_FRACTION = 0.4  # the bars that mark an opening in the image: this much of its radius
OPENING_BAR_MIN_MM = 1.0  # ... but at least this long
DRAWN_HALF_HEIGHT_MM = 12.5  # a curved image is drawn at least this far from the axis
TOROID_STEPS = 12  # of Newton's method in ``on_shifted_image``; it needs about four
ON_SURFACE_MM = 1e-9  # how close to a toroid that must bring a ray


class ImageShape(NamedTuple):
    """The two radii of curvature of an image surface (mm; ``math.inf`` is flat)."""

    tangential_radius_mm: float = math.inf  # in the y-z plane
    sagittal_radius_mm: float = math.inf  # in the x-z plane

    @property
    def is_flat(self) -> bool:
        """True for a flat image."""
        return math.isinf(self.tangential_radius_mm) and math.isinf(self.sagittal_radius_mm)

    @property
    def is_spherical(self) -> bool:
        """True for a bowl or a flat image: the same radius in both planes."""
        return self.tangential_radius_mm == self.sagittal_radius_mm


FLAT_IMAGE = ImageShape()


def image_shape(state: OpticalState) -> ImageShape:
    """The shape of the design's image surface."""
    return ImageShape(state.image_tangential_radius_mm, state.image_sagittal_radius_mm)


def checked_image_radius(radius_mm: float | None) -> float:
    """The radius as it is kept (``math.inf`` for flat: ``None``, 0 or infinity).

    Raises
    ------
    ValueError
        If it is not a number, or too small.
    """
    if radius_mm is None or radius_mm == 0.0 or math.isinf(radius_mm):
        return math.inf
    if math.isnan(radius_mm) or abs(radius_mm) < SMALLEST_IMAGE_RADIUS_MM:
        raise ValueError(
            f"The image radius must be at least {SMALLEST_IMAGE_RADIUS_MM:g} mm either way, "
            f"or 0 for a flat image, not {radius_mm!r}"
        )
    return float(radius_mm)


def set_image_radius(
    state: OpticalState, radius_mm: float | None, sagittal_radius_mm: float | None = None
) -> None:
    """Curve the image surface, or make it flat.

    Parameters
    ----------
    state : OpticalState
        The bench.
    radius_mm : float or None
        The tangential (y-z) radius; ``None``, 0 or infinity is flat.
    sagittal_radius_mm : float or None
        The sagittal (x-z) radius; 0 or infinity is flat. ``None`` (the default) makes it
        the same as ``radius_mm``: a bowl.

    Raises
    ------
    ValueError
        If a radius is not a number, or too small; nothing is changed then.
    """
    tangential = checked_image_radius(radius_mm)
    sagittal = (
        tangential if sagittal_radius_mm is None else checked_image_radius(sagittal_radius_mm)
    )
    state.image_tangential_radius_mm = tangential
    state.image_sagittal_radius_mm = sagittal


def checked_image_semi_aperture(radius_mm: float | None) -> float | None:
    """The semi-aperture as it is kept: a positive radius (mm), or ``None`` for none.

    Raises
    ------
    ValueError
        If it is not a number, or is negative or infinite. ``None`` and 0 mean no aperture.
    """
    if radius_mm is None or radius_mm == 0.0:
        return None
    if math.isnan(radius_mm) or math.isinf(radius_mm) or radius_mm < 0.0:
        raise ValueError(
            f"The image semi-aperture must be a positive radius in mm, or 0 for none, "
            f"not {radius_mm!r}"
        )
    return float(radius_mm)


def set_image_semi_aperture(state: OpticalState, radius_mm: float | None) -> None:
    """Give the image surface a round clear opening of this radius (mm), centred on the axis,
    or take it away (``None`` or 0): a sensor's edge, a field stop at the image, a pinhole or a
    fibre core (#225). Rays that reach the surface outside it count as lost in the share of
    the light that gets through (``inside_image_aperture``).

    Raises
    ------
    ValueError
        If the radius is negative or not a number; nothing is changed then.
    """
    state.image_semi_aperture_mm = checked_image_semi_aperture(radius_mm)


def inside_image_aperture(state: OpticalState, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """Which rays that meet the image surface at (x, y) are inside its clear opening (True
    everywhere when it has none). x and y are measured square to the axis, as the traced
    rays' are.

    The trace itself stops nothing at the image surface. Zemax's ray fan leaves out the rays
    that land outside it (``analysis.compute_ray_fan``, #228) and so does the share of the light
    that gets through (``raycrafter.core.vignetting``); both call this. Its spot operands (RMS
    against field) are not cut by it, and neither are RayCrafter's spots and wavefronts.
    """
    x, y = np.broadcast_arrays(np.asarray(x_mm, dtype=float), np.asarray(y_mm, dtype=float))
    if state.image_semi_aperture_mm is None:
        return np.ones(x.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        return np.hypot(x, y) <= state.image_semi_aperture_mm


def _circle_sag(radius_mm: float, squared_height: np.ndarray) -> np.ndarray:
    """The sag of a circle (or, from x^2 + y^2, a sphere) of this radius; NaN beyond it."""
    if math.isinf(radius_mm):
        return np.zeros_like(squared_height)
    with np.errstate(invalid="ignore"):
        return squared_height / (radius_mm * (1.0 + np.sqrt(1.0 - squared_height / radius_mm**2)))


def image_sag_mm(shape: ImageShape, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """How far (mm, along z) the image surface lies beyond its vertex at (x, y).

    NaN where the surface does not reach.
    """
    x, y = np.broadcast_arrays(np.asarray(x_mm, dtype=float), np.asarray(y_mm, dtype=float))
    if shape.is_spherical:
        return _circle_sag(shape.tangential_radius_mm, x**2 + y**2)

    in_yz = _circle_sag(shape.tangential_radius_mm, y**2)
    sagittal = shape.sagittal_radius_mm
    if math.isinf(sagittal):
        return in_yz + 0.0 * x
    # Each point of the y-z circle goes round a circle about the axis of the toroid, whose
    # radius there is the sagittal radius less the sag of the y-z circle.
    around = sagittal - in_yz
    with np.errstate(invalid="ignore", divide="ignore"):
        further = x**2 / (around + np.sign(around) * np.sqrt(around**2 - x**2))
    return np.where(around * sagittal > 0.0, in_yz + further, np.nan)


def _sag_gradient(shape: ImageShape, x: np.ndarray, y: np.ndarray) -> tuple:
    """d sag / dx and d sag / dy of the image surface at (x, y)."""
    tangential, sagittal = shape
    with np.errstate(invalid="ignore", divide="ignore"):
        if shape.is_spherical:
            if shape.is_flat:
                return np.zeros_like(x), np.zeros_like(y)
            height = tangential - image_sag_mm(shape, x, y)
            return x / height, y / height

        in_yz = _circle_sag(tangential, y**2)
        slope_in_yz = 0.0 * y if math.isinf(tangential) else y / (tangential - in_yz)
        if math.isinf(sagittal):
            return 0.0 * x, slope_in_yz
        around = sagittal - in_yz
        half_chord = np.sqrt(around**2 - x**2)
        return np.sign(around) * x / half_chord, slope_in_yz * np.abs(around) / half_chord


def on_shifted_image(
    shape: ImageShape,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
    offset_mm: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where straight rays that end on the image surface at (x, y), with these slopes (dx/dz,
    dy/dz), meet it once it is moved ``offset_mm`` along z.

    The arrays and ``offset_mm`` are broadcast together.

    Returns
    -------
    x_mm, y_mm : numpy.ndarray
        Where each ray meets the moved surface; NaN if it misses it.
    rate_x, rate_y : numpy.ndarray
        How fast that point moves as the surface moves on (mm per mm): the slopes
        themselves for a flat image.
    """
    if shape.is_flat:
        x, y = x_mm + slope_x * offset_mm, y_mm + slope_y * offset_mm
        return x, y, np.broadcast_to(slope_x, x.shape), np.broadcast_to(slope_y, y.shape)
    sag = image_sag_mm(shape, x_mm, y_mm)
    if shape.is_spherical:
        along = _along_to_sphere(
            shape.tangential_radius_mm, x_mm, y_mm, slope_x, slope_y, sag, offset_mm
        )
    else:
        along = _along_to_toroid(shape, x_mm, y_mm, slope_x, slope_y, sag, offset_mm)
    x, y = x_mm + slope_x * along, y_mm + slope_y * along
    # Along a ray the surface's height changes too, which speeds the point up or slows it.
    gradient_x, gradient_y = _sag_gradient(shape, x, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        faster = 1.0 / (1.0 - (gradient_x * slope_x + gradient_y * slope_y))
    return x, y, slope_x * faster, slope_y * faster


def _along_to_sphere(radius_mm, x_mm, y_mm, slope_x, slope_y, sag, offset_mm) -> np.ndarray:
    """How far along z from its end each ray meets a spherical image moved ``offset_mm``."""
    # The point (x + slope_x t, y + slope_y t, sag + t) on the sphere whose centre is at
    # z = offset + radius: a quadratic in t, of which the root near the offset is wanted.
    from_centre = sag - offset_mm - radius_mm
    a = slope_x**2 + slope_y**2 + 1.0
    b = 2.0 * (x_mm * slope_x + y_mm * slope_y + from_centre)
    c = x_mm**2 + y_mm**2 + from_centre**2 - radius_mm**2
    with np.errstate(invalid="ignore"):
        root = np.sqrt(b**2 - 4.0 * a * c)
    first, second = (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)
    return np.where(np.abs(first - offset_mm) < np.abs(second - offset_mm), first, second)


def _along_to_toroid(shape, x_mm, y_mm, slope_x, slope_y, sag, offset_mm) -> np.ndarray:
    """How far along z from its end each ray meets a toroidal image moved ``offset_mm``, by
    Newton's method; NaN where it does not."""
    along = np.broadcast_arrays(offset_mm + 0.0 * (x_mm + slope_x))[0]
    for _step in range(TOROID_STEPS):
        x, y = x_mm + slope_x * along, y_mm + slope_y * along
        # How far the ray's point lies beyond the moved surface.
        beyond = sag + along - offset_mm - image_sag_mm(shape, x, y)
        if not np.any(np.abs(beyond) > ON_SURFACE_MM):  # a ray that misses is NaN
            break
        gradient_x, gradient_y = _sag_gradient(shape, x, y)
        with np.errstate(invalid="ignore", divide="ignore"):
            along = along - beyond / (1.0 - gradient_x * slope_x - gradient_y * slope_y)
    return np.where(np.abs(beyond) <= ON_SURFACE_MM, along, np.nan)


def on_vertex_plane(
    state: OpticalState,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Where straight rays that end on the image surface at (x, y), with these slopes (dx/dz,
    dy/dz), cross the plane through its vertex."""
    sag = image_sag_mm(image_shape(state), x_mm, y_mm)
    return x_mm - slope_x * sag, y_mm - slope_y * sag


def image_aperture_marks(state: OpticalState) -> tuple[np.ndarray, np.ndarray]:
    """Where to draw the image's clear opening in the side view: z and y (mm) of four points,
    for two short bars (as ``connect="pairs"`` joins them) standing on the image surface at
    the opening's edge, above and below the axis, and reaching outwards from it. Empty for an
    image with no opening.
    """
    radius_mm = state.image_semi_aperture_mm
    if radius_mm is None:
        return np.empty(0), np.empty(0)
    edge_y = np.array([radius_mm, -radius_mm])
    bar_mm = max(OPENING_BAR_FRACTION * radius_mm, OPENING_BAR_MIN_MM)
    edge_z = state.image_z + image_sag_mm(image_shape(state), np.zeros(2), edge_y)
    z = np.repeat(edge_z, 2)
    y = np.array([radius_mm, radius_mm + bar_mm, -radius_mm, -radius_mm - bar_mm])
    return z, y


def image_half_height_mm(state: OpticalState) -> float:
    """How far from the axis the side view's curve of the image is drawn: as far as the widest
    lens, if the tangential circle reaches that far."""
    widest = max((lens.semi_aperture for lens in state.lenses), default=DRAWN_HALF_HEIGHT_MM)
    return min(max(widest, DRAWN_HALF_HEIGHT_MM), abs(state.image_tangential_radius_mm))


def image_profile(state: OpticalState, half_height_mm: float, points: int = 81) -> tuple:
    """The image surface in the side view (its tangential section), out to ``half_height_mm``
    (less if the circle ends sooner): its z and y (mm, on the bench path). A straight line is
    given by its two ends."""
    reach = min(half_height_mm, abs(state.image_tangential_radius_mm))
    if math.isinf(state.image_tangential_radius_mm):
        points = 2
    y = np.linspace(-reach, reach, points)
    return state.image_z + image_sag_mm(image_shape(state), 0.0 * y, y), y
