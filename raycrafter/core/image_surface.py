"""The shape of the image surface: flat, or a sphere (#191).

``OpticalState.image_radius_mm`` is the radius of curvature of the image at its vertex, which
is at ``image_z``; positive with the centre beyond it (towards +z along the light's path), as
for a lens surface. ``math.inf`` is flat. The radius belongs to the image: moving the image,
by hand, by autofocus or through focus, moves the surface with its shape.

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

import numpy as np

from raycrafter.core.state import OpticalState

# A smaller radius than this (either sign) is taken to be a mistake.
SMALLEST_IMAGE_RADIUS_MM = 1.0
DRAWN_HALF_HEIGHT_MM = 12.5  # a curved image is drawn at least this far from the axis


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


def set_image_radius(state: OpticalState, radius_mm: float | None) -> None:
    """Curve the image surface to this radius, or make it flat (``None`` or 0).

    Raises
    ------
    ValueError
        If the radius is not a number, or too small; nothing is changed then.
    """
    state.image_radius_mm = checked_image_radius(radius_mm)


def image_sag_mm(radius_mm: float, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """How far (mm, along z) the image surface lies beyond its vertex at (x, y).

    NaN where the sphere does not reach that far from the axis.
    """
    squared = np.asarray(x_mm, dtype=float) ** 2 + np.asarray(y_mm, dtype=float) ** 2
    if math.isinf(radius_mm):
        return np.zeros_like(squared)
    with np.errstate(invalid="ignore"):
        return squared / (radius_mm * (1.0 + np.sqrt(1.0 - squared / radius_mm**2)))


def on_shifted_image(
    radius_mm: float,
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
    if math.isinf(radius_mm):
        x, y = x_mm + slope_x * offset_mm, y_mm + slope_y * offset_mm
        return x, y, np.broadcast_to(slope_x, x.shape), np.broadcast_to(slope_y, y.shape)
    sag = image_sag_mm(radius_mm, x_mm, y_mm)
    # The point (x + slope_x t, y + slope_y t, sag + t) on the sphere whose centre is at
    # z = offset + radius: a quadratic in t, of which the root near the offset is wanted.
    from_centre = sag - offset_mm - radius_mm
    a = slope_x**2 + slope_y**2 + 1.0
    b = 2.0 * (x_mm * slope_x + y_mm * slope_y + from_centre)
    c = x_mm**2 + y_mm**2 + from_centre**2 - radius_mm**2
    with np.errstate(invalid="ignore"):
        root = np.sqrt(b**2 - 4.0 * a * c)
    first, second = (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)
    along = np.where(np.abs(first - offset_mm) < np.abs(second - offset_mm), first, second)
    x, y = x_mm + slope_x * along, y_mm + slope_y * along
    # Along a ray the surface's height changes too: d sag / dx = x / (radius - sag).
    height = radius_mm - image_sag_mm(radius_mm, x, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        faster = 1.0 / (1.0 - (x * slope_x + y * slope_y) / height)
    return x, y, slope_x * faster, slope_y * faster


def on_vertex_plane(
    state: OpticalState,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Where straight rays that end on the image surface at (x, y), with these slopes (dx/dz,
    dy/dz), cross the plane through its vertex."""
    sag = image_sag_mm(state.image_radius_mm, x_mm, y_mm)
    return x_mm - slope_x * sag, y_mm - slope_y * sag


def image_half_height_mm(state: OpticalState) -> float:
    """How far from the axis a curved image is drawn: as far as the widest lens, if the
    sphere reaches that far."""
    widest = max((lens.semi_aperture for lens in state.lenses), default=DRAWN_HALF_HEIGHT_MM)
    return min(max(widest, DRAWN_HALF_HEIGHT_MM), abs(state.image_radius_mm))


def image_profile(state: OpticalState, half_height_mm: float, points: int = 81) -> tuple:
    """The image surface in the side view, out to ``half_height_mm`` (less if the sphere ends
    sooner): its z and y (mm, on the bench path)."""
    reach = min(half_height_mm, abs(state.image_radius_mm))
    y = np.linspace(-reach, reach, points)
    return state.image_z + image_sag_mm(state.image_radius_mm, 0.0 * y, y), y
