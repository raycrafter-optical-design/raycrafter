"""Where straight rays come to their smallest RMS spot, found from their positions and slopes.

Behind the last lens the rays travel in straight lines, so the best focus follows from where
they are and where they are heading, with nothing traced again. Autofocus (``c.focusing``),
rays through focus (``c.focal_rays``), the focus curves and the key planes all use this.

It has no Qt code.
"""

from __future__ import annotations

import math

import numpy as np

from raycrafter.core.beam_profile import weighted_mean
from raycrafter.core.image_surface import ImageShape, on_shifted_image

CURVED_FOCUS_STEPS = 4  # of ``best_offset_on_image``; each gains many digits


def best_focus_offset(positions: tuple, slopes: tuple, weights: np.ndarray) -> float:
    """The offset t along z that minimises the RMS radius of straight rays at
    position + slope t, from setting its derivative to zero:
    t = -(cov(x, x') + cov(y, y')) / (var(x') + var(y')), each ray counted by its weight."""
    covariance = variance = 0.0
    for position, slope in zip(positions, slopes):
        from_mean = slope - weighted_mean(slope, weights)
        covariance += weighted_mean(
            (position - weighted_mean(position, weights)) * from_mean, weights
        )
        variance += weighted_mean(from_mean**2, weights)
    return float(-covariance / variance) if variance > 0.0 else float("nan")


def best_offset_on_image(
    shape: ImageShape,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
    weights: np.ndarray,
    coordinates: str = "xy",
) -> float:
    """How far (mm) to move the image surface for the smallest RMS of these rays on it, taken
    over the ``coordinates`` given ("x", "y" or "xy"); NaN if they have no focus.

    The rays end on the image surface where it is. For a flat image this is
    ``best_focus_offset``; for a curved one that is repeated from each new place.
    """
    offset = 0.0
    for _attempt in range(1 if shape.is_flat else CURVED_FOCUS_STEPS):
        x, y, rate_x, rate_y = on_shifted_image(shape, x_mm, y_mm, slope_x, slope_y, offset)
        pairs = {"x": (x, rate_x), "y": (y, rate_y)}
        offset += best_focus_offset(
            tuple(pairs[name][0] for name in coordinates),
            tuple(pairs[name][1] for name in coordinates),
            weights,
        )
        if not math.isfinite(offset):
            break
    return offset
