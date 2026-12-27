"""Whether two traces of one design show the same (``rays_agree``, ``spots_agree``).

The window aims a design's fields at the stop from the last redraw's solution, and once edits
have settled it aims them afresh (``gui.exact_spots``). Both solve the rays to the same targets, so
the two nearly always agree to far below what is shown, and nothing need be drawn again.

This module has no Qt code.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from raycrafter.core.analysis import FastTrace, StopSetValues
from raycrafter.core.spots import SpotResult

SPOT_TOLERANCE = 1e-4  # of a spot's RMS radius: less than its readout's last digit
DRAWN_SPOT_TOLERANCE = 1e-2  # the same, of a dot in the spot diagram
SPOT_FLOOR_MM = 1e-7  # below this a difference is rounding, however small the spot
CHIEF_RAY_TOLERANCE_MM = 1e-4  # of where a chief ray or a spot's centroid lands
STOP_VALUE_TOLERANCE = 1e-5  # of a beam diameter, chief ray height or NA that the stop sets
DRAWN_RAY_TOLERANCE_MM = 1e-3  # of a ray drawn on the bench: far less than a pixel


def spots_agree(first: list[SpotResult], second: list[SpotResult]) -> bool:
    """Whether every field's spot has the same rays, centroid and RMS radius."""
    return len(first) == len(second) and all(
        _spot_agrees(one, other) for one, other in zip(first, second, strict=True)
    )


def rays_agree(first: FastTrace, second: FastTrace) -> bool:
    """Whether the rays drawn, the chief rays' image points and what the stop sets are the same:
    all that a settled redraw shows of the rays but the spots. (The light on the detector is
    traced again by the window's slower plots, with nothing remembered.)"""
    if len(first.paths) != len(second.paths):
        return False
    paths_agree = all(
        _close(getattr(one, axis), getattr(other, axis), DRAWN_RAY_TOLERANCE_MM)
        for one, other in zip(first.paths, second.paths, strict=True)
        for axis in "xyz"
    )
    points, other_points = (
        np.array(trace.chief_ray_image_points, dtype=float) for trace in (first, second)
    )
    return (
        paths_agree
        and _close(points, other_points, CHIEF_RAY_TOLERANCE_MM)
        and _close(_stop_values(first), _stop_values(second), STOP_VALUE_TOLERANCE)
    )


def _spot_agrees(one: SpotResult, other: SpotResult) -> bool:
    if (one.pattern_rays_through, one.measured_by) != (
        other.pattern_rays_through,
        other.measured_by,
    ):
        return False
    radius_mm = float(np.nan_to_num(other.rms_radius))
    tolerance_mm = max(SPOT_TOLERANCE * radius_mm, SPOT_FLOOR_MM)
    dot_tolerance_mm = max(DRAWN_SPOT_TOLERANCE * radius_mm, SPOT_FLOOR_MM)
    return (
        _close(one.rms_radius, other.rms_radius, tolerance_mm)
        and _close(one.centroid_y, other.centroid_y, max(tolerance_mm, CHIEF_RAY_TOLERANCE_MM))
        and _close(one.x, other.x, dot_tolerance_mm)
        and _close(one.y, other.y, dot_tolerance_mm)
        and _close(one.numerical_aperture, other.numerical_aperture, STOP_VALUE_TOLERANCE)
    )


def _stop_values(trace: FastTrace) -> np.ndarray:
    """What the stop sets for every field, by rows; NaN where it sets nothing."""
    empty = StopSetValues()
    rows = [dataclasses.astuple(values or empty) for values in trace.stop_values]
    return np.array(rows, dtype=float)


def _close(one: np.ndarray | float, other: np.ndarray | float, tolerance: float) -> bool:
    """Whether two arrays have one shape, NaN in the same places and values this close."""
    one, other = np.asarray(one, dtype=float), np.asarray(other, dtype=float)
    return one.shape == other.shape and bool(
        np.allclose(one, other, rtol=0.0, atol=tolerance, equal_nan=True)
    )
