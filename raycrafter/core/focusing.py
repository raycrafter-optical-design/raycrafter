"""Where the image plane belongs: autofocus, "Lock focus" and the image of the source plane.

The image plane is moved only to somewhere that means something (#57):

1. **A real focus.** Behind the last element, the selected field's rays come together: where
   their RMS radius is smallest, it is less than FOCUS_SHRINK of what it is as they leave
   that element. The image plane goes there.
2. **The image of the source plane**, for a collimated output (below 1 mrad RMS, as in
   ``collimation``), when the source plane stands in front of the first lens. In a 4f system
   (a scan mirror at the front focal plane of a scan lens, then a tube lens) this is the
   back focal plane of the tube lens, where the beams of every field angle cross.
3. **Otherwise there is nowhere to put it** and it stays where it is. This is so for a beam
   expander whose source plane is at its first lens, and for light that diverges.

A collimated output may still have a focus far away (any residual convergence, e.g. from
aberrations). It counts only within COLLIMATED_REACH_MM of the image plane, which covers a
narrow beam brought to a focus by a long lens.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core import analysis, gaps
from raycrafter.core.collimation import COLLIMATED_DIVERGENCE_URAD
from raycrafter.core.focal_rays import best_focus_offset
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.state import OpticalState

FOCUS_SHRINK = 0.5  # a focus narrows the light to less than this much of what leaves the lenses
# With a collimated output, a focus further behind the image plane than this is not used.
COLLIMATED_REACH_MM = 600.0
# The source plane counts as standing in front of the first lens if it is further than this.
SOURCE_IN_FRONT_MM = 0.01
FURTHEST_IMAGE_MM = 10000.0  # a focus or image further along the axis than this is none


def focus_z(state: OpticalState) -> float:
    """The z (mm) the image plane should go to for the selected field (see the module docstring).

    If no light reaches the image plane, that is where it already is.

    Raises
    ------
    ValueError
        If there is no focus and no image of the source plane to go to, saying which.
    """
    spot = analysis.trace_spot(state)
    if not spot.has_light:
        return state.image_z
    collimated = _divergence_urad(spot) < COLLIMATED_DIVERGENCE_URAD
    best_z = _real_focus_z(state, spot)
    reach_z = state.image_z + COLLIMATED_REACH_MM if collimated else FURTHEST_IMAGE_MM
    if best_z is not None and best_z <= reach_z:
        return best_z

    if not collimated:
        raise ValueError(
            "The light comes to no focus behind the last lens, so the image plane was left "
            "where it is"
        )
    image_z = source_image_z(state)
    if image_z is None:
        raise ValueError(
            "The output is collimated, so there is no focus: the image plane was left where "
            "it is. (With the source plane in front of the first lens, it goes to the image "
            "of that plane.)"
        )
    return image_z


def source_image_z(state: OpticalState) -> float | None:
    """Where the lenses image the source plane (z in mm, paraxial), for a source plane that
    stands in front of the first lens.

    None if the source plane is at the first lens, or its image is not a real one behind the
    last element (virtual, at infinity, or further than FURTHEST_IMAGE_MM).
    """
    if not state.lenses or state.first_lens_z() - state.source_z <= SOURCE_IN_FRONT_MM:
        return None
    optic = build_optic(state)
    last_surface = optic.surfaces.num_surfaces - 2  # the one before the image surface
    matrix = optic.paraxial.ray_transfer_matrix(1, last_surface, state.selected_field.wavelength_um)
    (a, b), (c, d) = np.asarray(matrix, dtype=float)

    # A ray leaving the axis at the source plane with unit slope, as it leaves the last
    # surface; it crosses the axis again at the image of the source plane.
    distance_mm = state.first_surface_z() - state.source_z
    height = a * distance_mm + b
    slope = c * distance_mm + d
    if slope == 0.0:
        return None
    last_surface_z = next(each.back_z for each in reversed(state.elements) if each.surface_count)
    image_z = float(last_surface_z - height / slope)
    if not state.last_back_z() + gaps.MIN_IMAGE_GAP_MM <= image_z <= FURTHEST_IMAGE_MM:
        return None
    return image_z


def _real_focus_z(state: OpticalState, spot: analysis.SpotResult) -> float | None:
    """The z of the smallest RMS spot behind the last element, or None if that is no focus.

    The rays were traced once to the current image plane and are straight lines in air, so
    the best focus follows from their positions and slopes (``focal_rays.best_focus_offset``)
    with nothing traced again.
    """
    offset_mm = best_focus_offset((spot.position_x, spot.position_y), (spot.slope_x, spot.slope_y))
    best_z = state.image_z + offset_mm
    if not state.last_back_z() < best_z <= FURTHEST_IMAGE_MM:  # also False for NaN
        return None
    offsets = [state.last_back_z() - state.image_z, best_z - state.image_z]
    at_lens, at_best = analysis.rms_through_focus(spot, offsets)
    return best_z if at_best < FOCUS_SHRINK * at_lens else None


def _divergence_urad(spot: analysis.SpotResult) -> float:
    """The RMS angle (µrad) of the spot's rays to their mean direction.

    The same measure as ``collimation.compute_collimation`` takes, from rays already traced
    (they are straight behind the last lens), so that "Lock focus" costs no second trace.
    """
    directions = np.column_stack([spot.slope_x, spot.slope_y, np.ones_like(spot.slope_x)])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    mean = directions.mean(axis=0)
    sines = np.linalg.norm(np.cross(directions, mean / np.linalg.norm(mean)), axis=1)
    return float(np.sqrt(np.mean(sines**2))) * 1e6
