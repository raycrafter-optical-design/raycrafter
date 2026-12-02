"""The two curves of where the light comes to a focus: the spot size through focus, and the
best focus against field angle (field curvature).

Both are for the selected field (``OpticalState.selected_field``) and both mean something only
where the light does come to a focus. Where it does not, as with a collimated output, the
results are empty and say why (``raycrafter.core.availability``).

Neither re-traces to move the image plane: after the last surface each ray is a straight line
in air (see ``analysis.rms_through_focus``).

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core import availability, focusing
from raycrafter.core.analysis import FastTrace, airy_radius, rms_through_focus, transmitted
from raycrafter.core.beam_profile import airy_note, ray_weights
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.focal_rays import best_offset_on_image
from raycrafter.core.image_surface import (
    image_shape,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields, pupil_points, trace_rays
from raycrafter.core.state import OpticalState

FIELD_CURVATURE_MAX_ANGLE = 10.0  # degrees
FIELD_CURVATURE_POINTS = 11
FIELD_CURVATURE_FAN_RAYS = 21  # rays per fan for the field curvature estimate
THROUGH_FOCUS_POINTS = 161
THROUGH_FOCUS_DEPTHS = 4.0  # the through-focus window spans this many depths of focus
# The most the window reaches beyond the image plane and the best focus.
THROUGH_FOCUS_MAX_MARGIN_MM = 100.0


@dataclass
class ThroughFocusResult:
    """RMS spot radius against image plane position (straight-line propagation of the rays).

    With no focus to show, the arrays are empty, ``best_offset`` is NaN and
    ``unavailable_reason`` says why.
    """

    offsets: np.ndarray  # mm from the current image plane (positive = further from the lens)
    rms_current: np.ndarray  # mm, for the selected field
    best_offset: float  # mm, where the RMS is smallest
    airy_radius: float | None  # mm; None for a parallel beam
    unavailable_reason: str = ""
    airy_note: str = ""  # see ``beam_profile.airy_note``


@dataclass
class FieldCurvatureResult:
    """Best-focus position of tangential and sagittal fans against field angle.

    Shifts are in mm relative to the current image plane (positive = behind it). They are
    NaN at angles where too few rays get through to find a focus. With nothing to show, the
    arrays are empty and ``unavailable_reason`` says why.
    """

    angles: np.ndarray  # degrees
    tangential_shift: np.ndarray
    sagittal_shift: np.ndarray
    unavailable_reason: str = ""


def compute_through_focus(state: OpticalState, fast_trace: FastTrace) -> ThroughFocusResult:
    """RMS spot radius of the selected field for image planes either side of the current one.

    The window spans both the current image plane and the best focus, so both are always
    visible, with a few depths of focus (lambda / NA^2) to spare, and does not reach back
    into the last element. There is a result only where the light comes to a real focus
    (``availability.through_focus_reason``).
    """
    spot = fast_trace.spot
    reason = availability.through_focus_reason(state, spot)
    if reason:
        return ThroughFocusResult(np.empty(0), np.empty(0), float("nan"), None, reason)
    focus_z = focusing.real_focus_z(state, spot)
    assert focus_z is not None  # else there would be a reason
    best_offset = float(focus_z - state.image_z)

    margin = THROUGH_FOCUS_MAX_MARGIN_MM
    if spot.numerical_aperture > 1e-4:
        margin = THROUGH_FOCUS_DEPTHS * spot.depth_of_focus_mm
    margin = float(np.clip(margin, 0.5, THROUGH_FOCUS_MAX_MARGIN_MM))

    behind_last_element = state.last_back_z_ignoring_mirrors() - state.image_z + 0.5
    low = max(min(0.0, best_offset) - margin, min(behind_last_element, best_offset, 0.0))
    high = max(0.0, best_offset) + margin
    offsets = np.linspace(low, high, THROUGH_FOCUS_POINTS)
    # One sample is put on the best focus, so that the curve reaches its lowest point.
    offsets[np.argmin(np.abs(offsets - best_offset))] = best_offset
    return ThroughFocusResult(
        offsets=offsets,
        rms_current=rms_through_focus(spot, offsets),
        best_offset=best_offset,
        airy_radius=airy_radius(spot),
        airy_note=airy_note(state),
    )


def _fan_focus_offset(
    state: OpticalState,
    x: np.ndarray,
    y: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
    weights: np.ndarray,
    coordinate: str,
) -> float:
    """How far to move the image surface for the smallest spread of a fan's rays in
    ``coordinate`` ("x" or "y"). NaN if fewer than three rays are given (too few to define a
    focus; blocked rays are left out by the caller), 0 if they are parallel."""
    if x.size < 3:
        return float("nan")
    slope = slope_x if coordinate == "x" else slope_y
    if np.cov(slope, bias=True, aweights=weights) < 1e-18:
        return 0.0
    return best_offset_on_image(image_shape(state), x, y, slope_x, slope_y, weights, coordinate)


def compute_field_curvature(state: OpticalState) -> FieldCurvatureResult:
    """Best-focus shift of the tangential and sagittal fans for field angles 0 to 10 degrees.

    The selected field's beam is swung through the angles. At each angle a fan of rays
    across the beam is traced to the image (a line in y for tangential, in x for sagittal),
    and its best focus found from the rays (``focal_rays.best_offset_on_image``). Zero means
    the image surface is in focus there; on a curved image the focus is measured from it.
    This is used instead of Optiland's ``FieldCurvature`` class (see agent_docs/analyses.md).

    An object point is moved instead, below the axis, so that its chief ray rises through
    the same angles (see ``fields.swung_to_angle``). There is a result only for a design with
    a field off the axis whose light comes to a focus
    (``availability.field_curvature_reason``).
    """
    reason = availability.field_curvature_reason(state)
    if reason:
        return FieldCurvatureResult(np.empty(0), np.empty(0), np.empty(0), reason)
    angles = np.linspace(0.0, FIELD_CURVATURE_MAX_ANGLE, FIELD_CURVATURE_POINTS)
    optic = build_optic(state)
    swung_fields = [swung_to_angle(state, state.selected_field, angle) for angle in angles]

    # Every angle's two fans (along y, then along x) in one launch and one trace.
    count = FIELD_CURVATURE_FAN_RAYS
    along_y, along_x = pupil_points("line_y", count), pupil_points("line_x", count)
    pupil_x = np.concatenate([along_y[0], along_x[0]])
    pupil_y = np.concatenate([along_y[1], along_x[1]])
    rays = trace_rays(optic, join_rays(launch_fields(state, swung_fields, optic, pupil_x, pupil_y)))
    through = transmitted(rays)
    x, y = np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)
    direction_z = np.asarray(rays.N, dtype=float)
    slope_x = np.asarray(rays.L, dtype=float) / direction_z
    slope_y = np.asarray(rays.M, dtype=float) / direction_z

    tangential: list[float] = []
    sagittal: list[float] = []
    for number in range(angles.size):
        first = number * pupil_x.size
        weights = ray_weights(state, swung_fields[number], pupil_x, pupil_y)
        for coordinate, shifts, start in (
            ("y", tangential, first),
            ("x", sagittal, first + count),
        ):
            fan = slice(start, start + count)
            keep = through[fan]
            shifts.append(
                _fan_focus_offset(
                    state,
                    x[fan][keep],
                    y[fan][keep],
                    slope_x[fan][keep],
                    slope_y[fan][keep],
                    weights[start - first : start - first + count][keep],
                    coordinate,
                )
            )

    return FieldCurvatureResult(angles, np.array(tangential), np.array(sagittal))
