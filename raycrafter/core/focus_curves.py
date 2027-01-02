"""The two curves of where the light comes to a focus: the spot size through focus, and the
tangential and sagittal focus against field angle (field curvature, as Zemax defines it).

Both are for the selected field (``OpticalState.selected_field``) and both mean something only
where the light does come to a focus. Where it does not, as with a collimated output, the
results are empty and say why (``raycrafter.core.availability``).

Neither re-traces to move the image plane: after the last surface each ray is a straight line
in air (see ``spots.rms_through_focus``).

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core import availability, focusing, scanners
from raycrafter.core.analysis import FastTrace
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.cylinders import cylinder_reason
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.field_names import scan_line
from raycrafter.core.fields import largest_field_angle_deg, swung_to_angle
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    trace_reference_rays,
)
from raycrafter.core.spots import rms_through_focus, single_airy_radius
from raycrafter.core.state import OpticalState

FIELD_CURVATURE_POINTS = 11  # from 0 to the design's largest field angle
# How far from the chief ray (in units of the beam's radius) the rays that give the focus are.
# Small enough to be the limit of a thin pencil, large enough that a ray's slightly different
# aim (when the stop is filled) does not show.
FIELD_CURVATURE_PUPIL_STEP = 1e-3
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
    """Tangential and sagittal focus against field angle, as Zemax's Field Curvature plot.

    Shifts are in mm along z from the image surface (positive = behind it). They are NaN at
    angles where the chief ray is blocked, or a ray near it missed a surface. With nothing
    to show, the arrays are empty and ``unavailable_reason`` says why.
    """

    angles: np.ndarray  # degrees
    tangential_shift: np.ndarray
    sagittal_shift: np.ndarray
    unavailable_reason: str = ""
    angle_label: str = scanners.FIELD_ANGLE_LABEL  # the angle axis (``sweep_angle_label``)
    scan_line: str = ""  # which line of a scan it follows (``field_names.scan_line``)
    # What to say of a curve missing because its section comes to no focus at all (a
    # cylinder's section with no power, #401), e.g. "No sagittal focus"; "" for none.
    note: str = ""

    @property
    def max_angle_deg(self) -> float:
        """The last angle, the design's most oblique field (NaN with nothing to show)."""
        return float(self.angles[-1]) if self.angles.size else float("nan")

    @property
    def axial_shift_mm(self) -> float:
        """Where both curves start: the on-axis focus of the thin pencil (the paraxial focus),
        from the image surface. It differs from the best focus of the whole beam by the
        spherical aberration. Where the chief ray is blocked on the axis, the first angle with a
        value is used; 0 with no curves."""
        both = np.concatenate([self.tangential_shift[:, None], self.sagittal_shift[:, None]], 1)
        for at_angle in both:
            if np.isfinite(at_angle).any():
                return float(at_angle[np.isfinite(at_angle)].mean())
        return 0.0


def compute_through_focus(state: OpticalState, fast_trace: FastTrace) -> ThroughFocusResult:
    """RMS spot radius of the selected field for image planes either side of the current one.

    The window spans both the current image plane and the best focus, so both are always
    visible, with a few depths of focus (lambda / NA^2) to spare, and does not reach back
    into the last element. There is a result only where the light comes to a real focus
    (``availability.through_focus_reason``).
    """
    spot = fast_trace.spot
    reason = light_guide_reason(state, "through_focus") or availability.through_focus_reason(
        state, spot
    )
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
        airy_radius=single_airy_radius(state, spot),  # none with a cylinder (#477)
        airy_note=airy_note(state),
    )


# Two rays whose slopes differ by less than this are parallel (rounding is about 1e-16; rays
# FIELD_CURVATURE_PUPIL_STEP apart through a lens of 10 m focal length still differ by 1e-7).
PARALLEL_SLOPE_DIFFERENCE = 1e-13


def _crossing_shift(
    position_a: np.ndarray,
    slope_a: np.ndarray,
    z_a: np.ndarray,
    position_b: np.ndarray,
    slope_b: np.ndarray,
    z_b: np.ndarray,
) -> np.ndarray:
    """How far (mm, along z) from ``z_a`` two straight rays cross, seen in one plane.

    Each ray is at ``position`` (x or y) and ``z``, heading with ``slope`` (dx/dz or dy/dz).
    NaN where they are parallel or a value is not finite.
    """
    converging = slope_a - slope_b
    # Parallel but for rounding (a section with no power, #401): no crossing, not 1e34 mm.
    converging = np.where(np.abs(converging) < PARALLEL_SLOPE_DIFFERENCE, np.nan, converging)
    with np.errstate(invalid="ignore", divide="ignore"):
        crossing_z = (position_b - position_a + slope_a * z_a - slope_b * z_b) / converging
    return crossing_z - z_a


def compute_field_curvature(state: OpticalState) -> FieldCurvatureResult:
    """Tangential and sagittal focus shift against field angle, from 0 to the design's most
    oblique field (``fields.largest_field_angle_deg``, as the distortion curve), as Zemax's
    Field Curvature plot defines them and spans them.

    The selected field's beam is swung through the angles. At each angle the chief ray is
    traced with four rays very close to it (``FIELD_CURVATURE_PUPIL_STEP`` of the beam's
    radius, either side of it in y and in x). The tangential focus is where the two rays
    on either side in y cross, the sagittal focus where the two on either side in x cross
    (Coddington's focal lines, the limit of a very thin pencil about the chief ray). Each is
    given as its distance along z from where the chief ray meets the image surface, so zero
    means the image surface is in focus there; on a curved image it is measured from the
    surface. Where the image is in a medium (glass, water) the distance is in air, as Zemax's
    plot gives it: the rays are first refracted out of the medium at the image surface, so
    the shift is about 1/n of the distance in the medium. Like Zemax's, it ignores what a rim
    or mirror blocks of the rays near the chief ray, but not of the chief ray itself: it is NaN
    where that is blocked. The fan of rays across the whole beam, whose best focus the old
    version gave, mixes in spherical aberration and coma (#215).
    Optiland's ``FieldCurvature`` class is not used (see agent_docs/analyses.md).

    With scanning mirrors part way along the path (#375) the fast scanner is turned instead,
    and the tangential plane is the one it scans in: where that is nearer x than y (a mirror
    turning the light to the side), the fans in x and y swap roles.

    An object point is moved instead, below the axis, so that its chief ray rises through
    the same angles (see ``fields.swung_to_angle``). There is a result only for a design with
    a field off the axis whose light comes to a focus
    (``availability.field_curvature_reason``).
    """
    reason = (
        light_guide_reason(state, "field_curvature")
        or cylinder_reason(state, "field_curvature")
        or availability.field_curvature_reason(state)
    )
    if reason:
        return FieldCurvatureResult(np.empty(0), np.empty(0), np.empty(0), reason)
    angles = np.linspace(0.0, largest_field_angle_deg(state), FIELD_CURVATURE_POINTS)
    optic = build_optic(state)
    swung_fields = [swung_to_angle(state, state.selected_field, angle) for angle in angles]

    # Each angle's five rays (the chief ray, then +y, -y, +x, -x) in one launch and one trace.
    step = FIELD_CURVATURE_PUPIL_STEP
    pupil_x = np.array([0.0, 0.0, 0.0, step, -step])
    pupil_y = np.array([0.0, step, -step, 0.0, 0.0])
    # Obstructions do not count: a central one would block every chief ray (#374), and Zemax's
    # field curvature sees no apertures either.
    rays = trace_reference_rays(
        optic, join_rays(launch_fields(state, swung_fields, optic, pupil_x, pupil_y))
    )

    def per_angle(values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float).reshape(angles.size, pupil_x.size)

    x, y, z = per_angle(rays.x), per_angle(rays.y), per_angle(rays.z)
    # Zemax gives the shift in air even where the image is inside a medium: the rays are carried
    # on as they would leave the image surface into air (the transverse part of n times the
    # direction is kept), so a focus n' deep in glass is quoted as n' / n'. See the docstring.
    index = image_index(state, state.selected_field.wavelength_nm)
    direction_x, direction_y = index * per_angle(rays.L), index * per_angle(rays.M)
    with np.errstate(invalid="ignore"):
        direction_z = np.sqrt(1.0 - direction_x**2 - direction_y**2)
    slope_x, slope_y = direction_x / direction_z, direction_y / direction_z
    chief_z = z[:, 0]
    # Where the chief ray itself is blocked or lost there is no light to curve over (the plot
    # would run off to huge values where a lens or mirror cuts the beam off).
    chief_found = per_angle(transmitted(rays))[:, 0].astype(bool) & np.isfinite(chief_z)
    in_y = _crossing_shift(y[:, 1], slope_y[:, 1], z[:, 1], y[:, 2], slope_y[:, 2], z[:, 2])
    in_x = _crossing_shift(x[:, 3], slope_x[:, 3], z[:, 3], x[:, 4], slope_x[:, 4], z[:, 4])
    # Along z from the chief ray's own point on the surface (the crossing is measured from the
    # first of its two rays, which are a hair either side of it).
    in_y = in_y + z[:, 1] - chief_z
    in_x = in_x + z[:, 3] - chief_z
    # Rays that stay parallel never cross: a section with no power (a cylinder's, #401) has no
    # focus, NaN as for a blocked ray (Zemax gives 0 there).
    in_y, in_x = (np.where(np.isfinite(shift), shift, np.nan) for shift in (in_y, in_x))
    # The tangential plane is the plane of the sweep: y, unless a scanner sweeps nearer x.
    sweep_x, sweep_y = scanners.sweep_direction(state, state.selected_field)
    tangential, sagittal = (in_x, in_y) if abs(sweep_x) > abs(sweep_y) else (in_y, in_x)
    tangential = np.where(chief_found, tangential, np.nan)
    sagittal = np.where(chief_found, sagittal, np.nan)
    unfocused = [
        name
        for name, shift in (("tangential", tangential), ("sagittal", sagittal))
        if chief_found.any() and not np.isfinite(shift[chief_found]).any()
    ]
    return FieldCurvatureResult(
        angles,
        tangential,
        sagittal,
        angle_label=scanners.sweep_angle_label(state),
        scan_line=scan_line(state, state.selected_field_index),
        note=f"No {' or '.join(unfocused)} focus" if unfocused else "",
    )
