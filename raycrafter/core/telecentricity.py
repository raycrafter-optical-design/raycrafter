"""The angle at which light meets the image, against image height (#229): Zemax's "Incident
Angle vs. Image Height".

An image-side telecentric design has its chief rays meeting the image square on (0 degrees)
at every height. That matters to a detector whose pixels take light only from near the normal,
to a scan lens whose spot must not walk as it is focused, and to a microscope objective's
image. Here the selected field is swung from the axis to the design's largest angle
(``fields.swung_to_angle``, as the other sweeps), and three rays of each are traced: the chief
ray and the two marginal rays at the top and bottom of the pupil (pupil y = +1 and -1).

Each ray's angle is to the normal of the image surface where it lands (the axis for a flat
image plane), in the plane through the axis and the chief ray's point: positive where the
ray heads away from the axis. The image height is the chief ray's distance from the axis.

A collimated output has no image, so none.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from raycrafter.core.analysis import transmitted
from raycrafter.core.availability import has_afocal_output
from raycrafter.core.field_sweep import checked_max_angle, why_no_sweep
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.image_surface import image_sag_mm, image_shape
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_reference_rays,
)
from raycrafter.core.state import OpticalState

POINTS = 21  # field angles from 0 to the largest
AFOCAL_REASON = "No image: the design's output is collimated"
# The rays traced for each angle, as pupil (x, y): the chief ray, then the top and bottom
# marginal rays.
RAY_NAMES = ("chief", "upper marginal", "lower marginal")
PUPIL_POINTS = (np.zeros(3), np.array([0.0, 1.0, -1.0]))
SLOPE_STEP_MM = 1e-4  # for the normal of a curved image surface, by differences


@dataclass
class IncidentAngleResult:
    """The angles (degrees) at which three rays of the selected field meet the image, as it is
    swung through field angles. NaN where a ray is blocked."""

    field_index: int
    field_angles_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    image_height_mm: np.ndarray = field(default_factory=lambda: np.empty(0))  # the chief ray's
    # One row per ray of ``RAY_NAMES``, one column per field angle.
    angles_deg: np.ndarray = field(default_factory=lambda: np.empty((3, 0)))
    unaimable_angles_deg: list[float] = field(default_factory=list)
    unavailable_reason: str = ""

    @property
    def largest_chief_angle_deg(self) -> float:
        """The largest angle of the chief ray to the normal over the field; NaN if none."""
        chief = np.abs(self.angles_deg[0])
        return float(np.nanmax(chief)) if np.isfinite(chief).any() else float("nan")


def compute_incident_angles(
    state: OpticalState, max_angle_deg: float | None = None, points: int = POINTS
) -> IncidentAngleResult:
    """The angles of incidence on the image of the selected field's chief and marginal rays,
    from the axis to the largest field angle (see the module docstring)."""
    result = IncidentAngleResult(state.selected_field_index)
    max_angle = checked_max_angle(state, max_angle_deg, points)
    reason = why_no_sweep(state) or (AFOCAL_REASON if has_afocal_output(state) else "")
    if not state.focusing_elements:
        reason = "No lens on the bench"
    reason = light_guide_reason(state, "incident_angles") or reason
    if reason:
        result.unavailable_reason = reason
        return result

    angles = np.linspace(0.0, max_angle, points)
    lights = [swung_to_angle(state, state.selected_field, angle) for angle in angles]
    pupil_x, pupil_y = PUPIL_POINTS
    optic = build_optic(state)
    launched, unaimable = launch_fields_reporting(
        state, lights, optic, pupil_x, pupil_y, drawn_in=slice(None)
    )
    # The chief and marginal rays are references: obstructions do not count (#374).
    rays = trace_reference_rays(optic, join_rays(launched))
    arrived = transmitted(rays).reshape(points, 3)
    positions = np.stack([np.asarray(getattr(rays, name), dtype=float) for name in "xyz"], -1)
    directions = np.stack([np.asarray(getattr(rays, name), dtype=float) for name in "LMN"], -1)
    positions, directions = positions.reshape(points, 3, 3), directions.reshape(points, 3, 3)

    chief_xy = positions[:, 0, :2]
    result.field_angles_deg = angles
    result.image_height_mm = np.where(arrived[:, 0], np.hypot(*chief_xy.T), np.nan)
    # The outward direction in the image: from the axis to the chief ray's point. On the axis
    # it is that of the nearest point off it, so the angles carry on smoothly (else +y).
    outward = np.tile([0.0, 1.0], (points, 1))
    away = np.isfinite(chief_xy).all(axis=1) & (np.hypot(*chief_xy.T) > 1e-9)
    outward[away] = chief_xy[away] / np.hypot(*chief_xy[away].T)[:, None]
    if away.any():
        nearest = np.flatnonzero(away)
        for number in np.flatnonzero(~away):
            outward[number] = outward[nearest[np.argmin(np.abs(nearest - number))]]

    normals = _image_normals(state, positions[..., :2])
    angles_deg = np.full((3, points), np.nan)
    for ray in range(3):
        normal = normals[:, ray]
        # The outward direction, made square to the normal.
        across = np.column_stack([outward, np.zeros(points)])
        across -= np.sum(across * normal, axis=1)[:, None] * normal
        across /= np.linalg.norm(across, axis=1)[:, None]
        along_normal = np.sum(directions[:, ray] * normal, axis=1)
        sideways = np.sum(directions[:, ray] * across, axis=1)
        angle = np.degrees(np.arctan2(sideways, along_normal))
        angles_deg[ray] = np.where(arrived[:, ray], angle, np.nan)
    result.angles_deg = angles_deg
    result.unaimable_angles_deg = sorted(float(angles[number]) for number in unaimable)
    return result


def _image_normals(state: OpticalState, points_mm: np.ndarray) -> np.ndarray:
    """The unit normal (pointing along +z) of the image surface at each (x, y) point."""
    shape = image_shape(state)
    x, y = points_mm[..., 0], points_mm[..., 1]
    step = SLOPE_STEP_MM
    with np.errstate(invalid="ignore"):
        slope_x = (image_sag_mm(shape, x + step, y) - image_sag_mm(shape, x - step, y)) / (2 * step)
        slope_y = (image_sag_mm(shape, x, y + step) - image_sag_mm(shape, x, y - step)) / (2 * step)
    normals = np.stack([-slope_x, -slope_y, np.ones_like(slope_x)], axis=-1)
    normals = np.nan_to_num(normals, nan=0.0)  # where the surface does not reach: the axis
    return normals / np.linalg.norm(normals, axis=-1, keepdims=True)
