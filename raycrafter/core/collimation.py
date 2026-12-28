"""The light leaving the last lens: how well collimated it is, and how wide (#39).

For a beam expander or reducer, or an infinity-corrected objective, the output is collimated,
so a spot on an image plane says little. These readouts, for the selected field, say instead:

- the **divergence**: the RMS angle of the rays leaving the system to their mean direction
  (as ``gap_optimisation`` measures it), beside the diffraction angle 1.22 wavelength / D of
  a beam as wide as the output;
- the **output diameter**, across the direction the beam travels, where it leaves the last
  lens, and its ratio to the input diameter at the source plane (of a beam that scanning mirrors
  cut, the diameter there of the light that gets through);
- the **angular magnification**: how much the output direction turns when the input beam is
  tilted a little from the axis (e.g. -2 for a 2x beam reducer of two positive lenses).

The output counts as collimated if the divergence is below COLLIMATED_DIVERGENCE_URAD.

**With a cylindrical lens** (#365) the output can be wider in one section than in the other, and
turn by different amounts in each. The beam's width and the angular magnification are then given
for each section, x-z and y-z (``x_section``, ``y_section``), in place of the one diameter and
magnification, which are NaN; the diffraction angle is that of the narrower width, the larger.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from optiland.optic import Optic

from raycrafter.core.analysis import transmitted
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.pupil_fit import trace_fitted
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    trace_rays,
    trace_reference_rays,
)
from raycrafter.core.scanners import is_scanned
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.spots import fit_is_better, pattern_is_cut
from raycrafter.core.state import AXIS_START_Z, AnyField, BeamField, OpticalState

COLLIMATED_DIVERGENCE_URAD = 1000.0  # 1 mrad RMS
MIN_FOCUS_RAYS = 3  # with fewer through, nothing can be said of collimation or a focus
TILT_STEP_DEG = 0.01  # the small tilt the angular magnification is measured with


@dataclass(frozen=True)
class SectionBeam:
    """The output beam in one section, x-z or y-z, of a design with a cylindrical lens."""

    output_width_mm: float  # across the beam, along x or along y, where it leaves the last lens
    input_width_mm: float = float("nan")  # a beam's, at the source plane
    angular_magnification: float = float("nan")  # of a beam tilted in this section

    @property
    def width_ratio(self) -> float:
        """Output width over input width; NaN if either is."""
        return self.output_width_mm / self.input_width_mm


@dataclass(frozen=True)
class CollimationResult:
    """The output of the last lens, for the selected field. Values are NaN where there is
    nothing to give; ``unavailable_reason`` says why there is no output at all."""

    field_index: int
    divergence_urad: float = float("nan")  # RMS angle to the mean direction
    diffraction_angle_urad: float = float("nan")  # 1.22 wavelength / output diameter
    output_diameter_mm: float = float("nan")
    # A beam's, at the source plane; a scanned one's as far as it gets through
    input_diameter_mm: float = float("nan")
    angular_magnification: float = float("nan")  # of a beam, with a collimated output
    unavailable_reason: str = ""
    # With a cylindrical lens, each section's beam, in place of the three above (NaN then).
    x_section: SectionBeam | None = field(default=None)
    y_section: SectionBeam | None = field(default=None)

    @property
    def is_collimated(self) -> bool:
        """True if the divergence is below COLLIMATED_DIVERGENCE_URAD."""
        return self.divergence_urad < COLLIMATED_DIVERGENCE_URAD

    @property
    def diameter_ratio(self) -> float:
        """Output diameter over input diameter; NaN if either is."""
        return self.output_diameter_mm / self.input_diameter_mm


def compute_collimation(state: OpticalState) -> CollimationResult:
    """Trace the selected field and measure the light leaving the system.

    A spot's rays are traced (``spot_pupil``); of those that get through, the measuring ones
    give the divergence, and all of them (the drawn ones reach the rim) the diameter.
    Elements behind the last lens (apertures) only cut rays off.
    """
    number = state.selected_field_index
    if not state.focusing_elements:
        return CollimationResult(number, unavailable_reason="No lens on the bench")
    light = state.selected_field
    optic = build_optic(state)
    pattern = spot_pupil()  # the drawn rays reach the rim, for the diameters
    spot_x, spot_y = pattern.x, pattern.y
    (rays,) = launch_fields(state, [light], optic, spot_x, spot_y)

    input_diameter_mm = float("nan")
    input_widths_mm = (float("nan"), float("nan"))
    if isinstance(light, BeamField):
        # Read before the trace moves the rays on.
        launched = np.asarray(rays.i, dtype=float) > 0
        launched &= ray_weights(state, light, spot_x, spot_y) > 0.0  # not beside a scanner (#507)
        if launched.any():
            input_diameter_mm, input_widths_mm = _input_size(state, rays, launched)

    trace_rays(optic, rays)
    through = transmitted(rays)
    pupil_x, pupil_y = spot_x, spot_y
    drawn = pattern.drawn
    if pattern_is_cut(int(through[drawn].sum())):  # a cut beam (``refit_sparse_spots``)
        fit = trace_fitted(state, optic, light, spot_x, spot_y)
        fitted_through = int(transmitted(fit.rays)[drawn].sum()) if fit is not None else 0
        if fit is not None and fit_is_better(int(through[drawn].sum()), fitted_through):
            rays, pupil_x, pupil_y = fit.rays, fit.pupil_x, fit.pupil_y
            through = transmitted(rays)
    if not through.any():
        return CollimationResult(
            number,
            input_diameter_mm=input_diameter_mm,
            unavailable_reason="No light gets through",
        )
    weights = pattern.weights(state, light, pupil_x, pupil_y)[through]
    if np.count_nonzero(weights) < MIN_FOCUS_RAYS:
        return CollimationResult(
            number,
            input_diameter_mm=input_diameter_mm,
            unavailable_reason="Too little light gets through to measure",
        )
    if isinstance(light, BeamField) and is_scanned(state, light):
        # The scanners cut the beam, so what they let through is compared with the same light
        # at the source plane: else the ratio would be that of a cut beam over a whole one.
        (as_launched,) = launch_fields(state, [light], optic, pupil_x, pupil_y)
        input_diameter_mm, input_widths_mm = _input_size(state, as_launched, through)
    direction = _directions(rays)[through]
    divergence_urad = rms_divergence_urad(direction, weights)

    at_lens = _at_last_lens(state, rays, through)
    output_diameter_mm = _diameter_mm(at_lens, direction)
    sections = has_cylinders(state)
    output_widths_mm = _widths_mm(at_lens, direction)
    narrowest_mm = min(output_widths_mm) if sections else output_diameter_mm
    diffraction_urad = float("nan")
    if narrowest_mm > 0.0:
        diffraction_urad = 1.22 * light.wavelength_um * 1e-3 / narrowest_mm * 1e6

    result = CollimationResult(
        field_index=number,
        divergence_urad=divergence_urad,
        diffraction_angle_urad=diffraction_urad,
        output_diameter_mm=output_diameter_mm,
        input_diameter_mm=input_diameter_mm,
    )
    magnifications = (float("nan"), float("nan"))
    if isinstance(light, BeamField) and result.is_collimated:
        magnifications = (
            _angular_magnification(state, light, optic, "x") if sections else float("nan"),
            _angular_magnification(state, light, optic, "y"),
        )
        result = replace(result, angular_magnification=magnifications[1])
    if sections:
        x_beam, y_beam = (
            SectionBeam(output_widths_mm[axis], input_widths_mm[axis], magnifications[axis])
            for axis in (0, 1)
        )
        nan = float("nan")
        result = replace(
            result,
            output_diameter_mm=nan,
            input_diameter_mm=nan,
            angular_magnification=nan,
            x_section=x_beam,
            y_section=y_beam,
        )
    return result


def _input_size(
    state: OpticalState, launched_rays, counted: np.ndarray
) -> tuple[float, tuple[float, float]]:
    """The diameter (mm) at the source plane, and the widths along x and y, of a beam's rays as
    launched (not yet traced: they start at the start of the axis); ``counted`` marks which."""
    direction = _directions(launched_rays)[counted]
    crossing = np.column_stack([launched_rays.x, launched_rays.y])[counted]
    to_source_mm = state.beam_reference_z() - AXIS_START_Z
    crossing = crossing + to_source_mm * direction[:, :2] / direction[:, 2:]
    return _diameter_mm(crossing, direction), _widths_mm(crossing, direction)


def rms_divergence_urad(directions: np.ndarray, weights: np.ndarray | None = None) -> float:
    """The RMS angle (µrad) of rays to their mean direction, from their directions (n x 3,
    of any length); the sines of the angles are taken, which are the angles near collimation.
    ``weights`` is the brightness of each ray; without it they all count alike."""
    unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    mean = np.average(unit, axis=0, weights=weights)
    sines = np.linalg.norm(np.cross(unit, mean / np.linalg.norm(mean)), axis=1)
    return float(np.sqrt(np.average(sines**2, weights=weights))) * 1e6


def _at_last_lens(state: OpticalState, rays, through: np.ndarray) -> np.ndarray:
    """Where the rays that get through (a mask) leave the last lens: x and y (mm), one row each.
    They are straight behind it, so they are carried back from the image plane."""
    direction = _directions(rays)[through]
    back_mm = state.focusing_elements[-1].back_z - state.image_z
    at_image = np.column_stack([rays.x, rays.y])[through]
    return at_image + back_mm * direction[:, :2] / direction[:, 2:]


def output_diameter_mm(state: OpticalState, rays, through: np.ndarray) -> float:
    """The diameter (mm) of the light where it leaves the last lens, as ``compute_collimation``
    gives it, from rays already traced; ``through`` marks those that get through."""
    return _diameter_mm(_at_last_lens(state, rays, through), _directions(rays)[through])


def _directions(rays) -> np.ndarray:
    """The rays' direction cosines, one row each."""
    return np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "LMN"])


def _across(points_mm: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Each ray's offset (n x 3) from the beam's middle, across the beam.

    ``points_mm`` (n x 2) are where the rays cross a plane across the axis, ``direction``
    their direction cosines. The offsets from the centroid are projected across the mean
    direction, so a tilted beam is not counted wider than it is.
    """
    offsets = np.zeros((len(points_mm), 3))
    offsets[:, :2] = points_mm - points_mm.mean(axis=0)
    mean = direction.mean(axis=0)
    mean = mean / np.linalg.norm(mean)
    return offsets - np.outer(offsets @ mean, mean)


def _diameter_mm(points_mm: np.ndarray, direction: np.ndarray) -> float:
    """Twice the farthest a ray is from the beam's middle, measured across the beam."""
    return 2.0 * float(np.linalg.norm(_across(points_mm, direction), axis=1).max())


def _widths_mm(points_mm: np.ndarray, direction: np.ndarray) -> tuple[float, float]:
    """The beam's width along x and along y: twice the farthest a ray is from its middle,
    along each, measured across the beam."""
    across = _across(points_mm, direction)
    return 2.0 * float(np.abs(across[:, 0]).max()), 2.0 * float(np.abs(across[:, 1]).max())


def _angular_magnification(
    state: OpticalState, beam: BeamField, optic: Optic, section: str = "y"
) -> float:
    """The output chief ray's change of angle per change of the input beam's, near the axis,
    in one section ("x" or "y").

    The beam is traced on the axis and tilted by TILT_STEP_DEG in that section; the ratio is of
    the slopes (tangents) in x or y of the two chief rays. NaN if either is blocked.
    """
    tilted: list[AnyField] = [
        replace(beam, angle_deg=0.0, angle_x_deg=angle)
        if section == "x"
        else replace(beam, angle_deg=angle, angle_x_deg=0.0)
        for angle in (0.0, TILT_STEP_DEG)
    ]
    centre = np.zeros(1)
    rays = trace_reference_rays(
        optic, join_rays(launch_fields(state, tilted, optic, centre, centre))
    )
    if not transmitted(rays).all():
        return float("nan")
    direction = _directions(rays)
    slopes = direction[:, 0 if section == "x" else 1] / direction[:, 2]
    return float((slopes[1] - slopes[0]) / np.tan(np.radians(TILT_STEP_DEG)))
