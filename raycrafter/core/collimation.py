"""The light leaving the last lens: how well collimated it is, and how wide (#39).

For a beam expander or reducer, or an infinity-corrected objective, the output is collimated,
so a spot on an image plane says little. These readouts, for the selected field, say instead:

- the **divergence**: the RMS angle of the rays leaving the system to their mean direction
  (as ``gap_optimisation`` measures it), beside the diffraction angle 1.22 wavelength / D, D
  being the width of all the light that leaves, to its very edge;
- the **output diameter**, across the direction the beam travels, where it leaves the last
  lens, and its ratio to the input diameter at the source plane. Both are of the light that gets
  through: where a lens or an iris cuts the beam, the input diameter is that of the part it
  passes, so the ratio is what the lenses do to the beam;
- the **angular magnification**: how much the output direction turns when the input beam is
  tilted a little from the axis (e.g. -2 for a 2x beam reducer of two positive lenses).

**The width of a Gaussian beam** is its 1/e^2 diameter, as in the field's settings, however far
out its rays are drawn (a scanned one's go to 1.5 times that). It is the width of the light inside
the beam's 1/e^2 radius that gets through. So where something cuts the beam closer in than that,
the width is to that hard edge, as it always is for uniform light: a cut does not scale the beam,
and its rim is where the light really ends. An opening wholly outside the 1/e^2 radius passes only
the beam's faint skirt, whose own width is then given. The widths are of rays, which know nothing
of diffraction: close to a focus they are not the width of the waist.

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
from raycrafter.core.beam_profile import gaussian_radii, has_gaussian_profile, ray_weights
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.pupil_fit import FoundLight, trace_fitted
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    launch_rays,
    trace_rays,
    trace_reference_rays,
)
from raycrafter.core.spot_pupil import SpotPupil, spot_pupil
from raycrafter.core.spots import fit_is_better, pattern_is_cut
from raycrafter.core.state import AXIS_START_Z, AnyField, BeamField, OpticalState

COLLIMATED_DIVERGENCE_URAD = 1000.0  # 1 mrad RMS
MIN_FOCUS_RAYS = 3  # with fewer through, nothing can be said of collimation or a focus
CONTOUR_RAYS = 72  # round a Gaussian beam's 1/e^2 radius, for its width
WIDTH_DIRECTIONS = 72  # in which a beam's width is measured (every 2.5 degrees: to 0.03 %)
# What the widths are measured to (``CollimationResult.width_is``)
EDGE = "edge"  # the edge of uniform light
GAUSSIAN_WIDTH = "1/e^2"  # a Gaussian beam's 1/e^2 radius, all round
PARTLY_CUT = "1/e^2, partly cut"  # that, but something cuts the beam inside it in places
CUT_EDGE = "cut edge"  # the hard edge of a Gaussian beam, cut all round inside that radius
TILT_STEP_DEG = 0.01  # the small tilt the angular magnification is measured with


@dataclass(frozen=True)
class SectionBeam:
    """The output beam in one section, x-z or y-z, of a design with a cylindrical lens."""

    # Across the beam, along x or along y, where it leaves the last lens; a Gaussian beam's is
    # its 1/e^2 width (module docstring)
    output_width_mm: float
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
    # 1.22 wavelength / the width of all the light, for a Gaussian beam too
    diffraction_angle_urad: float = float("nan")
    # Of a Gaussian beam the 1/e^2 diameter, or to the hard edge where it is cut closer in
    output_diameter_mm: float = float("nan")
    # A beam's, likewise, at the source plane: of the light that gets through
    input_diameter_mm: float = float("nan")
    angular_magnification: float = float("nan")  # of a beam, with a collimated output
    unavailable_reason: str = ""
    # What the widths, in front and behind, are measured to: EDGE, GAUSSIAN_WIDTH, PARTLY_CUT or
    # CUT_EDGE; "" with no output
    width_is: str = ""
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
    give the divergence, and all of them (the drawn ones reach the rim) the diameter; a Gaussian
    beam's those inside its 1/e^2 radius, with a ring of rays on it.
    Elements behind the last lens (apertures) only cut rays off.
    """
    number = state.selected_field_index
    if not state.focusing_elements:
        return CollimationResult(number, unavailable_reason="No lens on the bench")
    light = state.selected_field
    optic = build_optic(state)
    spot = spot_pupil()  # the drawn rays reach the rim, for the diameters
    contour_x, contour_y = _gaussian_contour(state, light)
    pattern = _with_unweighted(spot, contour_x, contour_y)
    pupil_x, pupil_y = pattern.x, pattern.y
    (rays,) = launch_fields(state, [light], optic, pupil_x, pupil_y)
    # Read before the trace moves the rays on.
    launched_at, launched_along = _crossing(rays), _directions(rays)

    trace_rays(optic, rays)
    through = transmitted(rays)
    drawn = pattern.drawn
    if pattern_is_cut(int(through[drawn].sum())):  # a cut beam (``refit_sparse_spots``)
        found = FoundLight(state, optic, light)
        box = found.box()
        fit = None
        if box is not None:  # the 1/e^2 contour stays where it is, not squeezed with the pattern
            pattern = _with_unweighted(
                spot,
                (contour_x - box.centre[0]) / box.half_width[0],
                (contour_y - box.centre[1]) / box.half_width[1],
            )
            fit = trace_fitted(state, optic, light, pattern.x, pattern.y, found=found)
        fitted_through = int(transmitted(fit.rays)[drawn].sum()) if fit is not None else 0
        if fit is not None and fit_is_better(int(through[drawn].sum()), fitted_through):
            rays, pupil_x, pupil_y = fit.rays, fit.pupil_x, fit.pupil_y
            through = transmitted(rays)
            if isinstance(light, BeamField):
                # The points of the pattern outside the pupil have no light, wherever they start.
                inward = 1.0 / np.maximum(np.hypot(pupil_x, pupil_y), 1.0)
                as_launched = launch_rays(
                    state, light, optic, pupil_x * inward, pupil_y * inward, found.chiefs
                )
                launched_at, launched_along = _crossing(as_launched), _directions(as_launched)
    if not through.any():
        return CollimationResult(number, unavailable_reason="No light gets through")
    weights = pattern.weights(state, light, pupil_x, pupil_y)[through]
    if np.count_nonzero(weights) < MIN_FOCUS_RAYS:
        return CollimationResult(
            number, unavailable_reason="Too little light gets through to measure"
        )
    direction = _directions(rays)[through]
    divergence_urad = rms_divergence_urad(direction, weights)

    sections = has_cylinders(state)
    all_at_lens = _at_last_lens(state, rays, through)
    narrowest_mm = (
        min(_widths_mm(all_at_lens, direction))
        if sections
        else _diameter_mm(all_at_lens, direction)
    )
    diffraction_urad = float("nan")
    if narrowest_mm > 0.0:
        diffraction_urad = 1.22 * light.wavelength_um * 1e-3 / narrowest_mm * 1e6

    # The width: of the light that gets through, inside a Gaussian beam's 1/e^2 radius, in front
    # and behind.
    measured = _inside_gaussian_radius(state, light, pupil_x, pupil_y, through)
    at_lens, leaving = _at_last_lens(state, rays, measured), _directions(rays)[measured]
    output_diameter_mm = _diameter_mm(at_lens, leaving)
    output_widths_mm = _widths_mm(at_lens, leaving)
    input_diameter_mm = float("nan")
    input_widths_mm = (float("nan"), float("nan"))
    if isinstance(light, BeamField):
        entering = launched_along[measured]
        at_source = _at_source_plane(state, launched_at[measured], entering)
        input_diameter_mm = _diameter_mm(at_source, entering)
        input_widths_mm = _widths_mm(at_source, entering)

    result = CollimationResult(
        field_index=number,
        divergence_urad=divergence_urad,
        diffraction_angle_urad=diffraction_urad,
        output_diameter_mm=output_diameter_mm,
        input_diameter_mm=input_diameter_mm,
        width_is=_width_is(state, light, through[spot.size :]),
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


def _with_unweighted(pattern: SpotPupil, x: np.ndarray, y: np.ndarray) -> SpotPupil:
    """The pattern with more pupil points behind its own, that count for nothing in averages."""
    none = np.zeros(x.size)
    return SpotPupil(
        x=np.concatenate([pattern.x, x]),
        y=np.concatenate([pattern.y, y]),
        area=np.concatenate([pattern.area, none]),
        drawn=np.concatenate([pattern.drawn, none.astype(bool)]),
    )


def _gaussian_contour(state: OpticalState, light: AnyField) -> tuple[np.ndarray, np.ndarray]:
    """Pupil points round a Gaussian beam's 1/e^2 radius, where that is inside the pupil: rays
    there show its width. None for uniform light, and where the pupil's rim is closer in."""
    if not has_gaussian_profile(state, light):
        return np.empty(0), np.empty(0)
    angle = np.linspace(0.0, 2.0 * np.pi, CONTOUR_RAYS, endpoint=False)
    x, y = np.cos(angle), np.sin(angle)
    # The radii grow in proportion to the distance from the middle of the pupil.
    distance = 1.0 / np.linalg.norm(gaussian_radii(state, light, x, y), axis=0)
    inside = distance <= 1.0 + 1e-9  # the pupil's rim itself with a fill factor of 1
    distance = np.minimum(distance, 1.0)
    return (distance * x)[inside], (distance * y)[inside]


def _inside_gaussian_radius(
    state: OpticalState,
    light: AnyField,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    through: np.ndarray,
) -> np.ndarray:
    """Which of the rays that get through (a mask) show the light's width: those inside a Gaussian
    beam's 1/e^2 radius, or all of them for uniform light and where (nearly) none is inside."""
    if not has_gaussian_profile(state, light):
        return through
    radii = np.linalg.norm(gaussian_radii(state, light, pupil_x, pupil_y), axis=0)
    inside = through & (radii <= 1.0 + 1e-9)
    return inside if np.count_nonzero(inside) >= MIN_FOCUS_RAYS else through


def _width_is(state: OpticalState, light: AnyField, contour_through: np.ndarray) -> str:
    """What the light's width is measured to (``CollimationResult.width_is``), from which of the
    rays round a Gaussian beam's 1/e^2 radius (``_gaussian_contour``) get through."""
    if not has_gaussian_profile(state, light):
        return EDGE
    if not contour_through.any():
        return CUT_EDGE
    return GAUSSIAN_WIDTH if np.sum(contour_through) == CONTOUR_RAYS else PARTLY_CUT


class BeamWidening:
    """How much wider the selected beam leaves the last lens than it enters, for its rays traced
    again and again by a caller that changes the bench behind the source plane (``gap_trials``).

    It is the ``diameter_ratio`` of ``compute_collimation``: both widths are of the same rays,
    a Gaussian beam's those inside its 1/e^2 radius. The rays are those of ``spot_pupil`` alone,
    whose outermost ring inside that radius may be short of it, and the caller says which of them
    count, so that rims can be seen through.
    """

    def __init__(self, state: OpticalState) -> None:
        light, pattern = state.selected_field, spot_pupil()
        (rays,) = launch_fields(state, [light], build_optic(state), pattern.x, pattern.y)
        launched = np.asarray(rays.i, dtype=float) > 0
        # (not beside a scanner, #507)
        launched &= ray_weights(state, light, pattern.x, pattern.y) > 0.0
        self._counted = _inside_gaussian_radius(state, light, pattern.x, pattern.y, launched)
        self._along = _directions(rays)
        self._at_source = _at_source_plane(state, _crossing(rays), self._along)

    def ratio(self, state: OpticalState, rays, own: np.ndarray, through: np.ndarray) -> float:
        """The beam's width where it leaves the last lens over its width at the source plane.

        Parameters
        ----------
        state : OpticalState
            The bench the rays were traced on.
        rays : RealRays
            Rays traced to the image plane; ``own`` are the numbers of this beam's.
        through : numpy.ndarray
            Which of all the rays to count, a mask.

        Returns
        -------
        float
            NaN if fewer than two rays count.
        """
        counted = self._counted & through[own]
        if np.count_nonzero(counted) < 2:
            return float("nan")
        behind = np.zeros_like(through, dtype=bool)
        behind[own[counted]] = True
        leaving_mm = _diameter_mm(_at_last_lens(state, rays, behind), _directions(rays)[behind])
        return leaving_mm / _diameter_mm(self._at_source[counted], self._along[counted])


def _crossing(rays) -> np.ndarray:
    """A copy of where the rays are now: x and y (mm), one row each."""
    return np.column_stack([rays.x, rays.y])


def _at_source_plane(
    state: OpticalState, launched_at: np.ndarray, direction: np.ndarray
) -> np.ndarray:
    """Where rays launched from the start of the axis cross the source plane: x and y (mm)."""
    to_source_mm = state.beam_reference_z() - AXIS_START_Z
    return launched_at + to_source_mm * direction[:, :2] / direction[:, 2:]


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
    mean = _mean_direction(direction)
    return offsets - np.outer(offsets @ mean, mean)


def _mean_direction(direction: np.ndarray) -> np.ndarray:
    """The unit vector along the rays' mean direction."""
    mean = direction.mean(axis=0)
    return mean / np.linalg.norm(mean)


def _diameter_mm(points_mm: np.ndarray, direction: np.ndarray) -> float:
    """The beam's greatest width in any direction, measured across the beam: from edge to edge,
    so it is right for a beam cut on one side too."""
    mean = _mean_direction(direction)
    first = np.array([mean[2], 0.0, -mean[0]]) / np.hypot(mean[0], mean[2])  # x, across the beam
    second = np.cross(mean, first)
    along = _across(points_mm, direction) @ np.column_stack([first, second])  # n x 2
    angle = np.linspace(0.0, np.pi, WIDTH_DIRECTIONS, endpoint=False)
    return float(np.ptp(along @ np.vstack([np.cos(angle), np.sin(angle)]), axis=0).max())


def _widths_mm(points_mm: np.ndarray, direction: np.ndarray) -> tuple[float, float]:
    """The beam's width along x and along y, from edge to edge, measured across the beam."""
    width_x, width_y, _ = np.ptp(_across(points_mm, direction), axis=0)
    return float(width_x), float(width_y)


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
