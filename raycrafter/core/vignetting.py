"""How much light is lost across the field: vignetting and relative illumination (#50).

The selected field is swung from the axis out to an angle (``fields.swung_to_angle``, as for
the other field sweeps), and at each angle two things are found:

- **The share transmitted**: of the light launched as the design describes the field, the
  share that reaches the image plane, from rays spread evenly over the area of its pupil.
  What stops the rest is named: each element (a lens rim or an aperture), and the rays that
  cannot reach a stop the fields are to fill.
- **The relative illumination**: how bright the image of an evenly bright scene is there,
  compared with on the axis. The aperture is taken to be filled (the stop if one is chosen,
  else a datasheet objective's back aperture or the front of the first lens), whatever the
  field's own width. It follows from the conservation of energy: the light a small patch of the
  scene sends through the system, divided by the area of the image plane that patch covers.

  - The **light** from the patch: for a scene at infinity (beams), the area of the beam that
    gets through, across its direction; for a point of a finite object, the projected solid
    angle of the cone that gets through (the area its direction cosines L, M cover). Either
    area is found from rays over the pupil: how the quantity varies with the place in the
    pupil is fitted by a polynomial, and the area it magnifies each place by is summed over
    the rays that get through.
  - The **area it covers**: how far the chief ray moves on the image plane, in x and y, as
    the field is turned a little (per solid angle of the scene, or per area of the object).
    So distortion and the focus of the image plane count.

  For a thin lens at the stop this gives the cos^4 law. It takes the blur to be small beside
  the distance over which the brightness changes, and gives nothing where there is no image
  (a collimated output) or for a beam that converges or diverges.

With scanning mirrors on the bench (#375) the sweep turns the fast scanner, and the relative
illumination is that of a scan at an even rate: the power of the laser beam that gets through,
per area of the image plane the scan covers, compared with on the axis. The beam is the one on
the bench, as wide as it is set (#502): no scene fills an aperture here, and filling one would
show a loss the laser does not have. What misses the first scanner's face counts as lost. The
step to the side is the beam tilted across the scan about the fast scanner. (Where the fields
fill a chosen stop, that is the beam, and the light is found as for a scene.)

Light that passes a lens outside the clear aperture its vendor states is counted too
(``outside_clear``, #145): it is not lost here, but a mount may block it.

Losses in the glass and at surfaces (``transmission``) are not included.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from optiland.optic import Optic

from raycrafter.core import scanners
from raycrafter.core.analysis import transmitted
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.clear_aperture import LightOutside, light_outside_in_trace
from raycrafter.core.detector import pupil_points
from raycrafter.core.field_names import scan_line
from raycrafter.core.field_sweep import checked_max_angle, why_no_sweep
from raycrafter.core.fields import pivoted, swung_to_angle, tilted_across
from raycrafter.core.image_surface import inside_image_aperture
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.state import AnyField, BeamField, ObjectPoint, OpticalState
from raycrafter.core.stop import stand_in_text, stop_holder, stop_index, with_stop_filled
from raycrafter.core.wavefront import output_is_collimated

VIGNETTING_POINTS = 21  # angles from 0 to the largest
VIGNETTING_RAYS = 600  # spread over the pupil's area, at each angle
FIELD_STEP_DEG = 0.05  # the small turn of a field that measures the area its image covers
# The highest total power of the polynomial fitted to a quantity over the pupil, and the
# fewest rays it is fitted to.
FIT_ORDER = 6
FEWEST_RAYS_TO_FIT = 60

NO_VERGENCE_NOTE = (
    "No relative illumination for a converging or diverging beam: use object points for a scene "
    "at a finite distance"
)
COLLIMATED_NOTE = (
    "No relative illumination: the output is collimated, so there is no image to light"
)


@dataclass
class Blocker:
    """Something that stops some of the light, and the share it stops at each angle."""

    name: str
    element_index: int | None  # None for rays that no element stops
    fraction: np.ndarray  # of the light launched, 0 to 1, one for each angle


@dataclass
class VignettingResult:
    """What gets through, and how bright the image is, against field angle.

    At each angle ``transmitted`` and the ``fraction`` of every blocker add up to 1. With
    nothing to sweep the arrays are empty and ``unavailable_reason`` says why; where only
    the relative illumination cannot be found, it is NaN and ``illumination_note`` says why.
    """

    field_index: int  # the field that was swept
    angles_deg: np.ndarray  # from 0 to the largest
    transmitted: np.ndarray  # share of the light launched that reaches the image plane
    relative_illumination: np.ndarray  # to the axis's, for a filled aperture or a scanned beam
    blockers: list[Blocker] = field(default_factory=list)  # the first in the light's path first
    stop_name: str = ""  # of the element taken as the stop for the relative illumination
    stop_chosen: bool = False  # False: ``stop_stand_in`` stands in for a stop
    stop_stand_in: str = "first lens"  # or "objective's back aperture" (``stop.stand_in_text``)
    of_scanned_beam: bool = False  # the illumination is that of the beam as set; no stop is filled
    illumination_note: str = ""
    unaimable_angles_deg: list[float] = field(default_factory=list)  # as in FootprintResult
    unavailable_reason: str = ""
    angle_label: str = scanners.FIELD_ANGLE_LABEL  # the angle axis (``sweep_angle_label``)
    scan_line: str = ""  # which line of a scan it follows (``field_names.scan_line``)
    # Light not lost but outside a lens's stated clear aperture (#145), its share at each angle:
    # the lenses with a share worth a warning at some angle, the largest first
    outside_clear: list[LightOutside] = field(default_factory=list)

    def blocked_at(self, angle_index: int) -> list[tuple[str, float]]:
        """(name, share) of what stops light at one angle, the largest share first."""
        shares = [
            (blocker.name, float(blocker.fraction[angle_index]))
            for blocker in self.blockers
            if blocker.fraction[angle_index] > 0.0
        ]
        return sorted(shares, key=lambda each: -each[1])


def compute_vignetting(
    state: OpticalState, max_angle_deg: float | None = None, points: int = VIGNETTING_POINTS
) -> VignettingResult:
    """The share of the selected field transmitted, and the relative illumination, for field
    angles from 0 to the largest (see the module docstring).

    Parameters
    ----------
    state : OpticalState
        The bench.
    max_angle_deg : float, optional
        The largest angle in front of the first lens. If not given, that of the design's most
        oblique field, or ``field_sweep.DEFAULT_MAX_ANGLE_DEG`` if all are on the axis.
    points : int
        Angles from 0 to the largest.

    Raises
    ------
    ValueError
        If the angle or the number of points is out of range.
    """
    max_angle = checked_max_angle(state, max_angle_deg, points)
    reason = (
        light_guide_reason(state, "vignetting")
        or why_no_sweep(state)
        or ("" if state.focusing_elements else "No lens on the bench")
    )
    if reason:
        empty = np.empty(0)
        return VignettingResult(
            state.selected_field_index, empty, empty, empty, unavailable_reason=reason
        )
    angles = np.linspace(0.0, max_angle, points)
    result = VignettingResult(
        state.selected_field_index,
        angles,
        transmitted=np.zeros(points),
        relative_illumination=np.full(points, np.nan),
        angle_label=scanners.sweep_angle_label(state),
        scan_line=scan_line(state, state.selected_field_index),
    )
    _find_losses(state, result)
    light = state.selected_field
    if scanners.is_scanned(state, light) and not state.fields_fill_stop:
        _find_scanned_illumination(state, result)
    else:
        _find_illumination(state, result)
    return result


def _swept(state: OpticalState, angles_deg: np.ndarray) -> list[AnyField]:
    return [swung_to_angle(state, state.selected_field, angle) for angle in angles_deg]


def _trace(state: OpticalState, angles_deg: np.ndarray) -> tuple[Optic, Any, list[int]]:
    """Trace the swung field's rays at every angle together: the system, the rays (angle by
    angle) and the numbers of the angles whose light could not fill the stop."""
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points(VIGNETTING_RAYS)
    launched, unaimable = launch_fields_reporting(
        state, _swept(state, angles_deg), optic, pupil_x, pupil_y
    )
    return optic, trace_rays(optic, join_rays(launched)), unaimable


def _find_losses(state: OpticalState, result: VignettingResult) -> None:
    """Fill in the share transmitted at each angle, and who stops the rest."""
    optic, rays, unaimable = _trace(state, result.angles_deg)
    shape = (result.angles_deg.size, VIGNETTING_RAYS)
    reached_image = transmitted(rays)
    # The image surface's own opening stops the light too, as in Zemax (``image_surface``).
    in_opening = inside_image_aperture(
        state, np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)
    )
    arrived = (reached_image & in_opening).reshape(shape)
    pupil_x, pupil_y = pupil_points(VIGNETTING_RAYS)
    weights = np.array(
        [ray_weights(state, light, pupil_x, pupil_y) for light in _swept(state, result.angles_deg)]
    )
    weights /= weights.sum(axis=1, keepdims=True)  # each ray's share of its angle's light
    result.transmitted = (arrived * weights).sum(axis=1)
    result.unaimable_angles_deg = [float(result.angles_deg[number]) for number in unaimable]

    # A ray is lost at the first surface where it has no intensity, or no longer a position.
    alive = (np.asarray(optic.surfaces.intensity, dtype=float) > 0) & np.isfinite(
        np.asarray(optic.surfaces.x, dtype=float)
    )  # surfaces x rays
    # Rays with no light (launched beside a scanner's face, #507) are lost by nobody.
    remaining = ~arrived.ravel() & (weights.ravel() > 0.0)
    found: dict[str, Blocker] = {}  # by name

    def add(name: str, element_index: int | None, lost: np.ndarray) -> None:
        if name not in found:
            found[name] = Blocker(name, element_index, np.zeros(result.angles_deg.size))
        found[name].fraction += (lost.reshape(shape) * weights).sum(axis=1)

    never_launched = remaining & ~(np.asarray(optic.surfaces.intensity, dtype=float)[0] > 0)
    if never_launched.any():
        add("cannot reach the stop", None, never_launched)
        remaining &= ~never_launched
    for element_index, element in enumerate(state.elements):
        first, last = state.surface_range(element_index)
        for surface in range(first, last + 1):  # empty for an element with no surface
            lost = remaining & ~alive[surface]
            if lost.any():
                add(f"{element.name} (element {element_index})", element_index, lost)
                remaining &= ~lost
    cut_by_image = remaining & reached_image.ravel()  # at the image, outside its opening
    if cut_by_image.any():
        add("the image surface's aperture", None, cut_by_image)
        remaining &= ~cut_by_image
    if remaining.any():  # reached the last element, but not the image plane
        add("misses the image plane", None, remaining)
    result.blockers = list(found.values())
    result.outside_clear = light_outside_in_trace(state, optic, weights)


def _find_scanned_illumination(state: OpticalState, result: VignettingResult) -> None:
    """Fill in the relative illumination of a scan with the beam on the bench (#502)."""
    result.of_scanned_beam = True
    lights = _swept(state, result.angles_deg)
    if isinstance(lights[0], BeamField) and lights[0].vergence_dioptres != 0.0:
        result.illumination_note = NO_VERGENCE_NOTE
        return
    if output_is_collimated(state, lights[0]):
        result.illumination_note = COLLIMATED_NOTE
        return
    # The rays carry what the first face passes, which changes as it turns.
    launched = [scanners.launched_power_share(state, light) for light in lights]
    power = np.array([1.0 if share is None else share for share in launched]) * result.transmitted
    image_area = _image_area_per_patch(state, build_optic(state), result.angles_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        irradiance = power / image_area
    if not (np.isfinite(irradiance[0]) and irradiance[0] > 0.0):
        result.illumination_note = "No relative illumination: no light gets through on the axis"
        return
    result.relative_illumination = irradiance / irradiance[0]


def _find_illumination(state: OpticalState, result: VignettingResult) -> None:
    """Fill in the relative illumination, from a copy of the bench with its aperture filled."""
    filled = with_stop_filled(state)
    # With the evaluation plane in front of the stop, the stop is not in the cut-off design
    # but in the whole one, which also aims the fields at it (``stop.stop_holder``).
    holder = stop_holder(filled)
    index = stop_index(holder)
    assert index is not None  # set by with_stop_filled
    result.stop_name = holder.elements[index].name
    result.stop_chosen = stop_index(stop_holder(state)) is not None
    result.stop_stand_in = stand_in_text(stop_holder(state))
    light = filled.selected_field
    if isinstance(light, BeamField) and light.vergence_dioptres != 0.0:
        result.illumination_note = NO_VERGENCE_NOTE
        return
    if output_is_collimated(filled, _swept(filled, result.angles_deg[:1])[0]):
        result.illumination_note = COLLIMATED_NOTE
        return

    optic = build_optic(filled)
    light_through = light_from_scene(filled, optic, result.angles_deg)
    image_area = _image_area_per_patch(filled, optic, result.angles_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        irradiance = light_through / image_area
    if not (np.isfinite(irradiance[0]) and irradiance[0] > 0.0):
        result.illumination_note = (
            "No relative illumination: the aperture cannot be filled, or no light gets "
            "through, on the axis"
        )
        return
    result.relative_illumination = irradiance / irradiance[0]
    if not np.isfinite(irradiance).all():
        result.illumination_note = "No relative illumination where the aperture cannot be filled"


def light_from_scene(
    state: OpticalState, optic: Optic, angles_deg: np.ndarray, count_blocked: bool = False
) -> np.ndarray:
    """At each angle of the selected field, the light a patch of the scene sends through: the
    area of the beam that gets through across its direction (mm^2), or an object point's
    projected solid angle. NaN where the aperture cannot be filled.

    With ``count_blocked``, all the light launched is counted, whether or not it gets
    through (for a caller that follows each ray itself, as ``image_simulation`` does).
    """
    pupil_x, pupil_y = pupil_points(VIGNETTING_RAYS)
    launched, unaimable = launch_fields_reporting(
        state, _swept(state, angles_deg), optic, pupil_x, pupil_y
    )
    rays = join_rays(launched)
    beams = not state.has_finite_object
    # Read before the trace moves the rays on.
    names = ("x", "y") if beams else ("L", "M")
    shape = (angles_deg.size, VIGNETTING_RAYS)
    first, second = (np.array(getattr(rays, name), dtype=float).reshape(shape) for name in names)
    across = np.array(rays.N, dtype=float).reshape(shape) if beams else np.ones(shape)
    if count_blocked:
        arrived = np.ones(shape, dtype=bool)
    else:
        arrived = transmitted(trace_rays(optic, rays)).reshape(shape)
    return np.array(
        [
            np.nan
            if number in unaimable
            # Rays of a beam start on a plane across the axis; seen along the beam, their
            # area is smaller by the cosine of its angle.
            else across[number].mean()
            * covered_area(pupil_x, pupil_y, first[number], second[number], arrived[number])
            for number in range(angles_deg.size)
        ]
    )


def _image_area_per_patch(state: OpticalState, optic: Optic, angles_deg: np.ndarray) -> np.ndarray:
    """At each angle, the area of the image plane covered per unit of the scene: per solid
    angle for a scene at infinity (mm^2 per steradian), per area of a finite object. From
    the chief rays of the field turned a little up, down and to the side."""
    light = state.selected_field
    # Four fields at each angle: turned down, turned up, as it is, and turned to the side.
    nearby: list[AnyField] = []
    steps_up, steps_side = [], []  # how far each is turned, in the scene's own measure
    for angle in angles_deg:
        down = swung_to_angle(state, light, angle - FIELD_STEP_DEG)
        up = swung_to_angle(state, light, angle + FIELD_STEP_DEG)
        here = swung_to_angle(state, light, angle)
        if isinstance(here, ObjectPoint):  # measured in mm on the object
            assert isinstance(up, ObjectPoint) and isinstance(down, ObjectPoint)
            across_mm = abs(up.height_y_mm - here.height_y_mm)
            side: AnyField = replace(here, height_x_mm=across_mm)
            steps_up.append(up.height_y_mm - down.height_y_mm)
            steps_side.append(across_mm)
        else:  # measured by the slopes (dx/dz, dy/dz) of the beam
            side = _turned_to_the_side(state, here, light)
            slopes = np.tan(np.radians([angle - FIELD_STEP_DEG, angle + FIELD_STEP_DEG]))
            steps_up.append(slopes[1] - slopes[0])
            steps_side.append(np.tan(np.radians(FIELD_STEP_DEG)))
        nearby += [down, up, here, side]
    centre = np.zeros(1)
    launched, unaimable = launch_fields_reporting(state, nearby, optic, centre, centre)
    rays = trace_rays(optic, join_rays(launched))
    positions = np.column_stack([np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)])
    at_down, at_up, at_here, at_side = positions.reshape(angles_deg.size, 4, 2).transpose(1, 0, 2)

    # Steradians of a distant scene per unit area of the slopes; an object is its own measure.
    scene_per_unit = np.ones(angles_deg.size)
    if not state.has_finite_object:
        scene_per_unit = (1.0 + np.tan(np.radians(angles_deg)) ** 2) ** -1.5
    with np.errstate(divide="ignore", invalid="ignore"):
        by_y = (at_up - at_down) / np.array(steps_up)[:, None]
        by_x = (at_side - at_here) / np.array(steps_side)[:, None]
        area = np.abs(by_x[:, 0] * by_y[:, 1] - by_x[:, 1] * by_y[:, 0]) / scene_per_unit
    for number in unaimable:
        area[number // 4] = np.nan
    return area


def _turned_to_the_side(state: OpticalState, beam: BeamField, swept: AnyField) -> BeamField:
    """The beam (``swept`` swung to some angle) turned FIELD_STEP_DEG to the side: across the
    way ``swept`` leans, the way it is swung (``fields.tilted_across``; at 0 the beam itself
    leans no way, #473), or for a scanned beam across the scan, pivoting on the fast scanner
    (#375) as the scan does.

    A scanner at angle a turns a beam that meets it along the axis about the line across the
    scan, which stretches a slope s across it to s / cos(a); the beam is tilted by
    tan(step) cos(a) so that it leaves the scanner tilted by tan(step), as a beam at that angle
    is. (For a beam meeting the scanner at an angle of its own this is not exact.)"""
    if not scanners.is_scanned(state, beam):
        leaning_as = swept if isinstance(swept, BeamField) else None
        return tilted_across(beam, FIELD_STEP_DEG, leaning_as)
    scan_x, scan_y = scanners.sweep_direction(state, beam)
    scan_angle = np.radians(scanners.swept_angle_deg(state, beam))
    step = float(np.tan(np.radians(FIELD_STEP_DEG)) * np.cos(scan_angle))
    slope_x = float(np.tan(np.radians(beam.angle_x_deg))) - step * scan_y
    slope_y = float(np.tan(np.radians(beam.angle_deg))) + step * scan_x
    turned = replace(
        beam,
        angle_x_deg=float(np.degrees(np.arctan(slope_x))),
        angle_deg=float(np.degrees(np.arctan(slope_y))),
        pivot_z_mm=scanners.fast_mirror(state).z,
    )
    return pivoted(state, turned)


def covered_area(
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    arrived: np.ndarray,
) -> float:
    """The area that two quantities of the rays cover, over the part of the pupil that gets
    through: the integral there of |d(first, second) / d(pupil)|.

    Parameters
    ----------
    pupil_x, pupil_y : numpy.ndarray
        Where in the unit pupil each ray is: points that each stand for the same area.
    first, second : numpy.ndarray
        The two quantities of each ray (NaN for a ray that has none).
    arrived : numpy.ndarray
        Boolean: which rays get through.

    Returns
    -------
    float
        0 if nothing gets through; NaN if too few rays have values to fit.
    """
    if not arrived.any():
        return 0.0
    usable = np.isfinite(first) & np.isfinite(second)
    if usable.sum() < FEWEST_RAYS_TO_FIT:
        return float("nan")
    powers = [(i, total - i) for total in range(FIT_ORDER + 1) for i in range(total + 1)]
    basis = np.column_stack([pupil_x**i * pupil_y**j for i, j in powers])
    d_by_x = np.column_stack([i * pupil_x ** max(i - 1, 0) * pupil_y**j for i, j in powers])
    d_by_y = np.column_stack([j * pupil_x**i * pupil_y ** max(j - 1, 0) for i, j in powers])
    fits = [
        np.linalg.lstsq(basis[usable], values[usable], rcond=None)[0] for values in (first, second)
    ]
    jacobian = (d_by_x @ fits[0]) * (d_by_y @ fits[1]) - (d_by_y @ fits[0]) * (d_by_x @ fits[1])
    area_per_ray = np.pi / pupil_x.size  # of the unit pupil
    return float(np.abs(jacobian[arrived]).sum() * area_per_ray)
