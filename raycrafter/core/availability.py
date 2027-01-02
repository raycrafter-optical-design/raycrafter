"""Which analyses have anything to say about a design, and if not, why (#114).

Some analyses mean nothing for some designs: with a collimated output there is no focus to
scan through and no diffraction image, and computing them anyway gives arbitrary numbers,
which mislead. The rules are here, one function each, returning "" if the analysis is
available and otherwise a one-line reason for the user. The ``compute_`` functions put the
reason in their result, and the window greys out the analysis's tab with it
(``unavailable_reasons``), so the window, the report, scripts and agents agree.

The wavefront error and Strehl ratio are given for a collimated output too, against a plane
wave (``wavefront_results.compute_wavefront_vs_field``).

An afocal design imaging a tissue phantom (a phantom whose light the design can follow, a
collimated output and a detector) has no image: the analyses that judge one
(``NOT_FOR_AFOCAL_PHANTOM``: spot, focus, MTF, fans, wavefront, PSF, ...) would judge its
ballistic rays, so they are left out of the report and greyed in the window
(``afocal_phantom_reason``; #335, #348). The phantom's own light, the detector, the
distortion, vignetting and the back aperture stay. The report and the window ask
``is_afocal_phantom`` alone, so they always agree.

A light guide is an extended source, not one field: the analyses that follow a field (its
aberrations, MTF, PSF, ...) do not apply to it (``light_guide.light_guide_reason``; Rob,
261209): their ``compute_`` functions give only that reason (#331). Those that take all its
light together do: the rays drawn, the image of the core (spot), the detector, the
footprints, the back aperture and the transmission.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import replace

from optiland.optic import Optic

from raycrafter.core import analysis, focusing, star_field, wavefront
from raycrafter.core.best_focus import best_focus_offset
from raycrafter.core.collimation import CollimationResult, compute_collimation
from raycrafter.core.cylinders import CYLINDER_REASON, NOT_FOR_CYLINDERS, has_cylinders
from raycrafter.core.emitter_points import NA_WITHOUT_OBJECTIVE
from raycrafter.core.eyepiece_view import eyepiece_view_reason
from raycrafter.core.field_sweep import why_no_sweep
from raycrafter.core.fields import chief_ray_angle_deg, swung_to_angle
from raycrafter.core.light_guide import LIGHT_GUIDE_REASON, NOT_FOR_LIGHT_GUIDE
from raycrafter.core.optic_builder import build_optic, is_afocal
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.replacement import focal_length_mm
from raycrafter.core.scan_map import scan_map_reason
from raycrafter.core.scattered_collection import phantom_unavailable_reason
from raycrafter.core.spots import SpotResult
from raycrafter.core.star_field import star_field_reason
from raycrafter.core.star_test import star_test_reason
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from raycrafter.core.two_photon import two_photon_reason

# With a collimated output, an effective focal length more than this many times the longest of
# the lenses' own is what is left of their powers cancelling, not a focal length.
NEARLY_AFOCAL_RATIO = 10.0
LEAST_NA = 1e-6  # of a section whose light converges at all (as ``spots.airy_ring_of``)
COLLIMATED_MTF_REASON = "No MTF: the output is collimated"
AFOCAL_PHANTOM = "afocal design imaging a tissue phantom"
AFOCAL_PHANTOM_REASON = f"No image to judge: an {AFOCAL_PHANTOM}"
# The analyses (plot names) that judge an image, so mean nothing for an afocal phantom design.
NOT_FOR_AFOCAL_PHANTOM = (
    "spot_diagram",
    "field_curvature",
    "through_focus",
    "mtf",
    "ray_fan",
    "focal_rays",
    "footprint",
    "footprint_diagram",
    "rms_vs_field",
    "psf",
    "two_photon",
    "two_photon_scan",
    "wavefront_vs_field",
    "scan_map",
    "wavefront_map",
    "zernike",
    "zernike_triangle",
    "opd_fan",
    "encircled_energy",
    "incident_angles",
    "seidel",
    "colour_spot",
    "colour_mtf",
    "focal_shift",
    "star_field",
    "star_test",
)


def focus_reason(state: OpticalState, spot: SpotResult) -> str:
    """Why a spot's light has no focus to analyse ("" if it comes to a real one, the test
    autofocus uses: ``focusing.real_focus_z``)."""
    if not state.focusing_elements:
        return "No lens on the bench"
    if not spot.has_light:
        return "No light reaches the image plane"
    if spot.measuring_ray_count < focusing.MIN_FOCUS_RAYS:
        return focusing.TOO_LITTLE_LIGHT
    if focusing.real_focus_z(state, spot) is not None:
        return ""
    if focusing.is_collimated(spot):
        return "No focus: the output is collimated"
    return "No focus: the light comes to none behind the last element"


def is_nearly_afocal(
    state: OpticalState, summary: analysis.SystemSummary, collimation: CollimationResult
) -> bool:
    """True if the system is afocal but for a small error in its spacing, so that its focal
    lengths and f-number mean nothing (#130).

    That is so if a beam goes in collimated and comes out collimated, and the effective focal
    length is far longer than the lenses' own. Coming out collimated is not enough: a narrow
    beam through one weak lens does so too, and that lens has a focal length. No fixed length
    would do, as a telescope a little out of adjustment and such a lens can have the same one.
    Lenses with no power (windows) are not counted. The focal length is a property of the
    axis: a beam at an angle that leaves a little out of collimation (an eyepiece's astigmatism
    at the edge of its field, #459) is judged by the same beam on the axis.

    ``summary`` and ``collimation`` are those of the state. Builds each lens's system: not for
    the fast path.
    """
    light = state.selected_field
    if not isinstance(light, BeamField) or light.vergence_dioptres != 0.0:
        return False
    if not collimation.is_collimated and not _collimated_on_axis(state):
        return False
    wavelength_nm = light.wavelength_um * 1000.0
    own_mm = [abs(focal_length_mm(lens, wavelength_nm)) for lens in state.lenses]
    longest_mm = max((length for length in own_mm if not is_afocal(length)), default=None)
    if longest_mm is None:
        return is_afocal(summary.effective_focal_length)
    return abs(summary.effective_focal_length) > NEARLY_AFOCAL_RATIO * longest_mm


def _collimated_on_axis(state: OpticalState) -> bool:
    """True if the selected light (a beam or an object point) is at an angle and, put on the
    axis, leaves collimated."""
    light = state.selected_field
    if chief_ray_angle_deg(state, light) == 0.0:
        return False
    on_axis = swung_to_angle(state, light, 0.0)
    fields = [
        on_axis if index == state.selected_field_index else other
        for index, other in enumerate(state.fields)
    ]
    return compute_collimation(replace(state, fields=fields)).is_collimated


def design_is_nearly_afocal(
    state: OpticalState, collimation: CollimationResult | None = None
) -> bool:
    """``is_nearly_afocal`` for the state as it is (it builds and traces: not for the fast
    path). ``collimation`` is its ``compute_collimation``, if the caller has it."""
    if not state.focusing_elements:
        return False
    summary = analysis.system_summary(state, build_optic(state))
    if summary is None:
        return False
    return is_nearly_afocal(state, summary, collimation or compute_collimation(state))


def has_afocal_output(state: OpticalState, optic: Optic | None = None) -> bool:
    """True if the selected field's light leaves the system with no image at a finite distance,
    so that distortion is measured on the directions it leaves in (as Zemax's "Afocal Image
    Space"). Traces the field; not for the fast path. ``optic`` is the system of
    ``build_optic``, if the caller has it.

    A beam must leave as ``is_nearly_afocal`` says: collimated, from a system whose focal
    length is that of lenses cancelling. An object point (a finite object) must leave as
    ``images_at_infinity`` says: from the front focal plane, as under an infinity-corrected
    objective (#166). That system has a focal length, which the summary still gives.
    """
    if isinstance(state.selected_field, ObjectPoint):
        return images_at_infinity(state)
    summary = analysis.system_summary(state, optic or build_optic(state))
    if summary is None:
        return False
    return is_nearly_afocal(state, summary, compute_collimation(state))


def images_at_infinity(state: OpticalState) -> bool:
    """True if the selected object point's light leaves collimated and the object is imaged at
    (or close to) infinity (#166).

    Coming out collimated is not enough, as for beams (``is_nearly_afocal``): a narrow cone
    through a weak lens does so too, and has an image. So the image of the point on the axis
    must also lie further from the last lens than ``NEARLY_AFOCAL_RATIO`` times the longest of
    the lenses' own focal lengths (in front of it or behind). It is found from the leaving
    rays as where their RMS spread is smallest (``best_focus.best_focus_offset``). Lenses with
    no power (windows) are not counted. As in ``is_nearly_afocal``, a point off the axis whose
    light is too aberrated to count as collimated (the coma of a collimating off-axis parabola
    at 0.5 mm, #464) is judged by the same light on the axis (``_collimated_on_axis``).
    """
    light = state.selected_field
    if not isinstance(light, ObjectPoint) or not state.focusing_elements:
        return False
    if not compute_collimation(state).is_collimated and not _collimated_on_axis(state):
        return False
    on_axis = replace(light, height_x_mm=0.0, height_y_mm=0.0)
    spot = analysis.trace_spot(state, on_axis)
    if spot.measuring_ray_count < focusing.MIN_FOCUS_RAYS:
        return False
    offset_mm = best_focus_offset(
        (spot.position_x, spot.position_y), (spot.slope_x, spot.slope_y), spot.weight
    )
    if not math.isfinite(offset_mm):
        return True  # exactly parallel rays: the image is at infinity
    image_distance_mm = abs(state.image_z + offset_mm - state.focusing_elements[-1].back_z)
    wavelength_nm = light.wavelength_um * 1000.0
    own_mm = [abs(focal_length_mm(lens, wavelength_nm)) for lens in state.lenses]
    longest_mm = max((length for length in own_mm if not is_afocal(length)), default=None)
    if longest_mm is None:
        return True  # only windows: nothing images the point
    return image_distance_mm > NEARLY_AFOCAL_RATIO * longest_mm


def first_order(
    state: OpticalState,
    summary: analysis.SystemSummary | None,
    collimation: CollimationResult,
) -> tuple[analysis.SystemSummary | None, analysis.FNumberResult | None]:
    """The first-order properties and f-number worth quoting: those of a nearly afocal system
    (``is_nearly_afocal``) are given as an exactly afocal one's, infinite and None. With a
    cylindrical lens they are those of the y-z section (``cylinder_focus``, #365)."""
    if summary is not None and is_nearly_afocal(state, summary, collimation):
        infinite = float("inf")
        return (
            replace(summary, effective_focal_length=infinite, back_focal_length=infinite),
            None,
        )
    return summary, analysis.compute_f_number(state)


def through_focus_reason(state: OpticalState, spot: SpotResult) -> str:
    """Why there is no through-focus curve for the selected field, whose spot is given."""
    return focus_reason(state, spot)


def field_curvature_reason(state: OpticalState) -> str:
    """Why there is no field curvature: it needs a field off the axis to curve over, and the
    selected field, put on the axis, to come to a focus."""
    if not state.focusing_elements:
        return "No lens on the bench"
    reason = why_no_sweep(state)
    if reason:
        return reason
    if all(chief_ray_angle_deg(state, light) == 0.0 for light in state.fields):
        return "No field to curve over: every field is on the axis"
    on_axis = swung_to_angle(state, state.selected_field, 0.0)
    return focus_reason(state, analysis.trace_spot(state, on_axis))


def psf_reason(state: OpticalState, wave: PupilWave | None = None) -> str:
    """Why there is no point spread function. A collimated output has one, as an angle
    (``far_field``, #596). A plane far from
    any focus is tried, and its result says if the wavefront is too steep (#218). ``wave``:
    the selected field's ``wavefront.selected_wave``, if the caller has it."""
    return wavefront.psf_unavailable_reason(state, wave)


def mtf_reason(state: OpticalState, wave: PupilWave | None = None) -> str:
    """Why there is no MTF: with a collimated output there is no image (#126). A blocked
    beam, or an image plane far from any focus, is no reason here: the MTF itself reports
    them. ``wave``: as for ``psf_reason``."""
    if state.focusing_elements and wavefront.output_is_collimated(
        state, state.selected_field, wave
    ):
        return COLLIMATED_MTF_REASON
    return ""


def collects_light(state: OpticalState) -> bool:
    """True if the design is there to bring light onto a detector, not to make an image: the
    light of a guide or of tissue, and a detector. How sharp it is says nothing of it. The reports,
    the comparison of designs and the tolerance analysis all ask this (#611)."""
    return state.detector is not None and (
        state.light_guide is not None or state.tissue_phantom is not None
    )


def is_line_focus(state: OpticalState, spot: SpotResult) -> bool:
    """True if a cylindrical lens brings the light to a line: it converges in one section only, so
    there is no round spot, and no Strehl ratio of a point, to judge."""
    if not has_cylinders(state) or not spot.has_light:
        return False
    apertures = (spot.numerical_aperture_x, spot.numerical_aperture_y)
    return min(apertures) < LEAST_NA <= max(apertures)


def is_afocal_phantom(state: OpticalState, collimated: bool | None = None) -> bool:
    """True if the design images a tissue phantom whose light it can follow, with a collimated
    output and a detector to see the light on: it has no image to judge (#335, #348); the
    report shows the phantom's light instead. ``collimated`` is whether the output is
    (``collimation.compute_collimation``), if the caller knows; else it is traced. The output is
    that of the emitter's unscattered rays or of the tissue's top: an objective focused on the
    top is meant for collimated light, however deep the emitter is.

    A phantom whose light cannot be followed (``phantom_unavailable_reason``) leaves the
    ballistic analyses in, as the report then shows nothing else.
    """
    if state.tissue_phantom is None or state.detector is None:
        return False
    if phantom_unavailable_reason(state, design_phantom(state)[0]):
        return False
    if collimated is None:
        collimated = compute_collimation(state).is_collimated
    if collimated:
        return True
    tissue_top = ObjectPoint(
        numerical_aperture=NA_WITHOUT_OBJECTIVE, wavelength_nm=state.selected_field.wavelength_nm
    )
    from_top = replace(state, fields=[tissue_top], selected_field_index=0)
    return compute_collimation(from_top).is_collimated


def afocal_phantom_reason(state: OpticalState, kind: str, collimated: bool | None = None) -> str:
    """Why an analysis (by its plot name) means nothing for an afocal design imaging a tissue
    phantom (``is_afocal_phantom``); "" if it does, or the design is not one."""
    if kind in NOT_FOR_AFOCAL_PHANTOM and is_afocal_phantom(state, collimated):
        return AFOCAL_PHANTOM_REASON
    return ""


def unavailable_reasons(
    state: OpticalState, selected_spot: SpotResult | None = None
) -> dict[str, str]:
    """For each analysis that is not available for every design, why it is not now ("" if it
    is), by its plot name (see ``report.figures.PLOT_KINDS``). Traces rays: not for the fast
    path. With a light guide, every analysis of ``NOT_FOR_LIGHT_GUIDE``, and nothing traced;
    for an afocal phantom design, every analysis of ``NOT_FOR_AFOCAL_PHANTOM`` besides
    (``is_afocal_phantom``); with a cylindrical lens, every analysis of
    ``cylinders.NOT_FOR_CYLINDERS`` (#365).

    ``selected_spot`` is the selected field's spot (``analysis.trace_spot``), if the caller
    has it, as the window has from its last exact ``trace_fast``; else it is traced. The
    selected field's wavefront is traced once, for both the PSF and the MTF.
    """
    if state.light_guide is not None:
        return {kind: LIGHT_GUIDE_REASON for kind in NOT_FOR_LIGHT_GUIDE}
    spot = analysis.trace_spot(state) if selected_spot is None else selected_spot
    wave = wavefront.selected_wave(state)
    reasons = {
        "through_focus": through_focus_reason(state, spot),
        "field_curvature": field_curvature_reason(state),
        "psf": psf_reason(state, wave),
        "two_photon": two_photon_reason(state),
        "two_photon_scan": two_photon_reason(state) or why_no_sweep(state),
        "mtf": mtf_reason(state, wave),
        "scan_map": scan_map_reason(state),
    }
    # The star pictures' own rules, then those of the PSF and of an image at all (#379).
    reasons["star_field"] = star_field_reason(state) or (
        star_field.COLLIMATED_REASON if reasons["mtf"] == COLLIMATED_MTF_REASON else ""
    )
    reasons["star_test"] = (
        star_test_reason(state) or wavefront.no_image_reason(wave) or reasons["psf"]
    )
    reasons["eyepiece_view"] = eyepiece_view_reason(state)  # its own trace finds the rest
    if is_afocal_phantom(state):
        reasons.update({kind: AFOCAL_PHANTOM_REASON for kind in NOT_FOR_AFOCAL_PHANTOM})
    if has_cylinders(state):  # #365, #401: what assumes symmetry about the axis
        reasons.update({kind: CYLINDER_REASON for kind in NOT_FOR_CYLINDERS})
    return reasons
