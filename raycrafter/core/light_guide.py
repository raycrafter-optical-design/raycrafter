"""The end of a light guide as the design's light (#330).

A light guide (an optical fibre, a fibre bundle, a liquid light guide) gives out light from its
core, a disc ``LightGuide.diameter_mm`` across on the source plane, into a cone of its NA. Seen
from the side it looks like a diverging laser beam, but every point of the core sends out its
own cone, so lenses image the core as a disc, not as a point.

**Its own light, not the user's fields** (Rob, 261209). A guide is a source of its own, not
a set of beams or object points: the window shows the guide (its diameter, NA and
wavelengths), not a list of fields, and the analyses that follow one field (aberrations,
MTF, ...) do not apply to it (``availability``). While a design has a guide
(``OpticalState.light_guide``), the fields are its emitters, so that the tracing, drawing and
the analyses that do apply need nothing new: object points at the core's centre and on its rim
above and below the axis (``POINT_HEIGHTS``), each with the guide's NA, at every wavelength,
ordered by point and then by wavelength (as ``fields.set_wavelengths`` orders them, so adding
a wavelength needs nothing here). The user's own fields are kept aside meanwhile
(``LightGuide.light_before``) and put back as they were when the guide is switched off
(``clear_light_guide``). The user changes the guide, not its points: a point's height or NA
cannot be set on its own, and points cannot be added or removed (``check_may_set``,
``check_may_add_or_remove``); the points of one wavelength change wavelength together
(``fields_sharing``).

**Its light.** Each point's rays are launched as any object point's (``ray_launch``): filling
the entrance pupil's plane evenly, the cone of the NA being its edge, but about the axis (the
normal to the guide's face), not aimed at the first lens's centre as Zemax aims an object
point's (Rob, 261209: the rim's cones leaned in). The beam profile weighs them (``beam_profile.ray_weights``):
uniform, or Gaussian with the cone's edge at fill factor times the 1/e^2 radius, as a beam's
width is. A new guide is Gaussian (Rob, #330: it looks like a diverging laser beam with a
Gaussian cross-section). The light delivered (``collection``) samples the core evenly by area
and, at each point, the guide's cone about the axis (``emission_weights``): there "uniform" is
a radiance the same in every direction within the NA (as a multimode fibre's nearly is: even in
the direction sine, cos(theta) per unit solid angle), and Gaussian is Gaussian in the
direction sine over the NA.

Simplifications (agent_docs/optics.md, log 261209):

- The drawn rays and the image-plane analyses weigh the rays across the plane of the entrance
  pupil (in tan(theta)), as for any object point in RayCrafter and Zemax; the light delivered
  in the direction sine. The two differ by cos^4(theta), which is small at a fibre's NA (2% at
  NA 0.22, 15% at 0.39 at the cone's edge) and larger for a wide liquid light guide.
- The guide is round and centred on the axis.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np

from raycrafter.core import scan_mirror, scanners
from raycrafter.core.beam_profile import gaussian_intensity, is_gaussian
from raycrafter.core.media import check_numerical_apertures, medium_index
from raycrafter.core.state import (
    AnyField,
    BeamProfile,
    GuideRays,
    LightBeforeGuide,
    LightGuide,
    ObjectPoint,
    OpticalState,
)
from raycrafter.core.stop import stop_index

# The guide's points, in core radii above the axis: its centre, then its rim above and below.
POINT_HEIGHTS = (0.0, 1.0, -1.0)
DIAMETER_RANGE_MM = (0.001, 50.0)  # from a single-mode core to a wide liquid light guide
# The values of an object point that the guide sets
GUIDE_SET_ATTRIBUTES = ("height_x_mm", "height_y_mm", "numerical_aperture")
LIGHT_GUIDE_REASON = "Not for a light guide: it is an extended source, not one field"
# The analyses (plot names, ``report.figures.PLOT_KINDS``) that follow one field, so do not
# apply to a guide: their ``compute_`` functions give only LIGHT_GUIDE_REASON (#331).
NOT_FOR_LIGHT_GUIDE = (
    "through_focus",
    "focal_rays",
    "psf",
    "mtf",
    "ray_fan",
    "rms_vs_field",
    "vignetting",
    "field_curvature",
    "grid_distortion",
    "distortion",
    "wavefront_vs_field",
    "colour_spot",
    "colour_mtf",
    "focal_shift",
    "image_simulation",
    "pupil_walk",
    "pupil_power",
    "teaching",
    "dispersion",
    "wavefront_map",
    "opd_fan",
    "encircled_energy",
    "incident_angles",
    "seidel",
    "star_field",
    "star_test",
    "eyepiece_view",
)


def light_guide_reason(state: OpticalState, kind: str) -> str:
    """Why an analysis (by its plot name) does not apply to the design's light guide; "" if it
    does, or there is none. The ``compute_`` function of each analysis of
    ``NOT_FOR_LIGHT_GUIDE`` asks it first, so that every front end agrees (#331)."""
    if state.light_guide is not None and kind in NOT_FOR_LIGHT_GUIDE:
        return LIGHT_GUIDE_REASON
    return ""


def check_settings(diameter_mm: float, numerical_aperture: float) -> None:
    """ValueError if a guide could not have this core diameter or NA (the NA is checked
    against the medium it is in when the guide is set, ``set_light_guide``)."""
    low, high = DIAMETER_RANGE_MM
    if not low <= diameter_mm <= high:
        raise ValueError(
            f"A light guide's core is {low:g} to {high:g} mm across, not {diameter_mm:g} mm"
        )
    if not 0.0 < numerical_aperture < np.inf:
        raise ValueError(f"A light guide's NA must be above 0, not {numerical_aperture:g}")


def guide_points(guide: LightGuide, wavelengths_nm: list[float]) -> list[ObjectPoint]:
    """The fields a guide makes: every point (``POINT_HEIGHTS``) at every wavelength."""
    radius_mm = guide.diameter_mm / 2.0
    return [
        ObjectPoint(
            height_y_mm=height * radius_mm + 0.0,  # + 0.0: no -0.0
            numerical_aperture=guide.numerical_aperture,
            wavelength_nm=wavelength,
        )
        for height in POINT_HEIGHTS
        for wavelength in wavelengths_nm
    ]


def _wavelengths(state: OpticalState) -> list[float]:
    """The design's wavelengths, in the order the fields first have them."""
    return list(dict.fromkeys(light.wavelength_nm for light in state.fields))


def set_light_guide(
    state: OpticalState,
    diameter_mm: float | None = None,
    numerical_aperture: float | None = None,
    rays: GuideRays | str | None = None,
) -> None:
    """Give the design a light guide, or change its own: it then makes the fields.

    Values left out are the guide's own (a new guide's are ``LightGuide``'s defaults); ``rays``
    chooses what is drawn (``GuideRays``) and changes nothing else. Switching
    one on keeps the user's light aside (``LightBeforeGuide``), makes the fields object points
    (``fields.set_finite_object``: the scan mirror goes off and the source plane moves in front
    of the first lens), the profile Gaussian and "Fields fill the stop" off (the guide's NA
    stands). The guide takes the fields' wavelengths.

    Raises
    ------
    ValueError
        If the diameter or NA is out of range (``check_settings``), or the NA is not less than
        the index of the medium at the source plane, or a mirror part way along the path
        scans (#375); nothing is changed then.
    """
    # The field rules check this module's guards, so they are imported here, not at the top.
    from raycrafter.core.fields import set_finite_object

    switching_on = state.light_guide is None
    if switching_on and scanners.has_scanners(state):
        raise ValueError("A scanning mirror needs a laser beam, not a light guide")
    old = state.light_guide or LightGuide(light_before=_light_before(state))
    guide = replace(
        old,
        diameter_mm=old.diameter_mm if diameter_mm is None else float(diameter_mm),
        numerical_aperture=(
            old.numerical_aperture if numerical_aperture is None else float(numerical_aperture)
        ),
        rays=old.rays if rays is None else GuideRays(rays),
    )
    check_settings(guide.diameter_mm, guide.numerical_aperture)
    before = copy.deepcopy(state)
    try:
        set_finite_object(state, True)
        selected_wavelength = state.selected_field.wavelength_nm
        wavelengths = _wavelengths(state)
        state.fields = list[AnyField](guide_points(guide, wavelengths))
        state.selected_field_index = wavelengths.index(selected_wavelength)
        state.light_guide = guide
        if switching_on:
            state.beam_profile = BeamProfile.GAUSSIAN
            state.fields_fill_stop = False  # the guide's NA stands (``stop.fill_refusal``)
        check_numerical_apertures(state)
    except ValueError:
        state.__dict__.update(before.__dict__)
        raise


def _light_before(state: OpticalState) -> LightBeforeGuide:
    """The user's light, as a guide keeps it aside."""
    return LightBeforeGuide(
        fields=tuple(copy.deepcopy(state.fields)),
        selected_field_index=state.selected_field_index,
        beam_profile=state.beam_profile,
        scan_mirror_enabled=state.scan_mirror.enabled,
        source_z=state.source_z,
        source_gap_locked=state.source_gap_locked,
        fields_fill_stop=state.fields_fill_stop,
    )


def clear_light_guide(state: OpticalState) -> None:
    """Switch the light guide off and put back the user's light as it was before it
    (``LightGuide.light_before``). Nothing changes without a guide.

    What comes back is made to fit the design as it is now, so that it can be saved and opened
    again (log 261209):

    - A scan mirror that comes back makes its beams afresh from its settings now (they may have
      been changed meanwhile), at the kept fields' wavelengths, and the fields do not fill the
      stop.
    - "Fields fill the stop" comes back only if there is still a stop.
    - Object points whose NA is no longer below the index of the medium they are in (the
      source gap's medium changed meanwhile) are not put back: the guide's centre points stay
      instead, as for a guide with no light kept aside.

    The source plane goes back too, unless an element now stands in front of where it was.
    A guide with no light kept aside (one from a version 33 or 34 file) leaves its centre
    point at each wavelength, as object points.
    """
    guide = state.light_guide
    if guide is None:
        return
    state.light_guide = None
    before = guide.light_before
    if before is not None:
        guide_fields, guide_selected = state.fields, state.selected_field_index
        state.fields = list(copy.deepcopy(before.fields))
        state.selected_field_index = before.selected_field_index
        try:
            check_numerical_apertures(state)
        except ValueError:
            state.fields, state.selected_field_index = guide_fields, guide_selected
            before = None
    if before is None:
        count = len(state.fields) // len(POINT_HEIGHTS)  # wavelengths
        state.selected_field_index %= count
        state.fields = state.fields[:count]
        return
    state.beam_profile = before.beam_profile
    state.scan_mirror.enabled = before.scan_mirror_enabled
    if not state.elements or before.source_z <= state.elements[0].z:
        state.source_z = before.source_z
        state.source_gap_locked = before.source_gap_locked
    state.fields_fill_stop = before.fields_fill_stop and stop_index(state) is not None
    if state.scan_mirror.enabled:
        state.fields_fill_stop = False
        scan_mirror.set_wavelengths(state, _wavelengths(state))


def point_place(light: AnyField, rays: GuideRays = GuideRays.POINTS) -> str:
    """What one of a guide's points is, for a legend: where it is on the core ("Core centre" or
    "Core rim"), or with ``GuideRays.DIRECTIONS`` which beam it is ("Straight ahead", "Upward"
    or "Downward")."""
    height = getattr(light, "height_y_mm", 0.0)
    if rays == GuideRays.DIRECTIONS:
        return "Straight ahead" if height == 0.0 else "Upward" if height > 0.0 else "Downward"
    return "Core centre" if height == 0.0 else "Core rim"


def fields_match_guide(state: OpticalState) -> bool:
    """Whether the fields are the points the (set) guide makes, as a file's must be."""
    guide = state.light_guide
    if guide is None or len(state.fields) % len(POINT_HEIGHTS):
        return False
    count = len(state.fields) // len(POINT_HEIGHTS)
    expected = guide_points(guide, [light.wavelength_nm for light in state.fields[:count]])
    return all(
        isinstance(light, ObjectPoint)
        and math.isclose(light.height_y_mm, point.height_y_mm, abs_tol=1e-9)
        and light.height_x_mm == 0.0
        and math.isclose(light.numerical_aperture, point.numerical_aperture)
        and light.wavelength_nm == point.wavelength_nm
        for light, point in zip(state.fields, expected, strict=True)
    )


def check_may_set(state: OpticalState, attributes: list[str]) -> None:
    """ValueError if the light guide sets one of these values of the fields."""
    set_by_guide = [name for name in attributes if name in GUIDE_SET_ATTRIBUTES]
    if state.light_guide is not None and set_by_guide:
        raise ValueError(
            f"The light guide sets its points' {', '.join(set_by_guide)}: change its diameter "
            "or NA, or switch it off"
        )


def check_may_add_or_remove(state: OpticalState) -> None:
    """ValueError if fields cannot be added or removed, as the light guide makes them."""
    if state.light_guide is not None:
        raise ValueError(
            "The light guide makes the object points: add a wavelength, or switch it off"
        )


def fields_sharing(state: OpticalState, field_index: int, attribute: str) -> list | None:
    """The fields that change ``attribute`` together with field ``field_index`` under a guide
    (its points of one wavelength, for a wavelength); None if the guide has no say."""
    if state.light_guide is None or attribute != "wavelength_nm":
        return None
    count = len(state.fields) // len(POINT_HEIGHTS)
    return state.fields[field_index % count :: count]


def cone_half_angle_deg(state: OpticalState, wavelength_nm: float) -> float:
    """The half-angle (degrees) of the guide's cone in the medium at the source plane."""
    assert state.light_guide is not None
    index = medium_index(state.medium_at_source(), wavelength_nm)
    return math.degrees(math.asin(min(state.light_guide.numerical_aperture / index, 1.0)))


def emission_weights(
    state: OpticalState, angle_deg: np.ndarray, wavelength_nm: float
) -> np.ndarray:
    """How much light the guide sends along rays at these angles to the axis, per unit solid
    angle, for rays spread evenly in solid angle within its cone (``cone_half_angle_deg``).

    Uniform, the radiance is the same in every direction within the cone: cos(theta) per unit
    solid angle, even in the direction sine. Gaussian, that times the Gaussian of sin(theta)
    over the sine of the cone's edge (the fill factor's edge).
    """
    theta = np.radians(np.asarray(angle_deg, dtype=float))
    edge = math.radians(cone_half_angle_deg(state, wavelength_nm))
    weights = np.cos(theta)
    if is_gaussian(state):
        weights = weights * gaussian_intensity(
            (np.sin(theta) / math.sin(edge)) ** 2, state.gaussian_fill_factor
        )
    return np.where(theta <= edge + 1e-12, weights, 0.0)
