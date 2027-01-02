"""The spot in which two-photon excitation happens: its size in x, y, z and across the scan (#595).

Two-photon excitation goes as the square of the light's intensity, so it happens only close to the
focus. This module gives the full width at half maximum of the squared intensity across the light
(x, y) and along it (z), in the medium the light is focused in, beside the widths the same light
would have with no aberrations at all.

**The light at the focus** (``two_photon_light``). The rays of ``wavefront`` stand for plane waves,
one for each point of the pupil, with the direction, phase and strength it has worked out. Their sum
is the field anywhere near the focus, not only on the image plane as for the PSF. The waves are taken
where the focus is: if it is off the image plane by more than ``REFOCUS_DEPTHS`` of the depth of focus
the field is traced again to a plane at the focus (``evaluation_plane.cut_off``). The further from
the focus the sums go, the more points of the pupil they need, or false light appears there.

**An ideal lens is taken as an objective.** It bends its rays by the tangent law, n tan(theta) = h / f,
which no sharp lens of high NA does: an objective obeys the sine condition, n sin(theta) = h / f. A
beam that fills an objective of NA 0.79 in water leaves the ideal lens at NA 0.68, and its spot would
be 1.4 times too long. So where nothing but an ideal lens makes the cone, its rays are given the
objective's directions (``two_photon_light.by_sine_condition``), and ``included`` says so.

**The field is a vector.** In a wide cone the field of each wave points across that wave's own
direction, so the waves from the sides of the pupil do not all pull the same way, and the spot is
longer along the light's polarisation. The scalar sum of the PSF knows nothing of it. Against the
scalar sum the squared spot is, for an evenly filled pupil in water, along x, y and z:

====== ============================ ==========================
NA     linear polarisation, along x circular or unpolarised
====== ============================ ==========================
0.5    +3 %, 0, 0                   +1 %, +1 %, 0
0.8    +9 %, -1 %, 0                +4 %, +4 %, 0
1.05   +20 %, -2 %, 0               +8 %, +8 %, 0
====== ============================ ==========================

So the sum is over vectors (Richards and Wolf's integral): each wave's field is the light's own
(``polarisation.jones_at_the_end``) turned by the smallest turn that takes the middle of the light
to the wave's direction, as a lens turns it. Unpolarised light is two halves that do not
interfere; its mean intensity is that of circular light, and that mean is what is squared. (If each
pulse had its own polarisation it would be the mean of the squares: the same at the middle, and the
widths differ by 0.1 % at NA 1.05.)

**Where the axes are.** z is along the middle of the light, from its mean direction. x and y are
the bench's, turned with it. Under a microscope objective, whose light comes down parallel to its
axis at every scan angle, that is the axis of the objective, and z is the depth.

**Checks** (``test_two_photon``). Against the published fits to the evenly filled objective
(Zipfel, Williams and Webb 2003, Nature Biotechnology 21, 1369), unpolarised light agrees to 3 %
from NA 0.3 to 1.05, the fits being no closer than that; against the integrals of Richards and Wolf
over Bessel functions to 1e-3; against a Gaussian beam's closed forms (sizes and signal) at low NA to
1 %. The Pacific Optica Cousa behind a scan engine, with its cover glass and 0.4 mm of water, gives
0.76 and 6.4 um for a Gaussian beam at 920 nm; its makers measured 0.69 and 6.0 um at 910 nm with its
pupil filled (Yu et al. 2024, Nature Methods 21, 132).

So beside the user's own spot is that of the objective's stated NA evenly filled
(``filled_width_um``), which is what makers quote: 0.68 and 5.94 um for the Cousa at 910 nm.

**The signal.** ``signal`` is the squared intensity summed over all of the volume the light goes
through, for the same laser power: what a fluorescent object much bigger than the spot gives.
``peak_signal`` is the square of the intensity at the brightest point: what an object much smaller
than the spot gives. Aberrations spread the light and lower the second much more than the first.
Light cut off on the way lowers both, as the square of what is left. Both are good to about 1 %.

**Pulses** are taken at their central wavelength. The 12 nm of a 100 fs pulse at 920 nm change the
spot of a perfect lens by less than 0.1 %; a lens whose focus moves with wavelength spreads it
more.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.beam_profile import has_gaussian_profile
from raycrafter.core.correction_collar import collar_gap_mm, cover_glass_mm, has_collar
from raycrafter.core.field_names import scan_line
from raycrafter.core.field_sweep import checked_max_angle, why_no_sweep
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.materials import AIR, material_in_text
from raycrafter.core.polarisation import compute_polarisation
from raycrafter.core.state import EvaluatedState, OpticalState, PlacedLens
from raycrafter.core.two_photon_light import (
    TOO_ABERRATED_REASON,
    VOLUME_POINT_STEP,
    FocusedLight,
    ends_in_ideal_lens,
    evenly_filled_light,
    go_on,
    last_lens,
    lights_at_focus,
    objective_takes_cone,
    stated_numerical_aperture,
)
from raycrafter.lenscatalog.cousa import COLLAR_RANGE_MM, SHORT_NAME, WATER_BEHIND_GLASS_MM
from raycrafter.lenscatalog.whitebox import (
    collar_setting_mm,
    is_microscope_objective,
    short_name,
)

SHORTEST_WAVELENGTH_NM = 700.0  # two-photon excitation is offered for light longer than this
SCAN_POINTS = 7  # angles from 0 to the largest
# The search for the brightest point: planes and points this far out and this far apart, in those
# widths, or so many RMS radii of the rays' spot if that is more.
SEARCH_WIDTHS = 3.0
SEARCH_STEP_WIDTHS = 0.35
SEARCH_MOST_POINTS = 121  # across the light, and
SEARCH_MOST_PLANES = 61
SEARCH_CLOSER = 6  # further looks, each a third as wide
LINE_POINTS = 241  # along each line the widths are measured on
LINE_WIDTHS = 2.0  # its first half length, in those widths; doubled until both sides are in it
LINE_DOUBLINGS = 6
# The pictures: half their size along the light, and the least half size across it, in the
# spot's own widths; across it they are never less than this share of the half size along.
PICTURE_WIDTHS_ALONG = 1.15
PICTURE_WIDTHS_ACROSS = 2.2
PICTURE_SHAPE = 0.35
PICTURE_POINTS = 241
# Planes of the sum over the volume, for each expected width of the spot
VOLUME_PLANES_PER_WIDTH = 4
# Below this Fresnel number the sum of plane waves is off by more than about 1 %.
SMALLEST_FRESNEL_NUMBER = 10.0

# What the rows of sizes are of (``width_rows``)
SPOT_ROW, BEST_ROW, FILLED_ROW = "Spot", "Perfect lens", "Filled evenly to NA {na:g}"
NO_LENS_REASON = "No lens on the bench"
WAVELENGTH_REASON = (
    "Two-photon excitation needs light of more than {limit:g} nm, and this beam is at "
    "{wavelength:g} nm"
)
TISSUE_NOTE = "Aberrations and scattering in the tissue are not counted"
IDEAL_LENS_NOTE = (
    "The ideal lens adds no aberrations of its own, nor does the tissue: a real spot is larger"
)
AS_OBJECTIVE_NOTE = (
    "The ideal lens is taken as an objective, which makes NA {real:.2f} of this beam (the other "
    "plots: NA {own:.2f}). It adds no aberrations of its own, nor does the tissue: a real spot is "
    "larger"
)
GLASS_BEHIND_IDEAL_NOTE = (
    "The glass behind the ideal lens aberrates its light, which an objective made for that glass "
    "would put right"
)
TOO_WIDE_NOTE = (
    "No objective of this focal length takes so wide a beam: check its focal length and the beam's "
    "width"
)
LEANING_NOTE = (
    "The beam leans too steeply, or is too far off the axis, for an objective of this focal length, so "
    "the ideal lens is left as it is. Its spot is several times larger than that of a beam an "
    "objective just takes"
)
LEANING_REASON = "An objective of this focal length does not take a beam that leans so steeply"
COVER_GLASS_NOTE = (
    "{name} is made to focus through a cover glass into water or tissue. Put both on the bench (a "
    "window, and water behind it{amounts}), or the spot is not the one in your sample"
)
COLLAR_FIXED_NOTE = (
    "{name} is corrected for {glass:.2f} mm of cover glass and {water:.2f} mm of water (here "
    "{glass_here:.2f} and {water_here:.2f} mm)"
)
COLLAR_WRONG_NOTE = (
    "{name} is corrected for {glass:.2f} mm of cover glass and {water:.2f} mm of water, and the bench "
    "has {glass_here:.2f} and {water_here:.2f} mm: the spot is larger for it"
)
SET_WATER_NOTE = (
    ". Set the gap behind the glass to {water:.2f} mm, lock it and press Focus: the glass and the "
    "image plane then move together"
)
TURN_COLLAR_NOTE = ". On the real {name} you would turn the collar"
# The makers who state that the lens has a collar (the black box itself has it fixed)
WITH_COLLAR = ("Pacific Optica Cousa",)
# The light fills an objective if its NA is at least this share of the stated one
FILLED_SHARE = 0.97
CLIPPED_WORTH_SAYING = 0.02  # of the light
GAUSSIAN_EDGE_NOTE = " (not counting the Gaussian's light outside the beam's edge)"
COLLAR_SET_NOTE = "Correction collar at {glass:.2f} mm of cover glass"
COLLAR_TURN_NOTE = (
    "Turn the collar: it is set for {glass:.2f} mm of cover glass and {water:g} mm of water, not for "
    "what is on the bench. Select the objective, then press Set for this bench"
)
COLLAR_AT_END_NOTE = (
    "The glass and water on the bench are {more} than {name}'s correction collar can put right"
)
COLLAR_GOOD_PEAK_SHARE = 0.8  # below it, the spot is no longer near the best
COLLAR_GLASS_LEEWAY_MM = 0.05  # so near the setting, neither makes a spot poor
COLLAR_WATER_LEEWAY_MM = 0.05
# A collar that turns: water has this share of the effect of as much glass, and the mark is right
# to this much glass from 850 to 1300 nm.
WATER_AS_GLASS = 0.92
COLLAR_MARK_LEEWAY_MM = 0.12
COLLAR_END_LEEWAY_MM = 0.005  # a gap this near an end of its range is at it
NA_WORTH_A_NOTE = 0.05  # the share by which those differ, above which it is said
SLOW_LIGHT_NOTE = (
    "The beam is so narrow for its distance to the focus that the sizes are approximate"
)


@dataclass
class TwoPhotonSpot:
    """The spot of two-photon excitation of one field: the squared intensity at its focus.

    Attributes
    ----------
    field_index : int
    wavelength_nm : float
    width_um : tuple of float
        Its full width at half maximum in x, y and z (um), on lines through the brightest point:
        z along the middle of the light, x and y across it.
    best_width_um : tuple of float
        The same for this light with no aberrations: the same cone, brightness and polarisation.
    stated_numerical_aperture : float
        The NA stated for the objective (by its maker or patent); NaN where the light
        goes through none, or the medium cannot hold that NA.
    filled_width_um : tuple of float
        The same for that NA evenly filled, in this medium, with no aberrations: what makers and
        papers quote. NaN with no stated NA.
    peak_share : float
        The squared intensity at the brightest point over that of ``best_width_um``'s spot.
    focus_offset_um : float
        How far behind the image plane the brightest point is (um), along the axis: behind the
        evaluation plane, where that is in use (``plane_name``).
    numerical_aperture : float
        Of the light at the focus, out to its edge.
    light_through : float
        The share of the beam, as wide as it is set, that is not cut off on the way.
    gaussian_edge_left_out : bool
        True for a Gaussian beam launched out to its edge only: ``light_through`` leaves out what is
        further out (13.5 % of it, where the edge is its 1/e^2 width).
    filled_share : float
        How much of the stated NA the beam fills, 1 if all; NaN where none is stated.
    index : float
        Refractive index of the medium the focus is in.
    medium : str
        Its name.
    polarisation : str
        The light's polarisation there, in words.
    included : str
        What the spot does and does not count of the aberrations, in words.
    across_um, along_um : numpy.ndarray
        Where the pictures' points are, from the brightest point (um).
    face_on : numpy.ndarray
        The squared intensity across the light there: a row for each y, a column for each x, both
        of ``across_um``. 1 at the brightest point.
    side_on : numpy.ndarray
        The same in the plane of x and z: a row for each x (``across_um``), a column for each z
        (``along_um``).
    notes : list of str
        What to put right, or to know, for the sizes to be those of the user's own spot.
    plane_name : str
        What the plane ``focus_offset_um`` is from is called.
    unavailable_reason : str
        Why there is no spot; "" if there is one.
    """

    field_index: int
    wavelength_nm: float
    width_um: tuple[float, float, float] = (math.nan,) * 3
    best_width_um: tuple[float, float, float] = (math.nan,) * 3
    stated_numerical_aperture: float = math.nan
    filled_width_um: tuple[float, float, float] = (math.nan,) * 3
    peak_share: float = math.nan
    focus_offset_um: float = math.nan
    numerical_aperture: float = math.nan
    light_through: float = math.nan
    gaussian_edge_left_out: bool = False
    filled_share: float = math.nan
    index: float = 1.0
    medium: str = "air"
    polarisation: str = ""
    included: str = ""
    across_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    along_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    face_on: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    side_on: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    notes: list[str] = field(default_factory=list)
    plane_name: str = "image plane"
    unavailable_reason: str = ""


@dataclass
class TwoPhotonScan:
    """The two-photon spot against scan or field angle.

    Attributes
    ----------
    field_index : int
        The field that is swung through the angles.
    wavelength_nm : float
    angles_deg : numpy.ndarray
    width_um, best_width_um : numpy.ndarray
        Three rows (x, y, z) of full widths at half maximum (um), a column for each angle; NaN
        where there is no spot.
    signal, peak_signal : numpy.ndarray
        The two-photon signal for the same laser power, of an object much bigger than the spot and
        of one much smaller, over its value at the first angle.
    light_through : numpy.ndarray
        The share of the light that is not cut off on the way.
    angle_label : str
        What the angles are, with the unit.
    scan_line : str
        Which line of a scan they follow (``field_names.scan_line``); "" without scanners.
    missing_reason : str
        Why there is no spot at some of the angles; "" if there is one at each.
    unavailable_reason : str
        Why there is nothing to show; "" if there is.
    """

    field_index: int
    wavelength_nm: float
    angles_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    width_um: np.ndarray = field(default_factory=lambda: np.empty((3, 0)))
    best_width_um: np.ndarray = field(default_factory=lambda: np.empty((3, 0)))
    signal: np.ndarray = field(default_factory=lambda: np.empty(0))
    peak_signal: np.ndarray = field(default_factory=lambda: np.empty(0))
    light_through: np.ndarray = field(default_factory=lambda: np.empty(0))
    angle_label: str = scanners.FIELD_ANGLE_LABEL
    scan_line: str = ""
    missing_reason: str = ""
    unavailable_reason: str = ""


# ------------------------------------------------------------------------ measuring


def _brightest_point(light: FocusedLight) -> tuple[np.ndarray, float]:
    """Where the light is brightest (x, y, z in mm from its origin), and its intensity there."""
    if light.spot_rms_mm == 0.0 and not light.phase_mm.any():
        origin = np.zeros(3)  # every wave in step
        return origin, float(light.intensity_along(2, np.zeros(1), origin)[0])
    widths = light.expected_widths_mm
    half = np.maximum(SEARCH_WIDTHS * widths, light.rays_spot_mm)
    counts = 2 * np.ceil(half / (SEARCH_STEP_WIDTHS * widths)).astype(int) + 1
    counts = np.minimum(counts, [SEARCH_MOST_POINTS, SEARCH_MOST_POINTS, SEARCH_MOST_PLANES])
    centre = np.zeros(3)
    for look in range(SEARCH_CLOSER + 1):
        u, v, along = (np.linspace(-h, h, count) for h, count in zip(half, counts))
        found, best = centre, 0.0  # anew: the first look is in single precision
        along_u = light.waves_along(0, u, single_precision=look == 0)
        along_v = light.waves_along(1, v, single_precision=look == 0).T
        for z_mm in along:
            at = centre + np.array([0.0, 0.0, z_mm])
            values = light.intensity_of(along_u, along_v, at)
            row, column = np.unravel_index(np.argmax(values), values.shape)
            if values[row, column] > best:
                best = float(values[row, column])
                found = at + np.array([u[column], v[row], 0.0])
        steps = 2.0 * half / (counts - 1)
        centre, half, counts = found, steps, np.array([5, 5, 5])
    return centre, best


def _widths_mm(light: FocusedLight, at_mm: np.ndarray, peak: float) -> np.ndarray:
    """The full widths at half maximum of the squared intensity on the lines in x, y and z through
    the brightest point (mm); NaN where the light never falls to half."""
    return np.array(
        [
            _width_on_line(light, axis, half, at_mm, peak)
            for axis, half in enumerate(LINE_WIDTHS * light.expected_widths_mm)
        ]
    )


def _width_on_line(
    light: FocusedLight, axis: int, half_mm: float, at_mm: np.ndarray, peak: float
) -> float:
    middle = LINE_POINTS // 2
    for _doubling in range(LINE_DOUBLINGS):
        offsets = np.linspace(-half_mm, half_mm, LINE_POINTS)
        squared = (light.intensity_along(axis, offsets, at_mm) / peak) ** 2
        right = _first_below_half(offsets[middle:], squared[middle:])
        left = _first_below_half(-offsets[middle::-1], squared[middle::-1])
        if math.isfinite(left + right):
            # Again, at this width's own scale: its two ends are then found to 1e-4 of it
            if half_mm > 4.0 * (left + right):
                half_mm = left + right
                continue
            return left + right
        half_mm *= 2.0
    return math.nan


def _first_below_half(offsets: np.ndarray, squared: np.ndarray) -> float:
    """How far out the values first fall to a half, between points by a straight line."""
    below = np.flatnonzero(squared < 0.5)
    if not below.size:
        return math.nan
    after = int(below[0])
    before = after - 1
    fraction = (squared[before] - 0.5) / (squared[before] - squared[after])
    return float(offsets[before] + fraction * (offsets[after] - offsets[before]))


def _whole_signal(light: FocusedLight) -> float:
    """The squared intensity summed over the whole volume of the light, good to about 1 %.

    Plane by plane over ``volume_half_length_mm`` each way from the best focus. Further out the
    light is the rays', whose planes' sums fall as one over the square of the distance
    (``far_sum_mm``)."""
    half_along = light.volume_half_length_mm
    within = _signal_between(light, -half_along, half_along)
    return within + light.power**2 * light.far_sum_mm * 2.0 / half_along


def _signal_between(light: FocusedLight, start_mm: float, end_mm: float) -> float:
    """The squared intensity summed over the volume between two planes across the light, by their
    distances from its origin."""
    step_mm = VOLUME_POINT_STEP * light.wavelength_mm / light.cone
    middle, half_along = 0.5 * (start_mm + end_mm), 0.5 * (end_mm - start_mm)
    widths_along = 2.0 * half_along / float(light.expected_widths_mm[2])
    nodes, weights = np.polynomial.legendre.leggauss(
        math.ceil(VOLUME_PLANES_PER_WIDTH * widths_along)
    )
    counts = np.ceil(light.volume_reach_mm(middle + half_along * nodes) / step_mm).astype(int)
    most = int(counts.max())
    across = step_mm * np.arange(-most, most + 1)
    along_u = light.waves_along(0, across, single_precision=True)
    along_v = light.waves_along(1, across, single_precision=True).T
    total = 0.0
    for node, weight, count in zip(nodes, weights, counts):
        inside = slice(most - count, most + count + 1)
        at_mm = np.array([0.0, 0.0, middle + half_along * node])
        values = light.intensity_of(along_u[:, inside], along_v[inside], at_mm)
        total += half_along * weight * float(np.sum(values.astype(float) ** 2)) * step_mm**2
    return total


# ------------------------------------------------------------------------- results


def two_photon_reason(state: OpticalState) -> str:
    """Why the selected field has no two-photon spot, as far as can be told without tracing it;
    "" if nothing speaks against one."""
    if reason := light_guide_reason(state, "two_photon"):
        return reason
    light = state.selected_field
    if not state.focusing_elements:
        return NO_LENS_REASON
    if light.wavelength_nm <= SHORTEST_WAVELENGTH_NM:
        return WAVELENGTH_REASON.format(
            limit=SHORTEST_WAVELENGTH_NM, wavelength=light.wavelength_nm
        )
    return ""


@dataclass
class TwoPhotonSpotPlan:
    """The selected field's light at its focus, traced and ready to be measured
    (``finish_two_photon_spot``)."""

    result: TwoPhotonSpot
    light: FocusedLight | None = None
    filled: FocusedLight | None = None  # of an objective with a stated NA
    collar_note: str = ""  # said if the spot turns out poor


def compute_two_photon_spot(state: OpticalState) -> TwoPhotonSpot:
    """The two-photon spot of the selected field: its sizes and its pictures."""
    return finish_two_photon_spot(prepare_two_photon_spot(state))


def prepare_two_photon_spot(state: OpticalState) -> TwoPhotonSpotPlan:
    """Trace what ``compute_two_photon_spot`` needs. The rest needs no Optiland, so may be done on
    another thread."""
    reason = two_photon_reason(state)
    result = TwoPhotonSpot(state.selected_field_index, state.selected_field.wavelength_nm)
    if reason:
        return TwoPhotonSpotPlan(replace(result, unavailable_reason=reason))
    (light,) = lights_at_focus(state, [state.selected_field])
    if isinstance(light, str):
        return TwoPhotonSpotPlan(replace(result, unavailable_reason=light))
    result.numerical_aperture, result.index = light.numerical_aperture, light.index
    result.light_through = light.power
    result.gaussian_edge_left_out = (
        has_gaussian_profile(state, state.selected_field)
        and scanners.launched_power_share(state, state.selected_field) is None
    )
    result.medium = state.image_medium()
    if isinstance(state, EvaluatedState):
        result.plane_name = "evaluation plane"
    result.polarisation = compute_polarisation(state).final.text
    result.included, result.notes = _what_is_included(state, light)
    if light.fresnel_number < SMALLEST_FRESNEL_NUMBER:
        result.notes.append(SLOW_LIGHT_NOTE)
    filled = None
    stated = stated_numerical_aperture(state)
    if stated < light.index:  # not NaN either
        result.stated_numerical_aperture = stated
        result.filled_share = _filled_share(state, light, stated)
        filled = evenly_filled_light(state, state.selected_field, stated, light.index)
    return TwoPhotonSpotPlan(result, light, filled, _collar_note(state))


def finish_two_photon_spot(
    plan: TwoPhotonSpotPlan, should_stop: Callable[[], bool] = go_on
) -> TwoPhotonSpot:
    """Measure and draw the spot of a plan.

    Raises
    ------
    TwoPhotonStopped
        If ``should_stop`` says so.
    """
    result, light = plan.result, plan.light
    if light is None:
        return result
    light = replace(light, should_stop=should_stop)
    at_mm, peak = _brightest_point(light)
    widths = _widths_mm(light, at_mm, peak)
    perfect = light.without_aberrations()
    at_middle, best_peak = _brightest_point(perfect)
    best_widths = _widths_mm(perfect, at_middle, best_peak)
    if not np.isfinite([widths, best_widths]).all():
        return replace(result, unavailable_reason=TOO_ABERRATED_REASON)
    if plan.filled is not None:
        filled = replace(plan.filled, should_stop=should_stop)
        result = replace(
            result, filled_width_um=_in_um(_widths_mm(filled, *_brightest_point(filled)))
        )
    peak_share = (peak / best_peak) ** 2
    if plan.collar_note and peak_share < COLLAR_GOOD_PEAK_SHARE:
        result = replace(result, notes=[*result.notes, plan.collar_note])
    half_along = PICTURE_WIDTHS_ALONG * widths[2]
    half_across = max(PICTURE_WIDTHS_ACROSS * widths[:2].max(), PICTURE_SHAPE * half_along)
    across = np.linspace(-half_across, half_across, PICTURE_POINTS)
    along = np.linspace(-half_along, half_along, PICTURE_POINTS)
    return replace(
        result,
        width_um=_in_um(widths),
        best_width_um=_in_um(best_widths),
        peak_share=peak_share,
        focus_offset_um=1000.0 * (light.focus_offset_mm + float(at_mm[2] * light.direction[2])),
        across_um=1000.0 * across,
        along_um=1000.0 * along,
        face_on=(light.intensity(0, 1, across, across, at_mm) / peak) ** 2,
        side_on=(light.intensity(2, 0, along, across, at_mm) / peak) ** 2,
    )


def _in_um(widths_mm: np.ndarray) -> tuple[float, float, float]:
    x, y, z = (1000.0 * float(width) for width in widths_mm)
    return x, y, z


def _what_is_included(state: OpticalState, light: FocusedLight) -> tuple[str, list[str]]:
    """What the spot does and does not count, in a sentence or two, and what to put right for it to
    be the user's own spot. Both depend on what the last lens is: under a microscope, the
    objective."""
    last = last_lens(state)
    if last is not None and has_collar(last):
        if state.image_medium() == AIR:
            return TISSUE_NOTE, [COVER_GLASS_NOTE.format(name=SHORT_NAME, amounts="")]
        return f"{TISSUE_NOTE}. {COLLAR_SET_NOTE.format(glass=cover_glass_mm(last))}", []
    if last is None or not (last.is_paraxial or last.is_black_box):
        return TISSUE_NOTE, []
    if last.is_black_box:
        in_air = state.image_medium() == AIR
        setting = collar_setting_mm(last.black_box or "")
        if in_air and is_microscope_objective(last.black_box or ""):
            amounts = "" if setting is None else ": {:.2f} and {:.2f} mm".format(*setting)
            note = COVER_GLASS_NOTE.format(name=short_name(last.name), amounts=amounts)
            return TISSUE_NOTE, [note]
        if setting is not None and not in_air:
            fixed = COLLAR_FIXED_NOTE.format(**_glass_and_water(state, last, setting))
            return f"{TISSUE_NOTE}. {fixed}", []
        return TISSUE_NOTE, []
    if not last.is_ideal_thin_lens or last.sine_condition:  # it obeys the sine condition itself
        return IDEAL_LENS_NOTE, []
    included = TISSUE_NOTE if last.aberrations is not None else IDEAL_LENS_NOTE
    if light.as_objective:
        real, index = light.numerical_aperture, light.index
        own = real / math.sqrt(1.0 + (real / index) ** 2)
        if real > (1.0 + NA_WORTH_A_NOTE) * own and last.aberrations is None:
            included = AS_OBJECTIVE_NOTE.format(own=own, real=real)
        return included, []
    if not ends_in_ideal_lens(state):
        return included, [GLASS_BEHIND_IDEAL_NOTE]
    leans = objective_takes_cone(light.numerical_aperture, light.index)
    return included, [LEANING_NOTE if leans else TOO_WIDE_NOTE]


def _behind(state: OpticalState, last: PlacedLens) -> tuple[float, float]:
    """The glass and the water (mm) between an objective and the image plane."""
    behind = [element for element in state.elements if element.back_z > last.back_z]
    water_mm = state.image_z - max([last.back_z, *(element.back_z for element in behind)])
    return sum(element.thickness for element in behind), water_mm


def _glass_and_water(
    state: OpticalState, last: PlacedLens, setting: tuple[float, float]
) -> dict[str, Any]:
    """What a note says of the glass and water a black box is corrected for, and those here."""
    glass_mm, water_mm = _behind(state, last)
    return {
        "name": short_name(last.name),
        "glass": setting[0],
        "water": setting[1],
        "glass_here": glass_mm,
        "water_here": water_mm,
    }


def _collar_note(state: OpticalState) -> str:
    """That the glass and water behind an objective are not those its black box's correction collar
    is fixed for, or its own collar is turned to, or "". A box's collar cannot be turned."""
    last = last_lens(state)
    if last is None or state.image_medium() == AIR:
        return ""
    turns = has_collar(last) and not last.flipped
    setting = collar_setting_mm(last.black_box or "")
    if setting is None and not turns:
        return ""
    glass_mm, water_mm = _behind(state, last)
    if turns:
        set_for_mm = cover_glass_mm(last)
        as_glass_mm = glass_mm + WATER_AS_GLASS * (water_mm - WATER_BEHIND_GLASS_MM)
        if abs(as_glass_mm - set_for_mm) <= COLLAR_MARK_LEEWAY_MM:
            return ""
        end_mm = COLLAR_RANGE_MM[1 if as_glass_mm > set_for_mm else 0]
        if abs(collar_gap_mm(last) - end_mm) <= COLLAR_END_LEEWAY_MM:
            more = "more" if as_glass_mm > set_for_mm else "less"
            return COLLAR_AT_END_NOTE.format(more=more, name=SHORT_NAME)
        return COLLAR_TURN_NOTE.format(glass=set_for_mm, water=WATER_BEHIND_GLASS_MM)
    assert setting is not None
    glass_is_right = abs(glass_mm - setting[0]) <= COLLAR_GLASS_LEEWAY_MM
    if glass_is_right and abs(water_mm - setting[1]) <= COLLAR_WATER_LEEWAY_MM:
        return ""  # near enough: a poor spot has another cause, such as a steep angle
    note = COLLAR_WRONG_NOTE
    if glass_is_right:
        note += SET_WATER_NOTE
    elif last.black_box in WITH_COLLAR:
        note += TURN_COLLAR_NOTE
    return note.format(**_glass_and_water(state, last, setting))


@dataclass
class TwoPhotonScanPlan:
    """The light at each angle of a sweep, traced and ready for ``finish_two_photon_scan``."""

    result: TwoPhotonScan
    lights: list[FocusedLight | str] = field(default_factory=list)


def compute_two_photon_scan(
    state: OpticalState, max_angle_deg: float | None = None, points: int = SCAN_POINTS
) -> TwoPhotonScan:
    """The two-photon spot's size and signal for the selected field swung from 0 to the largest
    angle, as ``wavefront_results.compute_wavefront_vs_field`` swings it. The spot is measured at
    its own focus at each angle, wherever the image plane is.

    Raises
    ------
    ValueError
        If the angle or the number of points is out of range.
    """
    return finish_two_photon_scan(prepare_two_photon_scan(state, max_angle_deg, points))


def prepare_two_photon_scan(
    state: OpticalState, max_angle_deg: float | None = None, points: int = SCAN_POINTS
) -> TwoPhotonScanPlan:
    """Trace what ``compute_two_photon_scan`` needs. The rest needs no Optiland, so may be done on
    another thread."""
    max_angle = checked_max_angle(state, max_angle_deg, points)
    selected = state.selected_field
    result = TwoPhotonScan(state.selected_field_index, selected.wavelength_nm)
    reason = two_photon_reason(state) or why_no_sweep(state)
    if reason:
        return TwoPhotonScanPlan(replace(result, unavailable_reason=reason))
    angles = np.linspace(0.0, max_angle, points)
    lights = lights_at_focus(state, [swung_to_angle(state, selected, angle) for angle in angles])
    if not isinstance(lights[0], str) and lights[0].as_objective:
        # Past the angle an objective takes, the ideal lens is left ideal, whose spot is several times
        # larger: in the same curve it would look like an aberration.
        lights = [
            each if isinstance(each, str) or each.as_objective else LEANING_REASON
            for each in lights
        ]
    result.angles_deg = angles
    result.angle_label = scanners.sweep_angle_label(state)
    result.scan_line = scan_line(state, state.selected_field_index)
    reasons = [each for each in lights if isinstance(each, str)]
    if len(reasons) == len(lights):
        result.unavailable_reason = reasons[0]
    elif reasons:
        result.missing_reason = reasons[0]
    return TwoPhotonScanPlan(result, lights)


def finish_two_photon_scan(
    plan: TwoPhotonScanPlan, should_stop: Callable[[], bool] = go_on
) -> TwoPhotonScan:
    """Measure the spot at each angle of a plan. ``should_stop`` is asked before each plane.

    Raises
    ------
    TwoPhotonStopped
        If ``should_stop`` says so.
    """
    result = plan.result
    if result.unavailable_reason:
        return result
    count = len(plan.lights)
    widths, best = np.full((3, count), np.nan), np.full((3, count), np.nan)
    signal, peak_signal, through = (np.full(count, np.nan) for _each in range(3))
    for number, light in enumerate(plan.lights):
        if isinstance(light, str):
            continue
        light = replace(light, should_stop=should_stop)
        at_mm, peak = _brightest_point(light)
        measured = _widths_mm(light, at_mm, peak)
        if not np.isfinite(measured).all():
            result = replace(result, missing_reason=result.missing_reason or TOO_ABERRATED_REASON)
            continue
        perfect = light.without_aberrations()
        best[:, number] = 1000.0 * _widths_mm(perfect, *_brightest_point(perfect))
        widths[:, number] = 1000.0 * measured
        signal[number] = _whole_signal(light)
        peak_signal[number], through[number] = peak**2, light.power
    seen = np.flatnonzero(np.isfinite(signal))
    if not seen.size:
        return replace(result, unavailable_reason=TOO_ABERRATED_REASON)
    return replace(
        result,
        width_um=widths,
        best_width_um=best,
        signal=signal / signal[seen[0]],
        peak_signal=peak_signal / peak_signal[seen[0]],
        light_through=through,
    )


# ------------------------------------------------------------------------- in words


def size_text(size_um: float) -> str:
    """A size to three figures, in um below a millimetre, e.g. "0.847 µm" or "1.24 mm"."""
    if not math.isfinite(size_um):
        return "-"
    size, unit = (size_um, "µm") if size_um < 1000.0 else (size_um / 1000.0, "mm")
    decimals = max(0, 2 - math.floor(math.log10(size))) if size > 0.0 else 2
    return f"{size:.{min(decimals, 3)}f} {unit}"


def figure_text(size_um: float) -> str:
    """A size in um to three figures, without its unit, e.g. "0.847", "10.4" or "1240"."""
    if not math.isfinite(size_um):
        return "-"
    decimals = max(0, 2 - math.floor(math.log10(size_um))) if size_um > 0.0 else 2
    return f"{size_um:.{min(decimals, 3)}f}"


def width_rows(result: TwoPhotonSpot) -> list[tuple[str, tuple[float, float, float]]]:
    """The rows of the table of full widths at half maximum: what each is of, and its sizes in x, y
    and z (um). The third only for an objective whose NA is stated."""
    rows = [(SPOT_ROW, result.width_um), (BEST_ROW, result.best_width_um)]
    if math.isfinite(result.stated_numerical_aperture):
        name = FILLED_ROW.format(na=result.stated_numerical_aperture)
        rows.append((name, result.filled_width_um))
    return rows


def spot_text(result: TwoPhotonSpot) -> str:
    """The spot's sizes in a line, or why there are none."""
    if result.unavailable_reason:
        return result.unavailable_reason
    (_spot, sizes), *others = [
        (name, " x ".join(size_text(width) for width in widths))
        for name, widths in width_rows(result)
    ]
    beside = "; ".join(f"{name[0].lower()}{name[1:]} {each}" for name, each in others)
    return f"FWHM {sizes} in x, y and z ({beside})"


def missing_text(result: TwoPhotonScan) -> str:
    """Where in the scan there is no spot and why, or "" if there is one at every angle."""
    if not result.missing_reason:
        return ""
    without = result.angles_deg[~np.isfinite(result.signal)]
    with_spot = result.angles_deg[np.isfinite(result.signal)]
    if without.min() > with_spot.max():
        where = f"Past {with_spot.max():.3g}°"
    else:
        where = "At " + ", ".join(f"{angle:.3g}°" for angle in without)
    return f"{where}: {result.missing_reason[0].lower()}{result.missing_reason[1:]}"


def _filled_share(state: OpticalState, light: FocusedLight, stated: float) -> float:
    """How much of the objective's stated NA the beam fills, 1 if all: an even beam out to its edge, a
    Gaussian out to its 1/e^2 width.

    A scanned Gaussian is launched further out than that (``scanners.launch_window``). The rays that
    get through reach as far as they were launched, or to the radius a of the opening that cuts
    them: of a Gaussian of 1/e^2 radius w it passes 1 - exp(-2 (a / w)^2).
    """
    share = light.numerical_aperture / stated
    beam = state.selected_field
    window = scanners.launch_window(state, beam)
    if has_gaussian_profile(state, beam) and window is not None:
        reach = min(window)  # in 1/e^2 radii
        if 0.0 < light.power < 1.0:
            reach = min(reach, math.sqrt(-0.5 * math.log(1.0 - light.power)))
        share /= reach
    return min(1.0, share)


def fill_text(result: TwoPhotonSpot) -> str:
    """How full the beam makes the objective and how much of it is clipped, or "" where no NA is
    stated."""
    if result.unavailable_reason or not math.isfinite(result.filled_share):
        return ""
    lost = 1.0 - result.light_through
    is_clipped = lost > CLIPPED_WORTH_SAYING
    clipped = f"{100.0 * lost:.0f} % of the light is clipped" if is_clipped else ""
    edge = GAUSSIAN_EDGE_NOTE if result.gaussian_edge_left_out else ""
    if result.filled_share >= FILLED_SHARE:
        return f"Beam fills the objective; {clipped or 'almost no light is clipped'}{edge}"
    filled = (
        f"Beam fills {100.0 * result.filled_share:.0f} % of NA {result.stated_numerical_aperture:g}"
    )
    if is_clipped:  # something on the way cuts it: a wider beam need not help
        return f"{filled}; {clipped}{edge}"
    return f"{filled}: underfilled, so a wider beam gives a smaller spot"


def light_text(result: TwoPhotonSpot) -> str:
    """The light that makes the spot, e.g. "920 nm, NA 0.49 in air, unpolarised"; and how far the
    spot is from the image plane, where that is more than half its length."""
    text = (
        f"{result.wavelength_nm:g} nm, NA {result.numerical_aperture:.2f} in "
        f"{material_in_text(result.medium)}, {result.polarisation}"
    )
    if abs(result.focus_offset_um) > 0.5 * result.width_um[2]:
        side = "behind" if result.focus_offset_um > 0.0 else "in front of"
        text += (
            f". Brightest {size_text(abs(result.focus_offset_um))} {side} the {result.plane_name}"
        )
    return text
