"""A light sheet's profile across a line focus: its thickness along the light (#439).

A cylindrical lens focuses a beam to a line: a light sheet. Its PSF and Strehl ratio are not
given (``cylinder_wavefront``): the other section is many waves out of focus, and what a
light-sheet user wants is the sheet's profile across its thin direction, how thin it gets (the
waist) and over what length it stays thin. This module gives that, from diffraction.

**The thin direction** is the section in which the light comes to a focus behind the last
element (``thin_direction``): its fan of rays narrows somewhere there to under
``pupil_wave.FOCUS_SHRINK`` of its width at the last element, while the other section's does not.
A design focusing in both sections, or in neither, has no line focus and is refused.

**The profile** is that at the middle of the sheet: of the fan of rays through the pupil's centre
across the thin direction (a 1D pupil). The wave is known from the rays on a plane just past the
last element (``_Fan.on_start_plane``): a ray of the fan, at point r on the image surface with
direction s, in a medium of index n, after optical path P, has the phase k (T + n s . r') at a
point r' on its way, T = P - n s . r its eikonal. P starts on the field's wavefront, as the
wavefront's phases do (``wavefront.path_at_start``: a beam at an angle starts on a plane across
the axis). The wave's amplitude there is set by the beam profile (``beam_profile.ray_weights``,
uniform or Gaussian) and by how densely the rays cross the plane. From that plane the wave is
carried to each point by the Rayleigh-Sommerfeld integral in two dimensions, whose kernel
(z / r) exp(i k n r) / sqrt(r) holds for any distance r of many wavelengths. (Summing the rays
as plane waves, Debye's integral, was tried first: it leaves out the diffraction at the edges of
the beam, and away from the waist the profile's fine ripples came out up to 0.035 of the peak
from the exact integral, on evaluation's ``cylinder_pcx``; this sum is within 0.002 there.)
The sheet's own section (along the line) is left out: across a
rectangular beam the profile is the same all along it; across a round beam the fan through the
pupil's centre is the longest, so the sheet is thinnest there.

**The numbers.** The waist and the length are found from the profile at ``SEARCH_STEPS``
planes along the light, about the geometric line focus, over a range of the depth of focus
n wavelength / NA^2 times ``RANGE_DEPTHS`` (widened until the sheet has grown past sqrt(2) of
its waist on both sides); each is then found closely from profiles of its own. The widths
given are worked out at ``Z_STEPS`` planes over ``SHOWN_LENGTHS`` times the sheet's length.
At each plane: the full width at half maximum (FWHM) and the full width at 1/e^2 of the
peak, each between the outermost crossings (``full_width``), found closely about the peak and
each crossing (``_widths``). The waist is the plane of the smallest
FWHM; the sheet's length is the length over which its FWHM stays within sqrt(2) of that (the
two Rayleigh ranges of a Gaussian beam). Checked against closed forms (an evenly lit focus:
FWHM 0.443 wavelength / NA, and its waist's focal shift towards the lens; an underfilled
Gaussian: waist w / sqrt(1 + N^2), length 2 pi w0^2 / lambda), against a hand trace of a
plano-convex cylinder with the exact integral, and against Zemax's Physical Optics Propagation
(evaluation ``cylinder_pcx``, step ``light_sheet``).

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.field_launch import transmitted
from raycrafter.core.ideal_lens_path import path_correction
from raycrafter.core.media import image_index, medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.pupil_wave import FOCUS_SHRINK
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_rays
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.wavefront import path_at_start

FAN_RAYS = 401  # traced across the thin direction; more are interpolated where needed
SEARCH_STEPS = 33  # planes along the light at which the waist and the length are looked for
Z_STEPS = 81  # planes along the light at which the widths shown are worked out
SHOWN_LENGTHS = 3.0  # the widths given span this many times the sheet's length
PROFILE_POINTS = 401  # points across the sheet in each plane
REFINED_POINTS = 17  # about the peak, and between the points either side of each width's ends
# The points across the sheet are never further apart than this many wavelength / NA. The
# intensity has no detail finer than a quarter of that (its Nyquist step); at half, a peak shows
# at 0.4 of its height or more on the nearest point, and the highest few are looked at closely.
LARGEST_POINT_STEP = 0.5
PEAKS_LOOKED_AT = 3  # the highest points (local maxima) about which the peak is looked for
# Neighbouring rays' whole phase step (tilt and all) is kept under this, so that the sum cannot
# add up a ghost of the sheet (a whole wave's step from ray to ray adds up as the middle does).
LARGEST_WHOLE_STEP = np.pi / 2
DARK_SHARE = 1e-6  # rays at the fan's ends dimmer than this share of the brightest are left out
# The points are summed this many (points x rays) at a time, to keep the arrays small.
CHUNK_SIZE = 2_000_000
# Neighbouring rays' waves may differ in phase by at most this at the window's edge (radians);
# the fan is interpolated more finely where they would differ more (``_fine_enough``).
LARGEST_PHASE_STEP = np.pi / 4
RANGE_DEPTHS = 6.0  # the first range along the light: this many depths of focus each way
LARGEST_RANGE_DEPTHS = 200.0  # the range is widened up to this before giving up
# Each plane's window across the sheet: the light's geometric half-width there, plus this many
# diffraction widths (wavelength / NA), so that the profile's tails are in it.
WINDOW_DIFFRACTION_WIDTHS = 6.0
# A line focus is looked for from the last element to this many times its distance from the
# image past the image (``thin_direction``).
FOCUS_REACH = 10.0
# Where a plane asked for is closer than this to the last element, the sum starts this far short
# of it instead (mm; ``_paths``).
START_SHORT_MM = 0.01
SQRT_2 = float(np.sqrt(2.0))
NOT_CYLINDRICAL_REASON = "Only for cylindrical lenses"
NO_LIGHT_REASON = "No light gets through"
NO_LINE_FOCUS_REASON = "No line focus: the light comes to no focus near the image"
FOCUS_IN_BOTH_REASON = "Not one line focus: the light focuses in both sections"


@dataclass
class LightSheetResult:
    """The profile of a light sheet across its thin direction, and its waist and length.

    Attributes
    ----------
    field_index : int
        The field it is of.
    wavelength_nm : float
    across : str
        "y" or "x": the thin direction (the section that focuses).
    z_mm : numpy.ndarray
        Where along the light the profile was worked out, from the image plane (mm). As in every
        analysis, the image plane is the evaluation plane when one is set.
    fwhm_um, e2_width_um : numpy.ndarray
        The sheet's full width at half maximum and at 1/e^2 of its peak there (um).
    waist_z_mm : float
        Where the sheet is thinnest, from the image plane (mm).
    waist_fwhm_um, waist_e2_width_um : float
        Its FWHM and 1/e^2 full width there (um).
    length_mm : float
        The length along the light over which the FWHM stays within sqrt(2) of the waist's (mm):
        NaN if it ran past the range worked out.
    length_start_mm, length_end_mm : float
        Where that length starts and ends, from the image plane (mm).
    image_offset_um : numpy.ndarray
        Across the sheet, from its peak on the image plane (um), for ``image_profile``.
    image_profile : numpy.ndarray
        The profile on the image plane, its peak 1.
    numerical_aperture : float
        The half-width of the light's directions across the sheet (n sin of the half-angle).
    unavailable_reason : str
        Why there is no result; "" if there is one.
    """

    field_index: int
    wavelength_nm: float
    across: str = "y"
    z_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fwhm_um: np.ndarray = field(default_factory=lambda: np.zeros(0))
    e2_width_um: np.ndarray = field(default_factory=lambda: np.zeros(0))
    waist_z_mm: float = float("nan")
    waist_fwhm_um: float = float("nan")
    waist_e2_width_um: float = float("nan")
    length_mm: float = float("nan")
    length_start_mm: float = float("nan")
    length_end_mm: float = float("nan")
    image_offset_um: np.ndarray = field(default_factory=lambda: np.zeros(0))
    image_profile: np.ndarray = field(default_factory=lambda: np.zeros(0))
    numerical_aperture: float = float("nan")
    unavailable_reason: str = ""

    def summary_text(self) -> str:
        """One line: the thin direction, the waist and the length (the report's subtitle)."""
        words = [
            f"Field {self.field_index}, thin across {self.across}",
            f"waist {self.waist_fwhm_um:.3g} µm FWHM ({self.waist_e2_width_um:.3g} µm at 1/e²)",
            f"at {self.waist_z_mm:+.3g} mm",
        ]
        if np.isfinite(self.length_mm):
            words.append(f"{self.length_mm:.3g} mm long")
        return " · ".join(words)


@dataclass
class _Fan:
    """A fan of rays across one direction, as plane waves near the focus (all in mm).

    ``across`` is the index (0: x, 1: y) of the thin direction; ``pupil`` each ray's place in the
    pupil across it (-1 to 1); ``sine`` the rays' direction cosines times n across it,
    ``other_sine`` along the sheet, ``axial`` along z; ``eikonal`` T = P - n s . r; ``centre`` the
    chief ray's point on the image plane.
    """

    across: int
    pupil: np.ndarray
    sine: np.ndarray
    axial: np.ndarray
    other_sine: np.ndarray
    eikonal: np.ndarray
    centre: np.ndarray
    heights: np.ndarray  # where each ray crosses the image plane, across the sheet
    slopes: np.ndarray  # d(height)/dz of each ray
    last_gap_mm: float  # from the last element to the image plane
    weights: np.ndarray  # how bright each ray is (``beam_profile.ray_weights``)

    def on_start_plane(self, start_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """The wave on the plane ``start_mm`` from the image plane, where the sum starts: where
        each ray crosses it, across the sheet (mm); the optical path there (mm, from the ray's
        eikonal); each ray's weight in the sum; and the index in the plane of the section.

        The weight is the wave's amplitude there times the ray's share of that plane: the light
        a ray carries crosses it at a slant, so amplitude^2 cos(angle) d(across) = brightness
        d(pupil), and amplitude x d(across) = sqrt(brightness x d(across)/d(pupil) / cos) d(pupil).
        Each ray's share of the pupil is by the trapezoid rule (a whole share for the edge rays
        widens the pupil by one ray's step: the FWHM came out 0.25% narrow with 401 rays)."""
        other = 1 - self.across
        across_mm = self.centre[self.across] + self.heights + self.slopes * start_mm
        start_z = self.centre[2] + start_mm
        path_mm = (
            self.eikonal
            + self.sine * across_mm
            + self.other_sine * self.centre[other]
            + self.axial * start_z
        )
        # The section's own index: n with the slant along the sheet taken out (a beam at an
        # angle along the line meets the section's plane at a slant).
        in_plane = np.hypot(self.sine, self.axial)
        cosine = self.axial / in_plane
        density = np.abs(np.gradient(across_mm, self.pupil))
        weight = np.sqrt(self.weights * density / cosine) * trapezoid_weights(self.pupil)
        return across_mm, path_mm, weight, float(np.median(in_plane))

    def lit(self) -> _Fan:
        """The fan without the rays at its ends that are dark (a Gaussian beam's, under
        ``DARK_SHARE`` of the brightest): they add nothing to the sum, but widen the window and
        make the rays needed many more near the lens (an underfilled beam, 10x slower)."""
        bright = np.flatnonzero(self.weights >= DARK_SHARE * self.weights.max())
        keep = slice(int(bright[0]), int(bright[-1]) + 1)
        return replace(
            self,
            pupil=self.pupil[keep],
            sine=self.sine[keep],
            axial=self.axial[keep],
            other_sine=self.other_sine[keep],
            eikonal=self.eikonal[keep],
            heights=self.heights[keep],
            slopes=self.slopes[keep],
            weights=self.weights[keep],
        )

    def finer(self, factor: int) -> _Fan:
        """The fan with ``factor`` times as many rays, interpolated between those traced (its
        waves are smooth: only the sum over them needs the finer steps)."""
        # Each traced interval split in ``factor``: the traced rays stay where they are.
        parts = np.arange(factor) / factor
        starts, steps = self.pupil[:-1], np.diff(self.pupil)
        pupil = np.append(
            (starts[:, None] + steps[:, None] * parts[None, :]).ravel(), self.pupil[-1]
        )

        def between(values: np.ndarray) -> np.ndarray:
            return np.interp(pupil, self.pupil, values)

        # Where rays were stopped (a gap between those that got through), the new rays inside
        # it are dark; the traced rays at its ends stay lit.
        traced_step = float(np.median(steps))
        interval = np.repeat(np.arange(steps.size), factor)
        in_gap = np.append(
            (steps[interval] > 1.5 * traced_step) & (np.tile(parts, steps.size) > 0), False
        )

        return replace(
            self,
            pupil=pupil,
            sine=between(self.sine),
            axial=between(self.axial),
            other_sine=between(self.other_sine),
            eikonal=between(self.eikonal),
            heights=between(self.heights),
            slopes=between(self.slopes),
            weights=np.where(in_gap, 0.0, between(self.weights)),
        )


def light_sheet_unavailable_reason(state: OpticalState) -> str:
    """Why there is no light-sheet profile; "" if there may be one (the line focus is checked
    when it is worked out)."""
    if not has_cylinders(state):
        return NOT_CYLINDRICAL_REASON
    return ""


class LightSheetStopped(Exception):
    """Raised by ``finish_light_sheet`` when its ``should_stop`` says so."""


@dataclass
class LightSheetPlan:
    """What ``finish_light_sheet`` needs: the traced fan, with no Optiland in it, so that it can
    be worked out on another thread (``prepare_light_sheet``). ``result`` carries the reason
    when there is no light sheet, and then ``fan`` is None."""

    result: LightSheetResult
    fan: _Fan | None = None
    wavelength_mm: float = float("nan")
    depth_mm: float = float("nan")  # the depth of focus, n wavelength / NA^2


def compute_light_sheet(state: OpticalState) -> LightSheetResult:
    """The light sheet of the selected field: its profile across its thin direction along the
    light, its waist and its length (see the module's docstring)."""
    return finish_light_sheet(prepare_light_sheet(state))


def prepare_light_sheet(state: OpticalState) -> LightSheetPlan:
    """The rays of the selected field's light sheet, traced (quick: the slow sums are left to
    ``finish_light_sheet``); the plan's result says why if there is no light sheet."""
    light = state.selected_field
    result = LightSheetResult(state.selected_field_index, light.wavelength_nm)
    reason = light_sheet_unavailable_reason(state)
    across = None
    if not reason:
        across, reason = thin_direction(state, light)
    fan = None
    if across is not None:
        fan = _trace_fan(state, light, across)
        if fan is None:
            reason = NO_LIGHT_REASON
    if fan is not None and across is not None:
        result.across = "xy"[across]
        result.numerical_aperture = 0.5 * float(np.ptp(fan.sine))
        if not result.numerical_aperture > 0.0:
            reason, fan = NO_LINE_FOCUS_REASON, None
    if reason or fan is None:
        result.unavailable_reason = reason
        return LightSheetPlan(result)
    wavelength_mm = light.wavelength_nm * 1e-6
    # The depth of focus is n wavelength / NA^2 (the NA has the image space's index in it).
    index = image_index(state, light.wavelength_nm)
    depth_mm = index * wavelength_mm / result.numerical_aperture**2
    return LightSheetPlan(result, fan.lit(), wavelength_mm, depth_mm)


def finish_light_sheet(
    plan: LightSheetPlan, should_stop: Callable[[], bool] | None = None
) -> LightSheetResult:
    """Work out a prepared light sheet (a second or more for a fast, aberrated focus: the GUI
    runs it on a thread of its own). ``should_stop``, asked before each profile, stops it with
    ``LightSheetStopped``."""
    result = replace(plan.result)
    if plan.fan is None:
        return result
    fan, wavelength_mm = plan.fan, plan.wavelength_mm
    wavenumber_per_mm = 2.0 * np.pi / wavelength_mm
    _fill_widths(result, fan, wavenumber_per_mm, wavelength_mm, plan.depth_mm, should_stop)
    offsets_mm, profile = _profile(fan, wavenumber_per_mm, 0.0, _window_mm(fan, 0.0, wavelength_mm))
    peak = int(np.argmax(profile))
    result.image_offset_um = (offsets_mm - offsets_mm[peak]) * 1000.0
    result.image_profile = profile / profile[peak]
    return result


def profile_at(
    state: OpticalState, z_mm: float, half_window_um: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The selected field's light-sheet profile at ``z_mm`` from the image plane: offsets across
    the sheet from the chief ray's point (um) and the intensity there, its peak 1. The window is
    ``half_window_um`` each way, or as wide as the light there with its tails.

    Raises
    ------
    ValueError
        If there is no light sheet (``compute_light_sheet``'s ``unavailable_reason`` says why).
    """
    plan = prepare_light_sheet(state)
    fan, wavelength_mm = plan.fan, plan.wavelength_mm
    if fan is None:
        raise ValueError(plan.result.unavailable_reason)
    if half_window_um is None:
        half_window_mm = _window_mm(fan, z_mm, wavelength_mm)
    else:
        half_window_mm = half_window_um / 1000.0
    offsets_mm, profile = _profile(fan, 2.0 * np.pi / wavelength_mm, z_mm, half_window_mm)
    return offsets_mm * 1000.0, profile / profile.max()


def thin_direction(state: OpticalState, light: AnyField) -> tuple[int | None, str]:
    """The section in which the light comes to a line focus behind the last element, 0 (x) or
    1 (y), and "", or None and why not: it focuses in both sections (to a point, or to two line
    foci), or in neither."""
    narrows = []
    for across in (0, 1):
        fan = _trace_fan(state, light, across, ray_count=33)
        if fan is None:
            return None, NO_LIGHT_REASON
        # From the last element (z = -last_gap_mm) to as far again past the image (where a
        # collimated section's least-squares "focus", 1e34 mm off on rounding, is kept out).
        reach_mm = max(fan.last_gap_mm, 1.0) * FOCUS_REACH
        focus_mm = float(np.clip(_geometric_focus_mm(fan), -fan.last_gap_mm, reach_mm))
        narrowest = float(np.ptp(fan.heights + fan.slopes * focus_mm))
        width_at_last = float(np.ptp(fan.heights - fan.slopes * fan.last_gap_mm))
        narrows.append(narrowest < FOCUS_SHRINK * width_at_last)
    if narrows[0] and narrows[1]:
        return None, FOCUS_IN_BOTH_REASON
    if not (narrows[0] or narrows[1]):
        return None, NO_LINE_FOCUS_REASON
    return (1 if narrows[1] else 0), ""


def _trace_fan(
    state: OpticalState, light: AnyField, across: int, ray_count: int = FAN_RAYS
) -> _Fan | None:
    """Trace a fan of rays through the pupil's centre across ``across`` (0: x, 1: y), the chief
    ray first; None if fewer than 3 of them get through."""
    optic = build_optic(state)
    line = np.linspace(-1.0, 1.0, ray_count)
    pupil_x = np.append(0.0, line if across == 0 else np.zeros(ray_count))
    pupil_y = np.append(0.0, line if across == 1 else np.zeros(ray_count))
    launched, unaimable = launch_fields_reporting(state, [light], optic, pupil_x, pupil_y)
    if unaimable:
        return None
    rays = join_rays(launched)
    # Where each ray starts, on one wavefront: a beam at an angle starts on a plane across the
    # axis, so its rays' paths there differ (``wavefront.path_at_start``). Read before the trace.
    start = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "xyz"])
    heading = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "LMN"])
    source_index = medium_index(state.medium_at_source(), light.wavelength_nm)
    at_start = source_index * path_at_start(light, start, heading)
    trace_rays(optic, rays)
    through = transmitted(rays) & np.isfinite(np.asarray(rays.opd, dtype=float))
    end = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "xyz"])
    direction = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "LMN"])
    path = at_start + np.asarray(rays.opd, dtype=float)
    # Optiland's optical path, put right for ideal lenses (WORKAROUND: ideal_lens_path). It
    # traces rays of its own, so it comes after everything above has been read.
    path = path + path_correction(state, optic, [light], [slice(0, pupil_x.size)])
    if not through[0] or through[1:].sum() < 3:
        return None
    index = image_index(state, light.wavelength_nm)
    keep = np.flatnonzero(through[1:]) + 1
    weights = ray_weights(state, light, pupil_x[keep], pupil_y[keep])
    sine = index * direction[keep, across]
    eikonal = path[keep] - index * np.einsum("ij,ij->i", direction[keep], end[keep])
    return _Fan(
        across=across,
        pupil=line[keep - 1],
        sine=sine,
        axial=index * direction[keep, 2],
        other_sine=index * direction[keep, 1 - across],
        eikonal=eikonal,
        centre=end[0].copy(),
        heights=end[keep, across] - end[0, across],
        slopes=direction[keep, across] / direction[keep, 2],
        last_gap_mm=state.image_z - state.last_back_z_ignoring_mirrors(),
        weights=weights,
    )


def _profile(
    fan: _Fan, wavenumber_per_mm: float, z_mm: float, half_window_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """The intensity across the sheet (any scale) at ``z_mm`` from the image plane, at
    ``PROFILE_POINTS`` offsets (mm) from the chief ray's point, ``half_window_mm`` each way."""
    offsets_mm = _offsets(fan, wavenumber_per_mm, half_window_mm)
    fan = _fine_enough(fan, wavenumber_per_mm, z_mm, half_window_mm)
    return offsets_mm, _intensity(fan, wavenumber_per_mm, z_mm, offsets_mm)


def _offsets(fan: _Fan, wavenumber_per_mm: float, half_window_mm: float) -> np.ndarray:
    """The points across the window (mm from the chief ray's point): ``PROFILE_POINTS``, or more
    where a wide window (a strongly aberrated focus) would put them further apart than
    ``LARGEST_POINT_STEP`` wavelength / NA."""
    numerical_aperture = 0.5 * float(np.ptp(fan.sine))
    largest_step_mm = LARGEST_POINT_STEP * 2.0 * np.pi / wavenumber_per_mm / numerical_aperture
    count = max(PROFILE_POINTS, int(np.ceil(2.0 * half_window_mm / largest_step_mm)) + 1)
    return np.linspace(-half_window_mm, half_window_mm, count)


def _intensity(fan: _Fan, wavenumber_per_mm: float, z_mm: float, offsets_mm: np.ndarray):
    """The intensity (any scale, the same as ``_profile``'s) at ``offsets_mm`` from the chief
    ray's point, ``z_mm`` from the image plane; ``fan`` already fine enough for them. Worked
    out ``CHUNK_SIZE`` (points x rays) at a time."""
    chunk = max(1, CHUNK_SIZE // fan.pupil.size)
    if offsets_mm.size > chunk:
        return np.concatenate(
            [
                _intensity(fan, wavenumber_per_mm, z_mm, offsets_mm[start : start + chunk])
                for start in range(0, offsets_mm.size, chunk)
            ]
        )
    points_mm = fan.centre[fan.across] + offsets_mm
    path_mm, distance_mm, start_distance_mm, weight = _paths(fan, z_mm, points_mm)
    # The phase is taken relative to that of the first ray, so that its size (P is the whole
    # path, hundreds of mm) does not cost precision in the cosine and sine. The kernel
    # (z / r) exp(i k path) / sqrt(r) is worked out in place, as cosine and sine: this is the
    # light sheet's slow step, and so it takes 40% less time than written plainly.
    phase = path_mm
    phase -= phase[:, :1]
    phase *= wavenumber_per_mm
    amplitude = distance_mm
    amplitude *= np.sqrt(distance_mm)
    np.divide(start_distance_mm, amplitude, out=amplitude)
    real = np.cos(phase)
    real *= amplitude
    imaginary = np.sin(phase, out=phase)
    imaginary *= amplitude
    return (real @ weight) ** 2 + (imaginary @ weight) ** 2


def _widths(
    fan: _Fan, wavenumber_per_mm: float, z_mm: float, half_window_mm: float
) -> tuple[float, float]:
    """The FWHM and the 1/e^2 width (mm) at ``z_mm``, between the outermost crossings of each
    level (as ``full_width``), found closely: the peak from ``REFINED_POINTS`` about the highest
    point, and each crossing from as many between the points either side of it. (A strongly
    aberrated focus has a wide window, so few points to the waist: 1.2% narrow at NA 0.19.)
    NaN if the light at that level reaches the window's edge."""
    fine_fan = _fine_enough(fan, wavenumber_per_mm, z_mm, half_window_mm)
    offsets_mm = _offsets(fan, wavenumber_per_mm, half_window_mm)
    profile = _intensity(fine_fan, wavenumber_per_mm, z_mm, offsets_mm)
    step_mm = offsets_mm[1] - offsets_mm[0]
    # The highest local maxima: the true peak may lie between points, under a lesser one's.
    is_maximum = np.r_[True, profile[1:] >= profile[:-1]] & np.r_[profile[:-1] >= profile[1:], True]
    maxima = np.flatnonzero(is_maximum)
    highest = maxima[np.argsort(profile[maxima])[::-1][:PEAKS_LOOKED_AT]]
    near_mm = np.concatenate(
        [offsets_mm[i] + np.linspace(-step_mm, step_mm, REFINED_POINTS) for i in highest]
    )
    near = _intensity(fine_fan, wavenumber_per_mm, z_mm, near_mm)
    # The points about the peak join the others, so that the crossings are found on all of them.
    order = np.argsort(np.concatenate([offsets_mm, near_mm]), kind="stable")
    offsets_mm = np.concatenate([offsets_mm, near_mm])[order]
    profile = np.concatenate([profile, near])[order]
    peak = float(profile.max())
    widths = []
    for level in (0.5, np.exp(-2.0)):
        threshold = level * peak
        above = np.flatnonzero(profile >= threshold)
        if above[0] == 0 or above[-1] == profile.size - 1:
            widths.append(float("nan"))
            continue
        # Each crossing lies between a point below the level and the next one in, above it.
        edges = []
        for outside, inside in ((above[0] - 1, above[0]), (above[-1] + 1, above[-1])):
            between_mm = np.linspace(offsets_mm[outside], offsets_mm[inside], REFINED_POINTS)
            values = _intensity(fine_fan, wavenumber_per_mm, z_mm, between_mm[1:-1])
            values = np.concatenate([[profile[outside]], values, [profile[inside]]])
            first_above = int(np.argmax(values >= threshold))  # from the outside: at least 1
            pair = [first_above - 1, first_above]
            edges.append(float(np.interp(threshold, values[pair], between_mm[pair])))
        widths.append(abs(edges[1] - edges[0]))
    return widths[0], widths[1]


def _paths(
    fan: _Fan, z_mm: float, points_mm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """For each point across the sheet (``points_mm``, at ``z_mm`` from the image plane) and
    each ray: the optical path through the ray's point on the start plane (mm), and the distance
    from there; the distance between the planes; and each ray's weight in the sum."""
    # The sum starts on the plane at the last element's back. Where the planes asked for come
    # that close (a focus at the lens), it starts a little short of them instead: the light
    # beyond the lens is still that of the rays, only the diffraction on the way is left out.
    start_mm = min(-fan.last_gap_mm, z_mm - START_SHORT_MM)
    across_mm, start_path_mm, weight, index = fan.on_start_plane(start_mm)
    start_distance_mm = z_mm - start_mm
    distance_mm = np.hypot(points_mm[:, None] - across_mm[None, :], start_distance_mm)
    path_mm = start_path_mm[None, :] + index * distance_mm
    return path_mm, distance_mm, start_distance_mm, weight


def _fine_enough(fan: _Fan, wavenumber_per_mm: float, z_mm: float, half_window_mm: float) -> _Fan:
    """The fan, made finer if neighbouring rays' waves would differ in phase by more than
    ``LARGEST_PHASE_STEP`` anywhere in the window at ``z_mm`` (away from the waist the window is
    wide, and the path to its edges changes fast from ray to ray)."""
    edges_mm = fan.centre[fan.across] + np.array([-half_window_mm, 0.0, half_window_mm])
    path_mm = _paths(fan, z_mm, edges_mm)[0]
    step = np.diff(path_mm, axis=1)
    # How the step changes along the fan sets the sum's accuracy: relative to the middle ray's
    # (a tilt common to all moves no light). The whole step must stay under
    # ``LARGEST_WHOLE_STEP`` too, or the sum aliases.
    changing = float(np.max(np.abs(step - np.median(step, axis=1, keepdims=True))))
    whole = float(np.max(np.abs(step)))
    factor = int(
        np.ceil(wavenumber_per_mm * max(changing / LARGEST_PHASE_STEP, whole / LARGEST_WHOLE_STEP))
    )
    return fan.finer(factor) if factor > 1 else fan


def _window_mm(fan: _Fan, z_mm: float, wavelength_mm: float) -> float:
    """Half the width across the sheet over which to work out its profile at ``z_mm`` (mm)."""
    numerical_aperture = 0.5 * float(np.ptp(fan.sine))
    geometric = float(np.max(np.abs(fan.heights + fan.slopes * z_mm)))
    diffraction = wavelength_mm / numerical_aperture
    return geometric + WINDOW_DIFFRACTION_WIDTHS * diffraction


def _fill_widths(
    result: LightSheetResult,
    fan: _Fan,
    wavenumber_per_mm: float,
    wavelength_mm: float,
    depth_mm: float,
    should_stop: Callable[[], bool] | None = None,
) -> None:
    """Work out the widths along the light, widening the range (``depth_mm``, the depth of
    focus, times ``RANGE_DEPTHS`` at first) until the sheet has grown past sqrt(2) of its waist
    on both sides (or the range is ``LARGEST_RANGE_DEPTHS``)."""
    middle_mm = _geometric_focus_mm(fan)
    depths = RANGE_DEPTHS

    def widths_at(z: float) -> tuple[float, float]:
        if should_stop is not None and should_stop():
            raise LightSheetStopped
        if z < -fan.last_gap_mm:
            # Before the last element there is no sheet: the rays there are virtual.
            return float("nan"), float("nan")
        return _widths(fan, wavenumber_per_mm, z, _window_mm(fan, z, wavelength_mm))

    while True:
        z_mm = middle_mm + np.linspace(-depths, depths, SEARCH_STEPS) * depth_mm
        fwhm_mm, e2_mm = np.array([widths_at(z) for z in z_mm]).T
        start, end, waist = _length(z_mm, fwhm_mm)
        grown_both_sides = np.isfinite(start) and np.isfinite(end)
        if grown_both_sides or depths >= LARGEST_RANGE_DEPTHS:
            break
        # Re-centre on the waist found and widen.
        middle_mm = z_mm[waist]
        depths *= 2.0
    result.z_mm = z_mm
    result.fwhm_um, result.e2_width_um = fwhm_mm * 1000.0, e2_mm * 1000.0
    # The steps along the light are a sixteenth of the range apart: the waist and the ends of
    # the length are found more closely between them, each from profiles of its own.
    step_mm = z_mm[1] - z_mm[0]
    low, high = z_mm[max(waist - 1, 0)], z_mm[min(waist + 1, z_mm.size - 1)]
    found = minimize_scalar(
        lambda z: widths_at(z)[0],
        bounds=(low, high),
        method="bounded",
        options={"xatol": 1e-4 * step_mm},
    )
    waist_fwhm_mm, waist_e2_mm = widths_at(float(found.x))
    result.waist_z_mm = float(found.x)
    result.waist_fwhm_um, result.waist_e2_width_um = waist_fwhm_mm * 1000.0, waist_e2_mm * 1000.0
    limit_mm = SQRT_2 * waist_fwhm_mm

    def crossing(near: float) -> float:
        if not np.isfinite(near):
            return float("nan")
        bracket = (near - step_mm, near + step_mm)
        try:
            return float(
                brentq(lambda z: widths_at(z)[0] - limit_mm, *bracket, xtol=1e-4 * step_mm)
            )
        except ValueError:  # no change of sign: keep the interpolated one
            return near

    result.length_start_mm, result.length_end_mm = crossing(start), crossing(end)
    result.length_mm = result.length_end_mm - result.length_start_mm
    if np.isfinite(result.length_mm):
        # The curve that is shown: SHOWN_LENGTHS times the length, about the waist.
        half_mm = 0.5 * SHOWN_LENGTHS * result.length_mm
        z_mm = result.waist_z_mm + np.linspace(-half_mm, half_mm, Z_STEPS)
        fwhm_mm, e2_mm = np.array([widths_at(z) for z in z_mm]).T
        result.z_mm = z_mm
        result.fwhm_um, result.e2_width_um = fwhm_mm * 1000.0, e2_mm * 1000.0


def _geometric_focus_mm(fan: _Fan) -> float:
    """Where, from the image plane, the fan's rays are least spread across the sheet (mm): the
    weighted least squares of height + slope z."""
    weights = fan.weights
    heights = fan.heights - np.average(fan.heights, weights=weights)
    slopes = fan.slopes - np.average(fan.slopes, weights=weights)
    spread = np.sum(weights * slopes**2)
    return float(-np.sum(weights * heights * slopes) / spread) if spread > 0 else 0.0


def trapezoid_weights(points: np.ndarray) -> np.ndarray:
    """The weights of the trapezoid rule for samples at ``points`` (in order): half of the
    intervals on either side of each."""
    steps = np.diff(points)
    weights = np.zeros(points.size)
    weights[:-1] += 0.5 * steps
    weights[1:] += 0.5 * steps
    return weights


def full_width(offsets: np.ndarray, profile: np.ndarray, level: float) -> float:
    """The width of the profile at ``level`` times its peak, between its outermost crossings of
    that level, interpolated (in the units of ``offsets``); NaN if the profile is not below it at
    both ends of the window.

    The outermost crossings, not the first from the peak: out of focus an evenly lit sheet's
    profile ripples (Fresnel's fringes), dipping below half its peak inside the light, and the
    first crossing then jumps from fringe to fringe. At the waist the two are the same unless a
    side lobe rises above the level (an evenly lit focus's are 4.7% of the peak)."""
    peak = int(np.argmax(profile))
    threshold = level * profile[peak]
    above = np.flatnonzero(profile >= threshold)
    first, last = int(above[0]), int(above[-1])
    if first == 0 or last == profile.size - 1:
        return float("nan")
    left_edge = np.interp(
        threshold, [profile[first - 1], profile[first]], [offsets[first - 1], offsets[first]]
    )
    right_edge = np.interp(
        threshold, [profile[last + 1], profile[last]], [offsets[last + 1], offsets[last]]
    )
    return float(right_edge - left_edge)


def _length(z_mm: np.ndarray, widths: np.ndarray) -> tuple[float, float, int]:
    """Where the sheet's width first grows past sqrt(2) of its waist's either side of the waist
    (interpolated; NaN where it does not within the range), and the waist's index."""
    finite = np.isfinite(widths)
    if not finite.any():
        return float("nan"), float("nan"), 0
    waist = int(np.nanargmin(widths))
    limit = SQRT_2 * widths[waist]
    wide = ~(widths <= limit)  # NaN counts as wide
    after = np.flatnonzero(wide[waist:])
    before = np.flatnonzero(wide[: waist + 1][::-1])
    end = start = float("nan")
    if after.size and np.isfinite(widths[waist + after[0]]):
        outside, inside = waist + after[0], waist + after[0] - 1
        end = float(
            np.interp(limit, [widths[inside], widths[outside]], [z_mm[inside], z_mm[outside]])
        )
    if before.size and np.isfinite(widths[waist - before[0]]):
        outside, inside = waist - before[0], waist - before[0] + 1
        start = float(
            np.interp(limit, [widths[inside], widths[outside]], [z_mm[inside], z_mm[outside]])
        )
    return start, end, waist
