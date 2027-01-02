"""The PSF and the RMS wavefront error against field angle, as results (#49, #47).

``compute_psf`` gives one field's point spread function, Strehl ratio and RMS wavefront error;
``compute_wavefront_vs_field`` the RMS wavefront error and Strehl ratio against field angle.
``judge_waves`` is the step from traced waves to those two numbers, which the map over a scan
(``scan_map``) shares.
Split from ``wavefront``, which traces the rays and builds the ``PupilWave`` they are computed
from (the physics is explained in its docstring). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import obstructions, scanners, wavefront
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.cut_pupil_quadrature import with_cut_quadrature
from raycrafter.core.cylinder_wavefront import MIN_FRESNEL_NUMBER, NOT_FOCUSED_REASON
from raycrafter.core.far_field import FOCUSED_REASON, FarField, fill_far_field
from raycrafter.core.field_names import scan_line
from raycrafter.core.field_sweep import checked_max_angle, why_no_sweep
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.focal_bow import FocalSheet, focal_sheet
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.own_focus import (
    OTHER_SIDE,
    asks_for_sheet,
    at_own_focus,
    best_common_focus_mm,
    ignores_field_curvature,
    moved_with_rays,
    own_shifts_mm,
    sharing_focus,
)

# ``with_quadrature`` is called as ``wavefront.with_quadrature`` so that a test that patches it
# there (``test_pupil_quadrature``) still takes effect here.
from raycrafter.core.pupil_wave import PupilWave, widest_without_aliasing_mm
from raycrafter.core.reference_sphere import carried
from raycrafter.core.rim_diffraction import rim_notes
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.strehl_bound import (
    bound_note,
    is_known,
    reported_strehl,
    strehl_upper_bound,
)
from raycrafter.core.thin_lens_note import thin_lens_note
from raycrafter.core.wavefront import (
    FINE_PUPIL_SAMPLES,
    OUT_OF_FOCUS_NOTE,
    OUT_OF_FOCUS_PSF_REASON,
    PLANE_WAVE_NOTE,
    PSF_HALF_WIDTH_AIRY,
    PSF_PIXELS,
    PSF_PUPIL_SAMPLES,
    PSF_SPOT_MARGIN,
    SWEEP_PUPIL_SAMPLES,
    TOO_ABERRATED_PSF_REASON,
    VANES_PSF_NOTE,
    WAVEFRONT_POINTS,
    leaves_parallel,
    trace_wavefronts,
    with_edge_rays,
)

# Fields traced together with ``FINE_PUPIL_SAMPLES`` rays across (``judge_waves``): more at once
# are hardly quicker, and take more memory.
FINE_FIELDS_AT_ONCE = 10


@dataclass
class PsfResult:
    """The point spread function of one field on the image plane.

    ``intensity`` has one row for each of ``y_um`` and one column for each of ``x_um``,
    offsets from where the chief ray lands, and is 1 at the peak a perfect wavefront would
    give. On a curved image the offsets (and ``peak_um``) are along the axes of its tangent
    plane there, those nearest x and y (#570). With nothing to give it is empty and
    ``unavailable_reason`` says why.

    Of light that leaves the design parallel it is the far field, as an angle (#596):
    ``far_field`` then holds the angles, and the sizes in µm are given only for a perfect lens of
    a focal length asked for (``compute_psf``).
    """

    field_index: int
    wavelength_nm: float
    x_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    y_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    intensity: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    # Where the aberrations are too large to work it out, 0 if ``strehl_bound`` is at most
    # ``strehl_bound.ABOUT_ZERO``, else NaN (#551).
    strehl: float = float("nan")
    # Where the aberrations are too large to work the Strehl ratio out: the most it can be
    # (``strehl_bound.strehl_upper_bound``); else NaN.
    strehl_bound: float = float("nan")
    # The brightest pixel of ``intensity`` when it was asked for on a grid of a given pixel size
    # (``compute_psf``'s ``pixel_um``), as Zemax's Huygens PSF reads its Strehl ratio; else NaN.
    strehl_on_grid: float = float("nan")
    rms_wavefront_waves: float = float("nan")
    airy_radius_um: float = float("nan")
    airy_note: str = ""  # see ``beam_profile.airy_note``
    peak_um: tuple[float, float] = (float("nan"), float("nan"))
    fraction_through: float = float("nan")  # of the light launched
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""
    far_field: FarField | None = None  # of light that leaves parallel; None if it has an image
    # At the point's own best focus, where field curvature and tilt are not counted (#646); else
    # NaN. The picture stays that of the image plane.
    strehl_refocused: float = float("nan")


@dataclass
class WavefrontVsFieldResult:
    """RMS wavefront error and Strehl ratio against field angle, for each wavelength.

    The arrays have one row per wavelength and one column per angle. With nothing to give
    they are empty and ``unavailable_reason`` says why. ``collimated`` is True where the
    output is collimated, so the wavefronts are compared with plane waves.
    """

    field_index: int
    angles_deg: np.ndarray
    wavelengths_nm: list[float]
    rms_waves: np.ndarray
    # Where the aberrations are too large to work it out: 0 where ``strehl_bound`` is at most
    # ``strehl_bound.ABOUT_ZERO``, else NaN (#551).
    strehl: np.ndarray
    vignetted: np.ndarray  # True where some of the rays are cut off
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""
    collimated: bool = False
    angle_label: str = scanners.FIELD_ANGLE_LABEL  # the angle axis (``sweep_angle_label``)
    scan_line: str = ""  # which line of a scan it follows (``field_names.scan_line``)
    # The most the Strehl ratio can be where it is too aberrated to work out, else NaN (as
    # ``PsfResult.strehl_bound``); the shape of ``strehl``.
    strehl_bound: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    # Where field curvature and tilt are not counted: the sheet the foci lie on (#646); else None
    sheet: FocalSheet | None = None
    thin_lens_note: str = ""  # also the first of the notes (``thin_lens_note``)


def compute_psf(
    state: OpticalState,
    pixel_um: float | None = None,
    focal_length_mm: float | None = None,
    with_picture: bool = True,
) -> PsfResult:
    """The PSF, Strehl ratio and RMS wavefront error of the selected field.

    With ``pixel_um`` the picture is ``PSF_PIXELS`` pixels square of that size, the middle one
    where the chief ray lands (Zemax's Huygens PSF grid), and ``strehl_on_grid`` is its brightest
    pixel. ``strehl`` stays the peak of the PSF itself. A peak narrower than the pixels falls
    between them: 0.133 against 0.172 on 2 um pixels for the 1 mm field of evaluation's
    ``cut_cone_object_point`` (#198), where Zemax's Strehl ratio is the larger.

    Light that leaves the design parallel gives its far field, as an angle
    (``PsfResult.far_field``, #596). With ``focal_length_mm`` the sizes in µm are given too:
    those in the focal plane of a perfect lens of that focal length behind the design.

    Without ``with_picture`` only the numbers are worked out, for a search that reads no more
    of many designs (#593): an image's ``x_um``, ``y_um``, ``intensity`` and notes stay empty.

    Raises
    ------
    ValueError
        If ``focal_length_mm`` is not positive, or is given for light that is not parallel.
    """
    if focal_length_mm is not None and not 0.0 < focal_length_mm < math.inf:
        raise ValueError("The focal length must be a positive number of mm")
    number = state.selected_field_index
    light = state.selected_field
    reason = light_guide_reason(state, "psf")
    if reason:
        return PsfResult(number, light.wavelength_nm, unavailable_reason=reason)
    (wave,) = trace_wavefronts(
        state, [light], PSF_PUPIL_SAMPLES, vane_shares=True, exact_light=True
    )
    if wave.unavailable_reason:
        return PsfResult(number, light.wavelength_nm, unavailable_reason=wave.unavailable_reason)
    if leaves_parallel(wave):
        result = PsfResult(number, light.wavelength_nm)
        return fill_far_field(state, light, wave, result, focal_length_mm, pixel_um)
    if focal_length_mm is not None:
        raise ValueError(FOCUSED_REASON)
    if not wave.is_resolved:
        (wave,) = trace_wavefronts(
            state, [light], FINE_PUPIL_SAMPLES, vane_shares=True, exact_light=True
        )
    # For the RMS only; the PSF is of the grid.
    wave = with_edge_rays(state, light, wave)
    (wave,) = wavefront.with_quadrature(state, [light], [wave])
    unfocused = wave.fresnel_number < MIN_FRESNEL_NUMBER  # a cylinder's (#400)
    # The sum over so few rays would be noise, not a picture. The Strehl ratio is then known
    # only to be small (#551).
    if not wave.is_resolved or unfocused:
        bound = math.nan if unfocused else strehl_upper_bound(wave)
        return PsfResult(
            number,
            light.wavelength_nm,
            strehl=reported_strehl(bound),
            strehl_bound=bound,
            rms_wavefront_waves=wave.rms_waves,
            airy_radius_um=wave.shown_airy_radius_mm * 1000.0,
            airy_note=airy_note(state),
            fraction_through=wave.fraction_through,
            notes=[bound_note(np.array([bound]))] if is_known(bound) else [],
            unavailable_reason=(
                NOT_FOCUSED_REASON
                if unfocused
                else TOO_ABERRATED_PSF_REASON
                if wave.has_image
                else OUT_OF_FOCUS_PSF_REASON
            ),
        )

    result = PsfResult(
        number,
        light.wavelength_nm,
        rms_wavefront_waves=wave.rms_waves,
        airy_radius_um=wave.shown_airy_radius_mm * 1000.0,
        airy_note=airy_note(state),
        fraction_through=wave.fraction_through,
    )
    result.strehl, peak_mm = wave.strehl()
    result.peak_um = (peak_mm[0] * 1000.0, peak_mm[1] * 1000.0)
    if ignores_field_curvature(state):
        # The focus is the one it shares with the same light at other wavelengths
        others = [state.fields[n] for n in sharing_focus(state.fields, number) if n != number]
        beside = trace_wavefronts(state, others, PSF_PUPIL_SAMPLES) if others else []
        lit = [each for each in beside if not each.unavailable_reason]
        result.strehl_refocused = float(at_own_focus([wave, *lit]).strehl[0])
    if not with_picture:
        return result
    half_width_mm = max(
        PSF_HALF_WIDTH_AIRY * wave.airy_radius_mm, PSF_SPOT_MARGIN * wave.spot_rms_mm
    )
    half_width_mm = min(half_width_mm, widest_without_aliasing_mm(wave))
    offsets = np.linspace(-half_width_mm, half_width_mm, PSF_PIXELS)
    x_mm, y_mm = peak_mm[0] + offsets, peak_mm[1] + offsets
    if pixel_um is not None:
        x_mm = y_mm = (np.arange(PSF_PIXELS) - PSF_PIXELS // 2) * pixel_um * 1e-3
    result.x_um, result.y_um = x_mm * 1000.0, y_mm * 1000.0
    result.intensity = wave.intensity(x_mm, y_mm)
    if pixel_um is not None:
        result.strehl_on_grid = float(result.intensity.max())
    if obstructions.has_spider_vanes(state):
        result.notes.append(VANES_PSF_NOTE)
    result.notes += rim_notes(state, [light], "psf")  # a rim's own diffraction (#581)
    note = thin_lens_note(state, [wave])
    if note:
        result.notes.insert(0, note)
    return result


def compute_wavefront_vs_field(
    state: OpticalState, max_angle_deg: float | None = None, points: int = WAVEFRONT_POINTS
) -> WavefrontVsFieldResult:
    """RMS wavefront error and Strehl ratio for field angles from 0 to the largest, at every
    wavelength of the design's fields.

    The selected field is swung through the angles (``fields.swung_to_angle``). The image
    plane stays where it is, so focus it first. With a collimated output there is nothing to
    focus: each wavefront is compared with a plane wave (see the module docstring). Where the
    design is judged so (``own_focus.ignores_field_curvature``), each angle is instead judged at
    its own best focus, which its wavelengths share.

    Parameters
    ----------
    state : OpticalState
        The bench.
    max_angle_deg : float, optional
        The largest angle in front of the first lens; the default is as for
        ``field_sweep.compute_footprint``.
    points : int
        Angles from 0 to the largest.

    Raises
    ------
    ValueError
        If the angle or the number of points is out of range.
    """
    max_angle = checked_max_angle(state, max_angle_deg, points)
    reason = (
        light_guide_reason(state, "wavefront_vs_field")
        or why_no_sweep(state)
        or ("" if state.focusing_elements else "No lens on the bench")
    )
    angles = np.empty(0) if reason else np.linspace(0.0, max_angle, points)
    wavelengths = [] if reason else sorted({light.wavelength_nm for light in state.fields})
    shape = (len(wavelengths), angles.size)
    result = WavefrontVsFieldResult(
        state.selected_field_index,
        angles,
        wavelengths,
        rms_waves=np.full(shape, np.nan),
        strehl=np.full(shape, np.nan),
        vignetted=np.zeros(shape, dtype=bool),
        unavailable_reason=reason,
        angle_label=scanners.sweep_angle_label(state),
        scan_line=scan_line(state, state.selected_field_index),
        strehl_bound=np.full(shape, np.nan),
    )
    if reason:
        return result
    swept = [
        replace(swung_to_angle(state, state.selected_field, angle), wavelength_nm=wavelength)
        for wavelength in wavelengths
        for angle in angles
    ]
    waves = trace_wavefronts(state, swept, SWEEP_PUPIL_SAMPLES)
    # Whether there is an image at all is judged on the axis; off it the field may curve far
    # from the plane, which is just what the curves are to show.
    on_axis = [row * angles.size for row in range(len(wavelengths))]
    together = np.arange(len(swept)).reshape(shape).T.tolist()  # an angle's wavelengths
    quality = judge_waves(state, swept, waves, on_axis, together)
    if quality.unavailable_reason:
        return replace(
            result,
            angles_deg=np.empty(0),
            wavelengths_nm=[],
            rms_waves=np.empty((0, 0)),
            strehl=np.empty((0, 0)),
            vignetted=np.empty((0, 0), dtype=bool),
            unavailable_reason=quality.unavailable_reason,
            strehl_bound=np.empty((0, 0)),
        )
    result.rms_waves = quality.rms_waves.reshape(shape)
    result.strehl = quality.strehl.reshape(shape)
    result.strehl_bound = quality.strehl_bound.reshape(shape)
    result.vignetted = quality.vignetted.reshape(shape)
    result.collimated = quality.collimated
    result.sheet = quality.sheet(state, _shifts_other_side(state, max_angle, wavelengths, quality))
    # A rim's own diffraction (#581), at the angles with a Strehl ratio: at the longest
    # wavelength, which has the fewest zones (``swept`` ends with it, angle by angle).
    summed = np.flatnonzero(np.isfinite(result.strehl).any(axis=0)) - angles.size
    result.notes += quality.notes(state, [swept[number] for number in summed], result.sheet)
    result.thin_lens_note = thin_lens_note(state, waves)
    if result.thin_lens_note:
        result.notes.insert(0, result.thin_lens_note)
    return result


@dataclass
class WaveQuality:
    """How good the light of several fields is (``judge_waves``), an entry for each.

    Attributes
    ----------
    rms_waves : numpy.ndarray
        The RMS wavefront error; NaN with no light.
    strehl, strehl_bound : numpy.ndarray
        The Strehl ratio, and the most it can be where the aberrations are too large to work it
        out; as ``WavefrontVsFieldResult``'s. Both NaN where nothing can be said.
    lit, vignetted : numpy.ndarray
        Whether any light gets through, and whether some of it is cut off.
    collimated : bool
        True where the output is collimated: the wavefronts are compared with plane waves.
    out_of_focus : bool
        True if the plane is far from any focus.
    unfocused, unresolved : bool
        True if some field has neither a Strehl ratio nor a bound on it: as a cylinder does not
        focus it, or for its aberrations.
    unavailable_reason : str
        Why none of it can be judged; "" if it can.
    shift_mm : numpy.ndarray
        How far behind the plane each field's own best focus is; empty where nobody asks (judged on
        the plane, with no mirror that scans) or there is none.
    at_own_foci : bool
        True where each was judged there, False where all were on the plane.
    """

    rms_waves: np.ndarray
    strehl: np.ndarray
    strehl_bound: np.ndarray
    lit: np.ndarray
    vignetted: np.ndarray
    collimated: bool = False
    out_of_focus: bool = False
    unfocused: bool = False
    unresolved: bool = False
    unavailable_reason: str = ""
    shift_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    at_own_foci: bool = False

    def sheet(
        self, state: OpticalState, more_shifts_mm: np.ndarray | None = None
    ) -> FocalSheet | None:
        """The sheet that the fields' own foci lie on, and those of fields that are not among them;
        None where they are not known (``shift_mm``)."""
        if not self.shift_mm.size:
            return None
        more = np.empty(0) if more_shifts_mm is None else more_shifts_mm
        shifts_mm = np.concatenate([self.shift_mm, more])
        return focal_sheet(state, shifts_mm, self.collimated, not self.at_own_foci)

    def notes(
        self, state: OpticalState, summed: Sequence[AnyField], sheet: FocalSheet | None
    ) -> list[str]:
        """What to bear in mind, in sentences. ``summed``: the fields with a Strehl ratio, whose
        rims' own diffraction it leaves out (``rim_diffraction.rim_notes``, #581); ``sheet``:
        ``sheet``'s."""
        notes = []
        if self.out_of_focus:  # far from focus: the RMS is that of this plane (#218)
            notes.append(OUT_OF_FOCUS_NOTE)
        if sheet is not None and sheet.note:
            notes.append(sheet.note)
        if self.collimated:
            notes.append(PLANE_WAVE_NOTE)
        if len(summed):
            notes += rim_notes(state, list(summed), "strehl")
        if self.unfocused:
            notes.append(f"No Strehl ratio where: {NOT_FOCUSED_REASON.split('. ')[0]}")
        note = bound_note(self.strehl_bound)
        if note:
            notes.append(note)
        if self.unresolved:
            notes.append(
                "No Strehl ratio where the aberrations are too large for the calculation (far "
                "below the diffraction limit)"
            )
        return notes


def judge_waves(
    state: OpticalState,
    lights: list[AnyField],
    waves: list[PupilWave],
    central: Sequence[int],
    together: Sequence[Sequence[int]] | None = None,
) -> WaveQuality:
    """The RMS wavefront error and Strehl ratio of each of several fields, from their traced waves:
    what the curve against angle (``compute_wavefront_vs_field``) and the map over a scan
    (``scan_map``) both show.

    Parameters
    ----------
    state : OpticalState
        The bench.
    lights : list of AnyField
        The fields.
    waves : list of PupilWave
        Each one's wave, as ``trace_wavefronts`` gives it with ``SWEEP_PUPIL_SAMPLES``. Those too
        steep for that many rays are traced again here with more.
    central : sequence of int
        The fields (their numbers in ``lights``) that decide whether there is an image at all,
        or a collimated output: those in the middle. With no light in any of them nothing is
        judged.
    together : sequence of sequences of int, optional
        The fields that share a focus where each point has its own (``own_focus``): those of one
        point at several wavelengths. By default each field is a point.
    """
    count = len(lights)
    quality = WaveQuality(
        rms_waves=np.full(count, np.nan),
        strehl=np.full(count, np.nan),
        strehl_bound=np.full(count, np.nan),
        lit=np.array([not wave.unavailable_reason for wave in waves], dtype=bool),
        vignetted=np.zeros(count, dtype=bool),
    )
    deciding = [waves[number] for number in central if quality.lit[number]]
    if not deciding:
        quality.unavailable_reason = waves[central[0]].unavailable_reason
        return quality
    has_image = any(wave.has_image for wave in deciding)
    collimated = not has_image and any(wave.is_collimated for wave in deciding)
    quality.collimated = collimated
    quality.out_of_focus = not has_image and not collimated
    if collimated:
        waves = [_against_plane_wave(wave) for wave in waves]
    # Far from any focus there is none to judge each at: the plane's numbers say so better.
    groups = together or [[number] for number in range(count)]
    if not quality.out_of_focus:
        quality.at_own_foci = ignores_field_curvature(state)
        if quality.at_own_foci:
            quality.shift_mm = np.full(count, np.nan)
            _judge_at_own_foci(state, lights, waves, groups, quality)
            return quality
        if asks_for_sheet(state):
            quality.shift_mm = own_shifts_mm(waves, groups)
    too_steep = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason and not wave.is_resolved
    ]
    rest = [number for number in range(count) if number not in set(too_steep)]
    _judge_some(state, lights, rest, [waves[number] for number in rest], quality)
    # The steep ones a few at a time, each batch's waves dropped once judged: for a whole map at
    # once they took hundreds of MB.
    for start in range(0, len(too_steep), FINE_FIELDS_AT_ONCE):
        batch = too_steep[start : start + FINE_FIELDS_AT_ONCE]
        finer = trace_wavefronts(state, [lights[n] for n in batch], FINE_PUPIL_SAMPLES)
        if collimated:
            finer = [_against_plane_wave(wave) for wave in finer]
        _judge_some(state, lights, batch, finer, quality)
        del finer  # before the next are traced
    return quality


def _shifts_other_side(
    state: OpticalState, max_angle_deg: float, wavelengths: list[float], quality: WaveQuality
) -> np.ndarray | None:
    """The own foci of a sweep's angles on the other side of the axis, at ``OTHER_SIDE`` of the
    largest: a tilted focal plane is as far off there, the other way. None where nobody asks."""
    if not quality.shift_mm.size:
        return None
    lights: list[AnyField] = [
        replace(
            swung_to_angle(state, state.selected_field, share * max_angle_deg),
            wavelength_nm=wavelength,
        )
        for share in OTHER_SIDE
        for wavelength in wavelengths
    ]
    waves = trace_wavefronts(state, lights, SWEEP_PUPIL_SAMPLES)
    if quality.collimated:
        waves = [_against_plane_wave(wave) for wave in waves]
    count = len(wavelengths)
    groups = [list(range(n, n + count)) for n in range(0, len(lights), count)]
    return own_shifts_mm(waves, groups)


def _judge_some(
    state: OpticalState,
    lights: list[AnyField],
    numbers: list[int],
    waves: list[PupilWave],
    quality: WaveQuality,
) -> None:
    """Enter in ``quality`` what the waves of some of the fields (their ``numbers`` in
    ``lights``) come to: ``judge_waves``' numbers for each."""
    waves = with_points(state, [lights[number] for number in numbers], waves)
    for number, wave in zip(numbers, waves):
        if wave.unavailable_reason:
            quality.lit[number] = False
            continue
        quality.rms_waves[number] = wave.rms_waves
        quality.vignetted[number] = wave.light_is_cut
        if wave.fresnel_number < MIN_FRESNEL_NUMBER:  # a cylinder's (#400)
            quality.unfocused = True
        elif wave.is_resolved:
            quality.strehl[number] = wave.strehl(over_quadrature=True)[0]
        elif quality.collimated:  # its geometric spot is not on this plane: no bound
            quality.unresolved = True
        else:  # too aberrated: only a bound (#551)
            quality.strehl_bound[number] = strehl_upper_bound(wave)
            quality.strehl[number] = reported_strehl(quality.strehl_bound[number])


def with_points(
    state: OpticalState, lights: list[AnyField], waves: list[PupilWave]
) -> list[PupilWave]:
    """The waves with the points that the RMS wavefront is integrated over, not the grid's: a cut
    pupil's follow the edge of the light, so that a sliver cut changes the RMS by a sliver (#298)."""
    return with_cut_quadrature(state, lights, wavefront.with_quadrature(state, lights, waves))


def _judge_at_own_foci(
    state: OpticalState,
    lights: list[AnyField],
    waves: list[PupilWave],
    together: Sequence[Sequence[int]],
    quality: WaveQuality,
) -> None:
    """``judge_waves`` with each point of the field at its own best focus (``own_focus``, #646).

    Most waves too steep for their rays are so by defocus: whether one needs more rays is judged
    at its focus."""
    groups: list[list[int]] = []
    steep: list[list[int]] = []
    for numbers in together:
        lit = [number for number in numbers if not waves[number].unavailable_reason]
        if not lit:
            continue
        shift_mm = best_common_focus_mm([waves[number] for number in lit])
        resolved = np.isfinite(shift_mm) and all(
            carried(waves[number], shift_mm).is_resolved for number in lit
        )
        (groups if resolved else steep).append(lit)
    numbers = [number for group in groups for number in group]
    pointed = with_points(
        state, [lights[n] for n in numbers], [waves[number] for number in numbers]
    )
    steep += _enter_own_foci(groups, dict(zip(numbers, pointed)), quality)
    for start in range(0, len(steep), FINE_FIELDS_AT_ONCE):  # as in ``judge_waves``
        batch = steep[start : start + FINE_FIELDS_AT_ONCE]
        numbers = [number for group in batch for number in group]
        some = [lights[number] for number in numbers]
        finer = trace_wavefronts(state, some, FINE_PUPIL_SAMPLES)
        if quality.collimated:
            finer = [_against_plane_wave(wave) for wave in finer]
        _enter_own_foci(batch, dict(zip(numbers, with_points(state, some, finer))), quality)
        del finer


def _enter_own_foci(
    groups: Sequence[Sequence[int]], waves: dict[int, PupilWave], quality: WaveQuality
) -> list[list[int]]:
    """Enter in ``quality`` what each group of waves comes to at the focus they share. Returns the
    groups that finer waves tell better (``FocusedPoint.needs_more_rays``)."""
    need_more = []
    for group in groups:
        for number in group:
            if waves[number].unavailable_reason:
                quality.lit[number] = False
        lit = [number for number in group if quality.lit[number]]
        found = at_own_focus([waves[number] for number in lit])
        if found.needs_more_rays:
            need_more.append(lit)
        for place, number in enumerate(lit):
            wave = waves[number]
            quality.rms_waves[number] = found.rms_waves[place]
            quality.shift_mm[number] = found.shift_mm
            quality.vignetted[number] = wave.light_is_cut
            if wave.fresnel_number < MIN_FRESNEL_NUMBER:  # a cylinder's (#400)
                quality.unfocused = True
            elif np.isfinite(found.strehl[place]):
                quality.strehl[number] = found.strehl[place]
            elif quality.collimated or not np.isfinite(found.shift_mm):
                quality.unresolved = True
            else:
                bound = strehl_upper_bound(moved_with_rays(wave, found.shift_mm))
                quality.strehl_bound[number] = bound
                quality.strehl[number] = reported_strehl(bound)
    return need_more


def _against_plane_wave(wave: PupilWave) -> PupilWave:
    """``PupilWave.against_plane_wave`` for a wave with light; one with none is left alone."""
    return wave if wave.unavailable_reason else wave.against_plane_wave()
