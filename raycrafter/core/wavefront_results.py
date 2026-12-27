"""The PSF and the RMS wavefront error against field angle, as results (#49, #47).

``compute_psf`` gives one field's point spread function, Strehl ratio and RMS wavefront error;
``compute_wavefront_vs_field`` the RMS wavefront error and Strehl ratio against field angle.
Split from ``wavefront``, which traces the rays and builds the ``PupilWave`` they are computed
from (the physics is explained in its docstring). It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import obstructions, scanners, wavefront
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.cut_pupil_quadrature import with_cut_quadrature
from raycrafter.core.cylinder_wavefront import MIN_FRESNEL_NUMBER, NOT_FOCUSED_REASON
from raycrafter.core.far_field import FOCUSED_REASON, FarField, fill_far_field
from raycrafter.core.field_sweep import checked_max_angle, why_no_sweep
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.light_guide import light_guide_reason

# ``with_quadrature`` is called as ``wavefront.with_quadrature`` so that a test that patches it
# there (``test_pupil_quadrature``) still takes effect here.
from raycrafter.core.pupil_wave import PupilWave, widest_without_aliasing_mm
from raycrafter.core.rim_diffraction import rim_notes
from raycrafter.core.state import OpticalState
from raycrafter.core.strehl_bound import (
    bound_note,
    is_known,
    reported_strehl,
    strehl_upper_bound,
)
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
    # The most the Strehl ratio can be where it is too aberrated to work out, else NaN (as
    # ``PsfResult.strehl_bound``); the shape of ``strehl``.
    strehl_bound: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))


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
    return result


def compute_wavefront_vs_field(
    state: OpticalState, max_angle_deg: float | None = None, points: int = WAVEFRONT_POINTS
) -> WavefrontVsFieldResult:
    """RMS wavefront error and Strehl ratio for field angles from 0 to the largest, at every
    wavelength of the design's fields.

    The selected field is swung through the angles (``fields.swung_to_angle``). The image
    plane stays where it is, so focus it first. With a collimated output there is nothing to
    focus: each wavefront is compared with a plane wave (see the module docstring).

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
    on_axis = [waves[row * angles.size] for row in range(len(wavelengths))]
    lit = [wave for wave in on_axis if not wave.unavailable_reason]
    has_image = any(wave.has_image for wave in lit)
    collimated = not has_image and any(wave.is_collimated for wave in lit)
    if not lit:
        return replace(
            result,
            angles_deg=np.empty(0),
            wavelengths_nm=[],
            rms_waves=np.empty((0, 0)),
            strehl=np.empty((0, 0)),
            vignetted=np.empty((0, 0), dtype=bool),
            unavailable_reason=on_axis[0].unavailable_reason,
            strehl_bound=np.empty((0, 0)),
        )
    if not has_image and not collimated:  # far from focus: the RMS is that of this plane (#218)
        result.notes.append(OUT_OF_FOCUS_NOTE)
    if collimated:
        waves = [_against_plane_wave(wave) for wave in waves]
        result.collimated = True
        result.notes.append(PLANE_WAVE_NOTE)
    too_steep = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason and not wave.is_resolved
    ]
    if too_steep:
        finer = trace_wavefronts(state, [swept[n] for n in too_steep], FINE_PUPIL_SAMPLES)
        for number, wave in zip(too_steep, finer):
            waves[number] = _against_plane_wave(wave) if collimated else wave
    # The RMS wavefront is integrated over its own points, not the grid's: a cut pupil's follow
    # the edge of the light, so that a sliver cut changes the RMS by a sliver (#298).
    waves = wavefront.with_quadrature(state, swept, waves)
    waves = with_cut_quadrature(state, swept, waves)
    unresolved = unfocused = False  # with no Strehl ratio, nor a bound on it
    for number, wave in enumerate(waves):
        if wave.unavailable_reason:
            continue
        place = np.unravel_index(number, shape)
        result.rms_waves[place] = wave.rms_waves
        result.vignetted[place] = wave.light_is_cut
        if wave.fresnel_number < MIN_FRESNEL_NUMBER:  # a cylinder's (#400)
            unfocused = True
        elif wave.is_resolved:
            result.strehl[place] = wave.strehl(over_quadrature=True)[0]
        elif collimated:  # its geometric spot is not on this plane: no bound
            unresolved = True
        else:  # too aberrated: only a bound (#551)
            result.strehl_bound[place] = strehl_upper_bound(wave)
            result.strehl[place] = reported_strehl(result.strehl_bound[place])
    # A rim's own diffraction (#581), at the angles with a Strehl ratio: at the longest
    # wavelength, which has the fewest zones (``swept`` ends with it, angle by angle).
    summed = np.flatnonzero(np.isfinite(result.strehl).any(axis=0)) - angles.size
    if summed.size:
        result.notes += rim_notes(state, [swept[number] for number in summed], "strehl")
    if unfocused:
        result.notes.append(f"No Strehl ratio where: {NOT_FOCUSED_REASON.split('. ')[0]}")
    note = bound_note(result.strehl_bound)
    if note:
        result.notes.append(note)
    if unresolved:
        result.notes.append(
            "No Strehl ratio where the aberrations are too large for the calculation (far "
            "below the diffraction limit)"
        )
    return result


def _against_plane_wave(wave: PupilWave) -> PupilWave:
    """``PupilWave.against_plane_wave`` for a wave with light; one with none is left alone."""
    return wave if wave.unavailable_reason else wave.against_plane_wave()
