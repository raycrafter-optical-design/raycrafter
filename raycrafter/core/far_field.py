"""The PSF of light that leaves the design parallel: its far field, as an angle (#596).

A beam expander, an afocal relay or a collimator makes no image, so its point spread function has
no size in micrometres. It has one as an angle: the light spreads over the directions about the
chief ray's, and a perfect lens behind the design would show that spread in its focal plane, at
focal length times angle. This is what Zemax's Huygens PSF gives with "Afocal Image Space" ticked
(in milliradians there), and it is what ``compute_psf`` gives for such light.

**How.** The wave is compared with a plane wave across the chief ray
(``PupilWave.against_plane_wave``, #114, whose perfect lens has a focal length of
``PERFECT_LENS_FOCAL_LENGTH_MM``) and summed as every PSF is: an offset in that lens's focal
plane over its focal length is the angle. The Strehl ratio is the peak over that of the same light
with no wavefront error, summed over the same points as the field sweep's
(``wavefront_results.compute_wavefront_vs_field``), so the two agree.

**A slight divergence is kept in:** the PSF and Strehl ratio are those of the light as it is.
Zemax's are too: for evaluation's ``keplerian_telescope_no_eye``, whose light leaves with 0.27
waves RMS, mostly spherical aberration and defocus, Zemax gives 0.209 and this 0.208; its grid
agrees everywhere to 0.002 of a perfect peak. The Strehl ratio *refocused* is given beside it: the
perfect lens's focal plane moved to where the RMS wavefront error is smallest (the program's
measure of a best focus, ``PupilWave.best_focus_offset_mm``), which takes the divergence out and
leaves the aberrations. A large difference says that the spacing of the design is off, not its
lenses.

Angles are in air, from the chief ray's direction. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from raycrafter.core import obstructions, wavefront
from raycrafter.core.beam_profile import airy_name, airy_note
from raycrafter.core.cut_pupil_quadrature import with_cut_quadrature
from raycrafter.core.pupil_wave import (
    PERFECT_LENS_FOCAL_LENGTH_MM,
    PupilWave,
    widest_without_aliasing_mm,
)
from raycrafter.core.rim_diffraction import rim_notes
from raycrafter.core.state import AnyField, OpticalState

if TYPE_CHECKING:
    from raycrafter.core.wavefront_results import PsfResult

FAR_FIELD_NOTE = (
    "The light leaves parallel, so this is its far field, as an angle: what a perfect lens "
    "behind the design would show"
)
TOO_FAR_FROM_PARALLEL_REASON = (
    "No diffraction image: the light leaves too far from parallel, by divergence or "
    "aberrations, for the rays to follow its wavefront. Its divergence is the better guide"
)
FOCUSED_REASON = (
    "A focal length is only for light that leaves the design parallel; this light has an image "
    "plane of its own"
)
VANES_NOTE = "Spider vanes' diffraction spikes lie beyond this picture"

# The Strehl ratio refocused is shown beside the one of the light as it is where they differ by more.
REFOCUSED_DIFFERENCE = 0.01
# Offsets across the picture at which the width at half maximum is read, each way.
WIDTH_SAMPLES = 257
# Widths along x and y nearer than this share are shown as one.
SAME_WIDTH_SHARE = 0.02
# A picture reaching less than this from its middle is labelled in µrad, a wider one in mrad.
LARGEST_IN_URAD = 1000.0
ARCSEC_PER_URAD = math.degrees(1e-6) * 3600.0
# An offset (mm) in the focal plane of the perfect lens, as an angle.
URAD_PER_MM = 1e6 / PERFECT_LENS_FOCAL_LENGTH_MM


@dataclass
class FarField:
    """The angles of a ``PsfResult`` whose light leaves the design parallel.

    ``x_urad`` and ``y_urad`` are those of the columns and rows of ``PsfResult.intensity``, from
    the chief ray's direction (x near the design's x). ``airy_radius_urad`` is 0.61 wavelength
    over the beam's radius: 1.22 wavelength over its diameter.
    """

    x_urad: np.ndarray = field(default_factory=lambda: np.empty(0))
    y_urad: np.ndarray = field(default_factory=lambda: np.empty(0))
    peak_urad: tuple[float, float] = (float("nan"), float("nan"))
    airy_radius_urad: float = float("nan")
    # The full widths at half of the peak, along x and y through it.
    fwhm_x_urad: float = float("nan")
    fwhm_y_urad: float = float("nan")
    # With the light's divergence taken out (see the module docstring); never less than ``strehl``.
    strehl_refocused: float = float("nan")
    rms_refocused_waves: float = float("nan")
    # What that took out: 1 / the distance (m) to where the light would come together, positive
    # if it converges (as a beam's own vergence).
    vergence_dioptres: float = float("nan")
    # Of the perfect lens whose focal plane the result's sizes in µm are for, if one was asked for.
    focal_length_mm: float | None = None

    def differs_refocused(self, strehl: float) -> bool:
        """True if refocusing changes the Strehl ratio by more than ``REFOCUSED_DIFFERENCE``."""
        return self.strehl_refocused - strehl > REFOCUSED_DIFFERENCE


class PictureScale(NamedTuple):
    """What a drawing of a PSF is laid out in: micrometres on the image, or an angle."""

    x: np.ndarray
    y: np.ndarray
    peak: tuple[float, float]
    airy_radius: float
    x_label: str
    y_label: str


def fill_far_field(
    state: OpticalState,
    light: AnyField,
    wave: PupilWave,
    result: PsfResult,
    focal_length_mm: float | None = None,
    pixel_um: float | None = None,
) -> PsfResult:
    """``result`` filled in for a field whose light leaves parallel
    (``wavefront.leaves_parallel``).

    Parameters
    ----------
    state, light : OpticalState, AnyField
        The bench and the field.
    wave : PupilWave
        The field's wave, as ``compute_psf`` traces it.
    result : PsfResult
        To fill in; it names the field.
    focal_length_mm : float, optional
        Of a perfect lens behind the design: the sizes in µm are then those in its focal plane.
        Without it they stay empty.
    pixel_um : float, optional
        As for ``compute_psf``; it needs the focal length, and is left aside without.
    """
    wave = _against_plane_wave(wave)
    if not wave.is_resolved:
        (wave,) = wavefront.trace_wavefronts(
            state, [light], wavefront.FINE_PUPIL_SAMPLES, vane_shares=True, exact_light=True
        )
        wave = _against_plane_wave(wave)
    (wave,) = wavefront.with_quadrature(state, [light], [wave])
    (wave,) = with_cut_quadrature(state, [light], [wave])

    far = result.far_field = FarField(focal_length_mm=focal_length_mm)
    result.rms_wavefront_waves = wave.rms_waves
    result.fraction_through = wave.fraction_through
    result.airy_note = airy_note(state)
    far.airy_radius_urad = wave.shown_airy_radius_mm * URAD_PER_MM
    if wave.is_resolved:
        result.strehl, peak_mm = wave.strehl(over_quadrature=True)
    _add_refocused(wave, far, result.strehl)
    if not wave.is_resolved:
        result.unavailable_reason = TOO_FAR_FROM_PARALLEL_REASON
        if np.isfinite(far.strehl_refocused):  # mostly divergence: worth knowing
            result.unavailable_reason += f". {refocused_note(far)}"
        return result

    half_width_mm = max(
        wavefront.PSF_HALF_WIDTH_AIRY * wave.airy_radius_mm,
        wavefront.PSF_SPOT_MARGIN * wave.spot_rms_mm,
    )
    half_width_mm = min(half_width_mm, widest_without_aliasing_mm(wave))
    offsets = np.linspace(-half_width_mm, half_width_mm, wavefront.PSF_PIXELS)
    x_mm, y_mm = peak_mm[0] + offsets, peak_mm[1] + offsets
    on_pixels = pixel_um is not None and focal_length_mm is not None
    if on_pixels:
        assert pixel_um is not None and focal_length_mm is not None
        pixel_mm = pixel_um * 1e-3 * PERFECT_LENS_FOCAL_LENGTH_MM / focal_length_mm
        x_mm = y_mm = (np.arange(wavefront.PSF_PIXELS) - wavefront.PSF_PIXELS // 2) * pixel_mm
    result.intensity = wave.intensity(x_mm, y_mm)
    if on_pixels:
        result.strehl_on_grid = float(result.intensity.max())
    far.x_urad, far.y_urad = x_mm * URAD_PER_MM, y_mm * URAD_PER_MM
    far.peak_urad = (peak_mm[0] * URAD_PER_MM, peak_mm[1] * URAD_PER_MM)
    far.fwhm_x_urad, far.fwhm_y_urad = (
        width * URAD_PER_MM for width in _full_widths_mm(wave, peak_mm, half_width_mm)
    )
    if focal_length_mm is not None:
        _add_sizes(result, far, focal_length_mm)
    result.notes = [FAR_FIELD_NOTE]
    if far.differs_refocused(result.strehl):
        result.notes.append(refocused_note(far))
    if obstructions.has_spider_vanes(state):
        result.notes.append(VANES_NOTE)
    result.notes += rim_notes(state, [light], "psf")
    return result


def _against_plane_wave(wave: PupilWave) -> PupilWave:
    """``PupilWave.against_plane_wave`` with the spot of its perfect lens (the light's divergence
    times the focal length) in place of the beam's width on the image plane: how far the picture
    reaches, and the search for its peak."""
    spot_rms_mm = wave.divergence_urad / URAD_PER_MM
    return replace(wave.against_plane_wave(), spot_rms_mm=spot_rms_mm)


def _add_refocused(wave: PupilWave, far: FarField, strehl: float) -> None:
    """The Strehl ratio, RMS wavefront error and vergence of ``far`` for the perfect lens's focal
    plane moved to the smallest RMS wavefront error.

    Moving it by t adds t N to each ray's phase (``PupilWave.focus_parabola``), and light of
    vergence V comes together t = -V f^2 from the focal plane. Where the aberrations are so large
    that the smallest RMS error is not the brightest focus, the light as it is may be better:
    ``strehl`` is then kept."""
    variance, cross, curvature = wave.focus_parabola()
    moved_mm = wave.best_focus_offset_mm()
    if not np.isfinite(moved_mm):
        return
    far.vergence_dioptres = -1000.0 * moved_mm / PERFECT_LENS_FOCAL_LENGTH_MM**2
    far.rms_refocused_waves = math.sqrt(max(variance - cross**2 / curvature, 0.0))
    refocused = _with_plane_moved(wave, moved_mm)
    if refocused.quadrature is not None:
        refocused.quadrature = _with_plane_moved(refocused.quadrature, moved_mm)
    if refocused.is_resolved:
        best = refocused.strehl(over_quadrature=True)[0]
        far.strehl_refocused = max(best, strehl) if np.isfinite(strehl) else best


def _with_plane_moved(wave: PupilWave, moved_mm: float) -> PupilWave:
    """The wave in a plane ``moved_mm`` behind the perfect lens's focal plane."""
    sine_squared = wave.cosine_l**2 + wave.cosine_m**2
    # N - 1, without the rounding of a cosine next to 1; a constant is only piston.
    along_axis = -sine_squared / (1.0 + np.sqrt(1.0 - sine_squared))
    # The spread of the rays is no longer known; the search for the peak then looks 4 Airy radii out.
    return replace(wave, phase_mm=wave.phase_mm + moved_mm * along_axis, spot_rms_mm=float("nan"))


def _full_widths_mm(
    wave: PupilWave, peak_mm: tuple[float, float], half_width_mm: float
) -> tuple[float, float]:
    """The full widths of the PSF at half of its peak, along x and y through it: out to the first
    crossing on each side. NaN where it does not fall to half within ``half_width_mm``."""
    offsets = np.linspace(-half_width_mm, half_width_mm, WIDTH_SAMPLES)
    x_mm, y_mm = (np.array([place]) for place in peak_mm)
    along_x = wave.intensity(x_mm + offsets, y_mm)[0]
    along_y = wave.intensity(x_mm, y_mm + offsets)[:, 0]
    return _full_width(offsets, along_x), _full_width(offsets, along_y)


def _full_width(offsets: np.ndarray, values: np.ndarray) -> float:
    """The width of ``values`` (its peak in the middle) between the first places either side
    where it has fallen to half, linear between samples."""
    middle = values.size // 2
    half = 0.5 * values[middle]
    width = 0.0
    for outwards in (values[middle:], values[middle::-1]):
        below = np.flatnonzero(outwards <= half)
        if not below.size:
            return float("nan")
        after = int(below[0])
        before, beyond = outwards[after - 1], outwards[after]
        width += after - 1 + (before - half) / (before - beyond)
    return float(width * (offsets[1] - offsets[0]))


def _add_sizes(result: PsfResult, far: FarField, focal_length_mm: float) -> None:
    """The sizes in µm in the focal plane of a perfect lens of the given focal length."""
    um_per_urad = focal_length_mm * 1e-3
    result.x_um, result.y_um = far.x_urad * um_per_urad, far.y_urad * um_per_urad
    result.airy_radius_um = far.airy_radius_urad * um_per_urad
    result.peak_um = (far.peak_urad[0] * um_per_urad, far.peak_urad[1] * um_per_urad)


def refocused_note(far: FarField) -> str:
    """The Strehl ratio without the light's divergence, and how far from parallel it is."""
    distance_m = 1.0 / abs(far.vergence_dioptres) if far.vergence_dioptres else math.inf
    where = (
        f"comes together {distance_m:.3g} m on"
        if far.vergence_dioptres > 0.0
        else f"spreads as if from {distance_m:.3g} m back"
    )
    return (
        f"Strehl ratio {far.strehl_refocused:.3f} if refocused: the light {where}, which a "
        "small change of spacing can take out"
    )


def angle_unit(far: FarField) -> tuple[str, float]:
    """The unit a far field is shown in, and how many µrad one of it is: µrad, or mrad for a
    picture that reaches ``LARGEST_IN_URAD`` or more from its middle."""
    reach = 0.5 * float(np.ptp(far.x_urad)) if far.x_urad.size else 5.0 * far.airy_radius_urad
    return ("mrad", 1000.0) if reach >= LARGEST_IN_URAD else ("µrad", 1.0)


def picture_scale(result: PsfResult) -> PictureScale:
    """The axes a PSF is drawn on: offsets on the image (µm), or the angle of light that leaves
    parallel (``angle_unit``)."""
    far = result.far_field
    if far is None:
        return PictureScale(
            result.x_um, result.y_um, result.peak_um, result.airy_radius_um, "x (µm)", "y (µm)"
        )
    unit, urad = angle_unit(far)
    return PictureScale(
        far.x_urad / urad,
        far.y_urad / urad,
        (far.peak_urad[0] / urad, far.peak_urad[1] / urad),
        far.airy_radius_urad / urad,
        f"x angle ({unit})",
        f"y angle ({unit})",
    )


def refocused_text(result: PsfResult) -> str:
    """The Strehl ratio refocused where it is worth showing, e.g. " (0.998 refocused)"; else ""."""
    far = result.far_field
    if far is None or not far.differs_refocused(result.strehl):
        return ""
    return f" ({far.strehl_refocused:.3f} refocused)"


def far_field_text(result: PsfResult) -> str:
    """The numbers of a far field in a line, e.g. "Strehl 0.951 (0.998 refocused)   RMS wavefront
    0.036 waves   Airy angle 77.1 µrad (15.9″)   FWHM 65.1 µrad"."""
    far = result.far_field
    assert far is not None
    unit, urad = angle_unit(far)
    name = airy_name(result.airy_note).replace("radius", "angle")
    width_x, width_y = far.fwhm_x_urad / urad, far.fwhm_y_urad / urad
    width = f"{width_x:.3g}"
    if abs(width_x - width_y) > SAME_WIDTH_SHARE * max(width_x, width_y):
        width = f"{width_x:.3g} (x), {width_y:.3g} (y)"
    return (
        f"Strehl {result.strehl:.3f}{refocused_text(result)}   "
        f"RMS wavefront {result.rms_wavefront_waves:.3f} waves   "
        f"{name} {far.airy_radius_urad / urad:.3g} {unit} "
        f"({far.airy_radius_urad * ARCSEC_PER_URAD:.3g}″)   FWHM {width} {unit}"
    )
