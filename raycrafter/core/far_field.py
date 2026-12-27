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

**A slight divergence is kept in:** the PSF and Strehl ratio are those of the light as it is, as
Zemax's are. Over the 28 fields of 14 of evaluation's designs whose light leaves parallel and
that Zemax gave a Huygens PSF for, the Strehl ratios agree to 0.01 (0.209 and 0.208 for
``keplerian_telescope_no_eye``, which leaves with 0.27 waves RMS). Zemax's patterns are 0.7 % wider
where it was run with 128 points across the pupil and 0.1 % with 512, a perfect beam's too: its
grid of points, not a difference of definition.

**Refocused** is the best Strehl ratio that taking out some divergence can give: the perfect lens's
focal plane moved to where the peak is brightest, which leaves the aberrations. That is where the
RMS wavefront error is smallest only for small aberrations: with 0.3 waves RMS the brightest focus
can be twice as bright (``_brightest_moves``). With a cylindrical lens the light can diverge by
different amounts along x and y, and moving a cylinder changes one of them, so each has its own
focal plane. A large difference says that the spacing of the design is off, not its lenses.

Angles are in air, from the chief ray's direction, and are strictly their sines: what a lens
shows at focal length times sine. The two differ by 0.1 % at 80 mrad. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from raycrafter.core import obstructions, wavefront
from raycrafter.core.beam_profile import airy_name, airy_note, airy_scale
from raycrafter.core.cut_pupil_quadrature import with_cut_quadrature
from raycrafter.core.pupil_wave import (
    PEAK_SEARCH_AIRY_RADII,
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
# The search for the brightest focus (``_brightest_moves``), where the smallest RMS wavefront error
# leaves less than this Strehl ratio; above it the two are the same to 0.003.
SMALL_ABERRATIONS_STREHL = 0.8
# It looks this many times the RMS error left there to either side, in defocus of that RMS (strong
# spherical aberration is brightest up to 3.9 times away, W020 = 0 or -2 W040), in steps of ...
FOCUS_SEARCH_RMS = 4.0
FOCUS_STEP_WAVES_RMS = 0.07  # a quarter of a wave of defocus at the rim
FOCUS_CLOSER_LOOKS = 3
EQUAL_FOCI_SHARE = 0.01  # peaks this near the brightest count as equal to it
FOCUS_SEARCH_PIXELS = 33  # across ``PEAK_SEARCH_AIRY_RADII`` either side
# Below this Strehl ratio the light is broken into rings or lobes, and the width of the brightest
# says nothing of the whole: no width is given.
SMALLEST_STREHL_WITH_WIDTH = 0.1
# Offsets across the picture at which the width at half maximum is read, each way.
WIDTH_SAMPLES = 257
# Widths along x and y nearer than this share are shown as one.
SAME_WIDTH_SHARE = 0.02
# Light that comes together further off than 10 km is called parallel.
PARALLEL_DIOPTRES = 1e-4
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
    over the radius of the light that gets through, at its widest: 1.22 wavelength over its
    diameter. With a cylindrical lens the beam can be wider along x than along y, and the first
    dark ring is an ellipse: ``airy_half_widths_urad`` are its half widths along x and y (both
    ``airy_radius_urad`` without one, as ``DesignSummary.airy_half_widths_um``).
    """

    x_urad: np.ndarray = field(default_factory=lambda: np.empty(0))
    y_urad: np.ndarray = field(default_factory=lambda: np.empty(0))
    peak_urad: tuple[float, float] = (float("nan"), float("nan"))
    airy_radius_urad: float = float("nan")
    airy_half_widths_urad: tuple[float, float] = (float("nan"), float("nan"))
    # The full widths at half of the peak, along x and y through it; NaN below
    # ``SMALLEST_STREHL_WITH_WIDTH``.
    fwhm_x_urad: float = float("nan")
    fwhm_y_urad: float = float("nan")
    # The best that taking out some divergence can give (see the module docstring), never less
    # than ``strehl``, and the RMS wavefront error there.
    strehl_refocused: float = float("nan")
    rms_refocused_waves: float = float("nan")
    # What that took out, along x and along y (the same without a cylindrical lens): 1 / the
    # distance (m) to where the light would come together, positive if it converges (as a beam's
    # own vergence).
    vergence_x_dioptres: float = float("nan")
    vergence_y_dioptres: float = float("nan")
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
    airy_half_widths: tuple[float, float]  # of the dashed ring, along x and y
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
    ring_mm = _airy_half_widths_mm(wave)
    shown = airy_scale(wave.light_fill_factor) * URAD_PER_MM  # wider with Gaussian light
    far.airy_half_widths_urad = (ring_mm[0] * shown, ring_mm[1] * shown)
    if wave.is_resolved:
        result.strehl, peak_mm = wave.strehl(over_quadrature=True)
    _add_refocused(wave, far, result.strehl)
    if not wave.is_resolved:
        result.unavailable_reason = TOO_FAR_FROM_PARALLEL_REASON
        if np.isfinite(far.strehl_refocused):  # mostly divergence: worth knowing
            result.unavailable_reason += f". {refocused_note(far)}"
        return result

    half_width_mm = max(
        wavefront.PSF_HALF_WIDTH_AIRY * max(ring_mm),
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
    if result.strehl >= SMALLEST_STREHL_WITH_WIDTH:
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


def _airy_half_widths_mm(wave: PupilWave) -> tuple[float, float]:
    """The half widths (x, y) of the first dark ring in the perfect lens's focal plane: with a
    cylindrical lens 0.61 wavelength over half the beam's width each way, else both
    ``PupilWave.airy_radius_mm``."""
    if not wave.has_cylinder:
        return wave.airy_radius_mm, wave.airy_radius_mm
    halves = [0.5 * float(np.ptp(cosine)) for cosine in (wave.cosine_l, wave.cosine_m)]
    # As the airy radius of the wider one, whose width is measured to the very edge of the light.
    to_edge = wave.numerical_aperture / max(halves)
    x_mm, y_mm = (0.61 * wave.wavelength_mm / (half * to_edge) for half in halves)
    return x_mm, y_mm


def _add_refocused(wave: PupilWave, far: FarField, strehl: float) -> None:
    """The best Strehl ratio of ``far`` with the light's divergence changed, and what was taken
    out for it: the perfect lens's focal plane (one for each of x and y with a cylindrical lens)
    moved to the smallest RMS wavefront error, or to the brightest focus where that is another
    (``_brightest_moves``). ``strehl`` is that of the light as it is, NaN if not known; it is
    kept if it is the best.

    Light of vergence V comes together t = -V f^2 from the focal plane."""
    moves_mm, rms_left_waves = _smallest_rms_moves(wave)
    if not np.isfinite(moves_mm).all():
        return
    tried = [np.zeros(2)] if np.isfinite(strehl) else []
    strehls = [strehl] if np.isfinite(strehl) else []

    def add(moves: np.ndarray) -> None:
        refocused = _with_planes_moved(wave, moves)
        if refocused.is_resolved:
            tried.append(moves)
            strehls.append(refocused.strehl(over_quadrature=True)[0])

    add(moves_mm)
    if not strehls:
        return
    if strehls[-1] < SMALL_ABERRATIONS_STREHL:
        add(_brightest_moves(wave, moves_mm, rms_left_waves))
    best = int(np.argmax(strehls))
    far.strehl_refocused = float(strehls[best])
    far.rms_refocused_waves = _with_planes_moved(wave, tried[best]).rms_waves
    far.vergence_x_dioptres, far.vergence_y_dioptres = (
        float(0.0 - 1000.0 * moved_mm / PERFECT_LENS_FOCAL_LENGTH_MM**2) for moved_mm in tried[best]
    )


def _smallest_rms_moves(wave: PupilWave) -> tuple[np.ndarray, float]:
    """How far to move the perfect lens's focal plane for x and for y (mm) for the smallest RMS
    wavefront error, and that error (waves). Without a cylindrical lens both move as one, as
    ``PupilWave.best_focus_offset_mm``. NaNs where there is nothing to fit."""
    nodes = wave.nodes
    squares = 0.5 * np.column_stack([nodes.cosine_l**2, nodes.cosine_m**2])
    if not wave.has_cylinder:
        squares = squares.sum(axis=1, keepdims=True)
    largest = squares.max(initial=0.0)
    if largest <= 0.0:
        return np.full(2, np.nan), float("nan")
    basis = np.column_stack(
        [np.ones_like(nodes.pupil_x), nodes.pupil_x, nodes.pupil_y, squares / largest]
    )
    weight = np.sqrt(nodes.weight)
    fitted = np.linalg.lstsq(basis * weight[:, None], nodes.phase_mm * weight, rcond=None)[0]
    left = (nodes.phase_mm - basis @ fitted) / wave.wavelength_mm
    moves = np.empty(2)
    moves[:] = fitted[3:] / largest
    return moves, float(np.sqrt(np.average(left**2, weights=nodes.weight)))


def _with_planes_moved(wave: PupilWave, moves_mm: np.ndarray) -> PupilWave:
    """The wave with the perfect lens's focal plane moved back, by one distance for x and one for
    y: a plane t further on adds -t (L^2 + M^2) / 2 to a ray's phase."""
    defocus_mm = -0.5 * (moves_mm[0] * wave.cosine_l**2 + moves_mm[1] * wave.cosine_m**2)
    quadrature = wave.quadrature
    # The spread of the rays is no longer known; the search for the peak then looks 4 Airy radii out.
    return replace(
        wave,
        phase_mm=wave.phase_mm + defocus_mm,
        spot_rms_mm=float("nan"),
        quadrature=None if quadrature is None else _with_planes_moved(quadrature, moves_mm),
    )


def _brightest_moves(wave: PupilWave, moves_mm: np.ndarray, rms_waves: float) -> np.ndarray:
    """The moves of the focal plane (as ``_smallest_rms_moves``, whose result ``moves_mm`` and
    ``rms_waves`` are) that make the peak brightest. With a cylindrical lens x and y are searched
    in turn, twice."""
    ways = ((1.0, 0.0), (0.0, 1.0)) * 2 if wave.has_cylinder else ((1.0, 1.0),)
    for way in ways:
        moves_mm = _brightest_along(wave, moves_mm, np.array(way), rms_waves)
    return moves_mm


def _brightest_along(
    wave: PupilWave, moves_mm: np.ndarray, way: np.ndarray, rms_waves: float
) -> np.ndarray:
    """``moves_mm`` plus the multiple of ``way`` that makes the peak brightest, by looking every
    ``FOCUS_STEP_WAVES_RMS`` and then more closely round the best. It sums over every second ray
    of the grid each way where those still follow the phase."""
    start = _thinned(_with_planes_moved(wave, moves_mm))
    squares = 0.5 * (way[0] * start.cosine_l**2 + way[1] * start.cosine_m**2)
    error = start.without_tilt(squares) / wave.wavelength_mm
    waves_per_mm = float(np.sqrt(np.average(error**2, weights=start.amplitude)))
    if waves_per_mm <= 0.0:
        return moves_mm
    centre_x, centre_y = start.psf_centre_mm()
    half_width = PEAK_SEARCH_AIRY_RADII * wave.airy_radius_mm
    offsets = np.linspace(-half_width, half_width, FOCUS_SEARCH_PIXELS)
    wave_number = 2.0 * np.pi / wave.wavelength_mm
    along_x = np.exp(1j * wave_number * np.outer(start.cosine_l, centre_x + offsets))
    along_y = np.exp(1j * wave_number * np.outer(start.cosine_m, centre_y + offsets))
    light = start.psf_ray_weights * np.exp(1j * wave_number * start.phase_mm)

    def brightest(moved_mm: float) -> float:
        waves = light * np.exp(-1j * wave_number * moved_mm * squares)
        return float(np.abs((along_y * waves[:, None]).T @ along_x).max())

    step = FOCUS_STEP_WAVES_RMS / waves_per_mm
    steps = max(2, math.ceil(FOCUS_SEARCH_RMS * rms_waves / FOCUS_STEP_WAVES_RMS))
    places = step * np.arange(-steps, steps + 1)
    peaks = np.array([brightest(place) for place in places])
    # Strong spherical aberration has two equal foci, one either side: the one nearer the light
    # as it is, so that a dragged gap does not make the answer jump from one to the other.
    as_good = places[peaks >= (1.0 - EQUAL_FOCI_SHARE) * peaks.max()]
    best = float(as_good[np.argmin([np.linalg.norm(moves_mm + place * way) for place in as_good])])
    for _look in range(FOCUS_CLOSER_LOOKS):
        step /= 3.0
        places = best + step * np.arange(-3, 4)
        best = float(places[int(np.argmax([brightest(place) for place in places]))])
    return moves_mm + best * way


def _thinned(wave: PupilWave) -> PupilWave:
    """Every second row and column of the grid of rays, if they are close enough to follow the
    phase (``PupilWave.is_resolved``); else the wave. For searches: without the quadrature."""
    kept = (wave.row % 2 == 0) & (wave.column % 2 == 0)
    if np.count_nonzero(kept) < 3:
        return wave
    each = {
        name: values[kept]
        for name in ("phase_mm", "cosine_l", "cosine_m", "pupil_x", "pupil_y", "amplitude")
        + ("open_share", "side_share")
        if (values := getattr(wave, name)).size
    }
    thin = replace(
        wave, row=wave.row[kept] // 2, column=wave.column[kept] // 2, quadrature=None, **each
    )
    return thin if thin.is_resolved else wave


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
    """The best Strehl ratio with the light's divergence taken out, and how far from parallel it
    is."""
    along_x, along_y = far.vergence_x_dioptres, far.vergence_y_dioptres
    if along_x == along_y:
        return (
            f"Strehl ratio {far.strehl_refocused:.3f} if refocused: the light "
            f"{_where_it_meets(along_x)}, which a small change of spacing can take out"
        )
    return (
        f"Strehl ratio {far.strehl_refocused:.3f} if refocused along x and y apart: along x the "
        f"light {_where_it_meets(along_x)}, along y it {_where_it_meets(along_y)}. A cylindrical "
        "lens, moved, changes one of them"
    )


def _where_it_meets(vergence_dioptres: float) -> str:
    """Where light of a vergence comes together, or seems to come from."""
    if abs(vergence_dioptres) < PARALLEL_DIOPTRES:
        return "is parallel"
    distance_m = 1.0 / abs(vergence_dioptres)
    if vergence_dioptres > 0.0:
        return f"comes together {distance_m:.3g} m on"
    return f"spreads as if from {distance_m:.3g} m back"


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
            result.x_um,
            result.y_um,
            result.peak_um,
            (result.airy_radius_um, result.airy_radius_um),
            "x (µm)",
            "y (µm)",
        )
    unit, urad = angle_unit(far)
    return PictureScale(
        far.x_urad / urad,
        far.y_urad / urad,
        (far.peak_urad[0] / urad, far.peak_urad[1] / urad),
        (far.airy_half_widths_urad[0] / urad, far.airy_half_widths_urad[1] / urad),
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
    airy = _across_x_and_y(*(half / urad for half in far.airy_half_widths_urad))
    text = (
        f"Strehl {result.strehl:.3f}{refocused_text(result)}   "
        f"RMS wavefront {result.rms_wavefront_waves:.3f} waves   {name} {airy} {unit}"
    )
    if "(x)" not in airy:
        text += f" ({far.airy_radius_urad * ARCSEC_PER_URAD:.3g}″)"
    if math.isfinite(far.fwhm_x_urad) and math.isfinite(far.fwhm_y_urad):
        width = _across_x_and_y(far.fwhm_x_urad / urad, far.fwhm_y_urad / urad)
        text += f"   FWHM {width} {unit}"
    return text


def _across_x_and_y(along_x: float, along_y: float) -> str:
    """Two widths, or one number where they are nearly the same."""
    if abs(along_x - along_y) > SAME_WIDTH_SHARE * max(along_x, along_y):
        return f"{along_x:.3g} (x), {along_y:.3g} (y)"
    return f"{along_x:.3g}"
