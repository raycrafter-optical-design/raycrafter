"""Each scan point judged at its own best focus, not on one flat plane (#646).

A scanning microscope in thick tissue images a sheet that may be gently curved or tilted, and every
point of it can be sharp. Judged on one flat plane, as a camera's image is, that field curvature
and tilt counts as blur. Here it does not: the plane is moved for each point of the field by
itself, and what is left is the blur that no focus takes away.

**What still counts.** One distance is taken for a point, the same for x and y, so astigmatism
(two line foci at different distances) is not taken away, nor is that of a cylindrical lens.
Wavelengths that are used together share it, so the colour error along the axis counts.

**Which focus.** The RMS wavefront error is given where it is smallest, and the Strehl ratio where
it is highest. With small aberrations those are one place. With strong astigmatism the peak is
brightest nearer one of the line foci, and there the RMS error is larger. The bow and tilt of the
focal surface (``FocusedPoint.shift_mm``) are taken from the smallest RMS error, midway between
the line foci: the brightest place can jump from one line to the other between neighbouring points.

Nothing is traced again: moving the plane adds a known phase to each ray
(``reference_sphere.carried``, and ``PupilWave.refocused`` for small moves from there). Light that
leaves the design parallel is given as against a plane wave
(``PupilWave.against_plane_wave``): the plane moved is then the perfect lens's, which takes out the
light's divergence.

**Whether a design is judged so** is the user's choice (``OpticalState.ignore_field_curvature``):
a scanned sheet in a thin sample needs a flat focal plane too. Until they choose, a design in which
a mirror scans is, and any other is not (``ignores_field_curvature``). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.pupil_wave import PEAK_SEARCH_AIRY_RADII, PupilWave
from raycrafter.core.reference_sphere import carried
from raycrafter.core.scanners import has_scanners
from raycrafter.core.state import AnyField, EvaluatedState, OpticalState

# The search for the brightest focus, where the smallest RMS wavefront error leaves less than this
# Strehl ratio; above it the two are the same to 0.003.
SMALL_ABERRATIONS_STREHL = 0.8
# It looks this many times the RMS error left there to either side, in defocus of that RMS (strong
# spherical aberration is brightest up to 3.9 times away, W020 = 0 or -2 W040), in steps of ...
FOCUS_SEARCH_RMS = 4.0
FOCUS_STEP_WAVES_RMS = 0.07  # a quarter of a wave of defocus at the rim
FOCUS_CLOSER_LOOKS = 3
# With a larger RMS error left no focus is good, and the search for the best takes time and memory in
# proportion to it: the Strehl ratio is then that at the focus of the smallest RMS error.
SEARCHED_UP_TO_RMS_WAVES = 1.0
EQUAL_FOCI_SHARE = 0.01  # peaks this near the brightest count as equal to it
FOCUS_SEARCH_PIXELS = 33  # across ``PEAK_SEARCH_AIRY_RADII`` either side
FOCUS_CORRECTIONS = 2  # of the smallest RMS error's place, from the phases at it
# Places tried for the focus that is best for the worst of several waves.
COMMON_FOCUS_TRIALS = 2001
# A sweep goes to one side of the axis only: where on the other a focus is looked for too, for the
# sheet they lie on (shares of the largest angle).
OTHER_SIDE = (-1.0, -0.5)


@dataclass(frozen=True)
class FocusedPoint:
    """One point of the field at its own best focus.

    Attributes
    ----------
    strehl : numpy.ndarray
        The Strehl ratio of each wavelength at the focus where the lowest of them is highest; NaN
        for one too aberrated for it there.
    rms_waves : numpy.ndarray
        The RMS wavefront error of each (waves), at the focus where the largest is smallest.
    shift_mm : float
        How far behind the plane the waves were given at that second focus is; NaN with no light.
    needs_more_rays : bool
        True if the brightest focus is so far from that one that these rays are too few there: the
        Strehl ratio may be higher, and finer waves tell it.
    """

    strehl: np.ndarray
    rms_waves: np.ndarray
    shift_mm: float
    needs_more_rays: bool = False


IGNORE_CURVATURE = "Ignore field curvature and tilt"  # the tick box, wherever it stands
IGNORE_CURVATURE_TIP = (
    "Judge every point in its own best focus. Right for scanning thick tissue; untick it for a "
    "camera, or for a thin or flat sample"
)


def ignores_field_curvature(state: OpticalState) -> bool:
    """True if each point of this design's field is judged at its own best focus: as the user
    chose, else where a mirror scans."""
    if state.ignore_field_curvature is None:
        # A design cut off at its evaluation plane is judged as the whole of it is
        whole = state.whole_design if isinstance(state, EvaluatedState) else None
        return has_scanners(whole or state)
    return state.ignore_field_curvature


def set_ignore_field_curvature(state: OpticalState, ignore: bool | None) -> None:
    """Choose whether field curvature and tilt are left out of what counts as blur; None leaves it
    to ``ignores_field_curvature``'s rule."""
    state.ignore_field_curvature = None if ignore is None else bool(ignore)


def sharing_focus(lights: Sequence[AnyField], number: int) -> list[int]:
    """The numbers of the fields that share a focus with field ``number``, itself among them: the same
    light at other wavelengths."""
    chosen = lights[number].wavelength_nm
    return [
        other
        for other, light in enumerate(lights)
        if replace(light, wavelength_nm=chosen, colour=None) == replace(lights[number], colour=None)
    ]


def best_common_focus_mm(waves: Sequence[PupilWave]) -> float:
    """How far to move one plane (mm) so that the largest wavefront variance of the waves is
    smallest (``PupilWave.focus_parabola``). NaN if none of them has light."""
    parabolas = np.array([wave.focus_parabola() for wave in waves if _has_light(wave)])
    if not parabolas.size:
        return float("nan")
    a, b, c = parabolas.T
    own_best = np.where(c > 0.0, -b / np.where(c > 0.0, c, 1.0), 0.0)
    # The worst wave's variance is lowest between the waves' own best foci.
    low, high = float(own_best.min()), float(own_best.max())
    if not high > low:
        return low
    shifts = np.linspace(low, high, COMMON_FOCUS_TRIALS)
    variance = a[:, None] + 2.0 * b[:, None] * shifts + c[:, None] * shifts**2
    return float(shifts[np.argmin(variance.max(axis=0))])


def own_shift_mm(waves: Sequence[PupilWave]) -> float:
    """``best_common_focus_mm`` by the phases at that focus: from far away, those on the plane the
    waves were given at do not quite tell it (``reference_sphere``)."""
    shift_mm = best_common_focus_mm(waves)
    if math.isfinite(shift_mm):
        lit = [wave for wave in waves if _has_light(wave)]
        for _closer in range(FOCUS_CORRECTIONS):
            shift_mm += best_common_focus_mm([carried(wave, shift_mm) for wave in lit])
    return shift_mm


def own_shifts_mm(waves: Sequence[PupilWave], groups: Sequence[Sequence[int]]) -> np.ndarray:
    """``own_shift_mm`` of each group of waves (their numbers), for every wave in it; NaN for those
    without light."""
    shifts_mm = np.full(len(waves), np.nan)
    for group in groups:
        lit = [number for number in group if _has_light(waves[number])]
        if lit:
            shifts_mm[lit] = own_shift_mm([waves[number] for number in lit])
    return shifts_mm


def asks_for_sheet(state: OpticalState) -> bool:
    """Whether the foci of the field are looked for: where each point is judged at its own, or a
    mirror has scanned the light by the plane, whose bow is pointed out where it is large however it
    is judged (``focal_bow``)."""
    return ignores_field_curvature(state) or has_scanners(state)


def moved_with_rays(wave: PupilWave, shift_mm: float) -> PupilWave:
    """``PupilWave.refocused`` with the places the rays land at moved too, which the bound on a
    Strehl ratio is taken from (``strehl_bound.strehl_upper_bound``)."""
    cosine_n = np.sqrt(wave.image_index**2 - wave.cosine_l**2 - wave.cosine_m**2)
    slopes = np.column_stack([wave.cosine_l, wave.cosine_m]) / cosine_n[:, None]
    return replace(carried(wave, shift_mm), image_mm=wave.image_mm + shift_mm * slopes)


def at_own_focus(waves: Sequence[PupilWave]) -> FocusedPoint:
    """One point of the field at its own best focus.

    Parameters
    ----------
    waves : sequence of PupilWave
        The point's wave at each wavelength that is used together with the others; of parallel
        light, those against a plane wave. With quadrature points, as the field sweep and the
        tolerance analysis give them, the numbers agree with theirs.

    Returns
    -------
    FocusedPoint
        In the order of ``waves``.
    """
    nothing = np.full(len(waves), np.nan)
    if not all(map(_has_light, waves)):
        return FocusedPoint(nothing, nothing, float("nan"))
    shift_mm = own_shift_mm(waves)
    if not math.isfinite(shift_mm):
        return FocusedPoint(nothing, nothing, float("nan"))
    focused = [_without_spread(carried(wave, shift_mm)) for wave in waves]
    rms_waves = np.array([wave.rms_waves for wave in focused])
    strehl = _strehls(focused)
    needs_more_rays = False
    is_small = strehl.min() >= SMALL_ABERRATIONS_STREHL  # not where one is NaN
    if not is_small and rms_waves.max() <= SEARCHED_UP_TO_RMS_WAVES:
        further_mm = _brightest_shift_mm(focused, rms_waves, shift_mm)
        moved = [_moved(wave, further_mm) for wave in focused]
        needs_more_rays = not all(wave.is_resolved for wave in moved)
        brightest = _strehls(moved)
        if np.nan_to_num(brightest).min() > np.nan_to_num(strehl).min():
            strehl = brightest
    return FocusedPoint(strehl, rms_waves, shift_mm, needs_more_rays)


def brightest_place(
    peaks: Callable[[np.ndarray], np.ndarray],
    step: float,
    steps: int,
    from_start: Callable[[np.ndarray], np.ndarray] = np.abs,
) -> float:
    """Where along a line a peak is brightest: ``steps`` steps either side of 0 are looked at, then
    more closely round the best.

    Strong spherical aberration has two equal foci, one either side: the one is taken whose
    ``from_start`` is least (the nearest to the light as it is), so that a dragged gap does not
    make the answer jump from one to the other."""
    places = step * np.arange(-steps, steps + 1)
    found = peaks(places)
    as_good = places[found >= (1.0 - EQUAL_FOCI_SHARE) * found.max()]
    best = float(as_good[np.argmin(from_start(as_good))])
    for _look in range(FOCUS_CLOSER_LOOKS):
        step /= 3.0
        places = best + step * np.arange(-3, 4)
        best = float(places[int(np.argmax(peaks(places)))])
    return best


def search_steps(rms_waves: float) -> int:
    """How many steps of ``FOCUS_STEP_WAVES_RMS`` to look either side of the focus with this
    smallest RMS error."""
    return max(2, math.ceil(FOCUS_SEARCH_RMS * rms_waves / FOCUS_STEP_WAVES_RMS))


def thinned(wave: PupilWave) -> PupilWave:
    """Every second row and column of the grid of rays, if they are close enough to follow the
    phase (``PupilWave.is_resolved``); else the wave. For searches: without the quadrature."""
    kept = (wave.row % 2 == 0) & (wave.column % 2 == 0)
    if np.count_nonzero(kept) < 3:
        return wave
    each = {
        name: values[kept]
        for name in ("phase_mm", "cosine_l", "cosine_m", "pupil_x", "pupil_y", "amplitude")
        + ("open_share", "side_share", "wavelet_l", "wavelet_m", "wavelet_phase_mm")
        if (values := getattr(wave, name)).size
    }
    thin = replace(
        wave, row=wave.row[kept] // 2, column=wave.column[kept] // 2, quadrature=None, **each
    )
    return thin if thin.is_resolved else wave


def _has_light(wave: PupilWave) -> bool:
    """True if the wave has light, and enough rays for a fit."""
    return not wave.unavailable_reason and wave.phase_mm.size > 3


def _moved(wave: PupilWave, shift_mm: float) -> PupilWave:
    """``PupilWave.refocused``, ``_without_spread``."""
    return _without_spread(wave.refocused(shift_mm))


def _without_spread(wave: PupilWave) -> PupilWave:
    """The wave without the spread of its rays, which is no longer known once it is moved: the
    search for the peak then looks ``PEAK_SEARCH_AIRY_RADII`` out."""
    return replace(wave, spot_rms_mm=float("nan"))


def _strehls(waves: Sequence[PupilWave]) -> np.ndarray:
    """The Strehl ratio of each wave where it is; NaN for one too aberrated for it."""
    return np.array(
        [wave.strehl(over_quadrature=True)[0] if wave.is_resolved else np.nan for wave in waves]
    )


def _brightest_shift_mm(
    waves: Sequence[PupilWave], rms_waves: np.ndarray, moved_mm: float
) -> float:
    """How much further to move the plane (mm) for the highest peak, of the wave whose peak is
    lowest. ``rms_waves``: the waves' errors here, at the focus of the smallest; ``moved_mm``: how
    far they have been moved already."""
    throughs = [_ThroughFocus(wave) for wave in waves]
    steepest = max(through.waves_per_mm for through in throughs)
    if not steepest > 0.0:
        return 0.0

    def lowest(places: np.ndarray) -> np.ndarray:
        return np.min([through.peaks(places) for through in throughs], axis=0)

    return brightest_place(
        lowest,
        FOCUS_STEP_WAVES_RMS / steepest,
        search_steps(float(rms_waves.max())),
        lambda places: np.abs(moved_mm + places),
    )


class _ThroughFocus:
    """The peak of one wave's PSF as the plane moves, summed over every second ray each way."""

    def __init__(self, wave: PupilWave) -> None:
        thin = thinned(wave)
        wave_number = 2.0 * np.pi / wave.wavelength_mm
        per_mm = thin.refocused(1.0).summed_phase_mm - thin.summed_phase_mm
        per_mm = per_mm - per_mm.mean()  # a piston, which no peak depends on
        error = thin.without_tilt(per_mm) / wave.wavelength_mm
        self.waves_per_mm = float(np.sqrt(np.average(error**2, weights=thin.amplitude)))
        # The image walks sideways as the plane moves, by the tilt in ``per_mm``: that is left out, so
        # that the same small area holds the peak everywhere.
        self.turn_per_mm = wave_number * error * wave.wavelength_mm
        centre_x, centre_y = thin.psf_centre_mm()
        half_width = PEAK_SEARCH_AIRY_RADII * wave.airy_radius_mm
        offsets = np.linspace(-half_width, half_width, FOCUS_SEARCH_PIXELS)
        cosine_l, cosine_m = thin.psf_cosines
        along_x = np.exp(1j * wave_number * np.outer(cosine_l, centre_x + offsets))
        along_y = np.exp(1j * wave_number * np.outer(cosine_m, centre_y + offsets))
        weights = thin.psf_ray_weights
        light = weights / weights.sum() * np.exp(1j * wave_number * thin.summed_phase_mm)
        pixels = along_x[:, :, None] * along_y[:, None, :]
        self.light_at_pixels = light[:, None] * pixels.reshape(len(light), -1)

    def peaks(self, places_mm: np.ndarray) -> np.ndarray:
        """The highest value of the PSF with the plane at each of these places."""
        turned = np.exp(1j * np.outer(places_mm, self.turn_per_mm))
        return (np.abs(turned @ self.light_at_pixels) ** 2).max(axis=1)
