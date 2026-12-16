"""The diffraction MTF of a field, from RayCrafter's own rays (#174).

The MTF comes from the wavefronts RayCrafter traces itself (``wavefront.trace_wavefronts``),
so it follows the field's offset, a pivot in front of the first lens, fold mirrors, the scan
mirror, the beam profile and whatever the lens rims and apertures cut. Each wavelength's
optical transfer function (OTF) is the autocorrelation of its pupil in the rays' direction
cosines (l, m): at spatial frequency f the pupil is laid over itself, shifted by
wavelength x f. The pupil's amplitude conserves energy (``pupil_density``, #236): the beam's
own profile over sqrt(J), J being how far the rays of its even grid spread in (l, m). It is
even in (l, m) for a system with constant J, and it is not for an ideal lens at high NA. All
phases refer to one point of the image plane, so OTFs of several wavelengths add as complex
numbers, with their lateral colour (``polychromatic.compute_polychromatic_mtf``, which shares
the code here). The MTF is the size of the OTF; the diffraction limit is the same pupil
without any phase.

This is not in ``analysis`` because it asks ``availability``, which uses ``analysis``, whether
there is an image. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

from raycrafter.core import obstructions
from raycrafter.core.availability import COLLIMATED_MTF_REASON
from raycrafter.core.cylinder_wavefront import (
    LARGEST_PHASE_CURVATURE_WAVES,
    MIN_FRESNEL_NUMBER,
    NOT_FOCUSED_REASON,
    QuadraticPart,
    largest_phase_curvature_waves,
    resolved_shift_count,
)
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.pupil_density import grid_holes
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront import (
    FOCUS_SHRINK,
    LARGEST_PHASE_STEP_WAVES,
    NO_IMAGE_REASON,
    PupilWave,
    trace_wavefronts,
)

MTF_PUPIL_SAMPLES = 129  # rays across the pupil
MTF_FREQUENCIES = 101  # from 0 to the highest cutoff
# With a cylindrical lens the pupil seen from the image may be far narrower one way than the
# other (near a telecentric section, ``cylinder_wavefront``): the resampled grid is then made finer
# along the narrow way, to at least this many samples across it (``_resampled_pupil``).
FEWEST_SAMPLES_ACROSS = 32
# The pupil is resampled this many times more finely than the step between frequencies.
PUPIL_OVERSAMPLING = 2
LIMITS_AGREE = 0.005  # the largest difference of two diffraction limits drawn as one


@dataclass
class MtfResult:
    """The MTF of one field, with the diffraction limit of the light that gets through.

    The limits are those of the same pupil with no aberrations, along the tangential (y) and
    sagittal (x) axes. With no MTF the arrays are empty and ``unavailable_reason`` says why:
    no light gets through, the output is collimated, the image plane is far from any focus,
    or the aberrations are too large for a diffraction MTF.
    """

    frequency: np.ndarray = field(default_factory=lambda: np.empty(0))  # cycles/mm
    tangential: np.ndarray = field(default_factory=lambda: np.empty(0))
    sagittal: np.ndarray = field(default_factory=lambda: np.empty(0))
    limit_tangential: np.ndarray = field(default_factory=lambda: np.empty(0))
    limit_sagittal: np.ndarray = field(default_factory=lambda: np.empty(0))
    unavailable_reason: str = ""
    wavelengths_nm: list[float] = field(default_factory=list)  # those included
    # What the curves leave out, where a cylindrical lens's wavefront is too steep (#400).
    notes: list[str] = field(default_factory=list)

    @property
    def limits_agree(self) -> bool:
        """True if the two diffraction limits differ by no more than ``LIMITS_AGREE``, so that
        one curve shows both."""
        if not self.limit_tangential.size:
            return True
        return bool(np.max(np.abs(self.limit_tangential - self.limit_sagittal)) <= LIMITS_AGREE)


def compute_mtf(state: OpticalState, field_index: int | None = None) -> MtfResult:
    """The MTF of one field (default: selected) at its own wavelength, on the current image
    plane, up to the cutoff frequency (see the module docstring).

    Raises
    ------
    IndexError
        If there is no such field.
    """
    field_index = checked_field(state, field_index)
    reason = light_guide_reason(state, "mtf")
    if reason:
        return MtfResult(unavailable_reason=reason)
    (wave,) = trace_wavefronts(
        state, [state.fields[field_index]], MTF_PUPIL_SAMPLES, vane_shares=True
    )
    if not wave.unavailable_reason and wave.is_collimated and not wave.has_image:
        return MtfResult(unavailable_reason=COLLIMATED_MTF_REASON)
    return mtf_of_waves([wave], obstructions.has_obstructions(state))


def mtf_of_waves(traced: list[PupilWave], obstructed: bool = False) -> MtfResult:
    """The MTF of the waves of one field, one for each wavelength, together: the size of the
    mean of their OTFs. A wave with no light is left out (the result lists those included);
    with none left the result says why not.

    ``obstructed`` says the design has an obstruction (#374): only then are the holes in the
    light kept out of the resampled pupil (``_resampled_pupil``)."""
    waves = [wave for wave in traced if not wave.unavailable_reason]
    if not waves:
        return MtfResult(unavailable_reason=traced[0].unavailable_reason)
    if not any(wave.focus_ratio < FOCUS_SHRINK for wave in waves):
        return MtfResult(unavailable_reason=NO_IMAGE_REASON)
    if any(wave.fresnel_number < MIN_FRESNEL_NUMBER for wave in waves):  # a cylinder's
        return MtfResult(unavailable_reason=NOT_FOCUSED_REASON)
    # A cylindrical lens: sampled frequency by frequency (#400; for every design: #440).
    on_sphere = waves[0].has_cylinder
    steep = [f"{wave.wavelength_nm:g} nm" for wave in waves if not _is_sampled(wave, on_sphere)]
    if steep:
        reason = (
            f"The aberrations at {', '.join(steep)} are too large for a diffraction MTF: "
            "see the spot diagram"
        )
        return MtfResult(unavailable_reason=reason)

    cutoffs = [
        np.ptp(cosines) / wave.wavelength_mm
        for wave in waves
        for cosines in (wave.cosine_l, wave.cosine_m)
    ]
    frequency = np.linspace(0.0, max(cutoffs), MTF_FREQUENCIES)
    common_point = waves[0].chief_point_mm
    try:
        pupils = [_resampled_pupil(wave, common_point, frequency[1], obstructed) for wave in waves]
    except QhullError:  # the light left over fills no area
        return MtfResult(unavailable_reason="Too little light")

    result = MtfResult(frequency=frequency, wavelengths_nm=[wave.wavelength_nm for wave in waves])
    # Tangential frequencies shift the pupil along m (the rows), sagittal along l.
    for name, axis in (("tangential", 0), ("sagittal", 1)):
        transfer = np.mean(
            [_transfer(pupil.phasor, pupil.power, axis, pupil.finer[axis]) for pupil in pupils],
            axis=0,
        )
        limit = np.mean(
            [
                _transfer(np.abs(pupil.phasor), pupil.power, axis, pupil.finer[axis])
                for pupil in pupils
            ],
            axis=0,
        )
        modulation = np.abs(transfer)
        if on_sphere:
            resolved = min(_resolved_frequencies(pupil, axis) for pupil in pupils)
            modulation[resolved:] = np.nan
            if resolved < MTF_FREQUENCIES:
                where = (
                    "not shown"  # only at 0, where it is 1 by definition
                    if resolved <= 1
                    else f"beyond {frequency[resolved - 1]:.3g} cycles/mm not shown"
                )
                result.notes.append(
                    f"{name.capitalize()} MTF {where}: the wavefront changes too fast across "
                    "the pupil (a line focus or astigmatism)"
                )
        setattr(result, name, modulation)
        setattr(result, f"limit_{name}", np.abs(limit))
    return result


def _is_sampled(wave: PupilWave, on_sphere: bool) -> bool:
    """True if the rays sample a wave finely enough for its MTF: its wavefront changes by
    no more than ``wavefront.LARGEST_PHASE_STEP_WAVES`` from ray to ray
    (``PupilWave.is_resolved``) or, for a pupil laid out on the reference sphere (a
    cylindrical lens, ``cylinder_wavefront``), bends little enough between them for its phase
    to be interpolated: each frequency is then checked on its own
    (``_resolved_frequencies``)."""
    if not on_sphere:
        return wave.is_resolved
    residual = QuadraticPart(wave.cosine_l, wave.cosine_m, wave.phase_mm).residual()
    curvature = largest_phase_curvature_waves(residual / wave.wavelength_mm, wave.row, wave.column)
    return curvature <= LARGEST_PHASE_CURVATURE_WAVES


def _resolved_frequencies(pupil: ResampledPupil, axis: int) -> int:
    """How many of the MTF's frequencies, from 0, lay the pupil on itself with the
    product's phase resolved by the resampled grid (``cylinder_wavefront``)."""
    shifts = np.arange(MTF_FREQUENCIES) * PUPIL_OVERSAMPLING * pupil.finer[axis]
    return resolved_shift_count(
        pupil.phase_waves, pupil.inside, shifts, axis, LARGEST_PHASE_STEP_WAVES
    )


def checked_field(state: OpticalState, field_index: int | None) -> int:
    """The field's number (the selected one for None); IndexError if there is no such field."""
    if field_index is None:
        return state.selected_field_index
    if not 0 <= field_index < len(state.fields):
        raise IndexError(f"There is no field {field_index}")
    return field_index


class ResampledPupil(NamedTuple):
    """A wave's pupil on an even grid of direction cosines (``_resampled_pupil``)."""

    phasor: np.ndarray  # rows along m, columns along l; 0 outside the pupil
    # The light through it, summed over the grid, where spider vanes are weighed into the cells
    # (#413), for the transfer at zero frequency; None: the phasor's own |phasor|^2 summed.
    power: float | None
    phase_waves: np.ndarray  # the phase the phasor has, in waves (0 outside the pupil)
    inside: np.ndarray  # True inside the pupil
    # Samples per PUPIL_OVERSAMPLING along the rows (m) and the columns (l): 1, or more where
    # the grid is made finer across a narrow pupil (``FEWEST_SAMPLES_ACROSS``).
    finer: tuple[int, int] = (1, 1)


def _resampled_pupil(
    wave: PupilWave,
    common_point: tuple[float, float],
    frequency_step: float,
    obstructed: bool = False,
) -> ResampledPupil:
    """The pupil on an even grid of direction cosines (rows along m, columns along l): a
    phasor of the wave's amplitude, and of its phase at ``common_point``, inside the pupil,
    and 0 outside. A cell that spider vanes cover in part has the share they leave open
    (``PupilWave.open_share``, #413).

    The grid's spacing is wavelength x ``frequency_step`` / PUPIL_OVERSAMPLING, so a shift of
    PUPIL_OVERSAMPLING samples is one step in frequency at this wavelength. With a cylindrical
    lens it is a whole number of times finer along a way the pupil is narrow, so that it has at
    least ``FEWEST_SAMPLES_ACROSS`` samples across (``ResampledPupil.finer``): a shift along it is
    then that many times as many samples. The MTF along the wide way sums over the narrow one,
    which a few samples would get wrong (#400).

    Vanes weighed into the cells are spread over a cell or two, so the phasor's |phasor|^2
    summed falls short of the light through them; ``power`` is that light (the whole cells'
    |amplitude|^2 times the share left open). Laid over itself shifted by more than a vane's
    width, the spread vanes overlap as the sharp ones do: a strip crossing another, its
    integral times the other's.
    """
    # A plane wave's phase at another point of the image plane differs by (offset) . direction.
    shift_x = common_point[0] - wave.chief_point_mm[0]
    shift_y = common_point[1] - wave.chief_point_mm[1]
    # The rays whose cells an obstruction covers whole go in with no light (#395): across the
    # cells at a body's edge the pupil falls from each ray's open share to nothing, so its
    # integral is the open area, not a staircase of whole cells.
    shaded = wave.shaded if wave.shaded is not None else PupilWave(wave.wavelength_nm)
    cosine_l, cosine_m, phase_mm, row, column = (
        np.concatenate([getattr(wave, name), getattr(shaded, name)])
        for name in ("cosine_l", "cosine_m", "phase_mm", "row", "column")
    )
    phase_mm = phase_mm + shift_x * cosine_l + shift_y * cosine_m
    # On the reference sphere (a cylindrical lens) the phase's quadratic part, many waves of
    # defocus or astigmatism, is put back exactly; only the rest is interpolated.
    quadratic = QuadraticPart(cosine_l, cosine_m, phase_mm, wave.has_cylinder)
    amplitude = np.concatenate([wave.cosine_amplitude, np.zeros(shaded.phase_mm.size)])
    interpolate = LinearNDInterpolator(
        np.column_stack([cosine_l, cosine_m]),
        np.column_stack([phase_mm - quadratic(cosine_l, cosine_m), amplitude, row, column]),
    )
    spacing = wave.wavelength_mm * frequency_step / PUPIL_OVERSAMPLING
    finer_l, finer_m = (
        _finer(np.ptp(cosines), spacing) if wave.has_cylinder else 1
        for cosines in (cosine_l, cosine_m)
    )
    along_l, along_m = (
        np.arange(cosines.min(), cosines.max() + 0.5 * spacing / finer, spacing / finer)
        for cosines, finer in ((cosine_l, finer_l), (cosine_m, finer_m))
    )
    grid_l, grid_m = np.meshgrid(along_l, along_m)
    values = interpolate(grid_l, grid_m)  # NaN outside the rays
    values[..., 0] += quadratic(grid_l, grid_m)
    inside = np.isfinite(values[..., 0])
    # The interpolation spans the rays' convex hull, so it would fill a hole in the light (an
    # obstruction's shadow, #374): a place whose nearest ray of the grid is in one is outside.
    # Only with an obstruction: rays lost inside the pupil for another reason (total internal
    # reflection, a cut that is not convex) are filled in, as before #374.
    holes = grid_holes(row, column) if obstructed else np.zeros((1, 1), dtype=bool)
    if holes.any():
        row = np.clip(np.rint(np.nan_to_num(values[..., 2])).astype(int), 0, holes.shape[0] - 1)
        column = np.clip(np.rint(np.nan_to_num(values[..., 3])).astype(int), 0, holes.shape[1] - 1)
        inside &= ~holes[row, column]
    phase, amplitude = np.nan_to_num(values[..., 0]), np.nan_to_num(values[..., 1])
    phasor = amplitude * np.exp(2j * np.pi * phase / wave.wavelength_mm)
    phasor = np.where(inside, phasor, 0.0)
    phase_waves = np.where(inside, phase / wave.wavelength_mm, 0.0)
    finer = (finer_m, finer_l)
    if not wave.open_share.size:
        return ResampledPupil(phasor, None, phase_waves, inside, finer)
    # The rays' light over what their weighed amplitudes squared make of it: the vanes are
    # spread over the cells, so |phasor|^2 counts a cell they cover in part by the square of
    # its share left open, where its light is the share itself.
    light = wave.amplitude**2
    shortfall = np.sum(light * wave.open_share) / np.sum(light * wave.open_share**2)
    power = float(np.sum(np.abs(phasor) ** 2) * shortfall)
    return ResampledPupil(phasor, power, phase_waves, inside, finer)


def _finer(width: float, spacing: float) -> int:
    """How many times finer than ``spacing`` a grid must be to have ``FEWEST_SAMPLES_ACROSS``
    samples across ``width`` (1 if it has them already)."""
    return max(1, math.ceil(FEWEST_SAMPLES_ACROSS * spacing / width)) if width > 0.0 else 1


def _transfer(pupil: np.ndarray, power: float | None, axis: int, finer: int = 1) -> np.ndarray:
    """The optical transfer function at each of MTF_FREQUENCIES: the pupil's autocorrelation
    along one axis, 1 at zero frequency. ``power``, if given, is the autocorrelation at zero
    shift (``ResampledPupil.power``); ``finer``, ``ResampledPupil.finer`` along the axis."""
    along = np.moveaxis(pupil, axis, 0)
    values = np.zeros(MTF_FREQUENCIES, dtype=complex)
    for step in range(MTF_FREQUENCIES):
        shift = step * PUPIL_OVERSAMPLING * finer
        if shift >= along.shape[0]:
            break  # shifted clean off itself: this wavelength's cutoff is passed
        values[step] = np.sum(along[shift:] * np.conj(along[: along.shape[0] - shift]))
    if power is not None:
        values[0] = power
    return values / values[0]
