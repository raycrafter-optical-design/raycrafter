"""Light of several wavelengths together (#89): the combined spot, the polychromatic MTF and
the focus shift against wavelength.

One field (a beam's shape, or an object point) is taken at every wavelength any field of the
design has, as in ``focal_rays``. The wavelengths are weighted **equally**: the same power
enters at each (losses in glass and coatings are not counted).

- **Spot**: every wavelength's rays on the image plane, about the centroid of them all. The
  combined RMS radius therefore includes lateral colour, the distance between the
  wavelengths' centroids.
- **MTF**: from RayCrafter's own wavefronts (``wavefront.trace_wavefronts``). Each
  wavelength's optical transfer function (OTF) is the autocorrelation of its pupil in the
  rays' direction cosines (l, m): at spatial frequency f the pupil is laid over itself,
  shifted by wavelength x f. All phases refer to one point of the image plane, so the
  complex OTFs add with their lateral colour; the polychromatic MTF is the size of their
  mean. The pupil is taken as evenly bright in (l, m), as it is for an aplanatic system.
  The diffraction limit is the same pupils without any phase.
- **Focus shift**: each wavelength's best focus (the smallest RMS spot radius of the whole
  beam, as for autofocus) from the image plane, along a curve from the shortest wavelength
  of the design to the longest.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

from raycrafter.core.analysis import (
    SPOT_RINGS,
    SpotResult,
    airy_radius,
    refit_sparse_spots,
    spot_from_rays,
)
from raycrafter.core.beam_profile import (
    airy_note,
    spot_weights,
    weighted_mean,
)
from raycrafter.core.focal_rays import real_focus_mm
from raycrafter.core.glass_path import formula_range_notes
from raycrafter.core.image_surface import (
    image_shape,
)
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields, pupil_points, trace_rays
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.wavefront import (
    FOCUS_SHRINK,
    NO_IMAGE_REASON,
    PupilWave,
    trace_wavefronts,
)

FOCAL_SHIFT_POINTS = 21  # wavelengths along the focus shift curve
MOST_FOCAL_SHIFT_POINTS = 201
MTF_PUPIL_SAMPLES = 129  # rays across the pupil
MTF_FREQUENCIES = 101  # from 0 to the highest cutoff
# The pupil is resampled this many times more finely than the step between frequencies.
PUPIL_OVERSAMPLING = 2
ONE_WAVELENGTH_NOTE = (
    "The design has one wavelength only: add a field at another to see the effects of colour"
)


@dataclass
class WavelengthSpot:
    """One wavelength's part of the combined spot."""

    wavelength_nm: float
    x_um: np.ndarray  # of the rays that reach the image plane, from the combined centroid
    y_um: np.ndarray
    rms_radius_um: float  # about this wavelength's own centroid; NaN with no light
    centroid_um: tuple[float, float]  # from the combined centroid; NaN with no light


@dataclass
class PolychromaticSpotResult:
    """The spot of one field at every wavelength of the design, together."""

    field_index: int
    wavelengths: list[WavelengthSpot] = field(default_factory=list)  # shortest first
    rms_radius_um: float = float("nan")  # of all the rays, about their common centroid
    lateral_colour_um: float = float("nan")  # the furthest apart two centroids are
    airy_radius_um: float = float("nan")  # the mean over the wavelengths
    airy_note: str = ""  # see ``beam_profile.airy_note``
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""


@dataclass
class PolychromaticMtfResult:
    """The MTF of one field for all the design's wavelengths together.

    With nothing to give, the arrays are empty and ``unavailable_reason`` says why.
    """

    field_index: int
    wavelengths_nm: list[float] = field(default_factory=list)  # those included
    frequency: np.ndarray = field(default_factory=lambda: np.empty(0))  # cycles/mm
    tangential: np.ndarray = field(default_factory=lambda: np.empty(0))
    sagittal: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The same pupils with no aberrations:
    limit_tangential: np.ndarray = field(default_factory=lambda: np.empty(0))
    limit_sagittal: np.ndarray = field(default_factory=lambda: np.empty(0))
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""


@dataclass
class FocalShiftResult:
    """Best focus against wavelength for one field, in mm from the image plane (positive
    beyond it); NaN at a wavelength with no real focus."""

    field_index: int
    wavelengths_nm: np.ndarray = field(default_factory=lambda: np.empty(0))  # the curve's
    shift_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    design_wavelengths_nm: list[float] = field(default_factory=list)  # marked on the curve
    design_shift_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""

    @property
    def spread_mm(self) -> float:
        """How far apart along the axis the design's wavelengths focus; NaN with fewer than
        two foci."""
        foci = self.design_shift_mm[np.isfinite(self.design_shift_mm)]
        return float(np.ptp(foci)) if foci.size > 1 else float("nan")


def compute_polychromatic_spot(
    state: OpticalState, field_index: int | None = None
) -> PolychromaticSpotResult:
    """The spot of one field (default: selected) at every wavelength of the design.

    Raises
    ------
    IndexError
        If there is no such field.
    """
    field_index = _checked_field(state, field_index)
    if not state.lenses:
        return PolychromaticSpotResult(field_index, unavailable_reason="No lens on the bench")

    wavelengths = _design_wavelengths(state)
    spots = _trace_spots(state, field_index, wavelengths)
    lit = [spot for spot in spots if spot.has_light]
    if not lit:
        return PolychromaticSpotResult(
            field_index, unavailable_reason="No light reaches the image plane"
        )
    all_x = np.concatenate([spot.position_x for spot in lit])
    all_y = np.concatenate([spot.position_y for spot in lit])
    all_weight = np.concatenate([spot.weight for spot in lit])
    centre = np.array([weighted_mean(all_x, all_weight), weighted_mean(all_y, all_weight)])

    result = PolychromaticSpotResult(field_index, notes=_colour_notes(state, wavelengths))
    for wavelength, spot in zip(wavelengths, spots):
        centroid = (float("nan"), float("nan"))
        if spot.has_light:
            centroid = (
                float(weighted_mean(spot.position_x, spot.weight) - centre[0]) * 1000.0,
                float(weighted_mean(spot.position_y, spot.weight) - centre[1]) * 1000.0,
            )
        else:
            result.notes.append(f"No light reaches the image plane at {wavelength:g} nm")
        result.wavelengths.append(
            WavelengthSpot(
                wavelength,
                (spot.position_x - centre[0]) * 1000.0,
                (spot.position_y - centre[1]) * 1000.0,
                spot.rms_radius * 1000.0,
                centroid,
            )
        )
    # Every wavelength carries the same power: one that loses light counts for less.
    squared = (all_x - centre[0]) ** 2 + (all_y - centre[1]) ** 2
    result.rms_radius_um = float(np.sqrt(weighted_mean(squared, all_weight))) * 1000.0
    centroids = np.array([each.centroid_um for each in result.wavelengths])
    centroids = centroids[np.isfinite(centroids).all(axis=1)]
    apart = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    result.lateral_colour_um = float(apart.max())
    airy = [radius for radius in map(airy_radius, lit) if radius is not None]
    if airy:
        result.airy_radius_um = float(np.mean(airy)) * 1000.0
        result.airy_note = airy_note(state)
    return result


def compute_focal_shift(
    state: OpticalState, field_index: int | None = None, points: int = FOCAL_SHIFT_POINTS
) -> FocalShiftResult:
    """Best focus of one field (default: selected) against wavelength.

    Parameters
    ----------
    state : OpticalState
        The bench.
    field_index : int, optional
        The field.
    points : int
        Wavelengths along the curve, evenly spaced from the design's shortest to its longest;
        the design's own wavelengths are added to them.

    Raises
    ------
    IndexError
        If there is no such field.
    ValueError
        If the number of points is out of range.
    """
    field_index = _checked_field(state, field_index)
    if not 2 <= points <= MOST_FOCAL_SHIFT_POINTS:
        raise ValueError(f"Choose from 2 to {MOST_FOCAL_SHIFT_POINTS} points, not {points}")
    if not state.lenses:
        return FocalShiftResult(field_index, unavailable_reason="No lens on the bench")

    design = _design_wavelengths(state)
    even = np.linspace(design[0], design[-1], points)
    curve = np.unique(np.concatenate([even, design]))
    spots = _trace_spots(state, field_index, [float(value) for value in curve])
    shift = np.array([real_focus_mm(state, spot) for spot in spots])
    if not np.isfinite(shift).any():
        reason = "No real focus: it is virtual, the output is collimated, or no light arrives"
        return FocalShiftResult(field_index, unavailable_reason=reason)
    return FocalShiftResult(
        field_index,
        wavelengths_nm=curve,
        shift_mm=shift,
        design_wavelengths_nm=design,
        design_shift_mm=shift[np.searchsorted(curve, design)],
        notes=_colour_notes(state, design),
    )


def compute_polychromatic_mtf(
    state: OpticalState, field_index: int | None = None
) -> PolychromaticMtfResult:
    """The MTF of one field (default: selected) for all the design's wavelengths together,
    on the current image plane (see the module docstring).

    Raises
    ------
    IndexError
        If there is no such field.
    """
    field_index = _checked_field(state, field_index)
    wavelengths = _design_wavelengths(state)
    lights = _at_wavelengths(state, field_index, wavelengths)
    traced = trace_wavefronts(state, lights, MTF_PUPIL_SAMPLES)
    waves = [wave for wave in traced if not wave.unavailable_reason]
    if not waves:
        return PolychromaticMtfResult(field_index, unavailable_reason=traced[0].unavailable_reason)
    if not any(wave.focus_ratio < FOCUS_SHRINK for wave in waves):
        return PolychromaticMtfResult(field_index, unavailable_reason=NO_IMAGE_REASON)
    steep = [f"{wave.wavelength_nm:g} nm" for wave in waves if not wave.is_resolved]
    if steep:
        reason = (
            f"The aberrations at {', '.join(steep)} are too large for a diffraction MTF: "
            "see the spot diagram"
        )
        return PolychromaticMtfResult(field_index, unavailable_reason=reason)

    cutoffs = [
        np.ptp(cosines) / wave.wavelength_mm
        for wave in waves
        for cosines in (wave.cosine_l, wave.cosine_m)
    ]
    frequency = np.linspace(0.0, max(cutoffs), MTF_FREQUENCIES)
    common_point = waves[0].chief_point_mm
    try:
        pupils = [_resampled_pupil(wave, common_point, frequency[1]) for wave in waves]
    except QhullError:  # the light left over fills no area
        return PolychromaticMtfResult(field_index, unavailable_reason="Too little light")

    notes = _colour_notes(state, wavelengths)
    notes += [
        f"No light at {wave.wavelength_nm:g} nm: left out"
        for wave in traced
        if wave.unavailable_reason
    ]
    result = PolychromaticMtfResult(
        field_index, [wave.wavelength_nm for wave in waves], frequency, notes=notes
    )
    # Tangential frequencies shift the pupil along m (the rows), sagittal along l.
    for name, axis in (("tangential", 0), ("sagittal", 1)):
        transfer = np.mean([_transfer(pupil, axis) for pupil in pupils], axis=0)
        limit = np.mean([_transfer(np.abs(pupil), axis) for pupil in pupils], axis=0)
        setattr(result, name, np.abs(transfer))
        setattr(result, f"limit_{name}", np.abs(limit))
    return result


def _resampled_pupil(
    wave: PupilWave, common_point: tuple[float, float], frequency_step: float
) -> np.ndarray:
    """The pupil on an even grid of direction cosines (rows along m, columns along l): a
    phasor of the wave's amplitude, and of its phase at ``common_point``, inside the pupil,
    and 0 outside.

    The grid's spacing is wavelength x ``frequency_step`` / PUPIL_OVERSAMPLING, so a shift of
    PUPIL_OVERSAMPLING samples is one step in frequency at this wavelength.
    """
    # A plane wave's phase at another point of the image plane differs by (offset) . direction.
    shift_x = common_point[0] - wave.chief_point_mm[0]
    shift_y = common_point[1] - wave.chief_point_mm[1]
    phase_mm = wave.phase_mm + shift_x * wave.cosine_l + shift_y * wave.cosine_m
    interpolate = LinearNDInterpolator(
        np.column_stack([wave.cosine_l, wave.cosine_m]),
        np.column_stack([phase_mm, wave.amplitude]),
    )
    spacing = wave.wavelength_mm * frequency_step / PUPIL_OVERSAMPLING
    along_l, along_m = (
        np.arange(cosines.min(), cosines.max() + 0.5 * spacing, spacing)
        for cosines in (wave.cosine_l, wave.cosine_m)
    )
    values = interpolate(*np.meshgrid(along_l, along_m))  # NaN outside the rays
    inside = np.isfinite(values[..., 0])
    phase, amplitude = np.nan_to_num(values[..., 0]), np.nan_to_num(values[..., 1])
    phasor = amplitude * np.exp(2j * np.pi * phase / wave.wavelength_mm)
    return np.where(inside, phasor, 0.0)


def _transfer(pupil: np.ndarray, axis: int) -> np.ndarray:
    """The optical transfer function at each of MTF_FREQUENCIES: the pupil's autocorrelation
    along one axis, 1 at zero frequency."""
    along = np.moveaxis(pupil, axis, 0)
    values = np.zeros(MTF_FREQUENCIES, dtype=complex)
    for step in range(MTF_FREQUENCIES):
        shift = step * PUPIL_OVERSAMPLING
        if shift >= along.shape[0]:
            break  # shifted clean off itself: this wavelength's cutoff is passed
        values[step] = np.sum(along[shift:] * np.conj(along[: along.shape[0] - shift]))
    return values / values[0]


def _checked_field(state: OpticalState, field_index: int | None) -> int:
    """The field's number (the selected one for None); IndexError if there is no such field."""
    if field_index is None:
        return state.selected_field_index
    if not 0 <= field_index < len(state.fields):
        raise IndexError(f"There is no field {field_index}")
    return field_index


def _design_wavelengths(state: OpticalState) -> list[float]:
    """Every wavelength the design's fields have, once each, shortest first."""
    return sorted({light.wavelength_nm for light in state.fields})


def _colour_notes(state: OpticalState, wavelengths: list[float]) -> list[str]:
    """What to say about the design's wavelengths."""
    notes = [ONE_WAVELENGTH_NOTE] if len(wavelengths) == 1 else []
    return notes + formula_range_notes(state, wavelengths)


def _at_wavelengths(
    state: OpticalState, field_index: int, wavelengths: list[float]
) -> list[AnyField]:
    """The field's beam or object point at each of the wavelengths."""
    light = state.fields[field_index]
    return [replace(light, wavelength_nm=wavelength) for wavelength in wavelengths]


def _trace_spots(
    state: OpticalState, field_index: int, wavelengths: list[float]
) -> list[SpotResult]:
    """The field's spot on the image plane at each wavelength, from one trace."""
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", SPOT_RINGS)
    lights = _at_wavelengths(state, field_index, wavelengths)
    rays = trace_rays(optic, join_rays(launch_fields(state, lights, optic, pupil_x, pupil_y)))
    spots = [
        spot_from_rays(
            rays,
            wavelength * 1e-3,
            slice(n * pupil_x.size, (n + 1) * pupil_x.size),
            brightness=spot_weights(state, lights[n], pupil_x, pupil_y),
            image_index=image_index(state, wavelength),
            image_shape=image_shape(state),
        )
        for n, wavelength in enumerate(wavelengths)
    ]
    return refit_sparse_spots(state, optic, lights, spots)
