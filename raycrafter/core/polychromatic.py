"""Light of several wavelengths together (#89): the combined spot, the polychromatic MTF and
the focus shift against wavelength.

One field (a beam's shape, or an object point) is taken at every wavelength any field of the
design has, as in ``focal_rays``. The wavelengths are weighted **equally**: the same power
enters at each (losses in glass and coatings are not counted).

- **Spot**: every wavelength's rays on the image plane, about the centroid of them all. The
  combined RMS radius therefore includes lateral colour, the distance between the
  wavelengths' centroids.
- **MTF**: the method of ``mtf`` (RayCrafter's own wavefronts), for all the wavelengths: the
  complex OTFs add with their lateral colour, and the polychromatic MTF is the size of their
  mean. The diffraction limit is the same pupils without any phase.
- **Focus shift**: each wavelength's best focus (the smallest RMS spot radius of the whole
  beam, as for autofocus) from the image plane, along a curve from the shortest wavelength
  of the design to the longest.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import obstructions
from raycrafter.core.beam_profile import (
    airy_note,
    root_of_mean_square,
    weighted_mean,
)
from raycrafter.core.focal_rays import real_focus_mm
from raycrafter.core.glass_path import formula_range_notes
from raycrafter.core.image_surface import (
    image_shape,
)
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.media import image_index
from raycrafter.core.mtf import checked_field, mtf_of_waves, trace_mtf_waves
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    trace_rays,
)
from raycrafter.core.rim_diffraction import rim_notes
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.spots import SpotResult, refit_sparse_spots, single_airy_radius, spot_from_rays
from raycrafter.core.state import AnyField, OpticalState

FOCAL_SHIFT_POINTS = 21  # wavelengths along the focus shift curve
MOST_FOCAL_SHIFT_POINTS = 201
NO_LENS = "No lens on the bench"
ONE_WAVELENGTH_NOTE = (
    "The design has one wavelength only: add a field at another to see the effects of colour"
)


@dataclass
class WavelengthSpot:
    """One wavelength's part of the combined spot."""

    wavelength_nm: float
    # The drawn rays that reach the image plane (``SpotResult.drawn``), from the combined
    # centroid. The measuring rays, some of whose weights are negative, are not drawn.
    x_um: np.ndarray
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
    geometric: bool = False  # the geometric MTF (``mtf.MtfResult.geometric``, #551)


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
    field_index = checked_field(state, field_index)
    reason = light_guide_reason(state, "colour_spot") or (
        "" if state.focusing_elements else NO_LENS
    )
    if reason:
        return PolychromaticSpotResult(field_index, unavailable_reason=reason)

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
                (spot.drawn_position_x - centre[0]) * 1000.0,
                (spot.drawn_position_y - centre[1]) * 1000.0,
                spot.rms_radius * 1000.0,
                centroid,
            )
        )
    # Every wavelength carries the same power: one that loses light counts for less.
    squared = (all_x - centre[0]) ** 2 + (all_y - centre[1]) ** 2
    result.rms_radius_um = float(root_of_mean_square(weighted_mean(squared, all_weight))) * 1000.0
    centroids = np.array([each.centroid_um for each in result.wavelengths])
    centroids = centroids[np.isfinite(centroids).all(axis=1)]
    apart = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    result.lateral_colour_um = float(apart.max())
    airy = [radius for spot in lit if (radius := single_airy_radius(state, spot)) is not None]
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
    field_index = checked_field(state, field_index)
    if not 2 <= points <= MOST_FOCAL_SHIFT_POINTS:
        raise ValueError(f"Choose from 2 to {MOST_FOCAL_SHIFT_POINTS} points, not {points}")
    reason = light_guide_reason(state, "focal_shift") or (
        "" if state.focusing_elements else NO_LENS
    )
    if reason:
        return FocalShiftResult(field_index, unavailable_reason=reason)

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
    state: OpticalState, field_index: int | None = None, geometric: bool = False
) -> PolychromaticMtfResult:
    """The MTF of one field (default: selected) for all the design's wavelengths together,
    on the current image plane (see the module docstring; the method is that of ``mtf``).
    With ``geometric``, or where the aberrations are too large for a diffraction MTF, the
    geometric MTF (``geometric_mtf``, #551).

    Raises
    ------
    IndexError
        If there is no such field.
    """
    field_index = checked_field(state, field_index)
    reason = light_guide_reason(state, "colour_mtf")
    if reason:
        return PolychromaticMtfResult(field_index, unavailable_reason=reason)
    wavelengths = _design_wavelengths(state)
    lights = _at_wavelengths(state, field_index, wavelengths)
    traced = trace_mtf_waves(state, lights)
    together = mtf_of_waves(traced, obstructions.has_obstructions(state), geometric)
    if together.unavailable_reason:
        return PolychromaticMtfResult(field_index, unavailable_reason=together.unavailable_reason)
    notes = _colour_notes(state, wavelengths) + together.notes
    if not together.geometric:  # a rim's own diffraction (#581)
        notes += rim_notes(state, lights, "mtf")
    notes += [
        f"No light at {wave.wavelength_nm:g} nm: left out"
        for wave in traced
        if wave.unavailable_reason
    ]
    return PolychromaticMtfResult(
        field_index,
        together.wavelengths_nm,
        together.frequency,
        together.tangential,
        together.sagittal,
        together.limit_tangential,
        together.limit_sagittal,
        notes=notes,
        geometric=together.geometric,
    )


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
    pattern = spot_pupil()
    pupil_x, pupil_y = pattern.x, pattern.y
    lights = _at_wavelengths(state, field_index, wavelengths)
    rays = trace_rays(optic, join_rays(launch_fields(state, lights, optic, pupil_x, pupil_y)))
    spots = [
        spot_from_rays(
            rays,
            wavelength * 1e-3,
            slice(n * pupil_x.size, (n + 1) * pupil_x.size),
            weights=pattern.weights(state, lights[n]),
            drawn=pattern.drawn,
            gaussian_radii=pattern.gaussian_radii(state, lights[n]),
            image_index=image_index(state, wavelength),
            image_shape=image_shape(state),
            pupil_points=(pupil_x, pupil_y),
        )
        for n, wavelength in enumerate(wavelengths)
    ]
    return refit_sparse_spots(state, optic, lights, spots)
