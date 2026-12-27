"""The group delay dispersion (GDD) the glass adds, and what it does to a short pulse (#87).

Along the central ray of a field (``glass_path``), each piece of glass adds

    GDD = GVD x L,    with GVD = wavelength^3 / (2 pi c^2) x d2n / dwavelength^2

(fs^2/mm), n being the glass's dispersion formula and L the path in it. A positive GDD makes
red arrive before blue. An unchirped Gaussian pulse of duration t (full width at half maximum
of its intensity) leaves with

    t sqrt(1 + (4 ln 2 GDD / t^2)^2).

A glass whose index is known only at measured points, with no formula, has no useful second
derivative: a design containing one is given no GDD.

The glass of the lenses on the bench counts, and a medium filling a gap along the path
through it (``DispersionResult.media``, #188): water adds about 25 fs^2/mm at 800 nm.
Ideal (paraxial) lenses contain no glass, and air, coatings, third-order dispersion and the
difference in delay across the pupil are left out. A datasheet objective (#355) has glass that
is not known: its own GDD is not counted, which ``objectives_not_counted`` says. (One built from
published lenses or a black box counts like any other part.)

A black box has no glass list, but its surrogate holds the optical path P of the central ray
against wavelength, and the same formula holds for any phase path: GDD = wavelength^3 /
(2 pi c^2) x d2P / dwavelength^2 (``Surrogate.group_delay_dispersion_fs2``, #289). It counts
over the surrogate's wavelengths only.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from raycrafter.core.glass_path import (
    AIR,
    BlackBoxCrossing,
    CentralRayPath,
    GlassPiece,
    central_ray_path,
    dispersion_range_nm,
    has_dispersion_formula,
    mirrors_word,
    refractive_index,
    substitution_notes,
)
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.materials import material_label
from raycrafter.core.state import OpticalState, PlacedMirror
from raycrafter.core.transmission import spectrum_wavelengths

SPEED_OF_LIGHT_UM_PER_FS = 0.299792458
DERIVATIVE_STEP_UM = 1e-3  # for the second derivative of the refractive index
# The wavelengths (nm) the GDD is drawn over, and their spacing.
SPECTRUM_RANGE_NM = (500.0, 1600.0)
SPECTRUM_STEP_NM = 5.0


@dataclass(frozen=True)
class GlassDispersion:
    """The dispersion of one piece of glass along the central ray."""

    element_index: int
    lens_name: str
    glass: str
    length_mm: float
    gvd_fs2_per_mm: float

    @property
    def gdd_fs2(self) -> float:
        """What this piece adds (fs^2)."""
        return self.gvd_fs2_per_mm * self.length_mm


@dataclass(frozen=True)
class LensDispersion:
    """One lens's share of the GDD."""

    element_index: int
    lens_name: str
    gdd_fs2: float


@dataclass
class DispersionResult:
    """The GDD of the lenses along one field's central ray, at its wavelength.

    With nothing to give, ``gdd_fs2`` is NaN and ``unavailable_reason`` says why.
    """

    field_index: int
    wavelength_nm: float
    gdd_fs2: float
    lenses: list[LensDispersion] = field(default_factory=list)
    pieces: list[GlassDispersion] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""
    media: list[GlassDispersion] = field(default_factory=list)  # the filled gaps (#188)
    # Each black box's share: from its surrogate's optical path, not from glass (#289)
    black_boxes: list[LensDispersion] = field(default_factory=list)
    # The datasheet objectives' names: their own GDD is not known and not in ``gdd_fs2``
    objectives_not_counted: list[str] = field(default_factory=list)

    def pulse_duration_fs(self, input_duration_fs: float) -> float:
        """The duration of an unchirped Gaussian pulse after the lenses (see
        ``broadened_pulse_fs``)."""
        return broadened_pulse_fs(input_duration_fs, self.gdd_fs2)


@dataclass
class DispersionSpectrum:
    """The total GDD (fs^2) against wavelength, along the path of the field's own wavelength.
    Empty with nothing to give."""

    wavelengths_nm: np.ndarray
    gdd_fs2: np.ndarray
    unavailable_reason: str = ""
    notes: list[str] = field(default_factory=list)  # e.g. the range a black box limits it to
    objectives_not_counted: list[str] = field(default_factory=list)  # as DispersionResult's


def group_velocity_dispersion(material: str, wavelength_nm) -> np.ndarray:
    """The GVD (fs^2/mm) of a glass at each wavelength (nm), from its dispersion formula; NaN
    for a glass with none.

    Example
    -------
    >>> round(float(group_velocity_dispersion("N-BK7", 800.0)[0]), 1)
    44.7
    """
    wavelengths_um = np.atleast_1d(np.asarray(wavelength_nm, dtype=float)) * 1e-3
    if material != AIR and not has_dispersion_formula(material):
        return np.full(wavelengths_um.shape, np.nan)
    step = DERIVATIVE_STEP_UM
    samples_nm = (
        np.concatenate([wavelengths_um - step, wavelengths_um, wavelengths_um + step]) * 1e3
    )
    below, at, above = refractive_index(material, samples_nm).reshape(3, -1)
    second_derivative = (above - 2.0 * at + below) / step**2  # per um^2
    per_um = wavelengths_um**3 / (2.0 * np.pi * SPEED_OF_LIGHT_UM_PER_FS**2) * second_derivative
    return per_um * 1000.0  # fs^2 per um of glass -> per mm


def broadened_pulse_fs(input_duration_fs: float, gdd_fs2: float) -> float:
    """The duration (fs, FWHM) of an unchirped Gaussian pulse after ``gdd_fs2`` of GDD.

    Raises
    ------
    ValueError
        If the input duration is not positive.
    """
    if not input_duration_fs > 0.0:
        raise ValueError("The pulse duration must be greater than 0 fs")
    chirp = 4.0 * np.log(2.0) * gdd_fs2 / input_duration_fs**2
    return float(input_duration_fs * np.sqrt(1.0 + chirp**2))


def _no_formula_reason(path: CentralRayPath) -> str:
    """Why the glass on a path gives no GDD ("" if it gives one)."""
    without = [
        name
        for name in dict.fromkeys(piece.glass for piece in path.pieces + path.media)
        if not has_dispersion_formula(name)
    ]
    if not without:
        return ""
    return (
        f"No dispersion formula for {', '.join(without)}: the data are measured points, which "
        "give no GDD"
    )


def _black_box_range_text(boxes: list[BlackBoxCrossing]) -> str:
    """The wavelengths every black box on a path has data for, as text ("405 to 780 nm and 800
    to 1300 nm" if a box has a gap between two bands): the bands of the boxes, cut to one
    another's."""
    covered = [(low, high) for low, high in boxes[0].surrogate.wavelength_bands_um]
    for box in boxes[1:]:
        covered = [
            (max(low, other_low), min(high, other_high))
            for low, high in covered
            for other_low, other_high in box.surrogate.wavelength_bands_um
            if max(low, other_low) < min(high, other_high)
        ]
    return " and ".join(f"{1e3 * low:.0f} to {1e3 * high:.0f}" for low, high in covered)


def _black_box_range_note(boxes: list[BlackBoxCrossing]) -> str:
    names = ", ".join(dict.fromkeys(box.lens_name for box in boxes))
    return (
        f"{names}: GDD from its surrogate's fitted optical path along the central ray, "
        f"known from {_black_box_range_text(boxes)} nm only"
    )


def _black_box_gdd(boxes: list[BlackBoxCrossing], wavelength_nm) -> tuple[list[float], str]:
    """Each box's GDD (fs^2) at the wavelength, and why not if one has none ("" if all do)."""
    values = []
    for box in boxes:
        gdd = float(
            box.surrogate.group_delay_dispersion_fs2(box.ray, np.atleast_1d(wavelength_nm) * 1e-3)[
                0
            ]
        )
        values.append(gdd)
        if np.isfinite(gdd):
            continue
        if not box.surrogate.has_group_delay:
            why = "its surrogate has too few wavelengths to give a GDD"
        elif not all(np.isfinite(box.ray)):
            why = "the central ray is outside the beam it was fitted to"
        else:
            why = "the wavelength is outside its range"
        return values, f"No GDD for black box {box.lens_name}: {why}"
    return values, ""


def objectives_not_counted(state: OpticalState) -> list[str]:
    """The names of the datasheet objectives, whose own GDD is not known."""
    return list(dict.fromkeys(lens.name for lens in state.lenses if lens.is_objective))


def objective_not_counted_note(names: list[str]) -> str:
    """The sentence that says the datasheet objectives ``names`` are not in the GDD."""
    return f"The objective's own pulse stretching is not known and not counted ({', '.join(names)})"


def compute_dispersion(state: OpticalState, field_index: int | None = None) -> DispersionResult:
    """The GDD of the lenses for one field (default: the selected one).

    Raises
    ------
    IndexError
        If there is no such field.
    """
    path = central_ray_path(state, field_index)
    reason = (
        light_guide_reason(state, "dispersion")
        or path.unavailable_reason
        or _no_formula_reason(path)
    )
    box_gdds: list[float] = []
    if not reason:
        box_gdds, reason = _black_box_gdd(path.black_boxes, path.wavelength_nm)
    if reason:
        return DispersionResult(
            path.field_index, path.wavelength_nm, float("nan"), unavailable_reason=reason
        )
    notes: list[str] = []
    pieces = _glass_dispersions(path.pieces, path.wavelength_nm, notes)
    media = _glass_dispersions(path.media, path.wavelength_nm, notes)
    lenses = [
        LensDispersion(
            index,
            state.elements[index].name,
            float(sum(piece.gdd_fs2 for piece in pieces if piece.element_index == index)),
        )
        for index in dict.fromkeys(piece.element_index for piece in pieces)
    ]
    boxes = [
        LensDispersion(box.element_index, box.lens_name, gdd)
        for box, gdd in zip(path.black_boxes, box_gdds)
    ]
    lenses = sorted(lenses + boxes, key=lambda lens: lens.element_index)
    if path.black_boxes:
        notes.append(_black_box_range_note(path.black_boxes))
    ideal = [lens.name for lens in state.lenses if lens.is_ideal_thin_lens]
    if ideal:
        notes.append(f"Paraxial lenses contain no glass, so add nothing: {', '.join(ideal)}")
    objectives = objectives_not_counted(state)
    if objectives:
        notes.append(objective_not_counted_note(objectives))
    notes += substitution_notes([piece.glass for piece in path.pieces])
    if any(isinstance(element, PlacedMirror) for element in state.elements):
        notes.append(f"{mirrors_word(state)} are taken to add no dispersion")
    return DispersionResult(
        path.field_index,
        path.wavelength_nm,
        float(sum(piece.gdd_fs2 for piece in pieces + media) + sum(box_gdds)),
        lenses,
        pieces,
        list(dict.fromkeys(notes)),
        media=media,
        black_boxes=boxes,
        objectives_not_counted=objectives,
    )


def _glass_dispersions(
    pieces: list[GlassPiece], wavelength_nm: float, notes: list[str]
) -> list[GlassDispersion]:
    """The GDD of each piece of glass or medium, noting a wavelength outside its formula."""
    dispersions = []
    for piece in pieces:
        fitted = dispersion_range_nm(piece.glass)
        if fitted is not None and not fitted[0] <= wavelength_nm <= fitted[1]:
            notes.append(
                f"{wavelength_nm:g} nm is outside the dispersion formula of "
                f"{material_label(piece.glass)} ({fitted[0]:.0f} to {fitted[1]:.0f} nm)"
            )
        gvd = float(group_velocity_dispersion(piece.glass, wavelength_nm)[0])
        dispersions.append(
            GlassDispersion(piece.element_index, piece.lens_name, piece.glass, piece.length_mm, gvd)
        )
    return dispersions


def compute_dispersion_spectrum(
    state: OpticalState,
    field_index: int | None = None,
    wavelengths_nm: np.ndarray | None = None,
) -> DispersionSpectrum:
    """The total GDD against wavelength for one field's path through the glass.

    By default over SPECTRUM_RANGE_NM, stretched to include the field's wavelength. With a
    black box on the path, only over the range of wavelengths its surrogate has (its GDD is
    NaN outside it, in a spectrum asked for over wavelengths of one's own), which ``notes``
    says (#289).
    """
    path = central_ray_path(state, field_index)
    if wavelengths_nm is None:
        wavelengths_nm = spectrum_wavelengths(
            SPECTRUM_RANGE_NM, SPECTRUM_STEP_NM, path.wavelength_nm
        )
        if path.black_boxes:
            keep = np.ones(wavelengths_nm.shape, dtype=bool)
            for box in path.black_boxes:  # none in a gap between a box's bands
                keep &= box.surrogate.covers(wavelengths_nm * 1e-3)
            wavelengths_nm = wavelengths_nm[keep]
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    reason = (
        light_guide_reason(state, "dispersion")
        or path.unavailable_reason
        or _no_formula_reason(path)
    )
    if not reason and path.black_boxes:
        reason = _black_box_gdd(path.black_boxes, path.wavelength_nm)[1]
    if reason:
        return DispersionSpectrum(np.empty(0), np.empty(0), reason)
    total = np.zeros_like(wavelengths_nm)
    for piece in path.pieces + path.media:
        total += group_velocity_dispersion(piece.glass, wavelengths_nm) * piece.length_mm
    for box in path.black_boxes:
        total += box.surrogate.group_delay_dispersion_fs2(box.ray, wavelengths_nm * 1e-3)
    notes = [_black_box_range_note(path.black_boxes)] if path.black_boxes else []
    objectives = objectives_not_counted(state)
    if objectives:
        notes.append(objective_not_counted_note(objectives))
    return DispersionSpectrum(wavelengths_nm, total, notes=notes, objectives_not_counted=objectives)
