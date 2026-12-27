"""How much light a design loses in its glass and at its surfaces (#88).

Along the central ray of a field (``glass_path``):

- **Absorption** in each piece of glass: it passes exp(-4 pi k L / wavelength) of the light,
  with k the glass's extinction coefficient and L the length of the path in it. A little
  outside the range of the data (ABSORPTION_MARGIN) k is that at the nearer end; further out
  there is nothing to go on, and the glass is taken to absorb nothing. A medium filling a
  gap (#188) absorbs the same way along the path through it (``TransmissionResult.media``);
  water's k is Hale and Querry's (``materials.absorption_source``).
- **Reflection** at each surface, taken at normal incidence:

  - between two glasses (cemented) and on an uncoated surface, Fresnel's
    ((n1 - n2) / (n1 + n2))^2;
  - on a coated surface, within the coating's range, the limit the vendor publishes for the
    coating's reflectance (``CatalogEntry.coating_reflectance``). This is an assumption: a
    real coating varies with wavelength and angle, and usually reflects less. Outside its
    range, or with no published value or no stated coating, the surface is taken to be
    uncoated, which a real coating may exceed;
  - on a lens's outer face against a medium such as water (#186), Fresnel's, with the
    medium's index: a coating is designed for air, so it is taken to be bare there.

Which coating a lens has comes from the catalogue, by its vendor and part number. Where that
does not say, it is the one the user gave the lens (``lens_coating``, #316), whose reflectance
may be calculated for each face; without one it is taken to be uncoated. A window has its own
(``windows``). Ideal (paraxial) lenses lose nothing. A datasheet objective (#355) has losses that
are not known (``objectives_not_known``): none are counted, and the result says so. A black box's
surrogate has no loss data: a box with a measured value for the whole of it
(``whitebox.BOX_TRANSMISSION``, with its source)
passes that, and counts as a row of its own (``TransmissionResult.black_boxes``); a design with
a box without one has no transmission (#289). Light reflected more than once (ghosts) is
counted as lost. Light blocked by rims and apertures is not a loss counted here.

What wave plates, polarisers and beam splitter cubes do to the light, by its polarisation, is worked
out in ``polarisation`` (#592), and the total is multiplied by the share of the light that is left
(``TransmissionResult.polarisation``). A design with none of them, in unpolarised light, has none.

A microscope objective's own losses can be left out (``leave_out``, ``objective_elements``), as
the report does unless asked (#429): its coatings are rarely known, and taken as bare glass it
would swamp the rest.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.glass_path import (
    AIR,
    BlackBoxCrossing,
    CentralRayPath,
    GlassPiece,
    SurfaceCrossing,
    absorption_data,
    absorption_range_nm,
    central_ray_path,
    mirrors_word,
    refractive_index,
    substitution_notes,
)
from raycrafter.core.lens_coating import CalculatedCoating, CoatingSource, coating_source
from raycrafter.core.materials import material_label
from raycrafter.core.polarisation import (
    PolarisationResult,
    compute_polarisation,
    is_followed,
    share_spectrum,
    share_words,
)
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.windows import WindowCoating, coating_of
from raycrafter.lenscatalog import cousa, vendors, whitebox
from raycrafter.lenscatalog.catalog import (
    COATING_NOT_STATED,
    UNCOATED,
    LensCatalog,
)

COATED, UNCOATED_SURFACE, CEMENTED = "coated", "uncoated", "cemented"
IMMERSED = "in a medium"  # a lens's outer face against a medium such as water (#186)
# The wavelengths (nm) the transmission is drawn over, and their spacing.
SPECTRUM_RANGE_NM = (350.0, 1700.0)
SPECTRUM_STEP_NM = 5.0
# How far beyond its absorption data, as a share of the end wavelength, a glass's value at
# that end still stands.
ABSORPTION_MARGIN = 0.1


def black_box_reason(names: list[str]) -> str:
    """Why a design with black boxes has no transmission: their surrogates carry no loss data
    (#289), and some have no measured value either (``whitebox.BOX_TRANSMISSION``). The
    lenses' own would give a total that leaves the boxes out."""
    listed = ", ".join(dict.fromkeys(names))
    return (
        f"Transmission not available for black box {listed}: its surrogate carries no "
        "transmission data"
    )


def _box_transmission(box: BlackBoxCrossing) -> whitebox.BoxTransmission:
    """The measured transmission of a black box on the path (checked to have one first, by
    ``_black_box_problem``)."""
    spec = whitebox.transmission(box.surrogate.name)
    assert spec is not None, f"{box.lens_name} has no measured transmission"
    return spec


def _black_box_problem(boxes: list[BlackBoxCrossing], wavelength_nm: float) -> str:
    """Why the boxes on a path give no transmission at the field's wavelength ("" if they do)."""
    without = [box.lens_name for box in boxes if whitebox.transmission(box.surrogate.name) is None]
    if without:
        return black_box_reason(without)
    for box in boxes:
        low, high = _box_transmission(box).range_nm
        if not low <= wavelength_nm <= high:
            return (
                f"Transmission not available for black box {box.lens_name}: {wavelength_nm:g} nm "
                f"is outside its range ({low:.0f} to {high:.0f} nm)"
            )
    return ""


def _black_box_range_nm(boxes: list[BlackBoxCrossing]) -> tuple[float, float]:
    """The wavelengths (nm) every black box on a path has a transmission for."""
    ranges = [_box_transmission(box).range_nm for box in boxes]
    return max(low for low, _high in ranges), min(high for _low, high in ranges)


def _black_box_note(box: BlackBoxCrossing, wavelength_nm: float) -> str:
    """One line saying what a box passes and where that comes from."""
    spec = _box_transmission(box)
    value = float(spec.at(wavelength_nm)[0])
    flat = ""
    if spec.is_flat:
        flat = f", flat over {spec.range_nm[0]:.0f}-{spec.range_nm[1]:.0f} nm assumed"
    return f"{whitebox.short_name(box.lens_name)}: {100 * value:.0f} % ({spec.source}{flat})"


@dataclass(frozen=True)
class BlackBoxLoss:
    """What a black box passes: its measured value, with where it comes from (#289)."""

    element_index: int
    lens_name: str
    transmission: float  # the share that gets through, 0 to 1
    source: str


@dataclass(frozen=True)
class SurfaceLoss:
    """The reflection at one surface."""

    element_index: int
    lens_name: str
    surface_number: int  # as in ``OpticalState.surface_range``
    kind: str  # COATED, UNCOATED_SURFACE, CEMENTED or IMMERSED
    coating: str  # the lens's coating, as the catalogue names it ("" if unknown)
    reflectance: float  # the share of the light reflected, 0 to 1


@dataclass(frozen=True)
class GlassLoss:
    """The absorption in one piece of glass."""

    element_index: int
    lens_name: str
    glass: str
    length_mm: float
    internal_transmission: float  # the share that gets through, 0 to 1
    has_data: bool  # False: no absorption data, so it is taken to absorb nothing


@dataclass(frozen=True)
class LensTransmission:
    """One lens's share: what its surfaces and its glass each pass, and both together."""

    element_index: int
    lens_name: str
    surfaces: float  # the share its surfaces pass
    glass: float  # the share its glass passes

    @property
    def total(self) -> float:
        """The share of the light that gets through the lens."""
        return self.surfaces * self.glass


@dataclass
class TransmissionResult:
    """What gets through the lenses along one field's central ray, at its wavelength.

    With nothing to give, ``total`` is NaN and ``unavailable_reason`` says why. ``notes``
    holds the assumptions that matter for this design.
    """

    field_index: int
    wavelength_nm: float
    total: float
    lenses: list[LensTransmission] = field(default_factory=list)
    surfaces: list[SurfaceLoss] = field(default_factory=list)
    pieces: list[GlassLoss] = field(default_factory=list)
    media: list[GlassLoss] = field(default_factory=list)  # the filled gaps (#188)
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""
    black_boxes: list[BlackBoxLoss] = field(default_factory=list)  # measured, whole box (#289)
    # The light's polarisation, whose share is in ``total`` (#592); None if nothing is polarised
    polarisation: PolarisationResult | None = None
    # The datasheet objectives' names: their own losses are not known and not in ``total``
    objectives_not_counted: list[str] = field(default_factory=list)

    @property
    def glass_and_coatings(self) -> float:
        """The total without the share left by polarisation: what glass and coatings pass."""
        passed = [lens.total for lens in self.lenses]
        passed += [medium.internal_transmission for medium in self.media]
        passed += [box.transmission for box in self.black_boxes]
        return float(np.prod(passed))

    @property
    def absorption(self) -> float:
        """What the glass of the lenses and the media in the gaps pass, with no reflection."""
        passed = [lens.glass for lens in self.lenses]
        passed += [medium.internal_transmission for medium in self.media]
        return float(np.prod(passed))

    @property
    def boxes_and_polarisation(self) -> float:
        """What the black boxes pass and the share polarisation leaves: the losses that
        ``ray_losses`` cannot follow ray by ray, so that they are multiplied in from here."""
        share = 1.0 if self.polarisation is None else self.polarisation.share
        return float(np.prod([box.transmission for box in self.black_boxes])) * share


@dataclass
class TransmissionSpectrum:
    """The transmission against wavelength, along the path of the field's own wavelength.

    ``total`` is ``surfaces`` times ``glass`` times ``black_box`` times ``polarisation``, each from 0
    to 1. Empty with nothing to give.
    """

    wavelengths_nm: np.ndarray
    total: np.ndarray
    surfaces: np.ndarray
    glass: np.ndarray
    unavailable_reason: str = ""
    # What the black boxes pass alone (#289): NaN outside their range, 1 with none
    black_box: np.ndarray = field(default_factory=lambda: np.empty(0))
    notes: list[str] = field(default_factory=list)
    # What wave plates, polarisers and cubes leave of the light (#592); None if there are none
    polarisation: np.ndarray | None = None
    objectives_not_counted: list[str] = field(default_factory=list)  # as TransmissionResult's

    @property
    def has_black_box(self) -> bool:
        """True if a black box is on the path (``black_box`` is then drawn)."""
        return bool(np.any(self.black_box != 1.0))


def objective_elements(state: OpticalState) -> frozenset[int]:
    """The indices of the elements that make up the design's microscope objective, as far as it
    can be told: a black box of an objective or the Cousa from its lenses, and everything from the
    element marked as the back aperture to the sample, which is in front of it where the fields are
    object points and behind it where they are beams. Beams that a mirror sends back turn round at
    the sample: the objective is then what is between the mark and that mirror, on both passes, and
    what is met on the way back behind it is not. Empty for a design with neither."""
    objective = {
        index
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens)
        and (
            cousa.is_cousa(element.part_number)
            or (element.is_black_box and whitebox.is_microscope_objective(element.part_number))
        )
    }
    marked = back_aperture_index(state)
    if marked is not None:
        if state.has_finite_object:
            objective |= set(range(marked + 1))
        else:
            objective |= _from_mark_to_sample(state, marked)
    return frozenset(objective)


def _from_mark_to_sample(state: OpticalState, marked: int) -> set[int]:
    """The elements from the back aperture mark on, up to the sample of beams
    (``objective_elements``)."""
    from raycrafter.core.return_pass import layout  # it comes to import this through the losses

    places = layout(state)
    if places is None or marked > places.last:
        return set(range(marked, len(state.elements)))
    marked = places.first_pass_index(marked)
    return {i for i in range(marked, places.last + 1) if places.first_pass_index(i) >= marked}


def objectives_not_known(state: OpticalState) -> list[str]:
    """The names of the datasheet objectives (#355). Neither their losses nor their pulse
    stretching is known, so neither the transmission nor the GDD counts them, whether or not
    one is marked as the back aperture or ticked to be counted.

    This is not ``objective_to_leave_out``, which is a choice made for the transmission alone,
    and takes in objectives whose glass is known (the Cousa, black boxes) too.
    """
    return list(dict.fromkeys(lens.name for lens in state.lenses if lens.is_objective))


def objective_losses_note(names: list[str]) -> str:
    """The sentence that says the datasheet objectives ``names`` are not in the transmission."""
    return f"The objective's own losses are not known and not counted ({', '.join(names)})"


def objective_to_leave_out(state: OpticalState) -> frozenset[int]:
    """The elements of the microscope objective (``objective_elements``), whose losses the report,
    the comparison and the window's footer leave out; none if there would be nothing else to
    count."""
    objective = objective_elements(state)
    others = [
        element
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens) and not element.is_paraxial and index not in objective
    ]
    return objective if others else frozenset()


def gap_is_left_out(state: OpticalState, gap_index: int, leave_out: Collection[int]) -> bool:
    """True for a gap (numbered by the element in front of it, -1 from the source plane) whose
    medium is not counted when the elements ``leave_out`` are not: it is between two of them, or
    between them and the sample (the object, or for beams the focus)."""
    if gap_index == -1:
        return state.has_finite_object and 0 in leave_out
    if gap_index == len(state.elements) - 1:
        return not state.has_finite_object and gap_index in leave_out
    return gap_index in leave_out and gap_index + 1 in leave_out


def _path_without(
    path: CentralRayPath, leave_out: Collection[int], state: OpticalState
) -> CentralRayPath:
    """The path without the glass of the elements ``leave_out``, nor the media of the gaps that
    go with them (``gap_is_left_out``)."""
    if not leave_out:
        return path

    names = [
        lens.name
        for index, lens in enumerate(state.elements)
        if isinstance(lens, PlacedLens) and lens.is_ideal_thin_lens and index not in leave_out
    ]
    return replace(
        path,
        surfaces=[each for each in path.surfaces if each.element_index not in leave_out],
        pieces=[each for each in path.pieces if each.element_index not in leave_out],
        media=[
            each for each in path.media if not gap_is_left_out(state, each.element_index, leave_out)
        ],
        black_boxes=[each for each in path.black_boxes if each.element_index not in leave_out],
        paraxial_lenses=names,
    )


def compute_transmission(
    state: OpticalState,
    field_index: int | None = None,
    catalog: LensCatalog | None = None,
    leave_out: Collection[int] = (),
) -> TransmissionResult:
    """The transmission of the lenses for one field (default: the selected one).

    Parameters
    ----------
    state : OpticalState
        The bench.
    field_index : int, optional
        Whose central ray and wavelength.
    catalog : mapping of str to CatalogEntry, optional
        Where each lens's coating is looked up, by part number; the packaged catalogue if
        left out.
    leave_out : collection of int, optional
        Elements whose losses are neither counted nor listed, e.g. ``objective_elements``. A
        black box among them need not have a measured transmission.

    Raises
    ------
    IndexError
        If there is no such field.
    """
    path = _path_without(central_ray_path(state, field_index), leave_out, state)
    if path.unavailable_reason:
        return TransmissionResult(
            path.field_index,
            path.wavelength_nm,
            float("nan"),
            unavailable_reason=path.unavailable_reason,
        )
    black_boxes = path.black_boxes
    box_reason = _black_box_problem(black_boxes, path.wavelength_nm)
    if box_reason:
        return TransmissionResult(
            path.field_index, path.wavelength_nm, float("nan"), unavailable_reason=box_reason
        )
    catalog = vendors.load_catalog() if catalog is None else catalog
    wavelength = np.array([path.wavelength_nm])
    notes: list[str] = []
    surfaces = []
    for crossing in path.surfaces:
        source = coating_source_of(state, crossing, catalog)
        kind, coating, reflectance = normal_reflection(crossing, source, wavelength, notes)
        surfaces.append(
            SurfaceLoss(
                crossing.element_index,
                crossing.lens_name,
                crossing.surface_number,
                kind,
                coating,
                float(reflectance[0]),
            )
        )
    pieces = _glass_losses(path.pieces, wavelength, notes)
    media = _glass_losses(path.media, wavelength, notes)

    lenses = []
    for index in dict.fromkeys(piece.element_index for piece in path.surfaces):
        lenses.append(
            LensTransmission(
                index,
                state.elements[index].name,
                float(np.prod([1 - s.reflectance for s in surfaces if s.element_index == index])),
                float(
                    np.prod([p.internal_transmission for p in pieces if p.element_index == index])
                ),
            )
        )
    if path.paraxial_lenses:
        notes.append(f"Paraxial lenses lose nothing: {', '.join(path.paraxial_lenses)}")
    objectives = objectives_not_known(state)
    if objectives:
        notes.append(objective_losses_note(objectives))
    notes += substitution_notes([piece.glass for piece in path.pieces])
    if any(isinstance(element, PlacedMirror) for element in state.elements):
        notes.append(f"{mirrors_word(state)} are taken as perfect: they lose no light")
    polarised = None
    if is_followed(state):
        polarised = compute_polarisation(state, path.wavelength_nm, leave_out)
        notes.append(
            "The total includes the share left by polarisation (wave plates, polarisers and beam "
            f"splitter cubes), {share_words(polarised.share, polarised.share_range)}"
        )
    if media:
        notes.append(
            "A lens face against a medium reflects as bare glass against it; the medium's "
            "own absorption counts along the path through it"
        )
    boxes = [
        BlackBoxLoss(
            box.element_index,
            box.lens_name,
            float(_box_transmission(box).at(path.wavelength_nm)[0]),
            _box_transmission(box).source,
        )
        for box in black_boxes
    ]
    notes += [_black_box_note(box, path.wavelength_nm) for box in black_boxes]
    total = (
        np.prod([lens.total for lens in lenses])
        * np.prod([medium.internal_transmission for medium in media])
        * np.prod([box.transmission for box in boxes])
    )
    if polarised is not None:
        total = total * polarised.share
    return TransmissionResult(
        path.field_index,
        path.wavelength_nm,
        float(total),
        lenses,
        surfaces,
        pieces,
        media,
        list(dict.fromkeys(notes)),
        black_boxes=boxes,
        polarisation=polarised,
        objectives_not_counted=objectives,
    )


def _glass_losses(
    pieces: list[GlassPiece], wavelength: np.ndarray, notes: list[str]
) -> list[GlassLoss]:
    """What each piece of glass or medium absorbs, noting where its data fall short."""
    losses = []
    for piece in pieces:
        passed = float(internal_transmission(piece, wavelength)[0])
        data_range = absorption_range_nm(piece.glass)
        name = material_label(piece.glass)
        if data_range is None:
            notes.append(f"No absorption data for {name}: it is taken to absorb nothing")
        elif not data_range[0] <= wavelength[0] <= data_range[1]:
            used = (
                "the value at the nearer end is used"
                if _has_absorption_data(piece.glass, wavelength)[0]
                else "this is too far out, so it is taken to absorb nothing"
            )
            notes.append(
                f"The absorption data for {name} cover {data_range[0]:.0f} to "
                f"{data_range[1]:.0f} nm: {used}"
            )
        losses.append(
            GlassLoss(
                piece.element_index,
                piece.lens_name,
                piece.glass,
                piece.length_mm,
                passed,
                bool(_has_absorption_data(piece.glass, wavelength)[0]),
            )
        )
    return losses


def compute_transmission_spectrum(
    state: OpticalState,
    field_index: int | None = None,
    catalog: LensCatalog | None = None,
    wavelengths_nm: np.ndarray | None = None,
    leave_out: Collection[int] = (),
) -> TransmissionSpectrum:
    """The transmission against wavelength for one field's path through the glass.

    The path lengths are those of the field's own wavelength; they hardly change with it. With a
    black box on the path, by default only over the wavelengths its measured value covers (NaN
    outside them, in a spectrum asked for over wavelengths of one's own), as for the GDD (#289).

    Parameters
    ----------
    state, field_index, catalog, leave_out
        As ``compute_transmission``.
    wavelengths_nm : numpy.ndarray, optional
        Where to evaluate it; by default SPECTRUM_RANGE_NM, stretched to include the field's
        wavelength.
    """
    path = _path_without(central_ray_path(state, field_index), leave_out, state)
    if wavelengths_nm is None:
        wavelengths_nm = spectrum_wavelengths(
            SPECTRUM_RANGE_NM, SPECTRUM_STEP_NM, path.wavelength_nm
        )
        if path.black_boxes and not _black_box_problem(path.black_boxes, path.wavelength_nm):
            low, high = _black_box_range_nm(path.black_boxes)
            wavelengths_nm = wavelengths_nm[(wavelengths_nm >= low) & (wavelengths_nm <= high)]
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    reason = path.unavailable_reason or _black_box_problem(path.black_boxes, path.wavelength_nm)
    if reason:
        empty = np.empty(0)
        return TransmissionSpectrum(empty, empty, empty, empty, reason)
    catalog = vendors.load_catalog() if catalog is None else catalog
    surfaces = np.ones_like(wavelengths_nm)
    for crossing in path.surfaces:
        source = coating_source_of(state, crossing, catalog)
        surfaces *= 1.0 - normal_reflection(crossing, source, wavelengths_nm, [])[2]
    absorbed = np.ones_like(wavelengths_nm)
    for piece in path.pieces + path.media:
        absorbed *= internal_transmission(piece, wavelengths_nm)
    boxes = np.ones_like(wavelengths_nm)
    for box in path.black_boxes:
        boxes *= _box_transmission(box).at(wavelengths_nm)
    notes = [_black_box_note(box, path.wavelength_nm) for box in path.black_boxes]
    objectives = objectives_not_known(state)
    if objectives:
        notes.append(objective_losses_note(objectives))
    total = surfaces * absorbed * boxes
    shares = share_spectrum(state, wavelengths_nm, leave_out) if is_followed(state) else None
    if shares is not None:
        total = total * shares
    return TransmissionSpectrum(
        wavelengths_nm,
        total,
        surfaces,
        absorbed,
        "",
        boxes,
        notes,
        polarisation=shares,
        objectives_not_counted=objectives,
    )


def spectrum_wavelengths(
    limits_nm: tuple[float, float], step_nm: float, include_nm: float
) -> np.ndarray:
    """Evenly spaced wavelengths over ``limits_nm``, stretched to include one more, which is
    one of them."""
    low, high = min(limits_nm[0], include_nm), max(limits_nm[1], include_nm)
    return np.union1d(np.arange(low, high + step_nm / 2, step_nm), [include_nm])


def fresnel_reflectance(index_before: np.ndarray, index_after: np.ndarray) -> np.ndarray:
    """The share of light reflected at normal incidence between two refractive indices."""
    return ((index_before - index_after) / (index_before + index_after)) ** 2


def coating_source_of(
    state: OpticalState, crossing: SurfaceCrossing, catalog: LensCatalog
) -> CoatingSource | None:
    """What says how the lens a surface belongs to is coated: a window's own coating, else the
    catalogue or the user (``lens_coating.coating_source``); None if nothing does."""
    lens = state.elements[crossing.element_index]
    assert isinstance(lens, PlacedLens)  # apertures have no glass surfaces
    if lens.window is not None:
        coating = coating_of(lens.window)
        return WindowCoating(UNCOATED, UNCOATED, ()) if coating is None else coating
    return coating_source(lens, catalog)


def normal_reflection(
    crossing: SurfaceCrossing,
    source: CoatingSource | None,
    wavelengths_nm: np.ndarray,
    notes: list[str],
) -> tuple[str, str, np.ndarray]:
    """What kind of surface this is, the lens's coating, and its reflectance at each
    wavelength; says in ``notes`` what had to be assumed (for the first wavelength)."""
    index_before = refractive_index(crossing.material_before, wavelengths_nm)
    index_after = refractive_index(crossing.material_after, wavelengths_nm)
    bare = fresnel_reflectance(index_before, index_after)
    coating = "" if source is None else source.coating
    if AIR not in (crossing.material_before, crossing.material_after):
        if not crossing.is_outer:
            return CEMENTED, coating, bare
        # A face against a medium: a coating is designed for air, so it is taken to be bare.
        if source is not None and coating not in (UNCOATED, COATING_NOT_STATED):
            notes.append(
                f"{crossing.lens_name}: a face in a medium is taken to be uncoated, as its "
                f"coating ({coating}) is designed for air"
            )
        return IMMERSED, coating, bare
    if source is None:
        notes.append(
            f"{crossing.lens_name} is not in the catalogue: its surfaces are taken to be uncoated"
        )
        return UNCOATED_SURFACE, coating, bare
    if coating == UNCOATED:
        return UNCOATED_SURFACE, coating, bare
    if isinstance(source, CalculatedCoating):
        notes.append(source.note)
        return COATED, coating, source.face_reflectance(index_before, index_after, wavelengths_nm)
    limits = [source.coating_reflectance(each) for each in wavelengths_nm]
    if limits[0] is None:
        if coating == COATING_NOT_STATED:
            why = "its coating is not stated"
        elif not source.reflectance_bands:
            why = f"there is no reflectance value for its coating ({coating})"
        else:
            why = f"{wavelengths_nm[0]:g} nm is outside its coating's range ({coating})"
        notes.append(f"{crossing.lens_name}: {why}, so its surfaces are taken to be uncoated")
    else:
        notes.append(
            "Coated surfaces are taken to reflect the vendor's published limit on the "
            "coating's average (an assumption: a real coating varies with wavelength and angle)"
        )
    reflectance = np.array(
        [bare_value if limit is None else limit for limit, bare_value in zip(limits, bare)]
    )
    return (UNCOATED_SURFACE if limits[0] is None else COATED), coating, reflectance


def _has_absorption_data(material: str, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Where a glass's absorption data say anything: within their range or a little beyond."""
    data_range = absorption_range_nm(material)
    if data_range is None:
        return np.zeros(wavelengths_nm.shape, dtype=bool)
    low, high = data_range
    return (wavelengths_nm >= low * (1.0 - ABSORPTION_MARGIN)) & (
        wavelengths_nm <= high * (1.0 + ABSORPTION_MARGIN)
    )


def internal_transmission(piece: GlassPiece, wavelengths_nm: np.ndarray) -> np.ndarray:
    """The share of the light that a piece of glass passes at each wavelength."""
    passed = np.ones_like(wavelengths_nm)
    known = _has_absorption_data(piece.glass, wavelengths_nm)
    if known.any():
        within = wavelengths_nm[known]
        k = np.ravel(np.asarray(absorption_data(piece.glass).k(within * 1e-3), dtype=float))
        passed[known] = np.exp(-4.0 * np.pi * k * piece.length_mm / (within * 1e-6))
    return passed
