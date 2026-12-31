"""The parts list (#594): everything to buy for the design on the bench.

``parts_list`` gives two lists. **To order**: what has a supplier and a part number, i.e.
catalogue lenses and mirrors, black boxes (the maker is the first words of their name),
scanners, cage cubes and named detectors. **Not to be ordered as it stands**: ideal lenses,
datasheet objectives, windows, wave plates, cubes and mirrors given only by size and glass,
lenses that match no catalogue part, designs from patents and books (vendor "Other"; not the Cousa from
its published lenses, which can be bought), and
custom detectors, each with what is known and the reason.

Equal parts are one row with a quantity, in the order of their first element; a detector comes
last. A lens is the same part whichever way round it is. The elements of a return pass (#588) are
left out, so a part the light meets twice is counted once. A scanner pair is one unit, also where
its mirrors are placed apart; a cage cube is one cube, not two sections, and the optic it holds
is a part of its own, in the size the cube takes. Apertures, obstructions, tissue phantoms and
fibres have no part and are left out, as is the observer's eye of a telescope.

No prices, stock or mounts. The catalogue names no replacement for a discontinued part, so
``OrderRow.replacement`` is None until it does.

A part is named as one thing (``FAMILY_NAMES``), and an Edmund Optics stock number of five digits
is written as Edmund prints it (``printed_number``).

``link_for`` gives a supplier's page from the part number alone, and only for suppliers whose
address pattern was seen to show the right part (``LINK_PATTERNS``). Nothing here goes on the
network. It has no Qt code.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Hashable
from dataclasses import dataclass
from urllib.parse import quote

from raycrafter.core import (
    cage_cubes,
    detector_parts,
    diode_windows,
    lens_coating,
    polarisation_plates,
    replacement,
    return_pass,
    tunable_lens,
    windows,
)
from raycrafter.core.assemblies import assembly_indices
from raycrafter.core.beam_splitter_cube import share_text
from raycrafter.core.element_drawing import mirror_size_text
from raycrafter.core.materials import material_label
from raycrafter.core.polarisation_parts import part_of
from raycrafter.core.prescription import LensSurface, flipped_prescription
from raycrafter.core.state import (
    Instrument,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    WindowSpec,
)
from raycrafter.lenscatalog import cousa, scanners, whitebox
from raycrafter.lenscatalog.catalog import COATING_NOT_STATED, CatalogEntry, LensCatalog
from raycrafter.lenscatalog.polarisation_parts import PolarisationPart
from raycrafter.optomech import load_part

MOUNTS_NOTE = "Mounts, posts and prices are not included."
EMPTY_NOTE = "Nothing on the bench has to be bought yet."

ORDER_HEADING = "To order"
OTHER_HEADING = "Not to be ordered as they stand"
# The columns of the table that is copied or saved; both groups fill the same ones.
COLUMNS = ("Quantity", "Supplier", "Part number", "Description", "Elements", "Notes", "Link")
# A spreadsheet runs a cell that starts with one of these as a formula.
FORMULA_STARTS = ("=", "+", "-", "@")

# Cage cubes carry no maker of their own: every packaged one is Thorlabs' (raycrafter.optomech).
CAGE_CUBE_SUPPLIER = "Thorlabs"
# A black box is named "Maker Model" (the catalogue's vendor for it is "Whitebox").
BLACK_BOX_MAKERS = ("Pacific Optica", "Thorlabs")
# Catalogue designs from patents and books: there is nothing to order.
DESIGN_ONLY_VENDOR = "Other"

# How an import names a lens it does not know: numbered, though two may be the same lens.
IMPORTED_NAME = re.compile(r"^(Imported lens) \d+$")

# The catalogue's family names are of a whole family ("Plano-convex lenses"); a row of the list is
# one kind of part. Every family of the catalogue is here (a test checks).
FAMILY_NAMES: dict[str, str] = {
    "Achromatic doublets": "Achromatic doublet",
    'Achromatic doublets, \u00d82" long focal length': 'Achromatic doublet, \u00d82" long focal length',
    "Acylindrical lenses": "Acylindrical lens",
    "Air-spaced achromatic triplets": "Air-spaced achromatic triplet",
    "Air-spaced doublets": "Air-spaced doublet",
    "Air-spaced doublets (high power)": "Air-spaced doublet (high power)",
    "Aspheric condenser lenses": "Aspheric condenser lens",
    'Aspheric lenses, \u00d81"': 'Aspheric lens, \u00d81"',
    "Ball and half-ball lenses": "Ball or half-ball lens",
    "Best form lenses": "Best form lens",
    "Bi-concave lenses": "Bi-concave lens",
    "Bi-convex lenses": "Bi-convex lens",
    "Camera lens": "Camera lens",
    "Collimator": "Collimator",
    "Coma corrector": "Coma corrector",
    "Compact camera lens": "Compact camera lens",
    "Condenser lenses": "Condenser lens",
    "Convex mirrors": "Convex mirror",
    "Cylindrical achromatic doublets": "Cylindrical achromatic doublet",
    "Double Gauss": "Double Gauss",
    "Double Gauss variant": "Double Gauss variant",
    "Doublet": "Doublet",
    "Dry objective": "Dry objective",
    "Eyepiece": "Eyepiece",
    "Eyepieces and relay lenses": "Eyepiece or relay lens",
    "Fisheye lens": "Fisheye lens",
    "Hastings achromatic triplets": "Hastings achromatic triplet",
    "Infrared aspheres": "Infrared asphere",
    "Macro lens": "Macro lens",
    "Matched achromatic pairs": "Matched achromatic pair",
    "Meniscus lenses": "Meniscus lens",
    "Microscope objective": "Microscope objective",
    "Mobile imaging lens": "Mobile imaging lens",
    "Modified triplet": "Modified triplet",
    "Molded glass aspheres": "Moulded glass asphere",
    "Molded glass aspheres (N series)": "Moulded glass asphere (N series)",
    "Molded glass aspheres (numbered, e.g. 354xxx)": "Moulded glass asphere",
    "Molded glass aspheres, mounted (C series)": "Moulded glass asphere, mounted (C series)",
    "Molded glass aspheres, unmounted (A series)": "Moulded glass asphere, unmounted (A series)",
    "Nearly symmetric": "Nearly symmetric",
    "Negative achromatic doublets": "Negative achromatic doublet",
    "Negative meniscus lenses": "Negative meniscus lens",
    "Off-axis parabolas": "Off-axis parabola",
    "Other cylindrical lenses": "Cylindrical lens",
    "Parabolic mirrors": "Parabolic mirror",
    "Petzval": "Petzval",
    "Plano-concave cylindrical lenses": "Plano-concave cylindrical lens",
    "Plano-concave lenses": "Plano-concave lens",
    "Plano-convex cylindrical lenses": "Plano-convex cylindrical lens",
    "Plano-convex lenses": "Plano-convex lens",
    "Portrait lens": "Portrait lens",
    "Positive meniscus lenses": "Positive meniscus lens",
    "Precision aspheric lenses": "Precision aspheric lens",
    "Rod and drum lenses": "Rod or drum lens",
    "SLR lens": "SLR lens",
    "Scan lens": "Scan lens",
    "Soft focus lens": "Soft focus lens",
    "Spherical mirrors": "Spherical mirror",
    "Steinheil achromatic triplets": "Steinheil achromatic triplet",
    "Symmetric": "Symmetric",
    "Triplet": "Triplet",
    "Tube lens": "Tube lens",
    "Vital mid-IR aspheres": "Vital mid-IR asphere",
    "Water-immersion objective": "Water-immersion objective",
}

# Supplier -> page address, "{part}" being the part number as the list shows it. Only a
# pattern opened by hand for three parts of the supplier, which each showed the right part.
LINK_PATTERNS: dict[str, str] = {
    # Goes on to the part's page; a "/" in the number is handled ("DFM1/M").
    "Thorlabs": "https://www.thorlabs.com/thorproduct.cfm?partnumber={part}",
    # A search by stock number, which goes on to the part's page (also of one no longer sold).
    "Edmund Optics": "https://www.edmundoptics.com/search/?criteria={part}",
}


@dataclass(frozen=True)
class OrderRow:
    """Parts to order, equal ones together.

    Attributes
    ----------
    quantity : int
        How many to buy.
    supplier, part_number, description : str
        Who sells it, under what number as the supplier prints it, and what it is in a few words.
    catalogue_number : str
        The number as RayCrafter's catalogue has it, by which ``add_lens`` finds the part: e.g.
        "08068" for Edmund's "#08-068", or "Thorlabs SL50-2P2" for a black box.
    elements : tuple of int
        The indices of the bench elements it is; empty for the detector, which is not one.
    link : str or None
        The supplier's page, where the address follows from the part number.
    discontinued : bool
        True if the maker no longer sells it.
    replacement : str or None
        What is sold in its place, where the catalogue says; it names none yet.
    """

    quantity: int
    supplier: str
    part_number: str
    catalogue_number: str
    description: str
    elements: tuple[int, ...]
    link: str | None = None
    discontinued: bool = False
    replacement: str | None = None


@dataclass(frozen=True)
class OtherRow:
    """Parts that cannot be ordered as they stand, equal ones together.

    Attributes
    ----------
    quantity : int
        How many there are.
    description : str
        What it is.
    elements : tuple of int
        The indices of the bench elements it is; empty for the detector.
    focal_length_mm : float or None
        Of a lens or curved mirror; None for what has no focal length.
    size : str
        The diameter or other size, e.g. "Ø25.4 mm"; empty if unknown.
    glass : str
        The glasses of a lens or plate, front to back; empty for a mirror or an ideal lens.
    reason : str
        Why it is not on the list to order, in plain words.
    """

    quantity: int
    description: str
    elements: tuple[int, ...]
    focal_length_mm: float | None
    size: str
    glass: str
    reason: str


@dataclass(frozen=True)
class PartsList:
    """What to buy for a design (``parts_list``)."""

    to_order: tuple[OrderRow, ...] = ()
    not_to_order: tuple[OtherRow, ...] = ()

    @property
    def is_empty(self) -> bool:
        """True if the design holds no part at all."""
        return not self.to_order and not self.not_to_order


def printed_number(supplier: str, part_number: str) -> str:
    """The number as the supplier prints it: Edmund Optics' five digits "08068" as "#08-068"."""
    if supplier == "Edmund Optics" and len(part_number) == 5 and part_number.isdigit():
        return f"#{part_number[:2]}-{part_number[2:]}"
    return part_number


def link_for(supplier: str, part_number: str) -> str | None:
    """The supplier's page for a part, or None if no pattern is known to work for it."""
    pattern = LINK_PATTERNS.get(supplier)
    if pattern is None:
        return None
    return pattern.format(part=quote(part_number, safe=""))


class _Collector:
    """Rows being gathered: each under a key, equal keys counted together."""

    def __init__(self) -> None:
        self.order: dict[Hashable, dict] = {}
        self.other: dict[Hashable, dict] = {}

    def add_order(self, key: Hashable, elements: tuple[int, ...], **values: object) -> None:
        row = self.order.setdefault(key, {"quantity": 0, "elements": (), **values})
        row["quantity"] += 1
        row["elements"] += elements

    def add_other(self, key: Hashable, elements: tuple[int, ...], **values: object) -> None:
        row = self.other.setdefault(key, {"quantity": 0, "elements": (), **values})
        row["quantity"] += 1
        row["elements"] += elements


def parts_list(state: OpticalState, catalog: LensCatalog) -> PartsList:
    """Everything to buy for the design (module docstring).

    Parameters
    ----------
    state : OpticalState
        The design.
    catalog : LensCatalog
        The catalogue the lenses and mirrors are looked up in.
    """
    rows = _Collector()
    layout = return_pass.layout(state)
    scanner_mirrors: dict[tuple[str, str], list[tuple[int, int]]] = {}
    cube_sections: dict[str, list[tuple[int, PlacedCubeSection]]] = {}
    diode_plates = _DiodeWindows(state, catalog)

    for index, element in enumerate(state.elements):
        if layout is not None and layout.is_return(index):
            continue  # the same part, seen on the way back
        if isinstance(element, PlacedCubeSection):
            cube_sections.setdefault(element.part_number, []).append((index, element))
        elif (cube := _cage_cube_of(state, element.assembly_id)) is not None:
            _add_cage_cube_optic(rows, cube, index)
        elif (tunable := _tunable_lens_of(state, element.assembly_id)) is not None:
            _add_tunable_lens(rows, state, tunable, index)
        elif isinstance(element, PlacedMirror):
            part = None if element.scan is None else element.scan.part
            if part is not None:
                key = (part.maker, part.part_number)
                scanner_mirrors.setdefault(key, []).append((index, part.mirror_index))
            else:
                _add_mirror(rows, catalog, index, element)
        elif isinstance(element, PlacedLens) and whitebox.expander_of(element.black_box):
            _add_expander_group(rows, state, index, element)
        elif isinstance(element, PlacedLens):
            _add_lens(rows, catalog, state, diode_plates, index, element)

    _add_scanners(rows, scanner_mirrors)
    _add_cage_cubes(rows, cube_sections)

    # Scanners and cubes were gathered apart: put every row back in the order along the bench.
    to_order = sorted(rows.order.values(), key=lambda row: min(row["elements"]))
    not_to_order = sorted(rows.other.values(), key=lambda row: min(row["elements"]))
    orders = [OrderRow(**row) for row in to_order]
    others = [OtherRow(**row) for row in not_to_order]
    _add_detector(orders, others, state)
    return PartsList(tuple(orders), tuple(others))


# -------------------------------------------------------------------------------- lenses


def _add_lens(
    rows: _Collector,
    catalog: LensCatalog,
    state: OpticalState,
    diode_plates: _DiodeWindows,
    index: int,
    lens: PlacedLens,
) -> None:
    """A lens, window, cube or plate: to order if the catalogue has it, else not."""
    if lens.is_paraxial and not lens.is_objective and lens.part_number == "Eye":
        return  # a telescope's picture of the observer's eye
    part = part_of(lens)
    if part is not None:
        if not (lens.cube is None and part.cube is not None and _has_cube_of(state, lens)):
            _add_polarisation_part(rows, part, index)
        return  # a variable beam splitter's plate comes with its cube
    entry = None
    if lens.vendor is not None and lens.cube is None and lens.window is None:
        entry = catalog.get(lens.part_number, lens.vendor)
    if entry is not None and (
        entry.vendor != DESIGN_ONLY_VENDOR or cousa.is_cousa(entry.part_number)
    ):
        _add_catalogue_part(rows, entry, index)
        return

    name, glass = lens.part_number, _glasses(lens)
    size = _lens_size_text(lens)
    focal_mm = _lens_focal_length_mm(state, lens)
    if lens.cube is not None:
        reason = f"A beam splitter cube ({share_text(lens.cube)}) given only by its size and glass."
    elif lens.polarisation is not None:
        if polarisation_plates.is_wave_plate(lens.polarisation):
            reason = "A wave plate with no part number."
        else:
            ratio = lens.polarisation.extinction_ratio
            reason = f"A polariser (extinction ratio {ratio:g}:1) with no part number."
    elif detector_parts.is_own_window(lens, detector_parts.part_of(state.detector), state.image_z):
        reason = "The detector's own window: it comes with the detector."
    elif lens.window is not None:
        coating = windows.coating_of(lens.window)
        coated = "uncoated" if coating is None else f"coated {coating.coating}"
        if diode_plates.has(lens):
            reason = "The window of the laser diode: it comes with the diode."
        else:
            reason = f"A window given only by its size and glass, {coated}."
    elif lens.is_objective:
        name = lens.label or "Objective"
        reason = "An objective entered from a datasheet, with no part number."
    elif lens.is_paraxial:
        name, glass = "Ideal lens", ""
        reason = "An ideal lens: choose a real one."
    elif entry is not None:
        reason = "A design from a patent or a book, not a product."
    elif lens.vendor is not None:
        reason = f"Recorded as {lens.vendor} {name}, which is not in the catalogue."
    else:
        name = IMPORTED_NAME.sub(r"\1", name)
        reason = "Matches no catalogue part (imported, saved by you or designed here)."
    if lens.coating is not None:
        reason += f" You gave its coating as: {lens_coating.coating_text(lens, catalog)}."

    key = (
        "lens",
        reason,
        name,
        size,
        lens.semi_aperture,
        lens.paraxial_focal_length_mm,
        lens.objective,
        # The same either way round, as a lens from a ZMX file has no way round of its own.
        frozenset(map(_glass_shape, (lens.surfaces, flipped_prescription(lens.surfaces)))),
    )
    rows.add_other(
        key,
        (index,),
        description=name,
        focal_length_mm=focal_mm,
        size=size,
        glass=glass,
        reason=reason,
    )


def _has_cube_of(state: OpticalState, plate: PlacedLens) -> bool:
    """True if the cube that comes with a variable beam splitter's plate is on the bench too."""
    return plate.assembly_id is not None and any(
        lens.cube is not None
        and lens.assembly_id == plate.assembly_id
        and lens.part_number == plate.part_number
        for lens in state.lenses
    )


def _glass_shape(surfaces: list[LensSurface]) -> tuple:
    """What makes two lenses the same piece of glass: each surface's numbers, without rounding
    noise, and its material."""

    def rounded(value: float | None) -> str:
        return "" if value is None else f"{value + 0.0:.9g}"  # + 0.0: no "-0"

    return tuple(
        (
            "flat" if math.isinf(surface.radius) else rounded(surface.radius),
            rounded(surface.thickness_after),
            surface.material_after.lower(),
            rounded(surface.conic),
            tuple(map(rounded, surface.aspheric_coefficients)),
            rounded(surface.semi_aperture_mm),
            surface.is_cylinder,
        )
        for surface in surfaces
    )


def _add_catalogue_part(rows: _Collector, entry: CatalogEntry, index: int) -> None:
    supplier, part_number = entry.vendor, entry.part_number
    if cousa.is_cousa(part_number):  # the same objective as its black box, so one product
        supplier, part_number = cousa.MAKER, cousa.SHORT_NAME
    if entry.vendor == whitebox.VENDOR_NAME:
        for maker in BLACK_BOX_MAKERS:
            if part_number.startswith(maker + " "):
                supplier, part_number = maker, part_number.removeprefix(maker + " ")
    shown = printed_number(supplier, part_number)
    rows.add_order(
        (supplier, part_number),
        (index,),
        supplier=supplier,
        part_number=shown,
        catalogue_number=entry.part_number,
        description=_entry_description(entry),
        link=link_for(supplier, shown),
        discontinued=entry.discontinued,
    )


def _add_polarisation_part(rows: _Collector, part: PolarisationPart, index: int) -> None:
    """A wave plate, polariser or polarising cube (#592)."""
    rows.add_order(
        (part.vendor, part.part_number),
        (index,),
        supplier=part.vendor,
        part_number=part.order_text,
        catalogue_number=part.part_number,
        description=part.description,
        link=link_for(part.vendor, part.part_number),
        discontinued=False,
    )


def _entry_description(entry: CatalogEntry) -> str:
    """E.g. "Achromatic doublet, f = 200 mm, Ø50.8 mm, A: 400-700 nm"."""
    if entry.rectangle_mm is not None:
        size = f"{entry.rectangle_mm[0]:g} x {entry.rectangle_mm[1]:g} mm"
    else:
        size = f"Ø{entry.outside_diameter_mm or 2.0 * entry.semi_aperture:g} mm"
    words = [FAMILY_NAMES.get(entry.family, entry.family)]
    if math.isfinite(entry.focal_length) and entry.focal_length != 0.0:
        words.append(f"f = {entry.focal_length:.4g} mm")
    words += [size, "" if entry.coating == COATING_NOT_STATED else entry.coating]
    return ", ".join(word for word in words if word)


def _capitalised(description: str) -> str:
    """With a capital first letter; the rest as it is ("SiPM" stays)."""
    return description[:1].upper() + description[1:]


def _lens_size_text(lens: PlacedLens) -> str:
    if lens.rectangle_mm is not None:
        return f"{lens.rectangle_mm[0]:g} x {lens.rectangle_mm[1]:g} mm"
    return f"Ø{2.0 * lens.outside_semi_diameter_mm:g} mm"


def _glasses(lens: PlacedLens) -> str:
    """The glasses of the lens front to back, e.g. "N-BK7 + N-SF5"."""
    materials = [
        material_label(surface.material_after)
        for surface in lens.surfaces
        if surface.material_after.lower() != "air"
    ]
    return " + ".join(materials)


def _lens_focal_length_mm(state: OpticalState, lens: PlacedLens) -> float | None:
    """At the selected field's wavelength, as the bench viewer shows it; None for a plate."""
    if lens.window is not None:
        return None
    focal_mm = replacement.focal_length_mm(lens, state.selected_field.wavelength_nm)
    return focal_mm if math.isfinite(focal_mm) else None


class _DiodeWindows:
    """Which plates are the laser diode's window out of the file of a collimating asphere.

    Finding the window in a catalogue lens's file takes about 10 ms, so it is done once for each
    kind of lens.
    """

    def __init__(self, state: OpticalState, catalog: LensCatalog) -> None:
        self.state = state
        self.catalog = catalog
        self._window_of_part: dict[tuple[str, str], WindowSpec | None] = {}

    def has(self, plate: PlacedLens) -> bool:
        """True if the plate is the window of an asphere it is assembled with."""
        return plate.assembly_id is not None and any(
            self._window_of(lens.vendor, lens.part_number) == plate.window
            for lens in self.state.lenses
            if lens.assembly_id == plate.assembly_id and lens.vendor is not None
        )

    def _window_of(self, vendor: str, part_number: str) -> WindowSpec | None:
        key = (vendor, part_number)
        if key not in self._window_of_part:
            entry = self.catalog.get(part_number, vendor)
            window = None if entry is None else diode_windows.diode_window(entry)
            self._window_of_part[key] = None if window is None else window.spec
        return self._window_of_part[key]


# -------------------------------------------------------------------------------- mirrors


def _add_mirror(rows: _Collector, catalog: LensCatalog, index: int, mirror: PlacedMirror) -> None:
    part = mirror.oap_part
    if part is not None:
        entry = catalog.get(part.part_number, part.vendor)
        if entry is not None:
            _add_catalogue_part(rows, entry, index)
            return

    focal_mm = mirror.focal_length_mm if mirror.is_curved else None
    size = mirror_size_text(mirror)
    name = mirror.usual_name
    if part is not None:
        reason = f"Recorded as {part.vendor} {part.part_number}, which is not in the catalogue."
    elif mirror.scan is not None:
        reason = "A scanning mirror of no catalogue scanner."
    else:
        reason = "A mirror given only by its size and shape."
    rows.add_other(
        ("mirror", reason, name, size, mirror.radius_mm, mirror.conic),
        (index,),
        description=name,
        focal_length_mm=focal_mm,
        size=size,
        glass="",
        reason=reason,
    )


def _add_scanners(
    rows: _Collector, mirrors_of_part: dict[tuple[str, str], list[tuple[int, int]]]
) -> None:
    """One unit for each first mirror, or second if there are more of those: a pair is one."""
    catalogue = scanners.load_scanners()
    for (maker, part_number), mirrors in mirrors_of_part.items():
        entry = catalogue.get(part_number)
        numbers = [number for _, number in mirrors]
        units = max(numbers.count(number) for number in set(numbers))
        indices = tuple(index for index, _ in mirrors)
        for unit in range(units):
            rows.add_order(
                (maker, part_number),
                indices if unit == 0 else (),
                supplier=maker,
                part_number=part_number,
                catalogue_number=part_number,
                description="Scanner" if entry is None else _capitalised(entry.description),
                link=link_for(maker, part_number),
            )


def _add_expander_group(
    rows: _Collector, state: OpticalState, index: int, group: PlacedLens
) -> None:
    """A beam expander, bought as one part, from the two groups it is on the bench (#628): counted
    at its input group, or at an output group that has none in front of it."""
    expander = whitebox.expander_of(group.black_box)
    assert expander is not None
    input_group, output_group = whitebox.expander_groups(expander)

    def holds(place: int, name: str) -> bool:
        if not 0 <= place < len(state.elements):
            return False
        element = state.elements[place]
        return isinstance(element, PlacedLens) and element.black_box == name

    if group.black_box == output_group and holds(index - 1, input_group):
        return
    has_output = group.black_box == input_group and holds(index + 1, output_group)
    supplier, _, part_number = expander.partition(" ")
    rows.add_order(
        (supplier, part_number),
        (index, index + 1) if has_output else (index,),
        supplier=supplier,
        part_number=part_number,
        catalogue_number=part_number,
        description="Beam expander with a focus ring",
        link=link_for(supplier, part_number),
    )


def _add_cage_cubes(
    rows: _Collector, sections_of_part: dict[str, list[tuple[int, PlacedCubeSection]]]
) -> None:
    """A cube has a section in front of its centre and one behind it: count the cubes."""
    for part_number, sections in sections_of_part.items():
        fronts = sum(section.from_mm == 0.0 for _, section in sections)
        indices = tuple(index for index, _ in sections)
        for unit in range(max(fronts, len(sections) - fronts)):
            rows.add_order(
                (CAGE_CUBE_SUPPLIER, part_number),
                indices if unit == 0 else (),
                supplier=CAGE_CUBE_SUPPLIER,
                part_number=part_number,
                catalogue_number=part_number,
                description=f"Cage cube, {load_part(part_number).cage}",
                link=link_for(CAGE_CUBE_SUPPLIER, part_number),
            )


def _cage_cube_of(state: OpticalState, assembly_id: int | None) -> Instrument | None:
    """The cage cube this assembly is; None if it is another assembly, or none."""
    instrument = None if assembly_id is None else state.instruments.get(assembly_id)
    is_cube = instrument is not None and instrument.kind == cage_cubes.KIND_NAME
    return instrument if is_cube else None


def _tunable_lens_of(state: OpticalState, assembly_id: int | None) -> Instrument | None:
    """The custom tunable lens this assembly is; None if it is another assembly, or none."""
    instrument = None if assembly_id is None else state.instruments.get(assembly_id)
    is_tunable = instrument is not None and instrument.kind == tunable_lens.KIND_NAME
    return instrument if is_tunable else None


def _add_tunable_lens(
    rows: _Collector, state: OpticalState, tunable: Instrument, index: int
) -> None:
    """A custom tunable lens, one part, counted at the first of its two elements."""
    members = assembly_indices(state, index)
    if index != members[0]:
        return
    inputs = tunable.inputs
    # Two set to different powers, or turned round, are the same part.
    settings = {key: value for key, value in inputs.items() if key not in ("power_dpt", "facing")}
    rows.add_other(
        ("tunable lens", tuple(sorted(settings.items()))),
        tuple(members),
        description=f"Tunable lens, {tunable_lens.range_text(inputs)}",
        focal_length_mm=None,
        size=f"Ø{float(inputs['diameter_mm']):g} mm",
        glass="",
        reason="A generic tunable lens designed here: choose a real one.",
    )


def _add_cage_cube_optic(rows: _Collector, cube: Instrument, index: int) -> None:
    """The mirror or dichroic in a cage cube, in the size the cube takes: what is traced is wider
    where the cube's bore is (``cage_cubes.build``)."""
    part_number, insert = str(cube.inputs["part"]), cube.inputs["insert"]
    width_mm, length_mm, _thickness_mm = load_part(part_number).optic_mm
    is_round = width_mm == length_mm  # as ``cage_cubes.build`` takes it
    size = f"Ø{width_mm:g} mm" if is_round else f"{width_mm:g} x {length_mm:g} mm"
    glass = ""
    if insert == cage_cubes.DICHROIC_PASSES:
        size += f", {float(cube.inputs['dichroic_thickness_mm']):g} mm thick"
        glass = cage_cubes.DICHROIC_GLASS
    name = "Fold mirror" if insert == cage_cubes.MIRROR else "Dichroic"
    rows.add_other(
        ("cage cube optic", part_number, name, size),
        (index,),
        description=name,
        focal_length_mm=None,
        size=size,
        glass=glass,
        reason=f"The optic in the {part_number}, given only by its size.",
    )


# -------------------------------------------------------------------------------- detector


def _add_detector(orders: list[OrderRow], others: list[OtherRow], state: OpticalState) -> None:
    """The sensor on the image plane, which is no element of the bench."""
    detector = state.detector
    if detector is None:
        return
    part = detector_parts.part_of(detector)
    if part is None or detector.part_number is None:
        others.append(
            OtherRow(
                quantity=1,
                description="Detector",
                elements=(),
                focal_length_mm=None,
                size=detector.size_text,
                glass="",
                reason="A custom detector, with no part number.",
            )
        )
        return
    orders.append(
        OrderRow(
            quantity=1,
            supplier=part.maker,
            part_number=part.part_number,
            catalogue_number=part.part_number,
            description=_capitalised(part.description),
            elements=(),
            link=link_for(part.maker, part.part_number),
        )
    )


def element_texts(elements: tuple[int, ...]) -> str:
    """The element numbers as shown in a list, e.g. "0, 3"; "detector" for the detector, which is
    no element."""
    return ", ".join(map(str, elements)) if elements else "detector"


# ---------------------------------------------------------------------------- as a table


def order_notes(row: OrderRow) -> str:
    """What to know before ordering: "Discontinued", and what replaces it if that is known."""
    notes = ["Discontinued"] if row.discontinued else []
    if row.replacement is not None:
        notes.append(f"now sold: {row.replacement}")
    return ", ".join(notes)


def other_details(row: OtherRow) -> str:
    """What is known of a part that cannot be ordered, e.g. "f = 100 mm, Ø50.8 mm"."""
    focal = "" if row.focal_length_mm is None else f"f = {row.focal_length_mm:.4g} mm"
    return ", ".join(word for word in (focal, row.size, row.glass) if word)


def table_rows(parts: PartsList) -> list[list[str]]:
    """The list as rows of cells: ``COLUMNS``, the parts to order, then, after a blank row and a
    heading, those not to be ordered."""
    rows = [list(COLUMNS)]
    for order in parts.to_order:
        rows.append(
            [
                str(order.quantity),
                order.supplier,
                order.part_number,
                order.description,
                element_texts(order.elements),
                order_notes(order),
                order.link or "",
            ]
        )
    if parts.not_to_order:
        rows += [[], [OTHER_HEADING]]
    for other in parts.not_to_order:
        details = ", ".join(word for word in (other.description, other_details(other)) if word)
        rows.append(
            [str(other.quantity), "", "", details, element_texts(other.elements), other.reason, ""]
        )
    return rows


def tab_separated_text(parts: PartsList) -> str:
    """The list for the clipboard: pasted into a spreadsheet, each cell goes to its own."""
    rows = ([_pasted(" ".join(cell.split())) for cell in row] for row in table_rows(parts))
    return "".join("\t".join(row) + "\n" for row in rows)


def csv_text(parts: PartsList) -> str:
    """The list as comma-separated text, quoted where needed (save it as "utf-8-sig", with a
    byte order mark, so that Excel reads it)."""
    text = io.StringIO()
    csv.writer(text).writerows([_as_text(cell) for cell in row] for row in table_rows(parts))
    return text.getvalue()


def _pasted(cell: str) -> str:
    """The cell as a spreadsheet reads it back from the clipboard: one that starts with a quote
    would take in the cells after it, so it is quoted."""
    if cell.startswith('"'):
        return '"' + cell.replace('"', '""') + '"'
    return _as_text(cell)


def _as_text(cell: str) -> str:
    """The cell, with an apostrophe in front if a spreadsheet would run it as a formula: that
    makes it text."""
    return f"'{cell}" if cell.lstrip().startswith(FORMULA_STARTS) else cell
