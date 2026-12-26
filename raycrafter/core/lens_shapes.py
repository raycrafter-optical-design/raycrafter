"""The table of lens shapes: every different lens of the catalogue once, for searching it (#593).

Most catalogue lenses are sold with several coatings, which change no ray. ``lens_shape_table``
lists each optical shape once, as a ``LensShape`` with every part that has it. A search asks the
table which shapes suit it (``LensShapeTable.choose``: kind, supplier, focal length, diameter,
wavelengths) and gets the best part of each, with what its glass and coating pass. The numbers to
trace many of them at once are ``lens_shape_arrays.surface_arrays``.

**Same shape.** Two parts have one shape if their radii, conic constants, aspheric terms,
thicknesses, clear and outer diameters are equal to ``SAME_DIGITS`` significant digits and their
glasses have the same names. Vendors' files of one lens may differ beyond
the tenth digit (rounding), and the next difference is in the seventh, so any number of digits from 7
to 10 gives the same table. The distance behind the last surface is the file's image distance, not part of the shape.
A lens is in the table as its vendor's file has it; turned round it is the same entry, traced
with ``turned``. A laser diode's window in a collimating asphere's file is left out, as when the
lens is replaced (``diode_windows``).

**Wavelengths.** A glass is not used outside the range of its dispersion formula: silicon has no
index at 555 nm, where it is opaque. Many glasses have no absorption data (fused silica, and B270,
which in truth absorbs below about 420 nm). They are taken to absorb nothing, as in
``transmission``, and the shapes are marked (``LensChoice.absorption_unknown``), so that a result
can say so (``LensShape.glasses_without_absorption``). So are shapes whose only suitable parts have a coating with
no known range (``LensChoice.coating_unknown``), taken as uncoated.

Mirrors are not in the table. Black boxes, cylinders and rectangular lenses are, but are never
chosen: they have no surfaces of revolution to trace.

It has no Qt code.

Example
-------
>>> from raycrafter.core.lens_shapes import lens_shape_table
>>> table = lens_shape_table()
>>> choice = table.choose([555.0], focal_length_ranges_mm=[(15.5, 16.5)], vendors=["Thorlabs"])
>>> "ACL25416U-A" in [part.part_number for part in choice.parts]
True
"""

from __future__ import annotations

import functools
import math
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.diode_windows import may_have_diode_window, split_diode_window
from raycrafter.core.glass_path import (
    AIR,
    GlassPiece,
    absorption_data,
    absorption_range_nm,
    dispersion_range_nm,
    refractive_index,
)
from raycrafter.core.lens_file_reader import read_lens_surfaces
from raycrafter.core.placement import black_box_surfaces
from raycrafter.core.prescription import LensSurface, flipped_prescription
from raycrafter.core.transmission import (
    ABSORPTION_MARGIN,
    fresnel_reflectance,
    internal_transmission,
)
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.catalog import (
    ACHROMATIC_TRIPLETS,
    ACHROMATS,
    AIR_SPACED_DOUBLETS,
    ASPHERES,
    SPHERICAL_LENSES,
    UNCOATED,
    CatalogEntry,
    LensCatalog,
)
from raycrafter.lenscatalog.vendors import load_catalog

SAME_DIGITS = 8  # significant digits to which two parts of one shape agree
ABSORPTION_SAMPLES = 100  # wavelengths at which a glass's absorption data are looked at
# The kinds of lens a search uses unless told otherwise: single parts, made to be combined.
USUAL_KINDS = (
    SPHERICAL_LENSES,
    ASPHERES,
    ACHROMATS,
    AIR_SPACED_DOUBLETS,
    ACHROMATIC_TRIPLETS,
)

# Why ``LensShapeTable.choose`` left a shape out
OTHER_KIND = "another kind of lens"
NOT_TRACEABLE = "a black box, a cylinder or a rectangular lens"
OTHER_VENDOR = "another supplier"
FOCAL_LENGTH_OUTSIDE = "focal length outside the range"
DIAMETER_OUTSIDE = "diameter outside the range"
NO_INDEX = "a glass has no refractive index at a wavelength"
OTHER_COATING = "coated for other wavelengths"
COATING_UNKNOWN = "coated, but the coating's range is not known"
NO_LONGER_SOLD = "no longer sold"


@dataclass(frozen=True, eq=False)
class LensShape:
    """One optical shape, and every catalogue part that has it.

    Attributes
    ----------
    surfaces : tuple of LensSurface
        Front to back, as in the vendor's file. The last one's ``thickness_after`` is 0. Shared:
        never change one.
    clear_diameter_mm, outer_diameter_mm : float
        What passes light (a surface of a complete design may have less,
        ``surface_semi_diameters_mm``) and the glass (``CatalogEntry.outer_diameter_mm``).
    parts : tuple of CatalogEntry
        The parts, in the catalogue's order, with their supplier and coating.
    """

    surfaces: tuple[LensSurface, ...]
    clear_diameter_mm: float
    outer_diameter_mm: float
    parts: tuple[CatalogEntry, ...]

    @property
    def kind(self) -> str:
        """The catalogue's category, e.g. ``ACHROMATS`` (the first part's)."""
        return self.parts[0].category

    @property
    def focal_length_mm(self) -> float:
        """The focal length the vendor gives (the first part's; a few coated for other
        wavelengths are listed with one up to 4 % different)."""
        return self.parts[0].focal_length

    @property
    def glasses(self) -> tuple[str, ...]:
        """What is between each two surfaces, front to back: a glass, or ``"air"``."""
        return tuple(surface.material_after for surface in self.surfaces[:-1])

    @property
    def surface_semi_diameters_mm(self) -> tuple[float, ...]:
        """Half the clear diameter of each surface."""
        whole_mm = 0.5 * self.clear_diameter_mm
        own_mm = (surface.semi_aperture_mm for surface in self.surfaces)
        return tuple(whole_mm if each is None else each for each in own_mm)

    @property
    def is_traceable(self) -> bool:
        """True for a round lens of known surfaces: no black box, cylinder or rectangle."""
        entry = self.parts[0]
        return (
            entry.vendor != whitebox.VENDOR_NAME
            and entry.rectangle_mm is None
            and not any(surface.is_cylinder for surface in self.surfaces)
        )

    def glasses_without_absorption(self, wavelengths_nm: Sequence[float]) -> tuple[str, ...]:
        """Its glasses whose absorption is not known at all these wavelengths."""
        wavelengths = np.asarray(wavelengths_nm, dtype=float)
        glasses = dict.fromkeys(self.glasses)
        return tuple(each for each in glasses if not has_absorption_data(each, wavelengths))

    @functools.cached_property
    def is_symmetric(self) -> bool:
        """True if it is the same lens turned round, which then need not be tried."""
        there = _shape_key(self.surfaces, self.surface_semi_diameters_mm)
        back = _shape_key(_turned(self.surfaces), self.surface_semi_diameters_mm[::-1])
        return there == back


@dataclass(frozen=True, eq=False)
class LensChoice:
    """The shapes that suit a search, and the best part of each (``LensShapeTable.choose``).

    The arrays and ``parts`` have one entry for each chosen shape.

    Attributes
    ----------
    shapes : numpy.ndarray of int
        Their numbers in the table.
    parts : tuple of CatalogEntry
        The part to buy: of those asked for whose coating suits all the wavelengths, the one that
        passes most at its worst wavelength (of equals, one still sold). Only if there is none,
        one whose coating's range is not known.
    transmission : numpy.ndarray
        (shapes, wavelengths): the share of the light that part passes along the axis, by its
        surfaces and its glass, as ``transmission.compute_transmission`` has it.
    coating_unknown, absorption_unknown : numpy.ndarray of bool
        True where ``transmission`` rests on a guess: the part's coating has no known range (it
        is taken as uncoated), or a glass has no absorption data (it is taken as clear).
    left_out : dict of str to numpy.ndarray
        The numbers of all the other shapes, by the first reason that applied.
    """

    shapes: np.ndarray
    parts: tuple[CatalogEntry, ...]
    transmission: np.ndarray
    coating_unknown: np.ndarray
    absorption_unknown: np.ndarray
    left_out: dict[str, np.ndarray]


class LensShapeTable:
    """Every different lens of a catalogue, once (see the module docstring).

    Parameters
    ----------
    catalog : LensCatalog
        The catalogue. For RayCrafter's own use ``lens_shape_table``, which reads it only once.

    Attributes
    ----------
    shapes : tuple of LensShape
        In the catalogue's order. A shape is known by its number here.
    """

    def __init__(self, catalog: LensCatalog) -> None:
        self.shapes = _shapes_of(catalog)
        self._number_of_part = {
            (part.vendor, part.part_number): number
            for number, shape in enumerate(self.shapes)
            for part in shape.parts
        }

    def number_of(self, part: CatalogEntry) -> int:
        """The number of the shape this catalogue lens has; KeyError for a mirror."""
        return self._number_of_part[part.vendor, part.part_number]

    def choose(
        self,
        wavelengths_nm: Sequence[float],
        *,
        kinds: Collection[str] = USUAL_KINDS,
        vendors: Collection[str] | None = None,
        focal_length_ranges_mm: Sequence[tuple[float, float]] | None = None,
        diameter_range_mm: tuple[float, float] | None = None,
        allow_unknown_coating: bool = True,
        allow_discontinued: bool = False,
    ) -> LensChoice:
        """The shapes that suit a search at these wavelengths, and the best part of each.

        Parameters
        ----------
        wavelengths_nm : sequence of float
            All of them must suit a part.
        kinds : collection of str
            Which categories (``lenscatalog.catalog``, e.g. ``ACHROMATS``).
        vendors : collection of str, optional
            Which suppliers' parts, by their full names; all if left out.
        focal_length_ranges_mm : sequence of (float, float), optional
            The focal length must lie in one of these, with its sign:
            ``[(-200, -50), (50, 200)]`` takes both signs.
        diameter_range_mm : (float, float), optional
            For the outer diameter.
        allow_unknown_coating : bool
            False to leave out the shapes that are otherwise marked ``coating_unknown``.
        allow_discontinued : bool
            True to take a part that is no longer sold too, where no sold one passes as much.

        Raises
        ------
        ValueError
            If no wavelength is given.
        """
        wavelengths = np.atleast_1d(np.asarray(wavelengths_nm, dtype=float))
        if wavelengths.size == 0:
            raise ValueError("Choosing lenses needs at least one wavelength")
        glasses = _GlassesAt(wavelengths)

        def suits(part: CatalogEntry) -> str:
            """Why this part is not wanted; empty if it is."""
            if part.category not in kinds:
                return OTHER_KIND
            if vendors is not None and part.vendor not in vendors:
                return OTHER_VENDOR
            if focal_length_ranges_mm is not None and not any(
                low <= part.focal_length <= high for low, high in focal_length_ranges_mm
            ):
                return FOCAL_LENGTH_OUTSIDE
            if diameter_range_mm is not None and not (
                diameter_range_mm[0] <= part.outer_diameter_mm <= diameter_range_mm[1]
            ):
                return DIAMETER_OUTSIDE
            if part.discontinued and not allow_discontinued:
                return NO_LONGER_SOLD
            return ""

        numbers, best_parts, passed, coating_unknown, absorption_unknown = [], [], [], [], []
        left_out: dict[str, list[int]] = {}
        for number, shape in enumerate(self.shapes):
            reasons = [suits(part) for part in shape.parts]
            wanted = [part for part, reason in zip(shape.parts, reasons) if not reason]
            known = [part for part in wanted if part.suits_wavelengths(wavelengths)]
            unknown = [part for part in wanted if has_unknown_coating(part)]
            if not wanted:
                reason = NO_LONGER_SOLD if NO_LONGER_SOLD in reasons else reasons[0]
            elif not shape.is_traceable:
                reason = NOT_TRACEABLE
            elif not all(glasses.has_index(glass) for glass in shape.glasses):
                reason = NO_INDEX
            elif not known and not unknown:
                reason = OTHER_COATING
            elif not known and not allow_unknown_coating:
                reason = COATING_UNKNOWN
            else:
                reason = ""
            if reason:
                left_out.setdefault(reason, []).append(number)
                continue

            candidates = known or unknown
            transmissions = _transmissions(shape, candidates, glasses)
            best = max(
                range(len(candidates)),
                key=lambda each: (transmissions[each].min(), not candidates[each].discontinued),
            )
            numbers.append(number)
            best_parts.append(candidates[best])
            passed.append(transmissions[best])
            coating_unknown.append(not known)
            absorption_unknown.append(
                not all(glasses.has_absorption(glass) for glass in shape.glasses)
            )
        return LensChoice(
            shapes=np.array(numbers, dtype=int),
            parts=tuple(best_parts),
            transmission=np.array(passed).reshape(len(numbers), wavelengths.size),
            coating_unknown=np.array(coating_unknown, dtype=bool),
            absorption_unknown=np.array(absorption_unknown, dtype=bool),
            left_out={reason: np.array(each) for reason, each in left_out.items()},
        )


@functools.cache
def lens_shape_table() -> LensShapeTable:
    """The table of RayCrafter's own catalogue, made the first time it is asked for (some
    seconds) and then shared."""
    return LensShapeTable(load_catalog())


def has_unknown_coating(part: CatalogEntry) -> bool:
    """True for a part that is not known to be uncoated and whose coating has no known range:
    ``CatalogEntry.suits_wavelengths`` is False for it at every wavelength."""
    return part.coating != UNCOATED and part.coating_range_nm is None and not part.is_mirror


# --------------------------------------------------------------------- making the table


def _shapes_of(catalog: LensCatalog) -> tuple[LensShape, ...]:
    """Every different shape of the catalogue's lenses."""
    found: dict[tuple, tuple[tuple[LensSurface, ...], list[CatalogEntry]]] = {}
    for entry in catalog.values():
        if entry.is_mirror:
            continue
        surfaces = _surfaces_of(entry)
        semi_diameters_mm = [surface.semi_aperture_mm for surface in surfaces]
        is_black_box = entry.vendor == whitebox.VENDOR_NAME
        key = (
            _shape_key(surfaces, semi_diameters_mm),
            _rounded(entry.clear_diameter_mm),
            _rounded(entry.outer_diameter_mm),
            entry.rectangle_mm,
            entry.part_number if is_black_box else None,
        )
        found.setdefault(key, (surfaces, []))[1].append(entry)
    return tuple(
        LensShape(surfaces, parts[0].clear_diameter_mm, parts[0].outer_diameter_mm, tuple(parts))
        for surfaces, parts in found.values()
    )


def _surfaces_of(entry: CatalogEntry) -> tuple[LensSurface, ...]:
    """A catalogue lens's surfaces, as ``placement.make_lens`` places them."""
    if entry.vendor == whitebox.VENDOR_NAME:
        return tuple(black_box_surfaces(entry.part_number))
    surfaces = read_lens_surfaces(entry.zmx_text, entry.per_surface_apertures)
    window = split_diode_window(surfaces) if may_have_diode_window(entry) else None
    if window is not None:
        surfaces = window.lens_surfaces
    return (*surfaces[:-1], replace(surfaces[-1], thickness_after=0.0))


def _shape_key(surfaces: Iterable[LensSurface], semi_diameters_mm: Iterable[float | None]) -> tuple:
    """What is equal for two lenses of one shape."""
    return tuple(
        (
            _rounded(surface.radius),
            _rounded(surface.conic),
            tuple(_rounded(term) for term in surface.aspheric_coefficients),
            _rounded(surface.thickness_after),
            surface.material_after,
            surface.is_cylinder,
            surface.is_own_stop,
            None if semi_diameter_mm is None else _rounded(semi_diameter_mm),
        )
        for surface, semi_diameter_mm in zip(surfaces, semi_diameters_mm)
    )


def _rounded(value: float) -> float:
    """The number to ``SAME_DIGITS`` significant digits."""
    return float(f"{value:.{SAME_DIGITS - 1}e}")


def _turned(surfaces: Sequence[LensSurface]) -> list[LensSurface]:
    """The lens turned round, with every flat face's radius positive, as a file has it."""
    return [
        replace(surface, radius=math.inf) if math.isinf(surface.radius) else surface
        for surface in flipped_prescription(list(surfaces))
    ]


# --------------------------------------------------------------------- what glass and coatings pass


def has_absorption_data(glass: str, wavelengths_nm: np.ndarray) -> bool:
    """Whether a glass's absorption is known at all these wavelengths: within its data or a
    little beyond, as in ``transmission``. A table of nothing but zeros (B270's) says nothing."""
    if glass == AIR:
        return True
    limits = absorption_range_nm(glass)
    if limits is None or not _absorbs_somewhere(glass):
        return False
    shortest_nm = limits[0] * (1.0 - ABSORPTION_MARGIN)
    longest_nm = limits[1] * (1.0 + ABSORPTION_MARGIN)
    return bool(np.all((wavelengths_nm >= shortest_nm) & (wavelengths_nm <= longest_nm)))


@functools.cache
def _absorbs_somewhere(glass: str) -> bool:
    """False for a glass whose absorption data are zero at every wavelength."""
    limits = absorption_range_nm(glass)
    assert limits is not None  # asked only of a glass with data
    wavelengths_um = np.linspace(limits[0], limits[1], ABSORPTION_SAMPLES) * 1e-3
    return bool(np.any(np.asarray(absorption_data(glass).k(wavelengths_um)) > 0.0))


def absorption_per_mm(glass: str, wavelengths_nm: np.ndarray) -> np.ndarray:
    """The light left behind a length of the glass is exp(-this x length in mm), at each
    wavelength; 0 where the absorption is not known."""
    if glass == AIR:
        return np.zeros_like(wavelengths_nm)
    with np.errstate(divide="ignore"):  # infinite for a glass that lets nothing through 1 mm
        return -np.log(internal_transmission(GlassPiece(0, "", glass, 1.0), wavelengths_nm))


class _GlassesAt:
    """What is known of each glass at a set of wavelengths, looked up once per glass."""

    def __init__(self, wavelengths_nm: np.ndarray) -> None:
        self.wavelengths_nm = wavelengths_nm
        self.index = functools.cache(lambda glass: refractive_index(glass, wavelengths_nm))
        self.absorption = functools.cache(lambda glass: absorption_per_mm(glass, wavelengths_nm))
        self.has_absorption = functools.cache(
            lambda glass: has_absorption_data(glass, wavelengths_nm)
        )
        self.has_index = functools.cache(self._has_index)

    def _has_index(self, glass: str) -> bool:
        """Whether all the wavelengths are in the range of the glass's dispersion formula (a
        model glass has none, and an estimated index at any wavelength)."""
        limits = None if glass == AIR else dispersion_range_nm(glass)
        if limits is None:
            return True
        return bool(np.all((self.wavelengths_nm >= limits[0]) & (self.wavelengths_nm <= limits[1])))


def _transmissions(
    shape: LensShape, parts: Sequence[CatalogEntry], glasses: _GlassesAt
) -> np.ndarray:
    """(parts, wavelengths): the share of light along the axis that each of these parts of the
    shape passes, worked out as ``transmission`` does, all wavelengths at once."""
    materials = (AIR, *shape.glasses, AIR)
    inside = np.ones_like(glasses.wavelengths_nm)  # what glass and cemented faces pass
    for surface in shape.surfaces[:-1]:
        absorption = glasses.absorption(surface.material_after)
        inside = inside * np.exp(-absorption * surface.thickness_after)
    bare_faces = []  # the bare reflectance of each face in air, which a coating changes
    for before, after in zip(materials[:-1], materials[1:]):
        reflectance = fresnel_reflectance(glasses.index(before), glasses.index(after))
        if AIR in (before, after):
            if before != after:
                bare_faces.append(reflectance)
        else:
            inside = inside * (1.0 - reflectance)

    bare = np.array(bare_faces)
    passed = []
    for part in parts:
        coated = [part.coating_reflectance(each) for each in glasses.wavelengths_nm]
        coated = np.array([np.nan if each is None else each for each in coated])
        reflected = np.where(np.isnan(coated), bare, coated)
        passed.append(inside * np.prod(1.0 - reflected, axis=0))
    return np.array(passed)
