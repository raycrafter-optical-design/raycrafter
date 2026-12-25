"""What of a Zemax file's lenses and glasses is in RayCrafter's catalogues.

Glasses (``material_name``): the glass after each surface is air, one of RayCrafter's own
materials (``zmx_export``'s fit of it), a model glass named by its numbers, or a catalogue glass
of the name the file gives, looked up in the catalogues the file lists (``read_catalogues``,
``catalogue_glass_name``).

Lenses (``match_catalogue``): a run of glass surfaces is the catalogue lens with the same
prescription and clear apertures, in either orientation, if there is one; otherwise the importer
makes an "Imported lens" of it (``zmx_import_lenses``). A part's coated variants share its
prescription, so the part a surface's comment names, as the vendors' files and ``zmx_export``'s
do, is tried first (#508). A curved mirror is the part its comments name, if its shape is that
part's (``name_catalogue_mirror``, #497, #534).

Split from ``zmx_import`` (#380) to keep that module under 1000 lines. It has no Qt code.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from raycrafter.core import diode_windows
from raycrafter.core.glass_catalogues import (
    DEFAULT_CATALOGUES,
    find_glass,
    index_difference,
    read_catalogue,
    unknown_glass_message,
)
from raycrafter.core.materials import WATER, optiland_source
from raycrafter.core.oap_parts import part_of
from raycrafter.core.prescription import (
    LensSurface,
    flipped_prescription,
    model_glass_name,
    prescription_from_zmx_text,
)
from raycrafter.core.state import PlacedLens, PlacedMirror
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_import_surfaces import ClearAperture, SurfaceExtras
from raycrafter.core.zmx_media import ZEMAX_WATER_NAMES, named_material
from raycrafter.core.zmx_off_axis_mirror import LABEL_AND_PART
from raycrafter.lenscatalog.catalog import CatalogEntry, LensCatalog

RADIUS_TOLERANCE = 1e-6  # relative; radii match the catalogue when this close
ASPHERE_TOLERANCE = 1e-6  # as above, for conic constants and aspheric coefficients
THICKNESS_TOLERANCE_MM = 1e-3
SEMI_APERTURE_TOLERANCE_MM = 0.01
# A mirror's, or an off-axis parabola's parent's (the catalogue's are rounded to 1e-4 mm)
MIRROR_FOCAL_LENGTH_TOLERANCE_MM = 1e-3
OFF_AXIS_TOLERANCE_DEG = 0.05  # Edmund 36599's file has 89.97 degrees for its 90 (#533)


# ------------------------------------------------------------------------------- glasses


def material_name(
    surface,
    extras: SurfaceExtras,
    surface_number: int,
    notes: list[str],
    catalogues: tuple[str, ...] = (),
) -> str:
    """The glass after a surface, or "air".

    Air is any material with a refractive index of 1. A glass with a catalogue name keeps
    it, if the catalogues the file lists (``catalogues``) have it (``catalogue_glass_name``). A
    model glass (index, Abbe number and partial dispersion offset) is named by its numbers
    (``model_glass_name``), and the user is told so.

    Raises
    ------
    ZmxImportError
        For a glass with neither: one no catalogue has, or a model glass whose numbers
        describe no glass.
    """
    material = surface.material_post
    index = float(np.asarray(material.n(0.555)).ravel()[0])
    if abs(index - 1.0) < 1e-6:
        return "air"
    if extras.model_glass is not None:
        own_material = named_material(extras.named_material)
        if own_material is not None:  # zmx_export's fit of one of our own materials (#241)
            return own_material
        index_d, abbe_d, partial_offset = extras.model_glass
        try:
            model_name = model_glass_name(index_d, abbe_d, partial_offset=partial_offset)
        except ValueError as error:
            raise ZmxImportError(f"The glass after surface {surface_number}: {error}.") from error
        note = (
            f"The file has a model glass (index {index_d:g}, Abbe number {abbe_d:g}"
            + (f", partial dispersion offset {partial_offset:g}" if partial_offset else "")
            + "). Its index at other wavelengths follows Zemax's model glass formula."
        )
        if note not in notes:
            notes.append(note)
        return model_name
    name = extras.glass_name or getattr(material, "name", None)
    if not isinstance(name, str) or not name:
        raise ZmxImportError(
            f"The glass after surface {surface_number} has no catalogue name (an unknown glass?)."
        )
    return catalogue_glass_name(name, surface_number, catalogues, notes)


# Two catalogues' glasses of one name whose indices differ by more than this are not one glass.
# Makers' versions of one glass (BAF10) differ by about 1e-5; F2 of Schott and CDGM by 7e-3.
SAME_NAME_SAME_GLASS = 2e-4


def read_catalogues(names: tuple[str, ...], notes: list[str]) -> tuple[str, ...]:
    """The file's catalogues, a renamed one of a maker read as the maker's (``read_catalogue``,
    #358), with a note for each."""
    read = []
    for name in names:
        maker = read_catalogue(name)
        if maker != name:
            note = f"The file's catalogue {name} was read as {maker}."
            if note not in notes:
                notes.append(note)
        if maker not in read:
            read.append(maker)
    return tuple(read)


def catalogue_glass_name(
    name: str, surface_number: int, catalogues: tuple[str, ...], notes: list[str]
) -> str:
    """The name of a glass the file names, as its catalogue spells it, if RayCrafter has the
    glass of this exact name in the file's catalogues (``glass_catalogues``).

    The bench keeps only the name, and finds it in ``DEFAULT_CATALOGUES`` order. A glass whose
    name means another glass there than in the file's order is refused too (#213), and one whose
    data differ a little (another maker's version of it) is said to (``notes``).

    Raises
    ------
    ZmxImportError
        If no catalogue the file lists has the glass, or the bench would read the name as
        another glass.
    """
    if name.upper() in ZEMAX_WATER_NAMES:
        return WATER
    if optiland_source(name) is not None:
        return name.upper()  # glycerol, oils, ...: data RayCrafter chose, whatever the catalogues
    searched = catalogues or DEFAULT_CATALOGUES
    found = find_glass(name, searched)
    if found is None:
        raise ZmxImportError(f"Surface {surface_number}: {unknown_glass_message(name, searched)}.")
    on_bench = find_glass(found.name)
    difference = 0.0 if on_bench is None else index_difference(found, on_bench)
    if on_bench is None or difference > SAME_NAME_SAME_GLASS:
        raise ZmxImportError(
            f"Surface {surface_number}: the glass {name} of the catalogue {found.catalogue} would "
            f"be read as the glass of that name in {on_bench.catalogue if on_bench else 'none'}, "
            "which has other data: a bench keeps only a glass's name, not its catalogue."
        )
    if difference > 1e-6:
        note = (
            f"The glass {found.name} is {found.catalogue}'s in the file; RayCrafter uses "
            f"{on_bench.catalogue}'s, whose index differs by up to {difference:.1e}."
        )
        if note not in notes:
            notes.append(note)
    return found.name


# -------------------------------------------------------------------------------- lenses


def match_catalogue(
    surfaces: list[LensSurface],
    apertures: list[ClearAperture | None],
    front_z: float,
    catalog: LensCatalog,
    rectangle_mm: tuple[float, float] | None = None,
    rotation_deg: float = 0.0,
    comments: Sequence[str] = (),
) -> PlacedLens | None:
    """The catalogue lens with this prescription, in either orientation, or None.

    Of several (coated variants of one lens), it is the one a surface's comment names
    (``comments``, front to back), else the first in the catalogue still sold, else the first
    discontinued one. A part a comment names
    whose prescription is another is not used.

    Only entries with the same curvatures (read cheaply from their ZMX text) are parsed and
    compared in full, since parsing every entry with Optiland would take seconds. The clear
    apertures must match too, surface by surface, where the file gives them. A rectangular
    lens (``rectangle_mm``, its width and height in its own x and y) matches an entry with that
    rectangle instead, and a cylinder only a cylinder (``_same_prescription``); the match is
    turned by ``rotation_deg`` as the file's lens is (#476).

    An entry's aperture may be another than its vendor's lens file gives (Thorlabs, #145). A file
    with either is that lens, and the lens keeps the file's: an import changes no design. Where
    the file gives none, the lens has its vendor's file's.
    """
    curvature_key = _curvature_key([surface.radius for surface in surfaces])
    known_apertures = [aperture.semi_aperture_mm for aperture in apertures if aperture]
    still_sold_first = sorted(catalog.items(), key=lambda item: item[1].discontinued)
    for part_number, entry in [*_named_entries(comments, catalog), *still_sold_first]:
        if not entry.zmx_text:
            continue  # a black box (``lenscatalog.whitebox``) has no prescription to match
        if _same_rectangle(entry.rectangle_mm, rectangle_mm):
            entry_rectangle_mm = entry.rectangle_mm
        elif _same_rectangle(entry.file_rectangle_mm, rectangle_mm) and rectangle_mm is not None:
            entry_rectangle_mm = entry.file_rectangle_mm
        else:
            continue
        if _catalogue_curvature_key(entry.zmx_text) != curvature_key:
            continue
        lens_apertures_mm = [entry.semi_aperture]
        if entry.file_semi_aperture is not None:
            lens_apertures_mm.insert(0, entry.file_semi_aperture)
        widest_mm = max(lens_apertures_mm) + SEMI_APERTURE_TOLERANCE_MM
        if rectangle_mm is None and any(aperture > widest_mm for aperture in known_apertures):
            continue  # no surface of the entry is this wide: not worth parsing it
        catalogue_surfaces = prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)
        diode_window = diode_windows.split_diode_window(catalogue_surfaces)
        if (
            diode_window is not None
            and entry.vendor in diode_windows.WINDOW_VENDORS
            and not entry.rectangle_mm
        ):
            # The lens alone: its window is a plate of its own (``diode_windows``, #144).
            catalogue_surfaces = diode_window.lens_surfaces
        for flipped in (False, True):
            oriented = flipped_prescription(catalogue_surfaces) if flipped else catalogue_surfaces
            if not _same_prescription(oriented, surfaces):
                continue
            if entry_rectangle_mm is not None:
                semi_aperture_mm = 0.5 * entry_rectangle_mm[1]  # half its height
            else:
                matching_mm = [
                    lens_aperture_mm
                    for lens_aperture_mm in lens_apertures_mm
                    if _same_apertures(oriented, apertures, lens_aperture_mm)
                ]
                if not matching_mm:
                    continue
                semi_aperture_mm = matching_mm[0]
            return PlacedLens(
                part_number=part_number,
                surfaces=catalogue_surfaces,
                semi_aperture=semi_aperture_mm,
                z=front_z,
                flipped=flipped,
                is_negative=entry.is_negative,
                vendor=entry.vendor,
                mount_type=entry.mount_type,
                rectangle_mm=entry_rectangle_mm,
                rotation_deg=rotation_deg,
            )
    return None


def name_catalogue_mirror(
    mirror: PlacedMirror, comments: Sequence[str], catalog: LensCatalog
) -> None:
    """Tag a curved mirror read from a file, on axis or off, as the catalogue part its comments
    name (#497, #534), if that part's shape and size are the file's; the part number is then
    taken out of its label. Call it only for a mirror whose size the file gives.

    Only a named part is used, never one that merely has the same shape: the vendors sell
    parts of one shape in several coatings, not all of which are in the catalogue.
    """
    for comment in comments:
        label, _, part_number = comment.rpartition(LABEL_AND_PART)
        for _name, entry in _named_entries([part_number], catalog):
            if entry.is_mirror and _same_mirror(entry, mirror):
                mirror.oap_part = part_of(entry)
                if comment == mirror.label:
                    mirror.label = label.strip()
                return


def _same_mirror(entry: CatalogEntry, mirror: PlacedMirror) -> bool:
    """True if a catalogue mirror has the focal length (an off-axis parabola's parent's), conic
    constant, off-axis angle and size of a curved mirror on the bench."""
    if entry.off_axis is not None:
        focal_length_mm, conic = entry.off_axis.parent_focal_length_mm, -1.0
        off_axis_deg = entry.off_axis.off_axis_deg
    else:
        assert entry.on_axis is not None
        focal_length_mm, conic, off_axis_deg = entry.focal_length, entry.on_axis.conic, 0.0
    assert mirror.radius_mm is not None
    return (
        abs(focal_length_mm - 0.5 * mirror.radius_mm) <= MIRROR_FOCAL_LENGTH_TOLERANCE_MM
        and abs(conic - mirror.conic) <= ASPHERE_TOLERANCE
        and abs(off_axis_deg - mirror.off_axis_deg) <= OFF_AXIS_TOLERANCE_DEG
        and abs(entry.semi_aperture - 0.5 * mirror.diameter_mm) <= SEMI_APERTURE_TOLERANCE_MM
    )


def _named_entries(comments: Sequence[str], catalog: LensCatalog) -> list[tuple[str, CatalogEntry]]:
    """The catalogue parts that surface comments name (a comment that is just the part number,
    in any case), in the order of the comments."""
    names = list(dict.fromkeys(comment.strip().upper() for comment in comments if comment.strip()))
    if not names:
        return []
    named = [item for item in catalog.items() if item[0].upper() in names]
    return sorted(named, key=lambda item: names.index(item[0].upper()))


def _same_rectangle(
    entry_mm: tuple[float, float] | None, found_mm: tuple[float, float] | None
) -> bool:
    """True if both are round (None), or both rectangles of the same width and height."""
    if entry_mm is None or found_mm is None:
        return entry_mm is None and found_mm is None
    return all(
        abs(entry - found) <= 2.0 * SEMI_APERTURE_TOLERANCE_MM
        for entry, found in zip(entry_mm, found_mm)
    )


def _same_apertures(
    expected: list[LensSurface], found: list[ClearAperture | None], lens_semi_aperture_mm: float
) -> bool:
    """True if every aperture the file gives is that of the catalogue surface it is on."""
    for surface, aperture in zip(expected, found):
        if aperture is None:
            continue
        own_mm = surface.semi_aperture_mm
        expected_mm = lens_semi_aperture_mm if own_mm is None else own_mm
        if abs(aperture.semi_aperture_mm - expected_mm) > SEMI_APERTURE_TOLERANCE_MM:
            return False
    return True


def _curvature_key(radii: list[float]) -> tuple[float, ...]:
    """Sorted magnitudes of the non-zero curvatures (1/mm), rounded so tiny errors match."""
    curvatures = [abs(1.0 / radius) for radius in radii if np.isfinite(radius) and radius != 0]
    return tuple(sorted(round(curvature, 7) for curvature in curvatures))


_CURV_PATTERN = re.compile(r"^\s*CURV\s+(\S+)", re.MULTILINE)
_EVEN_ASPHERE_PATTERN = re.compile(r"^\s*TYPE\s+EVENASPH\b", re.MULTILINE)
_R_SQUARED_PATTERN = re.compile(r"^\s*PARM\s+1\s+(\S+)", re.MULTILINE)


@lru_cache(maxsize=None)
def _catalogue_curvature_key(zmx_text: str) -> tuple[float, ...]:
    """The curvature key of a catalogue ZMX text, from its CURV lines (cached per text).

    The object and image surfaces are left out. A flat even asphere with an r^2 term is read as
    the parabola of curvature 2 a_1
    (``prescription.flat_base_as_parabola``), as the bench reads it.
    """
    curvatures = []
    # From the first surface after the object to the last before the image: those two are no
    # lens's (68117's file has a curved image surface).
    for block in re.split(r"(?m)^SURF\s+\d+\s*$", zmx_text)[2:-1]:
        found = _CURV_PATTERN.search(block)
        curvature = float(found.group(1)) if found else 0.0
        r_squared = _R_SQUARED_PATTERN.search(block)
        if curvature == 0.0 and r_squared and _EVEN_ASPHERE_PATTERN.search(block):
            curvature = 2.0 * float(r_squared.group(1))
        curvatures.append(curvature)
    return _curvature_key([1.0 / curvature for curvature in curvatures if curvature != 0.0])


def _same_prescription(expected: list[LensSurface], found: list[LensSurface]) -> bool:
    """True if two prescriptions have the same shapes (cylinders or of revolution), glass
    thicknesses and glasses."""
    if len(expected) != len(found):
        return False
    for index, (one, other) in enumerate(zip(expected, found)):
        if np.isinf(one.radius) != np.isinf(other.radius):
            return False
        if one.is_cylinder != other.is_cylinder:  # a catalogue cylinder is no round lens
            return False
        if np.isfinite(one.radius) and not np.isclose(
            one.radius, other.radius, rtol=RADIUS_TOLERANCE
        ):
            return False
        if not _same_asphere(one, other):
            return False
        if one.material_after.upper() != other.material_after.upper():
            return False
        is_last = index == len(expected) - 1  # its thickness is the gap after the lens
        if (
            not is_last
            and abs(one.thickness_after - other.thickness_after) > THICKNESS_TOLERANCE_MM
        ):
            return False
    return True


def _same_asphere(one: LensSurface, other: LensSurface) -> bool:
    """True if two surfaces have the same conic constant and aspheric coefficients."""
    if len(one.aspheric_coefficients) != len(other.aspheric_coefficients):
        return False
    if not np.isclose(one.conic, other.conic, rtol=ASPHERE_TOLERANCE, atol=ASPHERE_TOLERANCE):
        return False
    # The coefficients can be tiny (1e-20), so they are only compared relative to themselves.
    return all(
        np.isclose(first, second, rtol=ASPHERE_TOLERANCE, atol=0.0)
        for first, second in zip(one.aspheric_coefficients, other.aspheric_coefficients)
    )
