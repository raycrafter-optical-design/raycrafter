"""Laser-diode windows in the vendors' files of collimating aspheres (#144).

Moulded aspheres made to collimate a laser diode (Thorlabs' A, C and 354xxx series, Edmund's
moulded and precision aspheres) are corrected for light that has passed through the diode's
window, much as a microscope objective is for a cover glass. Their vendors' files therefore hold
that window too: a thin, flat glass plate (0.25 mm of BK7 is usual) in air, at the design
distance from the lens. Without it the faster ones are far from diffraction limited.

The window is not part of the lens one buys, so the bench does not fuse it into the lens.
A catalogue lens whose file has one (``diode_window``) is placed as two elements, the lens and
the window, locked together at the vendor's spacing as an assembly named after the part
(``catalogue_elements``). The window is an ordinary window (``raycrafter.core.windows``),
uncoated, as the files give no coating; it can be edited, or the assembly split and the window
deleted. ``make_lens`` (a lens to replace another, a preview) is the lens alone.

Only Thorlabs' and Edmund Optics' round lenses are read so: a complete design of vendor
"Other" (a camera lens, an objective) may end in a cover glass that is part of the design.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from raycrafter.core.prescription import LensSurface, prescription_from_zmx_text
from raycrafter.core.state import PlacedLens, WindowSpec
from raycrafter.lenscatalog import edmund_optics, thorlabs
from raycrafter.lenscatalog.catalog import UNCOATED, CatalogEntry, LensCatalog

# A plate thicker than this is not taken to be a diode's window (they are 0.25 to 1.2 mm).
MAX_WINDOW_THICKNESS_MM = 1.5
# The glasses of the vendors' diode windows: a window may keep these, though they are not
# among the window materials offered to choose from (``windows.check_spec``).
WINDOW_GLASSES = ("BK7", "N-BK7", "K3", "ZNSE")
WINDOW_VENDORS = (thorlabs.VENDOR_NAME, edmund_optics.VENDOR_NAME)
# How far (mm) an imported plate's thickness and spacing may be from the file's and still be
# taken for the window: a ZMX file holds them to many more digits.
GAP_TOLERANCE_MM = 1e-4


@dataclass(frozen=True)
class DiodeWindow:
    """A catalogue lens file split into the lens and the diode window its design includes.

    Attributes
    ----------
    lens_surfaces : list of LensSurface
        The lens's own surfaces, front to back, in the file's orientation.
    spec : WindowSpec
        The window: the file's glass and thickness, uncoated.
    semi_aperture_mm : float or None
        Half the window's clear diameter in the file; None if the file gives none. The window
        placed is never narrower than the lens (``catalogue_elements``).
    gap_mm : float
        The air between the lens and the window, vertex to face (mm).
    in_front : bool
        True if the window is in front of the lens in the file (the light meets it first).
    """

    lens_surfaces: list[LensSurface]
    spec: WindowSpec
    semi_aperture_mm: float | None
    gap_mm: float
    in_front: bool


def diode_window(entry: CatalogEntry) -> DiodeWindow | None:
    """The diode window in a catalogue lens's file, split from the lens; None if it has none.

    The window is a thin (``MAX_WINDOW_THICKNESS_MM``), flat glass plate in air at the front or
    the back of the file, with at least a lens of two surfaces beside it. Only Thorlabs' and
    Edmund Optics' round lenses are looked at (see the module docstring).
    """
    if not may_have_diode_window(entry):
        return None
    surfaces = prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)
    return split_diode_window(surfaces)


def may_have_diode_window(entry: CatalogEntry) -> bool:
    """True for a lens whose file is looked at for a diode window (see ``diode_window``)."""
    return entry.vendor in WINDOW_VENDORS and bool(entry.zmx_text) and not entry.rectangle_mm


def split_diode_window(surfaces: list[LensSurface]) -> DiodeWindow | None:
    """Split a lens file's surfaces into the lens and a diode window at either end; None if
    there is no such window (see ``diode_window``)."""
    if len(surfaces) < 4:
        return None
    if _is_plate(surfaces[0], surfaces[1]):
        return _split(surfaces[0], surfaces[1], surfaces[2:], surfaces[1].thickness_after, True)
    if surfaces[-3].material_after == "air" and _is_plate(surfaces[-2], surfaces[-1]):
        lens_surfaces = surfaces[:-2]
        return _split(
            surfaces[-2], surfaces[-1], lens_surfaces, lens_surfaces[-1].thickness_after, False
        )
    return None


def _is_plate(front: LensSurface, back: LensSurface) -> bool:
    """True if two surfaces are a thin, flat glass plate with air behind it."""
    return (
        front.is_flat
        and back.is_flat
        and not front.is_cylinder
        and front.material_after.upper() in WINDOW_GLASSES
        and back.material_after == "air"
        and 0.0 < front.thickness_after <= MAX_WINDOW_THICKNESS_MM
    )


def _split(
    front: LensSurface,
    back: LensSurface,
    lens_surfaces: list[LensSurface],
    gap_mm: float,
    in_front: bool,
) -> DiodeWindow | None:
    """The ``DiodeWindow`` of a plate and the lens beside it; None if that is no lens."""
    if len(lens_surfaces) < 2 or all(surface.is_flat for surface in lens_surfaces):
        return None
    apertures = [s.semi_aperture_mm for s in (front, back) if s.semi_aperture_mm is not None]
    return DiodeWindow(
        lens_surfaces=list(lens_surfaces),
        spec=WindowSpec(front.material_after, front.thickness_after, UNCOATED),
        semi_aperture_mm=max(apertures) if apertures else None,
        gap_mm=gap_mm,
        in_front=in_front,
    )


def join_imported_windows(
    lenses: list[PlacedLens], catalog: LensCatalog
) -> list[tuple[PlacedLens, PlacedLens, str]]:
    """Turn each imported plate that is a catalogue lens's diode window into that window.

    A ZMX import matches a catalogue lens by its own surfaces (``zmx_import_catalogue``); the
    window beside it, at the vendor's spacing and of its glass and thickness, is read as a plate.
    Each such plate is made the window here, in place (the same object, so what the import
    holds of it stays true).

    Parameters
    ----------
    lenses : list of PlacedLens
        The import's lenses, front to back.
    catalog : LensCatalog
        Where the catalogue lenses among them come from.

    Returns
    -------
    list of tuple
        For each lens and window: the front one, the back one and the part number, to be made
        an assembly of that name once they are on the bench.
    """
    pairs = []
    for index, lens in enumerate(lenses):
        if lens.vendor not in WINDOW_VENDORS or lens.window is not None or lens.is_paraxial:
            continue
        try:
            window = diode_window(catalog.find(lens.part_number, lens.vendor))
        except ValueError:
            continue  # not a catalogue lens
        if window is None:
            continue
        # A lens that is the same both ways round (N414, equi-convex) is matched unturned
        # whichever way it faces, so its window may be on either side: look on the expected
        # side first. Only a plate of the window's glass and thickness at its spacing will do.
        expected_in_front = window.in_front != lens.flipped
        found = None
        for in_front in (expected_in_front, not expected_in_front):
            plate_index = index - 1 if in_front else index + 1
            if 0 <= plate_index < len(lenses) and _is_window_beside(
                lenses[plate_index], lens, window, in_front
            ):
                found = lenses[plate_index], in_front
                break
        if found is None:
            continue
        plate, in_front = found
        # Here: windows imports replacement, which imports placement, which imports this module.
        from raycrafter.core.windows import window_name, window_surfaces

        plate.surfaces = window_surfaces(window.spec)
        plate.window = window.spec
        plate.part_number = window_name(window.spec, 2.0 * plate.semi_aperture)
        plate.vendor = None
        plate.is_negative = False
        front, back = (plate, lens) if in_front else (lens, plate)
        pairs.append((front, back, lens.part_number))
    return pairs


def _is_window_beside(
    plate: PlacedLens, lens: PlacedLens, window: DiodeWindow, in_front: bool
) -> bool:
    """True if an imported element is a flat plate of the window's glass and thickness, at the
    window's spacing in front of the lens (``in_front``) or behind it."""
    gap_mm = lens.z - plate.back_z if in_front else plate.z - lens.back_z
    if abs(gap_mm - window.gap_mm) > GAP_TOLERANCE_MM:
        return False
    surfaces = plate.surfaces
    return (
        not plate.is_paraxial
        and len(surfaces) == 2
        and all(surface.is_flat for surface in surfaces)
        and surfaces[0].material_after.casefold() == window.spec.material.casefold()
        and abs(surfaces[0].thickness_after - window.spec.thickness_mm) <= GAP_TOLERANCE_MM
    )


def lens_without_window(lens: PlacedLens, window: DiodeWindow) -> PlacedLens:
    """The catalogue lens ``lens`` (made from its whole file) with only its own surfaces."""
    return replace(lens, surfaces=list(window.lens_surfaces))


def catalogue_elements(lens: PlacedLens, window: DiodeWindow) -> list[PlacedLens]:
    """The lens and its diode window, front to back, the front one's front at ``lens.z``.

    ``lens`` is the lens alone (``lens_without_window``). Place them as an assembly named
    after the part (``placement.insert_elements``).
    """
    # Here: windows imports replacement, which imports placement, which imports this module.
    from raycrafter.core.windows import window_name, window_surfaces

    # At least as wide as the lens: some files give the window only the beam's footprint
    # (C230TMD: 1 mm across), which would clip what the lens itself passes.
    semi_aperture_mm = max(window.semi_aperture_mm or 0.0, lens.semi_aperture)
    plate = PlacedLens(
        part_number=window_name(window.spec, 2.0 * semi_aperture_mm),
        surfaces=window_surfaces(window.spec),
        semi_aperture=semi_aperture_mm,
        z=lens.z,
        window=window.spec,
    )
    if window.in_front:
        lens.z = plate.back_z + window.gap_mm
        return [plate, lens]
    plate.z = lens.back_z + window.gap_mm
    return [lens, plate]
