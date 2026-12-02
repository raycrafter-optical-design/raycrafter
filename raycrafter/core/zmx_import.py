"""Load a Zemax .zmx file as a RayCrafter bench: lenses, fields and image plane.

RayCrafter works with whole lenses, while a Zemax file is a list of surfaces. The file is
read by Optiland, then its surfaces are grouped into lenses: a lens is a run of surfaces
with glass between them, ending at the first surface followed by air. A paraxial surface
becomes a paraxial lens. Each glass lens is looked up in the catalogue, so a lens saved by
RayCrafter (or a vendor lens from any Zemax file) comes back with its part number,
orientation and catalogue data; a lens that is not found keeps its prescription and is
named "Imported lens N". Glass that runs right up to the image surface (an image inside a
medium) is given a flat back face at the image plane, as RayCrafter's image is in air.

Fold mirrors: a flat mirror between two coordinate breaks with the same tilt becomes a
``PlacedMirror`` among the lenses, in path order. ``zmx_unfold`` takes the folds out of the
file's text first, so Optiland reads a straight system (its surfaces are the text's) and the
design stays a straight path, as RayCrafter traces it. The mirror's outline comes from its
aperture in the file (``zmx_unfold``); with none, it is round and just large enough for the
file's own rays.
Surfaces Zemax is set to ignore are left out the same way (``zmx_unfold``).
Surface numbers in messages are always the file's, whatever Optiland's are.

Some things a Zemax file can describe have no place in RayCrafter yet. Tilts, decentres,
mirrors that are not simple folds (see ``zmx_unfold``) and surfaces other than spheres,
conics and even aspheres without an r^2 term make the import fail with ``ZmxImportError``;
so does a surface tilted or decentred by SCBD, which Optiland does not read.
Others are simplified, and each simplification is reported in ``ZmxImport.notes`` so the user
can be told (such as an aspheric image surface, made flat), as is a file with several
configurations (only one is imported). A spherical image surface is imported as it is.

Because the import is lossy, the file's exact bytes are kept with the design
(``OpticalState.imported_from``) and saved in its project file, so it can be imported again.

Fields and the stop are in ``zmx_import_fields``: the stop is made the aperture stop, and each
field angle and wavelength a RayCrafter field. Clear apertures, and what the file's rays do at
them, are in ``zmx_import_apertures``, which also makes an aperture element of each aperture on
a surface in air (a baffle, a dummy surface) behind the source plane. What the file says about
its surfaces beyond what Optiland reads is in ``zmx_import_surfaces``.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import warnings
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from optiland.fileio import load_zemax_file
from optiland.optic import Optic

from raycrafter.core.image_surface import FLAT_IMAGE, SMALLEST_IMAGE_RADIUS_MM, ImageShape
from raycrafter.core.optic_builder import is_diverging
from raycrafter.core.prescription import (
    LensSurface,
    flipped_prescription,
    lens_surface_from_geometry,
    model_glass_name,
    prescription_from_zmx_text,
)
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    BeamField,
    ColourRule,
    ImportedSource,
    OpticalState,
    PlacedLens,
    raycrafter_version,
)
from raycrafter.core.zmx_folds import (
    in_path_order,
    mirror_faces,
    placed_mirrors,
)
from raycrafter.core.zmx_import_apertures import (
    apertures_from_air,
    make_room_for_image,
    note_lenses_that_block_more_than_zemax,
    traced_ray_extent,
)
from raycrafter.core.zmx_import_fields import (
    fields_from_optic,
    mark_stop,
    settle_stop_in_air,
    stop_in_air,
)
from raycrafter.core.zmx_import_surfaces import (
    FIRST_SURFACE_Z,
    AirAperture,
    ClearAperture,
    SurfaceExtras,
    SurfaceGrouping,
    read_surface_extras,
    surface_z_values,
)
from raycrafter.core.zmx_toroid import ImageToroid, take_out_image_toroid
from raycrafter.core.zmx_unfold import (
    UnfoldedZmx,
    ZmxImportError,
    needs_unfolding,
    refuse_surface_tilts,
    unfold_zmx_text,
)
from raycrafter.lenscatalog.catalog import LensCatalog

DEFAULT_SEMI_APERTURE_MM = 12.7  # used for a lens whose file gives no size at all
RADIUS_TOLERANCE = 1e-6  # relative; radii match the catalogue when this close
ASPHERE_TOLERANCE = 1e-6  # as above, for conic constants and aspheric coefficients
THICKNESS_TOLERANCE_MM = 1e-3
SEMI_APERTURE_TOLERANCE_MM = 0.01


@dataclass
class ZmxImport:
    """The result of loading a .zmx file.

    Attributes
    ----------
    state : OpticalState
        The bench described by the file.
    notes : list of str
        Plain-language notes on anything that was simplified or left out.
    """

    state: OpticalState
    notes: list[str] = field(default_factory=list)


def load_zmx(file_path: str, catalog: LensCatalog) -> ZmxImport:
    """Read a .zmx file and turn it into a bench.

    A file with fold mirrors is unfolded first (``zmx_unfold``): Optiland reads the straight
    text, and each fold becomes a fold mirror among the lenses.

    Parameters
    ----------
    file_path : str
        The Zemax file.
    catalog : LensCatalog
        Lenses found here keep their part number and vendor.

    Returns
    -------
    ZmxImport
        The bench and any notes about what was simplified.

    Raises
    ------
    ZmxImportError
        If the file cannot be read or uses surfaces RayCrafter does not support.
    """
    try:
        content = Path(file_path).read_bytes()
    except OSError as error:
        raise ZmxImportError(f"The file could not be read: {error}") from error
    text = _decode(content)
    unfolded = unfold_zmx_text(text) if needs_unfolding(text) else None
    if unfolded is None:
        refuse_surface_tilts(text)
    folds = unfolded.folds if unfolded else []
    straight_text = unfolded.text if unfolded else text
    straight_text, image_toroid = take_out_image_toroid(straight_text)

    # Optiland warns about catalogue and glass details that do not matter here, also later
    # on, when it first looks up a glass's refractive index.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        as_written = unfolded is None and image_toroid is None
        optic = _read_optic(file_path) if as_written else _read_optic_of_text(straight_text)

        surfaces = optic.surfaces.surfaces
        file_numbers = _file_surface_numbers(unfolded, len(surfaces))
        surface_extras = read_surface_extras(straight_text, len(surfaces))
        notes: list[str] = _configuration_notes(text)
        if unfolded is not None:
            notes += _ignored_surface_notes(unfolded.ignored_surface_numbers)
        grouping = _lenses_from_surfaces(surfaces, surface_extras, catalog, notes, file_numbers)
        shape = _image_shape(surfaces[-1], image_toroid, grouping, notes)
        surface_z = surface_z_values(surfaces)
        faces = mirror_faces(folds, surface_z)

        ray_extent = traced_ray_extent(optic, faces)
        fields_fill_stop = mark_stop(optic, grouping, notes, file_numbers)
        air_stop = stop_in_air(optic, grouping, surface_extras, ray_extent, notes, file_numbers)
        if air_stop is not None:
            fields_fill_stop = air_stop.fields_fill_it
        # The beam is defined at the stop or the first lens; with none, just on axis.
        first_lens_z = grouping.lenses[0].z if grouping.lenses else grouping.image_z
        first_lens_surface = grouping.lens_surface_numbers[0][0] if grouping.lenses else None
        fields, source_z = fields_from_optic(
            optic,
            first_lens_z,
            first_lens_surface,
            notes,
            file_numbers,
            fields_fill_stop,
        )
        # Several angles are told apart by colour; with one, the wavelengths are.
        several_angles = len({beam.angle_deg for beam in fields if isinstance(beam, BeamField)}) > 1
        if not grouping.lenses:
            source_z = AXIS_START_Z

        note_lenses_that_block_more_than_zemax(grouping, ray_extent, notes)
        air_apertures = apertures_from_air(grouping, surface_z, source_z, ray_extent, notes)

        for lens in grouping.lenses:
            if not lens.is_paraxial and lens.part_number.startswith("Imported"):
                lens.is_negative = is_diverging(lens)

    reach_mm = None if ray_extent is None else ray_extent.fold_radius_mm
    mirrors = placed_mirrors(folds, faces, reach_mm, notes)
    elements: list[AnyElement] = list(grouping.lenses)
    first_surfaces = [numbers[0] for numbers in grouping.lens_surface_numbers]
    if air_stop is not None:
        elements.append(air_stop.aperture)
        first_surfaces.append(air_stop.surface_number)
    for aperture, surface_number in air_apertures:
        elements.append(aperture)
        first_surfaces.append(surface_number)
    state = OpticalState(
        elements=in_path_order(elements, first_surfaces, folds, mirrors),
        image_z=grouping.image_z,
        image_tangential_radius_mm=shape.tangential_radius_mm,
        image_sagittal_radius_mm=shape.sagittal_radius_mm,
        fields=fields,
        source_z=source_z,
        colour_rule=ColourRule.ANGLE if several_angles else ColourRule.WAVELENGTH,
        fields_fill_stop=fields_fill_stop,
    )
    if air_stop is not None:
        settle_stop_in_air(state, air_stop, notes)
    make_room_for_image(state, notes)
    # The file itself (as it was, folds and all), and the bench as imported, are kept with the
    # design (ImportedSource).
    state.imported_from = ImportedSource.from_bytes(
        file_format="zmx",
        file_name=Path(file_path).name,
        content=content,
        imported_by=raycrafter_version(),
        imported_design=state,
        notes=notes,
    )
    return ZmxImport(state, notes)


# ----------------------------------------------------------------- reading the file


def _decode(content: bytes) -> str:
    """The file's text. Zemax writes UTF-16 with a byte-order mark; older files and
    RayCrafter's are UTF-8."""
    is_utf16 = content[:2] in (b"\xff\xfe", b"\xfe\xff")
    return content.decode("utf-16" if is_utf16 else "utf-8", errors="replace")


def _configuration_notes(text: str) -> list[str]:
    """A note if the file has several configurations (MNUM): only one is imported."""
    for line in text.splitlines():
        words = line.split()
        if words and words[0] == "MNUM" and len(words) > 1:
            try:
                count = int(words[1])
            except ValueError:
                return []
            if count > 1:
                active = words[2] if len(words) > 2 else "1"
                return [
                    f"The file has {count} configurations. Only configuration {active}, "
                    "the one its surfaces are saved in, was imported."
                ]
    return []


def _ignored_surface_notes(numbers: list[int]) -> list[str]:
    """A note naming the surfaces left out because Zemax is set to ignore them."""
    if not numbers:
        return []
    listed = ", ".join(str(number) for number in numbers)
    return [f"Left out the surfaces Zemax is set to ignore: {listed}."]


def _image_shape(
    image_surface, toroid: ImageToroid | None, grouping: SurfaceGrouping, notes: list[str]
) -> ImageShape:
    """The shape of the file's image surface, as RayCrafter keeps it.

    A spherical or toroidal image is imported (#191); unfolding has already turned its signs
    into the path's where there are fold mirrors. Otherwise a curved image is made flat, with a
    note. ``toroid`` is what ``zmx_toroid`` took out of a toroidal image; ``image_surface``
    then has its tangential curve alone.
    """
    geometry = image_surface.geometry
    tangential_mm = _flat_as_inf(float(getattr(geometry, "radius", math.inf)))
    sagittal_mm = tangential_mm if toroid is None else _flat_as_inf(toroid.sagittal_radius_mm)
    conic = float(getattr(geometry, "k", 0.0) or 0.0)
    coefficients = getattr(geometry, "coefficients", None)
    aspheric = coefficients is not None and any(float(value) != 0.0 for value in coefficients)
    aspheric = aspheric or (toroid is not None and toroid.has_other_terms)
    shape = ImageShape(tangential_mm, sagittal_mm)
    if shape.is_flat and not aspheric:
        return FLAT_IMAGE
    if aspheric or conic != 0.0:
        why = "it is neither a sphere nor a plain toroid"
    elif grouping.image_in_glass:
        why = "it is inside glass"
    elif min(abs(tangential_mm), abs(sagittal_mm)) < SMALLEST_IMAGE_RADIUS_MM:
        why = f"a radius of it is under {SMALLEST_IMAGE_RADIUS_MM:g} mm"
    else:
        return shape
    notes.append(
        f"The file's image surface is curved and was made flat, as {why}. Spots and other "
        "results away from the axis differ from Zemax's."
    )
    return FLAT_IMAGE


def _flat_as_inf(radius_mm: float) -> float:
    """A radius from a file, where 0 and either infinity mean flat."""
    return math.inf if radius_mm == 0.0 or math.isinf(radius_mm) else radius_mm


def _file_surface_numbers(unfolded: UnfoldedZmx | None, surface_count: int) -> list[int]:
    """The file's number of each surface Optiland read (the same numbers if nothing was
    taken out)."""
    if unfolded is None:
        return list(range(surface_count))
    if len(unfolded.file_surface_numbers) != surface_count:
        raise ZmxImportError(
            "Optiland read a different number of surfaces from the file than expected after "
            f"unfolding it ({surface_count}, not {len(unfolded.file_surface_numbers)})."
        )
    return unfolded.file_surface_numbers


def _read_optic_of_text(text: str) -> Optic:
    """The text as an Optiland system (it can only read a file, so a temporary one is made
    and always deleted)."""
    handle, temporary_path = tempfile.mkstemp(suffix=".zmx")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        return _read_optic(temporary_path)
    finally:
        os.unlink(temporary_path)


def _read_optic(file_path: str) -> Optic:
    """The file as an Optiland system, with the size of a floating stop put right.

    Optiland workaround (Optiland 0.6.3): where the system aperture is the stop's size
    (FLOA), the reader takes the stop's semi-diameter (DIAM) as its diameter, so the stop
    comes out half as wide. Fixed on Optiland main, not yet released; see optiland_fix.md.

    Raises
    ------
    ZmxImportError
        If Optiland cannot read the file.
    """
    try:
        optic = load_zemax_file(file_path)
    except Exception as error:  # Optiland raises many kinds of error for a bad file
        raise ZmxImportError(f"Optiland could not read the file: {error}") from error
    if optic.aperture is not None and optic.aperture.ap_type == "float_by_stop_size":
        optic.set_aperture("float_by_stop_size", 2.0 * float(optic.aperture.value))
    return optic


# --------------------------------------------------------------------------- lenses


def _lenses_from_surfaces(
    surfaces: list,
    surface_extras: list[SurfaceExtras],
    catalog: LensCatalog,
    notes: list[str],
    file_numbers: list[int],
) -> SurfaceGrouping:
    """Group the file's surfaces (object first, image last) into lenses.

    ``file_numbers`` gives each surface's number in the file, for what the user is told.
    """
    grouping = SurfaceGrouping()
    current_surfaces: list[LensSurface] = []  # the lens being collected
    current_numbers: list[int] = []  # its file surface numbers
    current_apertures: list[ClearAperture | None] = []  # None where the file gives none
    lens_front_z = 0.0
    z = FIRST_SURFACE_Z  # the vertex z of the surface being read
    unmatched_count = 0

    def finish_lens() -> None:
        """Make a lens of the surfaces collected, and start afresh."""
        nonlocal unmatched_count
        matched = _match_catalogue(current_surfaces, current_apertures, lens_front_z, catalog)
        if matched is None:
            unmatched_count += 1
            matched = _imported_lens(
                list(current_surfaces),
                current_apertures,
                [surface_extras[number] for number in current_numbers],
                lens_front_z,
                unmatched_count,
                notes,
            )
        grouping.add(matched, list(current_numbers), current_apertures)
        for collected in (current_surfaces, current_numbers, current_apertures):
            collected.clear()

    for surface_number, surface in enumerate(surfaces[1:-1], start=1):
        file_number = file_numbers[surface_number]
        shape = _surface_shape(surface, file_number)
        thickness = float(surface.thickness)
        extras = surface_extras[surface_number]
        aperture = _clear_aperture(surface, extras)
        material = _material_name(surface, extras, file_number, notes)

        if getattr(surface, "surface_type", "") == "paraxial":
            if current_surfaces:
                raise ZmxImportError(f"Surface {file_number} is a paraxial surface inside glass.")
            paraxial_lens = _paraxial_lens(surface, z, aperture, [extras], notes)
            grouping.add(paraxial_lens, [surface_number], [aperture])
        elif material != "air":
            if not current_surfaces:
                lens_front_z = z
            current_surfaces.append(
                replace(shape, thickness_after=thickness, material_after=material)
            )
            current_numbers.append(surface_number)
            current_apertures.append(aperture)
        elif current_surfaces:
            # Air after glass: this surface is the back of the lens being collected.
            current_surfaces.append(shape)
            current_numbers.append(surface_number)
            current_apertures.append(aperture)
            finish_lens()
        else:
            # Air on both sides: a dummy surface, a stop or a baffle. Only its thickness and
            # any aperture matter.
            if not shape.is_flat:
                notes.append(f"Surface {file_number} is curved but has air on both sides; ignored.")
            if aperture is not None or extras.unsupported_aperture:
                grouping.air_apertures.append(
                    AirAperture(
                        surface_number,
                        file_number,
                        extras.comment,
                        aperture,
                        extras.unsupported_aperture,
                    )
                )
        z += thickness

    if current_surfaces:  # the image is inside the glass
        grouping.image_in_glass = True
        notes.append(
            f"The image is inside the glass behind surface {file_numbers[current_numbers[-1]]}. "
            "RayCrafter cannot put the image inside glass yet, so the glass was given a flat "
            "back face at the image plane: rays meet the image where they do in Zemax. Moving "
            "the image plane away from the glass puts it in air."
        )
        current_surfaces.append(LensSurface(np.inf, 0.0, "air"))
        current_numbers.append(len(surfaces) - 1)  # that face is at the file's image surface
        current_apertures.append(None)
        finish_lens()
    if unmatched_count:
        notes.append(
            f'{unmatched_count} lens(es) are not in the catalogue and were named "Imported lens N".'
        )
    grouping.image_z = z
    return grouping


def _surface_shape(surface, surface_number: int) -> LensSurface:
    """The shape of a file's surface, as a ``LensSurface`` with nothing behind it.

    A paraxial surface gives a plane.

    Raises
    ------
    ZmxImportError
        For a surface RayCrafter cannot represent.
    """
    surface_type = getattr(surface, "surface_type", "standard")
    if surface_type not in ("standard", "even_asphere", "paraxial"):
        raise ZmxImportError(
            f"Surface {surface_number} is of type '{surface_type}', which RayCrafter does not "
            "support."
        )
    if getattr(surface.interaction_model, "is_reflective", False):
        raise ZmxImportError(f"Surface {surface_number} is a mirror; RayCrafter has no mirrors.")
    cs = surface.geometry.cs
    if any(abs(float(getattr(cs, name, 0.0))) > 1e-9 for name in ("x", "y", "rx", "ry", "rz")):
        raise ZmxImportError(
            f"Surface {surface_number} is tilted or decentred; RayCrafter has one straight axis."
        )
    if surface_type == "paraxial":
        return LensSurface(np.inf, 0.0, "air")
    try:
        return lens_surface_from_geometry(surface.geometry, 0.0, "air")
    except ValueError as error:
        raise ZmxImportError(f"Surface {surface_number}: {error}.") from error


def _material_name(surface, extras: SurfaceExtras, surface_number: int, notes: list[str]) -> str:
    """The glass after a surface, or "air".

    Air is any material with a refractive index of 1. A glass with a catalogue name keeps
    it. A model glass (index and Abbe number only) is named by its numbers
    (``model_glass_name``), and the user is told what that leaves out.

    Raises
    ------
    ZmxImportError
        For a glass with neither: one Optiland does not know by its name, or a model glass
        whose numbers describe no glass.
    """
    material = surface.material_post
    index = float(np.asarray(material.n(0.555)).ravel()[0])
    if abs(index - 1.0) < 1e-6:
        return "air"
    if extras.model_glass is not None:
        index_d, abbe_d, partial_offset = extras.model_glass
        try:
            model_name = model_glass_name(index_d, abbe_d)
        except ValueError as error:
            raise ZmxImportError(f"The glass after surface {surface_number}: {error}.") from error
        ignored = (
            f" Its partial dispersion offset ({partial_offset:g}) is not used."
            if partial_offset
            else ""
        )
        note = (
            f"The file has a model glass (index {index_d:g}, Abbe number {abbe_d:g}). Its "
            f"index at other wavelengths is estimated from those two numbers, and may differ "
            f"a little from Zemax's.{ignored}"
        )
        if note not in notes:
            notes.append(note)
        return model_name
    name = getattr(material, "name", None)
    if not isinstance(name, str) or not name:
        raise ZmxImportError(
            f"The glass after surface {surface_number} has no catalogue name (an unknown glass?)."
        )
    return name


def _clear_aperture(surface, extras: SurfaceExtras) -> ClearAperture | None:
    """The surface's aperture in the file (round from Optiland, or SQAP), or None."""
    aperture = surface.aperture
    r_max = getattr(aperture, "r_max", None) if aperture is not None else None
    if r_max is not None:
        return ClearAperture(
            float(r_max),
            inner_radius_mm=float(getattr(aperture, "r_min", 0.0) or 0.0),
            is_off_centre=bool(
                getattr(aperture, "offset_x", 0.0) or getattr(aperture, "offset_y", 0.0)
            ),
        )
    if extras.square_half_widths_mm is not None:
        return ClearAperture(min(extras.square_half_widths_mm), extras.square_half_widths_mm)
    return None


def _drawn_semi_aperture(extras: list[SurfaceExtras]) -> float:
    """The largest semi-diameter (DIAM) of a lens's surfaces, or the default if none is given."""
    semi_diameters = [
        surface.semi_diameter_mm for surface in extras if surface.semi_diameter_mm is not None
    ]
    return max(semi_diameters, default=0.0) or DEFAULT_SEMI_APERTURE_MM


def _note_rectangular(
    lens_name: str, apertures: list[ClearAperture | None], notes: list[str]
) -> None:
    """Tell the user when a rectangular aperture was replaced by the circle inside it."""
    rectangular = [
        aperture for aperture in apertures if aperture and aperture.square_half_widths_mm
    ]
    if rectangular:
        notes.append(
            f"{lens_name} has {rectangular[0].describe()}; RayCrafter apertures are round, "
            f"so the {2 * rectangular[0].semi_aperture_mm:g} mm circle inside it was used."
        )


def _paraxial_lens(
    surface,
    z: float,
    aperture: ClearAperture | None,
    extras: list[SurfaceExtras],
    notes: list[str],
) -> PlacedLens:
    """A paraxial lens at ``z``, sized by its aperture or else by its drawn semi-diameter."""
    focal_length_mm = float(surface.interaction_model.f)
    name = f"Paraxial f={focal_length_mm:+g} mm"
    _note_rectangular(name, [aperture], notes)
    return PlacedLens(
        part_number=name,
        surfaces=[],
        semi_aperture=aperture.semi_aperture_mm if aperture else _drawn_semi_aperture(extras),
        z=z,
        is_negative=focal_length_mm < 0,
        paraxial_focal_length_mm=focal_length_mm,
    )


def _imported_lens(
    surfaces: list[LensSurface],
    apertures: list[ClearAperture | None],
    extras: list[SurfaceExtras],
    front_z: float,
    lens_number: int,
    notes: list[str],
) -> PlacedLens:
    """A lens that is not in the catalogue, with the file's prescription and aperture."""
    name = f"Imported lens {lens_number}"
    known_apertures = [aperture.semi_aperture_mm for aperture in apertures if aperture]
    _note_rectangular(name, apertures, notes)
    return PlacedLens(
        part_number=name,
        surfaces=surfaces,
        semi_aperture=min(known_apertures) if known_apertures else _drawn_semi_aperture(extras),
        z=front_z,
    )


# ------------------------------------------------------------------ catalogue matching


def _match_catalogue(
    surfaces: list[LensSurface],
    apertures: list[ClearAperture | None],
    front_z: float,
    catalog: LensCatalog,
) -> PlacedLens | None:
    """The catalogue lens with this prescription, in either orientation, or None.

    Only entries with the same curvatures (read cheaply from their ZMX text) are parsed and
    compared in full, since parsing every entry with Optiland would take seconds. The clear
    apertures must match too, surface by surface, where the file gives them.
    """
    curvature_key = _curvature_key([surface.radius for surface in surfaces])
    known_apertures = [aperture.semi_aperture_mm for aperture in apertures if aperture]
    for part_number, entry in catalog.items():
        if _catalogue_curvature_key(entry.zmx_text) != curvature_key:
            continue
        widest_mm = entry.semi_aperture + SEMI_APERTURE_TOLERANCE_MM
        if any(aperture > widest_mm for aperture in known_apertures):
            continue  # no surface of the entry is this wide: not worth parsing it
        catalogue_surfaces = prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)
        for flipped in (False, True):
            oriented = flipped_prescription(catalogue_surfaces) if flipped else catalogue_surfaces
            if _same_prescription(oriented, surfaces) and _same_apertures(
                oriented, apertures, entry.semi_aperture
            ):
                return PlacedLens(
                    part_number=part_number,
                    surfaces=catalogue_surfaces,
                    semi_aperture=entry.semi_aperture,
                    z=front_z,
                    flipped=flipped,
                    is_negative=entry.is_negative,
                    vendor=entry.vendor,
                    mount_type=entry.mount_type,
                )
    return None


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


@lru_cache(maxsize=None)
def _catalogue_curvature_key(zmx_text: str) -> tuple[float, ...]:
    """The curvature key of a catalogue ZMX text, from its CURV lines (cached per text)."""
    curvatures = [float(value) for value in _CURV_PATTERN.findall(zmx_text)]
    return _curvature_key([1.0 / curvature for curvature in curvatures if curvature != 0.0])


def _same_prescription(expected: list[LensSurface], found: list[LensSurface]) -> bool:
    """True if two prescriptions have the same shapes, glass thicknesses and glasses."""
    if len(expected) != len(found):
        return False
    for index, (one, other) in enumerate(zip(expected, found)):
        if np.isinf(one.radius) != np.isinf(other.radius):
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
