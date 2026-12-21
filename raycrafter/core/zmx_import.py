"""Load a Zemax .zmx file as a RayCrafter bench: lenses, fields and image plane.

RayCrafter works with whole lenses, while a Zemax file is a list of surfaces. The file is
read by Optiland, then its surfaces are grouped into lenses: a lens is a run of surfaces
with glass between them, ending at the first surface followed by air. A paraxial surface
becomes a paraxial lens. Each glass lens is looked up in the catalogue, so a lens saved by
RayCrafter (or a vendor lens from any Zemax file) comes back with its part number,
orientation and catalogue data (``zmx_import_catalogue``, which also names the glasses); a
lens that is not found keeps its prescription and is named "Imported lens N", with each
surface's own clear aperture from the file (``zmx_import_lenses``). A flat plate of a window material becomes a window.

Media (#189, #181): a glass that fills a gap and that RayCrafter can hold as a medium (a model
glass, or water: ``zmx_media``) is not a lens, if the surface in front of it says so: our own
export marks it with a comment (``zmx_media.MEDIUM_MARKER``); without one, only Zemax's water, a
built-in medium's numbers, glass that runs to the image, and an object's glass count
(``_medium_if_one``), so a cemented stack of model glasses stays one lens. Behind the back surface
of a lens or window it is that element's ``medium_after``; after a flat surface that no lens owns
(a chamber's wall) it is held by an aperture there, sized to the file's aperture or to pass the
file's rays; the glass of surface 0 is the source medium (also for an object at infinity, #489).
So an image inside a model glass, from a flat face or after a lens, is an image in a medium, and
the analyses that need a focus behind the last element work. Glass that cannot be a medium (a
catalogue glass such as N-BK7) and runs right up to the image surface is still given a flat back
face at the image plane, as RayCrafter's image is in air (#178), with a note; elsewhere it is
part of a lens, as before.

Fold mirrors: a flat mirror between two coordinate breaks with the same tilt becomes a
``PlacedMirror`` among the lenses, in path order. ``zmx_unfold`` takes the folds out of the
file's text first, so Optiland reads a straight system (its surfaces are the text's) and the
design stays a straight path, as RayCrafter traces it. The mirror's outline comes from its
aperture in the file (``zmx_unfold``); with none, it is round and just large enough for the
file's own rays.
A curved mirror at normal incidence (one mirror surface with a curvature, the surfaces behind it
at negative thicknesses) becomes a curved ``PlacedMirror`` (#380, ``zmx_curved_mirror``); the
unfolded text keeps its surface, which then traces as the bench's mirror does. A flat one at
normal incidence (a bare flat ``MIRROR`` surface, #421) becomes a flat ``PlacedMirror`` at
incidence 0 (``zmx_unfold``).
Surfaces Zemax is set to ignore are left out the same way (``zmx_unfold``).
Surface numbers in messages are always the file's, whatever Optiland's are.

Some things a Zemax file can describe have no place in RayCrafter yet. Tilts, decentres,
mirrors that are neither simple folds nor scanning mirrors (see ``zmx_unfold``: one first in
collimated light, whose angles become fields, ``zmx_galvo``; or scanning mirrors part way along
the path, ``zmx_scanner``, #387), and surfaces other
than spheres, conics and even aspheres without an r^2 term make the import fail with
``ZmxImportError``;
so does a surface tilted or decentred by SCBD, which Optiland does not read.
Others are simplified, and each simplification is reported in ``ZmxImport.notes`` so the user
can be told (such as an aspheric image surface, made flat), as is a file with several
configurations (only one is imported, unless they turn a scanning mirror). A spherical image
surface is imported as it is.

Because the import is lossy, the file's exact bytes are kept with the design
(``OpticalState.imported_from``) and saved in its project file, so it can be imported again.

Fields, the stop and the pupil apodization are in ``zmx_import_fields``: the stop is made the
aperture stop, each field angle and wavelength a RayCrafter field, and a Gaussian apodization
a Gaussian beam profile. A real finite object becomes object points
(``zmx_import_object``). Clear apertures, and what the file's rays do at
them, are in ``zmx_import_apertures``, which also makes an aperture element of each aperture on
a surface in air (a baffle, a dummy surface) behind the source plane. What the file says about
its surfaces beyond what Optiland reads is in ``zmx_import_surfaces``.
"""

from __future__ import annotations

import math
import os
import tempfile
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from optiland.fileio import load_zemax_file
from optiland.optic import Optic

from raycrafter.core.field_colours import start_automatic_rule
from raycrafter.core.glass_catalogues import (
    file_catalogues,
)
from raycrafter.core.image_surface import FLAT_IMAGE, SMALLEST_IMAGE_RADIUS_MM, ImageShape
from raycrafter.core.materials import AIR
from raycrafter.core.optic_builder import is_diverging
from raycrafter.core.prescription import (
    LensSurface,
    lens_surface_from_geometry,
)
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    BeamField,
    ImportedSource,
    ObjectPoint,
    OpticalState,
    PlacedObstruction,
    raycrafter_version,
)
from raycrafter.core.zmx_curved_mirror import (
    ZmxCurvedMirror,
    add_curved_mirror,
    cones_through_disc,
    give_power,
    pivot_at_zemax_pupil,
    size_curved_mirrors,
    stop_disc,
)
from raycrafter.core.zmx_cylinders import cylinder_turn_deg
from raycrafter.core.zmx_folds import (
    in_path_order,
    mirror_faces,
    placed_mirrors,
)
from raycrafter.core.zmx_galvo import galvo_beams, galvo_fields, read_galvo_scan
from raycrafter.core.zmx_import_apertures import (
    apertures_from_air,
    elements_for_media,
    image_surface_semi_aperture,
    make_room_for_image,
    narrow_beams_to_front_aperture,
    note_lenses_that_block_more_than_zemax,
    traced_ray_extent,
    with_galvo_beams,
)
from raycrafter.core.zmx_import_catalogue import match_catalogue, material_name, read_catalogues
from raycrafter.core.zmx_import_fields import (
    aiming_notes,
    apply_apodization,
    fields_from_optic,
    file_vignetting_factors,
    launches_at_paraxial_pupil,
    mark_stop,
    ray_aiming_kind,
    refine_image_height_angles,
    set_fill_fraction_to_the_pupil,
    settle_stop_in_air,
    stop_in_air,
    vignetting_factor_notes,
)
from raycrafter.core.zmx_import_lenses import (
    has_rectangle,
    imported_lens,
    own_rectangle_mm,
    paraxial_lens_from_file,
)
from raycrafter.core.zmx_import_object import has_finite_object
from raycrafter.core.zmx_import_surfaces import (
    AirAperture,
    ClearAperture,
    MediumFace,
    SurfaceExtras,
    SurfaceGrouping,
    first_surface_z,
    read_surface_extras,
    surface_z_values,
)
from raycrafter.core.zmx_media import (
    is_known_medium,
    medium_for_glass,
    medium_name_in_text,
    window_from_plate,
)
from raycrafter.core.zmx_obstructions import obstructions_from_air
from raycrafter.core.zmx_plate import tilt_imported_plates
from raycrafter.core.zmx_scanner import apply_scanners
from raycrafter.core.zmx_toroid import (
    ImageToroid,
    LensToroid,
    take_out_image_toroid,
    take_out_lens_toroids,
)
from raycrafter.core.zmx_unfold import (
    UnfoldedZmx,
    ZmxImportError,
    needs_unfolding,
    refuse_surface_tilts,
    unfold_zmx_text,
)
from raycrafter.core.zmx_virtual_stop import (
    pivot_at_virtual_stop,
    take_out_virtual_stop,
    virtual_stop_not_used,
)
from raycrafter.lenscatalog.catalog import LensCatalog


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
    # A virtual stop's path back is taken out, and its pivot given to the beams last (#433).
    text, virtual_stop_mm = take_out_virtual_stop(text)
    unfolded = unfold_zmx_text(text) if needs_unfolding(text) else None
    # A flat plate tilted by SCBD and back is imported, and tilted on the bench (#425).
    plates = refuse_surface_tilts(text) if unfolded is None else unfolded.plates
    folds = unfolded.folds if unfolded else []
    straight_text = unfolded.text if unfolded else text
    straight_text, image_toroid = take_out_image_toroid(straight_text)
    try:  # cylindrical lens surfaces (#403), read as surfaces of revolution and marked after
        toroid_free_text, lens_toroids = take_out_lens_toroids(straight_text)
    except ValueError as error:
        raise ZmxImportError(f"{error}.") from error
    as_written = (
        unfolded is None
        and image_toroid is None
        and toroid_free_text == straight_text
        and virtual_stop_mm is None
    )
    straight_text = toroid_free_text

    # Optiland warns about catalogue and glass details that do not matter here, also later
    # on, when it first looks up a glass's refractive index.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = _read_optic(file_path) if as_written else _read_optic_of_text(straight_text)
        curved_mirrors = unfolded.curved_mirrors if unfolded is not None else []
        give_power(optic, curved_mirrors)  # before anything traces the system

        surfaces = optic.surfaces.surfaces
        file_numbers = _file_surface_numbers(unfolded, len(surfaces))
        spider_turns_deg = unfolded.spider_turns_deg if unfolded is not None else {}
        surface_extras = read_surface_extras(straight_text, len(surfaces), spider_turns_deg)
        # A galvo's configurations become fields (zmx_galvo), and say so themselves.
        galvo = unfolded.galvo if unfolded is not None else None
        scan = read_galvo_scan(text, galvo) if galvo is not None else None
        scanning = unfolded.scanners if unfolded is not None else []
        notes: list[str] = [] if scan is not None or scanning else _configuration_notes(text)
        if unfolded is not None:
            notes += _ignored_surface_notes(unfolded.ignored_surface_numbers)
            notes += unfolded.out_of_order_notes
        catalogues = read_catalogues(file_catalogues(text), notes)
        grouping = _lenses_from_surfaces(
            surfaces,
            surface_extras,
            catalog,
            notes,
            file_numbers,
            catalogues,
            {mirror.surface_number: mirror for mirror in curved_mirrors},
            lens_toroids,
        )
        first_front = grouping.first_element()
        source_medium = _source_medium(
            optic,
            surface_extras[0],
            file_numbers,
            notes,
            catalogues,
            None if first_front is None else first_front[1],
        )
        shape = _image_shape(surfaces[-1], image_toroid, grouping, notes)
        surface_z = surface_z_values(surfaces)
        faces = mirror_faces(folds, surface_z)

        ray_extent = traced_ray_extent(optic, faces)
        reach = None if ray_extent is None else ray_extent.radius
        size_curved_mirrors(grouping.unsized_mirrors, reach, notes)
        fields_fill_stop = mark_stop(optic, grouping, notes, file_numbers)
        air_stop = stop_in_air(optic, grouping, surface_extras, ray_extent, notes, file_numbers)
        if air_stop is not None:
            fields_fill_stop = True  # an interior stop
        disc = stop_disc(grouping, curved_mirrors)  # a filled stop on an OAP, as written (#406)
        fields_fill_stop |= disc is not None and ray_aiming_kind(text) == "real"
        # Real aiming fills an interior stop. Aiming off or paraxial aims each beam at the centre
        # of the paraxial entrance pupil instead, as Zemax does (#204). Not with a folded file
        # (its beams are described after the unfolding) or a galvo.
        aim_at_pupil = (
            unfolded is None or (not unfolded.folds and unfolded.galvo is None)
        ) and launches_at_paraxial_pupil(text, optic, fields_fill_stop)
        if aim_at_pupil:
            fields_fill_stop = False
            if (
                air_stop is not None
                and not air_stop.from_file_aperture
                and not air_stop.holds_medium
            ):
                # With aiming off Zemax's stop blocks nothing unless the file gives it an
                # aperture: the beam is the entrance pupil, whatever the stop's rim. A stop of
                # RayCrafter's making would clip the off-axis beams, which Zemax does not.
                notes.append(
                    f"The stop (surface {air_stop.file_number}) is in air, and the file gives it "
                    "no aperture, so it blocks no light with aiming off; it was not imported as "
                    "an element."
                )
                air_stop = None
        # The beam is defined at the stop or the first lens (or curved mirror); with none, just
        # on axis.
        first = grouping.first_element()
        first_lens_z = grouping.image_z if first is None else first[0]
        first_lens_surface = None if first is None else first[1]
        imported_fields = fields_from_optic(
            optic,
            first_lens_z,
            first_lens_surface,
            notes,
            file_numbers,
            fields_fill_stop,
            source_medium,
            aim_at_pupil,
            file_vignetting_factors(text, len(optic.fields.fields)),
            ray_aiming_kind(text) == "real",
        )
        source_z = imported_fields.source_z if first is not None else AXIS_START_Z
        if fields_fill_stop and disc is not None:
            fields = cones_through_disc(imported_fields.fields, disc, source_z, source_medium)
            imported_fields.fields = fields
        if not fields_fill_stop and ray_aiming_kind(text) != "real":  # a stop on an OAP (#376)
            imported_fields.fields = pivot_at_zemax_pupil(
                imported_fields.fields, grouping, curved_mirrors, source_z, notes
            )
        if not fields_fill_stop:
            # A scanning mirror's beam meets the mirror where the source plane will be.
            narrowing_z = source_z
            if galvo is not None:
                narrowing_z = _galvo_source_z(galvo, faces, surface_z, folds)
            imported_fields.fields = narrow_beams_to_front_aperture(
                grouping, surface_z, narrowing_z, imported_fields.fields, notes
            )
        selected_field_index = 0
        if galvo is not None and scan is not None:
            _check_galvo_beam(optic)
            beams = galvo_beams(galvo, scan)
            imported_fields, selected_field_index = _galvo_fields(
                galvo, scan, beams, imported_fields, faces, surface_z, folds, image_toroid, notes
            )
            source_z = imported_fields.source_z
            # The file's own rays are the beam at rest: the galvo's beams are traced too (#214).
            primary = imported_fields.fields[0]
            assert isinstance(primary, BeamField)  # a galvo's fields are beams
            ray_extent = with_galvo_beams(
                ray_extent,
                optic,
                faces,
                faces[galvo.fold_index],
                scan.tilts_deg,
                beams.directions,
                primary.diameter_mm,
                primary.wavelength_um,
            )
            fields_fill_stop = False  # the beams pivot on the mirror, not aimed through a stop

        note_lenses_that_block_more_than_zemax(grouping, ray_extent, notes, file_numbers)
        image_semi_aperture_mm = image_surface_semi_aperture(
            _image_surface_aperture(surfaces, surface_extras, file_numbers), ray_extent, notes
        )
        finite_object = any(isinstance(light, ObjectPoint) for light in imported_fields.fields)
        obstructions: list[tuple[PlacedObstruction, float]] = []
        obstructions += obstructions_from_air(
            grouping.air_apertures, surface_z, source_z, finite_object, notes
        )
        # On a lens face or a mirror (#396): beside it, at the surface's vertex.
        sides = {air.surface_number: side for air, side in grouping.face_obscurations}
        on_faces = obstructions_from_air(
            [air for air, _ in grouping.face_obscurations],
            surface_z,
            source_z,
            finite_object,
            notes,
            where=", at that surface's vertex",
        )
        obstructions += [(each, number + 0.25 * sides[number]) for each, number in on_faces]
        face_obstructions_in_front = [each for each, number in on_faces if sides[number] < 0]
        air_apertures = apertures_from_air(grouping, surface_z, source_z, ray_extent, notes)
        for element, surface_number in elements_for_media(
            grouping, surface_z, source_z, ray_extent, notes
        ):
            if isinstance(element, PlacedObstruction):
                obstructions.append((element, surface_number))
            else:
                air_apertures.append((element, surface_number))

        for lens in grouping.lenses:
            if not lens.is_paraxial and lens.part_number.startswith("Imported"):
                lens.is_negative = is_diverging(lens)

    reach_mm = None if ray_extent is None else ray_extent.fold_radius_mm
    mirrors = placed_mirrors(folds, faces, reach_mm, notes)
    elements: list[AnyElement] = [*grouping.lenses, *grouping.curved_mirrors]
    first_surfaces: list[float] = [numbers[0] for numbers in grouping.lens_surface_numbers]
    first_surfaces += grouping.curved_mirror_surface_numbers
    if air_stop is not None:
        elements.append(air_stop.aperture)
        first_surfaces.append(air_stop.surface_number)
    for aperture, surface_number in air_apertures:
        elements.append(aperture)
        first_surfaces.append(surface_number)
    for obstruction, place in obstructions:
        elements.append(obstruction)
        first_surfaces.append(place)
    state = OpticalState(
        elements=in_path_order(elements, first_surfaces, folds, mirrors),
        image_z=grouping.image_z,
        image_tangential_radius_mm=shape.tangential_radius_mm,
        image_sagittal_radius_mm=shape.sagittal_radius_mm,
        image_semi_aperture_mm=image_semi_aperture_mm,
        fields=imported_fields.fields,
        source_z=source_z,
        source_gap_locked=imported_fields.source_gap_locked,
        source_medium=source_medium,
        colour_rule=imported_fields.colour_rule,
        fields_fill_stop=fields_fill_stop,
        selected_field_index=selected_field_index,
    )
    # One in front of a lens face or mirror stands in the gap in front of it, in its medium
    # (water in front of a lens, say), which it must not change (#396).
    for index, placed in enumerate(state.elements):
        if any(placed is obstruction for obstruction in face_obstructions_in_front):
            placed.medium_after = state.medium_behind(index - 1)
    if air_stop is not None:
        settle_stop_in_air(state, air_stop, notes)
    if virtual_stop_mm is not None:
        if scan is None and not fields_fill_stop:
            notes += pivot_at_virtual_stop(state, virtual_stop_mm)
        else:
            notes += virtual_stop_not_used(virtual_stop_mm)
    if scan is None:
        set_fill_fraction_to_the_pupil(optic, state, notes, disc[1] if disc else None)
    apply_apodization(text, optic, state, notes, aim_at_pupil)
    if scan is None:
        refine_image_height_angles(optic, state, notes)
    make_room_for_image(state, notes)
    if plates:
        _tilt_plates(plates, optic, file_numbers, surface_z, state, notes)
    apply_scanners(state, text, scanning, mirrors, notes)  # scanners part way along (#387)
    notes += vignetting_factor_notes(text, state, len(optic.fields.fields))
    notes += aiming_notes(text, optic, state, galvo=scan is not None, aimed_at_pupil=aim_at_pupil)
    start_automatic_rule(state)  # an import starts automatic, as a new design does (#284)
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


def _check_galvo_beam(optic) -> None:
    """Refuse a scanning mirror whose beam is not set by an entrance pupil diameter: with any
    other aperture (e.g. "float by stop size") the beam would be aimed through the stop rather
    than pivot on the mirror, and its width would not be the file's."""
    aperture = optic.aperture
    if aperture is None or aperture.ap_type != "EPD":
        raise ZmxImportError(
            "The file has a scanning mirror, but its beam is not given by an entrance pupil "
            "diameter. RayCrafter imports a scanning mirror only with one, the width of the "
            "beam it turns."
        )


def _tilt_plates(plates, optic, file_numbers, surface_z, state, notes) -> None:
    """Tilt the plates the file tilts (``zmx_plate.tilt_imported_plates``), with a note on
    each; refuse the file if one cannot be."""
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    surfaces = optic.surfaces.surfaces
    positions = [file_numbers.index(plate.front_number) for plate in plates]
    indices = [
        float(np.ravel(surfaces[position].material_post.n(wavelength_um))[0])
        for position in positions
    ]
    problem = tilt_imported_plates(
        state, plates, [surface_z[position] for position in positions], indices, notes
    )
    if problem is not None:
        raise ZmxImportError(problem)


def _galvo_source_z(galvo, faces, surface_z, folds) -> float:
    """z (mm) of the galvo's source plane: the file's surface in front of the mirror (the start
    of the axis if the mirror follows the object), and not behind the mirror."""
    previous = folds[galvo.fold_index].previous_surface
    source_z = surface_z[previous] if previous >= 1 else AXIS_START_Z
    return min(source_z, faces[galvo.fold_index].z)


def _galvo_fields(
    galvo, scan, beams, imported_fields, faces, surface_z, folds, image_toroid, notes
):
    """The fields of a scanning mirror's angles (``zmx_galvo.galvo_fields``), with the source
    plane on the file's surface in front of the mirror (the start of the axis if the mirror
    follows the object), and the index of the field to select."""
    mirror_z = faces[galvo.fold_index].z
    source_z = _galvo_source_z(galvo, faces, surface_z, folds)
    not_symmetric = ""
    if len(folds) > 1:
        not_symmetric = "the outline of another fold mirror"
    elif image_toroid is not None:
        not_symmetric = "the toroidal image surface"
    return galvo_fields(
        imported_fields,
        beams,
        scan,
        mirror_z,
        source_z,
        notes,
        not_symmetric,
    )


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
    catalogues: tuple[str, ...] = (),
    curved_mirror_numbers: dict[int, ZmxCurvedMirror] | None = None,
    lens_toroids: dict[int, LensToroid] | None = None,
) -> SurfaceGrouping:
    """Group the file's surfaces (object first, image last) into lenses, windows, media faces.

    A run of glass between air and air is a lens. A glass that RayCrafter can hold as a medium
    (``zmx_media.medium_for_glass``) is one instead where it fills a gap (see ``_is_medium``):
    behind the back surface of the lens in front of it (``finish_lens``), or after a flat
    surface with no lens of its own (a ``MediumFace``). Any other glass up to the image is
    given a flat back face there, as before (#178).

    ``file_numbers`` gives each surface's number in the file, for what the user is told.
    ``catalogues`` are the glass catalogues the file lists, searched for its glasses in order.
    ``curved_mirror_numbers`` are the surfaces that are curved mirrors (``zmx_curved_mirror``),
    with what was read of each. ``lens_toroids`` are the surfaces that are cylinders
    (``zmx_toroid.take_out_lens_toroids``, #403): each must be a face of a lens, which is then
    not matched to the catalogue and is turned as its cylinders say (``cylinder_turn_deg``).
    """
    curved_mirror_numbers = curved_mirror_numbers or {}
    lens_toroids = lens_toroids or {}
    file_toroids = {file_numbers[number]: toroid for number, toroid in lens_toroids.items()}
    cylinders_in_lenses: set[int] = set()
    grouping = SurfaceGrouping()
    current_surfaces: list[LensSurface] = []  # the lens being collected
    current_numbers: list[int] = []  # its file surface numbers
    current_apertures: list[ClearAperture | None] = []  # None where the file gives none
    lens_front_z = 0.0
    z = first_surface_z(surfaces)  # the vertex z of the surface being read
    unmatched_count = 0
    last_number = len(surfaces) - 2  # the last surface before the image
    glasses = {
        number: material_name(
            surfaces[number], surface_extras[number], file_numbers[number], notes, catalogues
        )
        for number in range(1, last_number + 1)
    }

    def finish_lens(medium_after: str = AIR) -> None:
        """Make a lens of the surfaces collected (with ``medium_after`` behind it), and start
        afresh."""
        nonlocal unmatched_count
        cylindrical = any(surface.is_cylinder for surface in current_surfaces)
        # A cylindrical or rectangular lens (#416) is matched to a catalogue part with its
        # rectangle and turn (#476), never to a window.
        shaped = cylindrical or has_rectangle(current_apertures)
        rotation_deg = 0.0
        if cylindrical:
            numbers = [file_numbers[number] for number in current_numbers]
            try:
                rotation_deg = cylinder_turn_deg(numbers, file_toroids)
            except ValueError as error:
                raise ZmxImportError(f"{error}.") from error
            cylinders_in_lenses.update(set(current_numbers) & lens_toroids.keys())
        matched = None
        _take_face_obscuration(grouping, surface_extras, current_numbers[0], file_numbers, -1)
        if medium_after == AIR:  # one in a medium behind the lens stays a note
            _take_face_obscuration(grouping, surface_extras, current_numbers[-1], file_numbers, 1)
        extras = [surface_extras[number] for number in current_numbers]
        matched = match_catalogue(
            current_surfaces,
            current_apertures,
            lens_front_z,
            catalog,
            own_rectangle_mm(current_apertures, rotation_deg),
            rotation_deg,
        )
        if matched is None and not shaped:
            matched = window_from_plate(current_surfaces, current_apertures, extras, lens_front_z)
        if matched is None:
            unmatched_count += 1
            matched = imported_lens(
                list(current_surfaces),
                current_apertures,
                extras,
                [file_numbers[number] for number in current_numbers],
                lens_front_z,
                unmatched_count,
                notes,
                rotation_deg,
            )
        matched.medium_after = medium_after
        grouping.add(matched, list(current_numbers), current_apertures)
        for collected in (current_surfaces, current_numbers, current_apertures):
            collected.clear()

    for surface_number, surface in enumerate(surfaces[1:-1], start=1):
        file_number = file_numbers[surface_number]
        shape = _surface_shape(surface, file_number)
        if surface_number in lens_toroids:
            shape = replace(shape, is_cylinder=True)  # its own y is its power's (#403)
        thickness = float(surface.thickness)
        extras = surface_extras[surface_number]
        aperture = _clear_aperture(surface, extras)
        face_aperture = aperture or floating_aperture(surface, extras)
        material = glasses[surface_number]
        medium = _medium_if_one(
            material, glasses.get(surface_number + 1), surface_number == last_number, extras
        )

        if surface_number in curved_mirror_numbers:
            # The unfolder has refused a mirror in glass, so no lens is being collected.
            numbers = (surface_number, file_number)
            off_axis = curved_mirror_numbers[surface_number].off_axis
            if off_axis is None:
                _take_face_obscuration(grouping, surface_extras, surface_number, file_numbers, -1)
                extras = surface_extras[surface_number]
            # A fixed DIAM is a floating aperture on a mirror too: Zemax clips there (#272).
            mirror_aperture = aperture if off_axis is not None else face_aperture
            add_curved_mirror(
                grouping, surface, z, mirror_aperture, extras, numbers, notes, off_axis
            )
        elif getattr(surface, "surface_type", "") == "paraxial":
            if current_surfaces:
                raise ZmxImportError(f"Surface {file_number} is a paraxial surface inside glass.")
            _take_face_obscuration(grouping, surface_extras, surface_number, file_numbers, -1)
            extras = surface_extras[surface_number]
            paraxial_lens = paraxial_lens_from_file(surface, z, aperture, [extras], notes)
            behind = medium_for_glass(material)
            if behind is not None and behind != AIR:
                paraxial_lens.medium_after = behind
                _note_medium(notes, file_number, behind)
            grouping.add(paraxial_lens, [surface_number], [aperture])
        elif medium is not None and current_surfaces:
            # The glass behind the back surface of the lens being collected is a medium.
            current_surfaces.append(shape)
            current_numbers.append(surface_number)
            current_apertures.append(face_aperture)
            finish_lens(medium)
            _note_medium(notes, file_number, medium)
        elif medium is not None and shape.is_flat:
            # A flat surface from air (or a medium) into a medium, with no lens of its own.
            grouping.medium_faces.append(
                MediumFace(
                    surface_number,
                    file_number,
                    extras.comment,
                    medium,
                    aperture,
                    extras.semi_diameter_mm,
                    extras.unsupported_aperture,
                    extras.obscuration,
                )
            )
        elif material != AIR:
            if not current_surfaces:
                lens_front_z = z
            current_surfaces.append(
                replace(shape, thickness_after=thickness, material_after=material)
            )
            current_numbers.append(surface_number)
            current_apertures.append(face_aperture)
        elif current_surfaces:
            # Air after glass: this surface is the back of the lens being collected.
            current_surfaces.append(shape)
            current_numbers.append(surface_number)
            current_apertures.append(face_aperture)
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
                        extras.obscuration if shape.is_flat else None,
                    )
                )
        z += thickness

    if current_surfaces:  # the image is inside glass that cannot be a medium here
        grouping.image_in_glass = True
        notes.append(
            f"The image is inside the glass behind surface {file_numbers[current_numbers[-1]]}. "
            "RayCrafter can hold that as a medium only where the glass is a model glass that "
            "starts at a flat surface or follows a lens; this is not, so the glass was given a "
            "flat back face at the image plane: rays meet the image where they do in Zemax. "
            "Moving the image plane away from the glass puts it in air."
        )
        current_surfaces.append(LensSurface(np.inf, 0.0, "air"))
        current_numbers.append(len(surfaces) - 1)  # that face is at the file's image surface
        current_apertures.append(None)
        finish_lens()
    not_in_a_lens = sorted(lens_toroids.keys() - cylinders_in_lenses)
    if not_in_a_lens:
        raise ZmxImportError(
            f"Surface {file_numbers[not_in_a_lens[0]]} is toroidal but no face of a lens; "
            "RayCrafter reads a toroidal surface only as a face of a cylindrical lens."
        )
    if unmatched_count:
        notes.append(
            f'{unmatched_count} lens(es) are not in the catalogue and were named "Imported lens N".'
        )
    grouping.image_z = z
    return grouping


def _source_medium(
    optic: Optic,
    extras: SurfaceExtras,
    file_numbers: list[int],
    notes: list[str],
    catalogues: tuple[str, ...] = (),
    first_element_surface: int | None = None,
) -> str:
    """The medium the object is in: the glass of surface 0, if RayCrafter can hold it as one.

    An object at infinity in a medium gives beams that start in it: Zemax's field angles are
    angles in object space, in its medium, as a RayCrafter beam's angle is in the source medium
    (#489). That needs the medium to reach the first lens or curved mirror
    (``first_element_surface``): RayCrafter leaves out a flat face in front of it, so the beams
    could not cross one out of the medium. Where it does not, or the glass is one RayCrafter
    cannot hold as a medium or cannot find, the beams start in air, with a note, as before #489.

    Raises
    ------
    ZmxImportError
        If a finite object is in a glass that cannot be a medium (a catalogue glass).
    """
    surfaces = optic.surfaces.surfaces
    object_surface = surfaces[0]
    if not has_finite_object(optic):
        return _medium_at_infinity(
            optic, extras, file_numbers, notes, catalogues, first_element_surface
        )
    glass = material_name(object_surface, extras, file_numbers[0], [], catalogues)
    if glass == AIR:
        return AIR
    medium = medium_for_glass(glass)
    if medium is None:
        raise ZmxImportError(
            f"The object is in a glass ({glass}) that RayCrafter cannot hold as a medium (only "
            "a model glass, or water, can fill a gap)."
        )
    _note_medium(notes, file_numbers[0], medium)
    return medium


def _medium_at_infinity(
    optic: Optic,
    extras: SurfaceExtras,
    file_numbers: list[int],
    notes: list[str],
    catalogues: tuple[str, ...],
    first_element_surface: int | None,
) -> str:
    """The source medium for an object at infinity (``_source_medium``)."""
    surfaces = optic.surfaces.surfaces
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)

    def index_behind(number: int) -> float:
        return float(np.asarray(surfaces[number].material_post.n(wavelength_um)).ravel()[0])

    object_index = index_behind(0)
    if abs(object_index - 1.0) <= 1e-6:
        return AIR
    in_air = "RayCrafter put it in air: the angles of its beams are angles in air."
    try:
        glass = material_name(surfaces[0], extras, file_numbers[0], [], catalogues)
    except ZmxImportError:
        glass = None
    medium = None if glass is None else medium_for_glass(glass)
    if medium is None:
        notes.append(
            "The object (surface 0) is at infinity in a glass that RayCrafter cannot hold as a "
            f"medium. {in_air}"
        )
        return AIR
    last_in_front = first_element_surface if first_element_surface is not None else 1
    for number in range(1, last_in_front):
        if abs(index_behind(number) - object_index) > 1e-9:
            notes.append(
                f"The object (surface 0) is at infinity in {medium_name_in_text(medium)}, which "
                f"ends at surface {file_numbers[number]}, in front of the first element. {in_air}"
            )
            return AIR
    _note_medium(notes, file_numbers[0], medium)
    return medium


def _medium_if_one(
    material: str, glass_after_next: str | None, is_last: bool, extras: SurfaceExtras
) -> str | None:
    """The medium a glass is, if it fills a gap here; None if it is glass (a lens, as before).

    ``material`` is the glass after a surface, ``glass_after_next`` that after the next surface
    (None if the next is the image), ``extras`` what the file says of the surface. The glass
    is a medium if RayCrafter can hold it as one (``medium_for_glass``) and:

    - the surface carries the marker ``zmx_export`` writes where a medium starts
      (``SurfaceExtras.marks_medium``); or
    - with no marker, it runs up to the image (a model glass block, as in a light-sheet
      chamber), or it is water or has the numbers of a built-in medium (``is_known_medium``)
      and glass follows it (where air follows, it is a lens in air).

    Any other model glass followed by glass may be a layer of a cemented lens, and stays glass.
    """
    if material == AIR:
        return None
    medium = medium_for_glass(material)
    if medium is None:
        return None
    if extras.marks_medium or is_last:
        return medium
    if glass_after_next != AIR and is_known_medium(material):
        return medium
    return None


def _take_face_obscuration(
    grouping: SurfaceGrouping,
    surface_extras: list[SurfaceExtras],
    surface_number: int,
    file_numbers: list[int],
    side: int,
) -> None:
    """If the file gives this lens face or mirror an obscuration or a spider, keep it in
    ``grouping.face_obscurations`` (to become an obstruction beside the surface, on ``side``,
    #396) and take it out of the surface's extras, so that no note says it was left out."""
    extras = surface_extras[surface_number]
    obscuration = extras.obscuration
    if obscuration is None or not obscuration.keyword:
        return
    face = AirAperture(
        surface_number, file_numbers[surface_number], extras.comment, None, "", obscuration
    )
    grouping.face_obscurations.append((face, side))
    surface_extras[surface_number] = replace(extras, unsupported_aperture="", obscuration=None)


def _note_medium(notes: list[str], file_number: int, medium: str) -> None:
    """Tell the user a glass of the file was imported as the medium of a gap."""
    where = "the object is in" if file_number == 0 else f"the glass after surface {file_number} is"
    notes.append(
        f"In the file {where} {medium_name_in_text(medium)}, which RayCrafter holds as the "
        "medium of that gap, not as glass."
    )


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


def _image_surface_aperture(
    surfaces: list, surface_extras: list[SurfaceExtras], file_numbers: list[int]
) -> AirAperture | None:
    """The aperture the file gives its image surface (the last), or None if it has none."""
    number = len(surfaces) - 1
    extras = surface_extras[number]
    aperture = _clear_aperture(surfaces[number], extras)
    if aperture is None and not extras.unsupported_aperture:
        return None
    return AirAperture(
        number, file_numbers[number], extras.comment, aperture, extras.unsupported_aperture
    )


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
        # A surface has one aperture, so an OBDC beside SQAP decentres the rectangle
        # (``read_surface_extras`` keeps it as an obscuration with no keyword).
        decentre = extras.obscuration
        return ClearAperture(
            min(extras.square_half_widths_mm),
            extras.square_half_widths_mm,
            is_off_centre=bool(decentre and (decentre.centre_x_mm or decentre.centre_y_mm)),
        )
    return None


def floating_aperture(surface, extras: SurfaceExtras) -> ClearAperture | None:
    """The floating aperture Zemax holds on a lens face or curved mirror, or None (#223, #272).

    A surface with a fixed semi-diameter (a ``DIAM`` line whose second word is 1) and no
    aperture line of its own has, in Zemax, a floating aperture whose maximum radius is that
    semi-diameter: its prescription says so, and it blocks rays beyond it. This was seen on
    every glass face of a patent lens file (US005899585) that has no ``FLAP`` lines, and on no
    face of the Zemax-saved files, which write ``FLAP``. A curved mirror has one too (evaluation
    ``mirror_fixed_diam_no_aperture``, #272: Zemax lists it and stops the same rays as with a
    ``CLAP``). It is not seen on a stop, a paraxial surface or a surface in air with air on both
    sides, so only lens faces and curved mirrors are given one (the caller's choice), and not
    the stop (whose size is the system's aperture).
    """
    if not extras.fixed_semi_diameter or not extras.semi_diameter_mm:
        return None
    if getattr(surface, "is_stop", False):
        return None
    return ClearAperture(float(extras.semi_diameter_mm))
