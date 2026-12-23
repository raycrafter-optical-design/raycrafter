"""Load a Zemax .zmx file as a RayCrafter bench: lenses, fields and image plane.

RayCrafter works with whole lenses, while a Zemax file is a list of surfaces. The file is
read by Optiland, then its surfaces are grouped into lenses: a lens is a run of surfaces
with glass between them, ending at the first surface followed by air. A paraxial surface
becomes a paraxial lens. Each glass lens is looked up in the catalogue, so a lens saved by
RayCrafter (or a vendor lens from any Zemax file) comes back with its part number,
orientation and catalogue data (``zmx_import_catalogue``, which also names the glasses); a
lens that is not found keeps its prescription and is named "Imported lens N", with each
surface's own clear aperture from the file (``zmx_import_lenses``). A flat plate of a window material becomes a window.

Media (#189, #181, #200): a glass that fills a gap (a model glass, water or a catalogue glass:
``zmx_media``) is not a lens, if the surface in front of it says so: our own
export marks it with a comment (``zmx_media.MEDIUM_MARKER``); without one, only Zemax's water, a
built-in medium's numbers, glass that runs to the image, and an object's glass count
(``medium_if_one``), so a cemented stack of model glasses stays one lens. Behind the back surface
of a lens or window it is that element's ``medium_after``; after a flat surface that no lens owns
(a chamber's wall) it is held by an aperture there, sized to the file's aperture or to pass the
file's rays; the glass of surface 0 is the source medium (also for an object at infinity, #489).
So an image inside glass is an image in a medium, and the analyses that need a focus behind the
last element work. Where that glass starts at a curved surface with no lens of its own, a thin
lens of the same glass holds the curve.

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

A thickness that Zemax solves for the marginal ray's height when it opens the file is solved
here too, before anything else is read (``zmx_thickness_solves``, #491).

Some things a Zemax file can describe have no place in RayCrafter yet. Tilts, decentres,
mirrors that are neither simple folds nor scanning mirrors (see ``zmx_unfold``: one first in
collimated light, whose angles become fields, ``zmx_galvo``; or scanning mirrors part way along
the path, ``zmx_scanner``, #387), and surfaces other
than spheres, conics and even aspheres without an r^2 term make the import fail with
``ZmxImportError``;
so does a surface tilted or decentred by SCBD, which Optiland does not read.
Others are simplified, and each simplification is reported in ``ZmxImport.notes`` so the user
can be told (such as an image surface with odd aspheric terms, made flat), as is a file with
several configurations (only one is imported, unless they turn a scanning mirror). A spherical,
conic, even aspheric or toroidal image surface is imported as it is.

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
from optiland.geometries import EvenAsphere, Plane, StandardGeometry
from optiland.optic import Optic

from raycrafter.core.field_colours import start_automatic_rule
from raycrafter.core.glass_catalogues import (
    file_catalogues,
)
from raycrafter.core.image_surface import (
    FLAT_IMAGE,
    SMALLEST_IMAGE_RADIUS_MM,
    ImageShape,
    checked_image_shape,
)
from raycrafter.core.materials import AIR
from raycrafter.core.optic_builder import is_diverging
from raycrafter.core.prescription import (
    LensSurface,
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
from raycrafter.core.zmx_errors import decode_zmx
from raycrafter.core.zmx_folds import (
    in_path_order,
    mirror_faces,
    placed_mirrors,
    refuse_folds_in_glass,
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
from raycrafter.core.zmx_import_catalogue import (
    match_catalogue,
    material_name,
    name_catalogue_mirror,
    read_catalogues,
)
from raycrafter.core.zmx_import_fields import (
    aiming_notes,
    apply_apodization,
    fields_from_optic,
    file_vignetting_factors,
    filled_front_stop_radius_mm,
    launches_at_paraxial_pupil,
    mark_stop,
    ray_aiming_kind,
    refine_image_height_angles,
    set_fill_fraction_to_the_pupil,
    settle_stop_in_air,
    stop_in_air,
    used_source_plane_mark,
    vignetting_factor_notes,
)
from raycrafter.core.zmx_import_lenses import (
    has_rectangle,
    imported_lens,
    lens_semi_aperture,
    own_rectangle_mm,
    paraxial_lens_from_file,
)
from raycrafter.core.zmx_import_media import (
    curved_front_thickness_mm,
    medium_if_one,
    note_medium,
    object_medium,
    source_medium_kept,
)
from raycrafter.core.zmx_import_surfaces import (
    AirAperture,
    ClearAperture,
    MediumFace,
    SurfaceExtras,
    SurfaceGrouping,
    clear_aperture,
    first_surface_z,
    floating_aperture,
    image_surface_aperture,
    marked_source_plane,
    read_surface_extras,
    surface_shape,
    surface_z_values,
    take_face_obscuration,
)
from raycrafter.core.zmx_media import (
    medium_for_glass,
    window_from_plate,
)
from raycrafter.core.zmx_obstructions import obstructions_from_air
from raycrafter.core.zmx_optiland_text import for_optiland, raycrafter_glasses
from raycrafter.core.zmx_plate import ZmxTiltedPlate, tilt_imported_plates
from raycrafter.core.zmx_scanner import apply_scanners
from raycrafter.core.zmx_thickness_solves import StraightSystem, solve_thicknesses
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
    text = decode_zmx(content)
    # A virtual stop's path back is taken out, and its pivot given to the beams last (#433).
    text, virtual_stop_mm = take_out_virtual_stop(text)
    # Optiland warns about catalogue and glass details that do not matter here, also later
    # on, when it first looks up a glass's refractive index.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The thicknesses Zemax solves when it opens the file (#491).
        text, solve_notes = solve_thicknesses(text, _system_to_solve)
        system = _read_straight_system(text)
        unfolded, plates, optic = system.unfolded, system.plates, system.optic
        straight_text, image_toroid = system.text, system.image_toroid
        lens_toroids = system.lens_toroids
        folds = unfolded.folds if unfolded else []
        curved_mirrors = unfolded.curved_mirrors if unfolded is not None else []

        surfaces = optic.surfaces.surfaces
        file_numbers = _file_surface_numbers(unfolded, len(surfaces))
        spider_turns_deg = unfolded.spider_turns_deg if unfolded is not None else {}
        surface_extras = read_surface_extras(straight_text, len(surfaces), spider_turns_deg)
        # A galvo's configurations become fields (zmx_galvo), and say so themselves.
        galvo = unfolded.galvo if unfolded is not None else None
        scan = read_galvo_scan(text, galvo) if galvo is not None else None
        scanning = unfolded.scanners if unfolded is not None else []
        notes: list[str] = [] if scan is not None or scanning else _configuration_notes(text)
        notes += solve_notes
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
        # RayCrafter's own source plane, in front of a stop the beams fill (#548, #555).
        marked_source_surface = used_source_plane_mark(
            optic,
            marked_source_plane(surface_extras),
            None if first_front is None else first_front[1],
        )
        source_medium = object_medium(
            optic,
            surface_extras[0],
            file_numbers,
            notes,
            catalogues,
            None if first_front is None else first_front[1],
            marked_source_surface,
        )
        shape = _image_shape(surfaces[-1], image_toroid, notes)
        surface_z = surface_z_values(surfaces)
        faces = mirror_faces(folds, surface_z)
        refuse_folds_in_glass(faces, grouping)

        ray_extent = traced_ray_extent(optic, faces)
        reach = None if ray_extent is None else ray_extent.radius
        size_curved_mirrors(grouping.unsized_mirrors, reach, notes)
        fields_fill_stop = mark_stop(optic, grouping, notes, file_numbers)
        front_pupil_mm = filled_front_stop_radius_mm(text, optic, grouping)  # (#550, #556)
        fields_fill_stop |= front_pupil_mm is not None
        air_stop = stop_in_air(
            optic, grouping, surface_extras, ray_extent, notes, file_numbers, marked_source_surface
        )
        if air_stop is not None:
            fields_fill_stop = True  # interior, or a floated front (#547, #555)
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
            marked_source_surface,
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
            image_surface_aperture(surfaces, surface_extras, file_numbers), ray_extent, notes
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
        # Surfaces that became an element of their own, which can hold a medium behind it. A
        # face obstruction carries a fractional number (its face's number +- 0.25): left out.
        surfaces_made_elements = {
            int(surface_number)
            for _, surface_number in [*air_apertures, *obstructions]
            if surface_number == int(surface_number)
        }
        if air_stop is not None:
            surfaces_made_elements.add(air_stop.surface_number)  # a stop in front (#555)
        source_medium = source_medium_kept(
            optic, source_medium, first_lens_surface, surfaces_made_elements, file_numbers, notes
        )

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
        image_conic=shape.conic,
        image_aspheric_coefficients=shape.aspheric_coefficients,
        image_semi_aperture_mm=image_semi_aperture_mm,
        fields=imported_fields.fields,
        source_z=source_z,
        source_gap_locked=imported_fields.source_gap_locked,
        source_medium=source_medium,
        colour_rule=imported_fields.colour_rule,
        fields_fill_stop=fields_fill_stop,
        selected_field_index=selected_field_index,
    )
    # A fold mirror sends the light back into the medium in front of it (#201).
    for index, placed in enumerate(state.elements):
        if any(placed is mirror for mirror in mirrors):
            placed.medium_after = state.medium_behind(index - 1)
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
        pupil_radius_mm = disc[1] if disc else front_pupil_mm
        set_fill_fraction_to_the_pupil(optic, state, notes, pupil_radius_mm)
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


@dataclass
class _StraightFile:
    """A file's text made straight, and the Optiland system read from it.

    Attributes
    ----------
    text : str
        The straight text Optiland read: unfolded, with its toroids taken out.
    optic : Optic
        The system, with RayCrafter's glasses and curved mirrors.
    unfolded : UnfoldedZmx or None
        What was taken out of a file that needed unfolding.
    plates : list of ZmxTiltedPlate
        The flat plates the file tilts, straight here (#425).
    image_toroid : ImageToroid or None
        A toroidal image surface, taken out of the text.
    lens_toroids : dict of int to LensToroid
        The cylindrical lens surfaces (#403), read as surfaces of revolution.
    """

    text: str
    optic: Optic
    unfolded: UnfoldedZmx | None
    plates: list[ZmxTiltedPlate]
    image_toroid: ImageToroid | None
    lens_toroids: dict[int, LensToroid]


def _read_straight_system(text: str) -> _StraightFile:
    """Make a file's text straight and read it with Optiland."""
    unfolded = unfold_zmx_text(text) if needs_unfolding(text) else None
    # A flat plate tilted by SCBD and back is imported untilted, and tilted on the bench (#425).
    if unfolded is None:
        straight_text, plates = refuse_surface_tilts(text)
    else:
        straight_text, plates = unfolded.text, unfolded.plates
    straight_text, image_toroid = take_out_image_toroid(straight_text)
    try:  # cylindrical lens surfaces (#403), read as surfaces of revolution and marked after
        straight_text, lens_toroids = take_out_lens_toroids(straight_text)
    except ValueError as error:
        raise ZmxImportError(f"{error}.") from error
    optic = _read_optic(straight_text)
    if unfolded is not None:
        give_power(optic, unfolded.curved_mirrors)  # before anything traces the system
    return _StraightFile(straight_text, optic, unfolded, plates, image_toroid, lens_toroids)


def _system_to_solve(text: str) -> StraightSystem:
    """The straight system of a file's text, for its thickness solves."""
    system = _read_straight_system(text)
    file_numbers = _file_surface_numbers(system.unfolded, len(system.optic.surfaces.surfaces))
    why_not = ""
    if system.lens_toroids:  # read as round: the ray would be wrong
        why_not = "the file has cylindrical lenses"
    elif system.plates:  # read as untilted
        why_not = "the file has a tilted plate"
    return StraightSystem(system.optic, file_numbers, why_not)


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

    def index_behind(position: int) -> float:
        return float(np.ravel(surfaces[position].material_post.n(wavelength_um))[0])

    indices = [
        (index_behind(position - 1), index_behind(position), index_behind(position + 1))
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


def _image_shape(image_surface, toroid: ImageToroid | None, notes: list[str]) -> ImageShape:
    """The shape of the file's image surface, as RayCrafter keeps it.

    A flat, spherical, conic, even aspheric or toroidal image is imported (#191, #195);
    unfolding has already turned its signs into the path's where there are fold mirrors.
    Otherwise a curved image is made flat, with a note. ``toroid`` is what ``zmx_toroid`` took
    out of a toroidal image; ``image_surface`` then has its tangential curve alone.
    """
    geometry = image_surface.geometry
    tangential_mm = _flat_as_inf(float(getattr(geometry, "radius", math.inf)))
    sagittal_mm = tangential_mm if toroid is None else _flat_as_inf(toroid.sagittal_radius_mm)
    conic = float(getattr(geometry, "k", 0.0) or 0.0)
    coefficients = [float(value) for value in getattr(geometry, "coefficients", None) or ()]
    # Exact types: subclasses of these (an odd asphere, say) have terms of other powers.
    is_lens_shape = toroid is None and type(geometry) in (Plane, StandardGeometry, EvenAsphere)
    has_other_terms = any(coefficients) or (toroid is not None and toroid.has_other_terms)
    if math.isinf(tangential_mm) and math.isinf(sagittal_mm) and not has_other_terms:
        return FLAT_IMAGE
    if not is_lens_shape and (has_other_terms or conic != 0.0):
        why = "it is neither a conic with even aspheric terms nor a plain toroid"
    elif min(abs(tangential_mm), abs(sagittal_mm)) < SMALLEST_IMAGE_RADIUS_MM:
        why = f"a radius of it is under {SMALLEST_IMAGE_RADIUS_MM:g} mm"
    else:
        return checked_image_shape(tangential_mm, sagittal_mm, conic, coefficients)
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


def _read_optic(text: str) -> Optic:
    """The text of a ZMX file as an Optiland system, with RayCrafter's own glasses.

    Optiland reads the text as ``zmx_optiland_text.for_optiland`` gives it (its glasses with
    RayCrafter's n_d and V_d, no pickups, no fixed semi-diameters), and each surface is then
    given RayCrafter's material of its glass, the bench's, and paraxial ray aiming. Optiland can
    only read a file, so a temporary one is made (UTF-16, the encoding Optiland tries first) and always deleted.

    Raises
    ------
    ZmxImportError
        If Optiland cannot read the file, or a model glass is no glass.
    """
    glasses = raycrafter_glasses(text)
    handle, temporary_path = tempfile.mkstemp(suffix=".zmx")
    try:
        with os.fdopen(handle, "w", encoding="utf-16") as file:
            file.write(for_optiland(text))
        optic = load_zemax_file(temporary_path)
    except Exception as error:  # Optiland raises many kinds of error for a bad file
        raise ZmxImportError(f"Optiland could not read the file: {error}") from error
    finally:
        os.unlink(temporary_path)
    surfaces = optic.surfaces.surfaces
    for place, material in glasses.items():
        if place < len(surfaces):
            surfaces[place].material_post = material
    # From 0.7.0 Optiland aims rays itself where the file asks for real aiming (RAIM). The import
    # reads RAIM itself and aims the beams as Zemax does (#204, ``zmx_import_fields``); its
    # traces of Optiland's system are of rays aimed paraxially, as before.
    optic.ray_tracer.set_aiming("paraxial")
    return optic


# --------------------------------------------------------------------------- lenses


def _object_glass(
    surfaces: list, surface_extras: list[SurfaceExtras], catalogues: tuple[str, ...]
) -> str:
    """The glass the object is in, or words that name none if RayCrafter has no data for it
    (what the user is told of it is ``zmx_import_media.object_medium``'s to say)."""
    try:
        return material_name(surfaces[0], surface_extras[0], 0, [], catalogues)
    except ZmxImportError:
        return "an unknown glass"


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
    (``zmx_media.medium_for_glass``) is one instead where it fills a gap (see ``zmx_import_media.medium_if_one``):
    behind the back surface of the lens in front of it (``finish_lens``), or after a flat
    surface with no lens of its own (a ``MediumFace``), or, up to the image, after a curved one
    (a thin lens of the same glass holds the curve, #200).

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
    glasses = {0: _object_glass(surfaces, surface_extras, catalogues)}
    for number in range(1, last_number + 1):
        # A curved mirror sends the light back into the glass in front of it (#201).
        glasses[number] = (
            glasses[number - 1]
            if number in curved_mirror_numbers
            else material_name(
                surfaces[number], surface_extras[number], file_numbers[number], notes, catalogues
            )
        )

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
        take_face_obscuration(grouping, surface_extras, current_numbers[0], file_numbers, -1)
        if medium_after == AIR:  # one in a medium behind the lens stays a note
            take_face_obscuration(grouping, surface_extras, current_numbers[-1], file_numbers, 1)
        extras = [surface_extras[number] for number in current_numbers]
        matched = match_catalogue(
            current_surfaces,
            current_apertures,
            lens_front_z,
            catalog,
            own_rectangle_mm(current_apertures, rotation_deg),
            rotation_deg,
            [surface.comment for surface in extras],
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
        shape = surface_shape(surface, file_number)
        if surface_number in lens_toroids:
            shape = replace(shape, is_cylinder=True)  # its own y is its power's (#403)
        thickness = float(surface.thickness)
        extras = surface_extras[surface_number]
        aperture = clear_aperture(surface, extras)
        face_aperture = aperture or floating_aperture(surface, extras)
        material = glasses[surface_number]
        medium = medium_if_one(
            material, glasses.get(surface_number + 1), surface_number == last_number, extras
        )

        if surface_number in curved_mirror_numbers:
            mirror_medium = medium_for_glass(material)
            if current_surfaces or mirror_medium is None:
                raise ZmxImportError(
                    f"The mirror at surface {file_number} is inside glass ({material}); "
                    "RayCrafter's mirrors are in air or in a medium."
                )
            numbers = (surface_number, file_number)
            off_axis = curved_mirror_numbers[surface_number].off_axis
            if off_axis is not None:
                if off_axis.has_aperture:
                    name_catalogue_mirror(off_axis.mirror, off_axis.comments, catalog)
            else:
                take_face_obscuration(grouping, surface_extras, surface_number, file_numbers, -1)
                extras = surface_extras[surface_number]
            # A fixed DIAM is a floating aperture on a mirror too: Zemax clips there (#272).
            mirror_aperture = aperture if off_axis is not None else face_aperture
            add_curved_mirror(
                grouping,
                surface,
                z,
                mirror_aperture,
                extras,
                numbers,
                notes,
                off_axis,
                mirror_medium,
            )
            if off_axis is None and mirror_aperture is not None:
                # Some vendor files name the part on the surface in front, as for a parabola.
                in_front = surface_extras[surface_number - 1].comment
                comments = [extras.comment, in_front]
                name_catalogue_mirror(grouping.curved_mirrors[-1], comments, catalog)
        elif getattr(surface, "surface_type", "") == "paraxial":
            if current_surfaces:
                raise ZmxImportError(f"Surface {file_number} is a paraxial surface inside glass.")
            take_face_obscuration(grouping, surface_extras, surface_number, file_numbers, -1)
            extras = surface_extras[surface_number]
            paraxial_lens = paraxial_lens_from_file(surface, z, aperture, [extras], notes)
            behind = medium_for_glass(material)
            if behind is not None and behind != AIR:
                paraxial_lens.medium_after = behind
                note_medium(notes, file_number, behind)
            grouping.add(paraxial_lens, [surface_number], [aperture])
        elif medium is not None and current_surfaces:
            # The glass behind the back surface of the lens being collected is a medium.
            current_surfaces.append(shape)
            current_numbers.append(surface_number)
            current_apertures.append(face_aperture)
            finish_lens(medium)
            note_medium(notes, file_number, medium)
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
                    continues=material == glasses[surface_number - 1],
                )
            )
        elif medium is not None and surface_number == last_number:
            # One curved surface, and its glass runs up to the image: a thin lens of the glass
            # holds the curve, and the gap behind it the same glass as a medium (#200).
            size_mm = lens_semi_aperture([face_aperture], [extras])
            depth_mm = curved_front_thickness_mm(shape, size_mm, thickness)
            lens_front_z = z
            current_surfaces.append(replace(shape, thickness_after=depth_mm, material_after=medium))
            current_surfaces.append(LensSurface(np.inf, 0.0, AIR))
            current_numbers += [surface_number, surface_number + 1]
            current_apertures += [face_aperture, None]
            finish_lens(medium)
            note_medium(notes, file_number, medium)
            notes.append(
                f"Surface {file_number} is curved, so it was imported as the front of a lens of "
                f"that glass, {depth_mm:.3g} mm thick. The flat back face of the lens, in the "
                "same glass, bends no light."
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
