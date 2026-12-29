"""Save a RayCrafter bench as a Zemax .zmx file.

Optiland writes the file, from the system ``optic_builder`` builds, and its text is then
corrected where Zemax would otherwise understand it differently. Each correction is a
function of the file's lines, and says what Optiland writes and what Zemax needs. Every one
is listed in ``optiland_fix.md``.

Zemax gives every field the same object and entrance pupil, so those come from the selected
field. Every field's angle and wavelength is written (each once), with the selected field's
wavelength as the primary one. Which side of the axis a field is on is written only where the
bench is not the same on both sides (``zmx_export_fields``, #518). Field offsets are exported
only where they have every beam cross the axis at one place (a pivot, below). A finite object is
written as one: object distance, object-space NA and object heights (each point's distance from the
axis, on a bench that is round about it).

A Zemax file has one stop, and its tilted beams turn about it. RayCrafter's beams turn about
the source plane, so when that is in front of the first surface (or on it, when the first
surface is an aperture in front of the lens that carries the stop, such as a cage cube's entry
face, #549) and the fields do not fill a stop, the file gets one more surface: a flat one at the
source plane, in the medium there, which carries the stop, with the beam's width there as the
entrance pupil diameter.
It is surface 1, so every later surface has a number one higher than in RayCrafter. A source
plane behind apertures or obstructions that stand in front of it gets that surface too, behind
theirs (#553).
Beams imported to pivot in the pupil of a stop on an off-axis parabola keep it: the stop goes
on the mirror's surface instead (``zmx_off_axis_mirror.stop_on_the_face``, #406). Beams that pivot
anywhere else, all at one place (a stop inside a lens imported with ray aiming off, a mirror
moved off its pivot, #433, or offsets that aim them at a stop they do not fill), get a virtual
stop there: a flat surface in air at the pivot, as
surface 1, and a thickness back from it to the source plane, negative when the pivot is behind
it (``virtual_stop_pivot_z``, ``put_stop_at_pivot``), so later surfaces are numbered two higher.
Zemax's paraxial entrance pupil is then the pivot, as nothing is in front of the stop. Other
pivots are listed as left out (``file_pivot_z_mm``, ``zmx_left_out``). Beams that fill a stop
keep it on its surface; unless the stop is on the front of the first lens, a source plane in
front of the first surface then gets a flat surface 1 of its own, marked as the source plane in
its comment, so that the importer puts it back there, with what is in front of the first lens
(``put_source_plane_surface``, #548; a stop in front of the first lens, #555).

If the output is afocal (``availability.has_afocal_output``), the file ticks Zemax's "Afocal
Image Space", so that its distortion is measured on the angles of the leaving rays.

A Gaussian beam profile is written as Zemax's Gaussian pupil apodization, with the factor
that gives its fill factor (``set_gaussian_apodization``), where the file's entrance pupil is
the beam's edge.

An obstruction is a flat surface with Zemax's obscuration of its body's shape (``OBSC``,
``ELOB`` or ``SQOB``, decentred by ``OBDC``); its spider vanes are Zemax's spider (``SPID``) on
a second surface, turned by coordinate breaks about z where they are off Zemax's arm directions
(``zmx_obstructions``, #374, #393, #418).

A beam splitter cube that turns the light is written as its glass with a mirror in it
(``zmx_cube``, #592); one that does not, as a square plate.
A cage cube's openings are round apertures, the largest circle inside each, around its optic
(``cage_cubes.with_round_openings``, #471).

The front surface of a catalogue lens has its part number as the comment (``name_parts``).

Where a lens lets light through is written as the aperture and the semi-diameter (``CLAP`` or
``SQAP``, and ``DIAM``), and the outside size of its glass, where that is larger, as the mechanical
semi-diameter (``MEMA``, ``write_outside_sizes``, #145).

A gap's medium is the glass of the surface in front of it, and is written as a model glass
(``zmx_media``, which says how a window's material and the image's medium are written too).

Fold mirrors are not in the system Optiland writes (a fold mirror changes no distance). Their
folds are put into the corrected text as the last step, by ``zmx_fold_export``: a coordinate
break, the mirror and a second break for each, with the signs of the surfaces behind an odd
number of them reversed. A curved mirror is in the system Optiland writes, as the surface the
light meets; ``zmx_fold_export`` makes it a Zemax mirror and folds back what is behind it (#380).
A scanning mirror part way along the path gets breaks of its own round its mirror, and the
file one configuration per scan position (``zmx_scanner``, #387).
A cylindrical lens is Zemax's ``TOROIDAL``, and a rectangular one has a rectangular aperture,
turned by 0 or 90 degrees only (``zmx_cylinders``, #365).
A rectangular window or aperture has a rectangular aperture too (#23).
A tilted flat plate gets a coordinate break on each side, which turn it as the bench does and
bring the axis behind back to the bench's (``zmx_plate_export``, #425).
A mirror that turns the light in a direction a file cannot hold is refused with ``ValueError``
before anything is written, so there is never a partial file.
"""

from __future__ import annotations

import math
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from optiland.fileio import save_zemax_file
from optiland.geometries import Plane
from optiland.materials import IdealMaterial
from optiland.optic import Optic

from raycrafter.core import cage_cubes, field_launch, scanners
from raycrafter.core.availability import has_afocal_output
from raycrafter.core.beam_profile import is_gaussian
from raycrafter.core.fields import pivoted
from raycrafter.core.glass_catalogues import find_glass
from raycrafter.core.image_surface import (
    image_shape,
)
from raycrafter.core.materials import AIR
from raycrafter.core.mirror_optiland import OffAxisParabolaGeometry
from raycrafter.core.model_glass import ZemaxModelGlass
from raycrafter.core.optic_apertures import take_off_own_outlines
from raycrafter.core.optic_builder import (
    build_optic_for_beam,
    build_optic_for_object,
    glass,
    object_distance_mm,
    unfilled_stop_element,
)
from raycrafter.core.plate_tilt import tilted_plates
from raycrafter.core.prescription import surfaces_in_air
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.stop import filled_stop
from raycrafter.core.zmx_cube import with_diagonals
from raycrafter.core.zmx_cylinders import check_writable, take_out_turns, write_rectangles
from raycrafter.core.zmx_emitter_points import put_object_in_tissue
from raycrafter.core.zmx_errors import read_zmx_text
from raycrafter.core.zmx_export_fields import (
    exported_heights,
    exported_tilts,
    write_vignetting_factors,
)
from raycrafter.core.zmx_fold_export import (
    MIN_SOURCE_GAP_MM,
    ascii_comment,
    check_foldable,
    insert_folds,
    medium_lines,
    surfaces_before_source_plane,
    without_fold_mirrors,
)
from raycrafter.core.zmx_import_surfaces import (
    MATERIAL_MARKER,
    MEDIUM_MARKER,
    SOURCE_PLANE_MARKER,
)
from raycrafter.core.zmx_media import (
    medium_surface_numbers,
    named_material,
    named_materials,
    named_model_glasses,
    window_catalogues,
)
from raycrafter.core.zmx_obstructions import (
    separate_spiders,
    turn_spiders,
    write_obscurations,
)
from raycrafter.core.zmx_off_axis_mirror import stop_on_the_face, vertex_plane_z
from raycrafter.core.zmx_plate_export import mark_plates, untilted_plates, write_plate_tilts
from raycrafter.core.zmx_scanner import write_scanners
from raycrafter.core.zmx_toroid import write_image_toroid, write_lens_toroids
from raycrafter.lenscatalog import vendors

DEFAULT_GLASS_CATALOGUE = "SCHOTT"  # named when no lens on the bench says which it needs
SAME_PIVOT_MM = 1e-6  # two pivots (or a pivot and the source plane) this close are one place
# Beams with an offset that cross the axis further than this from the source plane are (nearly)
# parallel to it: no place to put a stop.
FURTHEST_PIVOT_MM = 10_000.0


def save_zmx(state: OpticalState, file_path: str) -> None:
    """Write the system to a Zemax .zmx file (see this module's docstring for what is kept).

    Fold mirrors are left out of the system Optiland writes, and put into its text last
    (``zmx_fold_export``), which also makes each curved mirror's surface a mirror. A design
    that cannot be written (a mirror turning the light in a direction other than +x, -x, +y
    or -y, a black box, a datasheet objective, or a cylindrical or rectangular lens turned other
    than by 0 or 90 degrees) raises ``ValueError``, and no file is written.

    Parameters
    ----------
    state : OpticalState
        The bench.
    file_path : str
        Where to write the file.
    """
    # The medium the source plane is in, on the bench with its cubes: a cube's entry face on the
    # source plane becomes an aperture there in the copy written, which counts as in front of the
    # source plane and so would put the source in the air behind it (#549).
    source_medium = state.medium_at_source()
    # A cage cube is written as round apertures and its optic (#471).
    state = cage_cubes.with_round_openings(state)
    check_foldable(state)
    # The diagonal of a beam splitter cube that turns the light is one more fold mirror (#592).
    state = with_diagonals(state)
    boxes = [lens.name for lens in state.lenses if lens.is_black_box]
    if boxes:
        raise ValueError(
            f"{', '.join(boxes)} cannot be written to a ZMX file: Zemax would need the "
            "vendor's own black-box file, which RayCrafter does not have"
        )
    objectives = [lens.name for lens in state.lenses if lens.is_objective]
    if objectives:
        raise ValueError(
            f"{', '.join(objectives)} cannot be written to a ZMX file: a datasheet objective has "
            "no prescription (a paraxial lens would change its rays: a tangent, not a sine "
            "mapping)"
        )
    check_writable(state)  # no acylinder turned by 90 degrees (#365, #403)
    # A fold mirror changes no distance; it is added to the text. Curved mirrors stay.
    straight = without_fold_mirrors(state)
    # Decided on the whole bench: a fold mirror in front of the mirror rules it out.
    stop_on_mirror = stop_on_the_face(state) is not None
    # A tilted plate is written untilted, and its breaks put round it last (#425).
    optic = _optic_for_export(untilted_plates(straight), state, stop_on_mirror)
    _put_object_in(optic, source_medium, straight)
    toroids, rectangles = take_out_turns(optic)
    take_off_own_outlines(optic)
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder) / "design.zmx"
        with warnings.catch_warnings():
            # Glasses missing from Zemax's catalogue are written as model glass; that warning
            # is expected.
            warnings.simplefilter("ignore")
            save_zemax_file(optic, str(scratch))
        lines = read_zmx_text(scratch).split("\n")  # UTF-16 from Optiland 0.7.0
    lines = mark_plates(lines, straight)
    lines = name_parts(lines, straight)
    named_glasses = named_model_glasses(optic)
    lines = write_model_glasses(lines, {**model_glasses(optic), **named_glasses})
    lines = mark_materials(lines, named_materials(optic))
    lines = take_out_image_glass(lines)
    lines = mark_media(lines, medium_surface_numbers(straight, source_medium))
    lines = write_image_aperture(lines, straight.image_semi_aperture_mm)
    lines = write_obscurations(lines, straight)
    lines = fix_semi_diameters(lines)
    lines = write_lens_toroids(lines, toroids)
    lines = write_rectangles(lines, rectangles)
    lines = write_filled_part_of_stop(lines, straight)  # after the rectangles' semi-diameters
    lines = write_outside_sizes(lines, straight)
    lines = write_image_toroid(lines, image_shape(straight))
    lines = set_glass_catalogues(lines, glass_catalogues(straight))
    lines = set_ray_aiming(lines, real=straight.fields_fill_stop)
    lines = write_vignetting_factors(lines, state)
    if is_gaussian(straight):
        fill_factor = straight.gaussian_fill_factor
        if shaped_by_scanner(state):
            # The scanner's face cuts the beam, not an edge of its own: the file's pupil is wide
            # enough for the face to do it, and the apodization keeps the beam's 1/e^2 width.
            lines = set_entrance_pupil_diameter(
                lines, SCANNER_PUPIL_OVER_BEAM * beam_width_mm(state)
            )
            fill_factor = 1.0 / SCANNER_PUPIL_OVER_BEAM
        lines = set_gaussian_apodization(lines, fill_factor)
    if has_afocal_output(straight):
        lines = set_afocal_image_space(lines)
    gap_mm = source_plane_stop_gap_mm(straight, stop_on_mirror)
    if gap_mm is not None:
        beam = straight.selected_field
        assert isinstance(beam, BeamField)  # an object point gets no stop there
        distance_mm = object_distance_mm(beam.vergence_dioptres)
        # Behind any surfaces in front of the source plane, where it is behind the first (#553).
        before = surfaces_before_source_plane(straight)
        lines = put_stop_at_source_plane(lines, gap_mm, distance_mm, before)
    source_gap_mm = source_plane_surface_gap_mm(straight)
    if source_gap_mm is not None:
        lines = put_source_plane_surface(lines, source_gap_mm)
    lines = put_object_in_tissue(lines, straight)
    lines = insert_folds(lines, state)  # it renumbers the surfaces
    lines = write_plate_tilts(lines, state)  # breaks round each tilted plate; renumbers too
    lines = separate_spiders(lines)  # a second surface for a spider beside a body
    lines = turn_spiders(lines, straight)  # breaks about z round a spider turned off Zemax's arms
    pivot_z = virtual_stop_pivot_z(straight, stop_on_mirror)
    if pivot_z is not None and gap_mm is not None:  # in front of every break: after the folds
        # Back to the surface written for the source plane, which is on the first surface if
        # an aperture stands in front of the source plane (gap_mm 0, #433).
        source_surface_z = straight.first_surface_z() - gap_mm
        lines = put_stop_at_pivot(lines, source_surface_z - pivot_z)
    lines = write_scanners(lines, state)  # then the scanners' own breaks, and configurations
    # The same bytes on every system: text mode would end lines in "\r\n" on Windows (#584).
    Path(file_path).write_text("\n".join(lines), encoding="utf-8", newline="\n")


def name_parts(lines: list[str], state: OpticalState) -> list[str]:
    """Give the front surface of each vendor's lens its part number as the comment, as the
    vendors' own files do: the importer cannot tell coated variants of a lens apart by their
    prescription (``zmx_import_catalogue.match_catalogue``, #508).

    ``lines`` is the file as Optiland wrote it from ``state``, with no comments yet: the marks
    of media and materials go behind the part number (``mark_media``).
    """
    part_numbers: dict[int, str] = {}
    surface_number = 1
    for element in state.elements:
        if isinstance(element, PlacedLens) and element.vendor is not None and element.surfaces:
            part_numbers[surface_number] = ascii_comment(element.part_number)
        surface_number += element.surface_count
    named: list[str] = []
    for number, block in enumerate(_surface_blocks(lines), start=-1):  # the header is -1
        if number in part_numbers:
            block = [block[0], f"  COMM {part_numbers[number]}", *block[1:]]
        named += block
    return named


def _optic_for_export(
    state: OpticalState, whole_bench: OpticalState, stop_on_mirror: bool = False
) -> Optic:
    """The Optiland system to write, with the selected field's object and pupil and every
    field's angle (or object height) and wavelength (``stop_on_mirror`` as for
    ``source_plane_stop_gap_mm``). ``whole_bench`` has the fold mirrors and plate tilts that
    ``state`` is without: they decide which signs matter (``zmx_export_fields``)."""
    selected = state.selected_field
    if isinstance(selected, ObjectPoint):
        heights_mm = exported_heights(whole_bench)
        optic = build_optic_for_object(
            state,
            selected,
            field_heights_mm=[height_y for height_y, _ in heights_mm],
            field_heights_x_mm=[height_x for _, height_x in heights_mm],
        )
        _stop_where_points_aim(optic, state)
    else:
        angles = exported_tilts(whole_bench)
        if source_plane_stop_gap_mm(state, stop_on_mirror) is None:
            # Zemax's object and pupil are at the first lens, so describe the beam there.
            beam = field_launch.beam_at_first_lens(state, selected)
        else:
            beam = selected  # the pupil is the beam as it is at the source plane
        optic = build_optic_for_beam(
            state,
            beam,
            field_angles=[angle_y for angle_y, _ in angles],
            field_angles_x=[angle_x for _, angle_x in angles],
        )
    for wavelength_nm in sorted({field.wavelength_nm for field in state.fields}):
        if wavelength_nm != selected.wavelength_nm:
            optic.wavelengths.add(wavelength_nm / 1000.0)
    _plain_off_axis_mirrors(optic)
    return optic


def _put_object_in(optic: Optic, medium: str, state: OpticalState) -> None:
    """Give the object surface the medium of the source plane on the whole bench, where the
    bench written (``state``, its cubes as apertures) has another (#549)."""
    if medium != state.medium_at_source():
        optic.surfaces.surfaces[0].material_post = (
            IdealMaterial(n=1.0) if medium == AIR else glass(medium)
        )


def _stop_where_points_aim(optic: Optic, state: OpticalState) -> None:
    """Put the stop on the first curved mirror, where it is in front of every lens and the
    fields fill no stop (#547).

    RayCrafter aims an object point's rays at the front of the first lens or curved mirror
    (``OpticalState.first_lens_z``); a stop there, with nothing in front that images it, is
    Zemax's paraxial entrance pupil, which it aims at with ray aiming off. ``optic_builder``
    puts the stop on the first lens, behind the mirror. An off-axis parabola's stop is then
    written as a flat surface where the path meets its face (``zmx_fold_export``).
    """
    focusing = state.focusing_elements
    if filled_stop(state) is not None or not focusing or not isinstance(focusing[0], PlacedMirror):
        return
    surface_number = 1  # Optiland's surface 0 is the object
    for element in state.elements:
        if element is focusing[0]:
            optic.surfaces.stop_index = surface_number
            return
        surface_number += element.surface_count


def _plain_off_axis_mirrors(optic: Optic) -> None:
    """Make each off-axis parabola's surface a flat one with no aperture, which Optiland can
    write: ``zmx_fold_export`` puts the mirror and its breaks in its place (#376)."""
    for surface in optic.surfaces.surfaces:
        if isinstance(surface.geometry, OffAxisParabolaGeometry):
            surface.geometry = Plane(surface.geometry.cs)
            surface.aperture = None


def source_plane_stop_gap_mm(state: OpticalState, stop_on_mirror: bool = False) -> float | None:
    """How far (mm) the source plane is in front of the first surface, if the file's stop
    belongs there; None if the stop stays on a surface of the bench.

    It belongs at the source plane for beams that do not fill a stop, when the source plane
    is in front of the first lens or set aperture, or on an aperture in front of the lens that
    carries Optiland's stop (``optic_builder.unfilled_stop_element``; gap 0, #549), or behind
    apertures or obstructions that stand in front of it (a negative gap, #553;
    ``_stop_fits_behind_front_surfaces``), unless
    ``stop_on_mirror``: the beams pivot where a stop on an off-axis parabola's own surface puts
    the pupil, and it goes there (``zmx_off_axis_mirror.stop_on_the_face`` of the whole bench,
    #406). Where the beams get a virtual stop at their pivot (``virtual_stop_pivot_z``), the
    source plane always gets its surface, which the stop's thickness leads back to, even on the
    first surface (gap 0).
    """
    if not isinstance(state.selected_field, BeamField) or filled_stop(state) is not None:
        return None
    if stop_on_mirror:
        return None
    if not any(element.surface_count for element in state.elements):
        return None
    gap_mm = state.first_surface_z() - state.source_z
    if virtual_stop_pivot_z(state) is not None:
        return max(gap_mm, 0.0)  # an aperture may stand in front of the source plane
    if gap_mm > MIN_SOURCE_GAP_MM:
        return gap_mm
    # On the first surface, the stop is there already, unless that surface is an aperture in
    # front of the lens that carries it (a cage cube's entry face, #549): the beams would pivot
    # at the lens. Nor is it on a tilted plate, whose front face crosses the axis elsewhere
    # (``zmx_plate_export``).
    first_surfaced = next(element for element in state.elements if element.surface_count)
    is_elsewhere = first_surfaced is not unfilled_stop_element(state) or any(
        first_surfaced is plate for plate in tilted_plates(state)
    )
    if abs(gap_mm) <= MIN_SOURCE_GAP_MM and is_elsewhere:
        return 0.0
    if gap_mm < -MIN_SOURCE_GAP_MM and _stop_fits_behind_front_surfaces(state):
        return gap_mm
    return None


def _stop_fits_behind_front_surfaces(state: OpticalState) -> bool:
    """True if a source plane behind apertures or obstructions standing in front of it can get
    the stop, behind them (#553).

    Not where the source plane is on the front of the lens that carries Optiland's stop (the
    beams pivot there already), nor with nothing behind it. A diverging beam whose point source
    is behind the first surface gets it too: the file's object is then behind surface 1, a
    virtual object (a negative thickness), and the lines from it through the stop, carried back
    to the surfaces in front, are the rays the bench traces through them (#561).
    """
    behind = [
        element
        for element in state.elements
        if element.surface_count and not state.is_in_front_of_source(element)
    ]
    if not behind:
        return False
    on_the_stop = abs(behind[0].z - state.source_z) <= MIN_SOURCE_GAP_MM
    return not (on_the_stop and behind[0] is unfilled_stop_element(state))


def virtual_stop_pivot_z(state: OpticalState, stop_on_mirror: bool = False) -> float | None:
    """Where (bench z, mm) the file gets a virtual stop, as surface 1, or None (#433).

    That is where every beam pivots (``_common_pivot_z``), when they all pivot at one
    place other than the source plane, are collimated (the file has one object, at infinity),
    fill no stop, and are not given the stop on an off-axis parabola's face instead
    (``stop_on_mirror``, #406). Nothing is in front of the stop, so Zemax's paraxial entrance
    pupil, which it aims the beams through with ray aiming off, is the pivot.
    """
    selected = state.selected_field
    if stop_on_mirror or not isinstance(selected, BeamField) or filled_stop(state) is not None:
        return None
    if selected.vergence_dioptres != 0.0:
        return None
    # Fold mirrors are not in the system written (``without_fold_mirrors``).
    if not any(element.surface_count for element in without_fold_mirrors(state).elements):
        return None
    pivot_z = _common_pivot_z(state)
    if pivot_z is None or abs(pivot_z - state.source_z) <= SAME_PIVOT_MM:
        return None  # the stop at the source plane is there already
    return pivot_z


def _common_pivot_z(state: OpticalState) -> float | None:
    """The one place (z, mm) where the central ray of every beam crosses the axis, or None: the
    beams' ``pivot_z_mm``, and for beams without one where their offset has them cross (offsets
    typed so that they meet in a stop they do not fill). A beam along the axis crosses anywhere."""
    beams = [light for light in state.fields if isinstance(light, BeamField)]
    pivots = [beam.pivot_z_mm for beam in beams if beam.pivot_z_mm is not None]
    if not pivots:
        steepest = max(beams, key=lambda beam: beam.angle_to_axis_deg)
        slope_x, slope_y = (
            math.tan(math.radians(angle)) for angle in (steepest.angle_x_deg, steepest.angle_deg)
        )
        squared = slope_x**2 + slope_y**2
        if squared == 0.0:
            return None
        along = steepest.offset_x_mm * slope_x + steepest.offset_mm * slope_y
        if abs(along) > FURTHEST_PIVOT_MM * squared:
            return None
        pivots = [state.source_z - along / squared]
    pivot_z = pivots[0]
    for beam in beams:
        if beam.pivot_z_mm is not None:
            if abs(beam.pivot_z_mm - pivot_z) > SAME_PIVOT_MM:
                return None
            continue
        there = pivoted(state, replace(beam, pivot_z_mm=pivot_z))
        apart = (beam.offset_x_mm - there.offset_x_mm, beam.offset_mm - there.offset_mm)
        if max(map(abs, apart)) > SAME_PIVOT_MM:
            return None
    return pivot_z


def file_pivot_z_mm(state: OpticalState) -> float | None:
    """Where (bench z, mm) the file's beams pivot: Zemax's paraxial entrance pupil, through
    whose centre it aims them with ray aiming off. That is the parent's vertex plane of an
    off-axis parabola whose surface carries the stop (``stop_on_the_face``, #406), else the
    virtual stop at the beams' pivot (``virtual_stop_pivot_z``, #433), else the source plane
    (the stop is there, or on the first surface, at the source plane). None while the fields
    fill a stop (they are aimed through it) or are object points. Give it the whole bench, with
    its fold mirrors."""
    if not isinstance(state.selected_field, BeamField) or filled_stop(state) is not None:
        return None
    mirror = stop_on_the_face(state)
    if mirror is not None:
        return vertex_plane_z(mirror)
    pivot_z = virtual_stop_pivot_z(state)
    return state.source_z if pivot_z is None else pivot_z


def put_stop_at_source_plane(
    lines: list[str], gap_mm: float, object_to_source_mm: float, surfaces_in_front: int = 0
) -> list[str]:
    """Move the stop to a new flat surface in the medium of the source plane, ``gap_mm`` in
    front of the first surface (0 for one on it; negative for one behind it).

    Parameters
    ----------
    lines : list of str
        The file as written, with its pupil describing the beam at the source plane.
    gap_mm : float
        From the new surface to the first one.
    object_to_source_mm : float
        From the object to the new surface; infinite for a collimated beam.
    surfaces_in_front : int
        How many surfaces stand in front of the source plane (``surfaces_before_source_plane``,
        where it is behind the first surface, #553): the new surface goes behind them, and the
        object comes nearer to surface 1 by ``-gap_mm`` (behind it, a virtual object, for a
        point source between surface 1 and the source plane, #561).
    """
    object_to_first_mm = object_to_source_mm + min(gap_mm, 0.0)
    distance = "INFINITY" if np.isinf(object_to_first_mm) else repr(float(object_to_first_mm))
    if surfaces_in_front == 0:
        return _with_stop_after_object(lines, gap_mm, object_distance=distance)
    return _with_stop_behind(lines, surfaces_in_front, -gap_mm, distance)


def put_stop_at_pivot(lines: list[str], pivot_to_source_mm: float) -> list[str]:
    """Move the stop to a new flat surface in air right after the object, the beams' pivot
    (#433): its thickness ``pivot_to_source_mm`` leads to what was surface 1, the source plane
    (negative when the pivot is behind it). The object must be at infinity. Surfaces are found
    by their ``SURF`` lines, so any breaks already written are renumbered with the rest."""
    return _with_stop_after_object(lines, pivot_to_source_mm)


def source_plane_surface_gap_mm(state: OpticalState) -> float | None:
    """How far (mm) the source plane is in front of the first surface, where beams that fill a
    stop get a surface marked as the source plane (``put_source_plane_surface``, #548); None
    if they get none.

    The stop of such beams stays on its surface of the bench. The importer would otherwise put
    the source plane at the front of the first lens (or curved mirror) for a stop behind that
    front, and at the stop for one in front of it, and what is in front of them would be lost: a
    cage cube's openings, the medium the beams start in (#548), the stop's aperture itself and
    the gap to it (#555). A stop on the first lens's front gets none: the importer keeps the
    source plane at that front, and the beams, in the same medium, fill the stop as before.
    A source plane on a surface in front of the first lens gets one too, with gap 0 (#552).
    """
    stop = filled_stop(state)
    focusing = state.focusing_elements
    if not isinstance(state.selected_field, BeamField) or stop is None or not focusing:
        return None
    first_index = next(index for index, each in enumerate(state.elements) if each is focusing[0])
    if stop.surface_index == state.surface_range(first_index)[0]:
        return None
    gap_mm = state.first_surface_z() - state.source_z
    if gap_mm > MIN_SOURCE_GAP_MM:
        return gap_mm
    # On a surface in front of the first lens (a cage cube's entry face, #552): marked there too,
    # or the importer would put the source plane at the lens and leave out what is in front.
    first_surfaced = next(element for element in state.elements if element.surface_count)
    if abs(gap_mm) <= MIN_SOURCE_GAP_MM and first_surfaced is not focusing[0]:
        return 0.0
    return None


def put_source_plane_surface(lines: list[str], gap_mm: float) -> list[str]:
    """Put a flat surface marked as the source plane (``SOURCE_PLANE_MARKER``) after the
    object, ``gap_mm`` in front of the first surface, in the object's medium (#548).

    It bends no ray; the importer puts the source plane there (``marked_source_plane``). The
    stop stays where it is. An object at a finite distance comes ``gap_mm`` nearer to surface 1.
    """
    header, object_surface, *later_surfaces = _surface_blocks(lines)
    object_surface = [
        f"  DISZ {_thickness_mm(line) - gap_mm!r}"
        if line.startswith("  DISZ ") and np.isfinite(_thickness_mm(line))
        else line
        for line in object_surface
    ]
    comment, object_glass = medium_lines(object_surface)
    markers = [SOURCE_PLANE_MARKER, *(line.strip()[len("COMM ") :] for line in comment)]
    source_surface = [
        "SURF 1",
        f"  COMM {' - '.join(markers)}",
        "  TYPE STANDARD",
        "  CURV 0.0",
        "  MIRR 2 0",
        f"  DISZ {float(gap_mm)!r}",
        *object_glass,
    ]
    renumbered = [
        [f"SURF {number}", *surface[1:]] for number, surface in enumerate(later_surfaces, start=2)
    ]
    surfaces = [object_surface, source_surface, *renumbered]
    return header + [line for surface in surfaces for line in surface]


def _thickness_mm(line: str) -> float:
    """The thickness a ``DISZ`` line gives (mm), infinite for ``INFINITY``."""
    word = line.split()[1]
    return np.inf if word.upper().startswith("INF") else float(word)


def _with_stop_after_object(
    lines: list[str], thickness_mm: float, object_distance: str | None = None
) -> list[str]:
    """The file with its stop moved to a new flat surface 1 in air, ``thickness_mm`` in front
    of what was surface 1, the object's distance (``DISZ`` text) set if given."""
    without_stop = [line for line in lines if line != "  STOP"]
    header, object_surface, *later_surfaces = _surface_blocks(without_stop)
    if object_distance is not None:
        object_surface = [
            f"  DISZ {object_distance}" if line.startswith("  DISZ ") else line
            for line in object_surface
        ]
    # The gap behind the new surface is in the source medium, which the object surface's glass
    # names: the new surface carries it on.
    comment, object_glass = medium_lines(object_surface)
    stop_surface = [
        "SURF 1",
        *comment,
        "  TYPE STANDARD",
        "  STOP",
        "  CURV 0.0",
        "  MIRR 2 0",
        f"  DISZ {float(thickness_mm)!r}",
        *object_glass,
    ]
    renumbered = [
        [f"SURF {number}", *surface[1:]] for number, surface in enumerate(later_surfaces, start=2)
    ]
    surfaces = [object_surface, stop_surface, *renumbered]
    return header + [line for surface in surfaces for line in surface]


def _with_stop_behind(
    lines: list[str], surface_number: int, depth_mm: float, object_distance: str
) -> list[str]:
    """The file with its stop moved to a new flat surface behind surface ``surface_number``,
    ``depth_mm`` behind surface 1, in the medium of the gap it splits (#553); the object's
    distance (``DISZ`` text) set."""
    without_stop = [line for line in lines if line != "  STOP"]
    header, *surfaces = _surface_blocks(without_stop)
    surfaces[0] = [
        f"  DISZ {object_distance}" if line.startswith("  DISZ ") else line for line in surfaces[0]
    ]
    in_front = surfaces[surface_number]
    in_front_z_mm = sum(
        _thickness_mm(line)
        for surface in surfaces[1:surface_number]
        for line in surface
        if line.startswith("  DISZ ")
    )
    (gap_line,) = [line for line in in_front if line.startswith("  DISZ ")]
    to_stop_mm = depth_mm - in_front_z_mm
    surfaces[surface_number] = [
        f"  DISZ {float(to_stop_mm)!r}" if line is gap_line else line for line in in_front
    ]
    comment, glass = medium_lines(in_front)
    stop_surface = [
        "SURF 0",  # numbered below
        *comment,
        "  TYPE STANDARD",
        "  STOP",
        "  CURV 0.0",
        "  MIRR 2 0",
        f"  DISZ {float(_thickness_mm(gap_line) - to_stop_mm)!r}",
        *glass,
    ]
    surfaces.insert(surface_number + 1, stop_surface)
    renumbered = [[f"SURF {number}", *surface[1:]] for number, surface in enumerate(surfaces)]
    return header + [line for surface in renumbered for line in surface]


def model_glasses(optic: Optic) -> dict[int, tuple[float, float, float]]:
    """The index, Abbe number and partial dispersion offset of the optic's model glasses, by
    the number of the surface each follows."""
    return {
        number: (material.index_d, material.abbe_d, material.partial_offset)
        for number, surface in enumerate(optic.surfaces.surfaces)
        if isinstance(material := surface.material_post, ZemaxModelGlass)
    }


def write_model_glasses(
    lines: list[str], glasses_by_surface: dict[int, tuple[float, float, float]]
) -> list[str]:
    """Write each model glass as Zemax writes one: ``GLAS ___BLANK 1 0 nd Vd dPgF ...``.

    Optiland (0.6.3 and 0.7.0) names it ``MODEL``, and gives the index and Abbe number it computes at
    the primary wavelength rather than the glass's own.
    """
    corrected: list[str] = []
    for number, block in enumerate(_surface_blocks(lines), start=-1):  # the header is -1
        if number in glasses_by_surface:
            index_d, abbe_d, partial_offset = glasses_by_surface[number]
            line = f"  GLAS ___BLANK 1 0 {index_d!r} {abbe_d!r} {partial_offset!r} 0 0 0 0 0"
            block = [line if old.startswith("  GLAS ") else old for old in block]
        corrected += block
    return corrected


def mark_materials(lines: list[str], names_by_surface: dict[int, str]) -> list[str]:
    """Name the material of each surface whose glass is a fit of one of RayCrafter's own, or of a
    catalogue glass Zemax would refuse (``MATERIAL_MARKER``, #241), in its comment, so that the
    importer reads it back as that material: the fitted numbers depend on the design's
    wavelengths, and two materials can be closer than a fit is to its own."""
    marked: list[str] = []
    for number, block in enumerate(_surface_blocks(lines), start=-1):
        if number in names_by_surface:
            marker = f"{MATERIAL_MARKER}{names_by_surface[number]}"
            position = next((n for n, line in enumerate(block) if line.startswith("  COMM ")), None)
            if position is None:
                block = [block[0], f"  COMM {marker}", *block[1:]]
            else:
                block[position] = f"{block[position]} - {marker}"
        marked += block
    return marked


def take_out_image_glass(lines: list[str]) -> list[str]:
    """Remove the glass line of the image surface.

    Optiland gives the image surface the medium the image is in, which it needs to trace the
    system. Zemax ignores a glass on the image surface: the medium the image is in is the glass
    of the surface in front of it. Left in, the line would only mislead.
    """
    blocks = _surface_blocks(lines)
    blocks[-1] = [line for line in blocks[-1] if not line.startswith("  GLAS ")]
    return [line for block in blocks for line in block]


def mark_media(lines: list[str], surface_numbers: list[int]) -> list[str]:
    """Give each surface behind which a medium begins the comment ``MEDIUM_MARKER``.

    A surface that has a comment already keeps it, with the marker after it, so that the
    importer finds the marker either way (``SurfaceExtras``). Surface numbers are the
    optic's, which this module's other corrections use too.
    """
    marked: list[str] = []
    # The first block is the file's header, so block n + 1 is surface n.
    for number, block in enumerate(_surface_blocks(lines), start=-1):
        if number in surface_numbers:
            position = next((n for n, line in enumerate(block) if line.startswith("  COMM ")), None)
            if position is None:
                block = [block[0], f"  COMM {MEDIUM_MARKER}", *block[1:]]
            else:
                block[position] = f"{block[position]} - {MEDIUM_MARKER}"
        marked += block
    return marked


def write_image_aperture(lines: list[str], semi_aperture_mm: float | None) -> list[str]:
    """Give the image surface (the last) the clear aperture ``CLAP 0 <radius>`` (#225); nothing
    changes where the design has none."""
    if semi_aperture_mm is None:
        return lines
    blocks = _surface_blocks(lines)
    blocks[-1] = [*blocks[-1], f"  CLAP 0.0000000000000000E+00 {semi_aperture_mm:.16E}"]
    return [line for block in blocks for line in block]


def fix_semi_diameters(lines: list[str]) -> list[str]:
    """Give every surface with a round aperture a fixed semi-diameter of the same size.

    Optiland (0.7.0) writes no ``DIAM`` for such a surface, so Zemax sizes it to the rays.
    Where it does write one (the stop, when the fields fill it), it is ``DIAM <value>`` alone,
    which Zemax reads as automatic. Zemax needs
    ``DIAM <radius> 1 0 0 1 ""``, the 1 marking it as fixed, and takes the mechanical
    semi-diameter from ``MEMA``. The aperture (``CLAP``) stays: it is what blocks rays.
    Surfaces without one (object, image), and a closed iris (outer radius 0), are left to
    Zemax.
    """
    corrected: list[str] = []
    for block in _surface_blocks(lines):
        clap = next((line.split() for line in block if line.startswith("  CLAP ")), None)
        radius_mm = 0.0 if clap is None else float(clap[2])
        if radius_mm > 0:
            block = [line for line in block if not line.startswith("  DIAM ")]
            position = next(
                number for number, line in enumerate(block) if line.startswith("  CLAP ")
            )
            block[position:position] = [
                f'  DIAM {radius_mm!r} 1 0 0 1 ""',
                f'  MEMA {radius_mm!r} 0 0 0 1 ""',
            ]
        corrected += block
    return corrected


def write_outside_sizes(lines: list[str], state: OpticalState) -> list[str]:
    """Give every glass face of a lens whose glass is larger than what lets light through
    (``PlacedLens.has_outside_size``, #145) that size as its mechanical semi-diameter.

    ``MEMA <radius> 1 0 0 1 ""``: the 1 marks it as fixed, or Zemax works out one of its own when it
    opens the file. It stops no light (``CLAP`` does), and the importer reads it back
    (``zmx_import_lenses.outside_diameter_mm``). ``lines`` has the surfaces of ``state`` in their
    order, as for ``name_parts``.
    """
    outside_mm: dict[int, float] = {}  # by surface number
    surface_number = 1
    for element in state.elements:
        if isinstance(element, PlacedLens) and element.has_outside_size:
            in_air = {number for number, _z in surfaces_in_air(element.surfaces_in_use())}
            for number in range(element.surface_count):
                if number not in in_air:
                    outside_mm[surface_number + number] = element.outside_semi_diameter_mm
        surface_number += element.surface_count
    corrected: list[str] = []
    for number, block in enumerate(_surface_blocks(lines), start=-1):  # the header is -1
        if number in outside_mm:
            fixed = f'  MEMA {outside_mm[number]!r} 1 0 0 1 ""'
            block = [fixed if line.startswith("  MEMA ") else line for line in block]
        corrected += block
    return corrected


def write_filled_part_of_stop(lines: list[str], state: OpticalState) -> list[str]:
    """Where the fields fill only part of the stop (``stop_fill_fraction`` below 1), or the disc
    inside a square or rectangular one (a cube, a window), give the stop surface that disc as its
    fixed semi-diameter (``DIAM``); its clear aperture (``CLAP``, ``SQAP``) stays the stop's
    rim (#557, #592).

    The file's aperture is "float by stop size", and Zemax fills the stop surface's
    semi-diameter, whatever its clear aperture (evaluation ``floating_stop_diam5_clap12p7``), so
    its pupil is then RayCrafter's, and the import reads the fraction back
    (``zmx_import_stop.marginal_ray_radius_at_stop_mm``). An off-axis parabola's stop disc
    gets it in ``zmx_fold_export``.
    """
    stop = filled_stop(state)
    if stop is None:
        return lines
    diameter_line = f'  DIAM {stop.filled_radius_mm!r} 1 0 0 1 ""'
    corrected: list[str] = []
    for block in _surface_blocks(lines):
        if block[0].startswith("SURF ") and "  STOP" in block:
            is_rectangle = any(line.startswith("  SQAP ") for line in block)
            if stop.fill_fraction < 1.0 or is_rectangle:
                kept = [line for line in block if not line.startswith("  DIAM ")]
                block = [*kept, diameter_line]
        corrected += block
    return corrected


def glass_catalogues(state: OpticalState) -> list[str]:
    """The Zemax glass catalogues the bench's lenses, windows and media need, each once,
    in bench order.

    They are those named (``GCAT``) in the vendors' own files for the lenses, and those that
    hold a window's material (``zmx_media.window_catalogues``). Every lens adds, after its
    vendor's, the catalogue each of its glasses is found in (``glass_catalogues.find_glass``, as
    the bench looks them up), as a vendor's list may not name it (#358); a lens with no vendor's
    file (imported from a ZMX file, or a user's own part) has only these. A bench with none of
    these gets ``DEFAULT_GLASS_CATALOGUE``.
    """
    catalog = vendors.load_catalog()
    names: list[str] = []
    for element in state.elements:
        if not isinstance(element, PlacedLens) or element.is_paraxial or element.is_black_box:
            continue
        entry = None if element.vendor is None else catalog.get(element.part_number, element.vendor)
        if entry is not None:
            for line in entry.zmx_text.splitlines():
                if line.startswith("GCAT "):
                    names += line.split()[1:]
        # The catalogues its glasses are found in: all there is for an imported or user's own
        # part, and after the vendor's own for others, whose list may not hold a glass (#358).
        names += _catalogues_of([each.material_after for each in element.surfaces_in_use()])
    names += window_catalogues(state)
    # A gap may hold a catalogue glass too (#200); other media are written as model glasses.
    media = [state.source_medium, *(element.medium_after for element in state.elements)]
    names += _catalogues_of(media)
    return list(dict.fromkeys(names)) or [DEFAULT_GLASS_CATALOGUE]


def _catalogues_of(materials: list[str]) -> list[str]:
    """The catalogue each catalogue glass among the materials is found in, in their order; a
    material that is no catalogue's (a model glass, an immersion medium) adds none. One of
    RayCrafter's own data adds none either, though Zemax may have a glass of that name (water): it
    is written as a model glass."""
    found = (find_glass(each) for each in materials if named_material(each) is None)
    return [entry.catalogue for entry in found if entry is not None]


def set_glass_catalogues(lines: list[str], catalogues: list[str]) -> list[str]:
    """Name the glass catalogues (``GCAT``) in the file's header.

    Optiland (0.7.0) names only the catalogues of glasses made with an explicit reference or
    loaded from its database, which RayCrafter's are not. Old glass names, such as BK7 and SF2, are in catalogues
    Zemax may not search unless told to.
    """
    first_surface = next(number for number, line in enumerate(lines) if line.startswith("SURF "))
    header = [line for line in lines[:first_surface] if not line.startswith("GCAT ")]
    return [*header, "GCAT " + " ".join(catalogues), *lines[first_surface:]]


# A Gaussian beam on a scanner is launched to the face or out to this many 1/e^2 radii
# (``scanners.GAUSSIAN_CUTOFF_RADII``), so the file's entrance pupil is that much wider than the beam.
SCANNER_PUPIL_OVER_BEAM = scanners.GAUSSIAN_CUTOFF_RADII


def shaped_by_scanner(state: OpticalState) -> bool:
    """Whether the scanners set the selected beam's launch (``scanners.launch_window``): rays to
    the first face or to 1.5 of the 1/e^2 radii, the faces clipping the rest."""
    return scanners.launch_window(state, state.selected_field) is not None


def beam_width_mm(state: OpticalState) -> float:
    """The selected beam's width (mm): its 1/e^2 diameter if Gaussian."""
    beam = state.selected_field
    assert isinstance(beam, BeamField)
    return beam.diameter_mm


def set_entrance_pupil_diameter(lines: list[str], diameter_mm: float) -> list[str]:
    """Write the file's entrance pupil diameter (``ENPD``, mm)."""
    return [f"ENPD {diameter_mm:.16E}" if line.startswith("ENPD ") else line for line in lines]


# Zemax's own RAIM lines: word 2 is the aiming (0 off, 2 real); the others are as its files have them.
RAIM_OFF = "RAIM 0 0 1 1 0 0 0 0 0"
RAIM_REAL = "RAIM 0 2 1 1 0 1 0 0 0"


def set_ray_aiming(lines: list[str], real: bool) -> list[str]:
    """Write the file's ray aiming: real where the fields fill the stop (that is real aiming,
    ``OpticalState.fields_fill_stop``), off otherwise (#204).

    The line goes after the glass catalogues (``GCAT``), where Zemax puts it. Importing the
    file reads it back (``zmx_import_stop.ray_aiming_kind``).
    """
    first_surface = next(number for number, line in enumerate(lines) if line.startswith("SURF "))
    header = [line for line in lines[:first_surface] if not line.startswith("RAIM ")]
    position = next(
        (number + 1 for number, line in enumerate(header) if line.startswith("GCAT ")), len(header)
    )
    raim = RAIM_REAL if real else RAIM_OFF
    return [*header[:position], raim, *header[position:], *lines[first_surface:]]


def set_gaussian_apodization(lines: list[str], fill_factor: float = 1.0) -> list[str]:
    """Give the file Zemax's Gaussian pupil apodization: ``GFAC G 1``.

    Zemax's amplitude across the pupil is exp(-G rho^2) (rho the normalised pupil radius), so
    its intensity is exp(-2 G rho^2). RayCrafter's is exp(-2 rho^2 / F^2) for a fill factor F
    (``beam_profile``), so G = 1 / F^2: 1 where the edge is the 1/e^2 radius.
    Optiland (0.7.0) reads ``GFAC`` but writes no apodization, so Zemax would analyse uniform
    light.

    ``GFAC`` is the factor and then the type (0 none, 1 Gaussian) of the system apodization:
    OpticStudio reads ``GFAC 0.25 1`` as Gaussian with factor 0.25 (the ``evaluation`` design
    ``apodization_gaussian_overfilled``).
    """
    factor = 1.0 / fill_factor**2
    first_surface = next(number for number, line in enumerate(lines) if line.startswith("SURF "))
    header = [line for line in lines[:first_surface] if not line.startswith("GFAC ")]
    # Before the glass catalogues, where Zemax puts it.
    position = next(
        (number for number, line in enumerate(header) if line.startswith("GCAT ")), len(header)
    )
    gfac = f"GFAC {factor:.10g} 1"
    return [*header[:position], gfac, *header[position:], *lines[first_surface:]]


def set_afocal_image_space(lines: list[str]) -> list[str]:
    """Tick Zemax's "Afocal Image Space": the seventh number of ``FTYP`` becomes 1.

    Optiland writes 0. Without it Zemax measures distortion on an image plane that, for an
    afocal system, is where the scanner is imaged (557 % for the 4f scan example, #124); with
    it, on the angles of the leaving rays, as RayCrafter does. Found by saving the same file
    from Zemax with and without the box ticked: the seventh number of ``FTYP`` and a ``HYPR``
    line changed, and a file with only the first reads as afocal, with only ``HYPR`` as not.
    """
    corrected = []
    for line in lines:
        words = line.split()
        if words[:1] == ["FTYP"]:
            if len(words) < 8:
                raise ValueError(f"Cannot tick afocal image space: unexpected line {line!r}")
            words[7] = "1"
            line = " ".join(words)
        corrected.append(line)
    return corrected


def _surface_blocks(lines: list[str]) -> list[list[str]]:
    """The lines split before every ``SURF``: the header first, then one block per surface."""
    starts = [0] + [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    ends = starts[1:] + [len(lines)]
    return [lines[start:end] for start, end in zip(starts, ends)]
