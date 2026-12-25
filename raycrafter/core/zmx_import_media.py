"""Which medium a Zemax file's glass becomes on import: the object's (the source plane's) and a
gap's (#189, #489). How media are written and read back is described in ``zmx_media``.
"""

from __future__ import annotations

import math

import numpy as np
from optiland.optic import Optic

from raycrafter.core.gaps import MIN_IMAGE_GAP_MM
from raycrafter.core.materials import AIR, material_in_text
from raycrafter.core.prescription import LensSurface
from raycrafter.core.singlet_design import surface_sag_mm
from raycrafter.core.zmx_import_catalogue import material_name
from raycrafter.core.zmx_import_object import has_finite_object
from raycrafter.core.zmx_import_surfaces import SurfaceExtras, SurfaceGrouping
from raycrafter.core.zmx_media import (
    is_known_medium,
    medium_for_glass,
)
from raycrafter.core.zmx_unfold import ZmxImportError

CURVED_FRONT_EDGE_MM = 1.0  # the thinnest part of a lens made for a curved surface into a medium
# How far in front of a face that ends the source medium the source plane is put, so that the
# face is an element behind it (#552). It moves a 2 degree beam by under 1e-7 mm. It is about
# Save ZMX's MIN_SOURCE_GAP_MM: saved again, the gap is written as 1e-6 mm or as 0 by rounding,
# and either comes back the same.
SOURCE_PLANE_NUDGE_MM = 1e-6


def object_medium(
    optic: Optic,
    extras: SurfaceExtras,
    file_numbers: list[int],
    notes: list[str],
    catalogues: tuple[str, ...] = (),
    first_element_surface: int | None = None,
    marked_source_surface: int | None = None,
) -> str:
    """The medium the object is in: the glass of surface 0, if RayCrafter can hold it as one.

    An object at infinity in a medium gives beams that start in it: Zemax's field angles are
    angles in object space, in its medium, as a RayCrafter beam's angle is in the source medium
    (#489). The beams start at the source plane, which goes at the stop if it is in front of the
    first lens or curved mirror (``first_element_surface``), and otherwise at that element,
    unless RayCrafter marked a surface in front of them as the source plane
    (``marked_source_surface``, as ``zmx_import_stop.used_source_plane_mark`` gives it: #548,
    #555; ``fields_from_optic``): the medium must reach the source plane, as RayCrafter leaves
    out a flat face in front of it.
    Behind the source plane the medium may end at a flat face that becomes an element, such as
    the entry face of a cage cube (#545); ``source_medium_kept`` checks that, once the elements
    are made. Where the medium does not reach the source plane, or the glass is one RayCrafter
    cannot hold as a medium or cannot find, the beams start in air, with a note, as before #489.

    Raises
    ------
    ZmxImportError
        If a finite object is in a glass RayCrafter has no data for.
    """
    surfaces = optic.surfaces.surfaces
    object_surface = surfaces[0]
    if not has_finite_object(optic):
        return _medium_at_infinity(
            optic,
            extras,
            file_numbers,
            notes,
            catalogues,
            first_element_surface,
            marked_source_surface,
        )
    glass = material_name(object_surface, extras, file_numbers[0], [], catalogues)
    if glass == AIR:
        return AIR
    medium = medium_for_glass(glass)
    if medium is None:
        raise ZmxImportError(
            f"The object is in a glass ({glass}) that RayCrafter cannot hold as a medium."
        )
    note_medium(notes, file_numbers[0], medium)
    return medium


def _medium_at_infinity(
    optic: Optic,
    extras: SurfaceExtras,
    file_numbers: list[int],
    notes: list[str],
    catalogues: tuple[str, ...],
    first_element_surface: int | None,
    marked_source_surface: int | None,
) -> str:
    """The source medium for an object at infinity (``object_medium``)."""
    surfaces = optic.surfaces.surfaces
    object_index = _index_behind(optic, 0)
    if abs(object_index - 1.0) <= 1e-6:
        return AIR
    in_air = _put_in_air_note(object_index)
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
    # Where fields_from_optic puts the source plane: the stop if it is in front of the first
    # element, else the element, unless a surface in front of them is marked as the source plane.
    source_surface = first_element_surface if first_element_surface is not None else 1
    source_surface = min(source_surface, int(optic.surfaces.stop_index))
    if marked_source_surface is not None:
        source_surface = marked_source_surface
    for number in range(1, source_surface):
        if abs(_index_behind(optic, number) - object_index) > 1e-9:
            notes.append(
                f"The object (surface 0) is at infinity in {material_in_text(medium)}, which "
                f"ends at surface {file_numbers[number]}, in front of the first element. {in_air}"
            )
            return AIR
    note_medium(notes, file_numbers[0], medium)
    return medium


def _put_in_air_note(object_index: float) -> str:
    """What it means that beams the file starts in a medium of this index start in air."""
    in_air_deg = math.degrees(math.asin(min(object_index * math.sin(math.radians(10.0)), 1.0)))
    return (
        "The result may be wrong off the axis: RayCrafter put it in air and kept the file's "
        "field angles, which in Zemax are angles in the medium, refracted where it ends (10 "
        f"degrees in it is {in_air_deg:.1f} degrees in air)."
    )


def source_medium_kept(
    optic: Optic,
    source_medium: str,
    first_element_surface: int | None,
    element_surfaces: set[int],
    file_numbers: list[int],
    notes: list[str],
) -> str:
    """The source medium of an object at infinity, or air if the bench cannot end it where the
    file does (``object_medium``).

    Between the source plane and the first element the medium may end, or change, only at a
    surface that became an element (``element_surfaces``, numbers in what Optiland read): an
    aperture, which holds what is behind it (#545: a cage cube's entry face, as ``zmx_export``
    writes it). Elsewhere the change would be lost, and the medium would run on to the next
    element; the beams then start in air instead, with a note, as before #489.
    """
    if source_medium == AIR or has_finite_object(optic) or first_element_surface is None:
        return source_medium
    for number in range(1, first_element_surface):
        changes = abs(_index_behind(optic, number) - _index_behind(optic, number - 1)) > 1e-9
        if changes and number not in element_surfaces:
            notes.remove(_medium_note(file_numbers[0], source_medium))
            notes.append(
                f"The object (surface 0) is at infinity in {material_in_text(source_medium)}, "
                f"which ends at surface {file_numbers[number]}, in front of the first element, "
                "where RayCrafter has no element to end it. "
                + _put_in_air_note(_index_behind(optic, 0))
            )
            return AIR
    return source_medium


def source_plane_off_medium_change(
    optic: Optic,
    grouping: SurfaceGrouping,
    surface_z: list[float],
    source_z: float,
) -> tuple[float, int | None]:
    """Where the source plane goes (bench z, mm), and the face it was moved off (its number in
    what Optiland read; None if not moved): ``source_z``, or ``SOURCE_PLANE_NUDGE_MM`` in front of
    it if a face there that may become an element ends the medium (#552).

    Save ZMX writes a source plane on a cage cube's entry face, where the source medium ends,
    as the file's surface on that face (#549). On the bench, an aperture on the source plane is
    in front of it (``OpticalState.is_in_front_of_source``) and so cannot end the medium there:
    the beams would start in air. Moved a hair in front, the face is an element behind the
    source plane, which holds the medium behind it. Only for beams, whose source plane this is.
    ``zmx_import`` tells the user (``nudge_note``) if the face did become an element.
    """
    faces = [air.surface_number for air in grouping.air_apertures]
    faces += [face.surface_number for face in grouping.medium_faces if not face.is_dummy]
    for number in sorted(face for face in faces if face >= 1):
        on_source_plane = abs(surface_z[number] - source_z) <= 1e-9
        ends_medium = abs(_index_behind(optic, number) - _index_behind(optic, number - 1)) > 1e-9
        if on_source_plane and ends_medium:
            return source_z - SOURCE_PLANE_NUDGE_MM, number
    return source_z, None


def nudge_note(file_number: int) -> str:
    """The note for a source plane moved off a face that ends the medium (#552)."""
    return (
        f"The source plane is on surface {file_number}, where the medium the beams start in "
        f"ends; it was put {SOURCE_PLANE_NUDGE_MM:g} mm in front of it, so that the surface is an "
        "element behind the source plane that ends the medium."
    )


def last_medium_change_z(optic: Optic, surface_z: list[float], source_z: float) -> float:
    """The z (mm) of the last surface at or in front of the source plane where the refractive
    index changes; -inf if none. An aperture in front of it is beyond a medium the bench does not
    hold in front of the source plane, so the rays carried back would miss it where Zemax's
    meet it (#552)."""
    changes = [
        surface_z[number]
        for number in range(1, len(surface_z) - 1)
        if surface_z[number] <= source_z + 1e-9
        and abs(_index_behind(optic, number) - _index_behind(optic, number - 1)) > 1e-9
    ]
    return max(changes, default=-np.inf)


def _index_behind(optic: Optic, number: int) -> float:
    """The refractive index behind surface ``number`` at the primary wavelength."""
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    material = optic.surfaces.surfaces[number].material_post
    return float(np.asarray(material.n(wavelength_um)).ravel()[0])


def medium_if_one(
    material: str, glass_after_next: str | None, is_last: bool, extras: SurfaceExtras
) -> str | None:
    """The medium a glass is, if it fills a gap here; None if it is glass (a lens, as before).

    ``material`` is the glass after a surface, ``glass_after_next`` that after the next surface
    (None if the next is the image), ``extras`` what the file says of the surface. The glass
    is a medium if RayCrafter can hold it as one (``medium_for_glass``) and:

    - the surface carries the marker ``zmx_export`` writes where a medium starts
      (``SurfaceExtras.marks_medium``); or
    - with no marker, it runs up to the image (a glass block, as in a light-sheet
      chamber), or it is water or has the numbers of a built-in medium (``is_known_medium``)
      and glass follows it (where air follows, it is a lens in air).

    Any other glass followed by glass may be a layer of a cemented lens, and stays glass.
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


def curved_front_thickness_mm(
    front: LensSurface, semi_aperture_mm: float, to_image_mm: float
) -> float:
    """How thick to make the lens that holds a curved surface behind which one glass runs up to
    the image (#200).

    The lens is of that glass, its back face is flat, and the rest of the way is a gap filled with
    the same glass, so the back face bends no ray wherever it is. The lens is as thin as its curve
    allows (``CURVED_FRONT_EDGE_MM`` at the rim or on the axis, whichever is thinner), so that a
    focus in the glass is behind it, and leaves the image plane its smallest gap where it can.
    """
    # Just inside where the surface ends, as its sag has no value past there.
    height_mm = min(semi_aperture_mm, front.reach_mm * (1.0 - 1e-9))
    sag_mm = float(surface_sag_mm(front, np.array([height_mm]))[0])
    thickness_mm = max(sag_mm, 0.0) + CURVED_FRONT_EDGE_MM
    most_mm = max(to_image_mm - MIN_IMAGE_GAP_MM, 0.5 * to_image_mm)
    return min(thickness_mm, most_mm)


def note_medium(notes: list[str], file_number: int, medium: str) -> None:
    """Tell the user a glass of the file was imported as the medium of a gap."""
    notes.append(_medium_note(file_number, medium))


def _medium_note(file_number: int, medium: str) -> str:
    """What ``note_medium`` tells the user."""
    where = "the object is in" if file_number == 0 else f"the glass after surface {file_number} is"
    return (
        f"In the file {where} {material_in_text(medium)}, which RayCrafter holds as the "
        "medium of that gap, not as glass."
    )
