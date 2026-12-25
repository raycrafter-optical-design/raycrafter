"""How a Zemax import groups the file's surfaces into elements: lenses (from the catalogue,
windows or imported), curved mirrors, paraxial lenses, the faces where a medium begins and the
apertures on surfaces in air (``lenses_from_surfaces``, used by ``zmx_import.load_zmx``).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from raycrafter.core import diode_windows
from raycrafter.core.materials import AIR, material_in_text
from raycrafter.core.prescription import (
    LensSurface,
)
from raycrafter.core.zmx_curved_mirror import (
    ZmxCurvedMirror,
    add_curved_mirror,
)
from raycrafter.core.zmx_cylinders import cylinder_turn_deg
from raycrafter.core.zmx_import_catalogue import (
    match_catalogue,
    material_name,
    name_catalogue_mirror,
)
from raycrafter.core.zmx_import_lenses import (
    imported_lens,
    lens_semi_aperture,
    own_rectangle_mm,
    paraxial_lens_from_file,
)
from raycrafter.core.zmx_import_media import (
    curved_front_thickness_mm,
    medium_if_one,
    note_medium,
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
    surface_shape,
    take_face_obscuration,
)
from raycrafter.core.zmx_media import (
    medium_for_glass,
    window_from_plate,
)
from raycrafter.core.zmx_toroid import (
    LensToroid,
)
from raycrafter.core.zmx_unfold import (
    ZmxImportError,
)
from raycrafter.lenscatalog.catalog import LensCatalog


def _object_glass(
    surfaces: list, surface_extras: list[SurfaceExtras], catalogues: tuple[str, ...]
) -> str:
    """The glass the object is in, or words that name none if RayCrafter has no data for it
    (what the user is told of it is ``zmx_import_media.object_medium``'s to say)."""
    try:
        return material_name(surfaces[0], surface_extras[0], 0, [], catalogues)
    except ZmxImportError:
        return "an unknown glass"


def lenses_from_surfaces(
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
    # Beams from infinity whose medium ends in front of them start in air instead, which
    # ``zmx_import_media.object_medium`` says: no element is made of the face where it ends.
    medium_of_beams_ends = 0
    if np.isinf(float(surfaces[0].thickness)):
        medium_of_beams_ends = next(
            (number for number in range(1, last_number + 1) if glasses[number] != glasses[0]), 0
        )

    def finish_lens(medium_after: str = AIR) -> None:
        """Make a lens of the surfaces collected (with ``medium_after`` behind it), and start
        afresh."""
        nonlocal unmatched_count
        cylindrical = any(surface.is_cylinder for surface in current_surfaces)
        # A cylindrical or rectangular lens (#416) is matched to a catalogue part with its
        # rectangle and turn (#476).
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
        if matched is None and not cylindrical:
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
        elif glasses[surface_number - 1] != AIR and not shape.is_flat:
            raise ZmxImportError(
                f"Surface {file_number} is a curved face from "
                f"{material_in_text(glasses[surface_number - 1])} into air with no lens of its own, "
                "which RayCrafter cannot hold: its media end at a lens or at a flat face."
            )
        elif (
            glasses[surface_number - 1] != AIR
            and aperture is None
            and surface_number != medium_of_beams_ends
        ):
            # A flat face where a medium ends, with no aperture to end it on the bench.
            grouping.medium_faces.append(
                MediumFace(
                    surface_number,
                    file_number,
                    extras.comment,
                    AIR,
                    None,
                    extras.semi_diameter_mm,
                    extras.unsupported_aperture,
                    extras.obscuration,
                )
            )
        else:
            # Air on both sides: a dummy surface, a stop or a baffle (or an aperture where a
            # medium ends). Only its thickness and any aperture matter.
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
    # A catalogue collimating asphere's diode window, read as a plate, is made that window
    # (#144); ``zmx_import`` makes each pair an assembly named after the part.
    imported = [lens for lens in grouping.lenses if lens.part_number.startswith("Imported lens")]
    grouping.diode_window_pairs = diode_windows.join_imported_windows(grouping.lenses, catalog)
    joined = [element for pair in grouping.diode_window_pairs for element in pair[:2]]
    unmatched_count -= sum(1 for lens in imported if any(lens is each for each in joined))
    if unmatched_count:
        notes.append(
            f'{unmatched_count} lens(es) are not in the catalogue and were named "Imported lens N".'
        )
    grouping.image_z = z
    return grouping
