"""What the file's own rays do at its apertures, and what the user is told about them.

Traces every field and wavelength of the file in Optiland (``RayExtent``), and reports where
RayCrafter blocks rays that Zemax lets through, and the apertures in air that were left out.

Clear apertures: Zemax blocks rays only at surfaces with an aperture (CLAP, FLAP, SQAP, or a
lens face's floating aperture from a fixed DIAM, #223); a semi-diameter (DIAM) alone only sets
the drawn size. RayCrafter blocks rays at every lens rim.
A surface with no aperture in the file keeps its catalogue or drawn size, which is usually the
real one, and the user is told if that blocks rays Zemax lets through. An aperture on a
surface in air (a baffle, a dummy surface) behind the source plane becomes a set aperture of
the same size, round or rectangular (#23), whether or not it blocks the file's rays
(``apertures_from_air``); the stop's is made by ``zmx_import_stop.stop_in_air``. With beams, one
at or in front of the source plane is kept there: the bench clips the beams' rays, carried back,
as Zemax does tracing them from the object (#552). Those it cannot import (in front of the source
plane of an object point or a scan, obscurations, off-axis ones, ones that do not fit) are left
out and reported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from optiland.rays import RealRays

from raycrafter.core import gaps
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.gaps import MIN_IMAGE_GAP_MM
from raycrafter.core.materials import AIR, material_in_text
from raycrafter.core.optic_apertures import RIM_TOLERANCE_MM
from raycrafter.core.placement import Z_TOLERANCE_MM
from raycrafter.core.state import (
    AnyField,
    BeamField,
    OpticalState,
    PlacedAperture,
    PlacedObstruction,
)
from raycrafter.core.zmx_folds import MirrorFace, radius_on_face
from raycrafter.core.zmx_import_surfaces import (
    AirAperture,
    ClearAperture,
    SurfaceGrouping,
)
from raycrafter.core.zmx_media import aperture_for_face
from raycrafter.core.zmx_obstructions import obstruction_of, takes_vanes, with_vanes

RAY_CHECK_RINGS = 6  # hexapolar rings per field and wavelength when checking apertures


@dataclass
class RayExtent:
    """How far from the axis the file's own rays reach at each surface (mm).

    Only rays that arrive at a surface count there; a ray blocked further up is left out.
    Each array has one entry per surface of the file (as Optiland read it).

    ``fold_radius_mm`` has one entry per fold mirror: the largest distance from the face's
    centre, on the face, of a ray that reaches it. ``radius_by_galvo_tilt`` is for a file with a
    scanning mirror (#214): each tilt of the mirror (degrees) with the radius at every surface
    of the beam it makes; the arrays above then also hold those beams.
    """

    radius: np.ndarray
    abs_x: np.ndarray
    abs_y: np.ndarray
    fold_radius_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    radius_by_galvo_tilt: dict[float, np.ndarray] = field(default_factory=dict)


def traced_ray_extent(optic, mirror_faces: Sequence[MirrorFace] = ()) -> RayExtent | None:
    """Trace every field and wavelength of the file in Optiland, and record the ray extent.

    This is the file's own system, so the rays go where Zemax sends them (except that
    Optiland does not block rays at rectangular apertures, or at fold mirrors, which it has
    not been given). Returns None if Optiland cannot trace the system, in which case apertures
    are not checked.

    A fold mirror lies between two surfaces of the unfolded system, so where the rays meet its
    face is worked out from where they meet the surface after it and the direction they leave
    the one before.
    """
    extent = _empty_extent(optic, mirror_faces)
    max_field = float(optic.fields.max_field) or 1.0  # Optiland's fields are relative to it
    try:
        for field_point in optic.fields.fields:
            for wavelength in optic.wavelengths.wavelengths:
                optic.trace(
                    float(field_point.x) / max_field,
                    float(field_point.y) / max_field,
                    float(wavelength.value),
                    RAY_CHECK_RINGS,
                    "hexapolar",
                )
                _record_trace(extent, optic, mirror_faces, first_surface=0)
    except Exception:  # Optiland cannot trace every system it can read
        return None
    return extent


def with_galvo_beams(
    extent: RayExtent | None,
    optic,
    mirror_faces: Sequence[MirrorFace],
    galvo_face: MirrorFace,
    tilts_deg: Sequence[float],
    directions: Sequence[np.ndarray],
    diameter_mm: float,
    wavelength_um: float,
) -> RayExtent | None:
    """The ray extent of the file's own rays (``extent``) widened by those of each beam a
    scanning mirror (galvo) sends, one for each of its tilts (#214).

    The result also records each tilt's own radii (``RayExtent.radius_by_galvo_tilt``).
    ``extent`` is returned as it was if it is None (Optiland could not trace the file) or if
    Optiland cannot trace the beams.
    """
    if extent is None:
        return None
    beams = _traced_galvo_extents(
        optic, mirror_faces, galvo_face, directions, diameter_mm, wavelength_um
    )
    if beams is None:
        return extent
    merged = _merged_extent([extent, *beams])
    merged.radius_by_galvo_tilt = {
        float(tilt): beam.radius for tilt, beam in zip(tilts_deg, beams, strict=True)
    }
    return merged


def _traced_galvo_extents(
    optic,
    mirror_faces: Sequence[MirrorFace],
    galvo_face: MirrorFace,
    directions: Sequence[np.ndarray],
    diameter_mm: float,
    wavelength_um: float,
) -> list[RayExtent] | None:
    """The ray extent of each beam a scanning mirror sends, one per direction.

    The file's own fields are the beam at rest, so the beams the galvo turns are not among
    them. Each beam leaves the middle of the mirror at rest (on the axis, at the mirror's z in
    the unfolded system) along one of ``directions`` (unit vectors in the unfolded system's
    axes, see ``zmx_galvo.beam_direction``), ``diameter_mm`` wide across itself, as the fields
    of ``zmx_galvo.galvo_fields`` are. The rays start there, so the surfaces in front of the
    mirror (the apertures that were made the beams' width) are skipped, and so is the galvo's own
    fold (radius 0): the beams start on it. Returns None if Optiland cannot trace the
    system.
    """
    fold = galvo_face.fold
    pupil_x, pupil_y = pupil_points("hexapolar", RAY_CHECK_RINGS)
    ones = np.ones(pupil_x.size)
    extents = []
    try:
        mirror_z = _vertex_z(optic)[fold.next_surface] - fold.distance_to_next_mm
        for direction in directions:
            direction = np.asarray(direction, dtype=float)
            across_a, across_b = _perpendicular_axes(direction)
            offsets = (
                0.5
                * diameter_mm
                * (pupil_x[:, None] * across_a[None, :] + pupil_y[:, None] * across_b[None, :])
            )
            rays = RealRays(
                x=offsets[:, 0],
                y=offsets[:, 1],
                z=mirror_z + offsets[:, 2],
                L=ones * direction[0],
                M=ones * direction[1],
                N=ones * direction[2],
                intensity=ones,
                wavelength=ones * wavelength_um,
            )
            optic.surfaces.trace(rays, skip=fold.next_surface)
            extent = _empty_extent(optic, mirror_faces)
            _record_trace(extent, optic, mirror_faces, first_surface=fold.next_surface)
            extents.append(extent)
    except Exception:  # Optiland cannot trace every system it can read
        return None
    return extents


def _merged_extent(extents: Sequence[RayExtent]) -> RayExtent:
    """The extent of the rays of all of several extents: the largest of each entry."""
    return RayExtent(
        radius=np.max([extent.radius for extent in extents], axis=0),
        abs_x=np.max([extent.abs_x for extent in extents], axis=0),
        abs_y=np.max([extent.abs_y for extent in extents], axis=0),
        fold_radius_mm=np.max([extent.fold_radius_mm for extent in extents], axis=0),
    )


def _perpendicular_axes(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors at right angles to each other and to ``direction``; for a beam along
    z they are x and y."""
    first = np.cross([0.0, 1.0, 0.0], direction)
    first /= np.linalg.norm(first)
    return first, np.cross(direction, first)


def _vertex_z(optic) -> list[float]:
    """Each surface's vertex z in Optiland's global coordinates."""
    return [
        float(np.asarray(surface.geometry.cs.position_in_gcs).ravel()[2])
        for surface in optic.surfaces.surfaces
    ]


def _empty_extent(optic, mirror_faces: Sequence[MirrorFace]) -> RayExtent:
    """An extent of zeros: one entry per surface of the file, one per fold mirror."""
    extent = RayExtent(*(np.zeros(len(optic.surfaces.surfaces)) for _ in range(3)))
    extent.fold_radius_mm = np.zeros(len(mirror_faces))
    return extent


def _record_trace(
    extent: RayExtent,
    optic,
    mirror_faces: Sequence[MirrorFace],
    first_surface: int,
) -> None:
    """Widen ``extent`` by the rays Optiland has just traced, from ``first_surface`` on.

    Surfaces before ``first_surface`` were not traced, and a fold mirror that follows an earlier
    surface is not in the rays' path: they get no entry.
    """
    vertex_z = _vertex_z(optic)
    x, y, intensity = (
        _every_surface(getattr(optic.surfaces, name), first_surface)
        for name in ("x", "y", "intensity")
    )
    # A ray arrives at a surface if it got through the one before.
    arrived = np.ones_like(intensity, dtype=bool)
    arrived[1:] = intensity[:-1] > 0
    arrived[:first_surface] = False
    arrived[first_surface] = True
    extent.radius = np.maximum(
        extent.radius, _largest_arriving(np.hypot(np.abs(x), np.abs(y)), arrived)
    )
    extent.abs_x = np.maximum(extent.abs_x, _largest_arriving(np.abs(x), arrived))
    extent.abs_y = np.maximum(extent.abs_y, _largest_arriving(np.abs(y), arrived))
    for number, face in enumerate(mirror_faces):
        if face.fold.previous_surface < first_surface:
            continue
        radius = radius_on_face(optic, face, vertex_z, x, y, arrived, first_surface)
        extent.fold_radius_mm[number] = max(extent.fold_radius_mm[number], radius)


def _every_surface(recorded, first_surface: int) -> np.ndarray:
    """Optiland's record of a trace as a row for every surface: it records none for the
    surfaces it skipped, which get zeros."""
    recorded = np.asarray(recorded, dtype=float)
    return np.concatenate([np.zeros((first_surface, recorded.shape[1])), recorded])


def _largest_arriving(values: np.ndarray, arrived: np.ndarray) -> np.ndarray:
    """Per surface (row), the largest value among the rays that arrived there."""
    return np.nanmax(np.where(arrived, values, 0.0), axis=1)


def note_lenses_that_block_more_than_zemax(
    grouping: SurfaceGrouping,
    ray_extent: RayExtent | None,
    notes: list[str],
    file_numbers: list[int],
) -> None:
    """Tell the user where RayCrafter blocks rays that Zemax lets through.

    Zemax blocks rays only at surfaces with an aperture; a surface with none is just drawn at
    its semi-diameter. RayCrafter blocks rays at every surface, at the file's aperture where it
    has one (so as Zemax does) and elsewhere at the surface's size: its catalogue size or the
    size the file draws the lens (``zmx_import_lenses``). That size is often the real one
    (e.g. an objective's back aperture), so it is not enlarged to match Zemax; the difference
    is reported instead, for the surface where the file's rays reach furthest beyond it.
    ``file_numbers`` gives each of Optiland's surfaces its number in the file.
    """
    for lens, numbers, has_file_aperture in zip(
        grouping.lenses, grouping.lens_surface_numbers, grouping.lens_surface_has_file_aperture
    ):
        if lens.rectangle_mm is not None:
            continue  # its faces with no rectangle are noted on import (``file_rectangle``)
        surface_sizes_mm = lens.surface_semi_apertures_mm()
        unsized = [
            position for position, has_one in enumerate(has_file_aperture) if not has_one
        ]  # the lens's surfaces whose size RayCrafter chose
        if not unsized:
            continue  # Zemax blocks rays at the file's apertures too
        if ray_extent is not None:
            overshoots_mm = {
                position: float(ray_extent.radius[numbers[position]]) - surface_sizes_mm[position]
                for position in unsized
            }
            position = max(overshoots_mm, key=lambda number: overshoots_mm[number])
            if overshoots_mm[position] <= 0.0:
                continue  # no difference from Zemax
            scan = _scanning_mirror_tilts_reaching(
                ray_extent, numbers[position], surface_sizes_mm[position]
            )
            effect = (
                f"some of the file's rays reach {ray_extent.radius[numbers[position]]:.1f} mm "
                f"from the axis there{scan}, so RayCrafter blocks rays that Zemax lets through"
            )
        else:
            position = unsized[0]
            effect = "this may block rays that Zemax lets through"
        is_catalogue_lens = lens.vendor is not None
        size = "its catalogue size" if is_catalogue_lens else "the size the file draws it"
        if len(unsized) == len(has_file_aperture):
            where = f"{lens.part_number} has"
        else:
            where = f"Surface {file_numbers[numbers[position]]} of {lens.part_number} has"
            size = "the lens's size" if not is_catalogue_lens else size
        notes.append(
            f"{where} no aperture in the file, so Zemax blocks no rays there. "
            f"RayCrafter blocks rays outside {size} ({2 * surface_sizes_mm[position]:g} mm "
            f"across); {effect}."
        )


def _scanning_mirror_tilts_reaching(
    extent: RayExtent, surface: int, semi_aperture_mm: float
) -> str:
    """ " (the scanning mirror's beams at -10, 10 degrees)": the tilts of a scanning mirror
    whose beam reaches beyond ``semi_aperture_mm`` at this surface; "" if none does (or the
    file has no scanning mirror)."""
    tilts = sorted(
        tilt
        for tilt, radius in extent.radius_by_galvo_tilt.items()
        if radius[surface] > semi_aperture_mm
    )
    if not tilts:
        return ""
    return f" (at scanning mirror tilts of {', '.join(f'{tilt:g}' for tilt in tilts)} degrees)"


def narrow_beams_to_front_aperture(
    grouping: SurfaceGrouping,
    surface_z: list[float],
    source_z: float,
    fields: list[AnyField],
    notes: list[str],
) -> list[AnyField]:
    """Make the beams as narrow as a round aperture in front of the source plane, if that is
    all it does (#207); return the fields, narrowed or not.

    Where the light there is collimated and on the axis (every field a ``BeamField`` on the
    axis with no vergence), an aperture centred on the axis at or in front of the source
    plane clips each beam to a cylinder of its diameter, wherever it stands: the beams that
    reach the source plane are that narrow. That aperture then stops being left out and is
    reported as the beams' width. A square or annular one, an off-centre one, an obscuration,
    or any other light (tilted or converging fields, a finite object) is not handled here and
    gets the note of ``apertures_from_air``. The narrowest candidate wins.

    The beam an entrance pupil diameter describes is clipped in Zemax to the pupil radius
    that aperture allows (checked in the TWINKLE excitation file: rays beyond a normalised
    pupil radius of 2 / 4.39 are vignetted at the aperture).
    """
    beams = [light for light in fields if isinstance(light, BeamField)]
    collimated_on_axis = (
        bool(beams)
        and len(beams) == len(fields)
        and all(
            light.angle_deg == 0.0
            and light.angle_x_deg == 0.0
            and light.offset_mm == 0.0
            and light.offset_x_mm == 0.0
            and light.vergence_dioptres == 0.0
            for light in beams
        )
    )
    if not collimated_on_axis:
        return fields
    beam_diameter_mm = max(light.diameter_mm for light in beams)
    candidates: list[tuple[AirAperture, ClearAperture]] = [
        (air, air.aperture)
        for air in grouping.air_apertures
        if air.aperture is not None
        and not air.unsupported
        and air.aperture.square_half_widths_mm is None
        and air.aperture.inner_radius_mm == 0.0
        and not air.aperture.is_off_centre
        and 0.0 < 2.0 * air.aperture.semi_aperture_mm < beam_diameter_mm
        and surface_z[air.surface_number] <= source_z + Z_TOLERANCE_MM
    ]
    if not candidates:
        return fields
    narrowest, clear = min(candidates, key=lambda pair: pair[1].semi_aperture_mm)
    grouping.air_apertures.remove(narrowest)
    diameter_mm = 2.0 * clear.semi_aperture_mm
    notes.append(
        f"{_surface_name(narrowest)} has {clear.describe()} in air at or in front of the source "
        f"plane, narrower than the {beam_diameter_mm:g} mm beam. It clips the beam as it enters, "
        f"so the beams were made {diameter_mm:g} mm wide, as in Zemax."
    )
    return [replace(light, diameter_mm=min(light.diameter_mm, diameter_mm)) for light in beams]


def apertures_from_air(
    grouping: SurfaceGrouping,
    surface_z: list[float],
    source_z: float,
    ray_extent: RayExtent | None,
    notes: list[str],
    keep_in_front_from_z: float | None = None,
) -> list[tuple[PlacedAperture, int]]:
    """Make an aperture of each aperture the file has on a surface in air, and tell the user.

    The aperture keeps the file's size, whether or not it blocks any of the file's rays, so that
    the bench matches the file. A rectangular one (SQAP) stays a rectangle (#23); an annular one
    becomes its outer circle. Each is returned with its surface's number (in what
    Optiland read), to be put among the lenses in path order. These are left out, each with
    a note:

    - one at or in front of the source plane, where RayCrafter's beams start, unless it is at
      or behind ``keep_in_front_from_z`` (given for beams, whose rays the bench carries back to
      an aperture there and clips, as Zemax does tracing them from the object: #552, the case of
      #561; it is the last change of medium in front of the source plane, which the rays carried
      back do not cross);
    - one centred off the axis, of no size, or that is only an obscuration or something else
      RayCrafter cannot import;
    - one that cannot stand where the file puts it: at the same place as a smaller aperture,
      or too close to a lens (a catalogue lens may be thicker than the file's, and a concave
      face needs room, see ``gaps.touching_gap_mm``).
    """
    candidates: list[tuple[AirAperture, PlacedAperture]] = []
    for air in grouping.air_apertures:
        z_mm = surface_z[air.surface_number]
        kept_in_front = keep_in_front_from_z is not None and z_mm >= keep_in_front_from_z - 1e-9
        problem = _why_not_imported(air, z_mm, -np.inf if kept_in_front else source_z)
        if problem is not None:
            notes.append(f"{_surface_name(air)} {problem}, so it was left out.")
        else:
            assert air.aperture is not None  # checked by _why_not_imported
            z_mm = surface_z[air.surface_number]
            if air.aperture.rectangle_mm is not None:
                aperture = PlacedAperture(z_mm, rectangle_mm=air.aperture.rectangle_mm)
            else:
                aperture = PlacedAperture(z_mm, 2.0 * air.aperture.semi_aperture_mm)
            candidates.append((air, aperture))

    kept: list[tuple[PlacedAperture, int]] = []
    for position, (air, aperture) in enumerate(candidates):
        problem = _why_it_cannot_stand(position, candidates, grouping)
        if problem is not None:
            notes.append(f"{_surface_name(air)} {problem}, so it was left out.")
        else:
            kept.append((aperture, air.surface_number))
            notes.append(_imported_note(air, aperture, ray_extent))
    return kept


def image_surface_semi_aperture(
    image: AirAperture | None, ray_extent: RayExtent | None, notes: list[str]
) -> float | None:
    """The clear semi-aperture (mm) of the file's image surface, for the bench's own
    (``OpticalState.image_semi_aperture_mm``, #225); None if it has none, or one that cannot
    be imported. ``image`` is None if the image surface has no aperture.

    A round aperture centred on the axis is imported, and the user told. Anything else (a
    rectangle, a ring, one off the axis, an obscuration) is left out with a note that says
    whether any of the file's own rays are outside it, as for other apertures in air.
    """
    if image is None:
        return None
    name = f"{_surface_name(image)}, the image surface,"
    clear = image.aperture
    if (
        clear is not None
        and clear.square_half_widths_mm is None
        and not clear.is_off_centre
        and clear.inner_radius_mm == 0.0
        and clear.semi_aperture_mm > 0.0
    ):
        notes.append(
            f"{name} has {clear.describe()}. It was imported as the image's clear aperture: "
            "rays that reach the image outside it are stopped."
        )
        return clear.semi_aperture_mm
    what = f"has {image.unsupported}" if clear is None else f"has {clear.describe()}"
    if clear is not None and clear.inner_radius_mm > 0.0:
        what += f" (the file blocks the middle {2 * clear.inner_radius_mm:g} mm)"
    text = (
        f"{name} {what}. RayCrafter's image surface can have only a round opening centred on "
        "the axis, so it was left out"
    )
    if ray_extent is None or clear is None:
        notes.append(text + "; whether it stops any of the file's rays was not checked.")
    elif clear.is_off_centre:
        notes.append(text + " (it is centred off the axis); it may stop some of the file's rays.")
    elif _blocks_rays(clear, ray_extent, image.surface_number):
        notes.append(
            text + f": the file's rays reach {ray_extent.radius[image.surface_number]:.1f} mm "
            "from the axis there, so Zemax stops rays that RayCrafter lets through: RayCrafter's "
            "share of the light through and its spots include them."
        )
    else:
        notes.append(text + ", but none of the file's rays reach its edge, so it changes nothing.")
    return None


def _surface_name(air: AirAperture) -> str:
    """E.g. 'Surface 16 ("baffle")'."""
    label = f' ("{air.comment}")' if air.comment else ""
    return f"Surface {air.file_number}{label}"


def _why_not_imported(air: AirAperture, z_mm: float, source_z: float) -> str | None:
    """Why this surface's aperture cannot be imported at all, as 'has ...'; None if it can."""
    if air.aperture is None:
        return f"has {air.unsupported} in air, which RayCrafter cannot import"
    has = f"has {air.aperture.describe()} in air"
    if air.aperture.is_off_centre:
        return f"{has}, centred off the axis, which RayCrafter cannot import"
    if not air.aperture.semi_aperture_mm > 0.0:
        return f"{has}, which has no size"
    if z_mm <= source_z + Z_TOLERANCE_MM:
        return f"{has} at or in front of the source plane, where RayCrafter's beams start"
    return None


def _why_it_cannot_stand(
    position: int, candidates: list[tuple[AirAperture, PlacedAperture]], grouping: SurfaceGrouping
) -> str | None:
    """Why candidate ``position`` cannot stand where the file puts it, as 'has ...'; else None."""
    air, aperture = candidates[position]
    assert air.aperture is not None
    has = f"has {air.aperture.describe()} in air"
    area = _opening_area_mm2(aperture)
    for other_position, (other_air, other) in enumerate(candidates):
        if other_position == position or abs(other.z - aperture.z) > Z_TOLERANCE_MM:
            continue
        # Two apertures in one place: the smaller one stays (the earlier, if equal). It is all
        # that matters where it lies inside the other, as of two round ones it always does.
        if (_opening_area_mm2(other), other_position) < (area, position):
            where = f"at the same place as the narrower one on surface {other_air.file_number}"
            if not _lies_inside(other, aperture):
                where += (
                    ", which reaches beyond its edges, so RayCrafter lets through rays that "
                    "Zemax blocks there"
                )
            return f"{has} {where}"
    lens_name = _lens_in_the_way(aperture, air.surface_number, grouping)
    if lens_name is not None:
        return f"{has} that does not fit beside {lens_name}"
    return None


def _opening_area_mm2(aperture: PlacedAperture) -> float:
    """The area of a set aperture's opening."""
    if aperture.rectangle_mm is not None:
        return aperture.rectangle_mm[0] * aperture.rectangle_mm[1]
    assert aperture.diameter_mm is not None  # one from a file has a size
    return math.pi * (0.5 * aperture.diameter_mm) ** 2


def _lies_inside(inner: PlacedAperture, outer: PlacedAperture) -> bool:
    """True if no part of ``inner``'s opening is outside ``outer``'s (both set and centred)."""
    # Half the reach of the inner opening along x and y, and of its furthest point.
    if inner.rectangle_mm is not None:
        reach_x, reach_y = (0.5 * side for side in inner.rectangle_mm)
        reach = math.hypot(reach_x, reach_y)
    else:
        assert inner.diameter_mm is not None
        reach_x = reach_y = reach = 0.5 * inner.diameter_mm
    if outer.rectangle_mm is not None:
        return reach_x <= 0.5 * outer.rectangle_mm[0] and reach_y <= 0.5 * outer.rectangle_mm[1]
    assert outer.diameter_mm is not None
    return reach <= 0.5 * outer.diameter_mm


def _lens_in_the_way(
    aperture: PlacedAperture | PlacedObstruction, surface_number: int, grouping: SurfaceGrouping
) -> str | None:
    """The name of a lens that the aperture, standing where the file puts it, would overlap
    (a catalogue lens may be thicker than the file's, and a concave face needs room, see
    ``gaps.touching_gap_mm``); None if it fits. ``surface_number`` is the aperture's surface."""
    for lens, numbers in zip(grouping.lenses, grouping.lens_surface_numbers):
        if numbers[-1] < surface_number:  # the lens is in front of the aperture
            room_mm = aperture.z - lens.back_z - gaps.touching_gap_mm(lens, aperture)
        else:
            room_mm = lens.z - aperture.z - gaps.touching_gap_mm(aperture, lens)
        if room_mm < -Z_TOLERANCE_MM:
            return lens.part_number
    return None


def elements_for_media(
    grouping: SurfaceGrouping,
    surface_z: list[float],
    source_z: float,
    ray_extent: RayExtent | None,
    notes: list[str],
    in_front_medium: str | None = None,
    keep_in_front_from_z: float = np.inf,
) -> list[tuple[PlacedAperture | PlacedObstruction, int]]:
    """Make an aperture of each flat surface that has a medium behind it and no lens of its own
    (``MediumFace``; see ``zmx_media``), and tell the user. A surface with an obscuration
    becomes an obstruction that holds the medium instead (#374, ``zmx_obstructions``), and a
    spider joins the body it was written with, as in air (#436); one
    that cannot be an obstruction becomes the aperture, with a note that its obscuration is
    left out. A dummy surface inside a medium becomes nothing, as one in air does.

    The aperture holds the medium (``PlacedAperture.medium_after``). Its size is the file's
    aperture there, or else is chosen so that it blocks none of the file's rays
    (``zmx_media.aperture_for_face``): it is only there to stand where the medium begins.
    Each is returned with its surface's number (in what Optiland read), to be put among the
    lenses in path order. One is left out, with a note that says the medium behind it is lost,
    if it is at or in front of the source plane, or does not fit beside a lens. One in front of
    the source plane is kept if the medium behind it is ``in_front_medium``, the one the beams
    start in, and it is at or behind ``keep_in_front_from_z`` (as for ``apertures_from_air``,
    #552): there it clips the rays and changes no medium on the bench.
    """
    kept: list[tuple[PlacedAperture | PlacedObstruction, int]] = []
    for face in grouping.medium_faces:
        if face.is_dummy:
            continue
        z_mm = surface_z[face.surface_number]
        reach_mm = None if ray_extent is None else float(ray_extent.radius[face.surface_number])
        aperture, size_source = aperture_for_face(face, z_mm, reach_mm)
        name = f"Surface {face.file_number}" + (f' ("{face.comment}")' if face.comment else "")
        what = f"is a flat face with {material_in_text(face.medium)} behind it"
        element: PlacedAperture | PlacedObstruction
        made = None
        if face.obscuration is not None and face.obscuration.keyword:
            made = obstruction_of(face.obscuration, z_mm)
            if isinstance(made, str):
                notes.append(f"{name} {made}; that obscuration was not imported.")
        if isinstance(made, PlacedObstruction):
            element = replace(made, medium_after=face.medium, label=face.comment)
        else:
            element = aperture
        lens_name = _lens_in_the_way(element, face.surface_number, grouping)
        kept_in_front = face.medium == in_front_medium and z_mm >= keep_in_front_from_z - 1e-9
        if z_mm <= source_z + Z_TOLERANCE_MM and not kept_in_front:
            problem = "is at or in front of the source plane, where RayCrafter's beams start"
        elif lens_name is not None:
            problem = f"does not fit beside {lens_name}"
        elif (body := _body_for(element, kept)) is not None:
            # The spider ``separate_spiders`` put behind its body (#436).
            body_element, number = kept[body]
            assert isinstance(body_element, PlacedObstruction)
            assert isinstance(element, PlacedObstruction)
            kept[body] = (with_vanes(body_element, element), number)
            notes.append(f"{name} has the spider of the obstruction in front of it.")
            continue
        else:
            kept.append((element, face.surface_number))
            if isinstance(element, PlacedObstruction):
                kind = "a spider" if element.has_vanes else "an obscuration"
                made_of = "its vanes" if element.has_vanes else "no spider vanes"
                notes.append(
                    f"{name} {what} and {kind}; it was imported as an obstruction of {made_of} "
                    "that holds the medium."
                )
            else:
                role = "ends the medium" if face.medium == AIR else "holds the medium"
                notes.append(
                    f"{name} {what} and no lens of its own; it was imported as "
                    f"{_in_words(element)} ({size_source}) that {role}."
                )
            continue
        notes.append(
            f"{name} {what} but {problem}, so it was left out and the medium behind it is lost "
            "(that gap is air or the medium in front of it)."
        )
    return kept


def _body_for(
    element: PlacedAperture | PlacedObstruction,
    kept: list[tuple[PlacedAperture | PlacedObstruction, int]],
) -> int | None:
    """The index in ``kept`` of the body this spider's vanes belong to, in the same medium;
    None if ``element`` is no spider or has no such body."""
    if not isinstance(element, PlacedObstruction):
        return None
    for index, (body, _number) in enumerate(kept):
        if (
            isinstance(body, PlacedObstruction)
            and body.medium_after == element.medium_after
            and takes_vanes(body, element)
        ):
            return index
    return None


def _in_words(aperture: PlacedAperture) -> str:
    """E.g. "an aperture 6 mm across" or "a 12 x 6 mm rectangular aperture"."""
    if aperture.rectangle_mm is not None:
        width_mm, height_mm = aperture.rectangle_mm
        return f"a {width_mm:g} x {height_mm:g} mm rectangular aperture"
    return f"an aperture {aperture.diameter_mm:g} mm across"


def _imported_note(air: AirAperture, aperture: PlacedAperture, ray_extent: RayExtent | None) -> str:
    """The note on an aperture that was imported: what it was, what became of it, its effect."""
    clear = air.aperture
    assert clear is not None
    text = f"{_surface_name(air)} has {clear.describe()} in air; it was imported as "
    text += _in_words(aperture)
    if clear.inner_radius_mm > 0.0:
        text += f" (its outer circle: the file blocks the middle {2 * clear.inner_radius_mm:g} mm)"
    if air.unsupported:
        text += f" (the file also has {air.unsupported} there, which was not imported)"
    surface = air.surface_number
    if ray_extent is None:
        return text + "; whether it blocks any of the file's rays was not checked."
    if _blocks_rays(clear, ray_extent, surface):
        return text + ", and it blocks some of the file's rays, as in Zemax."
    return text + ", and none of the file's rays reach its edge."


def make_room_for_image(state: OpticalState, notes: list[str]) -> None:
    """Move the image plane back if the last element is an aperture it is too close to.

    An aperture and the image plane must be at least MIN_IMAGE_GAP_MM apart (``gaps``), while
    a file may put the image on its last surface. The user is told.
    """
    last = state.elements[-1] if state.elements else None
    if not isinstance(last, PlacedAperture):
        return
    nearest_image_z = last.z + MIN_IMAGE_GAP_MM
    if state.image_z < nearest_image_z:
        notes.append(
            f"The image plane was moved back {nearest_image_z - state.image_z:g} mm, to be "
            f"{MIN_IMAGE_GAP_MM:g} mm behind the last aperture."
        )
        state.image_z = nearest_image_z


def _blocks_rays(aperture: ClearAperture, ray_extent: RayExtent, surface_number: int) -> bool:
    """True if some traced ray reaches the surface outside the aperture (a ray on its rim passes,
    to ``RIM_TOLERANCE_MM``, as in the trace)."""
    slack = RIM_TOLERANCE_MM
    if aperture.square_half_widths_mm is None:
        return bool(ray_extent.radius[surface_number] > aperture.semi_aperture_mm + slack)
    half_x, half_y = aperture.square_half_widths_mm
    return bool(
        ray_extent.abs_x[surface_number] > half_x + slack
        or ray_extent.abs_y[surface_number] > half_y + slack
    )
