"""The curved mirrors of an imported Zemax file (#380).

A Zemax file writes a curved mirror at normal incidence as one surface with the glass
``MIRROR``, not between coordinate breaks, and the surfaces behind it at negative thicknesses
(Zemax's z points against the light after an odd number of mirrors). ``zmx_unfold`` checks it
here (``check_curved_mirror``) and keeps it in the straight text as the surface the light meets:
its curvature as written, or reversed after an odd number of mirrors, its conic as written, its
glass that of the surface in front (none in air), which the light goes back into (#201). Behind
it the path goes on forward, as after a fold.

Optiland reads that surface as a plain one with one medium on both sides; ``give_power`` then gives it the interaction
model of ``mirror_optiland``, so the system traces as the bench does (``optic_builder``). The
importer makes it a round ``PlacedMirror`` with ``radius_mm`` (Optiland's radius, negated:
positive for a concave mirror) and ``conic`` (``add_curved_mirror``), sized as
``size_curved_mirrors`` says.

A flat mirror at normal incidence (no curvature, not between breaks, #421) is not curved: it is
read as a fold of incidence 0 (``zmx_unfold``), round, sized as a fold is.

Refused with ``ZmxImportError``: a mirror of another type than a standard surface (sphere or
conic), one tilted or decentred, one in the glass of a lens (``zmx_import``, once the surfaces
are grouped into lenses; one in a medium is read). A curved mirror between two coordinate breaks
(tilted, or off axis) is refused by ``zmx_unfold``, unless it is an off-axis parabola (#376): that is read by
``zmx_off_axis_mirror``, kept in the straight text as a flat surface where the path meets its
face, and given its own geometry and model here (``ZmxCurvedMirror.off_axis``).

This module has no Qt code.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from raycrafter.core.fold_mirrors import SIZE_RANGE_MM
from raycrafter.core.materials import AIR
from raycrafter.core.media import medium_index
from raycrafter.core.mirror_optiland import give_curved_mirror, give_off_axis_parabola
from raycrafter.core.optic_apertures import RIM_TOLERANCE_MM
from raycrafter.core.state import BeamField, MirrorShape, ObjectPoint, PlacedMirror
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_off_axis_mirror import ZmxOffAxisMirror

if TYPE_CHECKING:  # not at run time: zmx_import_surfaces imports zmx_unfold, which imports this
    from raycrafter.core.zmx_import_surfaces import ClearAperture, SurfaceExtras, SurfaceGrouping

RAY_CLEARANCE = 1.05  # a mirror sized from the file's rays is this much larger than they reach
UNSIZED_DIAMETER_MM = 25.4  # when neither the file nor its rays give a size
SAME_PLANE_MM = 1e-6  # a pupil this close to where the light meets an OAP is on the mirror


@dataclass
class ZmxCurvedMirror:
    """A curved mirror found in a file.

    Attributes
    ----------
    file_surface_number : int
        Its number in the file.
    surface_number : int
        Its number in the straight text (and in the system Optiland reads from it).
    off_axis : ZmxOffAxisMirror or None
        For an off-axis parabola (#376), what was read of it; None for a mirror on axis.
    """

    file_surface_number: int
    surface_number: int
    off_axis: ZmxOffAxisMirror | None = None


def check_curved_mirror(surface: Any, has_tilt: bool) -> None:
    """Refuse a mirror that is not between coordinate breaks unless it is a curved mirror
    RayCrafter can hold: a standard surface (sphere or conic) with a curvature, not tilted or
    decentred.

    Parameters
    ----------
    surface
        ``zmx_unfold``'s surface: ``number``, ``kind`` and ``number_after``.
    has_tilt : bool
        True if the surface carries its own tilt or decentre (``SCBD``).
    """
    number = surface.number
    if surface.kind != "STANDARD":
        raise ZmxImportError(
            f"The mirror at surface {number} is of type {surface.kind}; RayCrafter's curved "
            "mirrors are spheres and conics (a standard surface)."
        )
    if has_tilt:
        raise ZmxImportError(
            f"The curved mirror at surface {number} is tilted or decentred (SCBD); RayCrafter's "
            "curved mirrors are on the axis, at normal incidence."
        )


def is_flat_mirror(surface: Any) -> bool:
    """True for a mirror surface with no curvature that is a standard surface: if not between
    coordinate breaks, a flat mirror at normal incidence (``check_flat_mirror``)."""
    return surface.kind == "STANDARD" and surface.number_after("CURV") == 0.0


def check_flat_mirror(surface: Any, has_tilt: bool) -> None:
    """Refuse a flat mirror at normal incidence that is tilted or decentred (``SCBD``)."""
    number = surface.number
    if has_tilt:
        raise ZmxImportError(
            f"The flat mirror at surface {number} is tilted or decentred (SCBD); RayCrafter's "
            "flat mirrors at normal incidence are on the axis."
        )


def give_power(optic: Any, mirrors: list[ZmxCurvedMirror]) -> None:
    """Make each curved mirror's surface of the straight system reflect, unfolded, as the
    bench's does (``mirror_optiland``): its focal length is minus half Optiland's radius; an
    off-axis parabola as it was read. Each is in the medium of its own surface's glass."""
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    for mirror in mirrors:
        surface = optic.surfaces.surfaces[mirror.surface_number]
        medium_n = float(np.ravel(surface.material_post.n(wavelength_um))[0])
        if mirror.off_axis is not None:
            # Its outline is the file's, else none (as Zemax's with no aperture) until it is
            # sized from the rays.
            placed = mirror.off_axis.mirror
            if not mirror.off_axis.has_aperture:
                placed = dataclasses.replace(placed, diameter_mm=SIZE_RANGE_MM[1])
            give_off_axis_parabola(surface, placed, RIM_TOLERANCE_MM, medium_n)
            continue
        radius_mm = -float(surface.geometry.radius)
        give_curved_mirror(surface, 0.5 * radius_mm, medium_n)


def add_curved_mirror(
    grouping: SurfaceGrouping,
    surface: Any,
    z: float,
    aperture: ClearAperture | None,
    extras: SurfaceExtras,
    numbers: tuple[int, int],
    notes: list[str],
    off_axis: ZmxOffAxisMirror | None = None,
    medium: str = AIR,
) -> None:
    """Add the bench's mirror for a surface ``give_power`` has made a mirror to the grouping.

    It is round: the size of the file's aperture, or sized later (``size_curved_mirrors``) if
    the file gives none. Its radius is Optiland's, negated (positive for a concave mirror).

    Parameters
    ----------
    grouping : SurfaceGrouping
        What ``zmx_import`` makes of the file's surfaces.
    surface
        The Optiland surface.
    z : float
        Its vertex on the bench (mm).
    aperture : ClearAperture or None
        The file's aperture there.
    extras : SurfaceExtras
        What the file says about the surface beyond what Optiland reads (comment, DIAM).
    numbers : tuple of int
        Its surface's number in the system Optiland read, and in the file.
    notes : list of str
        Notes for the user are appended here.
    off_axis : ZmxOffAxisMirror, optional
        For an off-axis parabola, what was read of it.
    medium : str
        The medium it is in.
    """
    surface_number, file_number = numbers
    if off_axis is not None:
        _add_off_axis_mirror(grouping, off_axis, z, numbers, notes, medium)
        return
    conic = float(np.ravel(getattr(surface.geometry, "k", 0.0))[0])
    mirror = PlacedMirror(
        z=z,
        incidence_deg=0.0,
        shape=MirrorShape.ROUND,
        diameter_mm=UNSIZED_DIAMETER_MM if aperture is None else 2.0 * aperture.semi_aperture_mm,
        radius_mm=-float(surface.geometry.radius),
        conic=conic if conic != 0.0 else 0.0,  # no -0.0
        label=extras.comment,
        medium_after=medium,
    )
    not_round = aperture is not None and (
        aperture.square_half_widths_mm is not None
        or aperture.inner_radius_mm > 0.0
        or aperture.is_off_centre
    )
    if not_round or extras.unsupported_aperture:
        what = extras.unsupported_aperture or "an aperture that is not a centred circle"
        notes.append(
            f"The curved mirror at surface {file_number} has {what}; RayCrafter's curved mirrors "
            f"are round, so it was made {mirror.diameter_mm:g} mm across."
        )
    grouping.curved_mirrors.append(mirror)
    grouping.curved_mirror_surface_numbers.append(surface_number)
    if aperture is None:
        grouping.unsized_mirrors.append(
            (mirror, surface_number, file_number, extras.semi_diameter_mm)
        )


def _add_off_axis_mirror(
    grouping: SurfaceGrouping,
    off_axis: ZmxOffAxisMirror,
    z: float,
    numbers: tuple[int, int],
    notes: list[str],
    medium: str,
) -> None:
    """Add an off-axis parabola read from the file (``add_curved_mirror``)."""
    surface_number, file_number = numbers
    mirror = dataclasses.replace(off_axis.mirror, z=z, medium_after=medium)
    if not off_axis.has_aperture:
        mirror.diameter_mm = UNSIZED_DIAMETER_MM
        grouping.unsized_mirrors.append((mirror, surface_number, file_number, None))
    if off_axis.aperture_note:
        notes.append(
            f"The off-axis parabola at surface {file_number} has {off_axis.aperture_note}; "
            "RayCrafter's are round about where the light meets them, so it was sized from "
            "the file's rays."
        )
    grouping.curved_mirrors.append(mirror)
    grouping.curved_mirror_surface_numbers.append(surface_number)


def size_curved_mirrors(
    mirrors: list[tuple[PlacedMirror, int, int, float | None]],
    reach_mm: np.ndarray | None,
    notes: list[str],
) -> None:
    """Size each mirror the file gives no aperture: at least its semi-diameter (an automatic
    ``DIAM``, at which Zemax blocks nothing; a fixed one is an aperture, ``zmx_import_surfaces.
    floating_aperture``) and large enough for the file's own rays, with a note.

    Parameters
    ----------
    mirrors : list of tuple
        For each mirror without an aperture: the mirror, its surface number in the system
        Optiland read, its number in the file, and its semi-diameter in the file (or None).
    reach_mm : numpy.ndarray or None
        How far from the axis the file's rays reach at each surface; None if they could not be
        traced.
    """
    for mirror, number, file_number, semi_diameter_mm in mirrors:
        drawn_mm = 2.0 * semi_diameter_mm if semi_diameter_mm else 0.0
        needed_mm = 0.0
        if reach_mm is not None and float(reach_mm[number]) > 0.0:
            needed_mm = math.ceil(2.0 * float(reach_mm[number]) * RAY_CLEARANCE * 10.0) / 10.0
        mirror.diameter_mm = max(drawn_mm, needed_mm) or UNSIZED_DIAMETER_MM
        notes.append(
            f"The curved mirror at surface {file_number} has no aperture in the file, so Zemax "
            "blocks nothing there. RayCrafter's mirror blocks rays outside its outline: it is "
            f"round, {mirror.diameter_mm:g} mm across (its semi-diameter in the file, or the "
            "reach of the file's own rays, whichever is larger)."
        )


def pivot_at_zemax_pupil(
    fields: list[Any],
    grouping: SurfaceGrouping,
    mirrors: list[ZmxCurvedMirror],
    source_z: float,
    notes: list[str],
) -> list[Any]:
    """The beams aimed as Zemax aims them (ray aiming off) at a stop on an off-axis parabola.

    Zemax's paraxial trace ignores the decentre, so its entrance pupil is the mirror surface's
    own plane, the parent's vertex plane in Thorlabs' files (``ZmxOffAxisMirror``), not where
    the path meets the face. Each beam's centre goes through the axis there, and it pivots
    there (``BeamField.pivot_z_mm``), with a note. Other fields are returned as they are.
    """
    readings = {mirror.surface_number: mirror.off_axis for mirror in mirrors}
    for mirror, number in zip(grouping.curved_mirrors, grouping.curved_mirror_surface_numbers):
        reading = readings.get(number)
        if not mirror.is_stop or reading is None or reading.pupil_offset_mm is None:
            continue
        if not any(isinstance(light, BeamField) for light in fields):
            # Object points are aimed at the mirror, where Save ZMX writes their stop (#547).
            if abs(reading.pupil_offset_mm) > SAME_PLANE_MM:
                notes.append(
                    f"The stop is on the off-axis parabola at surface "
                    f"{reading.file_surface_number}. Zemax aims the object points' rays at its "
                    f"paraxial entrance pupil, {reading.pupil_offset_mm:.4g} mm beyond the mirror "
                    "(ray aiming off); RayCrafter aims them at the mirror, so their rays differ."
                )
            return fields
        pupil_z = mirror.z + reading.pupil_offset_mm
        notes.append(
            f"The stop is on the off-axis parabola at surface {reading.file_surface_number}. "
            "Zemax puts the paraxial entrance pupil of such a stop in the surface's own plane, "
            f"{reading.pupil_offset_mm:.4g} mm beyond the mirror along the light, and aims each "
            "beam's centre there (ray aiming off); the beams pivot there, as in Zemax."
        )
        aimed = []
        for light in fields:
            if isinstance(light, BeamField):
                light = dataclasses.replace(
                    light,
                    offset_mm=_through(pupil_z, source_z, light.angle_deg),
                    offset_x_mm=_through(pupil_z, source_z, light.angle_x_deg),
                    pivot_z_mm=pupil_z,
                )
            aimed.append(light)
        return aimed
    return fields


def stop_disc(
    grouping: SurfaceGrouping, mirrors: list[ZmxCurvedMirror]
) -> tuple[float, float] | None:
    """The z (mm) and semi-diameter (mm) of the flat stop disc a file puts where the light
    meets an off-axis parabola that is the stop, as Save ZMX writes a stop the fields fill
    (``zmx_off_axis_mirror.off_axis_blocks``, #406); None for any other stop.

    With real aiming Zemax fills that disc, so the importer fills the stop: RayCrafter's own
    disc for the mirror (``off_axis_parabola.stop_radius_mm``), to the fraction this one is of
    it (``set_fill_fraction_to_the_pupil``).
    """
    readings = {mirror.surface_number: mirror.off_axis for mirror in mirrors}
    for mirror, number in zip(grouping.curved_mirrors, grouping.curved_mirror_surface_numbers):
        reading = readings.get(number)
        if mirror.is_stop and reading is not None and reading.stop_disc_radius_mm is not None:
            return mirror.z, reading.stop_disc_radius_mm
    return None


def cones_through_disc(
    fields: list[Any], disc: tuple[float, float], source_z: float, source_medium: str
) -> list[Any]:
    """The object points with the numerical aperture of the cone from the axis that just
    fills the stop disc (``stop_disc``: its z and radius, mm), n sin(theta) in the medium
    the object is in. The fields fill the stop, so this only matters once they no longer do;
    Optiland's paraxial aim at a stop on a decentred mirror gives a wrong one. Other fields
    are returned as they are."""
    disc_z, radius_mm = disc
    distance_mm = disc_z - source_z
    if distance_mm <= 0.0:
        return fields
    sine = radius_mm / math.hypot(radius_mm, distance_mm)
    return [
        dataclasses.replace(
            light,
            numerical_aperture=round(sine * medium_index(source_medium, light.wavelength_nm), 9),
        )
        if isinstance(light, ObjectPoint)
        else light
        for light in fields
    ]


def _through(pupil_z: float, source_z: float, angle_deg: float) -> float:
    """The offset (mm) in the source plane of a beam at this angle through the axis at
    ``pupil_z``."""
    return round(-(pupil_z - source_z) * math.tan(math.radians(angle_deg)), 9) + 0.0
