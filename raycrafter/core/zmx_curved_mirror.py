"""The curved mirrors of an imported Zemax file (#380).

A Zemax file writes a curved mirror at normal incidence as one surface with the glass
``MIRROR``, not between coordinate breaks, and the surfaces behind it at negative thicknesses
(Zemax's z points against the light after an odd number of mirrors). ``zmx_unfold`` checks it
here (``check_curved_mirror``) and keeps it in the straight text as the surface the light meets,
in air: its curvature as written, or reversed after an odd number of mirrors, its conic as
written, its glass line taken out. Behind it the path goes on forward, as after a fold.

Optiland reads that surface as a plain one in air; ``give_power`` then gives it the interaction
model of ``mirror_optiland``, so the system traces as the bench does (``optic_builder``). The
importer makes it a round ``PlacedMirror`` with ``radius_mm`` (Optiland's radius, negated:
positive for a concave mirror) and ``conic`` (``add_curved_mirror``), sized as
``size_curved_mirrors`` says.

Refused with ``ZmxImportError``: a mirror of another type than a standard surface (sphere or
conic), a flat one at normal incidence (it would send the light straight back), one tilted or
decentred, one in glass. A curved mirror between two coordinate breaks (tilted, or off axis)
is refused by ``zmx_unfold``.

This module has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from raycrafter.core.mirror_optiland import give_curved_mirror
from raycrafter.core.state import MirrorShape, PlacedMirror
from raycrafter.core.zmx_errors import ZmxImportError

if TYPE_CHECKING:  # not at run time: zmx_import_surfaces imports zmx_unfold, which imports this
    from raycrafter.core.zmx_import_surfaces import ClearAperture, SurfaceExtras, SurfaceGrouping

RAY_CLEARANCE = 1.05  # a mirror sized from the file's rays is this much larger than they reach
UNSIZED_DIAMETER_MM = 25.4  # when neither the file nor its rays give a size


@dataclass
class ZmxCurvedMirror:
    """A curved mirror found in a file.

    Attributes
    ----------
    file_surface_number : int
        Its number in the file.
    surface_number : int
        Its number in the straight text (and in the system Optiland reads from it).
    """

    file_surface_number: int
    surface_number: int


def check_curved_mirror(surface: Any, glass_before: str | None, has_tilt: bool) -> None:
    """Refuse a mirror that is not between coordinate breaks unless it is a curved mirror
    RayCrafter can hold: a standard surface (sphere or conic) with a curvature, in air, not
    tilted or decentred.

    Parameters
    ----------
    surface
        ``zmx_unfold``'s surface: ``number``, ``kind`` and ``number_after``.
    glass_before : str or None
        The glass in front of it, or None for air.
    has_tilt : bool
        True if the surface carries its own tilt or decentre (``SCBD``).
    """
    number = surface.number
    if surface.kind != "STANDARD":
        raise ZmxImportError(
            f"The mirror at surface {number} is of type {surface.kind}; RayCrafter's curved "
            "mirrors are spheres and conics (a standard surface)."
        )
    if surface.number_after("CURV") == 0.0:
        raise ZmxImportError(
            f"Surface {number} is a mirror that is not between two coordinate breaks with the "
            "same tilt, and it is flat: it would send the light straight back. RayCrafter's flat "
            "mirrors fold the path, between two such breaks."
        )
    if has_tilt:
        raise ZmxImportError(
            f"The curved mirror at surface {number} is tilted or decentred (SCBD); RayCrafter's "
            "curved mirrors are on the axis, at normal incidence."
        )
    if glass_before is not None:
        raise ZmxImportError(
            f"The mirror at surface {number} is inside glass ({glass_before}); RayCrafter's "
            "mirrors are in air."
        )


def give_power(optic: Any, mirrors: list[ZmxCurvedMirror]) -> None:
    """Make each curved mirror's surface of the straight system reflect, unfolded, as the
    bench's does (``mirror_optiland``): its focal length is minus half Optiland's radius."""
    for mirror in mirrors:
        surface = optic.surfaces.surfaces[mirror.surface_number]
        radius_mm = -float(surface.geometry.radius)
        give_curved_mirror(surface, 0.5 * radius_mm)


def add_curved_mirror(
    grouping: SurfaceGrouping,
    surface: Any,
    z: float,
    aperture: ClearAperture | None,
    extras: SurfaceExtras,
    numbers: tuple[int, int],
    notes: list[str],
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
    """
    surface_number, file_number = numbers
    conic = float(np.ravel(getattr(surface.geometry, "k", 0.0))[0])
    mirror = PlacedMirror(
        z=z,
        incidence_deg=0.0,
        shape=MirrorShape.ROUND,
        diameter_mm=UNSIZED_DIAMETER_MM if aperture is None else 2.0 * aperture.semi_aperture_mm,
        radius_mm=-float(surface.geometry.radius),
        conic=conic if conic != 0.0 else 0.0,  # no -0.0
        label=extras.comment,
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


def size_curved_mirrors(
    mirrors: list[tuple[PlacedMirror, int, int, float | None]],
    reach_mm: np.ndarray | None,
    notes: list[str],
) -> None:
    """Size each mirror the file gives no aperture: at least its semi-diameter (``DIAM``, at
    which Zemax blocks nothing) and large enough for the file's own rays, with a note.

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
