"""The fold mirrors of an imported Zemax file as bench elements (#152).

``zmx_unfold`` takes the folds out of the file's text and says what each was. This module
turns them into ``PlacedMirror`` elements: where each stands on the bench, how large it is
(from the file's outline, or else from where the file's own rays meet it) and where it goes
among the lenses. It has no Qt code; ``zmx_import`` calls it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from raycrafter.core.fold_mirrors import check_mirror, face_axes
from raycrafter.core.materials import AIR
from raycrafter.core.state import AnyElement, MirrorShape, PlacedMirror
from raycrafter.core.zmx_import_surfaces import SurfaceGrouping
from raycrafter.core.zmx_unfold import ZmxFold, ZmxImportError

RAY_CLEARANCE = 1.05  # a mirror sized from the file's rays is this much larger than they reach
UNSIZED_MIRROR_DIAMETER_MM = 25.4  # when no ray reaches it either


@dataclass
class MirrorFace:
    """A fold taken out of the file, with where it is on the bench and its face's axes.

    Attributes
    ----------
    fold : ZmxFold
        What ``zmx_unfold`` found.
    z : float
        Where the axis meets the face on the bench (mm).
    axes : numpy.ndarray
        Shape (3, 3): the face's across, along and normal directions (``fold_mirrors``).
    """

    fold: ZmxFold
    z: float
    axes: np.ndarray


def mirror_faces(folds: Sequence[ZmxFold], surface_z: Sequence[float]) -> list[MirrorFace]:
    """Where each fold is on the bench: its distance in front of the surface after it.

    ``surface_z`` is the z (mm) of every surface of the unfolded system.
    """
    faces = []
    for fold in folds:
        z = surface_z[fold.next_surface] - fold.distance_to_next_mm
        # Only the tilt matters for the axes, not the size.
        provisional = PlacedMirror(
            z=z, incidence_deg=fold.incidence_deg, turn_deg=fold.turn_deg, tilt_deg=fold.tilt_deg
        )
        faces.append(MirrorFace(fold, z, face_axes(provisional)))
    return faces


def refuse_folds_in_glass(faces: Sequence[MirrorFace], grouping: SurfaceGrouping) -> None:
    """Refuse a file with a fold mirror inside a lens (a prism): RayCrafter's mirrors stand in
    air or in a medium that fills a gap (#201).

    The glass in front of a fold is a lens's if the surfaces in front of and behind the fold are
    both the lens's. A lens made for a curved surface with glass up to the image counts the
    image as its back (``zmx_import_media.curved_front_thickness_mm``): behind it is the medium.
    """
    for face in faces:
        fold = face.fold
        for lens, numbers in zip(grouping.lenses, grouping.lens_surface_numbers):
            if fold.previous_surface not in numbers or fold.next_surface not in numbers:
                continue
            if lens.medium_after != AIR and face.z >= lens.back_z:
                continue
            raise ZmxImportError(
                f"The mirror at surface {fold.mirror_surface_number} is inside glass "
                f"({fold.glass_in_front}); RayCrafter's mirrors are in air or in a medium."
            )


def radius_on_face(
    optic,
    face: MirrorFace,
    vertex_z: Sequence[float],
    x: np.ndarray,
    y: np.ndarray,
    arrived: np.ndarray,
    recorded_from: int = 0,
) -> float:
    """The largest distance from the face's centre of a traced ray that reaches the face (mm).

    The ray is followed back from the surface after the mirror, along the direction it left
    the surface before it, to the mirror's plane (the path z of the mirror, perpendicular to
    the axis), and then on to the tilted face.

    Parameters
    ----------
    optic : optiland.optic.Optic
        The unfolded system, just traced.
    vertex_z : sequence of float
        Each surface's vertex z in Optiland's global coordinates.
    x, y : numpy.ndarray
        The rays' x and y at every surface (surfaces by rays), as Optiland gives them.
    arrived : numpy.ndarray
        True where a ray arrives at a surface (it got through the one before).
    recorded_from : int
        The first surface Optiland recorded (its trace skipped the ones before): the rows of
        ``optic.surfaces`` start there, while ``x``, ``y`` and ``arrived`` have a row for every
        surface.
    """
    fold = face.fold
    after, before = fold.next_surface, fold.previous_surface

    def recorded(name: str, surface: int) -> np.ndarray:
        return np.asarray(getattr(optic.surfaces, name), dtype=float)[surface - recorded_from]

    cosines = [recorded(name, before) for name in "LMN"]
    ray_z = recorded("z", after)
    depth = ray_z - (vertex_z[after] - fold.distance_to_next_mm)  # from the plane to the ray
    x_plane = x[after] - cosines[0] / cosines[2] * depth
    y_plane = y[after] - cosines[1] / cosines[2] * depth
    normal = face.axes[:, 2]
    along_ray = normal[0] * cosines[0] + normal[1] * cosines[1] + normal[2] * cosines[2]
    distance = -(normal[0] * x_plane + normal[1] * y_plane) / along_ray
    point = np.stack(
        [x_plane + distance * cosines[0], y_plane + distance * cosines[1], distance * cosines[2]]
    )
    across, along = face.axes[:, 0] @ point, face.axes[:, 1] @ point
    radius = np.hypot(across, along)
    reached = arrived[after] & np.isfinite(radius)
    return float(radius[reached].max()) if reached.any() else 0.0


def placed_mirrors(
    folds: Sequence[ZmxFold],
    faces: Sequence[MirrorFace],
    reach_mm: np.ndarray | None,
    notes: list[str],
) -> list[PlacedMirror]:
    """The fold mirrors for the bench, sized from the file's outline or else its rays.

    Parameters
    ----------
    folds, faces : sequence
        The folds and their faces, in order.
    reach_mm : numpy.ndarray or None
        For each fold, the largest distance from the face's centre of the file's own rays
        (``radius_on_face``); None if they could not be traced.
    notes : list of str
        Notes for the user are appended here.
    """
    mirrors = []
    for index, (fold, face) in enumerate(zip(folds, faces)):
        reach = None if reach_mm is None else float(reach_mm[index])
        mirror = PlacedMirror(
            z=face.z,
            incidence_deg=fold.incidence_deg,
            turn_deg=fold.turn_deg,
            tilt_deg=fold.tilt_deg,
            label=fold.label,
        )
        if fold.shape is not None:
            mirror.shape = fold.shape
            mirror.diameter_mm = fold.diameter_mm
            mirror.width_mm, mirror.length_mm = fold.width_mm, fold.length_mm
        else:
            _size_from_rays(mirror, fold, reach, notes)
        try:
            check_mirror(mirror)
        except ValueError as error:
            raise ZmxImportError(f"{fold.description}: {error}.") from error
        if fold.drawn_only:
            fold.notes.append(_enlarge_to_the_rays(mirror, fold, reach))
        notes.extend(fold.notes)
        mirrors.append(mirror)
    return mirrors


def _enlarge_to_the_rays(mirror: PlacedMirror, fold: ZmxFold, reach_mm: float | None) -> str:
    """Make a mirror that has only a semi-diameter at least as large as the file's rays need.

    Zemax does not block rays at a semi-diameter (it is usually automatic), but RayCrafter's
    mirror blocks at its outline, so it must not be smaller than the rays. Returns the note.
    """
    drawn_mm = mirror.diameter_mm
    base = (
        f"{fold.description} has no aperture, only a semi-diameter of {0.5 * drawn_mm:g} mm, "
        "at which Zemax does not block rays."
    )
    if reach_mm is None:
        return f"{base} It is round, {drawn_mm:g} mm across (the file's rays could not be traced)."
    needed_mm = math.ceil(2.0 * reach_mm * RAY_CLEARANCE * 10.0) / 10.0
    if needed_mm > drawn_mm:
        mirror.diameter_mm = needed_mm
        return (
            f"{base} It is round and was enlarged to {needed_mm:g} mm across so that none of "
            "the file's own rays is blocked."
        )
    return f"{base} It is round, {drawn_mm:g} mm across, which the file's rays fit in."


def _size_from_rays(
    mirror: PlacedMirror, fold: ZmxFold, reach_mm: float | None, notes: list[str]
) -> None:
    """Make the mirror round and just large enough not to block the file's own rays."""
    mirror.shape = MirrorShape.ROUND
    if reach_mm:
        mirror.diameter_mm = math.ceil(2.0 * reach_mm * RAY_CLEARANCE * 10.0) / 10.0
        how = "just large enough for the file's own rays, which reach it"
    else:
        mirror.diameter_mm = UNSIZED_MIRROR_DIAMETER_MM
        how = "the default size, as the file's rays could not be followed to it"
    notes.append(
        f"{fold.description} has no aperture or usable size in the file, so Zemax blocks "
        f"nothing there. RayCrafter's mirror blocks rays outside its outline: it is round, "
        f"{mirror.diameter_mm:g} mm across ({how})."
    )


def in_path_order(
    elements: Sequence[AnyElement],
    first_surfaces: Sequence[float],
    folds: Sequence[ZmxFold],
    mirrors: Sequence[PlacedMirror],
) -> list[AnyElement]:
    """The lenses (and any other elements on a surface) and fold mirrors in path order.

    A mirror goes after the surface it follows, and so after every element that starts there or
    earlier. Mirrors that follow the same surface stay in the file's order.
    """
    keyed: list[tuple[float, AnyElement]] = [
        (float(first), element) for element, first in zip(elements, first_surfaces)
    ]
    keyed += [(fold.previous_surface + 0.5, mirror) for fold, mirror in zip(folds, mirrors)]
    return [element for _, element in sorted(keyed, key=lambda pair: pair[0])]  # stable
