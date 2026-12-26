"""Where a folded light path is in space (#149).

A design with fold mirrors is kept as a straight path: ``z`` is the distance along the light
and the mirrors are traced unfolded. This module says where that path is in space, for
drawing, STEP export and so on. It is Qt-free and uses numpy only.

The path is cut into legs, one before the first mirror, one after each mirror. Each leg has a
frame: the columns are the leg's x, y and z axes written in space coordinates. The conventions
are those of ``PlacedMirror``:

* On leg 0, space coordinates equal path coordinates.
* Light meets a mirror along the leg's +z. With angle of incidence ``i`` and turn direction
  ``t = (cos turn, sin turn, 0)`` (in the leg's own axes) the unit normal is
  ``n = sin(i) t - cos(i) z``.
* The axes after the mirror are the mirror images ``(I - 2 n n^T)`` of those in front.
  So after an odd number of mirrors the axes are left-handed. This is intended: it
  equals Zemax's local x and y axes after a fold.

A beam splitter cube that turns the light (#592) folds the path too, as a mirror at 45 degrees in
the middle of its glass: ``folds`` lists both kinds.

A point with path coordinates ``(x, y, z)`` on a leg is at
``origin + frame @ (x, y, z - anchor_z)`` in space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    turns_light,
)

# How far a leg's z axis may stray from the y-z plane of the side view (a direction cosine).
SIDE_PLANE_TOLERANCE = 1e-9
# An obstruction this near (mm) to where the light later meets a fold mirror is its shadow.
SHADOW_TOLERANCE_MM = 0.01


@dataclass(frozen=True)
class Leg:
    """One straight stretch of the folded path.

    Attributes
    ----------
    start_z, end_z : float
        The path z (mm) where the leg starts and ends: the z of the mirror in front of it and of
        the mirror behind it. ``-inf`` for the first leg's start and ``+inf`` for the last
        leg's end.
    anchor_z : float
        The path z (mm) at which ``origin`` is the position: 0 for leg 0, else ``start_z``
        (the z of the mirror where the leg begins).
    origin : numpy.ndarray
        Shape (3,). The space position (mm) of the point on the axis at ``anchor_z``.
    frame : numpy.ndarray
        Shape (3, 3). The columns are the leg's x, y and z axes in space.
    """

    start_z: float
    end_z: float
    anchor_z: float
    origin: np.ndarray
    frame: np.ndarray


@dataclass(frozen=True)
class Fold:
    """Where the path turns: a mirror, or the diagonal of a cube that turns the light.

    Attributes
    ----------
    element_index : int
        The mirror or cube, in ``OpticalState.elements``.
    z : float
        Where the axis meets the reflecting face (mm, along the path): the middle of a cube.
    incidence_deg, turn_deg : float
        As ``PlacedMirror``'s; 45 degrees for a cube.
    """

    element_index: int
    z: float
    incidence_deg: float
    turn_deg: float


def folds_path(element: AnyElement) -> bool:
    """True for an element behind which a new leg starts: a mirror, or a cube that turns the
    light (it is drawn on the leg in front, as both agree on where it is)."""
    return isinstance(element, PlacedMirror) or turns_light(element)


def folds(state: OpticalState) -> list[Fold]:
    """Every fold of the path, in the order the light meets them."""
    found = []
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedMirror):
            found.append(Fold(index, element.z, element.incidence_deg, element.turn_deg))
        elif isinstance(element, PlacedLens) and element.cube is not None and element.cube.turns:
            middle_z = element.z + 0.5 * element.thickness
            found.append(Fold(index, middle_z, 45.0, element.cube.turn_deg))
    return found


def _mirror_normal_in_leg(mirror: PlacedMirror | Fold) -> np.ndarray:
    """The mirror's unit normal in the axes of the leg in front of it."""
    incidence = np.radians(mirror.incidence_deg)
    turn = np.radians(mirror.turn_deg)
    return np.array(
        [
            np.sin(incidence) * np.cos(turn),
            np.sin(incidence) * np.sin(turn),
            -np.cos(incidence),
        ]
    )


def legs(state: OpticalState) -> list[Leg]:
    """The legs of the folded path, in order. One leg, the identity, with no mirrors.

    Elements may touch, so two mirrors may be at the same z: the leg between them then has no
    length, and the order of the elements is the order of the folds.
    """
    start_z = -np.inf
    anchor_z = 0.0
    origin = np.zeros(3)
    frame = np.eye(3)
    result: list[Leg] = []
    for mirror in folds(state):
        result.append(Leg(start_z, mirror.z, anchor_z, origin, frame))
        # The axis point at the mirror (or the middle of a cube), then the frame behind it.
        origin = origin + frame @ np.array([0.0, 0.0, mirror.z - anchor_z])
        normal_in_space = frame @ _mirror_normal_in_leg(mirror)
        frame = (np.eye(3) - 2.0 * np.outer(normal_in_space, normal_in_space)) @ frame
        start_z = mirror.z
        anchor_z = mirror.z
    result.append(Leg(start_z, np.inf, anchor_z, origin, frame))
    return result


def is_folded(state: OpticalState) -> bool:
    """True if the design's path folds: at a mirror, or in a cube that turns the light."""
    return bool(folds(state))


def image_is_turned_over(state: OpticalState) -> bool:
    """True if an odd number of mirrors turns the image over (left-handed axes at the end)."""
    return len(folds(state)) % 2 == 1


# The plots (``report.figures.PLOT_KINDS``) with a picture whose orientation matters: they carry
# the sentence of ``image_orientation_text``. The image simulation says it in its own result.
ORIENTED_PLOTS = (
    "spot_diagram",
    "detector",
    "footprint",
    "psf",
    "two_photon",
    "grid_distortion",
    "back_aperture",
    "footprint_diagram",
    "colour_spot",
    "star_field",
    "star_test",
)


def image_orientation_text(state: OpticalState) -> str:
    """The sentence that says the real image is mirrored compared with the plots, or "" if it
    is not (an even number of mirrors, or none).

    Every result is in the axes of the unfolded design, where x is to the right when y is up.
    Each mirror, flat or curved (#385), reverses the handedness of the axes, so after an odd
    number the real image is the mirror image of the plotted one. It is not turned round in the
    plots.
    """
    if not image_is_turned_over(state):
        return ""
    cubes = " and cubes that turn the light" if any(map(turns_light, state.elements)) else ""
    return (
        "Axes are those of the unfolded design. With an odd number of mirrors (fold or curved)"
        f"{cubes} "
        "the real image is mirrored compared with this one: with y up, x runs the other way."
    )


def is_mirror_shadow(state: OpticalState, obstruction: PlacedObstruction) -> bool:
    """True if this obstruction is the shadow of a tilted mirror that the light meets on another
    leg, as a Newtonian's diagonal shades the light coming in: in space it crosses the axis where
    that mirror does. The straight side view needs it, as the mirror is elsewhere on the path; the
    folded and 3D views show the mirror itself there, so they leave the shadow out (#513).
    """
    legs_list = legs(state)
    own_leg = 0
    for element in state.elements:
        if element is obstruction:
            break
        own_leg += folds_path(element)
    place = np.array(to_space(legs_list, 0.0, 0.0, obstruction.z, leg=own_leg))
    for number, fold in enumerate(folds(state)):
        # The mirror ends leg ``number`` and starts the next one.
        mirror = state.elements[fold.element_index]
        if not isinstance(mirror, PlacedMirror):  # a cube, which is glass and shades nothing
            continue
        if own_leg in (number, number + 1) or mirror.is_curved or mirror.is_normal_incidence:
            continue
        mirror_place = np.array(to_space(legs_list, 0.0, 0.0, mirror.z, leg=number))
        if np.linalg.norm(mirror_place - place) <= SHADOW_TOLERANCE_MM:
            return True
    return False


def is_in_side_plane(state: OpticalState) -> bool:
    """True if every leg stays in the y-z plane of the side view (also with no mirrors)."""
    return all(abs(leg.frame[0, 2]) <= SIDE_PLANE_TOLERANCE for leg in legs(state))


def _leg_numbers(legs_list: list[Leg], z: np.ndarray, leg: int | np.ndarray | None) -> np.ndarray:
    """The leg number of each point: as given, or from its z.

    A point exactly at a mirror's z is on the leg after the mirror (on the axis, the position is
    the same on both legs). NaN counts as the last leg and stays NaN in the result.
    """
    if leg is not None:
        return np.asarray(leg, dtype=int)
    starts = np.array([one_leg.start_z for one_leg in legs_list[1:]])
    return np.searchsorted(starts, z, side="right")


def _leg_arrays(legs_list: list[Leg]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frames (n, 3, 3), origins (n, 3) and anchor z values (n,) of the legs."""
    return (
        np.array([one_leg.frame for one_leg in legs_list]),
        np.array([one_leg.origin for one_leg in legs_list]),
        np.array([one_leg.anchor_z for one_leg in legs_list]),
    )


def to_space(
    legs_list: list[Leg],
    x: float | np.ndarray,
    y: float | np.ndarray,
    z: float | np.ndarray,
    leg: int | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Path coordinates to space coordinates (mm), vectorised and broadcasting.

    Parameters
    ----------
    legs_list : list of Leg
        From ``legs``.
    x, y, z : float or numpy.ndarray
        Path coordinates (mm). They broadcast against each other and against ``leg``.
    leg : int or numpy.ndarray of int, optional
        The leg whose frame to use, whatever z is. Needed for a point on a tilted mirror's face,
        which lies before or after the mirror's path z: its position is the same seen from both
        legs. If omitted, each point's leg comes from its z; a point exactly at a mirror's z is
        on the leg after it.

    Returns
    -------
    tuple of numpy.ndarray
        X, Y, Z in space, of the broadcast shape.
    """
    leg_input = None if leg is None else np.asarray(leg)
    arrays = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (x, y, z)),
        *(() if leg_input is None else (leg_input,)),
    )
    x_b, y_b, z_b = arrays[:3]
    if len(legs_list) == 1 and (leg_input is None or not np.any(leg_input)):
        # No mirrors: the identity.
        return x_b.copy(), y_b.copy(), z_b.copy()
    numbers = _leg_numbers(legs_list, z_b, None if leg_input is None else arrays[3])
    frames, origins, anchors = _leg_arrays(legs_list)
    local = np.stack([x_b, y_b, z_b - anchors[numbers]], axis=-1)
    space = origins[numbers] + np.einsum("...ij,...j->...i", frames[numbers], local)
    return space[..., 0], space[..., 1], space[..., 2]


def to_path(
    legs_list: list[Leg],
    X: float | np.ndarray,
    Y: float | np.ndarray,
    Z: float | np.ndarray,
    leg: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Space coordinates to path coordinates (mm) on the stated leg: the inverse of ``to_space``.

    The leg must be stated: legs can cross in space, so a position alone does not say which
    one it is on.
    """
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (X, Y, Z)), np.asarray(leg))
    numbers = arrays[3].astype(int)
    frames, origins, anchors = _leg_arrays(legs_list)
    relative = np.stack(arrays[:3], axis=-1) - origins[numbers]
    # The frame is orthogonal (a product of reflections), so its inverse is its transpose.
    local = np.einsum("...ji,...j->...i", frames[numbers], relative)
    return local[..., 0], local[..., 1], local[..., 2] + anchors[numbers]


def directions_to_space(
    legs_list: list[Leg],
    L: float | np.ndarray,
    M: float | np.ndarray,
    N: float | np.ndarray,
    leg: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ray direction cosines in the path's axes on a leg to direction cosines in space."""
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (L, M, N)), np.asarray(leg))
    numbers = arrays[3].astype(int)
    frames, _, _ = _leg_arrays(legs_list)
    space = np.einsum("...ij,...j->...i", frames[numbers], np.stack(arrays[:3], axis=-1))
    return space[..., 0], space[..., 1], space[..., 2]


def mirror_face_point_z(
    mirror: PlacedMirror | Fold, x: float | np.ndarray, y: float | np.ndarray
) -> np.ndarray:
    """The path z (mm) of the point of the mirror's face plane (or a cube's diagonal) at transverse ``x``, ``y``.

    From ``n . (p - p0) = 0`` with ``p0 = (0, 0, mirror.z)`` and the normal of the mirror in
    the axes in front of it. Light arriving along +z, in front of the mirror's axis point,
    meets a tilted face before or after ``mirror.z``, depending on the side.
    """
    normal = _mirror_normal_in_leg(mirror)
    x_b, y_b = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return mirror.z + (normal[0] * x_b + normal[1] * y_b) / -normal[2]
