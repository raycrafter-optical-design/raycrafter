"""Off-axis parabolas (#376) in Zemax files, both ways.

Zemax has no off-axis parabola as such: a file holds the parent paraboloid (a ``STANDARD``
mirror surface with conic -1) in axes moved to its vertex by coordinate breaks, so that the
path's axis meets it off its own axis. Thorlabs' files (evaluation#196) do it with the
mirror's own decentre (``SCBD``, applied before the surface and kept for the surfaces behind
it; Edmund's have a second one, applied after the surface, that takes it back), a clear aperture
decentred back to where the light meets the face (``CLAP`` with ``OBDC``), and a coordinate
break behind the mirror that turns the axes onto the reflected light::

    (surface)  thickness to the parent's vertex plane
    MIRROR     STANDARD, CURV -1 / (2 f_p), CONI -1, SCBD decentre (towards the parent's
               axis), CLAP r with OBDC back to the light's axis, thickness to the focus
    COORDBRK   a tilt that turns the axes onto the reflected light, then on

**Writing** (``off_axis_blocks``, called by ``zmx_fold_export``) uses explicit breaks, which
Optiland reads too (it ignores ``SCBD``)::

    COORDBRK   decentre to the parent's vertex and tilt onto its axis, thickness 0
    MIRROR     CURV, CONI -1, CLAP r with OBDC to the point P where the path meets the face;
               thickness to P's plane
    COORDBRK   decentre to P and tilt onto the reflected path's axes, then the thickness on

A collimating OAP (light from its focus) behind an odd number of mirrors is written with the
parent's axes turned half a turn about x (y and z reversed, so the curvature changes sign): the
same mirror. Light from the focus meets the paraboloid twice, on opposite sides of the surface,
and Zemax takes the meeting point by the side the light comes from, expecting the other side
after an odd number of mirrors. Written the usual way it met the paraboloid behind the ray and
stopped every ray (#367; evaluation's Zemax probes of parabolic_scan_engine and of
oap_stop_filled_collimating behind a fold, 2026-12-21). Light along the parent's axis (a
focusing OAP) meets the paraboloid once, so it needs nothing.

The thickness of the surface in front is lengthened (or shortened) by the path distance from P
to the vertex's plane. A stop on the mirror is written one of two ways (#406):

- On a flat surface at P, in front of the first break, a disc across the path of the stop's
  radius (``off_axis_parabola.stop_radius_mm``), which RayCrafter's fields fill when they fill
  the stop; the mirror's own aperture trims what falls outside the face, as on the bench. With
  ray aiming off the beams pivot there, at P.
- On the mirror surface itself (``STOP`` in its block, as Thorlabs' files have it) when the
  beams pivot in the parent's vertex plane, as those imported from such a file do
  (``stop_on_the_face``): Zemax's paraxial trace ignores the decentre, so its entrance pupil,
  where it aims each beam's centre with ray aiming off, is the surface's own plane.

**Reading** (``read_off_axis_mirror``, called by ``zmx_unfold``) accepts either layout, and
any decentres and tilts that put the parts in the same places: it follows Zemax's axes
through the breaks (``_Axes``), finds P where the path's axis meets the paraboloid's concave
side, and checks that the light arrives along the parent's axis (it focuses) or from its focus
(it ``collimates``), and that the axes after the last break run along the reflected path with
x and y the path's mirrored (Zemax's z points back after an odd number of mirrors, as in
``zmx_unfold``). From that come the off-axis angle, the direction of the turn and the distances
along the path in front of P and behind it. Anything else is refused with ``ZmxImportError``.

Axes here are the path's in front of the mirror, the origin where the file's surface in front
ends (on the path's axis). A break turns Zemax's axes by the right-handed rotations about x,
then y, then z (order 0, ``PARM 6`` 0), after its decentre.

This module has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from raycrafter.core import off_axis_parabola
from raycrafter.core.state import BeamField, MirrorShape, OpticalState, PlacedMirror
from raycrafter.core.stop import filled_stop
from raycrafter.core.zmx_errors import ZmxImportError

# Between the label and the part number in the comment of a catalogue part (#497)
LABEL_AND_PART = " - "
TOLERANCE = 1e-6  # directions (radians) and distances (mm) this close count as the same
# The axes behind the mirror may be this far off the reflected light: Edmund 36599's file is
# drawn for 190.6 mm but decentred by 190.5 mm, which puts them 5e-5 mm off (#533).
OFF_PATH_TOLERANCE_MM = 1e-3

# A decentre in x and y (mm), then a tilt about x, y and z (degrees)
_OwnBreak = tuple[tuple[float, float], tuple[float, float, float]]


# ------------------------------------------------------------------------------ rotations


def _about(axis: int, angle_deg: float) -> np.ndarray:
    """The right-handed rotation by an angle (degrees) about x (0), y (1) or z (2)."""
    cos, sin = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    first, second = [(1, 2), (2, 0), (0, 1)][axis]
    rotation = np.eye(3)
    rotation[first, first] = rotation[second, second] = cos
    rotation[first, second], rotation[second, first] = -sin, sin
    return rotation


def break_rotation(tilt_x_deg: float, tilt_y_deg: float, tilt_z_deg: float) -> np.ndarray:
    """A coordinate break's turn of the axes (order 0): about x, then the new y, then z."""
    return _about(0, tilt_x_deg) @ _about(1, tilt_y_deg) @ _about(2, tilt_z_deg)


def break_tilts(rotation: np.ndarray) -> tuple[float, float, float]:
    """The tilts (degrees) about x, y and z of a break that turns the axes by ``rotation``
    (the inverse of ``break_rotation``)."""
    tilt_y = math.asin(max(-1.0, min(1.0, float(rotation[0, 2]))))
    if abs(math.cos(tilt_y)) < 1e-9:
        # Tilted by 90 degrees about y, the tilts about x and z turn about the same axis: all
        # of it is put about x.
        tilt_x = math.atan2(float(rotation[2, 1]), float(rotation[1, 1]))
        tilt_z = 0.0
    else:
        tilt_x = math.atan2(-float(rotation[1, 2]), float(rotation[2, 2]))
        tilt_z = math.atan2(-float(rotation[0, 1]), float(rotation[0, 0]))
    return tuple(_clean(math.degrees(angle)) for angle in (tilt_x, tilt_y, tilt_z))  # type: ignore[return-value]


def _clean(value: float) -> float:
    """A value with a rounding error from 0 (or a whole number) taken off."""
    rounded = round(value)
    return float(rounded) if abs(value - rounded) < 1e-9 else value


def _reflected(vectors: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Vectors (as columns) mirrored in the plane of this unit normal."""
    return vectors - 2.0 * np.outer(normal, normal @ vectors)


# ------------------------------------------------------------------------------- writing


@dataclass
class WrittenMirror:
    """What ``off_axis_blocks`` writes for one off-axis parabola.

    Attributes
    ----------
    blocks : list of list of str
        The surfaces, in order (a flat stop surface, the break, the mirror, the break).
    in_front_mm : float
        The path distance to add to the thickness of the surface in front (as the file
        writes it, so reversed after an odd number of mirrors).
    """

    blocks: list[list[str]]
    in_front_mm: float


def off_axis_blocks(
    mirror: PlacedMirror,
    mirrors_passed: int,
    after_mm: float,
    stop: WrittenStop | None,
    comment: str,
    mirror_glass_line: str,
    medium: tuple[list[str], list[str]],
) -> WrittenMirror:
    """The surfaces that write an off-axis parabola (module docstring), ``after_mm`` the path
    distance from it to the next surface, ``mirrors_passed`` the mirrors in front of it,
    ``stop`` how the file's stop is written on it (None if it is not the stop) and ``medium`` the
    lines that carry the medium it is in on behind a surface (``zmx_fold_export.medium_lines``)."""
    sign = -1.0 if mirrors_passed % 2 == 1 else 1.0  # Zemax's z along the path, or against it
    frame = off_axis_parabola.parent_frame(mirror)
    vertex = frame.vertex
    in_front = np.diag([1.0, 1.0, sign])
    # The mirror's axes: the parent's, with x turned over after an odd number of mirrors, so
    # that they are a turn of Zemax's axes in front (and the paraboloid is the same).
    at_mirror = np.column_stack([sign * frame.axes[0], frame.axes[1], frame.axes[2]])
    # The paraboloid's z along its axis (towards the focus), or against it: see the module
    # docstring (#367). Reversed, the axes are still a turn of Zemax's axes in front.
    axis_sign = -1.0 if mirror.collimates and sign < 0.0 else 1.0
    at_mirror = at_mirror @ np.diag([1.0, axis_sign, axis_sign])
    hit = at_mirror.T @ (-vertex)  # P in the mirror's axes
    normal = off_axis_parabola.tangent_normal(mirror)
    behind = _reflected(np.eye(3), normal) @ np.diag([1.0, 1.0, -sign])
    focal_mm = mirror.parent_focal_length_mm
    first_break = _break_lines(
        vertex[0], vertex[1], break_tilts(in_front.T @ at_mirror), 0.0, "to the parent's vertex"
    )
    surface = [
        "SURF 0",
        *([f"  COMM {comment}"] if comment else []),
        "  TYPE STANDARD",
        f'  CURV {_number(-axis_sign / (2.0 * focal_mm))} 0 0 0 0 ""',
        "  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0",
        "  MIRR 2 0",
        *(["  STOP"] if stop is not None and stop.on_face else []),
        f"  DISZ {_number(_clean(hit[2]))}",
        mirror_glass_line,
        "  CONI -1",
        f'  DIAM {_number(math.hypot(hit[0], hit[1]) + mirror.half_width_mm)} 1 0 0 1 ""',
        f'  MEMA {_number(math.hypot(hit[0], hit[1]) + mirror.half_width_mm)} 0 0 0 1 ""',
        f"  CLAP 0 {_number(mirror.half_width_mm)} 0",
        f"  OBDC {_number(_clean(hit[0]))} {_number(_clean(hit[1]))}",
    ]
    second_break = _break_lines(
        hit[0], hit[1], break_tilts(at_mirror.T @ behind), -sign * after_mm, "onto the path"
    )
    blocks = [first_break, surface, second_break]
    in_front_mm = sign * vertex[2]
    if stop is not None and not stop.on_face:
        # Its semi-diameter is fixed: a file whose aperture floats by the stop takes the
        # pupil's size from it. It has no aperture of its own (it blocks nothing).
        radius = _number(stop.radius_mm)
        marks, glass = medium
        named = f"  COMM stop - {marks[0].split(maxsplit=1)[1]}" if marks else "  COMM stop"
        flat = ["SURF 0", named, "  TYPE STANDARD", "  CURV 0.0", "  STOP", "  MIRR 2 0"]
        flat += [f"  DISZ {_number(in_front_mm)}", *glass, f'  DIAM {radius} 1 0 0 1 ""']
        blocks.insert(0, flat)
        in_front_mm = 0.0
    return WrittenMirror(blocks, in_front_mm)


@dataclass(frozen=True)
class WrittenStop:
    """How the file's stop is written on an off-axis parabola (module docstring).

    Attributes
    ----------
    on_face : bool
        True to put it on the mirror surface itself, False on a flat surface at P.
    radius_mm : float
        The flat surface's semi-diameter: the disc the fields fill when they fill the stop,
        else the mirror's radius (Zemax then only draws it).
    """

    on_face: bool
    radius_mm: float


def stop_on_the_face(state: OpticalState) -> PlacedMirror | None:
    """The off-axis parabola whose own surface carries the file's stop (#406), or None.

    Zemax puts the paraxial entrance pupil of a stop on an OAP's surface in the parent's vertex
    plane, and aims each beam's centre there with ray aiming off: beams imported from such a
    file pivot there (``zmx_curved_mirror.pivot_at_zemax_pupil``). Writing the stop on the
    surface keeps that pivot. It is done when the fields fill no stop, the stop is a focusing
    OAP that is the first element (nothing in front images the plane elsewhere, and no tilt
    in front leaves the pupil undefined, as ``read_off_axis_mirror`` refuses), and every field
    is a beam that pivots in that plane. Give it the whole bench, with its fold mirrors.
    """
    if filled_stop(state) is not None or not state.fields or not state.elements:
        return None
    mirror = state.elements[0]
    if not isinstance(mirror, PlacedMirror) or not (mirror.is_stop and mirror.is_off_axis):
        return None
    if mirror.collimates:
        return None  # light from the focus: a tilt in front, and no paraxial pupil to keep
    pupil_z = vertex_plane_z(mirror)
    if all(
        isinstance(light, BeamField)
        and light.pivot_z_mm is not None
        and abs(light.pivot_z_mm - pupil_z) <= TOLERANCE
        for light in state.fields
    ):
        return mirror
    return None


def vertex_plane_z(mirror: PlacedMirror) -> float:
    """The bench z (mm) of a focusing OAP's parent vertex plane: Zemax's paraxial entrance
    pupil of a stop on its surface (the path distance beyond P to that plane, as read by
    ``read_off_axis_mirror``'s ``pupil_offset_mm``)."""
    return mirror.z + float(off_axis_parabola.parent_frame(mirror).vertex[2])


def _break_lines(
    decentre_x: float,
    decentre_y: float,
    tilts: tuple[float, float, float],
    thickness_mm: float,
    comment: str,
) -> list[str]:
    """A coordinate break (order 0) as Zemax writes one."""
    return [
        "SURF 0",
        f"  COMM {comment}",
        "  TYPE COORDBRK",
        "  CURV 0.0 0 0.0 0.0 0",
        "  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0",
        "  MIRR 2 0",
        f"  PARM 1 {_number(_clean(decentre_x))}",
        f"  PARM 2 {_number(_clean(decentre_y))}",
        *(f"  PARM {index} {_number(tilt)}" for index, tilt in zip((3, 4, 5), tilts)),
        "  PARM 6 0",
        f"  DISZ {_number(_clean(thickness_mm))}",
        '  DIAM 0 0 0 0 1 ""',
        '  MEMA 0 0 0 0 1 ""',
    ]


def _number(value: float) -> str:
    """A number as the file writes it: all its digits; 0 for any zero."""
    return "0" if value == 0.0 else repr(float(value))


# ------------------------------------------------------------------------------- reading


@dataclass
class ZmxOffAxisMirror:
    """An off-axis parabola read from a file.

    Attributes
    ----------
    file_surface_number : int
        The mirror surface's number in the file.
    mirror : PlacedMirror
        Its settings (z 0: placed by the importer); round, of the file's aperture, else of
        ``UNSIZED`` and sized later.
    in_front_mm : float
        The path distance from where the surface in front ends to P (may be negative).
    after_mm : float
        The path distance from P to the next surface.
    pupil_offset_mm : float or None
        With the stop on the mirror: how far along the path beyond P Zemax's paraxial
        entrance pupil is (the mirror surface's own plane, Zemax's paraxial trace ignoring
        decentres); None if a tilt in front of the mirror leaves it undefined.
    has_aperture : bool
        True if the file gives the mirror a round aperture centred where the light meets it.
    aperture_note : str
        What was not kept of the file's aperture, or "".
    stop_disc_radius_mm : float or None
        The semi-diameter (mm) of a flat stop disc right where the light meets the mirror, as
        ``off_axis_blocks`` writes a filled stop (``kept_lines``); None otherwise.
    comments : tuple of str
        The comments of the mirror surface and of the surface in front of the group, one of
        which names the part in a vendor's file (Edmund's the first, Thorlabs' the second).
    """

    file_surface_number: int
    mirror: PlacedMirror
    in_front_mm: float
    after_mm: float
    pupil_offset_mm: float | None
    has_aperture: bool
    aperture_note: str
    stop_disc_radius_mm: float | None = None
    comments: tuple[str, ...] = ()


class _Axes:
    """Zemax's axes followed through breaks: ``origin`` and ``rotation`` (columns: x, y, z)
    in the path's axes in front of the mirror."""

    def __init__(self, sign: float) -> None:
        self.origin = np.zeros(3)
        self.rotation = np.diag([1.0, 1.0, sign])

    def apply_break(self, decentre: tuple[float, float], tilts: tuple[float, ...]) -> None:
        """A break of order 0: decentre along x and y, then tilt."""
        self.origin = self.origin + self.rotation @ np.array([decentre[0], decentre[1], 0.0])
        self.rotation = self.rotation @ break_rotation(*tilts)

    def move(self, thickness_mm: float) -> None:
        """Move on along z by a thickness."""
        self.origin = self.origin + thickness_mm * self.rotation[:, 2]


def is_off_axis_group(surfaces: list[Any], index: int) -> bool:
    """True if the surfaces from ``index`` are an off-axis parabola: a mirror with conic -1
    and a curvature, with its own decentre (SCBD), or a coordinate break right in front of
    it; then a coordinate break."""
    first = surfaces[index]
    if first.kind == "COORDBRK" and index + 2 < len(surfaces):
        return _is_parabolic_mirror(surfaces[index + 1]) and surfaces[index + 2].kind == "COORDBRK"
    if first.is_mirror and index + 1 < len(surfaces):
        return (
            _is_parabolic_mirror(first)
            and first.words("SCBD") is not None
            and surfaces[index + 1].kind == "COORDBRK"
        )
    return False


def _is_parabolic_mirror(surface: Any) -> bool:
    return (
        surface.is_mirror
        and surface.kind == "STANDARD"
        and surface.number_after("CONI") == -1.0
        and surface.number_after("CURV") != 0.0
    )


def read_off_axis_mirror(
    surfaces: list[Any],
    index: int,
    mirrors_passed: int,
    parm: Any,
) -> tuple[ZmxOffAxisMirror, int]:
    """Read the off-axis parabola whose group starts at ``index`` (``is_off_axis_group``);
    return it and the index of the surface after the group.

    ``parm(surface, n)`` reads a break's ``PARM n``; surfaces are ``zmx_unfold``'s.
    """
    sign = -1.0 if mirrors_passed % 2 == 1 else 1.0
    axes = _Axes(sign)
    tilted_in_front = False
    position = index
    if surfaces[position].kind == "COORDBRK":
        first = surfaces[position]
        _refuse_order(first, parm)
        tilts = (parm(first, 3), parm(first, 4), parm(first, 5))
        axes.apply_break((parm(first, 1), parm(first, 2)), tilts)
        axes.move(first.thickness_mm)
        tilted_in_front = any(abs(tilt) > 0.0 for tilt in tilts)
        position += 1
    surface = surfaces[position]
    number = surface.number
    if surface.words("STOP") is not None and tilted_in_front:
        raise ZmxImportError(
            f"The stop is on the off-axis parabola at surface {number}, behind a tilt; "
            "RayCrafter cannot place its pupil."
        )
    before, behind = _own_breaks(surface)
    if before is not None:
        axes.apply_break(*before)
        tilted_in_front = tilted_in_front or any(abs(tilt) > 0.0 for tilt in before[1])
    curvature = surface.number_after("CURV")
    focal_mm = 1.0 / (2.0 * abs(curvature))
    vertex, axis_rotation = axes.origin.copy(), axes.rotation.copy()
    towards_focus = math.copysign(1.0, curvature) * axis_rotation[:, 2]
    hit_along = _meeting_point(vertex, towards_focus, focal_mm, number)
    hit = np.array([0.0, 0.0, hit_along])
    normal = _face_normal(hit - vertex, towards_focus, focal_mm)
    if normal[2] > 0.0:
        raise ZmxImportError(
            f"The light meets the off-axis parabola at surface {number} from behind."
        )
    along = np.array([0.0, 0.0, 1.0])
    reflected = along - 2.0 * (along @ normal) * normal
    if np.linalg.norm(along + towards_focus) < TOLERANCE:
        collimates = False
    elif np.linalg.norm(reflected - towards_focus) < TOLERANCE:
        collimates = True
    else:
        raise ZmxImportError(
            f"The off-axis parabola at surface {number} is met neither by light along its "
            "axis nor by light from its focus; RayCrafter's off-axis parabolas are used one of "
            "those two ways."
        )
    off_axis_deg = 2.0 * math.degrees(math.acos(max(-1.0, min(1.0, -float(normal[2])))))
    turn_deg = math.degrees(math.atan2(normal[1], normal[0])) % 360.0

    # Behind the mirror: Zemax's axes stay (or are taken back by the mirror's own second SCBD),
    # and the break after it turns them.
    if behind is not None:
        axes.apply_break(*behind)
    axes.move(surface.thickness_mm)
    last = surfaces[position + 1]
    _refuse_order(last, parm)
    axes.apply_break((parm(last, 1), parm(last, 2)), (parm(last, 3), parm(last, 4), parm(last, 5)))
    expected = _reflected(np.eye(3), normal) @ np.diag([1.0, 1.0, -sign])
    if np.max(np.abs(axes.rotation - expected)) > TOLERANCE:
        raise ZmxImportError(
            f"The coordinate break behind the off-axis parabola at surface {number} (surface "
            f"{last.number}) does not turn the axes onto the reflected light, as RayCrafter "
            "needs to go on along the path."
        )
    from_hit = axes.origin - hit
    beyond_mm = float(from_hit @ reflected)
    if np.linalg.norm(from_hit - beyond_mm * reflected) > OFF_PATH_TOLERANCE_MM:
        raise ZmxImportError(
            f"The coordinate break behind the off-axis parabola at surface {number} (surface "
            f"{last.number}) is off the reflected light's axis."
        )
    after_mm = beyond_mm - sign * last.thickness_mm  # Zemax's z points back behind it

    # As ``fold_mirrors`` makes one: round, its incidence exactly half its off-axis angle (#518).
    off_axis_deg = _clean(off_axis_deg)
    mirror = PlacedMirror(
        z=0.0,
        incidence_deg=0.5 * off_axis_deg,
        turn_deg=_clean(turn_deg) % 360.0,
        shape=MirrorShape.ROUND,
        radius_mm=2.0 * focal_mm,
        conic=-1.0,
        off_axis_deg=off_axis_deg,
        collimates=collimates,
        label=surface.comment,
    )
    has_aperture, aperture_note = _read_aperture(surface, mirror, hit, vertex, axis_rotation)
    pupil = None if tilted_in_front else float(vertex[2] - hit_along)
    reading = ZmxOffAxisMirror(
        file_surface_number=number,
        mirror=mirror,
        in_front_mm=hit_along,
        after_mm=after_mm,
        pupil_offset_mm=pupil,
        has_aperture=has_aperture,
        aperture_note=aperture_note,
        comments=(surface.comment, surfaces[index - 1].comment if index > 0 else ""),
    )
    return reading, position + 2


def _own_breaks(surface: Any) -> tuple[_OwnBreak | None, _OwnBreak | None]:
    """The mirror surface's own decentre and tilt in front of it and behind it (each None if the
    file gives none), from its lines ``SCBD w 0 0 dx dy tx ty tz``, w 1 for in front and 2 for
    behind (``zmx_plate``)."""
    breaks: dict[int, _OwnBreak] = {}
    for line in surface.lines[1:]:
        words = line.split()
        if not words or words[0] != "SCBD":
            continue
        values = [_number_word(word) for word in words[1:9]] + [0.0] * 8
        where = int(values[0])
        if where not in (1, 2) or (where == 2 and any(values[1:3])):
            raise ZmxImportError(
                f"The off-axis parabola at surface {surface.number} has a surface tilt (SCBD) "
                "that RayCrafter does not read; it reads a decentre in front of the surface and "
                "one behind it."
            )
        breaks[where] = ((values[3], values[4]), (values[5], values[6], values[7]))
    return breaks.get(1), breaks.get(2)


def _number_word(word: str) -> float:
    try:
        return float(word)
    except ValueError as error:
        raise ZmxImportError(f"A surface tilt (SCBD) holds {word!r}, not a number.") from error


def kept_lines(mirror: Any, in_front: Any, reading: ZmxOffAxisMirror) -> list[str]:
    """The lines of the flat surface that stands for the mirror in the straight text (its
    comment, the stop if it is one, and the glass it is in), ``in_front`` the surface kept in
    front of it with its thickness already up to the mirror.

    A flat stop with no aperture right where the light meets the mirror (as
    ``off_axis_blocks`` writes a stop on it) moves onto the mirror, with its semi-diameter (a
    file whose aperture floats by the stop needs it); the mirror's pupil is then there, and the
    disc's semi-diameter is kept in ``reading.stop_disc_radius_mm``.
    """
    is_stop = mirror.words("STOP") is not None
    moved = []
    if _is_bare_stop(in_front) and in_front.thickness_mm <= TOLERANCE:
        in_front.lines = [line for line in in_front.lines if line.split()[:1] != ["STOP"]]
        moved = [line for line in in_front.lines if line.split()[:1] == ["DIAM"]]
        is_stop = True
        reading.pupil_offset_mm = 0.0
        if moved and float(moved[0].split()[1]) > 0.0:
            reading.stop_disc_radius_mm = float(moved[0].split()[1])
    comment = [f"  COMM {mirror.comment}"] if mirror.comment else []
    stop = ["  STOP", *moved] if is_stop else []
    glass = [line for line in in_front.lines if line.split()[:1] == ["GLAS"]]
    return [f"SURF {mirror.number}", *comment, "  TYPE STANDARD", "  CURV 0.0", *stop, *glass]


def _is_bare_stop(surface: Any) -> bool:
    """True for a flat stop surface with no aperture of its own."""
    return (
        surface.words("STOP") is not None
        and surface.kind == "STANDARD"
        and surface.number_after("CURV") == 0.0
        and not any(surface.words(key) for key in ("CLAP", "FLAP", "SQAP", "ELAP", "OBSC"))
    )


def _refuse_order(surface: Any, parm: Any) -> None:
    if parm(surface, 6) != 0.0:
        raise ZmxImportError(
            f"The coordinate break at surface {surface.number} tilts before it decentres "
            "(order 1); RayCrafter reads breaks of order 0 at an off-axis parabola."
        )


def _meeting_point(
    vertex: np.ndarray, towards_focus: np.ndarray, focal_mm: float, number: int
) -> float:
    """How far along the path's axis (from the origin) it meets the paraboloid on the side its
    focus is on, where light coming along the axis is reflected (``ZmxImportError`` if it
    does not).

    With w the distance from the vertex towards the focus and rho that from the parent's axis,
    the paraboloid is rho^2 = 4 f_p w; along the path's axis both are quadratic in the
    distance s, so its crossings are the roots of a s^2 + b s + c = 0."""
    point = -vertex  # the origin, from the vertex
    along_axis = point @ towards_focus
    a = 1.0 - towards_focus[2] ** 2
    b = 2.0 * (point[2] - along_axis * towards_focus[2]) - 4.0 * focal_mm * towards_focus[2]
    c = point @ point - along_axis**2 - 4.0 * focal_mm * along_axis
    if abs(a) < 1e-12:
        roots = [-c / b] if b != 0.0 else []
    else:
        discriminant = b * b - 4.0 * a * c
        root = math.sqrt(discriminant) if discriminant >= 0.0 else math.nan
        roots = [] if math.isnan(root) else [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
    for along in sorted(roots):
        normal = _face_normal(np.array([0.0, 0.0, along]) - vertex, towards_focus, focal_mm)
        if normal[2] < 0.0:  # the light leaves the focus's side there: it is reflected
            return float(along)
    raise ZmxImportError(
        f"The path's axis does not meet the off-axis parabola at surface {number} on its "
        "reflecting side."
    )


def _face_normal(relative: np.ndarray, towards_focus: np.ndarray, focal_mm: float) -> np.ndarray:
    """The unit normal of the paraboloid at a point (relative to its vertex) pointing out of
    its concave side (towards the focus side, against light that meets it)."""
    along_axis = relative @ towards_focus
    across = relative - along_axis * towards_focus
    # rho^2 - 4 f w = 0: its gradient points away from the focus; the inner normal is minus it.
    gradient = 2.0 * across - 4.0 * focal_mm * towards_focus
    return -gradient / np.linalg.norm(gradient)


def _read_aperture(
    surface: Any,
    mirror: PlacedMirror,
    hit: np.ndarray,
    vertex: np.ndarray,
    rotation: np.ndarray,
) -> tuple[bool, str]:
    """Size the mirror from the file's clear aperture (``CLAP`` with ``OBDC``) if it is a
    circle centred where the path meets the face; else say what was not kept."""
    clap = surface.words("CLAP")
    if clap is None:
        return False, ""
    radius_mm = surface.number_after("CLAP", 2)
    centre = np.array([surface.number_after("OBDC", 1), surface.number_after("OBDC", 2)])
    hit_across = (rotation.T @ (hit - vertex))[:2]
    if surface.number_after("CLAP", 1) > 0.0 or radius_mm <= 0.0:
        return False, "an aperture that is not a plain circle"
    if np.linalg.norm(centre - hit_across) > TOLERANCE:
        return False, "an aperture that is not centred where the light meets it"
    mirror.diameter_mm = 2.0 * radius_mm
    return True, ""
