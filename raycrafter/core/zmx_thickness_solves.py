"""Solve the marginal ray height solves of a ZMX file (``MAZH``) before it is imported (#491).

A thickness in a ZMX file can carry a solve, which Zemax applies each time it opens the file.
The number after ``DISZ`` is only the last result, and differs from what Zemax then uses if, for
example, its glass data have changed since. The solve on nearly every lens file is the marginal
ray height one, on the last thickness::

    MAZH height zone

It sets the thickness so that the marginal ray (on axis, primary wavelength) meets the next
surface at ``height`` (mm): a paraxial ray at zone 0, else the real ray at that fraction of the
pupil. The ray is aimed as the file aims its rays: at the paraxial entrance pupil, or, with real
ray aiming (``RAIM``), at that fraction of the stop. Checked against OpticStudio on
US08964096-2, both ways (``test_zmx_thickness_solves``).

The thicknesses are solved in the text (``solve_thicknesses``), so everything the import reads
from it follows. The rays are traced through the straight system the import makes of the file, with
RayCrafter's glasses. A solve can change the pupil (an aperture given as an F-number), and so
the others: they are solved in turn until none moves. A thickness that picks up a solved one
(``PZUP``) follows it. A solve that cannot be applied keeps the file's thickness, with a note.

Other solves are not applied: the file's value is used, with a note
(``_other_solves_notes``). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core.zmx_import_stop import ray_aiming_kind

# A solved thickness this close to the file's is the file's: it is then kept to the last digit.
SAME_THICKNESS_MM = 1e-6
NOTICEABLE_MM = 1e-3  # a thickness that moves by more than this is mentioned
MOST_ROUNDS = 20  # of solving every thickness in turn, until none moves
SMALLEST_SLOPE = 1e-9  # a ray flatter than this meets no height at a useful distance

HEIGHT_SOLVE = "MAZH"
THICKNESS_PICKUP = "PZUP"
OTHER_THICKNESS_SOLVES = {"CHZH": "a chief ray height solve"}
# The third word of a CURV line: 0 fixed, 1 variable, 4 a pickup (whose value the file holds);
# the others are solves (a ray's angle, the element's power, the F-number, ...).
CURVATURES_WITHOUT_SOLVE = ("0", "1", "4")


@dataclass
class StraightSystem:
    """What a solve needs of the system the import reads from a text.

    Attributes
    ----------
    optic : Optic
        The straight (unfolded) system.
    file_numbers : list of int
        The file's number of each of its surfaces.
    why_not : str
        Why no ray of this system can be used for a solve; empty if they can.
    """

    optic: object
    file_numbers: list[int]
    why_not: str = ""


@dataclass
class _Surface:
    """One surface of the text: the line numbers of what a solve reads and changes."""

    thickness_line: int | None = None
    words: dict[str, list[str]] = field(default_factory=dict)  # by keyword, the first of each

    @property
    def is_mirror(self) -> bool:
        return self.words.get("GLAS", [])[1:2] == ["MIRROR"]

    @property
    def is_ignored(self) -> bool:
        """True if Zemax is set to ignore the surface (``zmx_unfold``)."""
        return self.words.get("HIDE", [])[6:7] == ["1"]


class _CannotSolve(Exception):
    """Why a solve cannot be applied, in words for the user."""


def solve_thicknesses(
    text: str, read_system: Callable[[str], StraightSystem]
) -> tuple[str, list[str]]:
    """The text with each marginal ray height solve applied, and the notes for the user.

    Parameters
    ----------
    text : str
        The file's text, folds and all.
    read_system : callable
        Makes the straight system of such a text. Called only if the file has a solve.
    """
    surfaces = _surfaces(text)
    notes = _other_solves_notes(surfaces)
    last_number = max(surfaces, default=0)
    solves = [
        number
        for number, surface in surfaces.items()
        # The image's thickness is no part of the system, nor is a surface Zemax ignores.
        if HEIGHT_SOLVE in surface.words and number < last_number and not surface.is_ignored
    ]
    if not solves:
        return text, notes

    solved = text
    failed: dict[int, str] = {}
    for number in list(solves):  # those that no trace is needed to refuse
        try:
            _height_and_zone(surfaces[number])
        except _CannotSolve as reason:
            failed[number] = str(reason)
    try:
        solved = _solve_all(text, solves, failed, read_system)
    except _CannotSolve as reason:
        failed = dict.fromkeys(solves, str(reason))

    before, after = _surfaces(text), _surfaces(solved)
    for number in solves:
        if number in failed:
            notes.append(
                f"The thickness after surface {number} has a marginal ray height solve that was "
                f"not applied ({failed[number]}); the thickness in the file was used."
            )
            continue
        old_mm, new_mm = _thickness(before[number]), _thickness(after[number])
        if abs(new_mm - old_mm) > NOTICEABLE_MM:
            notes.append(
                f"The thickness after surface {number} was solved, as Zemax does (a marginal ray "
                f"height solve): {new_mm:.6g} mm, not the {old_mm:.6g} mm stored in the file."
            )
    return solved, notes


def _solve_all(
    text: str,
    solves: list[int],
    failed: dict[int, str],
    read_system: Callable[[str], StraightSystem],
) -> str:
    """The text with every solve applied, in turn, until none moves its thickness. A solve that
    fails is added to ``failed`` and its thickness put back.

    Raises
    ------
    _CannotSolve
        If they do not settle.
    """
    solved = text
    system = read_system(solved)
    for _ in range(MOST_ROUNDS):
        moved = False
        for number in solves:
            if number in failed:
                continue
            surfaces = _surfaces(solved)
            try:
                change_mm = _thickness_change(system, number, surfaces, solved)
            except _CannotSolve as reason:
                failed[number] = str(reason)
                stored_mm = _thickness(_surfaces(text)[number])
                if _thickness(surfaces[number]) == stored_mm:
                    continue
                new_mm = stored_mm
            else:
                if abs(change_mm) <= SAME_THICKNESS_MM:
                    continue
                new_mm = _thickness(surfaces[number]) + change_mm
            solved = _with_thickness(solved, number, new_mm)
            system = read_system(solved)
            moved = True
        if not moved:
            return solved
    raise _CannotSolve("the file's solves do not settle")


def _thickness_change(
    system: StraightSystem, number: int, surfaces: dict[int, _Surface], text: str
) -> float:
    """How much (mm, as the file counts it) the thickness after surface ``number`` must grow
    for the marginal ray to meet the next surface at the solve's height."""
    if system.why_not:
        raise _CannotSolve(system.why_not)
    height_mm, zone = _height_and_zone(surfaces[number])
    if number == 0:
        raise _CannotSolve("it is on the object's distance")
    if height_mm == zone == 0.0 and _is_first_power(surfaces, number):
        # A mirror in parallel light, as in the vendors' files of off-axis parabolas (whose next
        # surface is a break): its paraxial focus, in the file's signs, on the parent's axis.
        return 0.5 / _curvature(surfaces[number]) - _thickness(surfaces[number])
    if number + 1 not in system.file_numbers:
        # A coordinate break or a fold mirror (or a surface left out), which is not traced.
        raise _CannotSolve("RayCrafter does not trace the rays at the next surface")
    # The surface traced last before it: itself or, for a break or a fold mirror, the one in
    # front (the unfolded path between them is straight, and in air).
    place = system.file_numbers.index(number + 1) - 1
    if place == 0:
        raise _CannotSolve("RayCrafter traces no surface in front of it")
    optic = system.optic
    next_radius_mm = float(optic.surfaces.surfaces[place + 1].geometry.radius)  # type: ignore[attr-defined]
    if zone != 0.0 and height_mm != 0.0 and math.isfinite(next_radius_mm):
        raise _CannotSolve("it is for a real ray's height on a curved surface")

    y_mm, slope, to_next_mm = _marginal_ray(optic, place, zone, ray_aiming_kind(text) == "real")
    if not (math.isfinite(y_mm) and math.isfinite(slope)) or abs(slope) < SMALLEST_SLOPE:
        raise _CannotSolve("the marginal ray does not reach that height")
    change_mm = (height_mm - y_mm) / slope - to_next_mm  # along the path
    path_mm = _path_sign(surfaces, number) * _thickness(surfaces[number])
    if path_mm + change_mm < 0.0 <= path_mm:  # not one the file already has backwards
        raise _CannotSolve("the marginal ray reaches that height only in front of the surface")
    return _path_sign(surfaces, number) * change_mm


def _is_first_power(surfaces: dict[int, _Surface], number: int) -> bool:
    """True if surface ``number`` is a curved mirror that parallel light meets with only flat
    surfaces, breaks and flat mirrors in air in front of it."""
    surface = surfaces[number]
    if not surface.is_mirror or _curvature(surface) == 0.0:
        return False
    if not math.isinf(_thickness(surfaces[0])):
        return False
    in_front = [other for place, other in surfaces.items() if place < number]
    return all(
        _curvature(other) == 0.0
        and other.words.get("TYPE", ["", ""])[1] in ("STANDARD", "COORDBRK")
        and (other.is_mirror or "GLAS" not in other.words)
        for other in in_front
    )


def _path_sign(surfaces: dict[int, _Surface], number: int) -> int:
    """-1 where the file's thicknesses are negative along the path: behind an odd number of
    mirrors (``zmx_unfold``); else 1."""
    mirrors = sum(
        surface.is_mirror and not surface.is_ignored
        for other, surface in surfaces.items()
        if other <= number
    )
    return -1 if mirrors % 2 else 1


def _marginal_ray(optic, place: int, zone: float, real_aiming: bool) -> tuple[float, float, float]:
    """The on-axis marginal ray behind the surface at ``place``: its height (mm), its slope
    dy/dz, and how far (mm) the next surface's vertex is from where that height is."""
    if zone == 0.0:
        heights, slopes = optic.paraxial.marginal_ray()
        distance_mm = float(optic.surfaces.surfaces[place].thickness)
        return _at(heights, place), _at(slopes, place), distance_mm

    tracer = optic.ray_tracer
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    try:
        if real_aiming:
            tracer.set_aiming("iterative")
        optic.trace_generic(0.0, 0.0, 0.0, zone, wavelength_um)
        rays = optic.surfaces
        next_vertex_z = float(np.ravel(rays.positions)[place + 1])
        slope = _at(rays.M, place) / _at(rays.N, place)
        return _at(rays.y, place), slope, next_vertex_z - _at(rays.z, place)
    except Exception as error:  # Optiland raises many kinds of error for a ray it cannot aim
        raise _CannotSolve("its ray could not be traced") from error
    finally:
        tracer.set_aiming("paraxial")  # as the import reads the system


def _at(values, place: int) -> float:
    """The one ray's value at a surface, of values by surface and ray."""
    return float(np.asarray(values, dtype=float).reshape(-1)[place])


# ------------------------------------------------------------------ the file's text


def _surfaces(text: str) -> dict[int, _Surface]:
    """The surfaces of the text, by their numbers."""
    surfaces: dict[int, _Surface] = {}
    current: _Surface | None = None
    for line_number, line in enumerate(text.split("\n")):
        words = line.split()
        if not words:
            continue
        if words[0] == "SURF" and len(words) == 2 and words[1].isdigit():
            current = surfaces.setdefault(int(words[1]), _Surface())
        elif not line[0].isspace():
            current = None
        elif current is not None:
            current.words.setdefault(words[0], words)
            if words[0] == "DISZ" and current.thickness_line is None:
                current.thickness_line = line_number
    return surfaces


def _height_and_zone(surface: _Surface) -> tuple[float, float]:
    """The height (mm) and pupil zone of a surface's ``MAZH`` line."""
    words = surface.words[HEIGHT_SOLVE]
    try:
        height_mm = float(words[1])
        zone = float(words[2]) if len(words) > 2 else 0.0
        thickness_mm = _thickness(surface)
    except (ValueError, IndexError) as error:
        raise _CannotSolve("its numbers cannot be read") from error
    if not all(math.isfinite(value) for value in (height_mm, zone, thickness_mm)):
        raise _CannotSolve("its numbers cannot be read")
    if THICKNESS_PICKUP in surface.words:
        raise _CannotSolve("the thickness is also picked up from another")
    return height_mm, zone


def _thickness(surface: _Surface) -> float:
    """The thickness in the file (mm). Raises ValueError or IndexError if there is none."""
    return float(surface.words["DISZ"][1]) if "DISZ" in surface.words else 0.0


def _curvature(surface: _Surface) -> float:
    """The curvature in the file (1/mm); 0 if there is none."""
    return float(surface.words.get("CURV", ["", "0"])[1])


def with_thickness(text: str, number: int, thickness_mm: float) -> str | None:
    """The text with the thickness after surface ``number`` set, and those that pick it up
    (``PZUP``); None if the file has no such surface or thickness. Used by
    ``zmx_configurations`` too (#524)."""
    try:
        return _with_thickness(text, number, thickness_mm)
    except (_CannotSolve, KeyError):
        return None


def _with_thickness(text: str, number: int, thickness_mm: float) -> str:
    """The text with the thickness after surface ``number`` set, and those that pick it up."""
    surfaces = _surfaces(text)
    lines = text.split("\n")
    waiting = {number: thickness_mm}
    done: set[int] = set()
    while waiting:
        source, value_mm = waiting.popitem()
        done.add(source)
        line_number = surfaces[source].thickness_line
        if line_number is None:
            raise _CannotSolve("the file gives the surface no thickness")
        line = lines[line_number]
        ending = "\r" if line.endswith("\r") else ""
        lines[line_number] = f"{line[: line.index('DISZ')]}DISZ {value_mm!r}{ending}"
        for follower, surface in surfaces.items():
            # PZUP source scale offset column (0: the thickness, not another column)
            pickup = surface.words.get(THICKNESS_PICKUP, [])[1:]
            if follower in done or pickup[:1] != [str(source)] or pickup[3:4] not in ([], ["0"]):
                continue
            scale = float(pickup[1]) if len(pickup) > 1 else 1.0
            offset_mm = float(pickup[2]) if len(pickup) > 2 else 0.0
            waiting[follower] = scale * value_mm + offset_mm
    return "\n".join(lines)


def _other_solves_notes(surfaces: dict[int, _Surface]) -> list[str]:
    """A note naming the solves that are not applied, if there are any."""
    found = []
    for number, surface in surfaces.items():
        if surface.is_ignored:
            continue
        for keyword, name in OTHER_THICKNESS_SOLVES.items():
            if keyword in surface.words:
                found.append(f"the thickness after surface {number} ({name})")
        curvature = surface.words.get("CURV", [])
        if len(curvature) > 2 and curvature[2] not in CURVATURES_WITHOUT_SOLVE:
            found.append(f"the curvature of surface {number}")
    if not found:
        return []
    return [
        "Zemax solves some values when it opens the file, which RayCrafter does not; the values "
        f"stored in the file were used: {', '.join(found)}."
    ]
