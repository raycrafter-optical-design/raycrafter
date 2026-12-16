"""Tilted flat plates written to a Zemax .zmx file (#425).

A plate tilted on the bench (``plate_tilt``) turns about its centre, and the elements behind it
stay on the axis. The file is first written with the plate untilted (``untilted_plates``), its
front face marked (``mark_plates``); ``write_plate_tilts`` then puts a coordinate break on
each side of it::

    COORDBRK  the plate's tilt, thickness 0
    front     thickness t (the plate's glass)
    back      thickness 0
    COORDBRK  decentred back onto the axis, then tilted back; the thickness to the next surface

Zemax turns the plate about the front vertex, which goes where the bench's front face crosses
the axis, so the two faces lie in the bench's planes. The second break's decentre takes the axis
from the tilted back vertex back to the bench's axis, so everything behind is where the bench
has it: the file is the hardware, as the bench is. The importer reads that pattern back
(``zmx_plate.read_break_plate``).

The angles: the bench turns a plate by ``tilt_x_deg`` about x and then ``tilt_y_deg`` about
y (``plate_tilt.rotation_xy``, Ry Rx). Zemax's break, with its order flag (``PARM 6``) not 0,
tilts about z, then the new y, then the new x: the same Ry Rx. The break behind, with the flag 0,
decentres and then tilts about x and the new y, by minus each angle: the inverse. Behind an odd
number of fold mirrors the file's z runs against the light (``zmx_fold_export``), which turns
each tilt the other way and the thicknesses too.

This module has no Qt code.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from raycrafter.core.plate_tilt import rotation_xy
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror

MARKER = "RCPLATE"  # a line in a plate's front face's block until its breaks are written


def tilted_plates(state: OpticalState) -> list[PlacedLens]:
    """The bench's tilted plates, in bench order."""
    return [
        element
        for element in state.elements
        if isinstance(element, PlacedLens) and element.is_tilted
    ]


def untilted_plates(state: OpticalState) -> OpticalState:
    """A copy of the bench with every plate untilted, as the file is first written."""
    if not tilted_plates(state):
        return state
    untilted = copy.deepcopy(state)
    for plate in tilted_plates(untilted):
        plate.tilt_x_deg = plate.tilt_y_deg = 0.0
    return untilted


def mark_plates(lines: list[str], state: OpticalState) -> list[str]:
    """Mark the front face of each tilted plate with a ``MARKER`` line, numbered in bench order.

    ``lines`` is the file as Optiland wrote it from ``state`` (without fold mirrors, the
    plates untilted), so its surface numbers are those of the system ``optic_builder`` builds.
    """
    plates = tilted_plates(state)
    if not plates:
        return lines
    wanted: dict[int, int] = {}
    surface = 0
    for element in state.elements:
        if not element.surface_count:
            continue
        if any(element is plate for plate in plates):
            wanted[surface + 1] = len(wanted)
        surface += element.surface_count
    marked = []
    for line in lines:
        marked.append(line)
        words = line.split()
        if words[:1] == ["SURF"] and len(words) == 2 and int(words[1]) in wanted:
            marked.append(f"  {MARKER} {wanted[int(words[1])]}")
    return marked


def write_plate_tilts(lines: list[str], state: OpticalState) -> list[str]:
    """Put the breaks round each marked plate (module docstring) and renumber the surfaces.

    Parameters
    ----------
    lines : list of str
        The file with its folds written (``zmx_fold_export.insert_folds``), the plates marked.
    state : OpticalState
        The whole bench, with its mirrors and tilted plates.
    """
    plates = tilted_plates(state)
    if not plates:
        return lines
    blocks = _surface_blocks(lines)
    header, surfaces = blocks[0], blocks[1:]
    written: list[list[str]] = []
    position = 0
    while position < len(surfaces):
        block = surfaces[position]
        number = _marker(block)
        if number is None:
            written.append(block)
            position += 1
            continue
        plate = plates[number]
        sign = -1.0 if _mirrors_in_front(state, plate) % 2 == 1 else 1.0
        front = [line for line in block if line.split()[:1] != [MARKER]]
        back = surfaces[position + 1]
        written[-1], *plate_blocks = _tilted(written[-1], front, back, plate, sign)
        written += plate_blocks
        position += 2
    numbered = [[f"SURF {number}", *block[1:]] for number, block in enumerate(written)]
    return header + [line for block in numbered for line in block]


def recentring_decentre_mm(
    rotation: np.ndarray, thickness_along_z_mm: float
) -> tuple[float, float, float]:
    """The decentre (x, y; mm) of a break, decentring before it tilts back, that takes the axis
    from a plate's tilted back vertex to the axis in front of the plate; and how far along z
    (mm) that leaves it from the front vertex.

    ``rotation`` is the plate's turn in the file's frame, and ``thickness_along_z_mm`` its
    thickness as the file writes it (negative behind an odd number of mirrors). The decentre is
    along the tilted x and y, so it also moves the axis along z.
    """
    back_vertex = rotation[:, 2] * thickness_along_z_mm
    decentre = np.linalg.solve(rotation[:2, :2], -back_vertex[:2])
    along_z_mm = float(back_vertex[2] + rotation[2, :2] @ decentre)
    return float(decentre[0]), float(decentre[1]), along_z_mm


def _tilted(
    previous: list[str], front: list[str], back: list[str], plate: PlacedLens, sign: float
) -> list[list[str]]:
    """The surface in front of the plate, the break, the two faces and the break behind."""
    thickness_mm = plate.back_z - plate.z
    angle_x_deg, angle_y_deg = sign * plate.tilt_x_deg, sign * plate.tilt_y_deg
    rotation = rotation_xy(angle_x_deg, angle_y_deg)
    # The bench's plate turns about its centre: its front face crosses the axis this far from
    # its untilted front vertex (towards the light), where Zemax's front vertex goes.
    front_offset_mm = thickness_mm / 2.0 * (1.0 - 1.0 / float(rotation[2, 2]))
    previous = _with_distance(previous, lambda distance: distance + sign * front_offset_mm)
    gap_mm = sign * _distance(back)  # from the untilted back vertex to the next surface
    decentre_x, decentre_y, along_z_mm = recentring_decentre_mm(rotation, sign * thickness_mm)
    behind_mm = sign * (thickness_mm + gap_mm - front_offset_mm) - along_z_mm
    both = angle_x_deg != 0.0 and angle_y_deg != 0.0
    return [
        previous,
        _break(0.0, 0.0, angle_x_deg, angle_y_deg, order=1 if both else 0, distance_mm=0.0),
        front,
        _with_distance(back, lambda distance: 0.0),
        _break(decentre_x, decentre_y, -angle_x_deg, -angle_y_deg, order=0, distance_mm=behind_mm),
    ]


def _break(
    decentre_x: float,
    decentre_y: float,
    tilt_x_deg: float,
    tilt_y_deg: float,
    order: int,
    distance_mm: float,
) -> list[str]:
    """A coordinate break's block (its number is set when the surfaces are renumbered)."""
    return [
        "SURF 0",
        "  TYPE COORDBRK",
        "  CURV 0.0",
        f"  PARM 1 {decentre_x!r}",
        f"  PARM 2 {decentre_y!r}",
        f"  PARM 3 {tilt_x_deg!r}",
        f"  PARM 4 {tilt_y_deg!r}",
        "  PARM 5 0",
        f"  PARM 6 {order}",
        f"  DISZ {distance_mm!r}",
    ]


def _distance(block: list[str]) -> float:
    """A surface's thickness (DISZ), 0 if it has none."""
    for line in block:
        words = line.split()
        if words[:1] == ["DISZ"] and len(words) > 1:
            return math.inf if words[1].upper() == "INFINITY" else float(words[1])
    return 0.0


def _with_distance(block: list[str], change) -> list[str]:
    """The block with its thickness changed by ``change`` (an infinite one is kept)."""
    distance = _distance(block)
    if math.isinf(distance):
        return block
    lines = [line for line in block if line.split()[:1] != ["DISZ"]]
    return [*lines, f"  DISZ {change(distance)!r}"]


def _marker(block: list[str]) -> int | None:
    for line in block:
        words = line.split()
        if words[:1] == [MARKER]:
            return int(words[1])
    return None


def _mirrors_in_front(state: OpticalState, plate: PlacedLens) -> int:
    """How many mirrors the light meets before the plate (each turns the file's z back)."""
    count = 0
    for element in state.elements:
        if element is plate:
            return count
        if isinstance(element, PlacedMirror):
            count += 1
    return count


def _surface_blocks(lines: list[str]) -> list[list[str]]:
    """The header and then each surface's lines (from its SURF line)."""
    blocks: list[list[str]] = [[]]
    for line in lines:
        if line.startswith("SURF "):
            blocks.append([])
        blocks[-1].append(line)
    return blocks
