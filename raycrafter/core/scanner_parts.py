"""Catalogue scanners on the bench (#451): a galvo, a resonant scanner or a close-coupled pair.

A placed scanner is not a new kind of element. It is one scanning mirror (``PlacedMirror`` with
a ``MirrorScan``, #375), or two in a locked assembly named after the part, whose face is the
mirror measured from the vendor's CAD (``lenscatalog.scanners``: a polygon, or an ellipse for a
resonant mirror) and whose scan carries the part (``MirrorScan.part``), the mirror's ``role``
(fast or slow), its measured pivot depth and, as its largest angle, the part's own maximum
(``scanners.check_part_limit``). Tracing, fields and files are those of any scanning mirror.

**The outline in the bench mirror's axes.** The catalogue's axes ``(u, v)`` run along the
shaft (from the motor to the mirror) and across it, counter-clockwise seen from the front
(``u x v`` = the outward normal ``n``). A bench mirror's (``fold_mirrors.face_axes``) are
different: ``v`` runs along the tilt, towards the side the light travels along the face (the
component of its direction in the face), ``u`` across it, and ``u x v`` = -``n`` (the normal
points the way the unfolded light goes on). Where the light runs along the catalogue's ``v``
(``ScannerMirror.travel_sign`` s = +1) or against it (-1), a mirror's own ``v`` is ``s v_c``, and
its ``u`` is whichever way makes the pair a right-handed set with that normal: ``-s u_c``.
That is for a mirror with an even number of mirrors before it on the path. After an odd number
the whole path's axes are the mirror images of those in front (``fold_path``: "the axes after a
mirror are mirror images"), so the same face needs the other ``u``: ``+s u_c``. In all:

    (u, v) = (sign * u_c, s * v_c),  sign = -s if the mirrors before it are even in number, else s.

The second mirror of a pair also has an odd number of mirrors (the first one) before it more
than the first has, so its ``sign`` is the other. The pair's own second ``turn_deg`` is the
catalogue's (270 for every pair measured, the unit's handedness, in the axes after the first
fold) plus the unit's rotation, or minus the catalogue's if the mirrors before the pair are odd
in number: a part is one physical object, and a mirror in front of it turns it over.

This was checked, not trusted: ``tests/test_unit/test_scanner_parts.py`` puts the plates of
every pair in space (``fold_path``) and fits them to the CAD's by a rigid motion (the origins,
shafts and normals measured in the vendors' STEP files are copied into the test). With 0, 1 or 2
mirrors in front, and the unit turned to each rotation, they agree to about a millimetre (the CAD
is not at exactly 45 degrees); one plate with its u or v negated, or the second turn the other
way, misses by several. The ``travel_sign`` is itself measured: ``scripts/measure_scanners.py``.

**Rigid hardware.** A part stays physically right whatever is added, removed or moved in front
of it: the outlines and a pair's second ``turn_deg`` are derived, not free values. ``resync_parts``
recomputes them from the part, the unit's rotation (the first mirror's ``turn_deg``, which stays
the user's: to turn a unit, turn its first mirror) and the number of mirrors in front, wherever
the fields are made again (``scanners.sync_fields``), so after every edit, undo, file load and
part insert. Editing a pair's second ``turn_deg`` is refused (``fold_mirrors``). A single's turn
is free.

**The gap of a pair** is the distance along the beam between where its axis meets the two faces,
as for any two mirrors. The catalogue's ``pivot_spacing_mm`` is that between the two shafts,
which the pivots' depths shorten: each shaft is its depth behind its face, and the beam meets
the face at 45 degrees, so  gap = pivot_spacing - (depth_1 + depth_2) cos 45 degrees. (The
catalogue's ``face_spacing_mm`` is the straight distance between the two points on the faces
above the shafts, a little more: the beam of the CAD does not leave one face at 45 degrees to
reach the other at 45 degrees exactly.)

A pair's two roles are one fast and one slow (``set_scanner_role`` swaps them); a single's are
free, and two fast scanners are allowed, with a warning (``scanner_warnings``).

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from raycrafter.core import fold_mirrors, placement, scanners
from raycrafter.core.state import (
    SCAN_ROLES,
    AnyElement,
    MirrorScan,
    MirrorShape,
    OpticalState,
    PlacedMirror,
    ScannerPart,
)
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog.scanners import ScannerEntry, ScannerMirror

ROTATIONS_DEG = (0.0, 90.0, 180.0, 270.0)
ORDERS = ("fast then slow", "slow then fast")
INCIDENCE_DEG = 45.0  # at rest
DEFAULT_MAX_ANGLE_DEG = 5.0  # a new scanner scans this far, or its part's maximum if that is less
DEFAULT_ANGLE_COUNT = 3


def _check_choices(entry: ScannerEntry, rotation_deg: float, order: str, role: str | None) -> None:
    """ValueError unless the rotation, the order and the role are ones the part has."""
    if rotation_deg not in ROTATIONS_DEG:
        raise ValueError(f"A scanner is turned by 0, 90, 180 or 270 degrees, not {rotation_deg!r}")
    if order not in ORDERS:
        raise ValueError(f"A pair's order is one of {', '.join(ORDERS)}, not {order!r}")
    if role is not None and role not in SCAN_ROLES:
        raise ValueError(f"A scanner's role is fast or slow, not {role!r}")
    if entry.is_pair and role is not None:
        raise ValueError(f"The {entry.part_number} is a pair: choose its order, not a role")
    if not entry.is_pair and order != ORDERS[0]:
        raise ValueError(f"The {entry.part_number} is one mirror: choose its role, not an order")


def face_settings(mirror: ScannerMirror, mirrors_before: int) -> dict[str, object]:
    """The settings (for ``fold_mirrors.make_mirror``) that give a bench mirror the face of a
    catalogue mirror, with ``mirrors_before`` mirrors in front of it on the path (module
    docstring: the outline's axes)."""
    outline = mirror.outline
    if outline.kind == "ellipse":
        # An ellipse is its own mirror image, so its axes need no care.
        return {
            "shape": MirrorShape.ELLIPSE_FREE,
            "width_mm": outline.width_mm,
            "length_mm": outline.length_mm,
        }
    side = float(mirror.travel_sign)
    across = -side if mirrors_before % 2 == 0 else side
    vertices = tuple((across * u_cat, side * v_cat) for u_cat, v_cat in outline.vertices_mm)
    return {"shape": MirrorShape.POLYGON, "outline_mm": vertices}


def internal_gap_mm(entry: ScannerEntry) -> float:
    """The distance (mm) along the beam between a pair's two faces (module docstring)."""
    assert entry.pivot_spacing_mm is not None
    depths_mm = sum(mirror.pivot_depth_mm for mirror in entry.mirrors)
    return entry.pivot_spacing_mm - depths_mm * math.cos(math.radians(INCIDENCE_DEG))


def unit_turns_deg(entry: ScannerEntry, rotation_deg: float, mirrors_before: int) -> list[float]:
    """Each mirror's ``turn_deg`` when the unit is turned by ``rotation_deg`` about the light that
    arrives, with ``mirrors_before`` mirrors in front of it (module docstring)."""
    turns = [rotation_deg % 360.0]
    if entry.is_pair:
        sense = 1.0 if mirrors_before % 2 == 0 else -1.0
        turns.append((rotation_deg + sense * entry.mirrors[1].turn_deg) % 360.0)
    return turns


def make_scanner(
    entry: ScannerEntry,
    z: float,
    rotation_deg: float = 0.0,
    order: str = ORDERS[0],
    role: str | None = None,
    mirrors_before: int = 0,
) -> list[PlacedMirror]:
    """The mirrors of a catalogue scanner, not yet on the bench: one, or two in beam order.

    Parameters
    ----------
    entry : ScannerEntry
        The part (``lenscatalog.scanners.find_scanner``).
    z : float
        Where the axis meets the first mirror's face (mm); a pair's second is
        ``internal_gap_mm`` behind it.
    rotation_deg : float
        0, 90, 180 or 270: the unit turned about the light that arrives; the first mirror's
        ``turn_deg``.
    order : str
        For a pair, ``"fast then slow"`` (the catalogue's) or ``"slow then fast"``: this swaps
        the mirrors' roles, not the hardware.
    role : str, optional
        For a single mirror, ``"fast"`` or ``"slow"`` (default: the catalogue's).
    mirrors_before : int
        How many mirrors there are before it on the path (module docstring).

    Raises
    ------
    ValueError
        For a rotation, order or role the part does not have.
    """
    _check_choices(entry, rotation_deg, order, role)
    if entry.is_pair:
        roles = [mirror.default_role for mirror in entry.mirrors]
        if order == ORDERS[1]:
            roles.reverse()
    else:
        roles = [role or entry.mirrors[0].default_role]
    turns = unit_turns_deg(entry, rotation_deg, mirrors_before)
    placed = []
    for number, mirror in enumerate(entry.mirrors):
        scan = MirrorScan(
            max_angle_deg=min(DEFAULT_MAX_ANGLE_DEG, mirror.max_optical_angle_deg),
            angle_count=DEFAULT_ANGLE_COUNT,
            pivot_depth_mm=mirror.pivot_depth_mm,
            role=roles[number],
            part=ScannerPart(entry.maker, entry.part_number, number),
        )
        placed.append(
            fold_mirrors.make_mirror(
                z + (internal_gap_mm(entry) if number else 0.0),
                incidence_deg=INCIDENCE_DEG,
                turn_deg=turns[number],
                scan=scan,
                **face_settings(mirror, mirrors_before + number),
            )
        )
    return placed


def resync_parts(state: OpticalState) -> None:
    """Make each catalogue scanner's plates and pair turn what the part is for the mirrors now in
    front of it (module docstring: "Rigid hardware"). Run by ``scanners.sync_fields`` after any
    edit, undo, file load and part insert, and by ``set_mirror`` and ``moving.move_element``.

    A tagged mirror's ``outline_mm`` (or ellipse size) is derived from the part and the number of
    mirrors before it; a pair's second ``turn_deg`` from the first's (the unit's rotation) and the
    number of mirrors before the first. A value that is already right is left alone.
    """
    catalogue = scanner_catalogue.load_scanners()  # cached
    mirrors_before = 0
    first_of_pair: dict[tuple[str, int | None], tuple[PlacedMirror, int]] = {}
    for element in state.elements:
        if not isinstance(element, PlacedMirror):
            continue
        part = None if element.scan is None else element.scan.part
        if part is not None and part.part_number in catalogue:
            entry = catalogue[part.part_number]
            wanted = face_settings(entry.mirrors[part.mirror_index], mirrors_before)
            for name, value in wanted.items():
                if getattr(element, name) != value:
                    setattr(element, name, value)
            key = (part.part_number, element.assembly_id)
            if part.mirror_index == 0:
                first_of_pair[key] = (element, mirrors_before)
            elif key in first_of_pair:
                first, before_first = first_of_pair[key]
                turn = unit_turns_deg(entry, first.turn_deg, before_first)[1]
                if element.turn_deg != turn:
                    element.turn_deg = turn
        mirrors_before += 1


def mirrors_in_front(state: OpticalState, front_z: float) -> int:
    """How many mirrors the path meets before ``front_z`` (the count a new scanner there is
    made for)."""
    return sum(
        isinstance(element, PlacedMirror) and element.z < front_z - placement.Z_TOLERANCE_MM
        for element in state.elements
    )


def place_scanner(
    state: OpticalState,
    entry: ScannerEntry,
    rotation_deg: float = 0.0,
    order: str = ORDERS[0],
    role: str | None = None,
) -> list[int]:
    """Put a scanner just behind the last element (as ``placement.append_element`` does one
    element), and make the fields (``insert_scanner``). Returns the new elements' indices.

    Raises
    ------
    ValueError
        As ``make_scanner`` and ``insert_scanner``, or if there is no room: the gap to the image
        plane is locked.
    """
    trial: list[AnyElement] = list(make_scanner(entry, 0.0, rotation_deg, order, role))  # length
    wanted_z = (
        placement.INITIAL_LENS_Z
        if not state.elements
        else state.elements[-1].back_z + placement.LENS_GAP_MM
    )
    front_z = placement.free_front_z(state, trial, wanted_z, into_locked_gaps=False)
    if front_z is None:
        raise ValueError("There is no room for the scanner: the gap to the image plane is locked")
    return insert_scanner(state, entry, front_z, rotation_deg, order, role)


def insert_scanner(
    state: OpticalState,
    entry: ScannerEntry,
    z: float,
    rotation_deg: float = 0.0,
    order: str = ORDERS[0],
    role: str | None = None,
    max_image_z: float = np.inf,
) -> list[int]:
    """Put a scanner on the bench with its first mirror's face at ``z`` (mm), as
    ``placement.insert_elements`` does a run of elements, then make the fields
    (``scanners.sync_fields``). A pair becomes a locked assembly named after the part.

    Returns
    -------
    list of int
        The indices of the new mirrors.

    Raises
    ------
    ValueError
        As ``make_scanner``; if the design cannot have a scanner (a light guide, the scan mirror
        on the source plane: ``scanners.check_design_may_scan``); or as
        ``placement.insert_elements`` (overlap, a locked gap). Nothing is changed then.
    """
    new_mirrors: list[AnyElement] = list(
        make_scanner(entry, z, rotation_deg, order, role, mirrors_before=mirrors_in_front(state, z))
    )
    return placement.insert_elements(
        state, new_mirrors, max_image_z, assembly_name=entry.part_number if entry.is_pair else None
    )


def set_scanner_role(state: OpticalState, element_index: int, role: str) -> None:
    """Make a catalogue scanner's mirror fast or slow. The other mirror of its pair, if it is
    still in the pair's assembly, takes the other role: a pair is one fast and one slow.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is not a mirror of a catalogue scanner (a plain scanning mirror's role
        follows its place on the path: ``scanners.assign_roles``), or the role is not fast or slow.
    """
    if not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    mirror = state.elements[element_index]
    if not isinstance(mirror, PlacedMirror) or mirror.scan is None or mirror.scan.part is None:
        raise ValueError(
            f"{mirror.name} is not a mirror of a catalogue scanner: a plain scanning mirror is "
            "fast if it is the first scanner on the path, slow otherwise"
        )
    if role not in SCAN_ROLES:
        raise ValueError(f"A scanner's role is fast or slow, not {role!r}")
    other_role = SCAN_ROLES[1] if role == SCAN_ROLES[0] else SCAN_ROLES[0]
    mirror.scan = _with_role(mirror.scan, role)
    for partner in _partners(state, element_index):
        partner.scan = _with_role(partner.scan, other_role)


def _with_role(scan: MirrorScan | None, role: str) -> MirrorScan:
    """The scan with another role."""
    assert scan is not None
    return replace(scan, role=role)


def _partners(state: OpticalState, element_index: int) -> list[PlacedMirror]:
    """The other mirror of this mirror's catalogue pair, if both are in one assembly."""
    mirror = state.elements[element_index]
    assert isinstance(mirror, PlacedMirror) and mirror.scan is not None
    part = mirror.scan.part
    if part is None or mirror.assembly_id is None:
        return []
    return [
        element
        for element in state.elements
        if isinstance(element, PlacedMirror)
        and element is not mirror
        and element.assembly_id == mirror.assembly_id
        and element.scan is not None
        and element.scan.part is not None
        and element.scan.part.part_number == part.part_number
        and element.scan.part.maker == part.maker
    ]


def scanner_warnings(state: OpticalState) -> list[str]:
    """What is odd about the scanners on the bench (not wrong): more than one fast scanner, and
    a beam wider than a part is rated for (``beam_warnings``)."""
    warnings = beam_warnings(state)
    fast = [
        mirror
        for mirror in scanners.scanning_mirrors(state)
        if mirror.scan is not None and mirror.scan.role == SCAN_ROLES[0]
    ]
    if len(fast) >= 2:
        names = ", ".join(mirror.name for mirror in fast)
        warnings.append(
            f"{len(fast)} scanners are fast ({names}): a scan has one fast and one slow axis"
        )
    return warnings


def beam_warnings(state: OpticalState) -> list[str]:
    """A sentence for each catalogue scanner (the first mirror of a pair) that the beam is wider
    than the part's rated beam diameter.

    The beam's size at the mirror is not traced (this runs with the other status warnings): it
    is the diameter the fields describe, which is the beam at the mirror only while nothing with
    power (a lens or a curved mirror) is in front of it. Behind such an element nothing is
    said: the beam there is not known without a trace. Object points have no beam diameter.
    """
    if state.has_finite_object:
        return []
    diameters_mm = [getattr(light, "diameter_mm", 0.0) for light in state.fields]
    widest_mm = max(diameters_mm, default=0.0)
    first_power_z = min((element.z for element in state.focusing_elements), default=math.inf)
    catalogue = scanner_catalogue.load_scanners()
    warnings = []
    for mirror in scanners.scanning_mirrors(state):
        part = None if mirror.scan is None else mirror.scan.part
        if part is None or part.mirror_index != 0 or part.part_number not in catalogue:
            continue
        rated_mm = catalogue[part.part_number].max_beam_diameter_mm
        if rated_mm is not None and mirror.z < first_power_z and widest_mm > rated_mm:
            warnings.append(
                f"{part.part_number}: the beam is {widest_mm:g} mm across, "
                f"more than the {rated_mm:g} mm it is rated for"
            )
    return warnings


def entry_of(mirror: PlacedMirror) -> ScannerEntry | None:
    """The catalogue part a mirror is of, or None for a plain mirror."""
    if mirror.scan is None or mirror.scan.part is None:
        return None
    return scanner_catalogue.find_scanner(mirror.scan.part.part_number)
