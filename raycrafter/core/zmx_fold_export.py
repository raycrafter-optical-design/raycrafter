"""Write a design's mirrors into the text of a Zemax file: fold mirrors (#153) and curved
mirrors (#380).

``zmx_export`` builds and writes the system WITHOUT its flat fold mirrors (a fold mirror
changes no distance along the path, see ``fold_mirrors``) and corrects Optiland's text. This
module then puts the folds into that text, as the last step, from each mirror's path z and the
path z of the text's surfaces. It is the inverse of ``zmx_unfold``, whose docstring has the
conventions: what the file says is what that module reads, and the tests check it against
Optiland's own positions and rays.

A curved mirror (at normal incidence) stays in the system Optiland writes, as the surface the
incoming light sees (``optic_builder``: radius ``-radius_mm`` and the conic, in air): Optiland
writes it as an ordinary ``STANDARD`` surface. This module makes it Zemax's mirror, by giving
it the glass ``MIRROR`` (and the mirror's label as its comment), and folds back everything
behind it, as after a fold mirror. Zemax's concave mirror met by light along +z has a negative
radius, as Optiland's surface does, so the curvature is written as it is, or reversed after an
odd number of mirrors, as any other surface's.

A fold is written as Zemax writes it::

    COORDBRK  tilt a about x or y (PARM 3 or 4), thickness 0
    MIRROR    a flat standard surface with glass MIRROR and the mirror's outline, thickness 0
    COORDBRK  the same tilt a, then the thickness to the next surface

Where a mirror is, from its z:

* Between two surfaces, it splits the thickness of the surface in front of it.
* Behind the last surface, it splits the distance to the image. In front of a finite object
  nothing can be written (an object is the first surface of a file): ``ValueError``.
* In front of the first surface with the object at infinity, Zemax needs a surface before the
  first break, so a flat dummy surface in air is added at the start of the axis
  (``AXIS_START_Z``, where RayCrafter's beams start; with an infinite object its place changes
  no ray, and the start is where a user looks for it) or at the mirror, if that is nearer the
  object than the start.
* With a finite object, the mirror splits the object distance.

Elements never overlap, so a mirror is never inside a lens (refused if it were), but for the
diagonal of a beam splitter cube, which ``zmx_cube`` puts in its glass (#592). Mirrors and
surfaces at one z (a set aperture, another mirror) keep the order of the bench's elements.

A mirror in a medium (#201) needs nothing more: a coordinate break has no glass of its own but
stays in the glass of the surface in front of it, and the light goes back into it from a mirror.
A file that Zemax saved with a fold inside a prism (the lens vault's US11163141, folded) has no
glass on its breaks. So the glass of the surface in front of the fold, marked as a medium by
``zmx_export``, fills the gap up to the next surface, round every mirror in it. Only the
surfaces added in front of a mirror (the dummy, the stop at an off-axis parabola) must carry the
medium on (``medium_lines``).

After an odd number of mirrors Zemax's z points against the light: every thickness and the
curvature of standard and even-asphere surfaces are written reversed, the even-asphere
``PARM 1`` to ``8`` too; the conic constant and a paraxial surface's focal length stay as they
are. The tilt of a mirror is worked out for the axes the file's surfaces have there.

Nothing else in the text depends on surface numbers (Optiland writes no pickups, no
numbered operands and no lines after the last surface), except ``STOP``, which is inside its
surface's block. Only the ``SURF`` lines are renumbered.

A flat mirror at normal incidence (``incidence_deg`` 0, #421) is a single flat ``MIRROR``
surface with no breaks (the light goes straight back), carrying the thickness behind it, which
is reversed as after any mirror; ``turn_deg`` does not matter. One that is tilted (``tilt_deg``,
#588) stands between two breaks, the second of which undoes the first (``zmx_return_tilt``), so
that what is behind stays on the axis; it may be tilted in any direction.

Of a tilted fold only the directions up, down, towards and away (``turn_deg`` 0, 90, 180 and
270) can be written: the break tilts about x or y only. Anything else is refused with ``ValueError`` before
any file is written (``check_foldable``).

The outline: a rectangle is ``SQAP``, an ellipse (or a free one, #451) ``ELAP`` (its half-widths
x and y in the mirror's own axes: for a tilt about x, x runs across the tilt and y along it) and
a round one ``CLAP 0 r 0``. A polygon (a scanner's plate, #451) is written as the smallest
rectangle centred on the mirror that holds it (``SQAP``): Zemax takes a polygon only from a
user-defined aperture (``.uda``) file, which is not written (Rob, 261220); ``zmx_left_out``
says so. ``DIAM`` and ``MEMA`` hold a
semi-diameter that covers the face, as ``zmx_export.fix_semi_diameters`` does for lenses. The
label is the comment (``COMM``), in ASCII.

This module has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import dataclasses
import math
import unicodedata
from dataclasses import dataclass

from raycrafter.core.media import mirror_problem
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    MirrorShape,
    OpticalState,
    PlacedMirror,
    is_fold_mirror,
)
from raycrafter.core.stop import filled_stop
from raycrafter.core.zmx_cube import is_diagonal
from raycrafter.core.zmx_off_axis_mirror import (
    LABEL_AND_PART,
    WrittenStop,
    off_axis_blocks,
    stop_on_the_face,
)
from raycrafter.core.zmx_return_tilt import break_tilts_deg

DIRECTIONS_DEG = (0.0, 90.0, 180.0, 270.0)  # the turns that can be written
ANGLE_TOLERANCE_DEG = 1e-9
Z_TOLERANCE_MM = 1e-9
MIN_SOURCE_GAP_MM = 1e-6  # a source plane nearer to the first surface than this is on it
MIRROR_GLASS_LINE = "  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0"  # as Zemax writes it
BREAK_COMMENT_LINES = ["  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0", "  MIRR 2 0"]
SIGN_FLIPPED_TYPES = ("STANDARD", "EVENASPH", "PARAXIAL", "TOROIDAL")


def without_fold_mirrors(state: OpticalState) -> OpticalState:
    """The bench with its flat fold mirrors taken out: the system Optiland writes. Curved
    mirrors stay: they are surfaces with power."""
    elements: list[AnyElement] = [
        element for element in state.elements if not is_fold_mirror(element)
    ]
    return dataclasses.replace(state, elements=elements)


def check_foldable(state: OpticalState) -> None:
    """Raise ValueError unless the direction of every fold mirror (and off-axis parabola) can
    be written to a ZMX file, none stands between two media (``media.mirror_problem``: a bench
    never has one) and none is off centre on its face (``PlacedMirror.offset_mm``, not written
    yet)."""
    number = 0
    for index, element in enumerate(state.elements):
        if not isinstance(element, PlacedMirror):
            continue
        number += 1
        if (not element.is_curved and not element.is_normal_incidence) or element.is_off_axis:
            direction_deg(element, number)
        if element.offset_mm != 0.0:
            label = f' "{element.label}"' if element.label else ""
            raise ValueError(
                f"Mirror {number}{label} is off centre on its face ({element.offset_mm:g} mm). "
                "A ZMX file of an offset mirror cannot be written yet. In a Newtonian, set its "
                'input "offset" to off; a detached diagonal keeps its offset, so undo the '
                "Detach first, or remove the instrument and build it again with the offset off."
            )
        if problem := mirror_problem(state, index):
            label = f' "{element.label}"' if element.label else ""
            raise ValueError(f"Mirror {number}{label} stands between two media. {problem}.")


def direction_deg(mirror: PlacedMirror, number: int) -> float:
    """The mirror's turn as one of 0, 90, 180 and 270; ValueError naming the mirror otherwise.

    ``number`` counts the bench's mirrors from 1, for the message.
    """
    turn_deg = mirror.turn_deg % 360.0
    for direction in (*DIRECTIONS_DEG, 360.0):
        if abs(turn_deg - direction) <= ANGLE_TOLERANCE_DEG:
            return direction % 360.0
    label = f' "{mirror.label}"' if mirror.label else ""
    kind = "Off-axis parabola, mirror" if mirror.is_off_axis else "Fold mirror"
    raise ValueError(
        f"{kind} {number}{label} turns the light {mirror.turn_deg:g} degrees round the "
        "axis; only up, down, towards and away (a turn of 0, 90, 180 or 270 degrees) can be "
        "written to a ZMX file."
    )


# ------------------------------------------------------------------------------ the text


@dataclass
class _Surface:
    """A surface of the file as written (before folds): its lines and where it is."""

    lines: list[str]
    z_mm: float  # along the path; -inf for an object at infinity
    thickness_mm: float  # to the next surface along the path; inf for the object at infinity
    order: float  # the index of the bench element it belongs to, to settle ties in z


def insert_folds(lines: list[str], state: OpticalState) -> list[str]:
    """The file's lines with the bench's mirrors written into them: each fold mirror as a
    fold, each curved mirror's surface made a mirror, and the surfaces behind an odd number of
    mirrors turned back.

    Parameters
    ----------
    lines : list of str
        The file as ``zmx_export`` has corrected it, written from ``without_fold_mirrors(state)``
        (with or without the extra stop surface at the source plane).
    state : OpticalState
        The whole bench, with its mirrors.

    Returns
    -------
    list of str
        The same lines, if there are no mirrors.

    Raises
    ------
    ValueError
        For a direction that cannot be written, a mirror in front of a finite object or behind
        the image, in glass, or after a surface of a type that cannot be turned back.
    """
    all_mirrors = [
        (index, element)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror)
    ]
    if not all_mirrors:
        return lines
    check_foldable(state)
    mirrors = [(index, element) for index, element in all_mirrors if is_fold_mirror(element)]
    curved = {float(index): element for index, element in all_mirrors if element.is_curved}
    blocks = _blocks(lines)
    header, surface_blocks = blocks[0], blocks[1:]
    surfaces = _place_surfaces(surface_blocks, state)
    placements = _assign_gaps(surfaces, mirrors)
    if any(gap == 0 for gap in placements.values()) and math.isinf(surfaces[0].thickness_mm):
        surfaces, placements = _with_dummy_surface(surfaces, mirrors)

    # Numbered among all the bench's mirrors, for messages.
    mirror_numbers = {index: number for number, (index, _) in enumerate(all_mirrors, start=1)}
    written: list[list[str]] = []
    mirrors_passed = 0
    for position, surface in enumerate(surfaces):
        in_gap = [pair for pair in mirrors if placements[pair[0]] == position]
        block = surface.lines
        if mirrors_passed % 2 == 1:
            block = _turned_back(block)
        if surface.order in curved and curved[surface.order].is_off_axis:
            # An off-axis parabola (#376): breaks round the mirror, in the place of its surface.
            # Fold mirrors behind it, before the next surface (a scanner relay's second
            # scanner, #367), split the distance behind it, as they split a surface's.
            mirror = curved[surface.order]
            after_mm = surface.thickness_mm
            if in_gap:
                after_mm = _distance(in_gap[0][1].z - surface.z_mm, surface, in_gap[0][1])
            is_stop = any(line.split()[:1] == ["STOP"] for line in block)
            written_mirror = off_axis_blocks(
                mirror,
                mirrors_passed,
                after_mm,
                _written_stop(state, mirror) if is_stop else None,
                part_comment(mirror),
                MIRROR_GLASS_LINE,
                medium_lines(surfaces[position - 1].lines),
            )
            written[-1] = _with_thickness(
                written[-1], _thickness_of(written[-1]) + written_mirror.in_front_mm
            )
            written += written_mirror.blocks
            mirrors_passed += 1
            folds, mirrors_passed = _folds(in_gap, surface, mirror_numbers, mirrors_passed)
            written += folds
            continue
        if surface.order in curved:
            # A curved mirror: its surface as the light meets it, then the light goes back.
            block = _as_curved_mirror(block, curved[surface.order])
            mirrors_passed += 1
        if not in_gap:
            if mirrors_passed % 2 == 1 and surface.thickness_mm != 0.0:
                block = _with_thickness(block, -surface.thickness_mm)
            written.append(block)
            continue
        next_order = surfaces[position + 1].order if position + 1 < len(surfaces) else None
        in_a_cube = is_diagonal(state, in_gap[0][0])  # the one mirror inside glass (#592)
        if next_order == surface.order and not in_a_cube:  # the next face of the same lens
            raise ValueError(
                f"A fold mirror is inside the glass behind surface {position}; mirrors "
                "stand in front of a lens or behind it."
            )
        before_mm = _distance(in_gap[0][1].z - surface.z_mm, surface, in_gap[0][1])
        block = _with_thickness(block, _flipped(before_mm, mirrors_passed))
        written.append(block)
        folds, mirrors_passed = _folds(in_gap, surface, mirror_numbers, mirrors_passed)
        written += folds
    numbered = [[f"SURF {number}", *block[1:]] for number, block in enumerate(written)]
    return header + [line for block in numbered for line in block]


def _written_stop(state: OpticalState, mirror: PlacedMirror) -> WrittenStop:
    """How the file's stop is written on an off-axis parabola that carries it (#406): on its
    surface where the beams pivot in the parent's vertex plane, else a flat disc at P, of the
    radius the fields fill if they fill it (``zmx_off_axis_mirror``)."""
    filled = filled_stop(state)
    # The part of the disc the fields fill: Zemax fills the stop's semi-diameter (#557).
    radius_mm = mirror.half_width_mm if filled is None else filled.filled_radius_mm
    return WrittenStop(on_face=stop_on_the_face(state) is mirror, radius_mm=radius_mm)


def _folds(
    in_gap: list[tuple[int, PlacedMirror]],
    surface: _Surface,
    mirror_numbers: dict[int, int],
    mirrors_passed: int,
) -> tuple[list[list[str]], int]:
    """The breaks and mirror surfaces of the fold mirrors in the gap behind ``surface`` (each
    with the distance to the next fold, or to the next surface), and the number of mirrors
    passed behind them."""
    blocks: list[list[str]] = []
    for number_in_gap, (index, mirror) in enumerate(in_gap):
        if number_in_gap + 1 < len(in_gap):
            next_z_mm = in_gap[number_in_gap + 1][1].z
        else:
            next_z_mm = surface.z_mm + surface.thickness_mm
        after_mm = _distance(next_z_mm - mirror.z, surface, mirror)
        if mirror.is_tilted:
            tilts = break_tilts_deg(mirror, mirrors_passed)
            mirrors_passed += 1
            blocks += [
                break_block((*tilts, 0.0), 0.0),
                _mirror_block(mirror, "x"),
                break_block(
                    (-tilts[0], -tilts[1], 0.0),
                    _flipped(after_mm, mirrors_passed),
                    tilts_before_decentres=True,
                ),
            ]
            continue
        if mirror.is_normal_incidence:
            # No tilt: the mirror alone, as Zemax users write it, carrying the thickness.
            mirrors_passed += 1
            blocks.append(
                _with_thickness(_mirror_block(mirror, "x"), _flipped(after_mm, mirrors_passed))
            )
            continue
        axis, tilt_deg = _tilt(mirror, mirror_numbers[index], mirrors_passed)
        mirrors_passed += 1
        blocks += [
            _coordinate_break(axis, tilt_deg, 0.0),
            _mirror_block(mirror, axis),
            _coordinate_break(axis, tilt_deg, _flipped(after_mm, mirrors_passed)),
        ]
    return blocks, mirrors_passed


def _blocks(lines: list[str]) -> list[list[str]]:
    """The lines split before every ``SURF``: the header first, then one block per surface."""
    starts = [0] + [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    ends = starts[1:] + [len(lines)]
    return [lines[start:end] for start, end in zip(starts, ends)]


def _distance(distance_mm: float, surface: _Surface, mirror: PlacedMirror) -> float:
    """A distance along the path, which a rounding error may have made a little negative."""
    if distance_mm < -Z_TOLERANCE_MM:
        raise ValueError(
            f"The fold mirror at z = {mirror.z:g} mm is behind the surface at "
            f"z = {surface.z_mm + surface.thickness_mm:g} mm that it should be in front of; "
            "a ZMX file cannot hold it."
        )
    return max(distance_mm, 0.0)


def _flipped(distance_mm: float, mirrors_passed: int) -> float:
    """A distance as the file writes it: reversed after an odd number of mirrors."""
    value = -distance_mm if mirrors_passed % 2 == 1 else distance_mm
    return 0.0 if value == 0.0 else value


def _thickness_of(block: list[str]) -> float:
    for line in block:
        words = line.split()
        if words[:1] == ["DISZ"] and len(words) > 1:
            return math.inf if words[1].upper().lstrip("+-").startswith("INF") else float(words[1])
    return 0.0


def _place_surfaces(blocks: list[list[str]], state: OpticalState) -> list[_Surface]:
    """The file's surfaces with their z along the path and the element each belongs to.

    The object comes first and the image last. In between, each element's surfaces and an
    optional extra one: the stop or the marked surface at the source plane, in front of the
    first element or behind the surfaces in front of the source plane
    (``surfaces_before_source_plane``, #553), or the one Optiland adds for a bench with no
    surfaces.
    """
    plain = without_fold_mirrors(state)
    owners: list[float] = []
    for index, element in enumerate(state.elements):
        if not is_fold_mirror(element):
            owners += [float(index)] * element.surface_count
    middle = len(blocks) - 2
    leading = middle - len(owners)
    if leading not in (0, 1):
        raise ValueError("The file's surfaces do not match the bench's; no fold was written.")
    before = surfaces_before_source_plane(state) if leading and owners else 0
    first_z_mm = state.source_z if leading and owners and not before else plain.first_surface_z()
    if leading and not owners:
        first_z_mm = AXIS_START_Z
    # The extra surface sorts after the element in front of it, before the next one.
    extra = [owners[before - 1] + 0.5 if before else -1.0] * leading
    orders = [-2.0, *owners[:before], *extra, *owners[before:], math.inf]
    thicknesses = [_thickness_of(block) for block in blocks]
    z_values = [first_z_mm - thicknesses[0]]  # -inf for an object at infinity
    z_values.append(first_z_mm)
    for thickness_mm in thicknesses[1:-1]:
        z_values.append(z_values[-1] + thickness_mm)
    return [
        _Surface(block, z_mm, thickness_mm, order)
        for block, z_mm, thickness_mm, order in zip(blocks, z_values, thicknesses, orders)
    ]


def surfaces_before_source_plane(state: OpticalState) -> int:
    """How many of the written surfaces come before the extra surface at the source plane
    (``zmx_export.put_stop_at_source_plane``): none where the source plane is at or in front of
    the first surface; else those of the apertures and obstructions in front of it, which the
    beams start behind (``OpticalState.is_in_front_of_source``, #553). Fold mirrors have none
    in the system written."""
    plain = without_fold_mirrors(state)
    if state.source_z <= plain.first_surface_z() + MIN_SOURCE_GAP_MM:
        return 0
    return sum(
        element.surface_count for element in plain.elements if plain.is_in_front_of_source(element)
    )


def _assign_gaps(surfaces: list[_Surface], mirrors: list[tuple[int, PlacedMirror]]) -> dict:
    """For each mirror (by its element index), the surface it follows.

    It is the last surface in front of the mirror, by z, and by the bench's order at one z.
    """
    placements: dict[int, int] = {}
    for index, mirror in mirrors:
        following = -1
        for position, surface in enumerate(surfaces):
            if abs(surface.z_mm - mirror.z) <= Z_TOLERANCE_MM:
                in_front = surface.order < index
            else:
                in_front = surface.z_mm < mirror.z
            if in_front:
                following = position
        if following < 0:
            raise ValueError(
                f"The fold mirror at z = {mirror.z:g} mm is in front of the object, which a "
                "ZMX file cannot hold: the object is its first surface."
            )
        placements[index] = following
    return placements


def _with_dummy_surface(
    surfaces: list[_Surface], mirrors: list[tuple[int, PlacedMirror]]
) -> tuple[list[_Surface], dict]:
    """Add a flat surface after an object at infinity, in the object's medium, for mirrors in
    front of the first surface (Zemax needs a surface in front of a coordinate break)."""
    first = surfaces[1]
    dummy_z_mm = min([AXIS_START_Z, first.z_mm, *(mirror.z for _, mirror in mirrors)])
    gap_mm = first.z_mm - dummy_z_mm
    comment, glass = medium_lines(surfaces[0].lines)  # a source plane in a medium
    lines = ["SURF 1", *comment, "  TYPE STANDARD", "  CURV 0.0", "  MIRR 2 0"]
    lines += [f"  DISZ {_number(gap_mm)}", *glass]
    dummy = _Surface(lines, dummy_z_mm, gap_mm, -1.5)
    surfaces = [surfaces[0], dummy, *surfaces[1:]]
    return surfaces, _assign_gaps(surfaces, mirrors)


def medium_lines(block: list[str]) -> tuple[list[str], list[str]]:
    """The comment and glass lines that carry the medium behind a surface on behind another
    surface put into its gap; none if it is in air.

    The comment holds only the markers that say the glass is a medium and which
    (``zmx_export.mark_media``, ``mark_materials``), or the import takes it for a lens's glass.
    """
    # Not at the top: that module imports ``zmx_obstructions``, which imports this one.
    from raycrafter.core.zmx_import_surfaces import MATERIAL_MARKER, MEDIUM_MARKER

    glass = [line for line in block if line.split()[:1] == ["GLAS"]]
    comments = [line.strip()[len("COMM") :] for line in block if line.split()[:1] == ["COMM"]]
    markers = [
        part.strip()
        for comment in comments
        for part in comment.split(" - ")
        if MEDIUM_MARKER in part or MATERIAL_MARKER in part
    ]
    return ([f"  COMM {' - '.join(markers)}"] if glass and markers else []), glass


def _with_thickness(block: list[str], thickness_mm: float) -> list[str]:
    """The block with its ``DISZ`` as given (added after the last line if it has none)."""
    text = "INFINITY" if math.isinf(thickness_mm) else _number(thickness_mm)
    block = list(block)
    for position, line in enumerate(block):
        if line.split()[:1] == ["DISZ"]:
            block[position] = f"  DISZ {text}"
            return block
    # Keep a trailing empty line (the end of the file) last.
    insert_at = len(block) - 1 if block and block[-1] == "" else len(block)
    block.insert(insert_at, f"  DISZ {text}")
    return block


def _number(value: float) -> str:
    """A number as the file writes it: all its digits; 0 for any zero."""
    return "0" if value == 0.0 else repr(float(value))


def _turned_back(block: list[str]) -> list[str]:
    """The surface as the file writes it after an odd number of mirrors: its curvature and
    even-asphere coefficients (``PARM 1`` to ``8``) reversed. Thickness is done separately."""
    kind = next(
        (line.split()[1].upper() for line in block if line.split()[:1] == ["TYPE"]), "STANDARD"
    )
    if kind not in SIGN_FLIPPED_TYPES:
        raise ValueError(
            f"A surface of type {kind} is behind a fold mirror; a ZMX file of that cannot be "
            "written."
        )
    turned = []
    for line in block:
        words = line.split()
        if words[:1] == ["CURV"] and kind != "PARAXIAL" and len(words) > 1:
            line = _with_negated_word(line, 1)
        elif kind in ("EVENASPH", "TOROIDAL") and words[:1] == ["PARM"] and len(words) > 2:
            if words[1] in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
                line = _with_negated_word(line, 2)
        turned.append(line)
    return turned


def _with_negated_word(line: str, word_position: int) -> str:
    """The line with its word number ``word_position`` (from 0) as a negated number."""
    words = line.split()
    value = float(words[word_position])
    if value != 0.0:
        words[word_position] = repr(-value)
    return "  " + " ".join(words)


# ----------------------------------------------------------------------------- the fold


def _tilt(mirror: PlacedMirror, number: int, mirrors_passed: int) -> tuple[str, float]:
    """The axis (``x`` or ``y``) and angle (degrees) of the breaks that fold the path at this
    mirror: the inverse of ``zmx_fold_angles.incidence_and_turn``.

    The mirror's normal in the path's axes is ``n = sin(i) t - cos(i) z``. The file's axes
    differ from the path's by the sign of z after an odd number of mirrors, so the tilted z
    axis ``(0, -sin a, cos a)`` (about x) or ``(sin a, 0, cos a)`` (about y) is
    ``(n_x, n_y, -n_z)`` there, up to a sign.
    """
    turn = direction_deg(mirror, number)
    incidence = mirror.incidence_deg
    path_sign = -1.0 if mirrors_passed % 2 == 1 else 1.0  # file z = path z, or minus it
    if turn in (90.0, 270.0):
        direction = 1.0 if turn == 90.0 else -1.0  # the sign of n_y
        return "x", path_sign * direction * incidence
    direction = 1.0 if turn == 0.0 else -1.0  # the sign of n_x
    return "y", -path_sign * direction * incidence


def _coordinate_break(axis: str, tilt_deg: float, thickness_mm: float) -> list[str]:
    """The lines of a coordinate break that tilts about x, y or z, as Zemax writes one (about z
    only for a spider's turn, ``zmx_obstructions.turn_spiders``)."""
    tilts = {"x": (tilt_deg, 0.0, 0.0), "y": (0.0, tilt_deg, 0.0), "z": (0.0, 0.0, tilt_deg)}[axis]
    return break_block(tilts, thickness_mm)


def break_block(
    tilts_deg: tuple[float, float, float], thickness_mm: float, tilts_before_decentres: bool = False
) -> list[str]:
    """The lines of a coordinate break with these tilts about x, y and z. Zemax tilts about x, then y,
    then z; with its order flag (``PARM 6`` 1, ``tilts_before_decentres``) about z, then y, then x."""
    return [
        "SURF 0",
        "  TYPE COORDBRK",
        "  CURV 0.0 0 0.0 0.0 0",
        *BREAK_COMMENT_LINES,
        "  PARM 1 0",
        "  PARM 2 0",
        f"  PARM 3 {_number(tilts_deg[0])}",
        f"  PARM 4 {_number(tilts_deg[1])}",
        f"  PARM 5 {_number(tilts_deg[2])}",
        f"  PARM 6 {int(tilts_before_decentres)}",
        f"  DISZ {_number(thickness_mm)}",
        '  DIAM 0 0 0 0 1 ""',
        '  MEMA 0 0 0 0 1 ""',
    ]


def _as_curved_mirror(block: list[str], mirror: PlacedMirror) -> list[str]:
    """A curved mirror's surface as Optiland wrote it (curvature and conic as the light meets
    it, aperture, stop), made Zemax's mirror: the glass ``MIRROR`` after its thickness (and not
    the medium it is in, nor that medium's marks), and its label and part number as the comment
    (``part_comment``)."""
    block = [line for line in block if line.split()[:1] not in (["GLAS"], ["COMM"])]
    position = next(
        (number + 1 for number, line in enumerate(block) if line.split()[:1] == ["DISZ"]),
        len(block),
    )
    block = [*block[:position], MIRROR_GLASS_LINE, *block[position:]]
    comment = part_comment(mirror)
    if comment:
        block = [block[0], f"  COMM {comment}", *block[1:]]
    return block


def _mirror_block(mirror: PlacedMirror, axis: str) -> list[str]:
    """The lines of the mirror surface: flat, glass MIRROR, with its outline and label."""
    across, along = mirror.half_width_mm, mirror.half_length_mm
    x_half, y_half = (across, along) if axis == "x" else (along, across)
    if mirror.shape in (MirrorShape.RECTANGLE, MirrorShape.POLYGON):
        # A polygon's half-width and half-length are those of the rectangle that holds it.
        outline = f"  SQAP {_number(x_half)} {_number(y_half)} 0"
        radius = math.hypot(across, along)
    elif mirror.shape in (MirrorShape.ELLIPSE, MirrorShape.ELLIPSE_FREE):
        outline = f"  ELAP {_number(x_half)} {_number(y_half)} 0"
        radius = max(across, along)
    else:
        outline = f"  CLAP 0 {_number(across)} 0"
        radius = across
    comment = ascii_comment(mirror.label)
    return [
        "SURF 0",
        *([f"  COMM {comment}"] if comment else []),
        "  TYPE STANDARD",
        '  CURV 0.0 0 0 0 0 ""',
        *BREAK_COMMENT_LINES,
        "  DISZ 0",
        MIRROR_GLASS_LINE,
        f'  DIAM {_number(radius)} 1 0 0 1 ""',
        f'  MEMA {_number(radius)} 0 0 0 1 ""',
        outline,
    ]


def part_comment(mirror: PlacedMirror) -> str:
    """A curved mirror's comment: its label and, for a catalogue part, its part number
    ("collimator - MPD129-P01"), which ``zmx_import_catalogue.name_catalogue_mirror`` reads."""
    part_number = "" if mirror.oap_part is None else mirror.oap_part.part_number
    parts = (ascii_comment(mirror.label), ascii_comment(part_number))
    return LABEL_AND_PART.join(part for part in parts if part)


def ascii_comment(label: str) -> str:
    """A label as a Zemax comment: ASCII only (accents dropped, others left out), on one line."""
    plain = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
    return " ".join(plain.split())
