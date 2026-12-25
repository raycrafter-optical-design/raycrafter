"""Scanning mirrors part way along the path in ZMX files, both ways (#387).

A RayCrafter scanning mirror (``PlacedMirror.scan``, #375) is a flat fold mirror that turns in
its own plane of incidence, about the line in its face across the tilt, ``pivot_depth_mm``
behind the face. Its scan positions are the design's fields (``scanners``). A Zemax file holds
it as Zemax files of the TWINKLE kind hold a galvo: the fold, with a second pair of coordinate
breaks round its mirror that turn it, and one configuration per scan position (``MNUM``), whose
``PRAM`` rows set that turn.

**What is written.** ``zmx_fold_export`` writes every flat mirror as a fold (a break, the
mirror, a break). ``write_scanners`` then puts each scanner's own breaks round its mirror::

    COORDBRK  the fold's tilt a, about x or y
    COORDBRK  no tilt, thickness p                 (only with a pivot behind the face)
    COORDBRK  the scanner's tilt g, about the same axis, thickness -p; comment SCANNER_MARKER
    MIRROR
    COORDBRK  no tilt, thickness p                 (only with a pivot)
    COORDBRK  -g about the same axis, thickness -p
    COORDBRK  the fold's tilt a, then the thickness to the next surface

The first pivot break moves to the pivot, the scanner's break turns the mirror there and comes
back along the turned axis to the turned face; after the mirror the same steps are undone. So
the mirror turns about the pivot, exactly (a rotation and the translation that goes with it,
``scanner_optiland``), and nothing behind the mirror moves. ``p`` is the pivot depth along the
break's z, which points behind the face before an even number of mirrors and in front of it
after an odd number (Zemax's z then points against the light): ``p = +depth`` or ``-depth``.

The turn. The scanner turns about the fold's own axis, so the mirror's tilt is ``a + g`` and
its angle of incidence ``|a + g|``. A positive optical angle (``scanners``) turns the light
towards the mirror's turn direction, which is a larger angle of incidence (half the optical
angle more), so ``g = sign(a) * angle / 2``.

The configurations are the scan points (``scanners.scan_points``: one per combination of the
scanners' angles the design traces), in that order; each sets ``g`` on the scanner's break and
``-g`` on the return break (written out, not picked up, as ``zmx_fold_export`` writes the
fold's second break). The configuration nearest to every scanner at rest is the active one,
and the surfaces are saved with its tilts. Rows are ``PRAM <surface> <configuration> <value>
0 <parameter> ...``, the order ``zmx_galvo`` reads from the TWINKLE files.

**What is read.** ``read_scanner`` (called by ``zmx_unfold`` for each fold) recognises a
scanner: the structure above, whose scanner break carries the marker, or a mirror turned by an
inner break pair anywhere but first in collimated light (there, unmarked, it stays a galvo
whose angles are beams: ``zmx_galvo``), or one with pivot breaks. It must turn about the fold's
own axis (a TWINKLE galvo turns about the other, out of its plane of incidence, which only the
first mirror in collimated light can be). The mirror is kept at rest; ``apply_scanners`` reads
the configurations back into each mirror's ``MirrorScan`` and the design's scan pattern, and
makes the fields (``scanners.sync_fields``). What a ``MirrorScan`` cannot hold (uneven angles, a
pattern that is not one of RayCrafter's, configurations that change anything else) is refused
with the reason.

It has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from raycrafter.core import scanners
from raycrafter.core.state import (
    BeamField,
    BeamProfile,
    MirrorScan,
    OpticalState,
    PlacedMirror,
    ScanPattern,
    is_fold_mirror,
)
from raycrafter.core.zmx_configurations import configuration_rows, read_configurations
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_fold_export import _coordinate_break, ascii_comment

# The comment of a scanner's break: the file was written by RayCrafter, and this is its
# scanning mirror (so a first mirror in collimated light is read back as one, not as beams).
SCANNER_MARKER = "RayCrafter scanner"
ZERO_TOLERANCE = 1e-9  # tilts, decentres and thicknesses this small count as zero
ANGLE_TOLERANCE_DEG = 1e-7  # a file's scan angle this near one of RayCrafter's is it
_TILT_PARAMETER = {"x": 3, "y": 4}  # a break's PARM of a tilt about x or y


# ------------------------------------------------------------------------------ the export


def galvo_tilt_deg(fold_tilt_deg: float, angle_deg: float) -> float:
    """The tilt (degrees) of a scanner's break for an optical scan angle: half the angle, with
    the sign of the fold's tilt, so that a positive angle makes the incidence larger (module
    docstring)."""
    return 0.5 * angle_deg * math.copysign(1.0, fold_tilt_deg) + 0.0


def write_scanners(lines: list[str], state: OpticalState) -> list[str]:
    """The file's lines with each scanning mirror's breaks put round its mirror, and the
    configurations of the scan after the last surface (module docstring).

    Parameters
    ----------
    lines : list of str
        The file as ``zmx_fold_export.insert_folds`` wrote it (every flat mirror a plain fold).
    state : OpticalState
        The bench.

    Returns
    -------
    list of str
        The same lines if there is no scanner.
    """
    mirrors = [
        element
        for element in state.elements
        if isinstance(element, PlacedMirror) and is_fold_mirror(element)
    ]
    if not any(mirror.scan is not None for mirror in mirrors):
        return lines
    points = scanners.scan_points(state)
    active = min(range(len(points)), key=lambda number: sum(a * a for a in points[number]))
    blocks = _blocks(lines)
    header, surfaces = blocks[0], blocks[1:]
    written: list[list[str]] = []
    folds_passed = 0
    mirrors_passed = 0
    fast = scanners.fast_number(state)
    # For each scanner in path order: its break's and return break's place in ``written``,
    # the PARM they set and the fold's tilt.
    operands: list[tuple[int, int, int, float]] = []
    for block in surfaces:
        is_mirror = any(line.split()[:2] == ["GLAS", "MIRROR"] for line in block)
        # A fold mirror is flat; a curved mirror (#380) has a curvature and no breaks of its own,
        # though the break that ends a fold may come right before it.
        is_fold = is_mirror and _is_flat(block)
        if not is_fold:
            written.append(block)
            mirrors_passed += is_mirror
            continue
        mirror = mirrors[folds_passed]
        folds_passed += 1
        if mirror.scan is None:
            written.append(block)
            mirrors_passed += 1
            continue
        axis, fold_tilt_deg = _break_tilt(written[-1])
        number = len(operands)
        tilt_deg = galvo_tilt_deg(fold_tilt_deg, points[active][number])
        pivot_mm = mirror.scan.pivot_depth_mm * (-1.0 if mirrors_passed % 2 == 1 else 1.0)
        pivot = pivot_mm != 0.0
        if pivot:
            written.append(_coordinate_break(axis, 0.0, pivot_mm))
        comment = f"{mirror.name}{' (fast axis)' if number == fast else ''}"
        written.append(_with_comment(_coordinate_break(axis, tilt_deg, -pivot_mm), comment))
        break_position = len(written) - 1
        written.append(block)
        if pivot:
            written.append(_coordinate_break(axis, 0.0, pivot_mm))
        written.append(_coordinate_break(axis, -tilt_deg + 0.0, -pivot_mm))
        operands.append((break_position, len(written) - 1, _TILT_PARAMETER[axis], fold_tilt_deg))
        mirrors_passed += 1
    numbered = [[f"SURF {number}", *block[1:]] for number, block in enumerate(written)]
    rows = [f"MNUM {len(points)} {active + 1}"]
    for number, (break_surface, return_surface, parameter, fold_tilt_deg) in enumerate(operands):
        for surface, sign in ((break_surface, 1.0), (return_surface, -1.0)):
            for configuration, point in enumerate(points, start=1):
                value = sign * galvo_tilt_deg(fold_tilt_deg, point[number]) + 0.0
                rows.append(
                    f"PRAM {surface:3d} {configuration:3d} {value:.12E} 0 {parameter} 0 1 1 "
                    '1.000000000000E+00 0.000000000000E+00 0 "" 0'
                )
    return header + [line for block in numbered for line in block] + rows


def _blocks(lines: list[str]) -> list[list[str]]:
    """The lines split before every ``SURF``: the header first, then one block per surface."""
    starts = [0] + [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    ends = starts[1:] + [len(lines)]
    return [lines[start:end] for start, end in zip(starts, ends, strict=True)]


def _is_flat(block: list[str]) -> bool:
    """True if a surface's curvature (``CURV``) is 0."""
    for line in block:
        words = line.split()
        if words[:1] == ["CURV"] and len(words) > 1:
            return float(words[1]) == 0.0
    return True


def _break_tilt(block: list[str]) -> tuple[str, float]:
    """The axis and tilt (degrees) of a fold's break as ``zmx_fold_export`` writes it."""
    values = {
        words[1]: float(words[2])
        for words in (line.split() for line in block)
        if words[:1] == ["PARM"] and len(words) > 2
    }
    return ("x", values["3"]) if values.get("3", 0.0) != 0.0 else ("y", values["4"])


def _with_comment(block: list[str], name: str) -> list[str]:
    """A scanner's break with the marker and the scanner's name (with "(fast axis)" for the
    design's fast scanner) as its comment. The importer looks only for the marker: it makes
    its own choice of the fast axis (``scanners.automatic_fast_number``)."""
    return [block[0], f"  COMM {SCANNER_MARKER} {ascii_comment(name)}", *block[1:]]


# ------------------------------------------------------------------------------ the import


@dataclass
class ZmxScanner:
    """A scanning mirror found inside a fold of a file (``read_scanner``).

    Attributes
    ----------
    break_surface_number, return_surface_number : int
        The file's numbers of the break that turns the mirror and the one that undoes it.
    axis : str
        "x" or "y", the axis of the fold's tilt and of the scanner's.
    fold_tilt_deg : float
        The fold's own tilt (degrees, signed), which gives the sign of the scan.
    tilt_deg : float
        The scanner break's tilt as saved (the active configuration's).
    pivot_depth_mm : float
        How far behind the face the mirror turns.
    fold_index : int
        Which fold (in ``UnfoldedZmx.folds``) holds the scanner.
    mirror_index, second_index : int
        The positions (among the file's surfaces) of the mirror and of the fold's second break.
    """

    break_surface_number: int
    return_surface_number: int
    axis: str
    fold_tilt_deg: float
    tilt_deg: float
    pivot_depth_mm: float
    fold_index: int
    mirror_index: int
    second_index: int

    def angle_deg(self, tilt_deg: float) -> float:
        """The optical scan angle of a tilt of the scanner's break (``galvo_tilt_deg``)."""
        return 2.0 * tilt_deg * math.copysign(1.0, self.fold_tilt_deg) + 0.0


def read_scanner(
    surfaces: list[Any], start: int, fold_tilts: tuple[float, float], walk: Any
) -> ZmxScanner | None:
    """The scanning mirror inside the fold that starts at ``surfaces[start]``, or None if it
    is not one (a plain fold, or a galvo first in collimated light: module docstring). A
    scanner found is also added to ``walk.scanners``.

    ``surfaces`` are ``zmx_unfold``'s, with their file thicknesses. ``fold_tilts`` are the
    fold's tilts about x and y. ``walk`` is ``zmx_unfold``'s walk through the file: its
    ``mirrors_passed``, ``folds`` (those before this one) and ``galvo_position_problem()``
    (None where ``zmx_galvo`` may take a galvo's angles as beams: the first mirror, in
    collimated light, nothing in front).

    Raises
    ------
    ZmxImportError
        For a scanner RayCrafter cannot hold, with the reason.
    """
    # A scanner needs its break, the mirror, the return break and the fold's second break,
    # and two pivot breaks more with a pivot; a shorter file is left to ``zmx_unfold``.
    inner = surfaces[start + 1]
    if inner.kind != "COORDBRK" or start + 5 >= len(surfaces):
        return None
    mirrors_passed = walk.mirrors_passed
    may_be_galvo_beams = walk.galvo_position_problem() is None
    marked = any(
        surface.kind == "COORDBRK" and SCANNER_MARKER in surface.comment
        for surface in surfaces[start + 1 : start + 6]
    )
    has_pivot = (
        _is_null(inner)
        and abs(inner.thickness_mm) > ZERO_TOLERANCE
        and surfaces[start + 2].kind == "COORDBRK"
        and start + 7 < len(surfaces)
    )
    if not (marked or has_pivot):
        if may_be_galvo_beams or _is_null(inner):
            return None  # a galvo for beams (zmx_galvo), or breaks that do nothing
    tilt_x, tilt_y = fold_tilts
    axis, fold_tilt_deg = ("x", tilt_x) if abs(tilt_x) > ZERO_TOLERANCE else ("y", tilt_y)
    index = start + 1
    pivot_mm = 0.0
    if has_pivot:
        pivot_mm = inner.thickness_mm
        index += 1
    turning = surfaces[index]
    _check_break(turning, axis, -pivot_mm, "turns the scanning mirror")
    tilt_deg = _tilts(turning)[_TILT_PARAMETER[axis] - 3]
    mirror_index = index + 1
    if not surfaces[mirror_index].is_mirror:
        raise ZmxImportError(
            f"Surface {turning.number} turns a mirror, but surface "
            f"{surfaces[mirror_index].number} after it is not one."
        )
    index = mirror_index + 1
    if has_pivot:
        back = surfaces[index]
        if not _is_null(back) or abs(back.thickness_mm - pivot_mm) > ZERO_TOLERANCE:
            raise ZmxImportError(
                f"The scanning mirror at surface {surfaces[mirror_index].number} turns about a "
                f"pivot {abs(pivot_mm):g} mm from its face, but surface {back.number} does not "
                "go back to the pivot (a coordinate break with no tilt and that thickness)."
            )
        index += 1
    returning = surfaces[index]
    _check_break(returning, axis, -pivot_mm, "undoes the scanning mirror's turn")
    if abs(_tilts(returning)[_TILT_PARAMETER[axis] - 3] + tilt_deg) > ZERO_TOLERANCE:
        raise ZmxImportError(
            f"Surface {returning.number} does not undo the turn of the scanning mirror at "
            f"surface {turning.number} ({tilt_deg:g} degrees)."
        )
    depth_mm = -pivot_mm if mirrors_passed % 2 == 1 else pivot_mm
    if depth_mm < -ZERO_TOLERANCE:
        raise ZmxImportError(
            f"The scanning mirror at surface {surfaces[mirror_index].number} turns about a "
            "line in front of its face; RayCrafter's scanners turn about one in or behind it."
        )
    scanner = ZmxScanner(
        break_surface_number=turning.number,
        return_surface_number=returning.number,
        axis=axis,
        fold_tilt_deg=fold_tilt_deg,
        tilt_deg=tilt_deg,
        pivot_depth_mm=max(depth_mm, 0.0),
        fold_index=len(walk.folds),
        mirror_index=mirror_index,
        second_index=index + 1,
    )
    walk.scanners.append(scanner)
    return scanner


def check_not_with_galvo(galvo: Any, found: list[ZmxScanner]) -> None:
    """Refuse a file with both a galvo taken as beams (``zmx_galvo``, the first mirror) and
    scanning mirrors part way along the path: RayCrafter imports either, not both."""
    if galvo is not None and found:
        raise ZmxImportError(
            f"The file has a scanning mirror first in collimated light (surface "
            f"{galvo.break_surface_number}) and others part way along the path; RayCrafter "
            "imports either, not both."
        )


def _parm(surface: Any, number: int) -> float:
    """A break's ``PARM number`` (0 if the file does not give it)."""
    for line in surface.lines[1:]:
        words = line.split()
        if len(words) > 2 and words[0] == "PARM" and words[1] == str(number):
            return float(words[2])
    return 0.0


def _tilts(surface: Any) -> tuple[float, float]:
    """A break's tilts about x and y (degrees)."""
    return _parm(surface, 3), _parm(surface, 4)


def _is_null(surface: Any) -> bool:
    """True for a coordinate break that decentres and tilts nothing."""
    return surface.kind == "COORDBRK" and all(
        abs(_parm(surface, number)) <= ZERO_TOLERANCE for number in range(1, 6)
    )


def _check_break(surface: Any, axis: str, thickness_mm: float, what: str) -> None:
    """Refuse a break of a scanner that is not as written (module docstring)."""
    number = surface.number
    if surface.kind != "COORDBRK":
        raise ZmxImportError(
            f"Surface {number} should be the coordinate break that {what}, but it is not one."
        )
    if surface.words("STOP") is not None:
        raise ZmxImportError(
            f"The stop is on a coordinate break (surface {number}); RayCrafter cannot use a "
            "mirror or a coordinate break as the aperture stop."
        )
    other_axis = "y" if axis == "x" else "x"
    if abs(_parm(surface, _TILT_PARAMETER[other_axis])) > ZERO_TOLERANCE:
        raise ZmxImportError(
            f"Surface {number} turns a mirror part way along the path about {other_axis}, out "
            "of its plane of incidence. RayCrafter's scanning mirrors part way along the path "
            f"turn about the fold's own axis ({axis}), in its plane of incidence; a mirror "
            "turned across that is imported only as the first mirror, in collimated light with "
            "nothing in front."
        )
    moved = [_parm(surface, 1), _parm(surface, 2), _parm(surface, 5)]
    if max(abs(value) for value in moved) > ZERO_TOLERANCE:
        raise ZmxImportError(
            f"Surface {number}, the coordinate break that {what}, decentres or turns about z; "
            "RayCrafter's scanning mirror only turns."
        )
    if abs(surface.thickness_mm - thickness_mm) > ZERO_TOLERANCE:
        raise ZmxImportError(
            f"Surface {number}, the coordinate break that {what}, has a thickness of "
            f"{surface.thickness_mm:g} mm, where {thickness_mm:g} mm was expected."
        )


def apply_scanners(
    state: OpticalState,
    text: str,
    found: list[ZmxScanner],
    mirrors: list[PlacedMirror],
    notes: list[str],
) -> None:
    """Make the mirrors of these folds scan as the file's configurations turn them, and make
    the design's fields the scan (module docstring).

    Parameters
    ----------
    state : OpticalState
        The imported bench, with its fields as the file's (the light at rest).
    text : str
        The whole file.
    found : list of ZmxScanner
        From ``zmx_unfold``, in path order.
    mirrors : list of PlacedMirror
        The bench's fold mirrors, one per fold of the file, in order.
    notes : list of str
        Notes for the user are appended here.

    Raises
    ------
    ZmxImportError
        If the configurations are not a scan RayCrafter can hold.
    """
    if not found:
        return
    angles_by_configuration, active = _scan_angles(text, found)
    points = {tuple(angles) for angles in angles_by_configuration}
    for number, scanner in enumerate(found):
        mirrors[scanner.fold_index].scan = _mirror_scan(
            sorted({point[number] for point in points}), scanner
        )
    try:
        scanners.check_design_may_scan(state)
    except ValueError as error:
        raise ZmxImportError(
            f"The file has a scanning mirror part way along the path: {error}."
        ) from None
    _set_pattern(state, points)
    try:
        scanners.check_field_count(state)
    except ValueError as error:
        raise ZmxImportError(str(error)) from None
    selected = state.selected_field
    scanners.sync_fields(state)
    _take_width_from_the_gaussian(state, notes)
    settings = []
    for number, scanner in enumerate(found):
        fast_axis = ", the fast axis" if number == scanners.fast_number(state) else ""
        scan = mirrors[scanner.fold_index].scan
        assert scan is not None
        settings.append(
            f"surface {scanner.break_surface_number}{fast_axis}: "
            f"+/-{scan.max_angle_deg:g} degrees (optical), {scan.angle_count} angles, pivot "
            f"{scan.pivot_depth_mm:g} mm behind the face"
        )
    active_point = tuple(angles_by_configuration[active])
    state.selected_field_index = next(
        (
            index
            for index, light in enumerate(state.fields)
            if light.scan_angles_deg == active_point
            and light.wavelength_nm == selected.wavelength_nm
        ),
        state.selected_field_index,
    )
    notes.append(
        f"The file's {len(angles_by_configuration)} configuration(s) turn {len(found)} "
        f"mirror(s); they became scanning mirrors ({'; '.join(settings)}), and the scan "
        "positions are the fields."
    )


def _take_width_from_the_gaussian(state: OpticalState, notes: list[str]) -> None:
    """Make Gaussian beams as wide as their 1/e^2 diameter, with a fill factor of 1.

    A file gives a Gaussian beam as its entrance pupil's diameter and a fill factor (the 1/e^2
    diameter over it). A scanned beam's width is its 1/e^2 diameter itself, and it has no fill
    factor (``scanners.launch_window``): RayCrafter writes it with a pupil 1.5 times as wide
    (``zmx_export.SCANNER_PUPIL_OVER_BEAM``), which must not come back as the beam's width.
    """
    fill_factor = state.gaussian_fill_factor
    if state.beam_profile != BeamProfile.GAUSSIAN or fill_factor == 1.0:
        return
    if scanners.launch_window(state, state.selected_field) is None:
        return  # the stop is the beam's edge, and the fill factor is over that
    state.fields = [
        replace(light, diameter_mm=round(light.diameter_mm * fill_factor, 9))
        if isinstance(light, BeamField)
        else light
        for light in state.fields
    ]
    state.gaussian_fill_factor = 1.0
    width = state.selected_field
    assert isinstance(width, BeamField)
    notes.append(
        f"A scanned Gaussian beam's width is its 1/e^2 diameter: {width.diameter_mm:g} mm, the "
        "file's entrance pupil times the fill factor, which is then 1."
    )


def _scan_angles(text: str, found: list[ZmxScanner]) -> tuple[list[list[float]], int]:
    """Each configuration's optical angle of every scanner, and the active configuration's
    index (from 0)."""
    count, rows = configuration_rows(text)
    active = read_configurations(text).active - 1
    saved = [scanner.tilt_deg for scanner in found]
    turned = [scanner for scanner in found if scanner.tilt_deg != 0.0]
    if count <= 1 and turned:
        scanner = turned[0]
        raise ZmxImportError(
            f"The mirror between the coordinate breaks at surfaces "
            f"{scanner.break_surface_number} and {scanner.return_surface_number} is tilted "
            f"{scanner.tilt_deg:g} degrees more than its fold, and the file has no "
            "configurations that turn it: a mirror tilted away from its fold this way is not "
            "supported (RayCrafter's fold mirrors are tilted by their fold alone, and its "
            "scanning mirrors scan about that tilt)."
        )
    tilts = [list(saved) for _ in range(max(count, 1))]
    returns: dict[tuple[int, int], float] = {}
    breaks = {scanner.break_surface_number: number for number, scanner in enumerate(found)}
    return_of = {scanner.return_surface_number: number for number, scanner in enumerate(found)}
    for operand, surface, configuration, value, parameter in rows:
        number = breaks.get(surface, return_of.get(surface))
        expected = None if number is None else _TILT_PARAMETER[found[number].axis]
        if operand != "PRAM" or parameter != expected or not 1 <= configuration <= count:
            raise ZmxImportError(
                f"The file's configurations change more than the scanning mirrors' turns "
                f"({operand} {surface}); RayCrafter holds a scan, not other configurations."
            )
        if not math.isfinite(value):
            raise ZmxImportError(f"A configuration's value ({operand} {surface}) is not a number.")
        if surface in breaks:
            tilts[configuration - 1][number] = value  # type: ignore[index]
        else:
            returns[(configuration - 1, number)] = value  # type: ignore[index]
    for (configuration, number), value in returns.items():
        if abs(value + tilts[configuration][number]) > ZERO_TOLERANCE:
            raise ZmxImportError(
                f"In configuration {configuration + 1} the break after the scanning mirror at "
                f"surface {found[number].break_surface_number} does not undo its turn."
            )
    angles = [
        [
            round(scanner.angle_deg(tilt), scanners.ANGLE_DECIMALS) + 0.0
            for scanner, tilt in zip(found, row, strict=True)
        ]
        for row in tilts
    ]
    return angles, active


def _mirror_scan(angles: list[float], scanner: ZmxScanner) -> MirrorScan:
    """The ``MirrorScan`` whose angles are these (sorted, distinct), or ZmxImportError."""
    largest = max(abs(angle) for angle in angles)
    scan = MirrorScan(
        max_angle_deg=largest, angle_count=len(angles), pivot_depth_mm=scanner.pivot_depth_mm
    )
    if len(angles) == 1:
        if angles[0] != 0.0:
            raise ZmxImportError(
                f"The scanning mirror at surface {scanner.break_surface_number} is turned "
                f"({angles[0]:g} degrees, optical) in every configuration; RayCrafter's scan "
                "goes from -max to +max about the fold at rest."
            )
        return replace(scan, max_angle_deg=0.0)
    expected = scanners.scan_angles(scan)
    lowest, highest = scanners.SCAN_ANGLE_RANGE_DEG
    fits = len(angles) <= scanners.MAX_ANGLE_COUNT and lowest <= largest <= highest
    if not fits or any(
        abs(angle - want) > ANGLE_TOLERANCE_DEG for angle, want in zip(angles, expected)
    ):
        listed = ", ".join(f"{angle:g}" for angle in angles)
        raise ZmxImportError(
            f"The scanning mirror at surface {scanner.break_surface_number} is turned to the "
            f"optical angles {listed} degrees. RayCrafter's scan has from 1 to "
            f"{scanners.MAX_ANGLE_COUNT} angles evenly spread from -max to +max (max up to "
            f"{highest:g} degrees)."
        )
    return scan


def _set_pattern(state: OpticalState, points: set[tuple[float, ...]]) -> None:
    """Choose the scan pattern whose scan points are the file's; ZmxImportError if none is."""
    wanted = {tuple(round(angle, 6) for angle in point) for point in points}
    # The design's own pattern first (the default): with few angles, patterns can coincide.
    for pattern in (state.scan_pattern, *ScanPattern):
        state.scan_pattern = pattern
        made = {tuple(round(angle, 6) for angle in point) for point in scanners.scan_points(state)}
        if made == wanted:
            return
    raise ZmxImportError(
        "The file's configurations combine the scanning mirrors' angles in a way RayCrafter's "
        "scan patterns do not (lines and corners, lines and outline, or a grid)."
    )
