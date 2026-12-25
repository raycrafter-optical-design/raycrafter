"""Unfold the text of a Zemax file with fold mirrors, before Optiland reads it (#152).

Why the text, not the Optiland system. RayCrafter traces a folded design as a straight path
(``fold_path``): a fold mirror is a tilted flat surface, never a reflection. Optiland
would read a Zemax fold as two coordinate breaks and a reflecting surface, absorbing the breaks
into its own surface positions. That gives the wrong surface count (so the comments, square
apertures and semi-diameters read from the text no longer line up with the surfaces), and its
paraxial and ideal-lens results after a mirror are wrong (see the plan in #60). So this module
takes the file's text and returns text Optiland can read as a straight system, plus a list of
the folds it took out, in order. Optiland then never sees a COORDBRK or a MIRROR, and its
surfaces are the text's surfaces.

A fold is, in the file, a coordinate break, a mirror and a second coordinate break::

    COORDBRK  tilt a about x (PARM 3) or about y (PARM 4), no decentre, thickness 0
    MIRROR    a flat standard surface with glass MIRROR, thickness 0
    COORDBRK  the same tilt a, then the thickness to the next surface

A mirror may stand in a medium (#201): a break has no glass of its own but stays in that of the
surface in front of it, and the light goes back into it from the mirror, so the glass of the
surface kept in front of the fold fills the gap up to the next one. Whether that glass is a
medium or a lens (a prism with a mirror inside) is known only once the surfaces are grouped into
lenses: ``zmx_folds.refuse_folds_in_glass``.

A curved mirror (#380), one mirror surface with a curvature and no breaks, stays in the text as
the surface the light meets, in the glass in front of it; behind it the path is unfolded as after
a fold (``zmx_curved_mirror``, ``UnfoldedZmx.curved_mirrors``). An off-axis parabola (#376), a
parabolic mirror decentred by breaks or its own SCBD, then a break, is read by
``zmx_off_axis_mirror`` and kept as a flat surface where the path meets it.

Zero-tilt, zero-decentre, zero-thickness breaks between them are dropped (Zemax files made by
the "element tilt" tool have them). Any other zero-tilt break has its thickness added to the
surface before it. A spider between a break that turns about z and one that turns back, as
RayCrafter writes vanes off Zemax's arms (#418), is kept with its turn
(``zmx_obstructions.read_turned_spider``, ``UnfoldedZmx.spider_turns_deg``), its breaks dropped. A flat
glass plate between a tilted break and one tilting back is a tilted plate, kept untilted
(``zmx_plate.read_break_plate``, #151). Anything else with a coordinate break or a mirror is
refused with ``ZmxImportError``, naming the file's surface number.

A scanning mirror (galvo) in collimated light is a fold whose mirror is tilted again by a second
pair of breaks inside it (#168)::

    COORDBRK  the fold's tilt
    COORDBRK  the galvo's tilt t, about x or y, thickness 0
    MIRROR
    COORDBRK  -t about the same axis (Zemax's "element tilt" return), thickness 0
    COORDBRK  the fold's tilt again

The mirror is kept at rest (the fold alone) and the galvo is recorded (``ZmxGalvo``); its
angles become fields (``zmx_galvo``). Only one galvo is accepted, as the first thing the light
meets from an object at infinity. A mirror turned by breaks of its own anywhere else, or marked
as RayCrafter's, is a scanning mirror part way along the path (``zmx_scanner``, #387). A pair
of untilted breaks in that place (a galvo saved at 0 degrees) is recorded too, without being
required: the file's configurations say whether it turns (``zmx_galvo``).

What the file means (checked against Optiland's own surface positions, which follow Zemax; see
``tests/test_unit/test_zmx_unfold.py``):

* A break tilts the local axes by turning the local z axis to ``R z`` (``R`` the right-handed
  rotation by the tilt about the local x or y axis). The mirror's normal is along that axis.
* A mirror does not turn Zemax's local axes, but the second break (the same tilt again) turns
  them by twice the tilt in total, and Zemax's local z then points against the light. So after
  an odd number of mirrors the thicknesses and curvatures in the file are reversed, and the
  next tilt acts in axes whose z points back. RayCrafter's path axes after a mirror are the
  mirror images of those in front (``fold_path``): x and y are Zemax's, z points along the
  light. A tilt vector ``(vx, vy, vz)`` in Zemax's axes is ``(vx, vy, -vz)`` in the path axes
  after an odd number of mirrors, and ``(vx, vy, vz)`` after an even number.
* The mirror's normal in the path axes is that vector, sign chosen so that its z is negative:
  ``n = sin(i) t - cos(i) z`` with ``t = (cos turn, sin turn)``. That gives the angle of
  incidence ``i`` and the ``turn`` of ``PlacedMirror``. For a tilt of +a about x: after an even
  number of mirrors ``i = a``, ``turn = 90``; after an odd number, ``turn = 270``. About y:
  ``turn = 180`` (even) or ``0`` (odd). A negative tilt turns the other way.

After an odd number of mirrors, thickness and curvature are turned back (CURV of standard and
even-asphere surfaces, thickness of all; the conic constant stays; even-asphere coefficients
change sign; a paraxial surface's focal length stays as written). A thickness that would put
the next surface behind this one (positive after an odd number of mirrors, negative after an
even number) is refused, except exact zero, and except where a flat dummy surface in air is the
one out of order: it is left out (``zmx_out_of_order``, #151).

The mirror's outline is read from its aperture (``SQAP``, ``ELAP``, ``CLAP``/``FLAP``, ``DIAM``,
in that order of preference); see ``_outline``. A mirror with nothing usable gets its size from
the file's own rays in ``zmx_import``.

Ignored surfaces are taken out here too (#182). A surface set to "Ignore This Surface" in
Zemax is not part of the system, nor is its thickness, but Optiland traces it. The flag is
the sixth number of the surface's ``HIDE`` line (confirmed in OpticStudio 2024).

This module has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from raycrafter.core.state import MirrorShape
from raycrafter.core.zmx_curved_mirror import (
    ZmxCurvedMirror,
    check_curved_mirror,
    check_flat_mirror,
    is_flat_mirror,
)
from raycrafter.core.zmx_errors import ZmxImportError, number_from_file
from raycrafter.core.zmx_fold_angles import incidence_and_turn
from raycrafter.core.zmx_fold_outline import read_outline
from raycrafter.core.zmx_obstructions import read_turned_spider
from raycrafter.core.zmx_off_axis_mirror import (
    is_off_axis_group,
    kept_lines,
    read_off_axis_mirror,
)
from raycrafter.core.zmx_out_of_order import is_dummy_in_air, left_out_note
from raycrafter.core.zmx_plate import (
    ZmxTiltedPlate,
    has_tilt,
    read_break_plate,
    read_tilted_plate,
    take_off_tilt_lines,
)
from raycrafter.core.zmx_return_tilt import TiltedNormal, read_tilted_mirror, tilt_and_turn
from raycrafter.core.zmx_scanner import ZmxScanner, check_not_with_galvo, read_scanner

ZERO_TOLERANCE = 1e-9  # tilts, decentres and thicknesses this small count as zero

_HAS_FOLD_ELEMENT = re.compile(
    r"^\s*(TYPE\s+COORDBRK|GLAS\s+MIRROR)\b", re.MULTILINE | re.IGNORECASE
)
_HAS_SURFACE_TILT_LINE = re.compile(r"^\s*SCBD\b", re.MULTILINE)
_IS_IGNORED = re.compile(r"^\s*HIDE(\s+\S+){5}\s+1\b", re.MULTILINE)
_SURFACE_LINE = re.compile(r"^SURF\s+(\d+)")


@dataclass
class ZmxFold:
    """One fold mirror taken out of a file.

    Attributes
    ----------
    file_surface_number : int
        The file's number of the break that starts the fold.
    mirror_surface_number : int
        The file's number of the mirror surface.
    incidence_deg, turn_deg, tilt_deg : float
        As for ``PlacedMirror``, worked out from the tilt and the folds in front of it.
    shape : MirrorShape or None
        The outline read from the file, or None if the file gives no usable size; then
        ``diameter_mm`` etc. are not set and the caller sizes the mirror from the rays.
    diameter_mm, width_mm, length_mm : float
        As for ``PlacedMirror`` (only those that go with ``shape`` are set).
    label : str
        The mirror's comment, or "".
    previous_surface : int
        The unfolded number of the surface the mirror follows (0 is the object).
    next_surface : int
        The unfolded number of the surface the mirror precedes.
    distance_to_next_mm : float
        How far along the path the mirror is in front of that surface.
    glass_in_front : str
        The glass (as the file names it) the mirror is in, "" for air.
    drawn_only : bool
        True if the outline is only the file's semi-diameter (``DIAM``), at which Zemax does
        not block rays (it is usually automatic); the caller makes the mirror at least as
        large as the file's rays need.
    notes : list of str
        What was simplified about this mirror, for the user.
    """

    file_surface_number: int
    mirror_surface_number: int
    incidence_deg: float
    turn_deg: float
    shape: MirrorShape | None
    tilt_deg: float = 0.0
    diameter_mm: float = 25.4
    width_mm: float = 25.4
    length_mm: float = 36.0
    label: str = ""
    previous_surface: int = 0
    next_surface: int = 0
    distance_to_next_mm: float = 0.0
    glass_in_front: str = ""
    drawn_only: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def description(self) -> str:
        """For messages, e.g. 'The fold mirror at surface 18 ("flip")'."""
        label = f' ("{self.label}")' if self.label else ""
        return f"The fold mirror at surface {self.mirror_surface_number}{label}"


@dataclass
class ZmxGalvo:
    """A scanning mirror (galvo) found inside a fold: the tilt of its mirror (#168).

    Attributes
    ----------
    break_surface_number : int
        The file's number of the break that tilts the mirror (the one a multi-configuration
        file varies).
    return_surface_number : int
        The file's number of the break after the mirror that undoes the tilt.
    axis : str
        "x" or "y": the axis of that break's tilt (Zemax's PARM 3 or 4); "" for a pair of
        untilted breaks, whose axis only the file's configurations can give.
    tilt_deg : float
        Its tilt as saved in the file (the active configuration).
    return_picks_up : tuple of int
        The PARM numbers (3, 4) that the return break picks up from the galvo's break times -1
        (Zemax's "element tilt" return), so they follow it in every configuration.
    fold_tilt_x_deg, fold_tilt_y_deg : float
        The tilt of the fold's own breaks, round which the galvo turns the mirror.
    fold_index : int
        Which fold (in ``UnfoldedZmx.folds``) holds the galvo.
    """

    break_surface_number: int
    return_surface_number: int
    axis: str
    tilt_deg: float
    fold_tilt_x_deg: float
    fold_tilt_y_deg: float
    fold_index: int
    return_picks_up: tuple[int, ...] = ()


@dataclass
class UnfoldedZmx:
    """A Zemax file's text with the folds taken out.

    Attributes
    ----------
    text : str
        The straight file: no COORDBRK, no MIRROR, no ignored surface, surfaces numbered
        from 0 again.
    folds : list of ZmxFold
        The folds, in order along the path.
    file_surface_numbers : list of int
        For each surface of ``text`` (by its number there), the surface's number in the file.
    ignored_surface_numbers : list of int
        The file's numbers of the surfaces left out because Zemax ignores them.
    galvo : ZmxGalvo or None
        The scanning mirror, if the file has one.
    plates : list of ZmxTiltedPlate
        The flat plates the file tilts (by SCBD, #206, or coordinate breaks), unfolded straight
        here; the caller tilts them on the bench (``zmx_plate.tilt_imported_plates``, #425).
    curved_mirrors : list of ZmxCurvedMirror
        The curved mirrors (#380), each a surface of ``text``, with the glass it is in (#201).
    out_of_order_notes : list of str
        A note on each flat dummy surface left out as it is out of order along the path
        (``zmx_out_of_order``).
    scanners : list of ZmxScanner
        The scanning mirrors part way along the path (#387, ``zmx_scanner``), in path order.
    spider_turns_deg : dict of int to float
        The turn about z (degrees) of each spider whose breaks were taken out, by its surface's
        number in ``text`` (#418, ``zmx_obstructions.read_turned_spider``).
    """

    text: str
    folds: list[ZmxFold]
    file_surface_numbers: list[int]
    ignored_surface_numbers: list[int] = field(default_factory=list)
    galvo: ZmxGalvo | None = None
    plates: list[ZmxTiltedPlate] = field(default_factory=list)
    curved_mirrors: list[ZmxCurvedMirror] = field(default_factory=list)
    scanners: list[ZmxScanner] = field(default_factory=list)
    out_of_order_notes: list[str] = field(default_factory=list)
    spider_turns_deg: dict[int, float] = field(default_factory=dict)


def needs_unfolding(text: str) -> bool:
    """True if the text has a coordinate break, a mirror or an ignored surface."""
    return _HAS_FOLD_ELEMENT.search(text) is not None or _IS_IGNORED.search(text) is not None


# ------------------------------------------------------------------ reading the blocks


@dataclass
class _Surface:
    """One surface of the file: its lines (the SURF line first) and its path thickness."""

    number: int  # in the file
    lines: list[str]
    thickness_mm: float = 0.0  # along the path (positive = forward); inf for the object
    thickness_changed: bool = False

    def words(self, key: str) -> list[str] | None:
        """The words of the first line that starts with ``key``, or None."""
        for line in self.lines[1:]:
            words = line.split()
            if words and words[0] == key:
                return words
        return None

    @property
    def kind(self) -> str:
        """The surface type, e.g. STANDARD, COORDBRK, EVENASPH (STANDARD if not given)."""
        words = self.words("TYPE")
        return words[1].upper() if words and len(words) > 1 else "STANDARD"

    @property
    def is_ignored(self) -> bool:
        """True if Zemax is set to ignore the surface."""
        return any(_IS_IGNORED.match(line) for line in self.lines[1:])

    @property
    def is_mirror(self) -> bool:
        words = self.words("GLAS")
        return words is not None and len(words) > 1 and words[1].upper() == "MIRROR"

    @property
    def glass(self) -> str | None:
        """The glass after the surface, or None for air."""
        words = self.words("GLAS")
        if words is None or len(words) < 2 or words[1].upper() in ("AIR", "MIRROR"):
            return None
        return words[1]

    @property
    def comment(self) -> str:
        for line in self.lines[1:]:
            words = line.split()
            if words and words[0] == "COMM":
                return line.strip()[len("COMM") :].strip()
        return ""

    def number_after(self, key: str, position: int = 1, default: float = 0.0) -> float:
        """A number from the line that starts with ``key`` (``default`` if there is none)."""
        words = self.words(key)
        if words is None or len(words) <= position:
            return default
        return _number(words[position], f"{key} {words[position]}")


_number = number_from_file


def _split_file(text: str) -> tuple[list[str], list[_Surface], list[str]]:
    """The header lines, the surfaces and the lines after the last surface."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    starts = [index for index, line in enumerate(lines) if _SURFACE_LINE.match(line)]
    if not starts:
        raise ZmxImportError("The file has no surfaces.")
    # The last surface ends where the first line that is not indented begins.
    end = len(lines)
    for index in range(starts[-1] + 1, len(lines)):
        if lines[index].strip() and not lines[index][0].isspace():
            end = index
            break
    ends = starts[1:] + [end]
    surfaces = []
    for start, stop in zip(starts, ends):
        match = _SURFACE_LINE.match(lines[start])
        assert match is not None
        surfaces.append(_Surface(int(match.group(1)), lines[start:stop]))
    return lines[: starts[0]], surfaces, lines[end:]


def _file_thickness(surface: _Surface) -> float:
    """The thickness written in the file (inf for INFINITY)."""
    words = surface.words("DISZ")
    if words is None or len(words) < 2:
        return 0.0
    if words[1].upper().lstrip("+-").startswith("INF"):
        return math.inf
    return _number(words[1], f"DISZ {words[1]}")


def _parm(surface: _Surface, index: int) -> float:
    """A coordinate break's PARM ``index`` (0 if the file does not give it)."""
    for line in surface.lines[1:]:
        words = line.split()
        if len(words) > 2 and words[0] == "PARM" and words[1] == str(index):
            return _number(words[2], line.strip())
    return 0.0


def _decentre_and_tilt(surface: _Surface) -> tuple[float, float, float, float, float]:
    """A break's decentre x, y and tilt about x, y, z (degrees), as written."""
    return tuple(_parm(surface, index) for index in range(1, 6))  # type: ignore[return-value]


def _describe_break(surface: _Surface) -> str:
    """What a coordinate break does, in words, e.g. "tilted 7 degrees about x"."""
    decentre_x, decentre_y, tilt_x, tilt_y, tilt_z = _decentre_and_tilt(surface)
    parts = [
        f"tilted {value:g} degrees about {axis}"
        for value, axis in ((tilt_x, "x"), (tilt_y, "y"), (tilt_z, "z"))
        if abs(value) > ZERO_TOLERANCE
    ]
    if abs(decentre_x) > ZERO_TOLERANCE or abs(decentre_y) > ZERO_TOLERANCE:
        parts.append(f"decentred {decentre_x:g}, {decentre_y:g} mm")
    return " and ".join(parts)


def _is_null_break(surface: _Surface) -> bool:
    """True for a coordinate break that moves and tilts nothing."""
    return surface.kind == "COORDBRK" and all(
        abs(value) <= ZERO_TOLERANCE for value in _decentre_and_tilt(surface)
    )


def _header_numbers(header: list[str], key: str) -> list[list[float]]:
    """The numbers after ``key`` on each header line that starts with it."""
    rows = []
    for line in header:
        words = line.split()
        if words and words[0] == key:
            rows.append([_number(word, line.strip()) for word in words[1:]])
    return rows


def _stop_position_is_free(header: list[str], surfaces: list[_Surface]) -> bool:
    """True if the place of the aperture stop changes no ray, so a stop on a fold mirror can
    be left out (#205).

    That holds when the aperture is an entrance pupil diameter (``ENPD``), the object is at
    infinity, every field is on axis and ray aiming is off: the beam entering is then a
    cylinder of the given diameter about the axis, wherever the stop is. The ``RAIM`` line's
    second number is 0 for ray aiming off (as in ``zmx_import_stop.ray_aiming_kind``).
    """
    has_entrance_pupil = any(line.split()[:1] == ["ENPD"] for line in header)
    aiming_is_off = all(len(row) > 1 and row[1] == 0 for row in _header_numbers(header, "RAIM"))
    field_values = [
        value for key in ("XFLN", "YFLN") for row in _header_numbers(header, key) for value in row
    ]
    return (
        has_entrance_pupil
        and aiming_is_off
        and all(value == 0.0 for value in field_values)
        and math.isinf(surfaces[0].thickness_mm)
    )


def _has_surface_tilt(surface: _Surface) -> bool:
    """True if the surface carries its own tilt or decentre (SCBD)."""
    return has_tilt(surface)


def refuse_surface_tilts(text: str) -> tuple[str, list[ZmxTiltedPlate]]:
    """Refuse a file with a surface tilted or decentred by SCBD (#163), except a flat plate
    tilted and tilted back (#206), which is returned, with the text it is untilted in.

    Optiland reads SCBD (from 0.7.0), but a plate is tilted on the bench, not in Optiland's
    system: Optiland reads the text without the plates' tilt lines (``take_off_tilt_lines``),
    as ``unfold_zmx_text`` gives it for a folded file. Any other tilt is refused here, before
    Optiland reads the file, naming the SCBD line. This is for a file that needs no unfolding;
    ``unfold_zmx_text`` refuses it itself.

    Returns
    -------
    str
        The text, the plates' tilt lines taken off (as given if it has no plate).
    list of ZmxTiltedPlate
        The plates found (the caller tilts them: ``zmx_plate.tilt_imported_plates``).

    Raises
    ------
    ZmxImportError
        Naming the first other surface with a tilt.
    """
    if _HAS_SURFACE_TILT_LINE.search(text) is None:
        return text, []
    header, surfaces, tail = _split_file(text)
    for surface in surfaces:
        surface.thickness_mm = _file_thickness(surface)
    plates: list[ZmxTiltedPlate] = []
    index = 0
    while index < len(surfaces):
        if _has_surface_tilt(surfaces[index]):
            plate = read_tilted_plate(surfaces, index, mirrors_passed=0)
            if plate is None:
                raise _surface_tilt_error(surfaces[index])
            take_off_tilt_lines(surfaces, index)
            plates.append(plate)
            index += 1  # its back face carries the tilt back, and is a plate's, not another
        index += 1
    if not plates:
        return text, []
    lines = [line for surface in surfaces for line in surface.lines]
    return "\n".join([*header, *lines, *tail]), plates


def _backward_error(surface: _Surface, thickness: float, mirrors_passed: int) -> ZmxImportError:
    """The refusal of a thickness that would put the next surface behind this one.

    ``thickness`` is as the file counts it (or, for a surface kept with a backward thickness
    along the path, that along-path value, negative).
    """
    if mirrors_passed % 2 == 1:
        position = f"after {mirrors_passed} mirror(s), where Zemax counts distance backwards"
    else:
        position = "before any mirror, or after an even number of them"
    return ZmxImportError(
        f"Surface {surface.number} has a thickness of {thickness:g} mm {position}: it "
        "would put the next surface behind it, which RayCrafter cannot represent."
    )


def _surface_tilt_error(surface: _Surface) -> ZmxImportError:
    return ZmxImportError(
        f"Surface {surface.number} is tilted or decentred (SCBD); RayCrafter has one straight axis."
    )


# ------------------------------------------------------------------------- the unfolding


def unfold_zmx_text(text: str) -> UnfoldedZmx:
    """Take every fold out of a Zemax file's text.

    Parameters
    ----------
    text : str
        The whole file, decoded.

    Returns
    -------
    UnfoldedZmx
        The straight text, the folds and the file's surface numbers.

    Raises
    ------
    ZmxImportError
        For a coordinate break or mirror that is not part of a simple fold (see the module
        docstring), a stop on a mirror or break, or a thickness that goes backwards.
    """
    header, surfaces, tail = _split_file(text)
    for surface in surfaces:
        surface.thickness_mm = _file_thickness(surface)
    unfolder = _Unfolder(surfaces, stop_position_is_free=_stop_position_is_free(header, surfaces))
    unfolder.run()
    check_not_with_galvo(unfolder.galvo, unfolder.scanners)
    return UnfoldedZmx(
        text="\n".join([*header, *unfolder.output_lines(), *tail]),
        folds=unfolder.folds,
        file_surface_numbers=[surface.number for surface in unfolder.kept],
        ignored_surface_numbers=unfolder.ignored,
        galvo=unfolder.galvo,
        scanners=unfolder.scanners,
        plates=unfolder.plates,
        curved_mirrors=unfolder.curved_mirrors,
        out_of_order_notes=unfolder.out_of_order_notes,
        spider_turns_deg=unfolder.spider_turns_deg,
    )


class _Unfolder:
    """Walks the surfaces once, keeping the real ones and recognising folds."""

    def __init__(self, surfaces: list[_Surface], stop_position_is_free: bool = False) -> None:
        self.surfaces = surfaces
        self.stop_position_is_free = stop_position_is_free
        self.stop_was_on_a_fold = False
        self.plates: list[ZmxTiltedPlate] = []
        self.kept: list[_Surface] = []
        self.folds: list[ZmxFold] = []
        self.waiting: list[ZmxFold] = []  # folds with no kept surface after them yet
        self.ignored: list[int] = []  # file numbers of the surfaces Zemax ignores
        self.mirrors_passed = 0
        self.galvo: ZmxGalvo | None = None
        self.scanners: list[ZmxScanner] = []
        self.curved_mirrors: list[ZmxCurvedMirror] = []
        self.out_of_order_notes: list[str] = []
        self.spider_turns_deg: dict[int, float] = {}
        # A kept surface whose thickness goes backwards, waiting for a dummy after it to cancel it.
        self.backward: _Surface | None = None
        self.backward_file_mm = 0.0  # its thickness as the file gives it

    # --- the walk

    def run(self) -> None:
        index = 0
        last = len(self.surfaces) - 1
        while index <= last:
            surface = self.surfaces[index]
            pending = self.backward
            is_break, is_mirror = surface.kind == "COORDBRK", surface.is_mirror
            off_axis = is_off_axis_group(self.surfaces, index) and 0 < index
            # Only a dummy surface can follow a backward step, or an off-axis parabola, whose
            # point P may be ahead (a stop written at P in front of a collimating one, #406).
            if pending is not None and (is_break or is_mirror or surface.is_ignored):
                if not off_axis:
                    raise self._refuse_backward_step()
            if surface.is_ignored and 0 < index < last:
                self._refuse_stop(surface, "a surface Zemax ignores")
                self.ignored.append(surface.number)
                index += 1
                continue
            if (is_break or is_mirror) and (index == 0 or index == last):
                where = "first" if index == 0 else "last"
                raise ZmxImportError(
                    f"Surface {surface.number} is the {where} surface of the file and a "
                    f"{'coordinate break' if is_break else 'mirror'}; RayCrafter needs an "
                    "object and an image surface."
                )
            if off_axis:
                index = self._off_axis_mirror(index)
            elif is_break and (plate := self._break_plate(index)):
                index = self._take_break_plate(index, plate)
            elif is_break and (turn_deg := self._spider_turn(index)) is not None:
                index = self._take_turned_spider(index, turn_deg)
            elif is_break and _is_null_break(surface):
                self._refuse_stop(surface, "a coordinate break")
                self._add_thickness(surface, self.mirrors_passed)
                index += 1
            elif is_break and (tilt := read_tilted_mirror(self.surfaces, index, _parm)):
                index = self._tilted_flat_mirror(index, tilt)
            elif is_break:
                index = self._fold(index)
            elif is_mirror and is_flat_mirror(surface):
                self._flat_mirror_at_normal_incidence(surface)
                index += 1
            elif is_mirror:
                self._curved_mirror(surface)
                index += 1
            else:
                if _has_surface_tilt(surface):
                    self._take_plate(index)
                self._keep(surface, is_last=index == last)
                index += 1
            if pending is not None and self.backward is pending:
                raise self._refuse_backward_step()
        if self.stop_was_on_a_fold:
            # Optiland needs a stop; as its place changes no ray, it goes where the beam enters.
            self.kept[1].lines.insert(1, "  STOP")

    def _take_plate(self, index: int) -> None:
        """Accept the SCBD tilt of surface ``index`` as that of a flat plate (``zmx_plate``),
        removing the tilt lines; else refuse it."""
        plate = read_tilted_plate(self.surfaces, index, self.mirrors_passed)
        if plate is None:
            raise _surface_tilt_error(self.surfaces[index])
        take_off_tilt_lines(self.surfaces, index)
        self.plates.append(plate)

    def _break_plate(self, index: int) -> ZmxTiltedPlate | None:
        """The plate tilted by the break at ``index`` and one tilting back, or None."""
        return read_break_plate(self.surfaces, index, self.mirrors_passed, _parm)

    def _take_break_plate(self, index: int, plate: ZmxTiltedPlate) -> int:
        """Keep the two faces of a plate tilted by coordinate breaks (``zmx_plate``) untilted,
        dropping its breaks; return the index after them."""
        first, front, back, second = self.surfaces[index : index + 4]
        for surface in (first, second):
            self._refuse_stop(surface, "a coordinate break")
        self._keep(front, is_last=False)
        self._keep(back, is_last=False)
        self._add_thickness(second, self.mirrors_passed)
        self.plates.append(plate)
        return index + 4

    def _spider_turn(self, index: int) -> float | None:
        """The turn of a spider between breaks about z from ``index``, or None (#418)."""
        glass_in_front = self.kept[-1].glass if self.kept else None
        return read_turned_spider(self.surfaces, index, _parm, glass_in_front)

    def _take_turned_spider(self, index: int, turn_deg: float) -> int:
        """Keep a spider turned by breaks about z, with its turn, dropping the breaks (a turn
        about z moves nothing along the path); return the index after them."""
        first, spider, second = self.surfaces[index : index + 3]
        self._add_thickness(first, self.mirrors_passed)
        self._keep(spider, is_last=False)
        if self.kept[-1] is spider:  # not left out as a dummy out of order
            self.spider_turns_deg[len(self.kept) - 1] = turn_deg
        self._add_thickness(second, self.mirrors_passed)
        return index + 3

    def _keep(self, surface: _Surface, is_last: bool) -> None:
        """Keep an ordinary surface, turned back if an odd number of mirrors is in front."""
        if _has_surface_tilt(surface):
            raise _surface_tilt_error(surface)
        odd = self.mirrors_passed % 2 == 1
        if odd:
            self._turn_back(surface)
        file_thickness = surface.thickness_mm
        along_path = -file_thickness if odd else file_thickness
        if self.backward is not None:
            if is_last:
                raise self._refuse_backward_step()
            self._leave_out_after_backward_step(surface, along_path)
            return
        # The object's own distance may be negative: converging light, not a step back.
        is_object = not self.kept
        if not is_last and not is_object and along_path < -ZERO_TOLERANCE:
            # A step back to an off-axis parabola's breaks (from P to its focus, as a
            # collimating OAP is written) is cancelled by the parabola's own group behind it.
            in_front_of_oap = is_off_axis_group(self.surfaces, self._position(surface) + 1)
            if (
                is_dummy_in_air(surface, self.kept[-1].glass)
                and len(self.kept) > 1
                and not in_front_of_oap
            ):
                self._leave_out_stepping_back(surface, along_path)
                return
            self.backward = surface  # fine if a dummy follows to cancel it (checked in run)
            self.backward_file_mm = file_thickness
        if not is_last:
            surface.thickness_mm = along_path if abs(along_path) > ZERO_TOLERANCE else 0.0
        surface.thickness_changed = odd and not is_last and file_thickness != 0.0
        self.kept.append(surface)
        self.waiting.clear()

    def _leave_out_stepping_back(self, surface: _Surface, along_path: float) -> None:
        """Leave out a dummy whose own thickness goes backwards (``zmx_out_of_order``)."""
        in_front = self.kept[-1]
        distances = [in_front.thickness_mm, *(fold.distance_to_next_mm for fold in self.waiting)]
        if min(distances) + along_path < -ZERO_TOLERANCE:  # past the surface or a fold in front
            raise _backward_error(surface, surface.thickness_mm, self.mirrors_passed)
        in_front.thickness_mm = max(in_front.thickness_mm + along_path, 0.0)
        in_front.thickness_changed = True
        for fold in self.waiting:
            fold.distance_to_next_mm = max(fold.distance_to_next_mm + along_path, 0.0)
        position = self._position(surface)
        next_surface = next(
            each
            for each in self.surfaces[position + 1 :]
            if each.kind != "COORDBRK" and not each.is_ignored
        )
        self.out_of_order_notes.append(left_out_note(surface, next_surface, -along_path))

    def _leave_out_after_backward_step(self, surface: _Surface, along_path: float) -> None:
        """Leave out the dummy that a backward step lands on, adding its thickness to the
        surface that stepped back (``zmx_out_of_order``); refuse anything else."""
        backward = self.backward
        assert backward is not None
        if not is_dummy_in_air(surface, backward.glass):
            raise self._refuse_backward_step()
        step_mm = -backward.thickness_mm
        if backward.thickness_mm + along_path < -ZERO_TOLERANCE:
            raise self._refuse_backward_step()
        backward.thickness_mm += along_path
        backward.thickness_mm = max(backward.thickness_mm, 0.0)
        backward.thickness_changed = True
        self.backward = None
        self.out_of_order_notes.append(left_out_note(surface, backward, step_mm))

    def _refuse_backward_step(self) -> ZmxImportError:
        """The refusal of the kept surface whose thickness goes backwards, as the file has it."""
        assert self.backward is not None
        return _backward_error(self.backward, self.backward_file_mm, self.mirrors_passed)

    def _position(self, surface: _Surface) -> int:
        return next(index for index, each in enumerate(self.surfaces) if each is surface)

    def _curved_mirror(self, surface: _Surface) -> None:
        """Keep a curved mirror as the surface the light meets, in the glass in front of it
        (``zmx_curved_mirror``)."""
        check_curved_mirror(surface, _has_surface_tilt(surface))
        surface.lines = [line for line in surface.lines if line.split()[:1] != ["GLAS"]]
        surface.lines += [line for line in self.kept[-1].lines if line.split()[:1] == ["GLAS"]]
        if self.mirrors_passed % 2 == 1:
            self._turn_back(surface)
        self.mirrors_passed += 1
        file_thickness = surface.thickness_mm
        surface.thickness_mm = self._forward(file_thickness, self.mirrors_passed, surface)
        surface.thickness_changed = surface.thickness_mm != file_thickness
        self.curved_mirrors.append(ZmxCurvedMirror(surface.number, len(self.kept)))
        self.kept.append(surface)
        self.waiting.clear()

    def _flat_mirror_at_normal_incidence(self, surface: _Surface) -> None:
        """Keep a flat mirror that is not between coordinate breaks as a fold at incidence 0
        (``zmx_curved_mirror.is_flat_mirror``): the light goes straight back. Like a curved
        mirror it carries its thickness, which is read backwards after it."""
        self._refuse_stop(surface, "a flat mirror")
        check_flat_mirror(surface, _has_surface_tilt(surface))
        fold = ZmxFold(
            file_surface_number=surface.number,
            mirror_surface_number=surface.number,
            incidence_deg=0.0,
            turn_deg=90.0,
            shape=None,
            label=surface.comment,
        )
        read_outline(fold, surface, tilts_about_x=True)
        if fold.shape is not None and fold.shape != MirrorShape.ROUND:
            if fold.shape == MirrorShape.RECTANGLE:
                fold.diameter_mm = min(fold.width_mm, fold.length_mm)
            fold.shape = MirrorShape.ROUND  # a flat mirror at normal incidence is round
            fold.notes.append(
                f"{fold.description} has an outline that is not round; RayCrafter's flat "
                "mirror at normal incidence is round, so the largest circle inside it was used."
            )
        fold.previous_surface = len(self.kept) - 1
        fold.next_surface = len(self.kept)
        fold.glass_in_front = self.kept[-1].glass or ""
        self.folds.append(fold)
        self.waiting.append(fold)
        self.mirrors_passed += 1
        self._add_thickness(surface, self.mirrors_passed)

    def _tilted_flat_mirror(self, index: int, normal: TiltedNormal) -> int:
        """Keep a flat mirror between a break and one that undoes it as a flat mirror at normal
        incidence, tilted (``zmx_return_tilt``); return the index after the breaks."""
        first, mirror, second = self.surfaces[index : index + 3]
        for surface in (first, second):
            self._refuse_stop(surface, "a coordinate break")
        tilt_deg, turn_deg = tilt_and_turn(normal, self.mirrors_passed)
        self._flat_mirror_at_normal_incidence(mirror)
        fold = self.folds[-1]
        fold.file_surface_number = first.number
        fold.tilt_deg, fold.turn_deg = tilt_deg, turn_deg
        self._add_thickness(second, self.mirrors_passed)
        return index + 3

    def _off_axis_mirror(self, index: int) -> int:
        """Keep an off-axis parabola (``zmx_off_axis_mirror``) as a flat surface where the path
        meets its face; return the index after its breaks."""
        reading, after = read_off_axis_mirror(self.surfaces, index, self.mirrors_passed, _parm)
        group = self.surfaces[index:after]
        for surface in group:
            if surface.kind == "COORDBRK":
                self._refuse_stop(surface, "a coordinate break")
        mirror = next(surface for surface in group if surface.is_mirror)
        check_curved_mirror(mirror, has_tilt=False)  # its type
        self._leave_out_dummy_behind_oap(mirror, reading.in_front_mm)
        in_front = self.kept[-1]
        if in_front.thickness_mm + reading.in_front_mm < -ZERO_TOLERANCE:
            raise ZmxImportError(
                f"The off-axis parabola at surface {mirror.number} is behind the surface in "
                "front of it, which RayCrafter cannot represent."
            )
        in_front.thickness_mm = max(in_front.thickness_mm + reading.in_front_mm, 0.0)
        in_front.thickness_changed = True
        if self.backward is in_front:
            self.backward = None  # its step back ends at P, not behind the surface in front
        for fold in self.waiting:
            fold.distance_to_next_mm += reading.in_front_mm
        lines = kept_lines(mirror, in_front, reading)
        kept = _Surface(mirror.number, lines, reading.after_mm, thickness_changed=True)
        self.curved_mirrors.append(ZmxCurvedMirror(mirror.number, len(self.kept), reading))
        self.kept.append(kept)
        self.waiting.clear()
        self.mirrors_passed += 1
        return after

    def _leave_out_dummy_behind_oap(self, mirror: _Surface, in_front_mm: float) -> None:
        """Leave out a flat dummy surface that is the first surface of light from infinity and
        behind where the light meets an off-axis parabola (Thorlabs' MPD189-P01 file, whose
        dummy is only 76.2 mm in front of the parent's vertex, #533): it moves no ray."""
        if len(self.kept) != 2:
            return
        source, dummy = self.kept
        step_mm = -(dummy.thickness_mm + in_front_mm)
        if (
            step_mm > ZERO_TOLERANCE
            and math.isinf(source.thickness_mm)
            and not self.waiting
            and is_dummy_in_air(dummy, source.glass)
        ):
            self.kept.pop()
            self.backward = None
            self.out_of_order_notes.append(left_out_note(dummy, mirror, step_mm))

    def _forward(self, thickness: float, mirrors_passed: int, surface: _Surface) -> float:
        """A file thickness as distance along the path, refusing one that goes backwards."""
        along_path = -thickness if mirrors_passed % 2 == 1 else thickness
        if along_path < -ZERO_TOLERANCE:
            raise _backward_error(surface, thickness, mirrors_passed)
        return along_path if abs(along_path) > ZERO_TOLERANCE else 0.0

    def _add_thickness(self, surface: _Surface, mirrors_passed: int) -> None:
        """Add a dropped surface's thickness to the surface before it (and to waiting folds)."""
        extra = self._forward(surface.thickness_mm, mirrors_passed, surface)
        if extra == 0.0:
            return
        self.kept[-1].thickness_mm += extra
        self.kept[-1].thickness_changed = True
        for fold in self.waiting:
            fold.distance_to_next_mm += extra

    def _refuse_stop(self, surface: _Surface, what: str) -> None:
        if surface.words("STOP") is not None:
            raise ZmxImportError(
                f"The stop is on {what} (surface {surface.number}); RayCrafter cannot use a "
                "mirror or a coordinate break as the aperture stop."
            )

    # --- one fold

    def _fold(self, start: int) -> int:
        """Read the fold that begins with the break at ``start``; return the index after it."""
        surfaces = self.surfaces
        first = surfaces[start]
        self._refuse_stop(first, "a coordinate break")
        tilt_x, tilt_y = self._simple_tilt(first)
        if abs(first.thickness_mm) > ZERO_TOLERANCE:
            raise ZmxImportError(
                f"Surface {first.number}, a coordinate break that starts a fold, has a "
                f"thickness of {first.thickness_mm:g} mm before its mirror; it must be 0."
            )
        # A scanning mirror part way along the path (#387) has breaks of its own round the mirror.
        scanner = read_scanner(surfaces, start, (tilt_x, tilt_y), self)
        if scanner is None:
            index = self._skip_null_breaks(
                start + 1, f"between the break at surface {first.number} and its mirror"
            )
        else:
            index = scanner.mirror_index
        resting_galvo = self._resting_galvo_break(start) if scanner is None else None
        mirror = surfaces[index]
        galvo_break = None
        if mirror.kind == "COORDBRK":
            galvo_break = mirror
            self._check_galvo_allowed(first, galvo_break)
            index = self._skip_null_breaks(
                index + 1, f"between the break at surface {galvo_break.number} and its mirror"
            )
            mirror = surfaces[index]
        if not mirror.is_mirror:
            raise ZmxImportError(
                f"Surface {first.number} is a tilted coordinate break, but surface "
                f"{mirror.number} after it is not a mirror: RayCrafter has one straight axis, "
                "so tilted surfaces other than fold mirrors are not supported."
            )
        self._check_mirror(mirror)
        stop_was_here = mirror.words("STOP") is not None
        self.stop_was_on_a_fold = self.stop_was_on_a_fold or stop_was_here
        index = (
            scanner.second_index
            if scanner
            else self._skip_null_breaks(
                index + 1, f"between the mirror at surface {mirror.number} and its second break"
            )
        )
        returning = surfaces[index]
        if galvo_break is not None:
            index = self._galvo_return(galvo_break, mirror, index)
        second = surfaces[index]
        self._check_second_break(first, mirror, second, (tilt_x, tilt_y))
        if galvo_break is not None:
            self.galvo = _galvo(galvo_break, returning, tilt_x, tilt_y, len(self.folds))
        elif resting_galvo is not None:
            self.galvo = _galvo(resting_galvo, surfaces[start + 3], tilt_x, tilt_y, len(self.folds))

        fold = self._make_fold(first, mirror, tilt_x, tilt_y)
        if stop_was_here:
            fold.notes.append(
                f"The file's stop is on this fold mirror (surface {mirror.number}). Its beam is "
                "set by an entrance pupil diameter, with every field on axis at infinity and "
                "ray aiming off, so the stop's place changes no ray; the stop is now on the first "
                "surface after the object."
            )
        fold.previous_surface = len(self.kept) - 1
        fold.next_surface = len(self.kept)
        fold.glass_in_front = self.kept[-1].glass or ""
        self.folds.append(fold)
        self.waiting.append(fold)
        self.mirrors_passed += 1
        # The thickness after the second break is along the path of the mirror's other side.
        self._add_thickness(second, self.mirrors_passed)
        return index + 1

    def galvo_position_problem(self) -> str | None:
        """Why a galvo cannot be where the walk is now, or None if it can: only one, the first
        mirror the light meets, from an object at infinity, with nothing in front of it."""
        if self.galvo is not None:
            return (
                "if it is the only one; the file has another at surface "
                f"{self.galvo.break_surface_number}."
            )
        if self.mirrors_passed > 0:
            return "if it is the first mirror the light meets."
        if not math.isinf(self.surfaces[0].thickness_mm):
            return (
                "in collimated light, from an object at infinity; this file's object is at a "
                "finite distance."
            )
        if self.kept[0].glass is not None:
            return f"in air; the object is in a glass or a medium ({self.kept[0].glass})."
        for surface in self.kept[1:]:
            curved = abs(surface.number_after("CURV")) > 0.0
            if surface.glass is not None or curved or surface.kind != "STANDARD":
                return f"if nothing is in front of it; surface {surface.number} is."
        return None

    def _resting_galvo_break(self, start: int) -> _Surface | None:
        """The first of a pair of untilted breaks round the fold's mirror (Zemax's "element
        tilt" at 0 degrees: a galvo saved at rest), if a galvo could be there; else None.
        Nothing is refused here: such a pair is usually dropped as any untilted break is."""
        surfaces = self.surfaces
        if start + 4 >= len(surfaces) or self.galvo_position_problem() is not None:
            return None
        inner, mirror, returning = surfaces[start + 1 : start + 4]
        pair = all(
            surface.kind == "COORDBRK" and _is_null_break(surface) for surface in (inner, returning)
        )
        return inner if pair and mirror.is_mirror else None

    def _check_galvo_allowed(self, first: _Surface, galvo_break: _Surface) -> None:
        """Refuse a tilted mirror that is not a single galvo, first in collimated light."""
        refused = (
            f"Surface {galvo_break.number} is a second coordinate break "
            f"({_describe_break(galvo_break)}) between the break at surface {first.number} and "
            "its mirror: a scanning mirror (galvo). RayCrafter imports one only "
        )
        problem = self.galvo_position_problem()
        if problem is not None:
            raise ZmxImportError(refused + problem)
        self._refuse_stop(galvo_break, "a coordinate break")
        decentre_x, decentre_y, tilt_x, tilt_y, tilt_z = _decentre_and_tilt(galvo_break)
        one_axis = (abs(tilt_x) > ZERO_TOLERANCE) != (abs(tilt_y) > ZERO_TOLERANCE)
        moved = max(abs(decentre_x), abs(decentre_y), abs(tilt_z)) > ZERO_TOLERANCE
        if not one_axis or moved or abs(galvo_break.thickness_mm) > ZERO_TOLERANCE:
            raise ZmxImportError(
                refused + "if its break tilts about x or about y alone, with no decentre and no "
                "thickness."
            )

    def _galvo_return(self, galvo_break: _Surface, mirror: _Surface, index: int) -> int:
        """Check the break after a galvo's mirror that undoes its tilt; return the index of the
        fold's second break after it."""
        returning = self.surfaces[index]
        _, _, tilt_x, tilt_y, _ = _decentre_and_tilt(galvo_break)
        if returning.kind != "COORDBRK" or not _undoes_tilt(returning, tilt_x, tilt_y):
            raise ZmxImportError(
                f"The scanning mirror at surface {mirror.number} is not followed by a "
                f"coordinate break that undoes the tilt of surface {galvo_break.number} "
                f"(surface {returning.number} is not one)."
            )
        self._refuse_stop(returning, "a coordinate break")
        return self._skip_null_breaks(
            index + 1, f"between the break at surface {returning.number} and the fold's second"
        )

    def _skip_null_breaks(self, index: int, where: str) -> int:
        """The index of the first surface from ``index`` that is not a null break; the null
        breaks passed must have no thickness (they are dropped)."""
        while index < len(self.surfaces) - 1 and _is_null_break(self.surfaces[index]):
            surface = self.surfaces[index]
            self._refuse_stop(surface, "a coordinate break")
            if abs(surface.thickness_mm) > ZERO_TOLERANCE:
                raise ZmxImportError(
                    f"Surface {surface.number}, a coordinate break {where}, has a thickness of "
                    f"{surface.thickness_mm:g} mm; inside a fold it must be 0."
                )
            index += 1
        if index >= len(self.surfaces) - 1:
            raise ZmxImportError(
                f"The file ends in the middle of a fold (a break at surface "
                f"{self.surfaces[index - 1].number} is not completed)."
            )
        return index

    def _simple_tilt(self, surface: _Surface) -> tuple[float, float]:
        """The tilts (x, y) of a break that starts a fold; refuse anything but one axis."""
        decentre_x, decentre_y, tilt_x, tilt_y, tilt_z = _decentre_and_tilt(surface)
        number = surface.number
        if abs(decentre_x) > ZERO_TOLERANCE or abs(decentre_y) > ZERO_TOLERANCE:
            raise ZmxImportError(
                f"Surface {number} is a coordinate break with a decentre; a fold mirror's "
                "breaks must only tilt."
            )
        if abs(tilt_z) > ZERO_TOLERANCE:
            raise ZmxImportError(
                f"Surface {number} is a coordinate break tilted about z ({tilt_z:g} degrees); "
                "a fold mirror's breaks must tilt about x or about y."
            )
        if abs(tilt_x) > ZERO_TOLERANCE and abs(tilt_y) > ZERO_TOLERANCE:
            raise ZmxImportError(
                f"Surface {number} is a coordinate break tilted about both x ({tilt_x:g} "
                f"degrees) and y ({tilt_y:g} degrees); a fold mirror may tilt about one axis only."
            )
        return tilt_x, tilt_y

    def _check_mirror(self, mirror: _Surface) -> None:
        number = mirror.number
        if not self.stop_position_is_free:
            self._refuse_stop(mirror, "a fold mirror")
        if mirror.kind != "STANDARD":
            raise ZmxImportError(
                f"The mirror at surface {number} is of type {mirror.kind}; RayCrafter fold "
                "mirrors are flat."
            )
        if abs(mirror.number_after("CURV")) > 0.0 or abs(mirror.number_after("CONI")) > 0.0:
            raise ZmxImportError(
                f"The mirror at surface {number} is curved and tilted between coordinate breaks "
                "(an off-axis curved mirror); RayCrafter's fold mirrors are flat, and its curved "
                "mirrors are at normal incidence."
            )
        if abs(mirror.thickness_mm) > ZERO_TOLERANCE:
            raise ZmxImportError(
                f"The mirror at surface {number} has a thickness of {mirror.thickness_mm:g} mm; "
                "it must be 0."
            )
        if _has_surface_tilt(mirror):
            raise ZmxImportError(
                f"The mirror at surface {number} is tilted or decentred (SCBD); RayCrafter "
                "has one straight axis."
            )

    def _check_second_break(
        self, first: _Surface, mirror: _Surface, second: _Surface, tilts: tuple[float, float]
    ) -> None:
        if second.kind != "COORDBRK":
            raise ZmxImportError(
                f"The mirror at surface {mirror.number} is not followed by a coordinate break "
                f"with the same tilt as the break at surface {first.number} (surface "
                f"{second.number} is not a coordinate break)."
            )
        self._refuse_stop(second, "a coordinate break")
        if any(abs(value) > ZERO_TOLERANCE for value in _decentre_and_tilt(second)[:2]):
            raise ZmxImportError(
                f"Surface {second.number} is a coordinate break with a decentre; a fold "
                "mirror's breaks must only tilt."
            )
        _, _, second_x, second_y, second_z = _decentre_and_tilt(second)
        if (
            abs(second_x - tilts[0]) > ZERO_TOLERANCE
            or abs(second_y - tilts[1]) > ZERO_TOLERANCE
            or abs(second_z) > ZERO_TOLERANCE
        ):
            raise ZmxImportError(
                f"The breaks round the mirror at surface {mirror.number} are not equal: surface "
                f"{first.number} tilts ({tilts[0]:g}, {tilts[1]:g}) degrees about (x, y) and "
                f"surface {second.number} tilts ({second_x:g}, {second_y:g}) degrees about "
                f"(x, y), so the mirror does not fold the path."
            )

    def _make_fold(
        self, first: _Surface, mirror: _Surface, tilt_x: float, tilt_y: float
    ) -> ZmxFold:
        incidence, turn = incidence_and_turn(tilt_x, tilt_y, self.mirrors_passed, first.number)
        fold = ZmxFold(
            file_surface_number=first.number,
            mirror_surface_number=mirror.number,
            incidence_deg=incidence,
            turn_deg=turn,
            shape=None,
            label=mirror.comment,
        )
        read_outline(fold, mirror, tilts_about_x=abs(tilt_x) > ZERO_TOLERANCE)
        return fold

    # --- turning surfaces back and writing

    def _turn_back(self, surface: _Surface) -> None:
        """Reverse the signs of a surface that follows an odd number of mirrors (in place)."""
        kind = surface.kind
        if kind not in ("STANDARD", "EVENASPH", "PARAXIAL", "TOROIDAL"):
            raise ZmxImportError(
                f"Surface {surface.number} is of type {kind} after a fold mirror, which "
                "RayCrafter cannot turn back."
            )
        lines = surface.lines
        for position, line in enumerate(lines):
            words = line.split()
            if not words:
                continue
            if words[0] == "CURV" and kind != "PARAXIAL" and len(words) > 1:
                lines[position] = _with_negated_word(line, 1)
            elif kind in ("EVENASPH", "TOROIDAL") and words[0] == "PARM" and len(words) > 2:
                # A toroid's PARM 1 is its radius of rotation, 2 to 9 its polynomial terms.
                if words[1] in "123456789" and len(words[1]) == 1:
                    lines[position] = _with_negated_word(line, 2)

    def output_lines(self) -> list[str]:
        """The kept surfaces' lines, renumbered, with their thickness as the path needs."""
        lines: list[str] = []
        for number, surface in enumerate(self.kept):
            block = list(surface.lines)
            block[0] = f"SURF {number}"
            if surface.thickness_changed:
                block = _with_thickness(block, surface.thickness_mm)
            lines.extend(block)
        return lines


def _undoes_tilt(surface: _Surface, tilt_x: float, tilt_y: float) -> bool:
    """True if a break tilts by exactly minus these tilts, with no decentre or thickness. A tilt
    about one axis alone is undone whatever the order flag (PARM 6) says."""
    decentre_x, decentre_y, back_x, back_y, back_z = _decentre_and_tilt(surface)
    leftovers = (decentre_x, decentre_y, back_x + tilt_x, back_y + tilt_y, back_z)
    return max(abs(value) for value in leftovers) <= ZERO_TOLERANCE and (
        abs(surface.thickness_mm) <= ZERO_TOLERANCE
    )


def _galvo(
    galvo_break: _Surface,
    returning: _Surface,
    fold_tilt_x: float,
    fold_tilt_y: float,
    fold_index: int,
) -> ZmxGalvo:
    """The galvo recorded from the break that tilts its mirror and the one that undoes it."""
    _, _, tilt_x, tilt_y, _ = _decentre_and_tilt(galvo_break)
    if abs(tilt_x) > ZERO_TOLERANCE:
        axis, tilt = "x", tilt_x
    elif abs(tilt_y) > ZERO_TOLERANCE:
        axis, tilt = "y", tilt_y
    else:
        axis, tilt = "", 0.0
    return ZmxGalvo(
        break_surface_number=galvo_break.number,
        return_surface_number=returning.number,
        axis=axis,
        tilt_deg=tilt,
        fold_tilt_x_deg=fold_tilt_x,
        fold_tilt_y_deg=fold_tilt_y,
        fold_index=fold_index,
        return_picks_up=_negated_pickups(returning, galvo_break.number),
    )


def _negated_pickups(returning: _Surface, from_surface: int) -> tuple[int, ...]:
    """The tilt parameters (PARM 3, 4) that a break picks up from ``from_surface`` times -1.

    Read from ``PPAR <parm> <from surface> <scale> <offset> ...``. That order is inferred: in
    the TWINKLE files Zemax made, the parameter and the surface are both 3, so a pickup is
    accepted only where both numbers match what is expected.
    """
    picked = []
    for line in returning.lines[1:]:
        words = line.split()
        if len(words) < 5 or words[0] != "PPAR" or words[1] not in ("3", "4"):
            continue
        try:
            source, scale, offset = int(words[2]), float(words[3]), float(words[4])
        except ValueError:
            continue
        if source == from_surface and scale == -1.0 and offset == 0.0:
            picked.append(int(words[1]))
    return tuple(picked)


def _with_negated_word(line: str, word_position: int) -> str:
    """The line with its ``word_position``-th word (counting from 0) as a negated number."""
    parts = re.split(r"(\s+)", line)  # words and the white space between them
    words = [index for index, part in enumerate(parts) if part.strip()]
    target = words[word_position]
    value = -_number(parts[target], line.strip())
    parts[target] = _format_number(value)
    return "".join(parts)


def _format_number(value: float) -> str:
    """A number as the file writes it: all its digits, and 0 for any zero."""
    return "0" if value == 0.0 else repr(value)


def _with_thickness(block: list[str], thickness_mm: float) -> list[str]:
    """The block with its DISZ line as ``thickness_mm`` (added after the last line if absent)."""
    text = "INFINITY" if math.isinf(thickness_mm) else _format_number(thickness_mm)
    for position, line in enumerate(block):
        words = line.split()
        if words and words[0] == "DISZ":
            indent = line[: len(line) - len(line.lstrip())]
            block[position] = f"{indent}DISZ {text}"
            return block
    block.append(f"  DISZ {text}")
    return block
