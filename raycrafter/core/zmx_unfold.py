"""Unfold the text of a Zemax file with fold mirrors, before Optiland reads it (#152).

Why the text, not the Optiland system. RayCrafter traces a folded design as a straight path
(``fold_path``): a fold mirror is a tilted flat surface in air, never a reflection. Optiland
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

Zero-tilt, zero-decentre, zero-thickness breaks between them are dropped (Zemax files made by
the "element tilt" tool have them). Any other zero-tilt break has its thickness added to the
surface before it. Anything else with a coordinate break or a mirror is refused with
``ZmxImportError``, naming the file's surface number.

A scanning mirror (galvo) in collimated light is a fold whose mirror is tilted again by a second
pair of breaks inside it (#168)::

    COORDBRK  the fold's tilt
    COORDBRK  the galvo's tilt t, about x or y, thickness 0
    MIRROR
    COORDBRK  -t about the same axis (Zemax's "element tilt" return), thickness 0
    COORDBRK  the fold's tilt again

The mirror is kept at rest (the fold alone) and the galvo is recorded (``ZmxGalvo``); its
angles become fields (``zmx_galvo``). Only one galvo is accepted, as the first thing the light
meets from an object at infinity; anything else with a tilted mirror is still refused. A pair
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
even number) is refused, except exact zero.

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

from raycrafter.core.fold_mirrors import INCIDENCE_RANGE_DEG
from raycrafter.core.state import MirrorShape
from raycrafter.core.zmx_plate import (
    ZmxTiltedPlate,
    has_tilt,
    read_tilted_plate,
    take_off_tilt_lines,
)

ZERO_TOLERANCE = 1e-9  # tilts, decentres and thicknesses this small count as zero
ELLIPSE_RATIO_TOLERANCE = 0.01  # an ELAP this close to a ratio of sqrt(2) is our ellipse
ANGLE_DIGITS = 9  # decimals kept when an angle is worked out from a tilt

_HAS_FOLD_ELEMENT = re.compile(
    r"^\s*(TYPE\s+COORDBRK|GLAS\s+MIRROR)\b", re.MULTILINE | re.IGNORECASE
)
_HAS_SURFACE_TILT_LINE = re.compile(r"^\s*SCBD\b", re.MULTILINE)
_IS_IGNORED = re.compile(r"^\s*HIDE(\s+\S+){5}\s+1\b", re.MULTILINE)
_SURFACE_LINE = re.compile(r"^SURF\s+(\d+)")


class ZmxImportError(ValueError):
    """The file cannot be read, or describes something RayCrafter cannot represent."""


@dataclass
class ZmxFold:
    """One fold mirror taken out of a file.

    Attributes
    ----------
    file_surface_number : int
        The file's number of the break that starts the fold.
    mirror_surface_number : int
        The file's number of the mirror surface.
    incidence_deg, turn_deg : float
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
    diameter_mm: float = 25.4
    width_mm: float = 25.4
    length_mm: float = 36.0
    label: str = ""
    previous_surface: int = 0
    next_surface: int = 0
    distance_to_next_mm: float = 0.0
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
        The flat plates the file tilts by SCBD and back (#206), imported untilted; the caller
        checks that the light on them is collimated (``zmx_plate``).
    """

    text: str
    folds: list[ZmxFold]
    file_surface_numbers: list[int]
    ignored_surface_numbers: list[int] = field(default_factory=list)
    galvo: ZmxGalvo | None = None
    plates: list[ZmxTiltedPlate] = field(default_factory=list)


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


def _number(word: str, description: str = "") -> float:
    """A number from the file; ZmxImportError if it is not one."""
    try:
        return float(word)
    except ValueError:
        raise ZmxImportError(
            f"The file has a value that is not a number: {description or word!r}"
        ) from None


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
    second number is 0 for ray aiming off (as in ``zmx_import._ray_aiming_notes``).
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


def refuse_surface_tilts(text: str) -> list[ZmxTiltedPlate]:
    """Refuse a file with a surface tilted or decentred by SCBD (#163), except a flat plate
    tilted and tilted back (#206), which is returned.

    Optiland does not read SCBD, and would load such a surface straight without saying so;
    for a plate that is what is wanted (the plate untilted). This is for a file that needs
    no unfolding; ``unfold_zmx_text`` refuses it itself.

    Returns
    -------
    list of ZmxTiltedPlate
        The plates found (the caller checks the light on them: ``zmx_plate.plate_problem``).

    Raises
    ------
    ZmxImportError
        Naming the first other surface with a tilt.
    """
    if _HAS_SURFACE_TILT_LINE.search(text) is None:
        return []
    surfaces = _split_file(text)[1]
    for surface in surfaces:
        surface.thickness_mm = _file_thickness(surface)
    plates: list[ZmxTiltedPlate] = []
    index = 0
    while index < len(surfaces):
        if _has_surface_tilt(surfaces[index]):
            plate = read_tilted_plate(surfaces, index, mirrors_passed=0)
            if plate is None:
                raise _surface_tilt_error(surfaces[index])
            plates.append(plate)
            index += 1  # its back face carries the tilt back, and is a plate's, not another
        index += 1
    return plates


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
    return UnfoldedZmx(
        text="\n".join([*header, *unfolder.output_lines(), *tail]),
        folds=unfolder.folds,
        file_surface_numbers=[surface.number for surface in unfolder.kept],
        ignored_surface_numbers=unfolder.ignored,
        galvo=unfolder.galvo,
        plates=unfolder.plates,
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

    # --- the walk

    def run(self) -> None:
        index = 0
        last = len(self.surfaces) - 1
        while index <= last:
            surface = self.surfaces[index]
            is_break, is_mirror = surface.kind == "COORDBRK", surface.is_mirror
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
            if is_break and _is_null_break(surface):
                self._refuse_stop(surface, "a coordinate break")
                self._add_thickness(surface, self.mirrors_passed)
                index += 1
            elif is_break:
                index = self._fold(index)
            elif is_mirror:
                raise ZmxImportError(
                    f"Surface {surface.number} is a mirror that is not between two coordinate "
                    "breaks with the same tilt, so it is not a fold RayCrafter can import."
                )
            else:
                if _has_surface_tilt(surface):
                    self._take_plate(index)
                self._keep(surface, is_last=index == last)
                index += 1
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

    def _keep(self, surface: _Surface, is_last: bool) -> None:
        """Keep an ordinary surface, turned back if an odd number of mirrors is in front."""
        if _has_surface_tilt(surface):
            raise _surface_tilt_error(surface)
        odd = self.mirrors_passed % 2 == 1
        if odd:
            self._turn_back(surface)
        file_thickness = surface.thickness_mm
        if not is_last:
            surface.thickness_mm = self._forward(file_thickness, self.mirrors_passed, surface)
        surface.thickness_changed = odd and not is_last and file_thickness != 0.0
        self.kept.append(surface)
        self.waiting.clear()

    def _forward(self, thickness: float, mirrors_passed: int, surface: _Surface) -> float:
        """A file thickness as distance along the path, refusing one that goes backwards."""
        along_path = -thickness if mirrors_passed % 2 == 1 else thickness
        if along_path < -ZERO_TOLERANCE:
            if mirrors_passed % 2 == 1:
                position = (
                    f"after {mirrors_passed} fold mirror(s), where Zemax counts distance backwards"
                )
            else:
                position = "before any fold mirror, or after an even number of them"
            raise ZmxImportError(
                f"Surface {surface.number} has a thickness of {thickness:g} mm {position}: it "
                "would put the next surface behind it, which RayCrafter cannot represent."
            )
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
        index = self._skip_null_breaks(
            start + 1, f"between the break at surface {first.number} and its mirror"
        )
        resting_galvo = self._resting_galvo_break(start)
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
        glass_before = self.kept[-1].glass
        if glass_before is not None:
            raise ZmxImportError(
                f"The mirror at surface {mirror.number} is inside glass ({glass_before}); "
                "RayCrafter fold mirrors are in air."
            )
        index = self._skip_null_breaks(
            index + 1, f"between the mirror at surface {mirror.number} and its second break"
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
        self.folds.append(fold)
        self.waiting.append(fold)
        self.mirrors_passed += 1
        # The thickness after the second break is along the path of the mirror's other side.
        self._add_thickness(second, self.mirrors_passed)
        return index + 1

    def _galvo_position_problem(self) -> str | None:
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
        if start + 4 >= len(surfaces) or self._galvo_position_problem() is not None:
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
        problem = self._galvo_position_problem()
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
                f"The mirror at surface {number} is curved (a powered mirror); RayCrafter "
                "fold mirrors are flat."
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
        incidence, turn = _incidence_and_turn(tilt_x, tilt_y, self.mirrors_passed, first.number)
        fold = ZmxFold(
            file_surface_number=first.number,
            mirror_surface_number=mirror.number,
            incidence_deg=incidence,
            turn_deg=turn,
            shape=None,
            label=mirror.comment,
        )
        _read_outline(fold, mirror, tilts_about_x=abs(tilt_x) > ZERO_TOLERANCE)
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


# --------------------------------------------------------------------------- the geometry


def _incidence_and_turn(
    tilt_x_deg: float, tilt_y_deg: float, mirrors_passed: int, surface_number: int
) -> tuple[float, float]:
    """The angle of incidence and turn direction (degrees) of a mirror from the file's tilt.

    See the module docstring for the conventions. ``mirrors_passed`` is how many fold mirrors
    are in front of this one.
    """
    if abs(tilt_x_deg) > ZERO_TOLERANCE:
        angle = math.radians(tilt_x_deg)
        axis_in_zemax = (0.0, -math.sin(angle), math.cos(angle))  # R_x(angle) applied to z
    else:
        angle = math.radians(tilt_y_deg)
        axis_in_zemax = (math.sin(angle), 0.0, math.cos(angle))  # R_y(angle) applied to z
    sign = -1.0 if mirrors_passed % 2 == 1 else 1.0  # Zemax's z points back after a fold
    normal = [axis_in_zemax[0], axis_in_zemax[1], sign * axis_in_zemax[2]]
    if normal[2] > 0.0:
        normal = [-component for component in normal]
    if abs(normal[2]) <= ZERO_TOLERANCE:
        raise ZmxImportError(
            f"The fold at surface {surface_number} is tilted by 90 degrees: the light would "
            "graze the mirror."
        )
    incidence = round(math.degrees(math.acos(-normal[2])), ANGLE_DIGITS)
    lowest, highest = INCIDENCE_RANGE_DEG
    if not lowest <= incidence <= highest:
        raise ZmxImportError(
            f"The fold at surface {surface_number} has an angle of incidence of {incidence:g} "
            f"degrees; RayCrafter handles {lowest:g} to {highest:g}."
        )
    turn = round(math.degrees(math.atan2(normal[1], normal[0])), ANGLE_DIGITS) % 360.0
    return incidence, turn


# ----------------------------------------------------------------------------- the outline


def _read_outline(fold: ZmxFold, mirror: _Surface, tilts_about_x: bool) -> None:
    """Set the fold's shape and size from the mirror's aperture lines, with notes.

    The preference is SQAP (rectangle), ELAP (ellipse), CLAP or FLAP (round, by the outer
    radius), then DIAM (round: Zemax draws the surface that big but does not block there).
    The aperture's x and y are the mirror's own axes: for a tilt about x, x runs across the
    tilt and y along it; for a tilt about y, the other way round.

    An aperture centred off the axis (OBDC) cannot be reproduced, as the outlines are centred.
    A rectangle or a circle is made smaller, so that it lies inside the file's aperture and
    the note says so; an ellipse is refused. An ELAP that is not the ratio of our ellipse
    (along the tilt / across it = sqrt(2) within 1%) is replaced by the largest of the ellipse
    of our ratio, a circle and a rectangle that fits inside it (by area), with a note.
    """

    def across_along(first: float, second: float) -> tuple[float, float]:
        return (first, second) if tilts_about_x else (second, first)

    obdc = mirror.words("OBDC")
    offset_x = _number(obdc[1]) if obdc and len(obdc) > 1 else 0.0
    offset_y = _number(obdc[2]) if obdc and len(obdc) > 2 else 0.0
    is_off_centre = abs(offset_x) > ZERO_TOLERANCE or abs(offset_y) > ZERO_TOLERANCE
    offset_across, offset_along = across_along(abs(offset_x), abs(offset_y))
    name = fold.description

    def off_centre_note(what: str) -> str:
        return (
            f"{name} has its aperture centred {offset_x:g}, {offset_y:g} mm off the axis; "
            f"RayCrafter mirrors are centred, so {what} inside it was used."
        )

    square = mirror.words("SQAP")
    ellipse = mirror.words("ELAP")
    clear = mirror.words("CLAP") or mirror.words("FLAP")
    semi_diameter = mirror.number_after("DIAM")
    if square and len(square) > 2:
        across, along = across_along(_number(square[1]), _number(square[2]))
        if is_off_centre:
            across, along = across - offset_across, along - offset_along
            if across <= 0.0 or along <= 0.0:
                raise ZmxImportError(
                    f"{name} has an off-centre rectangular aperture that does not reach the axis."
                )
            fold.notes.append(off_centre_note("the largest centred rectangle"))
        fold.shape = MirrorShape.RECTANGLE
        fold.width_mm, fold.length_mm = 2.0 * across, 2.0 * along
    elif ellipse and len(ellipse) > 2:
        if is_off_centre:
            raise ZmxImportError(
                f"{name} has an off-centre elliptical aperture, which RayCrafter cannot reproduce."
            )
        across, along = across_along(_number(ellipse[1]), _number(ellipse[2]))
        _set_elliptical_outline(fold, across, along)
    elif clear and len(clear) > 2 and _number(clear[2]) > 0.0:
        radius = _number(clear[2])
        if is_off_centre:
            radius -= math.hypot(offset_x, offset_y)
            if radius <= 0.0:
                raise ZmxImportError(
                    f"{name} has an off-centre round aperture that does not reach the axis."
                )
            fold.notes.append(off_centre_note("the largest centred circle"))
        fold.shape, fold.diameter_mm = MirrorShape.ROUND, 2.0 * radius
    elif semi_diameter > 0.0:
        fold.shape, fold.diameter_mm = MirrorShape.ROUND, 2.0 * semi_diameter
        fold.drawn_only = True  # the caller adds the note, once it knows what the rays need
    # else: no usable size; the caller makes it from the file's rays.


def _set_elliptical_outline(fold: ZmxFold, across: float, along: float) -> None:
    """Our ellipse if the ELAP has its ratio, else the largest of ours that fits inside it."""
    stretch = math.sqrt(2.0)
    if across > 0.0 and abs(along / across / stretch - 1.0) <= ELLIPSE_RATIO_TOLERANCE:
        fold.shape, fold.diameter_mm = MirrorShape.ELLIPSE, 2.0 * across
        return
    # Candidates inside an ellipse with semi-axes (across, along), by area; all are centred.
    ellipse_minor = min(across, along / stretch)  # semi-minor axis of our ellipse
    candidates = [
        (math.pi * stretch * ellipse_minor**2, MirrorShape.ELLIPSE, "ellipse"),
        (math.pi * min(across, along) ** 2, MirrorShape.ROUND, "circle"),
        (2.0 * across * along, MirrorShape.RECTANGLE, "rectangle"),
    ]
    _, shape, word = max(candidates, key=lambda candidate: candidate[0])
    if shape == MirrorShape.ELLIPSE:
        fold.diameter_mm = 2.0 * ellipse_minor
    elif shape == MirrorShape.ROUND:
        fold.diameter_mm = 2.0 * min(across, along)
    else:
        fold.width_mm, fold.length_mm = math.sqrt(2.0) * across, math.sqrt(2.0) * along
    fold.shape = shape
    fold.notes.append(
        f"{fold.description} has an elliptical aperture {2 * across:g} x {2 * along:g} mm "
        f"(across x along the tilt). RayCrafter has no such outline, so the largest {word} that "
        "fits inside it was used."
    )
