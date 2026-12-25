"""The configurations of a Zemax file, and importing the one the user chooses (#524).

A Zemax file may hold several configurations: the zoom positions of a zoom lens, the focus of
a camera lens at two distances, a scanning mirror's angles. Its multi-configuration editor
follows ``MNUM <count> <active>``, one line per operand and configuration::

    THIC   8   2 1.161000000000E+01 0 0 0 1 1 ...

that is, the operand, its first argument (a surface, field or wavelength number), the
configuration (from 1), the value and the operand's further words (for ``PRAM`` the parameter
number is the sixth word). ``read_configurations`` reads them; ``zmx_galvo`` and
``zmx_scanner`` read a scan from the same rows (``configuration_rows``).

The file's surfaces, fields and wavelengths are saved as they are in the active configuration.
A RayCrafter design is one system, so an import takes one configuration: by default the active
one, and the file's text is used as it is. ``with_configuration`` gives the text of another,
with the editor's values for it written into the surfaces and the system data, before anything
else reads the text. It writes these operands:

====== ==============================================================
THIC   a surface's thickness (``DISZ``), and those that pick it up
CRVT   its curvature (``CURV``), and those that pick it up
CONN   its conic constant (``CONI``), and those that pick it up
GLSS   its glass (``GLAS``; no name is air), and those that pick it up
MIND   the index of its model glass (``GLAS ___BLANK``)
MABB   the Abbe number of its model glass
SDIA   its semi-diameter (``DIAM``), and those that pick it up
PRAM   one of its parameters (``PARM``: a coordinate break's decentre or tilt), and those
       that pick it up
APER   the system aperture's value (``ENPD``, ``FNUM`` or ``OBNA``)
XFIE   a field's x value (``XFLN``)
YFIE   a field's y value (``YFLN``)
WAVE   a wavelength (``WAVM``)
====== ==============================================================

Any other operand whose value differs from the active configuration's is left as the active
configuration has it, and a note names it. ``MOFF`` rows (an unused row) are skipped.

A file whose configurations do nothing but turn the coordinate breaks beside a mirror (``PRAM``
tilts) is a scan: RayCrafter imports all of it as a scanning mirror's angles (``zmx_galvo``,
``zmx_scanner``), so no single configuration can be chosen (``ZmxConfigurations.is_scan``). A
turned plate or lens, or a coefficient of an asphere (also ``PRAM``), is not one.

Text in, text out: no Qt, no Optiland.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from raycrafter.core.zmx_errors import ZmxImportError

# A row of Zemax's multi-configuration editor: operand, first argument, configuration, value...
_CONFIGURATION_ROW = re.compile(r"^([A-Z][A-Z0-9]{3})\s+(-?\d+)\s+(\d+)\s+(\S+)(.*)$")

# Zemax treats a thickness of 1e10 or more as infinite.
_INFINITE_THICKNESS_MM = 1e10

# A coordinate break's tilt parameters (about x and about y): a scan turns these.
_TILT_PARAMETERS = (3, 4)

# The operand of an unused row.
_UNUSED_ROW = "MOFF"

# The operands ``with_configuration`` writes into a surface: the surface line's keyword, the
# word that holds the value, and the line to add if the surface has none.
_SURFACE_OPERANDS = {
    "THIC": ("DISZ", 1, "DISZ {value}"),
    "CRVT": ("CURV", 1, "CURV {value} 0 0 0 0"),
    "CONN": ("CONI", 1, "CONI {value}"),
    "SDIA": ("DIAM", 1, 'DIAM {value} 1 0 0 1 ""'),
}

# The system lines that hold the aperture's value, by aperture type.
_APERTURE_LINES = ("ENPD", "FNUM", "OBNA")

# The words of a model glass's line (GLAS ___BLANK 1 0 <index> <Abbe number> ...).
_MODEL_GLASS = "___BLANK"
_MODEL_GLASS_WORDS = {"MIND": 4, "MABB": 5}


@dataclass(frozen=True)
class ConfigurationRow:
    """One row of the multi-configuration editor.

    Attributes
    ----------
    operand : str
        The operand, e.g. ``"THIC"``.
    first_number : int
        Its first argument: a surface, field or wavelength number (0 where there is none).
    configuration : int
        The configuration the value is for (from 1).
    value_text : str
        The value as the file has it (a number, or a glass name).
    second_number : int
        The sixth word as a number (``PRAM``'s parameter number), or -1.
    """

    operand: str
    first_number: int
    configuration: int
    value_text: str
    second_number: int

    @property
    def value(self) -> float:
        """The value as a number; NaN if it is not one (a glass name, say)."""
        try:
            return float(self.value_text)
        except ValueError:
            return math.nan

    @property
    def target(self) -> tuple[str, int, int]:
        """What the row sets: the operand and its arguments, the same in every configuration."""
        return self.operand, self.first_number, self.second_number


@dataclass(frozen=True)
class ZmxConfigurations:
    """A file's configurations.

    Attributes
    ----------
    count : int
        How many there are (1 if the file has no editor).
    active : int
        The one the file's surfaces are saved in (from 1).
    rows : tuple of ConfigurationRow
        The editor's rows.
    mirror_breaks : frozenset of int
        The surface numbers of the coordinate breaks beside a mirror.
    """

    count: int
    active: int
    rows: tuple[ConfigurationRow, ...]
    mirror_breaks: frozenset[int] = frozenset()

    @property
    def is_scan(self) -> bool:
        """True if the configurations only turn coordinate breaks beside a mirror: a scanning
        mirror's angles, which RayCrafter imports all together (``zmx_galvo``, ``zmx_scanner``).
        Unused rows (``MOFF``) do not count."""
        used = [row for row in self.rows if row.operand != _UNUSED_ROW]
        return bool(used) and all(
            row.operand == "PRAM"
            and row.second_number in _TILT_PARAMETERS
            and row.first_number in self.mirror_breaks
            for row in used
        )

    @property
    def can_choose(self) -> bool:
        """True if the user can choose which configuration to import: there are several, and
        they are not a scan."""
        return self.count > 1 and not self.is_scan

    def values_of(self, configuration: int) -> dict[tuple[str, int, int], ConfigurationRow]:
        """Each row of this configuration, by what it sets (``ConfigurationRow.target``)."""
        return {row.target: row for row in self.rows if row.configuration == configuration}


def read_configurations(text: str) -> ZmxConfigurations:
    """The file's configurations: how many, the active one and the editor's rows.

    The rows are the lines after ``MNUM``, up to the first that is not one.
    """
    count = 1
    active = 1
    rows: list[ConfigurationRow] = []
    in_editor = False
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "MNUM" and len(words) > 1:
            try:
                count = int(words[1])
            except ValueError:
                return ZmxConfigurations(1, 1, ())
            if len(words) > 2 and words[2].isdigit():
                active = min(max(int(words[2]), 1), max(count, 1))
            in_editor = True
            continue
        if not in_editor:
            continue
        match = _CONFIGURATION_ROW.match(line.strip())
        if match is None:
            break  # the end of the editor's rows
        extra = match.group(5).split()
        second = int(extra[1]) if len(extra) > 1 and extra[1].lstrip("-").isdigit() else -1
        rows.append(
            ConfigurationRow(
                operand=match.group(1),
                first_number=int(match.group(2)),
                configuration=int(match.group(3)),
                value_text=match.group(4),
                second_number=second,
            )
        )
    return ZmxConfigurations(max(count, 1), active, tuple(rows), _breaks_beside_mirrors(text))


def _breaks_beside_mirrors(text: str) -> frozenset[int]:
    """The coordinate breaks whose nearest glass or mirror, before or after, is a mirror.

    Surfaces without a material (other breaks, dummy surfaces, a lens's back face) are passed
    over on the way to it.
    """
    kinds: list[tuple[int, str]] = []  # each surface's number and "break", its glass or ""
    for line in text.splitlines():
        words = line.split()
        if words[:1] == ["SURF"] and words[1:2] and words[1].isdigit():
            kinds.append((int(words[1]), ""))
        elif kinds and words[:2] == ["TYPE", "COORDBRK"]:
            kinds[-1] = (kinds[-1][0], "break")
        elif kinds and words[:1] == ["GLAS"] and len(words) > 1:
            kinds[-1] = (kinds[-1][0], words[1])

    beside = set()
    for ordered in (kinds, kinds[::-1]):
        nearest = ""
        for number, kind in ordered:
            if kind == "break":
                if nearest == "MIRROR":
                    beside.add(number)
            elif kind:
                nearest = kind
    return frozenset(beside)


def configuration_rows(text: str) -> tuple[int, list[tuple[str, int, int, float, int]]]:
    """The number of configurations and the editor's rows, each as (operand, first argument,
    configuration, value, sixth word as a number or -1), as ``zmx_galvo`` and ``zmx_scanner``
    read a scan.

    A row whose value is not a number (a glass name, say) has the value NaN, so that it still
    counts as something the configurations change.
    """
    configurations = read_configurations(text)
    rows = [
        (row.operand, row.first_number, row.configuration, row.value, row.second_number)
        for row in configurations.rows
    ]
    return configurations.count, rows


def with_configuration(text: str, configuration: int | None) -> tuple[str, list[str]]:
    """The file's text in one of its configurations, and the notes to show the user.

    Parameters
    ----------
    text : str
        The file's text.
    configuration : int or None
        The configuration to import (from 1); None for the active one.

    Returns
    -------
    str
        The text: unchanged for the active configuration, else with that configuration's
        values written in (module docstring) and ``MNUM`` naming it as the active one.
    list of str
        The note that only one configuration was imported, and on any operand that could not be
        written. Empty for a file of one configuration. (``load_zmx`` drops it for a scan,
        which its import describes itself.)

    Raises
    ------
    ZmxImportError
        If the file has no such configuration, or its configurations are a scan and another
        than the active one is asked for.
    """
    configurations = read_configurations(text)
    chosen = configurations.active if configuration is None else configuration
    if not 1 <= chosen <= configurations.count:
        raise ZmxImportError(
            f"The file has {_count_text(configurations.count)}; there is no configuration {chosen}."
        )
    if configurations.count <= 1:
        return text, []
    if configurations.is_scan and chosen != configurations.active:
        raise ZmxImportError(
            "The file's configurations turn a scanning mirror, and RayCrafter imports them "
            "all as its scan; no single configuration can be chosen."
        )
    if chosen == configurations.active:
        note = (
            f"The file has {configurations.count} configurations. Only configuration {chosen}, "
            "the one its surfaces are saved in, was imported."
        )
        return text, [note]

    notes = [
        f"The file has {configurations.count} configurations. Only configuration {chosen} was "
        f"imported (its surfaces are saved in configuration {configurations.active})."
    ]
    # Here, not at the top: zmx_thickness_solves leads to zmx_scanner, which imports this module.
    from raycrafter.core.zmx_thickness_solves import with_thickness

    chosen_rows = configurations.values_of(chosen)
    # Thicknesses first, on the whole text: those that pick one up (PZUP) follow it.
    written_thicknesses = set()
    for target, row in chosen_rows.items():
        if row.operand == "THIC" and _is_finite_thickness(row):
            changed = with_thickness(text, row.first_number, row.value)
            if changed is not None:
                text = changed
                written_thicknesses.add(target)
    lines = text.splitlines()
    saved_lines = list(lines)
    active_values = configurations.values_of(configurations.active)
    left_as_saved: list[str] = []
    changed_rows: list[ConfigurationRow] = []
    for target, row in chosen_rows.items():
        if row.operand == _UNUSED_ROW:
            continue
        written = target in written_thicknesses or _write_row(lines, row)
        saved = active_values.get(target)
        differs = saved is None or saved.value_text != row.value_text
        if not written and differs:
            left_as_saved.append(_row_name(row))
        elif written and differs:
            changed_rows.append(row)
    not_followed = _follow_surface_pickups(
        lines, saved_lines, changed_rows, list(chosen_rows.values())
    )
    not_followed += _pickups_of_another_column(lines, changed_rows)
    # A coordinate break that picks up a parameter (PPAR), such as the break that undoes a fold's
    # tilt, follows it as a thickness does.
    for row in changed_rows:
        if row.operand == "PRAM" and row.second_number >= 0:
            _follow_parameter(lines, row.first_number, row.second_number, row.value)
    _set_active(lines, configurations.count, chosen)
    if left_as_saved:
        notes.append(
            f"Configuration {chosen} also changes {', '.join(left_as_saved)}, which RayCrafter "
            f"cannot set; these are as in configuration {configurations.active}."
        )
    notes += _not_followed_notes(not_followed, chosen, configurations.active)
    ending = "\n" if text.endswith("\n") else ""
    return "\n".join(lines) + ending, notes


# What another surface picks up of a surface, by the operand that changes it: the pickup's
# keyword, its solve word ("" for a pickup line of its own) and what the note calls it.
_PICKUPS_OF = {
    "CRVT": ("CURV", "4", "curvature"),
    "GLSS": ("GLAS", "2", "glass"),
    "MIND": ("GLAS", "2", "glass"),
    "MABB": ("GLAS", "2", "glass"),
    "CONN": ("PKUP", "", "conic constant"),
    "SDIA": ("DIAM", "2", "semi-diameter"),
}

# The operands whose first argument is a surface.
_SETS_A_SURFACE = {*_SURFACE_OPERANDS, *_MODEL_GLASS_WORDS, "GLSS", "PRAM"}

# How closely the saved values must obey a pickup before it is followed (relative).
_PICKUP_AGREEMENT = 1e-9


def _follow_parameter(lines: list[str], surface: int, parameter: int, value: float) -> None:
    """Set each parameter that picks up this one (``PPAR <parameter> <surface> <scale>
    <offset> [0]``, as ``zmx_unfold`` reads it), and those that pick those up, in turn."""
    waiting = [(surface, value)]
    done = {surface}
    while waiting:
        source, source_value = waiting.pop()
        current = None
        for line in lines:
            words = line.split()
            if words[:1] == ["SURF"] and not line[:1].isspace():
                current = int(words[1]) if len(words) > 1 and words[1].isdigit() else None
                continue
            if (
                current is None
                or current in done
                or len(words) < 5
                or words[:3] != ["PPAR", str(parameter), str(source)]
                or words[5:6] not in ([], ["0"])
            ):
                continue
            try:
                picked = float(words[3]) * source_value + float(words[4])
            except ValueError:
                continue
            _write_surface_word(
                lines,
                current,
                "PARM",
                2,
                repr(picked),
                f"PARM {parameter} {picked!r}",
                first_word=str(parameter),
            )
            done.add(current)
            waiting.append((current, picked))


def _pickups_of_another_column(lines: list[str], changed_rows: list[ConfigurationRow]) -> list[str]:
    """The thicknesses and parameters that pick up another column of a surface this configuration
    changes (``PZUP`` and ``PPAR`` whose last word is not 0), as the note names them: they are not
    followed, and which value they take is not known here."""
    changed = {str(row.first_number) for row in changed_rows if row.operand in _SETS_A_SURFACE}
    found = []
    current = None
    for line in lines:
        words = line.split()
        if words[:1] == ["SURF"] and not line[:1].isspace():
            current = words[1] if len(words) > 1 else None
        elif current is None:
            continue
        elif words[:1] == ["PZUP"] and words[1:2] and words[1] in changed:
            if words[4:5] not in ([], ["0"]):
                found.append(f"the thickness after surface {current}")
        elif words[:1] == ["PPAR"] and words[2:3] and words[2] in changed:
            if words[5:6] not in ([], ["0"]):
                found.append(f"parameter {words[1]} of surface {current}")
    return found


def _follow_surface_pickups(
    lines: list[str],
    saved_lines: list[str],
    changed_rows: list[ConfigurationRow],
    chosen_rows: list[ConfigurationRow],
) -> list[str]:
    """Give each curvature, conic constant, glass and semi-diameter picked up from a surface
    this configuration changes that surface's new value, and those that pick those up, in turn
    (#585).

    A pickup is followed only if the saved values obey it as it is read here, so that one of
    another form is left alone and named, never set wrongly. A value the configuration sets
    itself keeps its row's value.

    Returns
    -------
    list of str
        The values that were not followed, as the note names them, e.g. ``"the glass of
        surface 6"``.
    """
    set_by_a_row = {
        (_PICKUPS_OF[row.operand][2], row.first_number)
        for row in chosen_rows
        if row.operand in _PICKUPS_OF
    }
    not_followed: list[str] = []
    done: set[tuple[str, int]] = set()
    waiting = [
        (row.operand, row.first_number) for row in changed_rows if row.operand in _PICKUPS_OF
    ]
    while waiting:
        operand, source = waiting.pop(0)
        name = _PICKUPS_OF[operand][2]
        for surface in _surfaces_picking_up(lines, operand, source):
            if (name, surface) in done or (name, surface) in set_by_a_row:
                continue
            done.add((name, surface))
            if _picked_up(lines, saved_lines, operand, surface, source):
                waiting.append((operand, surface))
            else:
                not_followed.append(f"the {name} of surface {surface}")
    return not_followed


def _surfaces_picking_up(lines: list[str], operand: str, source: int) -> list[int]:
    """The surfaces that pick up from ``source`` what this operand sets."""
    keyword, solve, _ = _PICKUPS_OF[operand]
    surfaces: list[int] = []
    current = None
    for line in lines:
        words = line.split()
        if words[:1] == ["SURF"] and not line[:1].isspace():
            current = int(words[1]) if len(words) > 1 and words[1].isdigit() else None
            continue
        if solve:
            picks_up = words[:1] == [keyword] and words[2:4] == [solve, str(source)]
        else:
            picks_up = words[:2] == [keyword, str(source)]
        if picks_up and current is not None and current not in surfaces:
            surfaces.append(current)
    return surfaces


def _picked_up(
    lines: list[str], saved_lines: list[str], operand: str, surface: int, source: int
) -> bool:
    """Write into ``surface`` what it picks up from ``source``; False if it was left alone.

    ``CURV <value> 4 <surface> <scale> <column>`` and ``PKUP <surface> <scale> <column>`` (a
    conic constant's) are the scale times the other surface's own value (column 0).
    ``DIAM <value> 2 <surface> ...`` and ``GLAS <name> 2 <surface> ...`` are its value and glass.
    """
    if _PICKUPS_OF[operand][0] == "GLAS":
        if _glass_name(saved_lines, surface) != _glass_name(saved_lines, source):
            return False
        return _copy_glass(lines, surface, source)

    if operand == "CONN":
        keyword = "CONI"
        scale_words = (_surface_words(lines, surface, "PKUP") or [])[2:4]
    elif operand == "CRVT":
        keyword = "CURV"
        scale_words = (_surface_words(lines, surface, "CURV") or [])[4:6]
    else:
        keyword, scale_words = "DIAM", ["1", "0"]
    try:
        scale, column = float(scale_words[0]), float(scale_words[1])
        saved = _surface_number(saved_lines, surface, keyword)
        expected = scale * _surface_number(saved_lines, source, keyword)
        value = scale * _surface_number(lines, source, keyword)
    except (IndexError, ValueError):
        return False
    if column != 0 or not math.isclose(saved, expected, rel_tol=_PICKUP_AGREEMENT, abs_tol=1e-15):
        return False
    return _write_surface_word(lines, surface, keyword, 1, repr(value), f"{keyword} {value!r}")


def _surface_words(lines: list[str], surface: int, keyword: str) -> list[str] | None:
    """The words of a surface's first line with this keyword, or None."""
    start, end = _surface_block(lines, surface) or (0, 0)
    for line in lines[start:end]:
        words = line.split()
        if words[:1] == [keyword]:
            return words
    return None


def _surface_number(lines: list[str], surface: int, keyword: str) -> float:
    """The first number on a surface's line; 0 without one, as for a sphere's conic constant."""
    words = _surface_words(lines, surface, keyword)
    return 0.0 if words is None else float(words[1])


def _glass_name(lines: list[str], surface: int) -> str:
    """A surface's glass, empty for air: a line that picks up air holds Zemax's placeholder
    glass (``zmx_errors.without_air_pickups``), so it is followed to the surface it is from."""
    seen: set[int] = set()
    while surface not in seen:
        seen.add(surface)
        words = _surface_words(lines, surface, "GLAS")
        if words is None or len(words) < 2:
            return ""
        if words[1] != _MODEL_GLASS:
            return words[1]
        if words[2:3] != ["2"] or not words[3:4] or not words[3].isdigit():
            return " ".join(words[1:2] + words[4:6])
        surface = int(words[3])
    return _MODEL_GLASS


def _copy_glass(lines: list[str], surface: int, source: int) -> bool:
    """Give a surface the glass of the one it picks up, and keep the pickup. For air that is
    the placeholder glass Zemax writes, which ``without_air_pickups`` then takes out."""
    block = _surface_block(lines, surface)
    if block is None:
        return False
    words = _surface_words(lines, source, "GLAS") or ["GLAS", _MODEL_GLASS, "", "", "1.5", "40"]
    for index in range(*block):
        if lines[index].split()[:1] == ["GLAS"]:
            lines[index] = " ".join([f"  GLAS {words[1]} 2 {source}", *words[4:]])
            return True
    return False


def _not_followed_notes(not_followed: list[str], chosen: int, active: int) -> list[str]:
    """A warning naming the values that should have followed a surface this configuration
    changes, and have not."""
    if not not_followed:
        return []
    return [
        f"The result may be wrong: configuration {chosen} changes surfaces that others pick up "
        f"values from, and RayCrafter could not follow {', '.join(not_followed)}. These are as "
        f"in configuration {active}; compare them with Zemax."
    ]


def _is_finite_thickness(row: ConfigurationRow) -> bool:
    """True if a THIC row's value is a number Zemax does not take as infinite."""
    return math.isfinite(row.value) and abs(row.value) < _INFINITE_THICKNESS_MM


def _count_text(count: int) -> str:
    """'1 configuration' or 'N configurations'."""
    return "1 configuration" if count == 1 else f"{count} configurations"


def _row_name(row: ConfigurationRow) -> str:
    """How a note names an operand it could not write, e.g. ``FVCX 2``."""
    return f"{row.operand} {row.first_number}"


def _write_row(lines: list[str], row: ConfigurationRow) -> bool:
    """Write one row's value into the text's lines; False if it cannot be written."""
    value = row.value
    if row.operand == "GLSS":
        return _write_glass(lines, row.first_number, row.value_text.strip('"'))
    if not math.isfinite(value):
        return False
    if row.operand in _SURFACE_OPERANDS:
        keyword, word, new_line = _SURFACE_OPERANDS[row.operand]
        value_text = row.value_text
        if row.operand == "THIC" and abs(value) >= _INFINITE_THICKNESS_MM:
            value_text = "INFINITY"
        return _write_surface_word(
            lines, row.first_number, keyword, word, value_text, new_line.format(value=value_text)
        )
    if row.operand == "PRAM":
        parameter = row.second_number
        if parameter < 0:
            return False
        return _write_surface_word(
            lines,
            row.first_number,
            "PARM",
            2,
            row.value_text,
            f"PARM {parameter} {row.value_text}",
            first_word=str(parameter),
        )
    if row.operand in _MODEL_GLASS_WORDS:
        return _write_model_glass(lines, row.first_number, _MODEL_GLASS_WORDS[row.operand], row)
    if row.operand == "APER":
        return any(_write_system_word(lines, name, 1, row.value_text) for name in _APERTURE_LINES)
    if row.operand in ("XFIE", "YFIE"):
        keyword = "XFLN" if row.operand == "XFIE" else "YFLN"
        return _write_system_word(lines, keyword, row.first_number, row.value_text)
    if row.operand == "WAVE":
        return _write_system_word(
            lines, "WAVM", 2, row.value_text, first_word=str(row.first_number)
        )
    return False


def _surface_block(lines: list[str], surface: int) -> tuple[int, int] | None:
    """The lines of a surface (from its ``SURF`` line to the next unindented line), or None."""
    start = None
    for index, line in enumerate(lines):
        words = line.split()
        if start is None:
            if words[:2] == ["SURF", str(surface)] and not line[:1].isspace():
                start = index
        elif line and not line[:1].isspace():
            return start, index
    return None if start is None else (start, len(lines))


def _write_surface_word(
    lines: list[str],
    surface: int,
    keyword: str,
    word: int,
    value_text: str,
    new_line: str,
    first_word: str | None = None,
) -> bool:
    """Set a word of a surface's line (the one whose second word is ``first_word``, if given),
    or add ``new_line`` to the surface if it has none. False if there is no such surface."""
    block = _surface_block(lines, surface)
    if block is None:
        return False
    start, end = block
    for index in range(start + 1, end):
        words = lines[index].split()
        if words[:1] == [keyword] and (first_word is None or words[1:2] == [first_word]):
            if len(words) <= word:
                return False
            lines[index] = _with_word(lines[index], word, value_text)
            return True
    lines.insert(start + 1, f"  {new_line}")
    return True


def _write_glass(lines: list[str], surface: int, name: str) -> bool:
    """Give a surface this glass (none for air). The index and Abbe number on the line are
    kept; RayCrafter's own data for the glass replace them (``zmx_optiland_text``)."""
    block = _surface_block(lines, surface)
    if block is None:
        return False
    start, end = block
    for index in range(start + 1, end):
        words = lines[index].split()
        if words[:1] == ["GLAS"]:
            if not name:
                del lines[index]
            elif len(words) > 3 and words[1] == _MODEL_GLASS:
                # A model glass's line has its own flags: a catalogue glass's starts afresh.
                rest = " ".join(words[4:]) or "1.5 50 0 0 0 0 0 0"
                lines[index] = f"  GLAS {name} 0 0 {rest}"
            else:
                lines[index] = _with_word(lines[index], 1, name)
            return True
    if name:
        lines.insert(start + 1, f"  GLAS {name} 0 0 1.5 50 0 0 0 0 0 0")
    return True


def _write_model_glass(lines: list[str], surface: int, word: int, row: ConfigurationRow) -> bool:
    """Set a model glass's index or Abbe number; False if the surface has no model glass."""
    block = _surface_block(lines, surface)
    if block is None:
        return False
    start, end = block
    for index in range(start + 1, end):
        words = lines[index].split()
        if words[:2] == ["GLAS", _MODEL_GLASS] and len(words) > word:
            lines[index] = _with_word(lines[index], word, row.value_text)
            return True
    return False


def _write_system_word(
    lines: list[str], keyword: str, word: int, value_text: str, first_word: str | None = None
) -> bool:
    """Set a word of a system line (before the first surface); False if there is none."""
    for index, line in enumerate(lines):
        words = line.split()
        if words[:1] == ["SURF"]:
            return False
        if words[:1] == [keyword] and (first_word is None or words[1:2] == [first_word]):
            if len(words) <= word:
                return False
            lines[index] = _with_word(line, word, value_text)
            return True
    return False


def _set_active(lines: list[str], count: int, configuration: int) -> None:
    """Make the ``MNUM`` line name this configuration as the active one."""
    for index, line in enumerate(lines):
        if line.split()[:1] == ["MNUM"]:
            lines[index] = f"MNUM {count} {configuration}"
            return


def _with_word(line: str, word: int, new_text: str) -> str:
    """The line with its word ``word`` (from 0) replaced, the spacing and the rest kept."""
    spans = [match.span() for match in re.finditer(r"\S+", line)]
    start, end = spans[word]
    return line[:start] + new_text + line[end:]
