"""Named designs: whole benches kept under a name, to switch between and compare (#81).

A project can hold several variants of a design, e.g. a microscope with singlets and the
same one with achromats. Each ``NamedDesign`` is a complete bench with a name and a note.
They are kept beside the bench (``OpticalModel.named_designs``), not inside it: the bench
is what is being edited. The design on the bench (``current_design``, the one last chosen or
kept) takes the bench's changes when it is left for another and when the project is saved, so
switching never loses or asks about anything. Until then it stays as it was, so that the
changed bench can be kept as a new design beside it. Comparisons show it as the bench has it
(``with_bench``). Undo takes copies of the bench only.

Which design is on the bench is not stored: after opening a project it is the one the bench
matches. The lessons (#92) use named designs too: each step is one, restored when shown.

A named design keeps no record of a Zemax import (``OpticalState.imported_from``); that
record belongs to the project, and stays with the bench when another design is chosen.

It has no Qt code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.history import same_design
from raycrafter.core.state import AnyField, BeamField, OpticalState

MAX_NAME_LENGTH = 60
POSITION_TOLERANCE = 1e-6  # degrees or mm: fields this close are at the same place


@dataclass
class NamedDesign:
    """A bench kept under a name.

    Attributes
    ----------
    name : str
        Unique in its list, e.g. "Achromats".
    note : str
        What is special about it, in the user's words; may be empty.
    state : OpticalState
        The bench, with no import record.
    """

    name: str
    note: str
    state: OpticalState


def kept_copy(state: OpticalState) -> OpticalState:
    """A copy of the bench to keep in a named design: without the import record."""
    return copy.deepcopy(replace(state, imported_from=None))


def checked_name(designs: list[NamedDesign], name: str, keep: str | None = None) -> str:
    """The name with spaces trimmed, if it can be given to a design.

    ``keep`` is the name of the design being renamed, which may keep its own name.

    Raises
    ------
    ValueError
        If the name is empty, too long, or already another design's.
    """
    name = name.strip()
    if not name:
        raise ValueError("A design needs a name")
    if len(name) > MAX_NAME_LENGTH:
        raise ValueError(f"A design's name can have at most {MAX_NAME_LENGTH} characters")
    if name != keep and any(design.name == name for design in designs):
        raise ValueError(f"There is already a design called {name!r}")
    return name


def find(designs: list[NamedDesign], name: str) -> NamedDesign:
    """The design called ``name``.

    Raises
    ------
    ValueError
        If there is none.
    """
    for design in designs:
        if design.name == name:
            return design
    raise ValueError(f"There is no design called {name!r}")


def suggested_name(designs: list[NamedDesign]) -> str:
    """A name no design has yet: "Design 1", "Design 2", ..."""
    names = {design.name for design in designs}
    number = len(designs) + 1
    while f"Design {number}" in names:
        number += 1
    return f"Design {number}"


def add_design(
    designs: list[NamedDesign], state: OpticalState, name: str, note: str = ""
) -> NamedDesign:
    """Keep a copy of the bench under a new name, at the end of the list, and return it.

    Raises
    ------
    ValueError
        As ``checked_name``; nothing is changed then.
    """
    design = NamedDesign(checked_name(designs, name), note.strip(), kept_copy(state))
    designs.append(design)
    return design


def keep_version(designs: list[NamedDesign], design: NamedDesign) -> str:
    """Add a design to the list, and return the name it has there: with a number behind it if
    another has its name. The one in the list is used if it is the same design."""
    name, number = design.name, 1
    while any(each.name == name for each in designs):
        if same_design(find(designs, name).state, kept_copy(design.state)):
            return name
        number += 1
        name = f"{design.name} {number}"
    return add_design(designs, design.state, name, design.note).name


def update_design(designs: list[NamedDesign], name: str, state: OpticalState) -> None:
    """Replace a design's bench with a copy of ``state``; its name and note stay.

    Raises
    ------
    ValueError
        If there is no such design.
    """
    find(designs, name).state = kept_copy(state)


def with_bench(
    designs: list[NamedDesign], name: str | None, bench: OpticalState
) -> list[NamedDesign]:
    """The designs with the one called ``name`` as the bench has it now; the list and its
    designs are not changed."""
    return [
        NamedDesign(design.name, design.note, kept_copy(bench)) if design.name == name else design
        for design in designs
    ]


def keep_bench(designs: list[NamedDesign], name: str | None, bench: OpticalState) -> None:
    """Keep the bench in the design called ``name``, if there is one and it differs (as undo
    judges it)."""
    for design in designs:
        if design.name == name and not same_design(
            replace(bench, imported_from=None), design.state
        ):
            design.state = kept_copy(bench)


def only_switched(
    designs: list[NamedDesign], name: str | None, bench: OpticalState, saved_bench: OpticalState
) -> bool:
    """True if all that was done since ``saved_bench`` was to put design ``name`` on the bench: it is
    as it was kept, and so is the saved bench in one of ``designs``, so nothing would be lost."""
    return (
        bench.imported_from == saved_bench.imported_from
        and name is not None
        and matching_design(designs, bench, preferred=name) == name
        and matching_design(designs, saved_bench) is not None
    )


def edit_design(designs: list[NamedDesign], name: str, new_name: str, note: str) -> None:
    """Rename a design and change its note.

    Raises
    ------
    ValueError
        If there is no such design, or the new name cannot be used (``checked_name``).
    """
    design = find(designs, name)
    design.name = checked_name(designs, new_name, keep=name)
    design.note = note.strip()


def remove_design(designs: list[NamedDesign], name: str) -> None:
    """Take a design out of the list; the bench is not changed.

    Raises
    ------
    ValueError
        If there is no such design.
    """
    designs.remove(find(designs, name))


def design_to_show_after_deleting(
    designs: list[NamedDesign], name: str, recently_shown: list[str]
) -> str | None:
    """The design to put on the bench once design ``name`` is deleted.

    The one shown most recently before it (``recently_shown``, oldest first); if none of those
    is left, the next one in the list, going round to the first. None if there is no other.

    Raises
    ------
    ValueError
        If there is no design called ``name``.
    """
    position = designs.index(find(designs, name))
    others = [design.name for design in designs[position + 1 :] + designs[:position]]
    for shown in reversed(recently_shown):
        if shown in others:
            return shown
    return others[0] if others else None


def empty_bench(bench: OpticalState) -> OpticalState:
    """An empty bench with ``bench``'s import record, which belongs to the project: what is
    shown when the last design is deleted."""
    return OpticalState(imported_from=bench.imported_from)


def design_for_bench(designs: list[NamedDesign], name: str, bench: OpticalState) -> OpticalState:
    """The bench that choosing design ``name`` gives: a copy of it, with the bench's import
    record (which belongs to the project).

    Raises
    ------
    ValueError
        If there is no such design.
    """
    chosen = copy.deepcopy(find(designs, name).state)
    chosen.imported_from = bench.imported_from
    chosen.selected_field_index = equivalent_field_index(bench, chosen)
    return chosen


def _field_position(light: AnyField) -> tuple[float, ...]:
    """Where a field is: a beam's angles, or an object point's heights."""
    if isinstance(light, BeamField):
        return (light.angle_deg, light.angle_x_deg)
    return (light.height_y_mm, light.height_x_mm)


def equivalent_field_index(old: OpticalState, new: OpticalState) -> int:
    """The number of the field of ``new`` that stands for ``old``'s selected one (#247).

    Switching designs keeps the user's chosen field, so that designs compare at the same field:
    the field of the same kind at the same angle (beams) or height (object points), at the
    nearest wavelength. With no such field, the field of the same number if both designs have
    as many fields, else 0.
    """
    count = len(new.fields)
    if not 0 <= old.selected_field_index < len(old.fields):
        return 0
    wanted = old.fields[old.selected_field_index]
    same_place = [
        number
        for number, light in enumerate(new.fields)
        if type(light) is type(wanted)
        and np.allclose(_field_position(light), _field_position(wanted), atol=POSITION_TOLERANCE)
    ]
    if same_place:
        return min(
            same_place,
            key=lambda number: abs(new.fields[number].wavelength_nm - wanted.wavelength_nm),
        )
    if len(old.fields) == count and old.selected_field_index < count:
        return old.selected_field_index
    return 0


def matching_design(
    designs: list[NamedDesign], bench: OpticalState, preferred: str | None = None
) -> str | None:
    """The name of a design the bench is the same as (as undo judges it), or None.

    If several are, ``preferred`` (e.g. the one last chosen) wins, else the first.
    """
    plain_bench = replace(bench, imported_from=None)  # a named design has no import record
    matches = [design.name for design in designs if same_design(plain_bench, design.state)]
    if preferred in matches:
        return preferred
    return matches[0] if matches else None
