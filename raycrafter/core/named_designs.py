"""Named designs: whole benches kept under a name, to switch between and compare (#81).

A project can hold several variants of a design, e.g. a microscope with singlets and the
same one with achromats. Each ``NamedDesign`` is a complete bench with a name and a note.
They are kept beside the bench (``OpticalModel.named_designs``), not inside it: the bench
is what is being edited, and a named design is a copy of a bench taken when the user asked.
So undo, which takes copies of the bench, does not change them.

Which design the bench is (``current_design``) is not stored: it is the one the bench
matches. When the bench has been edited since, it is the one last chosen, and it shows as
edited. The lessons (#92) use the same idea: each step is a named design.

A named design keeps no record of a Zemax import (``OpticalState.imported_from``); that
record belongs to the project, and stays with the bench when another design is chosen.

It has no Qt code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

from raycrafter.core.history import same_design
from raycrafter.core.state import OpticalState

MAX_NAME_LENGTH = 60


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


def update_design(designs: list[NamedDesign], name: str, state: OpticalState) -> None:
    """Replace a design's bench with a copy of ``state``; its name and note stay.

    Raises
    ------
    ValueError
        If there is no such design.
    """
    find(designs, name).state = kept_copy(state)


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
    return chosen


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
