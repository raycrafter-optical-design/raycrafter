"""Parts made of several elements in one housing (#639): bought beam expanders and custom tunable lenses.

Each is a live instrument of a **sealed** kind (``InstrumentKind.is_sealed``): on the bench it is two or
more elements, and to whoever buys and mounts it, one part. This module says which elements are
one part, what it is called, which gaps can be set (none inside a part, but for the one that its
focus ring changes, ``InstrumentKind.focus_gap_input``), and keeps a part's inputs in step when a
search has set that gap. A cage cube is one part too, but not of this kind: its optic is put in by
the user.

It has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import replace

from raycrafter.core import instruments
from raycrafter.core.assemblies import assembly_indices
from raycrafter.core.state import AnyElement, Instrument, OpticalState


def sealed_indices(state: OpticalState, element_index: int) -> list[int] | None:
    """The elements of the sealed part that this one is in, left to right; None if it is in none."""
    assembly_id = instruments.instrument_id(state, element_index)
    if assembly_id is None:
        return None
    if not instruments.kind_of(state.instruments[assembly_id].kind).is_sealed:
        return None
    return assembly_indices(state, element_index)


def starts_inside(state: OpticalState, element_index: int) -> bool:
    """True if this element and the one in front of it are of one sealed part."""
    members = sealed_indices(state, element_index)
    return members is not None and element_index != members[0]


def is_gap_inside(state: OpticalState, element_index: int) -> bool:
    """True if the gap behind this element is inside a sealed part."""
    members = sealed_indices(state, element_index)
    return members is not None and element_index != members[-1]


def _focus_input(state: OpticalState, element_index: int) -> str | None:
    """The input of its part that changes the gap behind this element; None if none does."""
    if not is_gap_inside(state, element_index):
        return None
    instrument = instruments.instrument_of(state, element_index)
    return instruments.kind_of(instrument.kind).focus_gap_input


def is_gap_fixed(state: OpticalState, element_index: int) -> bool:
    """True if the gap behind this element cannot be set: it is inside a sealed part, and not what
    the part's focus changes."""
    return is_gap_inside(state, element_index) and _focus_input(state, element_index) is None


def parts(state: OpticalState) -> list[list[int]]:
    """The elements in order, those of one sealed part together."""
    found: list[list[int]] = []
    for index in range(len(state.elements)):
        if found and starts_inside(state, index):
            found[-1].append(index)
        else:
            found.append([index])
    return found


def elements_of_first(state: OpticalState, count: int) -> int:
    """How many elements the first ``count`` parts are made of."""
    return sum(len(part) for part in parts(state)[:count])


def part_number(state: OpticalState, element_index: int) -> int:
    """Which part an element is of, from 1, a sealed part counting once."""
    return sum(not starts_inside(state, index) for index in range(element_index + 1))


def catalogue_name(state: OpticalState, element_index: int) -> str:
    """What the sealed part of this element is sold as, or what it is, whatever the user calls it."""
    instrument = instruments.instrument_of(state, element_index)
    return instruments.kind_of(instrument.kind).default_name(instrument.inputs)


def part_name(state: OpticalState, element_index: int) -> str:
    """The name of the part an element is of: the sealed part's, or the element's own."""
    if sealed_indices(state, element_index) is None:
        return state.elements[element_index].name
    assembly_id = state.elements[element_index].assembly_id
    assert assembly_id is not None
    return instruments.instrument_name(state, assembly_id)


def kept_instruments(bench: OpticalState, elements: Sequence[AnyElement]) -> dict[int, Instrument]:
    """The sealed parts of a bench that are whole among these copies of its elements, by assembly."""
    kept = {}
    for assembly_id, instrument in bench.instruments.items():
        if not instruments.kind_of(instrument.kind).is_sealed:
            continue
        whole = sum(each.assembly_id == assembly_id for each in bench.elements)
        if sum(each.assembly_id == assembly_id for each in elements) == whole:
            kept[assembly_id] = copy.deepcopy(instrument)
    return kept


def lock_inside(state: OpticalState) -> None:
    """Lock the gaps inside the sealed parts, as they are on any bench."""
    for index, element in enumerate(state.elements):
        if is_gap_inside(state, index):
            element.locked_to_next = True


def with_focus_as_set(state: OpticalState, element_index: int) -> OpticalState:
    """A design in which a search has set the gap behind this element, with the inputs of the part
    whose focus that is brought in step; the design itself for any other gap.

    Raises
    ------
    ValueError
        If the part's focus does not go that far.
    """
    name = _focus_input(state, element_index)
    if name is None:
        return state
    instrument = instruments.instrument_of(state, element_index)
    kind = instruments.kind_of(instrument.kind)
    members = sealed_indices(state, element_index)
    assert members is not None
    built = kind.build(instrument.inputs)
    place = element_index - members[0]
    was_mm = built[place + 1].z - built[place].back_z
    is_mm = state.elements[element_index + 1].z - state.elements[element_index].back_z
    focus_mm = float(instrument.inputs[name]) + float(is_mm - was_mm)
    if kind.input_limits is not None:
        low_mm, high_mm = kind.input_limits(instrument.inputs)[name]
        if not low_mm <= focus_mm <= high_mm:
            raise ValueError(
                f"the {part_name(state, element_index)} would need a focus of {focus_mm:.2f} mm for "
                f"its light to leave parallel, and it goes from {low_mm:g} to {high_mm:g} mm"
            )
    assembly_id = state.elements[element_index].assembly_id
    assert assembly_id is not None
    focused = Instrument(instrument.kind, {**instrument.inputs, name: focus_mm})
    return replace(state, instruments={**state.instruments, assembly_id: focused})
