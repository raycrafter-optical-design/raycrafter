"""Random sequences of edits of designs with a return pass (#588): after each, the way back is
the exact mirror image of the first pass, the ids are right and one undo takes the edit back.

An edit is asked of any element, on either pass. A second bench, which has only the light's first way
through, is given the same edit as it would be asked of the part itself (``on_first_pass``): what the
two make of the first pass must agree, so that no edit acts on the wrong element.
"""

from __future__ import annotations

import copy
import random

import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import return_pass_edits
from raycrafter.core.model import OpticalModel
from raycrafter.core.return_pass import layout
from raycrafter.core.state import OpticalState
from tests.return_pass_benches import (
    Edit,
    check_exact,
    is_close,
    part_ids,
    positions,
    random_double_pass,
    random_edit,
    snapshot,
    try_edit,
)

SEQUENCES = 24
EDITS_PER_SEQUENCE = 25


def ends_of_return_pass(state: OpticalState) -> tuple[int, int, int]:
    """The first element met twice, the mirror and the last return element (indices)."""
    (rule,) = state.return_passes
    mirror = state.element_index(rule.mirror_id)
    return mirror - rule.element_count, mirror, mirror + rule.element_count


def first_pass_bench(state: OpticalState) -> DesignTools:
    """The bench as if the light stopped at the mirror."""
    _first, mirror, _last = ends_of_return_pass(state)
    tools = DesignTools(OpticalModel(empty=True))
    alone = copy.deepcopy(state)
    alone.return_passes = []
    alone.elements = alone.elements[: mirror + 1]
    alone.elements[-1].locked_to_next = False
    alone.image_gap_locked = False
    alone.image_z = state.image_z + 1e5
    tools.model.state = alone
    return tools


def on_first_pass(edit: Edit, state: OpticalState) -> Edit | None:
    """The same edit asked of the part on its first pass; None if it is not of one there."""
    first, mirror, last = ends_of_return_pass(state)
    name, arguments = edit[0], dict(edit[1])
    if name == "make_assembly":
        low, high = arguments["first_element"], arguments["last_element"]
        if high <= mirror:
            return name, arguments
        if low >= mirror and high <= last:
            arguments["first_element"], arguments["last_element"] = (
                2 * mirror - high,
                2 * mirror - low,
            )
            return name, arguments
        return None
    if "element" not in arguments:
        return None
    index = arguments["element"]
    if name in ("set_gap", "lock_gap", "set_gap_medium"):
        if index == last and name == "set_gap_medium" and first > 0:
            arguments["element"] = first - 1
            return name, arguments
        if index >= last:
            return None
        if index >= mirror:
            arguments["element"] = 2 * mirror - index - 1
        return name, arguments
    if index > last or name in ("set_stop", "set_back_aperture"):
        return None
    if index > mirror:
        part = state.elements[2 * mirror - index]
        arguments["element"] = 2 * mirror - index
        if "front_z_mm" in arguments:
            arguments["front_z_mm"] = (
                2.0 * state.elements[mirror].z - arguments["front_z_mm"] - part.thickness
            )
        if "tilt_deg" in arguments and name == "set_plate_tilt":
            arguments["tilt_deg"] = -arguments["tilt_deg"]
        if arguments.get("turn_deg") is not None:
            arguments["turn_deg"] = (arguments["turn_deg"] + 180.0) % 360.0
        if name == "replace_lens":  # it goes in as seen on the way back
            return None
    return name, arguments


def is_still_in_parts(before: OpticalState, alone: OpticalState) -> bool:
    """True if on the bench of the first pass alone nothing changed places across the first element
    met twice or the mirror."""
    first, mirror, _last = ends_of_return_pass(before)
    outside = {each.element_id for each in before.elements[:first]}
    met_twice = {each.element_id for each in before.elements[first:mirror]}
    ids = [each.element_id for each in alone.elements]
    places_outside = [ids.index(each) for each in outside if each in ids]
    places_twice = [ids.index(each) for each in met_twice if each in ids]
    if ids[-1] != before.return_passes[0].mirror_id:
        return False
    return not places_outside or not places_twice or max(places_outside) < min(places_twice)


def describe_part(element: object) -> tuple:
    """What an edit may change of an element, but for its place."""
    values = {name: value for name, value in vars(element).items() if name != "z"}
    values["assembly_id"] = values["assembly_id"] is not None
    values.pop("locked_to_next")
    values.pop("element_id")
    return type(element), values


def check_first_pass(tools: DesignTools, alone: DesignTools, edit: Edit) -> None:
    """The edit did to the first pass what it does to a bench of the first pass alone."""
    state, expected = tools.model.state, alone.model.state
    count = len(expected.elements)
    assert is_close(positions(state)[:count], positions(expected)), edit
    for element, wanted in zip(state.elements, expected.elements):
        assert describe_part(element) == describe_part(wanted), edit


@pytest.mark.parametrize("seed", range(SEQUENCES))
def test_random_edits_keep_the_way_back_exact_and_undo(seed):
    rng = random.Random(seed)
    tools = random_double_pass(rng)
    model = tools.model
    check_exact(model.state)
    model.clear_undo_history()
    made = 0
    for _ in range(EDITS_PER_SEQUENCE):
        if not model.state.return_passes:
            break  # its mirror, or the last element met twice, was deleted
        before = copy.deepcopy(model.state)
        parts_before = part_ids(before)
        edit = random_edit(rng, before)
        asked = on_first_pass(edit, before)
        if edit[0] == "set_element_tolerances" and edit[1]["element"] == layout(before).mirror:
            asked = None  # only a mirror that sends the light back has a tolerance
        alone = first_pass_bench(before)
        refused_alone = try_edit(alone, asked) if asked is not None else None

        refusal = try_edit(tools, edit)
        if refusal is not None:
            assert snapshot(model.state) == snapshot(before), (edit, refusal)
            continue
        made += 1
        state = model.state
        check_exact(state)
        # A part that is still there is met again as the same return element.
        parts = part_ids(state)
        assert all(parts[part] == again for part, again in parts_before.items() if part in parts)
        if asked is not None and state.return_passes:
            assert refused_alone is None or edit[0] == "move_element", (edit, refused_alone)
            got_there = edit[0] != "move_element" or _reached(alone.model.state, before, asked)
            if got_there and is_still_in_parts(before, alone.model.state):
                # A drag stops where the way back meets what is behind it
                if edit[0] != "move_element" or not _was_stopped(state):
                    check_first_pass(tools, alone, edit)

        after = snapshot(state)
        model.record_undo_step()
        if model.history.can_undo:
            model.undo()
            if snapshot(model.state) != snapshot(before):
                assert _differ_only_in_what_undo_ignores(model.state, before), edit
            model.redo()
            assert snapshot(model.state) == after, edit
        model.clear_undo_history()
    assert made > 0


def _reached(alone: OpticalState, before: OpticalState, drag: Edit) -> bool:
    """True if a drag on the bench of the first pass alone took the element where it was asked to
    go, and not only as near as it could."""
    dragged = before.elements[drag[1]["element"]].element_id
    return abs(alone.elements[alone.element_index(dragged)].z - drag[1]["front_z_mm"]) < 1e-9


def _was_stopped(state: OpticalState) -> bool:
    """True if the last return element now touches what is behind it, or the image plane."""
    _first, _mirror, last = ends_of_return_pass(state)
    behind = state.elements[last + 1 :]
    next_z = behind[0].z if behind else state.image_z
    gap_mm = next_z - state.elements[last].back_z
    return gap_mm < 12.0


def _differ_only_in_what_undo_ignores(state: OpticalState, before: OpticalState) -> bool:
    """Undo makes no step of a tiny move of the image plane or the choice of a field."""
    return state == before


def test_a_design_without_a_return_pass_never_comes_near_it(monkeypatch):
    """The new code is asked nothing, so such a design is edited as it always was."""

    def not_here(*_args, **_kwargs):
        raise AssertionError("an ordinary design was edited as one with a return pass")

    monkeypatch.setattr(return_pass_edits, "edit", not_here)
    rng = random.Random(1)
    tools = DesignTools(OpticalModel(empty=True))
    for part in ("AC254-050-A", "LA1509-A"):
        tools.add_lens(part)
    for _ in range(80):
        try_edit(tools, random_edit(rng, tools.model.state))
    assert tools.model.state.elements and not tools.model.state.return_passes
