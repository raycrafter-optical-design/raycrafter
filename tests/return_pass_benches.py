"""Benches with a return pass (#588), random edits of them and what must hold after each: for the
return pass's tests.

``check_exact`` states the rule again from the elements themselves, without calling
``raycrafter.core.return_pass``, so that a slip there is not repeated here.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import fields

import numpy as np

from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import (
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

LENS_PARTS = ("AC254-050-A", "AC254-100-A", "LA1509-A", "LB1676-A", "LC1715-A")


def tools_for_empty_bench() -> DesignTools:
    """The tools of a new, empty design."""
    return DesignTools(OpticalModel(empty=True))


def relay_with_mirror(tools: DesignTools, behind: bool = True) -> int:
    """An iris, two lenses, a flat mirror at incidence 0 and, if asked, a lens behind it. Returns
    the mirror's index."""
    tools.add_aperture(diameter_mm=20.0)
    tools.add_lens("AC254-100-A")
    tools.add_lens("LA1509-A")
    tools.add_mirror(incidence_deg=0.0)
    if behind:
        tools.add_lens("AC254-050-A")
    tools.set_gap(0, 30.0)
    tools.set_gap(1, 40.0)
    tools.set_gap(2, 25.0)
    if behind:
        tools.set_gap(3, 60.0)
    return 3


def double_pass_bench(behind: bool = True) -> DesignTools:
    """``relay_with_mirror``, the light sent back through both lenses."""
    tools = tools_for_empty_bench()
    mirror = relay_with_mirror(tools, behind)
    tools.send_light_back(mirror)
    return tools


def positions(state: OpticalState) -> list[float]:
    """The z of every element (mm)."""
    return [element.z for element in state.elements]


def check_exact(state: OpticalState) -> None:
    """The way back is the exact mirror image of the first pass, with ids of its own."""
    ids = [element.element_id for element in state.elements]
    assert len(set(ids)) == len(ids)
    fronts = positions(state)
    assert all(back >= front - 1e-9 for front, back in zip(fronts, fronts[1:]))
    if not state.return_passes:
        return
    (rule,) = state.return_passes
    mirror = ids.index(rule.mirror_id)
    count = rule.element_count
    assert 1 <= count <= mirror and mirror + count < len(ids)
    flat = state.elements[mirror]
    assert isinstance(flat, PlacedMirror) and flat.incidence_deg == 0.0 and flat.radius_mm is None
    for step in range(1, count + 1):
        first, again = state.elements[mirror - step], state.elements[mirror + step]
        assert type(first) is type(again)
        assert again.z == 2.0 * flat.z - first.back_z
        differ = {"z", "element_id", "assembly_id", "is_stop", "is_back_aperture"}
        differ |= {"locked_to_next", "medium_after"}
        if isinstance(first, PlacedLens):
            same_from_behind = first.is_paraxial or first.window is not None
            assert again.flipped == (first.flipped if same_from_behind else not first.flipped)
            assert again.tilt_x_deg == -first.tilt_x_deg
            assert again.tilt_y_deg == -first.tilt_y_deg
            differ |= {"flipped", "tilt_x_deg", "tilt_y_deg"}
            if first.cube is not None:  # met from the other side, and its two ways change places
                assert abs(abs(again.cube.turn_deg - first.cube.turn_deg) - 180.0) < 1e-9
                assert (again.cube.turns, again.cube.turns_back) == (
                    first.cube.turns_back,
                    first.cube.turns,
                )
                if first.cube.turns != first.cube.turns_back:
                    assert step == count, "light comes back past a cube that sends it elsewhere"
                differ |= {"cube"}
        elif isinstance(first, PlacedMirror):
            assert abs(abs(again.turn_deg - first.turn_deg) - 180.0) < 1e-9
            assert again.offset_mm == -first.offset_mm
            corners = None if first.outline_mm is None else [(-u, -v) for u, v in first.outline_mm]
            assert corners == (again.outline_mm and list(again.outline_mm))
            differ |= {"turn_deg", "offset_mm", "outline_mm"}
        for each in fields(first):
            if each.name not in differ:
                assert getattr(first, each.name) == getattr(again, each.name), each.name
        assert again.assembly_id is None and not again.is_stop
        # Each gap on the way back is one of the first pass: its medium and its lock.
        assert state.medium_behind(mirror + step) == state.medium_behind(mirror - step - 1)
        if step < count:
            lock_in_front = state.elements[mirror - step - 1].locked_to_next
            assert again.locked_to_next == lock_in_front
    assert flat.locked_to_next == state.elements[mirror - 1].locked_to_next


def part_ids(state: OpticalState) -> dict[str, str]:
    """The id of each return element, by the id of the part it is on the first pass."""
    if not state.return_passes:
        return {}
    (rule,) = state.return_passes
    ids = [element.element_id for element in state.elements]
    mirror = ids.index(rule.mirror_id)
    return {ids[mirror - step]: ids[mirror + step] for step in range(1, rule.element_count + 1)}


def snapshot(state: OpticalState) -> tuple:
    """Everything of a design, ids included (which ``==`` leaves out), in a form to compare."""
    return (
        [element.element_id for element in state.elements],
        [(type(element), vars(element).copy()) for element in state.elements],
        {
            each.name: getattr(state, each.name)
            for each in fields(state)
            if each.name not in ("elements", "imported_from")
        },
    )


# ------------------------------------------------------------------------- random edits

Edit = tuple[str, dict]  # a tool's name and its arguments


def random_edit(rng: random.Random, state: OpticalState) -> Edit:
    """One edit a user might ask for of any element of this bench; it may well be refused."""
    count = len(state.elements)
    element = rng.randrange(count) if count else 0
    z = rng.uniform(5.0, state.image_z + 20.0)
    lens = rng.choice(LENS_PARTS)
    makers: list[Callable[[], Edit]] = [
        lambda: ("move_element", {"element": element, "front_z_mm": z}),
        lambda: ("move_element", {"element": element, "front_z_mm": _nearby(rng, state, element)}),
        lambda: (
            "move_element_to",
            {"element": element, "front_z_mm": _nearby(rng, state, element)},
        ),
        lambda: ("set_gap", {"element": element, "gap_mm": rng.uniform(0.0, 60.0)}),
        lambda: ("lock_gap", {"element": element, "locked": rng.random() < 0.4}),
        lambda: ("insert_lens", {"part_number": lens, "front_z_mm": z}),
        lambda: ("add_lens", {"part_number": lens}),
        lambda: (
            "add_paraxial_lens",
            {"focal_length_mm": rng.choice([-80.0, 60.0, 150.0]), "front_z_mm": z},
        ),
        lambda: (
            "add_aperture",
            {"front_z_mm": z, "diameter_mm": rng.choice([None, 8.0, 20.0])},
        ),
        lambda: ("insert_obstruction", {"z_mm": z, "diameter_mm": 2.0}),
        lambda: ("insert_mirror", {"z_mm": z, "turn_deg": rng.choice([0.0, 90.0])}),
        lambda: ("add_window", {"front_z_mm": z}),
        lambda: ("delete_element", {"element": element}),
        lambda: ("flip_lens", {"element": element}),
        lambda: ("replace_lens", {"element": element, "part_number": lens}),
        lambda: ("make_plossl", {"element": element}),
        lambda: (
            "make_assembly",
            {"first_element": element, "last_element": element + rng.choice([1, 2])},
        ),
        lambda: ("split_assembly", {"element": element}),
        lambda: ("flip_assembly", {"element": element}),
        lambda: ("set_plate_tilt", {"element": element, "tilt_deg": rng.uniform(-20.0, 20.0)}),
        lambda: ("set_mirror", {"element": element, "turn_deg": rng.choice([0.0, 90.0, 200.0])}),
        lambda: ("set_mirror", {"element": element, "incidence_deg": rng.choice([0.0, 30.0])}),
        lambda: ("set_aperture", {"element": element, "diameter_mm": rng.uniform(5.0, 25.0)}),
        lambda: ("set_gap_medium", {"element": element, "medium": rng.choice(["air", "WATER"])}),
        lambda: ("set_stop", {"element": element}),
        lambda: ("set_label", {"element": element, "label": rng.choice(["", "Relay lens"])}),
        lambda: ("set_back_aperture", {"element": element}),
        lambda: ("set_element_tolerances", {"element": element, "tilt_deg": 0.1}),
        lambda: ("set_image_z", {"image_z_mm": state.image_z + rng.uniform(-10.0, 30.0)}),
        lambda: ("lock_source_gap", {"locked": rng.random() < 0.5}),
        lambda: ("set_source_gap", {"gap_mm": rng.uniform(0.0, 120.0)}),
        lambda: ("set_source_z", {"source_z_mm": rng.uniform(0.0, 60.0)}),
        lambda: ("put_source_on_focus", {}),
    ]
    return rng.choice(makers)()


def _nearby(rng: random.Random, state: OpticalState, element: int) -> float:
    """A place not far from where an element is (mm)."""
    z = state.elements[element].z if state.elements else 50.0
    return max(0.0, z + rng.uniform(-25.0, 25.0))


def try_edit(tools: DesignTools, edit: Edit) -> str | None:
    """Make an edit; the reason if it was refused."""
    name, arguments = edit
    try:
        getattr(tools, name)(**arguments)
    except ValueError as refusal:
        return str(refusal)
    return None


def random_double_pass(rng: random.Random) -> DesignTools:
    """A random bench of lenses, stops, folds and plates with the light sent back."""
    tools = tools_for_empty_bench()
    for _ in range(rng.randrange(0, 3)):
        _add_random(rng, tools)
    first = len(tools.model.state.elements)
    for _ in range(rng.randrange(1, 4)):
        _add_random(rng, tools)
    tools.add_mirror(incidence_deg=0.0)
    mirror = len(tools.model.state.elements) - 1
    for _ in range(rng.randrange(0, 3)):
        _add_random(rng, tools)
    for index in range(len(tools.model.state.elements) - 1):
        try_edit(tools, ("set_gap", {"element": index, "gap_mm": rng.uniform(15.0, 60.0)}))
    tools.send_light_back(mirror, first)
    return tools


def _add_random(rng: random.Random, tools: DesignTools) -> None:
    """Put one more element behind the others."""
    kind = rng.randrange(8)
    if kind < 4:
        tools.add_lens(rng.choice(LENS_PARTS))
    elif kind == 4:
        tools.add_paraxial_lens(focal_length_mm=rng.choice([75.0, 200.0]))
    elif kind == 5:
        tools.add_aperture(diameter_mm=rng.choice([None, 15.0]))
    elif kind == 6:
        tools.add_mirror(turn_deg=rng.choice([0.0, 90.0]))
    else:
        tools.add_window()


def is_open_or_thin(element: object) -> bool:
    """True for an element that bends no light: an aperture or an obstruction."""
    return isinstance(element, (PlacedAperture, PlacedObstruction))


def is_close(first: list[float], second: list[float], tolerance_mm: float = 1e-7) -> bool:
    """True if two lists of positions are the same, rounding apart."""
    return len(first) == len(second) and bool(np.allclose(first, second, rtol=0, atol=tolerance_mm))
