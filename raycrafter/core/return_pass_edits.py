"""Editing a design with a return pass (``return_pass``, #588): each edit acts on the first pass,
and the way back is made again.

The return elements stand among the others and shift their indices, so an ordinary edit run on
such a bench would take them for neighbours: the mirror would stop against its own lens, or a
drag would swap a lens with itself. ``edit`` therefore runs each edit of ``OpticalModel`` in one of
two ways:

- **In front** (``_Edit.in_front``), for an edit of the first pass, the mirror or what is
  in front of them. The return elements are taken out and what is behind them is set far away, so that
  the edit sees only the light's first way through. Then the return elements are made again and
  what is behind them put back in its place (``_Edit.put_back_together``). An edit asked of a return
  element is one of these: it acts on the part itself, as seen on the way back.
- **As it stands** (``_Edit.as_it_stands``), for what is behind the return pass and for the planes. The
  edit sees the whole bench, and is refused if it disturbed the return pass.

``agent_docs/return_pass.md`` lists every edit and which way it goes. What stands behind keeps its
distance from where the two passes part: the element in front of the first one met twice, seen on the way
back, or the side of a beam splitter cube that parts them (#592). If there is none, or the gap
behind the return pass is locked, it keeps its distance from the last return element.

An edit that cannot be made is refused with a ``ReturnPassRefusal`` (a ``ValueError``) and the
bench is put back; a drag stops instead, as it does against a neighbour. A design without a return
pass never comes here. It has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np

from raycrafter.core import (
    beam_splitter_cube,
    focal_links,
    gaps,
    key_planes,
    media,
    placement,
    return_pass,
)
from raycrafter.core.apertures import make_aperture
from raycrafter.core.fold_mirrors import TILT_RANGE_DEG
from raycrafter.core.instruments import kind_of
from raycrafter.core.state import (
    AnyElement,
    Instrument,
    OpticalState,
    PlacedLens,
    ReturnPass,
    parts_light,
)

# How far (mm) what is behind the return pass is set out of the way during an edit in front:
# further than any lens can be moved or gap be set by hand.
OUT_OF_THE_WAY_MM = 1e6

# How far (mm) a drag stops short of an element it may not pass: two thin ones at one place would
# have no order.
WALL_MARGIN_MM = 1e-3

Arguments = dict[str, Any]
# What to do about a refusal, in words true in the window and in scripts.
DELETE_MIRROR_FIRST = "Delete the return mirror first (the way back goes with it)"


class ReturnPassRefusal(ValueError):
    """An edit the return pass does not allow; its message says why, for the user."""


class _TooClose(ReturnPassRefusal):
    """The last return element would overlap what is behind it, by ``overlap_mm``."""

    def __init__(self, message: str, overlap_mm: float) -> None:
        super().__init__(message)
        self.overlap_mm = overlap_mm


def edit(
    state: OpticalState,
    name: str,
    arguments: Arguments,
    run: Callable[[Arguments], Any],
    problem_after: Callable[[OpticalState, OpticalState], str | None] | None = None,
) -> Any:
    """Run one edit of a design that has a return pass (see the module docstring).

    Parameters
    ----------
    state : OpticalState
        The bench, changed in place.
    name : str
        The ``OpticalModel`` method, which says how its arguments are to be read (``_HANDLERS``).
    arguments : dict
        Its arguments by name, their defaults filled in.
    run : callable
        Runs the method on ``state`` with the arguments it is given.
    problem_after : callable, optional
        Given the bench before and after, says why the edit may not be made, or None.

    Returns
    -------
    Any
        What the method returns, in the indices of the whole bench.

    Raises
    ------
    ValueError
        If the edit itself is refused, or the return pass cannot follow it. The bench is as it was
        then.
    """
    before = copy.deepcopy(state)
    try:
        result = _HANDLERS[name](_Edit(state, before, run), dict(arguments))
        problem = problem_after(before, state) if problem_after is not None else None
        if problem is not None:
            raise ValueError(problem)
    except BaseException:
        _restore(state, before)
        raise
    return result


def _restore(state: OpticalState, before: OpticalState) -> None:
    """Put the state back as it was, in place."""
    for state_field in fields(OpticalState):
        setattr(state, state_field.name, getattr(before, state_field.name))


@dataclass
class _Edit:
    """One edit of a bench with a return pass: the bench, a copy from before, and the method."""

    state: OpticalState
    before: OpticalState
    run: Callable[[Arguments], Any]
    divider_id: str | None = None  # (``lift_out``)

    def __post_init__(self) -> None:
        places = return_pass.layout(self.before)
        assert places is not None  # ``edit`` is only for a bench that has one
        self.places = places

    # ------------------------------------------------------------ the two ways to run an edit

    def in_front(self, arguments: Arguments) -> Any:
        """Run the edit on the first pass alone, then put the bench back together."""
        self.lift_out()
        result = self.run(arguments)
        self.put_back_together()
        return result

    def as_it_stands(self, arguments: Arguments, keep_rule: bool = False) -> Any:
        """Run the edit on the whole bench, and refuse it if it disturbed the return pass.

        ``keep_rule`` is for a method that looks after the return pass itself (``set_gap``)."""
        rule = self.state.return_passes
        if not keep_rule:
            self.state.return_passes = []  # what it calls is not to do this again
        result = self.run(arguments)
        if not keep_rule:
            self._refuse_a_second()
        self.state.return_passes = rule
        self._check_undisturbed()
        return_pass.settle_media(self.state)
        self._keep_one_back_aperture()
        self._check_room_behind()
        return result

    def lift_out(self) -> None:
        """Take the return elements out, and set what is behind them out of the way.

        An aperture of a set size stands between it and the mirror meanwhile (``divider_id``):
        it holds two media apart, so that a medium at the mirror does not reach a black box or an
        instrument that it does not reach on the whole bench.
        """
        state, places = self.state, self.places
        behind = state.elements[places.last + 1 :]
        for element in behind:
            element.z += OUT_OF_THE_WAY_MM
        if behind:
            divider = make_aperture(
                state.elements[places.mirror].z + 0.5 * OUT_OF_THE_WAY_MM, diameter_mm=1.0
            )
            divider.medium_after = state.elements[places.last].medium_after
            self.divider_id = divider.element_id
            behind = [divider, *behind]
        state.elements = state.elements[: places.mirror + 1] + behind
        state.elements[places.mirror].locked_to_next = False
        state.image_z += OUT_OF_THE_WAY_MM
        if not behind:
            state.image_gap_locked = False
        state.return_passes = []

    def put_back_together(self) -> None:
        """After an edit in front: check that the return pass can follow it, make the return
        elements again and put what is behind them in its place."""
        state, before, places = self.state, self.before, self.places
        self._refuse_a_second()
        media.join_gap_media(state)
        state.elements = [each for each in state.elements if each.element_id != self.divider_id]
        rule = before.return_passes[0]
        behind_ids = [each.element_id for each in before.elements[places.last + 1 :]]
        front_count = len(state.elements) - len(behind_ids)
        if [each.element_id for each in state.elements[front_count:]] != behind_ids:
            raise ReturnPassRefusal(
                "There is no room for that in front of the mirror that sends the light back"
            )
        front, behind = state.elements[:front_count], state.elements[front_count:]
        old_return = before.elements[places.mirror + 1 : places.last + 1]
        mirror_index = _index_of_id(front, rule.mirror_id)
        if mirror_index is None:  # the mirror was deleted, and the way back with it
            state.elements = front + behind
            self._place_behind(before.elements[places.mirror].z - old_return[-1].back_z)
            self._settle_without_rule(front_count)
            return
        if mirror_index != front_count - 1:
            raise ReturnPassRefusal(
                f"{front[-1].name} would go behind the mirror that sends the light back, in "
                f"front of the way back. {DELETE_MIRROR_FIRST}"
            )
        if return_pass.mirror_problem(front[mirror_index]):
            # Named as it stands: the trial copy already has what was asked for
            raise ReturnPassRefusal(
                f"{before.elements[places.mirror].name} sends the light back through the lenses, "
                f"so it must stay flat and still, at incidence 0; it can be tilted by up to "
                f"{TILT_RANGE_DEG[1]:g} degrees. {DELETE_MIRROR_FIRST}"
            )
        first = self._first_met_again(front, mirror_index)
        for element in front[first:mirror_index]:
            if problem := return_pass.element_problem(state, element):
                raise ReturnPassRefusal(
                    f"The light is sent back through this part of the design: {problem}. "
                    f"{DELETE_MIRROR_FIRST}"
                )
        if first == mirror_index:  # nothing is met twice any more: the mirror stays
            state.elements = front + behind
            self._place_behind(2.0 * (front[-1].z - before.elements[places.mirror].z))
            self._settle_without_rule(front_count)
            return

        new_places = return_pass.ReturnPassLayout(first, mirror_index)
        previous = {
            before.elements[places.twin(places.mirror + 1 + step)].element_id: element
            for step, element in enumerate(old_return)
        }
        made = return_pass.return_elements(state, new_places, previous)
        # The gap behind the last return element is its own: its lock stays unless the element
        # beside it has gone.
        last_was, last_is = before.elements[places.first], front[first]
        same_last = last_was.element_id == last_is.element_id or (
            # A tunable lens turned round: its elements changed places, and it is the same part
            last_was.assembly_id is not None and last_was.assembly_id == last_is.assembly_id
        )
        locked_behind = old_return[-1].locked_to_next
        if self._held_to_last_return() and not same_last:
            if any(each.element_id == last_was.element_id for each in front):
                raise ReturnPassRefusal(
                    "A locked gap holds the last element of the return pass to what is behind "
                    "it: unlock that gap first"
                )
            locked_behind = False
        made[-1].locked_to_next = locked_behind
        state.elements = front + made + behind
        state.return_passes = [ReturnPass(rule.mirror_id, new_places.count)]
        self._place_behind(self._shift_behind(front, first, mirror_index))
        if not behind:
            state.image_gap_locked = before.image_gap_locked and same_last
        return_pass.settle_media(state)
        self._keep_one_back_aperture()
        self._check_room_behind()

    # ------------------------------------------------------------------------- its parts

    def _refuse_a_second(self) -> None:
        """Refuse an edit that put in an instrument with a return pass of its own (#605)."""
        if self.state.return_passes:
            raise ReturnPassRefusal(
                "This design already has light sent back by a mirror, and only one return pass is "
                "possible for now"
            )

    def _settle_without_rule(self, front_count: int) -> None:
        """The return pass has gone with its last element or its mirror: the bench is an
        ordinary one again."""
        state = self.state
        state.return_passes = []
        if front_count == len(state.elements):  # the gap behind the last return element has gone
            state.image_gap_locked = False
            state.image_z = max(state.image_z, state.last_back_z() + gaps.MIN_IMAGE_GAP_MM)
        return_pass.settle_media(state)

    def _first_met_again(self, front: list[AnyElement], mirror_index: int) -> int:
        """Where the run starts after the edit: at the first of its old elements still there, or
        at a cube that parts the light (#592), if one was just put in its way or made to.

        Raises ``ReturnPassRefusal`` if an element from in front of it has come among them, or one
        of them has left it.
        """
        places, old = self.places, self.before.elements
        met_again = {each.element_id for each in old[places.first : places.mirror]}
        outside = {each.element_id for each in old[: places.first]}
        still_there = [i for i, each in enumerate(front) if each.element_id in met_again]
        if not still_there:
            return mirror_index
        first = still_there[0]
        for element in front[first:mirror_index]:
            if element.element_id in outside:
                raise ReturnPassRefusal(
                    f"{element.name} is met once, and cannot change places with an element the "
                    f"light is sent back through. {DELETE_MIRROR_FIRST}"
                )
        parting = [i for i in range(first, mirror_index) if parts_light(front[i])]
        if parting:  # the last of them is the first the light coming back meets
            cube = front[parting[-1]]
            if parting[-1] > first and cube.element_id == old[places.first].element_id:
                raise ReturnPassRefusal(
                    f"{front[first].name} is met twice, and cannot change places with {cube.name}, "
                    f"in front of which the light passes once. {DELETE_MIRROR_FIRST}"
                )
            return parting[-1]
        parted_before = {each.element_id for each in old[: places.first] if parts_light(each)}
        for index in range(first - 1, -1, -1):
            if parts_light(front[index]):  # the first one the light coming back would meet
                is_new = front[index].element_id not in parted_before
                # What is between is met again too (``put_back_together`` checks it)
                return index if is_new else first
        return first

    def _held_to_last_return(self) -> bool:
        """True if a locked gap holds what is behind to the last return element."""
        before, last = self.before, self.places.last
        if last == len(before.elements) - 1:
            return before.image_gap_locked
        return before.elements[last].locked_to_next

    def _shift_behind(self, front: list[AnyElement], first: int, mirror_index: int) -> float:
        """How far what is behind the return pass moves (mm): it keeps its distance from where
        the passes part (the module docstring)."""
        old, places = self.before.elements, self.places
        mirror_shift_mm = front[mirror_index].z - old[places.mirror].z
        same_first = front[first].element_id == old[places.first].element_id
        if parts_light(front[first]) and not same_first:
            # A cube now sends the way back out of its side: what is behind stays as far along the
            # light as it was, or further on if the cube needs the room.
            last_back_z = 2.0 * front[mirror_index].z - front[first].z
            if places.last == len(old) - 1:
                old_front_z, needed_mm = self.before.image_z, gaps.MIN_IMAGE_GAP_MM
            else:
                behind = old[places.last + 1]
                old_front_z, needed_mm = behind.z, gaps.touching_gap_mm(front[first], behind)
            return max(2.0 * mirror_shift_mm, last_back_z + needed_mm - old_front_z)
        parts_at_an_element = first > 0 and places.first > 0 and not self._held_to_last_return()
        parts_at_an_element = parts_at_an_element and not parts_light(front[first])
        if parts_at_an_element and (
            front[first - 1].element_id == old[places.first - 1].element_id
        ):
            return 2.0 * mirror_shift_mm - (front[first - 1].back_z - old[places.first - 1].back_z)
        if same_first:
            return 2.0 * mirror_shift_mm - (front[first].z - old[places.first].z)
        return 2.0 * mirror_shift_mm

    def _place_behind(self, shift_mm: float) -> None:
        """Put what is behind the return pass, and the planes, where they were, moved by
        ``shift_mm``."""
        state, before, places = self.state, self.before, self.places
        old_behind = before.elements[places.last + 1 :]
        for element, old in zip(
            state.elements[len(state.elements) - len(old_behind) :], old_behind
        ):
            element.z = old.z + shift_mm
        state.image_z = before.image_z + shift_mm
        if before.evaluation_z is not None:
            mirror_z = before.elements[places.mirror].z
            if before.evaluation_z > before.elements[places.last].z:
                state.evaluation_z = before.evaluation_z + shift_mm
            elif before.evaluation_z > mirror_z:  # on the way back: its place in space stays
                mirror = _index_of_id(state.elements, before.return_passes[0].mirror_id)
                mirror_is_z = mirror_z if mirror is None else state.elements[mirror].z
                state.evaluation_z = before.evaluation_z + 2.0 * (mirror_is_z - mirror_z)

    def _check_undisturbed(self) -> None:
        """Refuse an edit of the whole bench that moved, split or grouped the return pass."""
        state, old, places = self.state, self.before.elements, self.places
        ids = [each.element_id for each in state.elements]
        mirror = _index_of_id(state.elements, state.return_passes[0].mirror_id)
        wanted = [each.element_id for each in old[places.first : places.last + 1]]
        start = 0 if mirror is None else max(mirror - places.count, 0)
        if mirror is None or ids[start : start + len(wanted)] != wanted:
            raise ReturnPassRefusal(
                "There is no room for that: the light is on its way back through the lenses "
                f"there. {DELETE_MIRROR_FIRST}"
            )
        mirror_z = state.elements[mirror].z
        for index in range(mirror + 1, start + len(wanted)):
            element, met_before = state.elements[index], state.elements[2 * mirror - index]
            out_of_place_mm = element.z - (2.0 * mirror_z - met_before.back_z)
            if abs(out_of_place_mm) > return_pass.PLACE_TOLERANCE_MM:
                raise ReturnPassRefusal(
                    "The return pass cannot follow that: it would no longer meet the same "
                    f"lenses. {DELETE_MIRROR_FIRST}"
                )
            if element.assembly_id is not None:
                raise ReturnPassRefusal(
                    f"{element.name} is met again on the way back there: group it on its first pass"
                )

    def _check_room_behind(self) -> None:
        """Refuse an edit that leaves the last return element overlapping what is behind it."""
        state, places = self.state, return_pass.layout(self.state)
        if places is None:
            return
        last = state.elements[places.last]
        old, old_last = self.before.elements, self.places.last
        if places.last == len(state.elements) - 1:
            gap_mm = state.image_z - last.back_z
            needed_mm = gaps.MIN_IMAGE_GAP_MM
            if old_last == len(old) - 1:  # one that was already shorter may stay so
                needed_mm = min(needed_mm, self.before.image_z - old[-1].back_z)
            name = "the image plane"
        else:
            behind = state.elements[places.last + 1]
            gap_mm = behind.z - last.back_z
            needed_mm = gaps.Clearances(old).gap_mm(last, behind)
            name = behind.name
        if gap_mm < needed_mm - gaps.GAP_TOLERANCE_MM:
            raise _TooClose(
                f"On the way back {last.name} would overlap {name}: it needs "
                f"{needed_mm - gap_mm:.3g} mm more room behind the return pass",
                needed_mm - gap_mm,
            )

    def _keep_one_back_aperture(self) -> None:
        """A return element keeps the mark of the back aperture against one just put in."""
        marked = [each for each in self.state.elements if each.is_back_aperture]
        if len(marked) > 1:
            old = {each.element_id for each in self.before.elements if each.is_back_aperture}
            for element in marked:
                element.is_back_aperture = element.element_id in old

    def new_order(self) -> list[int] | None:
        """The new order of the elements as a list of old indices; None if it is unchanged."""
        old_index = {each.element_id: i for i, each in enumerate(self.before.elements)}
        order = [old_index[each.element_id] for each in self.state.elements]
        return None if order == list(range(len(order))) else order


def _index_of_id(elements: list[AnyElement], element_id: str) -> int | None:
    """Where the element of this id is, or None."""
    return next((i for i, each in enumerate(elements) if each.element_id == element_id), None)


# ------------------------------------------------------------------- how each edit is run


def _check_index(this: _Edit, index: int) -> None:
    """A negative index would count from the end, among the return elements."""
    if not 0 <= index < len(this.before.elements):
        raise IndexError(f"There is no element {index}")


def _as_it_stands(this: _Edit, arguments: Arguments) -> Any:
    """What goes just behind the last element, or moves only a plane or the whole design."""
    return this.as_it_stands(arguments)


def _of_an_element(this: _Edit, arguments: Arguments) -> Any:
    """An edit of one element: a return element's is an edit of the part on its first pass."""
    index = arguments["element_index"]
    _check_index(this, index)
    if index > this.places.last:
        return this.as_it_stands(arguments)
    return this.in_front({**arguments, "element_index": this.places.first_pass_index(index)})


def _of_the_part(this: _Edit, arguments: Arguments) -> Any:
    """An edit that moves nothing, of the part an element is (its name)."""
    index = arguments["element_index"]
    _check_index(this, index)
    return this.as_it_stands({**arguments, "element_index": this.places.first_pass_index(index)})


def _with_the_rule(this: _Edit, arguments: Arguments) -> Any:
    """An edit that moves nothing and finds the part itself (``tolerances.set_element_tolerances``,
    which has to know the mirror that sends the light back)."""
    return this.as_it_stands(arguments, keep_rule=True)


def _of_a_gap(this: _Edit, arguments: Arguments) -> Any:
    """An edit of the gap behind an element: one on the way back is a gap of the first pass."""
    index = arguments["element_index"]
    _check_index(this, index)
    if index >= this.places.last:
        return this.as_it_stands(arguments)
    return this.in_front({**arguments, "element_index": this.places.first_pass_gap(index)})


def _gap_medium(this: _Edit, arguments: Arguments) -> Any:
    """The gap behind the return pass holds the medium in front of it."""
    index, places = arguments["gap_index"], this.places
    if index != gaps.SOURCE_GAP_INDEX:
        _check_index(this, index)
    if index > places.last and places.last in media.joined_gaps(this.state, index):
        index = places.last
    if index > places.last:
        return this.as_it_stands(arguments)
    front = places.first - 1 if index == places.last else places.first_pass_gap(index)
    return this.in_front({**arguments, "gap_index": front})


def _plate_tilt(this: _Edit, arguments: Arguments) -> Any:
    """On the way back a plate is seen leaning the other way."""
    if this.places.is_return(arguments["element_index"]):
        for name in ("tilt_x_deg", "tilt_y_deg"):
            arguments[name] = -arguments[name]
    return _of_an_element(this, arguments)


def _mirror_settings(this: _Edit, arguments: Arguments) -> Any:
    """On the way back a fold turns the light the other way."""
    settings = dict(arguments["settings"])
    if this.places.is_return(arguments["element_index"]):
        if settings.get("turn_deg") is not None:
            settings["turn_deg"] = (settings["turn_deg"] + 180.0) % 360.0
        if settings.get("offset_mm") is not None:
            settings["offset_mm"] = -settings["offset_mm"]
    return _of_an_element(this, {**arguments, "settings": settings})


def _cube_settings(this: _Edit, arguments: Arguments) -> Any:
    """On the way back a cube is seen from behind: its two ways change places."""
    index = arguments["element_index"]
    _check_index(this, index)
    cube = this.before.elements[index]
    if this.places.is_return(index) and isinstance(cube, PlacedLens) and cube.cube is not None:
        ways = {name: arguments[name] for name in ("side_deg", "turns", "turns_back")}
        arguments.update(beam_splitter_cube.settings_from_behind(cube.cube, **ways))
    return _of_an_element(this, arguments)


def _replacement(this: _Edit, arguments: Arguments) -> Any:
    """A lens put in place of a return element is put there as seen on the way back."""
    if this.places.is_return(arguments["element_index"]):
        lens = copy.copy(arguments["new_lens"])
        if not lens.is_paraxial:
            lens.flipped = not lens.flipped
        arguments["new_lens"] = lens
    return _of_an_element(this, arguments)


def _turning_an_assembly(this: _Edit, arguments: Arguments) -> list[int]:
    """Turning an assembly round changes the order on both passes."""
    _of_an_element(this, arguments)
    return this.new_order() or list(range(len(this.state.elements)))


def _grouping(this: _Edit, arguments: Arguments) -> Any:
    """An assembly is of the parts on their first pass, or of what is behind the return pass."""
    places = this.places
    first, last = arguments["first_index"], arguments["last_index"]
    for index in (first, last):
        _check_index(this, index)
    if first > places.last or last <= places.mirror:
        run = this.as_it_stands if first > places.last else this.in_front
        return run(arguments)
    if first >= places.mirror and last <= places.last:
        return this.in_front(
            {**arguments, "first_index": places.twin(last), "last_index": places.twin(first)}
        )
    raise ReturnPassRefusal(
        "An assembly cannot reach from one pass of the light into the other, or beyond the "
        "return pass: group the parts on their first pass"
    )


def _stop(this: _Edit, arguments: Arguments) -> Any:
    """The stop is where the light is limited first: on the first pass."""
    index = arguments["element_index"]
    if index is not None:
        _check_index(this, index)
        if this.places.is_return(index):
            raise ReturnPassRefusal(
                f"{this.state.elements[index].name} is met again on the way back here: choose it "
                f"on the first pass (element {this.places.twin(index)}) as the stop"
            )
    return this.as_it_stands(arguments)


def _compensators(this: _Edit, arguments: Arguments) -> Any:
    """A gap on the way back is shimmed where the light first passes it."""
    settings = dict(arguments["settings"])
    if settings.get("compensator_gaps") is not None:
        for index in settings["compensator_gaps"]:
            _check_index(this, index)
        settings["compensator_gaps"] = [
            this.places.first_pass_gap(index) for index in settings["compensator_gaps"]
        ]
    return this.as_it_stands({**arguments, "settings": settings})


def _gap_optimisation(this: _Edit, arguments: Arguments) -> Any:
    """``gap_optimisation`` sets the gap with ``set_gap`` below, so it keeps the rule itself."""
    return this.as_it_stands(arguments, keep_rule=True)


# ---------------------------------------------------------------------- placing elements


def _placing_at(argument: str) -> Callable[[_Edit, Arguments], Any]:
    """The handler of a method that is told where the front of a new part should go."""

    def handler(this: _Edit, arguments: Arguments) -> Any:
        z = arguments[argument]
        if z is None:
            return this.as_it_stands(arguments)
        placement.check_position(z)
        elements, places = this.before.elements, this.places
        mirror_z = elements[places.mirror].z
        if z >= elements[places.last].back_z:
            return this.as_it_stands(arguments)
        if z > mirror_z:
            z = 2.0 * mirror_z - z
        return this.in_front({**arguments, argument: z})

    return handler


def _placing_elements(argument: str) -> Callable[[_Edit, Arguments], Any]:
    """The handler of a method given new elements at their own z. Put on the way back, they go
    to the same place in space on the first pass, the way round they are."""

    def handler(this: _Edit, arguments: Arguments) -> Any:
        given = arguments[argument]
        new_elements = given if isinstance(given, list) else [given]
        for element in new_elements:
            placement.check_position(element.z)
        elements, places = this.before.elements, this.places
        mirror_z = elements[places.mirror].z
        front_z, back_z = new_elements[0].z, new_elements[-1].back_z
        if front_z >= elements[places.last].back_z - placement.Z_TOLERANCE_MM:
            return this.as_it_stands(arguments)
        this.lift_out()
        if front_z > mirror_z:
            wanted_z = 2.0 * mirror_z - back_z
            free_z = placement.free_front_z(this.state, new_elements, wanted_z, max_back_z=mirror_z)
            if free_z is None:
                raise ReturnPassRefusal("There is no room for it on the first pass")
            for element in new_elements:
                element.z += free_z - front_z
        result = this.run(arguments)
        this.put_back_together()
        return result

    return handler


@dataclass
class PlacementPreview:
    """Where new elements would go on a bench with a return pass, for the window to show before they
    are put there.

    Attributes
    ----------
    front_z : float or None
        The front of the first of them; None if they fit nowhere.
    met_again : list
        The same parts as the light would meet them on the way back, in order; empty where they
        are met once.
    problem : str or None
        Why they cannot go there, for the user.
    """

    front_z: float | None
    met_again: list[AnyElement] = field(default_factory=list)
    problem: str | None = None


def first_pass_front_z(state: OpticalState, front_z: float, length_mm: float) -> float:
    """Where the front of a new part goes on the first pass if it is pointed at with its front at
    ``front_z``: the same place in space, for a place on the way back; else there."""
    places = return_pass.layout(state)
    if places is None:
        return front_z
    mirror_z = state.elements[places.mirror].z
    middle_z = front_z + 0.5 * length_mm
    if mirror_z < middle_z < state.elements[places.last].back_z:
        return 2.0 * mirror_z - front_z - length_mm
    return front_z


def preview_placement(
    state: OpticalState,
    new_elements: list[AnyElement],
    front_z: float,
    max_back_z: float,
    instrument: Instrument | None = None,
) -> PlacementPreview:
    """Where new elements wanted with their front at ``front_z`` (``first_pass_front_z``) would go, as
    ``insert_elements`` puts them. ``instrument`` is the live instrument they are, if they are one.
    Neither they nor the bench are changed."""
    places = return_pass.layout(state)
    if places is None:
        free_z = placement.free_front_z(state, new_elements, front_z, max_back_z=max_back_z)
        return PlacementPreview(free_z)
    mirror_z, last = state.elements[places.mirror].z, state.elements[places.last]
    if front_z > mirror_z:  # behind the return pass
        free_z = placement.free_front_z(state, new_elements, front_z, max_back_z=max_back_z)
        is_behind = free_z is not None and free_z >= last.back_z - placement.Z_TOLERANCE_MM
        return PlacementPreview(free_z if is_behind else None)
    first_pass = replace(state, elements=state.elements[: places.mirror + 1], return_passes=[])
    free_z = placement.free_front_z(first_pass, new_elements, front_z, max_back_z=mirror_z)
    if free_z is None:
        return PlacementPreview(None)
    if free_z < state.elements[places.first].z and not any(map(parts_light, new_elements)):
        return PlacementPreview(free_z)
    # Among the elements met twice, or a cube that parts the light and so becomes one
    problem = None
    if instrument is not None and not kind_of(instrument.kind).is_sealed:
        problem = "a live instrument is met only once"
    for element in new_elements:
        problem = problem or return_pass.element_problem(state, element)
    if problem is not None:
        return PlacementPreview(None, problem=f"The light passes here twice: {problem}")
    met_again = []
    for element in reversed(new_elements):
        there = copy.copy(element)
        there.z += free_z - new_elements[0].z
        met_again.append(return_pass.mirrored(there, mirror_z))
    return PlacementPreview(free_z, met_again)


# ------------------------------------------------------------------------ moving elements


def _to_first_pass(this: _Edit, index: int, front_z: float) -> tuple[int, float]:
    """An element and where its front is wanted, as an edit of the first pass."""
    if not this.places.is_return(index):
        return index, front_z
    front_index = this.places.twin(index)
    thickness_mm = this.before.elements[front_index].thickness
    mirror_z = this.before.elements[this.places.mirror].z
    return front_index, 2.0 * mirror_z - front_z - thickness_mm


def _moving_exactly(this: _Edit, arguments: Arguments) -> list[int] | None:
    """``move_to``: exactly there, or refused."""
    placement.check_position(arguments["front_z"])
    index, front_z = arguments["element_index"], arguments["front_z"]
    _check_index(this, index)
    index, front_z = _to_first_pass(this, index, front_z)
    run = this.as_it_stands if index > this.places.last else this.in_front
    run({**arguments, "element_index": index, "front_z": front_z})
    return this.new_order()


def _dragging(this: _Edit, arguments: Arguments) -> list[int] | None:
    """``move_element``: as near as it can go, as a drag does. The ends of the run, the mirror
    and the last return element are walls to it; where the return pass still cannot follow,
    nothing moves."""
    wanted_z = arguments["requested_front_z"]
    placement.check_position(wanted_z)
    _check_index(this, arguments["element_index"])
    index, wanted_z = _to_first_pass(this, arguments["element_index"], wanted_z)
    run = this.as_it_stands if index > this.places.last else this.in_front
    moved_id = this.before.elements[index].element_id
    before_z = this.before.elements[index].z
    block = gaps.block_indices(this.before, index)

    # As asked first, so that it may change places with a neighbour of its own part of the bench;
    # then no further than the walls; then no further than the way back has room for.
    attempts = [wanted_z, _within_walls(this, index, wanted_z)]
    may_back_off = True
    while attempts:
        overlap_mm = 0.0
        try:
            run(
                {
                    **arguments,
                    "element_index": index,
                    "requested_front_z": attempts.pop(0),
                }
            )
        except ValueError as refusal:
            if isinstance(refusal, _TooClose):
                overlap_mm = refusal.overlap_mm
            refused = True
        else:
            refused = False
        moved = _index_of_id(this.state.elements, moved_id)
        reached_z = before_z if moved is None else this.state.elements[moved].z
        if not refused and (reached_z != before_z or not attempts):
            return this.new_order()
        _restore(this.state, copy.deepcopy(this.before))
        if overlap_mm and may_back_off:
            may_back_off = False
            # The gap behind the return pass closes by as much as the run comes forward, or the
            # element in front of it goes back: stop where it is just closed.
            back_off_mm = overlap_mm if block[-1] >= this.places.first else -overlap_mm
            if (reached_z + back_off_mm - before_z) * (reached_z - before_z) > 0.0:
                attempts.append(reached_z + back_off_mm)
    return None


def drag_refusal(state: OpticalState, element_index: int, wanted_z: float) -> str | None:
    """Why the return pass keeps a dragged element from going where the pointer wants it, in words
    for the user; None if it is not the return pass that does. The bench is not changed."""
    if not state.return_passes:
        return None
    trial = copy.deepcopy(replace(state, imported_from=None))  # the import record is large
    try:
        edit(
            trial,
            "move_to",
            {"element_index": element_index, "front_z": wanted_z},
            lambda moved: key_planes.move_to(trial, moved["element_index"], moved["front_z"]),
        )
    except ReturnPassRefusal as refusal:
        return str(refusal)
    except ValueError:
        return None
    return None


def _within_walls(this: _Edit, index: int, wanted_z: float) -> float:
    """The front wanted for an element, held where its block would leave its own part of the
    bench: in front of the run, the run, the mirror, or behind the return pass."""
    elements, places = this.before.elements, this.places
    clearances = gaps.Clearances(elements)
    block = gaps.block_indices(this.before, index)
    if index <= places.mirror:
        block = [each for each in block if each <= places.mirror]
    first, last = block[0], block[-1]
    lowest_z, highest_z = -np.inf, np.inf
    left_wall = right_wall = None  # the elements it may not pass
    if first > places.last:
        left_wall = places.last
    elif first == places.mirror:
        left_wall = places.mirror - 1
    elif places.first <= first < places.mirror:
        left_wall = first - 1 if last == places.mirror else places.first - 1
        if parts_light(elements[places.first]) and first > places.first:
            left_wall = max(left_wall, places.first)  # nothing met twice goes in front of the cube
    if last < places.first:
        right_wall = places.first
    elif last < places.mirror:
        right_wall = last + 1 if first < places.first else places.mirror
        if first == places.first and parts_light(elements[first]):
            right_wall = last + 1
    offset_mm = elements[index].z - elements[first].z
    length_mm = elements[last].back_z - elements[first].z
    if left_wall is not None and left_wall >= 0:
        wall = elements[left_wall]
        gap_mm = max(clearances.gap_mm(wall, elements[first]), WALL_MARGIN_MM)
        lowest_z = wall.back_z + gap_mm + offset_mm
    if right_wall is not None:
        wall = elements[right_wall]
        gap_mm = max(clearances.gap_mm(elements[last], wall), WALL_MARGIN_MM)
        highest_z = wall.z - gap_mm - length_mm + offset_mm
    if highest_z < lowest_z:
        return elements[index].z
    return float(np.clip(wanted_z, lowest_z, highest_z))


# ------------------------------------------------------------------------- focal points


def _back_on_focus(this: _Edit, arguments: Arguments) -> None:
    """``put_back_on_focus``: each plane in turn, an aperture or scanner as ``move_to``."""
    order = (focal_links.SOURCE, focal_links.SCANNER, focal_links.APERTURE, focal_links.IMAGE)
    for key in sorted(set(arguments["keys"]), key=lambda key: order.index(key[0])):
        link = next((each for each in focal_links.focal_links(this.state) if each.key == key), None)
        if link is None:
            raise ValueError("There is no longer a focal point to move it to")
        if not link.is_on:
            _move_onto_focus(this.state, link)


def _source_on_focus(this: _Edit, arguments: Arguments) -> None:
    """``put_source_on_focus``: the source plane, or the scanner in its place."""
    link = focal_links.source_link(this.state)
    if link is not None and link.plane == focal_links.SCANNER and not link.is_on:
        _move_onto_focus(this.state, link)
    else:
        this.as_it_stands(arguments)


def _move_onto_focus(state: OpticalState, link: focal_links.FocalLink) -> None:
    """Move one plane onto its focal point."""
    if link.element_index is None:  # the source or image plane, or the whole design
        edit(
            state,
            "set_source_z",
            {},
            lambda _arguments: focal_links.put_back_on_focus(state, [link.key]),
        )
        return
    front_z = state.elements[link.element_index].z + link.focus_z_mm - link.plane_z_mm
    edit(
        state,
        "move_to",
        {"element_index": link.element_index, "front_z": front_z},
        lambda moved: key_planes.move_to(state, moved["element_index"], moved["front_z"]),
    )


# How each method of ``OpticalModel`` that can change elements, or what is kept by element, is run.
# ``tests/test_unit/test_return_pass.py`` checks that none is missing.
_HANDLERS: dict[str, Callable[[_Edit, Arguments], Any]] = {
    "add_lens": _as_it_stands,
    "append_element": _as_it_stands,
    "add_aperture": _as_it_stands,
    "add_obstruction": _as_it_stands,
    "add_mirror": _as_it_stands,
    "add_scanner": _as_it_stands,
    "insert_lens": _placing_at("front_z"),
    "insert_scanner": _placing_at("z"),
    "add_polarisation_part": _placing_at("front_z"),
    "add_instrument": _placing_at("front_z"),
    "insert_element": _placing_elements("new_element"),
    "insert_elements": _placing_elements("new_elements"),
    "insert_instrument": _placing_elements("new_elements"),
    "_delete_one_element": _of_an_element,  # the part, so both; the mirror, all of the way back
    "set_objective": _of_an_element,
    "set_paraxial_lens": _of_an_element,
    "set_lens_rotation": _of_an_element,
    "set_plate_tilt": _plate_tilt,
    "set_lens_aberrations": _of_an_element,
    "set_lens_coating": _of_an_element,
    "set_window": _of_an_element,
    "set_cube": _cube_settings,
    "set_collar": _of_an_element,
    "set_collar_for_bench": _with_the_rule,  # which refuses it: ``correction_collar.best_setting``
    "set_polarisation_plate": _of_an_element,  # its axis is the same number on both passes
    "set_gap_medium": _gap_medium,
    "flip_lens": _of_an_element,
    "set_aperture_diameter": _of_an_element,
    "set_aperture_rectangle": _of_an_element,
    "set_obstruction": _of_an_element,
    "set_mirror": _mirror_settings,
    "set_mirror_scan": _of_an_element,
    "replace_lens": _replacement,
    "replace_plossl_pair": _of_an_element,
    "make_plossl": _of_an_element,
    "set_gap": _of_a_gap,
    "set_gap_locked": _of_a_gap,
    "apply_gap_optimisation": _gap_optimisation,
    "apply_optimised_gaps": _gap_optimisation,
    "apply_lens_swap": _with_the_rule,  # which refuses it: ``lens_swap_request.swap_problem``
    "set_source_gap": _as_it_stands,
    "set_source_z": _as_it_stands,
    "move_element": _dragging,
    "move_to": _moving_exactly,
    "make_assembly": _grouping,
    "split_assembly": _of_an_element,
    "flip_assembly": _turning_an_assembly,
    "set_instrument_inputs": _of_an_element,
    "detach_instrument": _of_an_element,
    "remove_instrument": _of_an_element,
    "set_stop": _stop,
    "put_back_on_focus": _back_on_focus,
    "put_source_on_focus": _source_on_focus,
    "fit_beams_to_lens": _of_the_part,
    "set_label": _of_the_part,
    "rename_assembly": _of_the_part,
    "set_element_tolerances": _with_the_rule,
    "set_tolerances": _compensators,
    "set_tissue_phantom": _as_it_stands,
    "clear_tissue_phantom": _as_it_stands,
}


def set_gap(state: OpticalState, element_index: int, gap_mm: float) -> None:
    """``placement.set_gap``, with the return pass, if there is one, following: what
    ``gap_optimisation`` tries its gaps with."""
    if not state.return_passes:
        placement.set_gap(state, element_index, gap_mm)
        return
    edit(
        state,
        "set_gap",
        {"element_index": element_index},
        lambda moved: placement.set_gap(state, moved["element_index"], gap_mm),
    )
