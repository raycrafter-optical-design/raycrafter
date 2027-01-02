"""The return pass: light a mirror sends straight back through the elements in front of it (#588).

A mirror at incidence 0 sends the light back the way it came, so it meets the same lenses again,
from behind and in reverse order. A return pass (``state.ReturnPass``) is the rule that says so:
a mirror, and how many of the elements in front of it are met again (the *run*).

**The return elements are ordinary elements** of ``OpticalState.elements``, just behind the
mirror, so the light is traced, drawn and exported as in any design. ``renew`` makes them
again as the exact mirror images of the run (``mirrored``) after every edit, so that the two can
never drift apart; ``raycrafter.core.return_pass_edits`` runs the edits. One that has been made
again keeps its id, and what belongs to it alone: the mark of the back aperture.

**A beam splitter cube** (#592) is the one part that can do another thing on each pass: straight
through going in and out of its side coming back, or the other way about. Such a cube *parts* the
light (``state.parts_light``): nothing in front of it is met again, so it is always the first element
of the run, and what stands behind the return pass starts at its side.

The rule, for a mirror at ``z_m``, is that an element is met again with its front at
``2 z_m - back_z``, as the distance is measured along the light. x and y are the same directions
in space on both passes, so only what depends on the direction of the light is reversed: a lens is
turned round (an ideal one or a window is the same from both sides), a plate's tilts are negated,
and a fold turns the light the other way (a cube's diagonal too: ``beam_splitter_cube.met_from_behind``).

What goes with the gaps: each gap on the way back is one of the first pass, so it holds the same
medium and is locked if that one is. The gap behind the last return element is its own (its width
and lock), but it holds the medium in front of the run.

``release`` ends the rule and leaves ordinary elements. It has no Qt code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

from raycrafter.core import assemblies, gaps, media, scanner_parts
from raycrafter.core.beam_splitter_cube import met_from_behind
from raycrafter.core.black_box import check_black_box_media
from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    ReturnPass,
    new_element_id,
    parts_light,
    turns_light,
)

# How far (mm) a return element may be from where the rule puts it and still count as in place:
# only rounding.
PLACE_TOLERANCE_MM = 1e-6


@dataclass(frozen=True)
class ReturnPassLayout:
    """Where a return pass stands among the elements (by index).

    Attributes
    ----------
    first : int
        The first element met twice.
    mirror : int
        The mirror that sends the light back.
    """

    first: int
    mirror: int

    @property
    def last(self) -> int:
        """The last return element: the first element met twice, met again."""
        return 2 * self.mirror - self.first

    @property
    def count(self) -> int:
        """How many elements are met twice."""
        return self.mirror - self.first

    def is_return(self, index: int) -> bool:
        """True for an element of the way back."""
        return self.mirror < index <= self.last

    def is_met_again(self, index: int) -> bool:
        """True for an element of the first pass that is met again."""
        return self.first <= index < self.mirror

    def twin(self, index: int) -> int:
        """The same part on the other pass (the mirror's is itself)."""
        return 2 * self.mirror - index

    def first_pass_index(self, index: int) -> int:
        """The element to edit for this one: a return element's is the part's on the first
        pass, any other's is itself."""
        return self.twin(index) if self.is_return(index) else index

    def repeats_a_gap(self, index: int) -> bool:
        """True if the gap behind this element is one of the first pass, met again: the element
        behind it is a return element."""
        return self.is_return(index + 1)

    def first_pass_gap(self, index: int) -> int:
        """The gap to edit for the gap behind this element: one that repeats a gap of the first
        pass (``repeats_a_gap``) is that gap."""
        return 2 * self.mirror - index - 1 if self.repeats_a_gap(index) else index


def layout(state: OpticalState) -> ReturnPassLayout | None:
    """Where the design's return pass stands; None if it has none."""
    if not state.return_passes:
        return None
    rule = state.return_passes[0]
    mirror = state.element_index(rule.mirror_id)
    return ReturnPassLayout(mirror - rule.element_count, mirror)


def owner(state: OpticalState) -> int | None:
    """The id of the live instrument that the return pass is part of (#605): the instrument made
    its elements, and only its inputs change them, so nothing of the run is edited apart from the
    rest. None for a return pass of the user's own, or no return pass."""
    if not state.return_passes:
        return None
    mirror = state.elements[state.element_index(state.return_passes[0].mirror_id)]
    return mirror.assembly_id if mirror.assembly_id in state.instruments else None


def return_of(state: OpticalState, index: int) -> str | None:
    """The id of the first-pass element this one is met again as; None for any other element."""
    places = layout(state)
    if places is None or not places.is_return(index):
        return None
    return state.elements[places.twin(index)].element_id


def part_index(state: OpticalState, index: int) -> int:
    """Where the part an element is stands on the first pass: itself, but for a return element."""
    places = layout(state)
    return index if places is None else places.first_pass_index(index)


def is_met_twice(state: OpticalState, index: int) -> bool:
    """True for an element of the first pass that the light meets again, and for it met again."""
    places = layout(state)
    return places is not None and places.first <= index <= places.last and index != places.mirror


def ends_at_a_cube(state: OpticalState) -> bool:
    """True if the way back leaves by another side of a beam splitter cube than the light came in
    by (#592): what stands behind it is then placed from the cube, not from the element in front
    of the run."""
    places = layout(state)
    return places is not None and parts_light(state.elements[places.first])


def moves_with(state: OpticalState, indices: list[int]) -> list[int]:
    """The elements that move when these do, themselves included: a part met twice is in both of
    its places, the mirror takes the way back and what is behind it along, and so does the element
    in front of the run, or the cube that parts the light (``ends_at_a_cube``), from which what is
    behind keeps its distance."""
    places = layout(state)
    if places is None or owner(state) is not None:  # an instrument moves as one block
        return list(indices)
    moving = set(indices)
    if any(index == places.mirror for index in indices):
        moving |= set(range(places.mirror, len(state.elements)))
    parting = places.first if ends_at_a_cube(state) else places.first - 1
    if any(places.first_pass_index(index) == parting for index in indices):
        moving |= set(range(places.last + 1, len(state.elements)))
    moving |= {places.twin(index) for index in indices if places.first <= index <= places.last}
    return sorted(moving)


def mirrored(element: AnyElement, mirror_z: float) -> AnyElement:
    """The element as light sent back by a mirror at ``mirror_z`` meets it (the module docstring
    has the rule). It keeps the element's id, is in no assembly and is not the stop; its
    lock and medium are the caller's business (``renew``)."""
    twin = copy.copy(element)
    twin.z = 2.0 * mirror_z - element.back_z
    twin.assembly_id, twin.is_stop, twin.is_back_aperture = None, False, False
    if isinstance(twin, PlacedLens):
        # A window is the same from both sides: a project file keeps no way round for it
        if not twin.is_paraxial and twin.window is None:
            twin.flipped = not twin.flipped
        if twin.cube is not None:
            twin.cube = met_from_behind(twin.cube)
        twin.tilt_x_deg = _negated(twin.tilt_x_deg)
        twin.tilt_y_deg = _negated(twin.tilt_y_deg)
    elif isinstance(twin, PlacedMirror):
        twin.turn_deg = (twin.turn_deg + 180.0) % 360.0
        twin.offset_mm = _negated(twin.offset_mm)
        if twin.outline_mm is not None:  # given in the face's own axes, which are both reversed
            twin.outline_mm = tuple((_negated(u), _negated(v)) for u, v in twin.outline_mm)
    return twin


def _negated(value: float) -> float:
    """``-value``, without a negative zero."""
    return -value if value else 0.0


def element_problem(state: OpticalState, element: AnyElement) -> str | None:
    """Why light cannot be sent back through this element; None if it can."""
    from raycrafter.core.instruments import kind_of  # it uses this module, through others

    name = element.name
    if element.assembly_id in state.instruments and element.assembly_id != owner(state):
        kind = kind_of(state.instruments[element.assembly_id].kind)
        if not kind.single_part:
            return f"{name} is part of an instrument, which is met only once: detach it first"
        if not kind.is_sealed:
            return f"{name} is in a part that light can go through only once"
    if isinstance(element, PlacedCubeSection):
        return f"{name} is part of a cage cube, which is met only once"
    if isinstance(element, PlacedLens):
        if element.is_objective:
            return f"{name} is a datasheet objective, which works one way only"
        if element.sine_condition and not element.both_ways:
            return f"{name} is an ideal objective, which works one way only"
        if element.aberrations is not None:
            return f"{name} has aberrations given for light going one way"
    if isinstance(element, PlacedMirror):
        if element.scan is not None:
            return f"{name} scans, and its angle on the way back is not modelled"
        if element.is_curved:
            return f"{name} is curved: only flat fold mirrors can be met again"
        if element.is_normal_incidence:
            return f"{name} would itself send the light back (incidence 0)"
    return None


def starts_inside_a_part(state: OpticalState, index: int) -> bool:
    """True if this element is inside a part in one housing (``sealed_parts``), behind its first
    element: light goes back through all of such a part or none of it."""
    from raycrafter.core.sealed_parts import starts_inside  # as in ``element_problem``

    return starts_inside(state, index)


def mirror_problem(mirror: AnyElement) -> str | None:
    """Why this element cannot send the light back the way it came; None if it can."""
    if not isinstance(mirror, PlacedMirror):
        return f"{mirror.name} is not a mirror"
    if mirror.scan is not None:
        return f"{mirror.name} scans, so it does not send the light straight back"
    if mirror.is_curved:
        return f"{mirror.name} is curved: only a flat mirror can send the light back for now"
    if not mirror.is_normal_incidence:
        return (
            f"{mirror.name} is at incidence {mirror.incidence_deg:g} degrees: only a mirror at "
            "incidence 0 sends the light back along the lenses' axis"
        )
    return None


def return_elements(
    state: OpticalState, places: ReturnPassLayout, previous: dict[str, AnyElement]
) -> list[AnyElement]:
    """The elements met on the way back, in the order the light meets them.

    Parameters
    ----------
    state : OpticalState
        A bench whose elements up to the mirror are as they should be; what is behind it is
        not looked at.
    places : ReturnPassLayout
        The run and the mirror.
    previous : dict of str to AnyElement
        The return elements there were, by the id of the element each is a return of: a new
        one takes over the id and the mark of the back aperture. The lock on the gap behind the
        last one is the caller's business.
    """
    mirror_z = state.elements[places.mirror].z
    owner_id = owner(state)
    made = []
    for index in range(places.mirror - 1, places.first - 1, -1):
        element = state.elements[index]
        twin = mirrored(element, mirror_z)
        old = previous.get(element.element_id)
        twin.assembly_id = owner_id
        twin.element_id = _new_id(state) if old is None else old.element_id
        twin.is_back_aperture = old is not None and old.is_back_aperture
        # Its gap behind is the one in front of the element on the first pass.
        twin.medium_after = state.medium_behind(index - 1)
        twin.locked_to_next = index > places.first and state.elements[index - 1].locked_to_next
        made.append(twin)
    return made


def _new_id(state: OpticalState) -> str:
    """An id no element has."""
    taken = {element.element_id for element in state.elements}
    while (new_id := new_element_id()) in taken:
        pass
    return new_id


def renew(state: OpticalState) -> None:
    """Make the return elements again from the first pass, in place. Nothing if the design has no
    return pass. What stands behind them is not moved (``return_pass_edits`` does that)."""
    places = layout(state)
    if places is None:
        return
    old = state.elements[places.mirror + 1 : places.last + 1]
    previous = {
        state.elements[places.twin(places.mirror + 1 + step)].element_id: element
        for step, element in enumerate(old)
    }
    made = return_elements(state, places, previous)
    made[-1].locked_to_next = old[-1].locked_to_next
    mirror = state.elements[places.mirror]
    # The gap behind the mirror is the one in front of it, met again.
    mirror.locked_to_next = state.elements[places.mirror - 1].locked_to_next
    mirror.medium_after = state.medium_behind(places.mirror - 1)
    state.elements[places.mirror + 1 : places.last + 1] = made


def match_ways(before: OpticalState, state: OpticalState) -> None:
    """After an edit of a design whose return pass is an instrument's (``owner``): give the part met
    twice, on both passes, the name and coating that the edit gave it on one of them."""
    places = layout(state)
    if places is None:
        return
    old = {element.element_id: element for element in before.elements}
    for index in range(places.first, places.mirror):
        part, met_again = state.elements[index], state.elements[places.twin(index)]
        was = old.get(met_again.element_id)
        for name in ("label", "coating"):
            if not hasattr(part, name):
                continue
            if was is not None and getattr(met_again, name) != getattr(was, name, None):
                setattr(part, name, getattr(met_again, name))
            setattr(met_again, name, getattr(part, name))


def difference(state: OpticalState) -> str | None:
    """How the return elements differ from the mirror images of the first pass; None if they do
    not, rounding apart (or there is no return pass)."""
    places = layout(state)
    if places is None:
        return None
    if places.first < 0 or places.count < 1 or places.last >= len(state.elements):
        return "there are not as many elements as it says"
    if problem := mirror_problem(state.elements[places.mirror]):
        return problem
    for index in range(places.first, places.mirror):
        if problem := element_problem(state, state.elements[index]):
            return problem
        if index > places.first and parts_light(state.elements[index]):
            return parting_reason(state.elements[index])
    if starts_inside_a_part(state, places.first):
        return f"the light would go back through only a piece of a part ({state.elements[places.first].name})"
    trial = replace(state, elements=list(state.elements))
    trial.elements[places.mirror] = copy.copy(state.elements[places.mirror])
    renew(trial)
    for index in range(places.mirror, places.last + 1):
        is_now, should_be = state.elements[index], trial.elements[index]
        if type(is_now) is not type(should_be) or (
            abs(is_now.z - should_be.z) > PLACE_TOLERANCE_MM
            or replace(is_now, z=0.0) != replace(should_be, z=0.0)
        ):
            return f"element {index} ({is_now.name}) is not the mirror image of the first pass"
    return None


def parting_reason(cube: AnyElement) -> str:
    """Why the light goes back no further than this cube."""
    return (
        f"{cube.name} sends the light coming back another way than it came, so that light meets "
        "nothing in front of it again"
    )


def default_first_element(state: OpticalState, mirror_index: int) -> int:
    """How far back the light goes unless told otherwise: to a cube that parts the light, or
    else to the first lens behind the last fold (or anything else it cannot go back through) in front of the mirror.

    Raises
    ------
    ValueError
        If there is no such lens.
    """
    first = None
    for index in range(mirror_index - 1, -1, -1):
        element = state.elements[index]
        if isinstance(element, PlacedMirror) or element_problem(state, element):
            break
        if parts_light(element):
            return index
        if turns_light(element):  # on both passes: a fold
            break
        if isinstance(element, PlacedLens) and not starts_inside_a_part(state, index):
            first = index
    if first is None:
        raise ValueError(
            "There is no lens just in front of this mirror to send the light back through: say "
            "which element it should go back as far as"
        )
    return first


def send_back_problem(state: OpticalState, mirror_index: int) -> str | None:
    """Why no light can be sent back from this element, however far; None if it can. The window
    greys the command out with it, before anything is asked."""
    if state.return_passes:
        return (
            "This design already has a return pass, and only one is possible for now. To send the "
            "light back another way, undo, or delete the mirror that sends it and put in a new one"
        )
    mirror = state.elements[mirror_index]
    if problem := mirror_problem(mirror):
        return f"The light cannot be sent back from here: {problem}"
    if mirror.assembly_id is not None:
        if mirror.assembly_id in state.instruments:
            return "The mirror is part of an instrument: detach it first"
        if assemblies.assembly_indices(state, mirror_index)[-1] > mirror_index:
            return "The mirror is in an assembly with what is behind it: split the assembly first"
    if mirror_index == 0:
        return "There is nothing in front of this mirror to send the light back through"
    if problem := element_problem(state, state.elements[mirror_index - 1]):
        return f"The light cannot be sent back: {problem}"
    return None


def how_far_back(state: OpticalState, mirror_index: int) -> tuple[list[int], str | None]:
    """The elements the light can go back as far as from a mirror, the nearest first, and why it
    can go no further (None: the last of them is the first on the bench)."""
    reachable: list[int] = []
    for index in range(mirror_index - 1, -1, -1):
        if problem := element_problem(state, state.elements[index]):
            return reachable, problem
        if not starts_inside_a_part(state, index):
            reachable.append(index)
        if parts_light(state.elements[index]):
            return reachable, parting_reason(state.elements[index])
    return reachable, None


def send_light_back(
    state: OpticalState, mirror_index: int, first_index: int | None = None
) -> ReturnPassLayout:
    """Send the light back from a mirror through the elements in front of it.

    What stood behind the mirror, the image plane included, goes behind the return pass, at the
    same distance.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    mirror_index : int
        A flat mirror at incidence 0.
    first_index : int, optional
        The element the light goes back as far as, itself included; by default as
        ``default_first_element``.

    Returns
    -------
    ReturnPassLayout
        Where the return pass stands.

    Raises
    ------
    ValueError
        If the design already has a return pass, the mirror cannot send the light back
        (``mirror_problem``), the light cannot go back through one of the elements
        (``element_problem``), or an assembly joins the mirror to what is behind it. Nothing
        is changed then.
    """
    if not 0 <= mirror_index < len(state.elements):
        raise ValueError(f"There is no element {mirror_index}")
    if problem := send_back_problem(state, mirror_index):
        raise ValueError(problem)
    mirror = state.elements[mirror_index]
    if first_index is None:
        first_index = default_first_element(state, mirror_index)
    if not 0 <= first_index < mirror_index:
        raise ValueError("The light can go back only as far as an element in front of the mirror")
    for element in state.elements[first_index:mirror_index]:
        if problem := element_problem(state, element):
            raise ValueError(f"The light cannot be sent back that far: {problem}")
    if starts_inside_a_part(state, first_index):
        raise ValueError(
            f"{state.elements[first_index].name} is only a piece of a part, and the light goes back "
            "through all of a part: choose the part's first element"
        )
    for element in state.elements[first_index + 1 : mirror_index]:
        if parts_light(element):
            raise ValueError(f"The light cannot be sent back that far: {parting_reason(element)}")

    places = ReturnPassLayout(first_index, mirror_index)
    trial = copy.deepcopy(replace(state, imported_from=None))  # the import record is large
    made = return_elements(trial, places, {})
    made[-1].locked_to_next = trial.elements[mirror_index].locked_to_next
    shift_mm = made[-1].back_z - mirror.z
    for element in trial.elements[mirror_index + 1 :]:
        element.z += shift_mm
    trial.elements[mirror_index + 1 : mirror_index + 1] = made
    trial.image_z += shift_mm
    if trial.evaluation_z is not None and trial.evaluation_z > mirror.z:
        trial.evaluation_z += shift_mm
    trial.return_passes = [ReturnPass(mirror.element_id, places.count)]
    settle_media(trial)
    for name in ("elements", "image_z", "evaluation_z", "return_passes"):
        setattr(state, name, getattr(trial, name))
    return places


def settle_media(state: OpticalState) -> None:
    """Make the return elements again, with the media of the gaps and the plates of catalogue
    scanners behind them, which depend on what stands in front.

    Raises
    ------
    ValueError
        If a black box would be beside an immersion medium, or an instrument's mirror between two
        media.
    """
    media.join_gap_media(state)
    renew(state)
    media.join_gap_media(state)
    scanner_parts.resync_parts(state)
    check_black_box_media(state)
    if problem := media.edge_mirror_problem(state):
        raise ValueError(problem)


def release(state: OpticalState, mirror_index: int | None = None) -> None:
    """End the return pass: its elements stay where they are, as ordinary elements that no
    longer follow the first pass.

    Raises
    ------
    ValueError
        If the design has no return pass, or it is not this mirror's.
    """
    places = layout(state)
    if places is None:
        raise ValueError("This design has no return pass")
    if mirror_index is not None and mirror_index != places.mirror:
        raise ValueError(
            f"Element {mirror_index} does not send the light back: element {places.mirror} does"
        )
    if owner(state) is not None:
        raise ValueError("The mirror is part of an instrument: detach it first")
    for index in range(places.mirror + 1, places.last + 1):
        # From now on each is a part of its own, so it shares nothing with the first pass.
        state.elements[index] = copy.deepcopy(state.elements[index])
    state.return_passes = []


# --------------------------------------------------------------------- for optimising a gap


def last_element_moves_by(state: OpticalState, gap_index: int) -> float:
    """How far (mm) the last element moves back for each mm a gap grows by: 1 on an ordinary
    bench, and 2 where the light passes the gap twice, or it stands in front of a run that keeps
    what is behind in its place (no cube parts the light there, ``ends_at_a_cube``)."""
    places = layout(state)
    if places is None:
        return 1.0
    gap = places.first_pass_gap(gap_index)
    if places.first <= gap < places.mirror:
        return 2.0
    is_in_front_of_run = (
        gap == places.first - 1 and gap >= 0 and not ends_at_a_cube(state)
    )  # the source gap moves all
    follows_the_parting = (
        places.last < len(state.elements) - 1 and not state.elements[places.last].locked_to_next
    )
    return 2.0 if is_in_front_of_run and follows_the_parting else 1.0


def shortest_gap_mm(state: OpticalState, gap_index: int) -> float:
    """The shortest a gap may be (mm) for the last return element to stay clear of what is behind
    it; 0 where the gap does not matter to that.

    Only the gap in front of the run does: closing it brings what is behind the return pass closer
    to the last return element, as both keep their distance from where the passes part.
    """
    places = layout(state)
    if places is None or gap_index != places.first - 1 or gap_index < 0:
        return 0.0
    if ends_at_a_cube(state):  # what is behind keeps its distance from the cube
        return 0.0
    last = state.elements[places.last]
    is_last = places.last == len(state.elements) - 1
    if state.image_gap_locked if is_last else last.locked_to_next:
        return 0.0
    if is_last:
        room_mm = state.image_z - gaps.MIN_IMAGE_GAP_MM - last.back_z
    else:
        behind = state.elements[places.last + 1]
        room_mm = behind.z - last.back_z - gaps.touching_gap_mm(last, behind)
    in_front, first = state.elements[gap_index], state.elements[places.first]
    return max(0.0, first.z - in_front.back_z - max(0.0, room_mm))


# ------------------------------------------------------------------------- the project file


def return_passes_to_file(state: OpticalState) -> list[dict]:
    """The return passes for a project file: the mirror by its index, as ids are not saved."""
    return [
        {"mirror": state.element_index(each.mirror_id), "element_count": each.element_count}
        for each in state.return_passes
    ]


def read_return_passes(state: OpticalState, data: object) -> str | None:
    """Give a design just read its return pass, and make the return elements exact.

    The elements in the file are what was designed. If they are not the mirror images of the
    first pass (a file changed by hand), they are kept as ordinary elements.

    Returns
    -------
    str or None
        Why the return pass was left out, or None.

    Raises
    ------
    ValueError
        If ``data`` is not a list of at most one return pass.
    """
    if not isinstance(data, list) or len(data) > 1:
        raise ValueError("it must be a list of at most one return pass")
    if not data:
        return None
    entry = data[0]
    if not isinstance(entry, dict) or set(entry) != {"mirror", "element_count"}:
        raise ValueError("a return pass has a mirror and an element_count")
    mirror, count = entry["mirror"], entry["element_count"]
    if type(mirror) is not int or type(count) is not int:
        raise ValueError("a return pass's mirror and element_count are whole numbers")
    if not 0 <= mirror < len(state.elements):
        raise ValueError(f"there is no element {mirror}")
    state.return_passes = [ReturnPass(state.elements[mirror].element_id, count)]
    problem = difference(state)
    if problem is not None:
        state.return_passes = []
        return problem
    renew(state)
    return None
