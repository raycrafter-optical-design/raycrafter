"""Live instruments (#377): assemblies that rebuild themselves when their inputs change.

An instrument is a recipe, an ``Instrument`` (its kind and inputs, ``raycrafter.core.state``),
plus the elements it made, which are an ordinary assembly on the bench
(``raycrafter.core.assemblies``). ``OpticalState.instruments`` holds the recipe under the
assembly's id. Each kind is a module of its own that builds the elements from the inputs
(``raycrafter.core.instrument_kinds``); ``KINDS`` lists them.

The rules (Rob, 2026-12-15):

- **Its elements change only through its inputs.** ``set_inputs`` builds them again in one
  edit (one undo step for the front end). Every other edit that would change them (moving one
  element against the others, changing a lens, a gap or a medium inside it, adding or deleting
  an element, splitting or flipping the assembly) is refused with a reason that points to the
  inputs or to Detach: ``OpticalModel`` checks each such edit with ``edit_problem`` and puts
  the bench back if it fails. A gap inside it is refused before that, with the same pointer
  (``gaps.fixed_in_assembly_reason``, #398).
- **Moving the whole instrument is allowed**, as is anything that changes no element of it:
  naming it or its elements, giving its lenses a coating (#316), making one of them the stop
  or the back aperture, the gaps and media either side of it.
- **Detach** (``detach``) forgets the recipe and splits the assembly: its elements stay where
  they are, as single elements with the gaps between them unlocked, and are never rebuilt.
- **Rebuilding keeps its place.** Its front stays where it is; everything behind it (the
  elements, the image plane, the evaluation plane) moves by the change in its length, so the
  gaps behind it are kept. An evaluation plane inside the instrument keeps its place as a
  fraction of the instrument's length (the Fourier plane of a relay stays its Fourier plane).
  Each new element takes the id, name, the coating the user gave it and the stop or
  back-aperture mark of the old one at the same position (so selections and per-element
  tolerances survive), and the last keeps the lock and medium of the gap behind the instrument.
- **A kind may bring a stop and an image** (``InstrumentKind.stop_index``,
  ``focus_behind_mm``): placed on a bench with no stop, that element becomes the stop and the
  fields fill it; placed last, the image plane goes to the instrument's focus. A rebuild of
  the last instrument keeps the image plane where it was relative to that focus (a focus
  moved by hand stays as far off it), unless the image gap is locked.
- **Scanners in an instrument** scan as any on the bench: a rebuild makes the fields again
  (``scanners.sync_fields``). An instrument with light of its own (``InstrumentKind.light``) sets it
  when it is placed first on the path, and leaves it to the user after that.
- **A telescope sets the fields** (#459): placing or rebuilding one makes them a beam on the
  axis and one at the edge of the field seen, at the wavelengths they had
  (``telescope_fields``), so the edge follows the eyepiece.
- **Its results** (``instrument_results``) are its kind's.
- A design file keeps both the recipe and the elements (``instruments_to_file``); opening it
  does not rebuild, so the elements are exactly those saved. A user part saved from an
  instrument keeps the recipe too (``recipe_to_file``, #398): it is built again when the part
  is read, and placing it (``insert_instrument``) makes a live instrument, as the Instruments
  menu does. A ZMX file holds only the elements (Save ZMX says the recipe is left out).
- **Retired kinds** (``RETIRED_KINDS``, #453): a file or user part saved with the scanner
  relay, the OAP scanner relay or the galvo pair opens with its elements and assembly as they
  were, but detached (a plain assembly), with a note saying so.

This module has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import fields, replace

import numpy as np

from raycrafter.core import (
    assemblies,
    beam_expander_parts,
    beam_profile,
    cage_cubes,
    diesel2p,
    gaps,
    hubble,
    lens_coating,
    media,
    newtonian,
    parabolic_scan_engine,
    placement,
    polarisation,
    refractor,
    relay_4f,
    remote_focusing,
    scanners,
    sct,
    stop,
    telescope_fields,
    tunable_lens,
    twinkle,
)
from raycrafter.core.instrument_kinds import InstrumentKind, InstrumentLight, InstrumentResult
from raycrafter.core.materials import AIR, material_in_text
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    BeamField,
    BeamProfile,
    Instrument,
    InstrumentInput,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    ReturnPass,
    bends_nothing,
)

# The kinds of instrument, by name, in the order the Instruments menu lists them.
KINDS: dict[str, InstrumentKind] = {
    kind.name: kind
    for kind in (
        relay_4f.KIND,
        beam_expander_parts.KIND,
        tunable_lens.KIND,
        newtonian.KIND,
        refractor.KIND,
        sct.KIND,
        hubble.KIND,
        cage_cubes.KIND,
        parabolic_scan_engine.KIND,
        diesel2p.KIND,
        twinkle.KIND,
        remote_focusing.KIND,
        remote_focusing.PLAY_KIND,
    )
}

# Element attributes that an edit may change without changing the instrument: where it is
# (the whole instrument moves), names, the coatings given to lenses, roles, and which assembly id
# it has (checked apart).
_FREE_ATTRIBUTES = {"z", "label", "coating", "is_stop", "is_back_aperture", "assembly_id"}
# Those of the last element that belong to the gap behind the instrument, not to it.
_GAP_BEHIND_ATTRIBUTES = {"locked_to_next", "medium_after"}
# Those of a catalogue scanner's mirror that follow the number of mirrors in front of it
# (``scanner_parts.resync_parts``): a fold mirror put in front of the instrument does not change it.
_SCANNER_PART_ATTRIBUTES = {"outline_mm"}
Z_TOLERANCE_MM = 1e-9  # positions may differ by rounding after the instrument is moved


def kind_of(name: str) -> InstrumentKind:
    """The kind of instrument called ``name`` (a key of ``KINDS``).

    Raises
    ------
    ValueError
        If there is no such kind.
    """
    if name not in KINDS:
        known = ", ".join(repr(kind) for kind in KINDS)
        raise ValueError(f"There is no instrument kind {name!r}; the kinds are {known}")
    return KINDS[name]


def has_telescope(state: OpticalState) -> bool:
    """True if a live instrument of a telescope kind (``InstrumentKind.is_telescope``) is on the
    bench. A detached one is only its elements, so it does not count. Cheap: safe on the fast
    path."""
    return any(KINDS[instrument.kind].is_telescope for instrument in state.instruments.values())


def instrument_id(state: OpticalState, element_index: int) -> int | None:
    """The id of the instrument this element belongs to (its assembly's id), or None."""
    assembly_id = state.elements[element_index].assembly_id
    return assembly_id if assembly_id in state.instruments else None


def instrument_of(state: OpticalState, element_index: int) -> Instrument:
    """The instrument this element belongs to.

    Raises
    ------
    ValueError
        If it belongs to none.
    """
    assembly_id = instrument_id(state, element_index)
    if assembly_id is None:
        raise ValueError(f"Element {element_index} is not part of an instrument")
    return state.instruments[assembly_id]


def single_part_indices(state: OpticalState, element_index: int) -> list[int] | None:
    """The elements of the single-part instrument (``InstrumentKind.single_part``, a cage
    cube) that this element is in, left to right; None if it is in none."""
    assembly_id = instrument_id(state, element_index)
    if assembly_id is None or not kind_of(state.instruments[assembly_id].kind).single_part:
        return None
    return assemblies.assembly_indices(state, element_index)


def cage_cube_indices(state: OpticalState, element_index: int) -> list[int] | None:
    """``single_part_indices`` for a cage cube only: None for any other part."""
    members = single_part_indices(state, element_index)
    if members is None or instrument_of(state, element_index).kind != cage_cubes.KIND_NAME:
        return None
    return members


def rename_single_part(state: OpticalState, element_index: int, name: str) -> None:
    """Name the single-part instrument (a cage cube) holding this element; blank gives it
    back its kind's default name (``InstrumentKind.default_name``)."""
    assembly_id = instrument_id(state, element_index)
    assert assembly_id is not None
    instrument = state.instruments[assembly_id]
    state.assembly_names[assembly_id] = name.strip() or kind_of(instrument.kind).default_name(
        instrument.inputs
    )


def describe_part(state: OpticalState, element_index: int) -> str:
    """A single-part instrument (a cage cube) in a few words, for its name tag: its name, then
    its summary, e.g. "DFM1/M · mirror, turns the light to +y"."""
    assembly_id = instrument_id(state, element_index)
    assert assembly_id is not None
    instrument = state.instruments[assembly_id]
    kind = kind_of(instrument.kind)
    name = instrument_name(state, assembly_id)
    return name if kind.summary is None else f"{name} \u00b7 {kind.summary(instrument.inputs)}"


def instrument_name(state: OpticalState, assembly_id: int) -> str:
    """What the instrument is called: its assembly's name (its kind's title unless renamed)."""
    return state.assembly_names[assembly_id]


def built_elements(
    kind: InstrumentKind, inputs: Mapping[str, InstrumentInput], front_z: float
) -> list[AnyElement]:
    """The elements ``kind`` builds from ``inputs``, with the first's front at ``front_z``.

    Raises
    ------
    ValueError
        If the builder refuses the inputs, or makes fewer than two elements or ones out of
        order (a fault in the kind's module).
    """
    new_elements = kind.build(inputs)
    if len(new_elements) < 2:
        raise ValueError(f"A {kind.title} must be two or more elements; its builder made fewer")
    shift_mm = front_z - new_elements[0].z
    for element in new_elements:
        element.z += shift_mm
    if any(
        back.z < front.z - Z_TOLERANCE_MM for front, back in zip(new_elements, new_elements[1:])
    ):
        raise ValueError(f"The {kind.title}'s builder made its elements out of order")
    return new_elements


def add_instrument(
    state: OpticalState,
    kind_name: str,
    inputs: Mapping[str, object] | None = None,
    front_z: float | None = None,
) -> int:
    """Build an instrument and put it on the bench as an assembly named after its kind.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    kind_name : str
        Which kind (a key of ``KINDS``).
    inputs : mapping, optional
        Inputs to set; the others take their defaults.
    front_z : float, optional
        Where its front goes (mm). By default, ``placement.LENS_GAP_MM`` behind the last
        element (or at ``placement.INITIAL_LENS_Z`` on an empty bench), or the nearest free
        place to that (``placement.free_front_z``).

    Returns
    -------
    int
        The instrument's id (its assembly's).

    Raises
    ------
    ValueError
        If the kind or an input is unknown, an input is not allowed, the instrument does
        not fit there (``placement.insert_elements``). Nothing is changed then.
    """
    kind = kind_of(kind_name)
    checked = kind.checked_inputs(inputs or {})
    new_elements = built_elements(kind, checked, 0.0)
    if front_z is None:
        # "Behind the last element": not in front of it because that gap is locked (#521)
        placement.refuse_if_image_gap_locked(state, "add an element behind the last one")
        wanted_z = (
            state.last_back_z() + placement.LENS_GAP_MM
            if state.elements
            else placement.INITIAL_LENS_Z
        )
        front_z = placement.free_front_z(state, new_elements, wanted_z)
        if front_z is None:
            raise ValueError(f"There is no room for a {kind.title} on the bench")
    for element in new_elements:
        element.z += front_z
    new_indices = insert_instrument(state, Instrument(kind.name, checked), new_elements)
    assembly_id = state.elements[new_indices[0]].assembly_id
    assert assembly_id is not None  # two or more elements become an assembly
    return assembly_id


def insert_instrument(
    state: OpticalState,
    instrument: Instrument,
    new_elements: list[AnyElement],
    max_image_z: float = np.inf,
    assembly_name: str | None = None,
) -> list[int]:
    """Put the elements an instrument's recipe builds on the bench at their own z, as that
    live instrument: how ``add_instrument`` and placing a user part that holds one (#398) end.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    instrument : Instrument
        The recipe: its kind and inputs.
    new_elements : list of AnyElement
        What the recipe builds (``built_elements``), anywhere along the axis, as one run; the
        caller chooses a free place (``placement.free_front_z``). Their names and marks may
        differ: a user part keeps those. A stop mark is dropped for a kind that brings its
        own stop (``InstrumentKind.stop_index``), whose element then becomes the stop as when
        the instrument is built from the Instruments menu.
    max_image_z : float
        As in ``placement.insert_elements``.
    assembly_name : str, optional
        The name of the new assembly; by default the kind's (``InstrumentKind.default_name``).

    Returns
    -------
    list of int
        The indices of the new elements.

    Raises
    ------
    ValueError
        If the kind or an input is unknown or not allowed, the elements are not those the
        recipe builds, or they do not fit there (``placement.insert_elements``). Nothing is
        changed then.
    """
    kind = kind_of(instrument.kind)
    checked = kind.checked_inputs(instrument.inputs)
    if not new_elements or not _same_instrument(
        built_elements(kind, checked, new_elements[0].z), new_elements, ignore_marks=True
    ):
        raise ValueError(f"These elements are not the {kind.title} that its inputs build")
    _check_mirrors_in_air(state, kind, new_elements)
    if kind.return_pass is not None and state.return_passes:
        raise ValueError(
            f"This design already has light sent back by a mirror, so it has no room for a {kind.title}"
        )
    stop_marks = [element.is_stop for element in new_elements]
    if kind.stop_index is not None:
        for element in new_elements:
            element.is_stop = (
                False  # the kind's own stop rule decides (``_take_up_stop_and_focus``)
            )
    try:
        new_indices = placement.insert_elements(
            state, new_elements, max_image_z, assembly_name or kind.default_name(checked)
        )
    except ValueError:
        for element, was_stop in zip(new_elements, stop_marks):
            element.is_stop = was_stop  # refused: the caller's elements are as they were
        raise
    assembly_id = state.elements[new_indices[0]].assembly_id
    assert assembly_id is not None  # two or more elements become an assembly
    state.instruments[assembly_id] = Instrument(kind.name, checked)
    _take_up_return_pass(state, kind, checked, new_indices[0])
    if kind.beam_diameter_mm is not None and not any(stop_marks):
        # The inputs say how wide the beam is: it does not fill the stop of an objective in it,
        # which ``insert_elements`` made the design's.
        for index in new_indices:
            if state.elements[index].is_stop:
                state.elements[index].is_stop = False
                state.fields_fill_stop = False
    _take_up_stop_and_focus(state, kind, checked, new_indices)
    if new_indices[0] == 0 and kind.light is not None:
        _take_up_light(state, _light_of(kind, kind.light, checked))
    telescope_fields.set_telescope_fields(state, kind, checked)
    return new_indices


def _take_up_return_pass(
    state: OpticalState, kind: InstrumentKind, inputs: Mapping[str, InstrumentInput], first: int
) -> None:
    """For a kind with a mirror that sends the light back: say so of its elements, the first of
    which is at index ``first`` (``InstrumentKind.return_pass``)."""
    if kind.return_pass is None:
        return
    count = kind.return_pass(inputs)
    state.return_passes = [ReturnPass(state.elements[first + count].element_id, count)]


def _light_of(
    kind: InstrumentKind, light: InstrumentLight, inputs: Mapping[str, InstrumentInput]
) -> InstrumentLight:
    """The kind's light, as wide as its inputs say if they do."""
    if kind.beam_diameter_mm is None:
        return light
    return replace(light, diameter_mm=kind.beam_diameter_mm(inputs))


def _take_up_light(state: OpticalState, light: InstrumentLight) -> None:
    """Make the light the one an instrument at the front of the bench is made for: one beam, at
    every scan point of the scanners, the one on the axis selected."""
    state.fields = [BeamField(diameter_mm=light.diameter_mm, wavelength_nm=light.wavelength_nm)]
    state.selected_field_index = 0
    state.set_aside_fields = ()  # they belonged to the fields replaced
    state.beam_profile = BeamProfile.GAUSSIAN if light.gaussian else BeamProfile.UNIFORM
    state.gaussian_fill_factor = beam_profile.DEFAULT_FILL_FACTOR  # the 1/e^2 diameter
    if light.source_gap_mm:
        state.source_z = max(state.elements[0].z - light.source_gap_mm, AXIS_START_Z)
        state.source_gap_locked = False  # a lock would put it back at the first lens
    if light.polarised:
        polarisation.set_source(state, "linear", 90.0)
    scanners.set_scan_pattern(state, light.scan_pattern.value)


def _take_up_stop_and_focus(
    state: OpticalState,
    kind: InstrumentKind,
    inputs: Mapping[str, InstrumentInput],
    new_indices: list[int],
) -> None:
    """Make the kind's stop element the stop, filled, if the bench has none; and put the image
    plane at the kind's focus if the instrument is the last thing on the bench."""
    if kind.stop_index is not None and stop.stop_index(state) is None:
        stop.set_stop(state, new_indices[kind.stop_index])
        if not stop.fill_refusal(state):
            stop.set_fields_fill_stop(state, True)
    if kind.focus_behind_mm is not None and new_indices[-1] == len(state.elements) - 1:
        state.image_z = state.elements[-1].back_z + kind.focus_behind_mm(inputs)
        if kind.image_medium != AIR:
            media.set_gap_medium(state, new_indices[-1], kind.image_medium)


def _check_mirrors_in_air(
    state: OpticalState, kind: InstrumentKind, new_elements: list[AnyElement]
) -> None:
    """Refuse an instrument with a mirror at its front or back in a gap with a medium: its
    inside is air, and a mirror reflects in one medium (#432)."""
    elements_in_front = sum(element.z < new_elements[0].z for element in state.elements)
    medium = state.medium_behind(elements_in_front - 1)
    edges = (new_elements[0], new_elements[-1])
    if medium != AIR and any(isinstance(element, PlacedMirror) for element in edges):
        raise ValueError(
            f"The {kind.title} cannot stand in {material_in_text(medium)}: it is built in "
            "air, and its mirror would be between two media. Put it in an air gap."
        )


def set_inputs(state: OpticalState, element_index: int, changes: Mapping[str, object]) -> None:
    """Change some of an instrument's inputs and build its elements again, in its place.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    element_index : int
        Any element of the instrument.
    changes : mapping
        The inputs to change, by name; the others keep their values.

    Raises
    ------
    ValueError
        If the element is in no instrument, an input is unknown or not allowed, the new
        elements would overlap a neighbour or break the rules for the source plane. Nothing is
        changed then. A telescope sets the fields afresh (``telescope_fields``).
    """
    assembly_id = instrument_id(state, element_index)
    if assembly_id is None:
        raise ValueError(f"Element {element_index} is not part of an instrument")
    instrument = state.instruments[assembly_id]
    kind = kind_of(instrument.kind)
    inputs = kind.checked_inputs(changes, instrument.inputs)
    members = assemblies.assembly_indices(state, element_index)
    first, last = members[0], members[-1]
    old_elements = state.elements[first : last + 1]
    new_elements = built_elements(kind, inputs, old_elements[0].z)
    counterparts: list[AnyElement | None] = list(old_elements[: len(new_elements)])
    counterparts += [None] * (len(new_elements) - len(counterparts))
    if kind.return_pass is not None:
        counterparts = _counterparts(
            old_elements, built_elements(kind, instrument.inputs, old_elements[0].z), new_elements
        )
    elif kind.single_part and _is_same_parts_reordered(old_elements, new_elements):
        # A tunable lens turned round. (A relay whose focal lengths are swapped is not turned.)
        of_part = {getattr(each, "part_number", ""): each for each in old_elements}
        counterparts = [of_part[getattr(each, "part_number", "")] for each in new_elements]
    _take_over(old_elements[-1], counterparts, new_elements, assembly_id)
    shift_mm = new_elements[-1].back_z - old_elements[-1].back_z

    # Check on copies first, so that a refusal leaves the bench as it was.
    behind = [copy.copy(element) for element in state.elements[last + 1 :]]
    for element in behind:
        element.z += shift_mm
    trial = replace(state, elements=state.elements[:first] + new_elements + behind)
    placement.keep_source_gap(trial, placement.source_gap_mm(state))
    problem = placement.source_plane_problem(trial)
    if problem is None:
        problem = _overlap_problem(state, trial, first, last, len(new_elements))
    if problem is not None:
        raise ValueError(f"The {instrument_name(state, assembly_id)} cannot be rebuilt. {problem}")

    lost_stop = any(element.is_stop for element in old_elements) and not any(
        element.is_stop for element in new_elements
    )
    old_focus_z = _focus_z(kind, instrument.inputs, old_elements[-1].back_z)
    new_focus_z = _focus_z(kind, inputs, new_elements[-1].back_z)
    is_last = last == len(state.elements) - 1
    for element in state.elements[last + 1 :]:
        element.z += shift_mm
    state.elements[first : last + 1] = new_elements
    state.source_z = trial.source_z
    if (
        is_last
        and old_focus_z is not None
        and new_focus_z is not None
        and not (new_elements[-1].locked_to_next)
    ):
        # As far off its focus as it was, but never on or in front of the last element.
        state.image_z = max(
            state.image_z + new_focus_z - old_focus_z,
            new_elements[-1].back_z + gaps.minimum_image_gap_mm(state),
        )
    else:
        state.image_z += shift_mm  # the image plane is always behind the last element
    if state.evaluation_z is not None:
        state.evaluation_z = _moved_with_instrument(
            state.evaluation_z, old_elements, new_elements[-1].back_z
        )
    if lost_stop:
        state.fields_fill_stop = False  # the stop has gone, and with it what was to be filled
    if state.assembly_names.get(assembly_id) == kind.default_name(instrument.inputs):
        state.assembly_names[assembly_id] = kind.default_name(inputs)  # not renamed by the user
    state.instruments[assembly_id] = Instrument(kind.name, inputs)
    _take_up_return_pass(state, kind, inputs, first)
    if kind.beam_diameter_mm is not None and all(map(bends_nothing, state.elements[:first])):
        old_mm, new_mm = kind.beam_diameter_mm(instrument.inputs), kind.beam_diameter_mm(inputs)
        if new_mm != old_mm:
            for light in state.fields:
                if isinstance(light, BeamField):
                    light.diameter_mm = new_mm
    scanners.sync_fields(state)  # the fields of its scanners, if it has any
    telescope_fields.set_telescope_fields(state, kind, inputs)


def _focus_z(
    kind: InstrumentKind, inputs: Mapping[str, InstrumentInput], back_z: float
) -> float | None:
    """Where the instrument's own focus is, with its last element's back at ``back_z`` (mm);
    None for a kind that forms no image of its own."""
    if kind.focus_behind_mm is None:
        return None
    return back_z + kind.focus_behind_mm(inputs)


def _moved_with_instrument(z_mm: float, old_elements: list[AnyElement], new_back_z: float) -> float:
    """Where a plane at ``z_mm`` goes when the instrument ``old_elements`` is rebuilt with its
    front kept and its back at ``new_back_z``: in front of it, nowhere; inside it, to the same
    fraction of its length; behind it, by the change in its length."""
    front_z, old_back_z = old_elements[0].z, old_elements[-1].back_z
    if z_mm <= front_z:
        return z_mm
    if z_mm >= old_back_z:
        return z_mm + new_back_z - old_back_z
    fraction = (z_mm - front_z) / (old_back_z - front_z)  # the instrument has length here
    return front_z + fraction * (new_back_z - front_z)


def _is_same_parts_reordered(
    old_elements: list[AnyElement], new_elements: list[AnyElement]
) -> bool:
    """True if the two are the same lenses, all different, in another order."""
    old_names, new_names = (
        [getattr(each, "part_number", "") for each in elements]
        for elements in (old_elements, new_elements)
    )
    if old_names == new_names or len(set(old_names)) < len(old_names):
        return False
    return sorted(old_names) == sorted(new_names)


def _counterparts(
    old_elements: list[AnyElement], old_built: list[AnyElement], new_elements: list[AnyElement]
) -> list[AnyElement | None]:
    """For each new element of an instrument whose elements the builder names, the old one it takes
    the place of: the one that was built with the same name, the first with the first and so on.
    ``old_built`` is what the old inputs build. An old one is given the new one's name in place
    of the one it was built with, so that only a name the user gave it is kept."""
    waiting: dict[str, list[tuple[AnyElement, AnyElement]]] = {}
    for old, built in zip(old_elements, old_built, strict=True):
        waiting.setdefault(built.label, []).append((old, built))
    found: list[AnyElement | None] = []
    for element in new_elements:
        same = waiting.get(element.label, [])
        if not same:
            found.append(None)
            continue
        old, built = same.pop(0)
        if _is_other_part(built, element):
            old = replace(old)
            if isinstance(old, PlacedLens) and isinstance(element, PlacedLens):
                old.coating = element.coating  # that of the part now there
        found.append(old)
    return found


def _is_other_part(built: AnyElement, element: AnyElement) -> bool:
    """True if two lenses are not the same part."""
    return (
        isinstance(built, PlacedLens)
        and isinstance(element, PlacedLens)
        and built.part_number != element.part_number
    )


def _take_over(
    old_last: AnyElement,
    counterparts: list[AnyElement | None],
    new_elements: list[AnyElement],
    assembly_id: int,
) -> None:
    """Give the new elements of an instrument what the old ones had that is not the builder's:
    each the id, name, coating and roles of the old one it takes the place of (a role only where
    the element is of the same type), all the assembly and its locked inner gaps, and the last the
    lock and medium of the gap behind the instrument (behind ``old_last``)."""
    for element, old in zip(new_elements, counterparts, strict=True):
        element.assembly_id = assembly_id
        element.locked_to_next = True
        if old is not None:
            element.element_id = old.element_id
            element.label = old.label
            lens_coating.keep_coating(old, element)
            if type(old) is type(element):
                element.is_stop = old.is_stop
                element.is_back_aperture = old.is_back_aperture
    new_elements[-1].locked_to_next = old_last.locked_to_next
    new_elements[-1].medium_after = old_last.medium_after


def _overlap_problem(
    state: OpticalState, trial: OpticalState, first: int, last: int, new_count: int
) -> str | None:
    """Why the rebuilt instrument (elements ``first`` to ``first + new_count - 1`` of
    ``trial``, which were ``first`` to ``last`` of ``state``) would overlap a neighbour; None
    if it does not."""
    pairs = []
    if first > 0:
        pairs.append((first - 1, first, first - 1, first))
    if last + 1 < len(state.elements):
        pairs.append((first + new_count - 1, first + new_count, last, last + 1))
    for new_front, new_back, old_front, old_back in pairs:
        excess_mm = gaps.new_overlap_mm(
            trial.elements[new_front],
            trial.elements[new_back],
            state.elements[old_front],
            state.elements[old_back],
        )
        if excess_mm:
            return f"It would overlap its neighbour: move that {excess_mm:.1f} mm away first"
    return None


def detach(state: OpticalState, element_index: int) -> None:
    """Make an instrument single elements: they stay where they are, the gaps between them are
    unlocked, and they are never rebuilt. If one of them is a mirror that sends the light back,
    the way back then follows each of them (``return_pass``).

    Raises
    ------
    ValueError
        If the element is in no instrument, or in a single-part one (a cage cube).
    """
    assembly_id = instrument_id(state, element_index)
    if assembly_id is None:
        raise ValueError(f"Element {element_index} is not part of an instrument")
    kind = kind_of(state.instruments[assembly_id].kind)
    if kind.single_part:
        raise ValueError(f"A {kind.title.lower()} is one part: it cannot be detached")
    del state.instruments[assembly_id]
    members = [element for element in state.elements if element.assembly_id == assembly_id]
    for element in members:
        element.assembly_id = None
    for element in members[:-1]:  # the gap behind the instrument keeps its lock
        element.locked_to_next = False
    state.assembly_names.pop(assembly_id, None)


def remove_instrument(state: OpticalState, element_index: int) -> None:
    """Take an instrument, every element of it, off the bench.

    Raises
    ------
    ValueError
        If the element is in no instrument, or removing it is refused
        (``placement.delete_element``). Nothing is changed then.
    """
    assembly_id = instrument_id(state, element_index)
    if assembly_id is None:
        raise ValueError(f"Element {element_index} is not part of an instrument")
    trial = copy.deepcopy(state)
    if kind_of(trial.instruments[assembly_id].kind).return_pass is not None:
        trial.return_passes = []
    del trial.instruments[assembly_id]
    for index in reversed(assemblies.assembly_indices(trial, element_index)):
        placement.delete_element(trial, index)
    for state_field in fields(state):
        setattr(state, state_field.name, getattr(trial, state_field.name))


def instrument_results(state: OpticalState, element_index: int) -> list[InstrumentResult]:
    """What the instrument of this element shows about itself: its kind's ``results``,
    warnings first.

    Raises
    ------
    ValueError
        If the element is in no instrument.
    """
    assembly_id = instrument_id(state, element_index)
    if assembly_id is None:
        raise ValueError(f"Element {element_index} is not part of an instrument")
    return _results(state, assembly_id)


def _results(state: OpticalState, assembly_id: int) -> list[InstrumentResult]:
    """``instrument_results`` of the instrument with this id."""
    instrument = state.instruments[assembly_id]
    kind = kind_of(instrument.kind)
    results = kind.results(instrument.inputs)
    return sorted(results, key=lambda result: not result.warning)  # a stable sort


def describe(state: OpticalState, assembly_id: int) -> str:
    """The instrument in one line for the report, e.g.
    "4f relay: f1 = 100 mm, f2 = 200 mm, Ø = 25.4 mm (M = -2, length = 600 mm)"."""
    instrument = state.instruments[assembly_id]
    kind = kind_of(instrument.kind)
    name = instrument_name(state, assembly_id)
    title = name if name == kind.title else f"{name} ({kind.title})"
    results = ", ".join(result.text() for result in _results(state, assembly_id))
    return f"{title}: {kind.inputs_text(instrument.inputs)} ({results})"


# ------------------------------------------------------------------ the guard


def edit_problem(before: OpticalState, after: OpticalState) -> str | None:
    """Why an edit that turned ``before`` into ``after`` may not be made: it changed an
    instrument's elements other than by moving the whole instrument. None if it did not.

    ``OpticalModel`` calls this after each edit that can change elements, and puts the bench
    back if it gives a reason (the module docstring has the rules).
    """
    for assembly_id, instrument in before.instruments.items():
        old_elements = [
            element for element in before.elements if element.assembly_id == assembly_id
        ]
        new_elements = [element for element in after.elements if element.assembly_id == assembly_id]
        unchanged = after.instruments.get(assembly_id) == instrument and _same_instrument(
            old_elements, new_elements
        )
        if not unchanged:
            return own_parts_reason(instrument, instrument_name(before, assembly_id))
    return None


def own_parts_reason(instrument: Instrument, name: str) -> str:
    """Why the elements of an instrument called ``name`` may not be changed one by one."""
    kind = kind_of(instrument.kind)
    if kind.single_part:  # a cage cube cannot be detached
        facing = next((spec.label for spec in kind.inputs if spec.name == "facing"), None)
        turning = "" if facing is None else f' ("{facing}" turns it round)'
        return f"The {name} is one part: change it as a whole{turning}, or delete it"
    return (
        f"The {name} is an instrument: its elements change only through its inputs. "
        "Change those, or Detach it to edit it freely"
    )


def _same_instrument(
    old_elements: list[AnyElement], new_elements: list[AnyElement], ignore_marks: bool = False
) -> bool:
    """True if the two runs are the same elements in the same places relative to the first,
    allowing for whatever ``_FREE_ATTRIBUTES`` and the gap behind may change; with
    ``ignore_marks``, for any locks and medium inside the run too (a run not yet placed has
    none)."""
    if len(old_elements) != len(new_elements) or not old_elements:
        return False
    old_front_z, new_front_z = old_elements[0].z, new_elements[0].z
    for position, (old, new) in enumerate(zip(old_elements, new_elements)):
        if type(old) is not type(new):
            return False
        if abs((old.z - old_front_z) - (new.z - new_front_z)) > Z_TOLERANCE_MM:
            return False
        ignored = _FREE_ATTRIBUTES
        if ignore_marks or position == len(old_elements) - 1:
            ignored = ignored | _GAP_BEHIND_ATTRIBUTES
        if isinstance(old, PlacedMirror) and old.scan is not None and old.scan.part is not None:
            ignored = ignored | _SCANNER_PART_ATTRIBUTES
        for attribute in fields(old):
            if attribute.compare and attribute.name not in ignored:
                if getattr(old, attribute.name) != getattr(new, attribute.name):
                    return False
    return True


# ------------------------------------------------------------------ project files


def instruments_to_file(state: OpticalState) -> list[dict]:
    """The instruments as a project file holds them: one entry per instrument, by assembly id,
    with its kind and inputs (its elements are saved with the others)."""
    return [
        {"assembly": assembly_id, "kind": instrument.kind, "inputs": dict(instrument.inputs)}
        for assembly_id, instrument in sorted(state.instruments.items())
    ]


# The kinds removed in #453, by name, with what to call each: a file or part saved with one
# opens with its elements and assembly, detached.
RETIRED_KINDS = {
    "scanner_relay": "scanner relay",
    "oap_scanner_relay": "OAP scanner relay",
    "galvo_pair": "galvo pair",
}

INSTRUMENT_KEYS = ["assembly", "kind", "inputs"]
RECIPE_KEYS = ["kind", "inputs"]  # a user part's instrument (#398)


def recipe_to_file(instrument: Instrument) -> dict:
    """An instrument's recipe as a user part file holds it: its kind and inputs."""
    return {"kind": instrument.kind, "inputs": dict(instrument.inputs)}


def recipe_from_file(data: object) -> Instrument:
    """The recipe from a user part file (``recipe_to_file``), checked as
    ``instruments_from_file`` checks a project file's.

    Raises
    ------
    ValueError
        Saying what is wrong, if anything is: an unknown kind (say, of a newer RayCrafter),
        missing or unknown inputs, or values the kind does not allow.
    """
    if not isinstance(data, dict) or sorted(data) != sorted(RECIPE_KEYS):
        raise ValueError(f"its instrument must be an object with the keys {', '.join(RECIPE_KEYS)}")
    return _checked_recipe(data["kind"], data["inputs"], "its instrument")


def retired_note(kind_name: str, where: str) -> str:
    """What a file says when it opens a ``where`` (e.g. "assembly 'Scanner relay'") that was an
    instrument of a retired kind (``RETIRED_KINDS``)."""
    return (
        f"The {where} was an instrument of the kind '{RETIRED_KINDS[kind_name]}', which "
        "RayCrafter no longer has (#453): its elements are kept as a plain assembly, to be "
        "edited as any other."
    )


def instruments_from_file(
    data: object,
    assembly_names: Mapping[int, str],
    notes: list[str] | None = None,
    prefix: str = "",
) -> dict[int, Instrument]:
    """The instruments from a project file's ``instruments`` list (``instruments_to_file``).

    Each must name an assembly of the design, once, a known kind, and every input of that kind
    with a value it allows, except that an input the kind gained later
    (``InputSpec.may_be_absent``) may be missing and then takes the value that builds what the
    file was saved with (its default). The elements are not rebuilt: the file's are kept.

    An instrument of a retired kind (``RETIRED_KINDS``) is left out: its assembly stays a plain
    one, and ``notes``, if given, says so (starting with ``prefix``, as the other notes do).

    Raises
    ------
    ValueError
        Saying what is wrong, if anything is.
    """
    if not isinstance(data, list):
        raise ValueError("it is not a list")
    instruments: dict[int, Instrument] = {}
    for index, entry in enumerate(data):
        where = f"instrument {index}"
        if not isinstance(entry, dict) or sorted(entry) != sorted(INSTRUMENT_KEYS):
            raise ValueError(
                f"{where} must be an object with the keys {', '.join(INSTRUMENT_KEYS)}"
            )
        assembly_id = entry["assembly"]
        if isinstance(assembly_id, bool) or not isinstance(assembly_id, int):
            raise ValueError(f"{where}: assembly must be an assembly's id")
        if assembly_id not in assembly_names:
            raise ValueError(f"{where}: there is no assembly {assembly_id}")
        if assembly_id in instruments:
            raise ValueError(f"{where}: assembly {assembly_id} is already an instrument")
        if entry["kind"] in RETIRED_KINDS:
            if notes is not None:
                assembly = f"assembly {assembly_names[assembly_id]!r}"
                notes.append(f"{prefix}{retired_note(entry['kind'], assembly)}")
            continue
        instruments[assembly_id] = _checked_recipe(entry["kind"], entry["inputs"], where)
    return instruments


def _checked_recipe(kind_name: object, inputs: object, where: str) -> Instrument:
    """The recipe of a known kind with every input it needs and allows, from a file; a
    ValueError, starting with ``where``, saying what is wrong."""
    kind = kind_of(str(kind_name))
    if not isinstance(inputs, dict):
        raise ValueError(f"{where}: inputs must be an object")
    inputs = {name: value for name, value in inputs.items() if name not in kind.retired_inputs}
    expected = [spec.name for spec in kind.inputs]
    # An input the kind gained after the file or part was saved (``InputSpec.may_be_absent``,
    # the Newtonian's coma corrector, #411) may be missing: it takes the value that builds what
    # was saved (a default that builds it: older files must open as they were).
    # Any other missing input means the file is broken.
    may_be_absent = {spec.name for spec in kind.inputs if spec.may_be_absent}
    if not set(expected) - may_be_absent <= set(inputs) <= set(expected):
        raise ValueError(f"{where}: a {kind.title} has the inputs {', '.join(expected)}")
    absent = {
        spec.name: spec.default
        for spec in kind.inputs
        if spec.may_be_absent and spec.name not in inputs
    }
    try:
        checked = kind.checked_inputs({**absent, **inputs})
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
    return Instrument(kind.name, checked)
