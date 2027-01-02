"""The aperture stop: which element it is, and whether the fields fill it.

An aperture is hardware, and there can be any number of them. The *stop* is a role, held by
one aperture, one lens or nothing (the default): ``is_stop`` on the element.

- An aperture that is the stop has a set diameter (an open one is set to its present size
  as it becomes the stop, and cannot be opened while it is the stop).
- A lens that is the stop limits the light at one of its surfaces, to that surface's clear
  aperture: at a complete design's own stop (``LensSurface.is_own_stop``), which may be inside
  it; otherwise at its front surface.
- A curved mirror that is the stop limits the light at its rim; an off-axis parabola's stop is
  a disc across the path where the axis meets the face (``off_axis_parabola.stop_radius_mm``,
  as a Zemax file holds it, #406), which the face's rim trims.
- A datasheet objective is never chosen as the stop: its stop is its own back aperture. Where an
  analysis needs a filled stop and none is chosen, that back aperture is the one filled
  (``stop_stand_in``, #361): the plane ``back_aperture_behind_mm`` behind its principal plane, or
  in front of it where the light goes to the sample (#648).

With ``OpticalState.fields_fill_stop`` on, every field is launched so that its rays fill the
stop, or ``stop_fill_fraction`` of its radius (``stop_aiming`` aims them): a beam keeps its
angle and vergence, and the stop sets its offset and width; an object point keeps its
position, and the stop sets its direction and cone. The chief ray passes through the centre
of the stop. With the setting off, or no stop, rays are launched as the fields describe them.
A light guide sets its own light, so the fields never fill the stop while it is on
(``fill_refusal``; its points keep its NA, and a setting left on is ignored under one,
``filled_stop``).

A complete design brings its stop with it: put on a bench with no stop, it becomes the stop
and the fields fill it (``take_up_own_stop``).

It has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, replace

from raycrafter.core import off_axis_parabola
from raycrafter.core.evaluation_plane import cut_off
from raycrafter.core.state import (
    AnyElement,
    EvaluatedState,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.lenscatalog import cousa

# Rays are aimed this fraction of the way to the stop's edge, so that the outermost ones, which
# are solved only to a tolerance (``stop_aiming.AIM_TOLERANCE``), never end up outside it,
# where they would be blocked. It must be nearer the edge than 1 by more than any aiming
# tolerance (``test_stop_fill_fraction`` checks), and as near as that allows: Zemax's outermost
# rays are at exactly the edge, and a ray pairs with Zemax's only as well as it is aimed there
# (an inset of 2e-5 showed as a 1e-6 error in slope and 2e-3 % in F/#, #239).
STOP_FILL_FRACTION = 1.0 - 1e-7
# The user's fraction of the stop's radius that the fields fill (``OpticalState.stop_fill_fraction``).
STOP_FILL_RANGE = (0.05, 1.0)


@dataclass(frozen=True)
class FilledStop:
    """The stop the fields are to fill."""

    element_index: int
    surface_index: int  # of its surface in the optical system (the object is 0)
    radius_mm: float
    fill_fraction: float = 1.0  # of that radius, which the fields' rays fill

    @property
    def filled_radius_mm(self) -> float:
        """The radius (mm) the outermost rays are meant to reach at the stop."""
        return self.fill_fraction * self.radius_mm


def stop_index(state: OpticalState) -> int | None:
    """The index of the element that is the stop, or None."""
    return next((index for index, element in enumerate(state.elements) if element.is_stop), None)


def stop_holder(state: OpticalState) -> OpticalState:
    """The design that holds the stop: the whole design for one cut off at the evaluation plane
    (its stop may lie behind the plane, so not be in the cut-off design), else ``state``."""
    if isinstance(state, EvaluatedState) and state.whole_design is not None:
        return state.whole_design
    return state


def stop_surface_number(element: AnyElement) -> int:
    """Which of an element's surfaces, counted from its front, is the stop when the element
    is: a design's own stop, and otherwise the first."""
    if not isinstance(element, PlacedLens) or element.is_paraxial:
        return 0
    surfaces = element.surfaces_in_use()
    return next((number for number, surface in enumerate(surfaces) if surface.is_own_stop), 0)


def back_aperture_behind_mm(element: AnyElement) -> float:
    """How far (mm) the plane of a datasheet objective's back aperture, which is its stop, is
    behind its surface (the principal plane): negative for one whose light goes to the sample
    (#648), as it is then in front. 0 for any other element."""
    if isinstance(element, PlacedLens) and element.objective is not None:
        distance_mm = element.objective.pupil_plane_distance_mm
        return -distance_mm if element.is_objective_to_sample else distance_mm
    return 0.0


def stop_z_mm(element: AnyElement) -> float:
    """Where along the axis (mm) the stop is when this element is: its surface's vertex, or an
    objective's back aperture."""
    if isinstance(element, PlacedLens) and element.is_objective:
        return element.z + back_aperture_behind_mm(element)
    number = stop_surface_number(element)
    if number == 0:
        return element.z
    assert isinstance(element, PlacedLens)
    return element.z + sum(
        surface.thickness_after for surface in element.surfaces_in_use()[:number]
    )


def has_own_stop(element: AnyElement) -> bool:
    """True for a lens with a stop of its own (a complete design's)."""
    if not isinstance(element, PlacedLens):
        return False
    return any(surface.is_own_stop for surface in element.surfaces)


def take_up_own_stop(state: OpticalState, added: Sequence[AnyElement]) -> None:
    """If the bench has no stop and one of these elements, just put on it, is a lens with a
    stop of its own, make the first such the stop and have the fields fill it, as in the real
    lens. The fields are left as typed while a light guide is on, which
    sets the light (``fill_refusal``).
    """
    if stop_index(state) is not None:
        return
    design = next((element for element in added if has_own_stop(element)), None)
    if design is not None:
        design.is_stop = True
        state.fields_fill_stop = not light_set_elsewhere(state)


def stop_radius_mm(element: AnyElement) -> float:
    """How far from the axis (mm) light gets through an element that is the stop."""
    if isinstance(element, PlacedAperture):
        assert element.diameter_mm is not None  # a stop aperture is round, never open
        return 0.5 * element.diameter_mm
    if isinstance(element, PlacedMirror):  # only a curved one is ever the stop
        if element.is_off_axis:
            return off_axis_parabola.stop_radius_mm(element)  # a disc across the path (#406)
        return element.half_width_mm
    if isinstance(element, PlacedLens) and element.objective is not None:
        # The part of its back aperture that light within its NA fills on the axis.
        objective = element.objective
        return min(
            0.5 * objective.back_aperture_diameter_mm,
            objective.focal_length_mm * objective.numerical_aperture,
        )
    # Never the stop (``set_stop``).
    assert not isinstance(element, (PlacedObstruction, PlacedCubeSection))
    if isinstance(element, PlacedLens) and cousa.is_cousa(element.part_number):
        return cousa.INPUT_STOP_RADIUS_MM  # inside its first glass (``optic_apertures.PupilStop``)
    return element.surface_semi_apertures_mm()[stop_surface_number(element)]


def set_stop(
    state: OpticalState, element_index: int | None, open_diameter_mm: float | None = None
) -> None:
    """Make an element the aperture stop (replacing any other), or have none (None).

    Parameters
    ----------
    state : OpticalState
        The bench.
    element_index : int or None
        A lens, an aperture or a curved mirror; None for no stop, which also stops the fields
        filling one.
    open_diameter_mm : float, optional
        The diameter an open aperture is set to as it becomes the stop.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is a (flat) fold mirror, an obstruction or a rectangular aperture, or an
        open aperture and no diameter is given for it.
        Nothing is changed then.
    """
    element = None
    if element_index is not None:
        if not 0 <= element_index < len(state.elements):
            raise IndexError(f"There is no element {element_index}")
        element = state.elements[element_index]
        if isinstance(element, PlacedMirror) and not element.is_curved:
            raise ValueError("A fold mirror cannot be the aperture stop")
        if isinstance(element, PlacedObstruction):
            raise ValueError("An obstruction cannot be the aperture stop")
        if isinstance(element, PlacedCubeSection):
            # Its openings clip the light as vignetting does (#450); a lens or aperture is the stop.
            raise ValueError("A cage cube cannot be the aperture stop")
        if isinstance(element, PlacedLens) and element.is_objective:
            raise ValueError("An objective's stop is its back aperture, not a stop to set")
        if isinstance(element, PlacedAperture) and element.rectangle_mm is not None:
            raise ValueError(
                "A rectangular aperture cannot be the aperture stop: give it a diameter first"
            )
        if isinstance(element, PlacedAperture) and element.is_open:
            if open_diameter_mm is None:
                raise ValueError("The stop needs a set diameter: set the aperture's first")
            element.diameter_mm = float(open_diameter_mm)
    for other in state.elements:
        other.is_stop = other is element
    if element is None:
        state.fields_fill_stop = False  # nothing left to fill


def light_set_elsewhere(state: OpticalState) -> bool:
    """Whether a light guide sets the light, so the fields cannot fill the stop."""
    return state.light_guide is not None


def fill_refusal(state: OpticalState) -> str:
    """Why the fields cannot be made to fill a stop now, in words for the user ("" if they
    can): a light guide sets its cone."""
    if state.light_guide is not None:
        return "The light guide sets its NA: switch it off to fill the stop"
    return ""


def set_fields_fill_stop(state: OpticalState, fill: bool) -> None:
    """Aim every field to fill the stop, or launch the fields as they are described.

    Raises
    ------
    ValueError
        If ``fill`` is True and there is no stop, or a light guide is on
        (``fill_refusal``).
    """
    if fill and fill_refusal(state):
        raise ValueError(fill_refusal(state))
    if fill and stop_index(state) is None:
        raise ValueError("Choose an aperture stop first: right-click a lens or aperture")
    state.fields_fill_stop = bool(fill)


def check_stop_fill_fraction(fraction: float) -> None:
    """ValueError, in words for the user, unless ``fraction`` is from 0.05 to 1."""
    low, high = STOP_FILL_RANGE
    if not low <= fraction <= high:
        raise ValueError(
            f"The fraction of the stop that the fields fill must be from {low:g} to {high:g}, "
            f"not {fraction!r}"
        )


def set_stop_fill_fraction(state: OpticalState, fraction: float) -> None:
    """Make the fields' rays fill this fraction (0.05 to 1) of the stop's radius.

    It takes effect while the fields fill the stop (``fields_fill_stop``); 1 fills it all.
    The rays' pupil is then ``fraction`` times the stop's, so a beam's width at the source
    plane, an object point's NA and a Gaussian beam's edge (``beam_profile``) are that much
    smaller; the f-number follows the beam that gets through, so it grows as 1 / fraction.

    Raises
    ------
    ValueError
        If ``fraction`` is out of range. Nothing is changed then.
    """
    check_stop_fill_fraction(fraction)
    state.stop_fill_fraction = float(fraction)


def stop_stand_in(state: OpticalState) -> int:
    """The index of the element that stands in for the stop with none chosen: a datasheet
    objective (its back aperture is its stop, wherever it is on the bench, #361), else the
    first lens or curved mirror. The bench must have one."""
    stand_in = next(
        (lens for lens in state.lenses if lens.is_objective), state.focusing_elements[0]
    )
    return next(index for index, element in enumerate(state.elements) if element is stand_in)


def stand_in_text(state: OpticalState) -> str:
    """What ``stop_stand_in`` is, in words for the user after "the"."""
    element = state.elements[stop_stand_in(state)]
    if isinstance(element, PlacedLens) and element.is_objective:
        return "objective's back aperture"
    return "first lens"


def fill_stop_at(scratch: OpticalState, element_index: int) -> None:
    """Make an element the stop of a scratch copy of a bench, and have the fields fill the whole
    of it. Unlike a user (``set_stop``), an analysis may take an objective, whose back
    aperture is then filled."""
    element = scratch.elements[element_index]
    if isinstance(element, PlacedLens) and element.is_objective:
        for other in scratch.elements:
            other.is_stop = other is element
    else:
        set_stop(scratch, element_index)
    scratch.fields_fill_stop = True
    scratch.stop_fill_fraction = 1.0


def with_stop_filled(state: OpticalState) -> OpticalState:
    """A copy of the bench whose fields fill the stop: the one chosen, else what stands in for
    it (``stop_stand_in``): an objective's back aperture, or the first lens (at its own stop,
    or its front). The bench must have a lens.

    For the analyses that need the whole of the aperture lit, whatever the fields describe
    (the teaching overlays, relative illumination).
    """
    if isinstance(state, EvaluatedState) and state.whole_design is not None:
        # The stop may be behind the evaluation plane: fill it in the whole design, then cut.
        # The result's stop is in its ``whole_design`` (``stop_holder``), not in the cut design.
        return cut_off(with_stop_filled(state.whole_design), state.image_z)
    # A light guide's points are object points like any others here: with the guide kept,
    # its NA would stand and nothing would fill the stop (``filled_stop``).
    stopped = copy.deepcopy(replace(state, imported_from=None, light_guide=None))
    index = stop_index(stopped)
    if index is None:
        index = stop_stand_in(stopped)
    fill_stop_at(stopped, index)  # the whole of it lit, whatever the fields describe
    return stopped


def aiming_design(state: OpticalState) -> OpticalState:
    """The design whose stop the fields fill: the whole design for one cut off at its evaluation
    plane (``EvaluatedState``) whose filled stop lies behind the plane, else ``state`` itself.

    The rays are then aimed by the whole design and traced through the cut-off one
    (``ray_launch.launch_fields``), so a stop behind the plane still sets the pupil (#245).
    """
    if (
        isinstance(state, EvaluatedState)
        and state.whole_design is not None
        and state.fields_fill_stop
        and filled_stop(state) is None
        and filled_stop(state.whole_design) is not None
    ):
        return state.whole_design
    return state


def aimed_stop(state: OpticalState) -> FilledStop | None:
    """The stop the fields are aimed at, counted in ``aiming_design(state)``; None if they are
    launched as described."""
    return filled_stop(aiming_design(state))


def filled_stop(state: OpticalState) -> FilledStop | None:
    """The stop the fields are to fill; None if the setting is off, there is no stop, or a
    light guide sets the light (its NA stands, even in a file saved with the setting on)."""
    index = stop_index(state)
    if not state.fields_fill_stop or index is None or state.light_guide is not None:
        return None
    return FilledStop(
        element_index=index,
        surface_index=state.surface_range(index)[0] + stop_surface_number(state.elements[index]),
        radius_mm=stop_radius_mm(state.elements[index]),
        fill_fraction=state.stop_fill_fraction,
    )
