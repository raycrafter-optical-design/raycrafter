"""What the form of the optimiser (#593) starts with, worked out from the bench: the task it is most
likely for, which gaps may change, by the names they have on the bench, and the magnification to ask
for. No Qt.

The form is ``DesignRequest``'s. What the light does now, for its starting values, is
``design_check.check_design`` of a request with no targets (``design_now``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from raycrafter.core import gaps, return_pass
from raycrafter.core.design_check import DesignCheck, check_design
from raycrafter.core.design_request import (
    COLLIMATE_SOURCE,
    EXPAND,
    FOCUS_TO_SPOT,
    GOAL_OF_TASK,
    RELAY,
    DesignRequest,
)
from raycrafter.core.gap_optimisation import check_can_optimise, current_gap_mm
from raycrafter.core.state import OpticalState

# Beams that leave two or more lenses with a smaller RMS angle than this are taken for an expander
# that is not adjusted yet, even if "Lock focus" has found them a focus far away.
NEARLY_PARALLEL_URAD = 5000.0


@dataclass(frozen=True)
class GapChoice:
    """A gap of the bench, as the form lists it.

    Attributes
    ----------
    index : int
        The element in front of it, or ``gaps.SOURCE_GAP_INDEX``.
    front_id : str
        That element's ``element_id``; "" for the source plane.
    name : str
        What it is between, e.g. "AC254-050-A → AC508-150-A".
    length_mm : float
        How long it is.
    problem : str or None
        Why it cannot be moved for the task; None if it can.
    suggested : bool
        True if it is worth moving: all that can be, but the way of a beam to the first lens.
    """

    index: int
    front_id: str
    name: str
    length_mm: float
    problem: str | None
    suggested: bool


def design_now(state: OpticalState, task: str) -> DesignCheck:
    """How well the bench does a task as it is."""
    return check_design(state, DesignRequest(task, ()))


def starting_magnification(now: DesignCheck) -> float | None:
    """The magnification to ask for at first, given what the bench does (``design_now``): the one it
    has if it is adjusted, otherwise None, any.

    Adjusted is that it does the task by the full check's own rules (``DesignCheck.task``): an
    expander's light leaves with an RMS angle of ``collimation.COLLIMATED_DIVERGENCE_URAD`` (1 mrad)
    at most, and a relay is in focus (``design_check.blur_of_spots``). Before that, its magnification
    is a chance number that nobody asked for.
    """
    adjusted = now.task.met and math.isfinite(now.magnification)
    return now.magnification if adjusted else None


def likeliest_task(state: OpticalState) -> str:
    """The task the bench seems to be for. It must have a lens or a curved mirror.

    Beams through two or more of them that leave nearly parallel, or do not come together on
    the image plane, are being expanded; other beams are focused. Object points are relayed,
    unless their light leaves nearly parallel and does not come together there.
    """
    if state.has_finite_object:
        if math.isfinite(design_now(state, RELAY).task.reached):
            return RELAY
        nearly_parallel = design_now(state, COLLIMATE_SOURCE).quality < NEARLY_PARALLEL_URAD
        return COLLIMATE_SOURCE if nearly_parallel else RELAY
    if len(state.focusing_elements) < 2:
        return FOCUS_TO_SPOT
    if design_now(state, EXPAND).quality < NEARLY_PARALLEL_URAD:
        return EXPAND
    comes_together = math.isfinite(design_now(state, FOCUS_TO_SPOT).task.reached)
    return FOCUS_TO_SPOT if comes_together else EXPAND


def gap_choices(state: OpticalState, task: str) -> list[GapChoice]:
    """The gaps of the bench, left to right, for a task. Those the light meets again on its way
    back (#588) are listed once, as they change together."""
    places = return_pass.layout(state)
    indices = list(range(len(state.elements)))
    if places is not None:
        indices = [index for index in indices if places.first_pass_gap(index) == index]
    if gaps.source_gap(state) is not None:
        indices.insert(0, gaps.SOURCE_GAP_INDEX)
    choices = []
    for index in indices:
        try:
            check_can_optimise(state, index, GOAL_OF_TASK[task], image_gap_too=True)
            problem = None
        except ValueError as error:
            problem = str(error)
        from_beams = index == gaps.SOURCE_GAP_INDEX and not state.has_finite_object
        choices.append(
            GapChoice(
                index,
                "" if index == gaps.SOURCE_GAP_INDEX else state.elements[index].element_id,
                gap_name(state, index),
                current_gap_mm(state, index),
                problem,
                suggested=problem is None and not from_beams,
            )
        )
    return choices


def gap_name(state: OpticalState, index: int) -> str:
    """What a gap is between, by the names of the parts on the bench."""
    if index == gaps.SOURCE_GAP_INDEX:
        source = "Object" if state.has_finite_object else "Source plane"
        return f"{source} → {state.focusing_elements[0].name}"
    names = [element.name for element in state.elements]
    behind = names[index + 1] if index + 1 < len(names) else "image plane"
    return f"{names[index]} → {behind}"
