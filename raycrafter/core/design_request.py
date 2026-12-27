"""What the user asks of the optimiser (#593): a task, targets, what may change, and limits.

``DesignRequest`` is the short form that is filled in, not a merit function to write:

- **Task**: *expand* a beam, *relay* an image, *focus* to a spot or *collimate* a source. The task
  is itself a target, and comes first: light that is to be collimated leaves the last lens
  with an RMS angle under ``collimation.COLLIMATED_DIVERGENCE_URAD``, and light that is to be
  focused is in focus on the image plane (``design_check``).
- **Targets**: the magnification (expand: the beam's width out over in; relay: the size of the
  image over that of the object, without the sign) and the longest total length.
- **What should be best**: one choice for each task, so there is nothing to fill in. It is the
  smallest RMS spot (relay, focus) or the smallest RMS angle of the light leaving (expand,
  collimate), as the RMS over all the fields of the design, each at its own wavelength.
- **What may change**: which air gaps. The lenses stay as they are.
- **Limits**: the smallest gap. Two more always hold (``design_check``): no less light gets through
  than before, and none comes to a focus inside glass.

``checked_request`` refuses what cannot be done, with its reason; which gaps can be moved is
``gap_optimisation``'s rule. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from raycrafter.core import return_pass
from raycrafter.core.gap_optimisation import (
    COLLIMATE,
    FOCUS,
    MERIT_UNITS,
    check_can_optimise,
)
from raycrafter.core.state import OpticalState

EXPAND = "expand"  # a beam in, a wider or narrower collimated beam out
RELAY = "relay"  # an object in the source plane, its image on the image plane
FOCUS_TO_SPOT = "focus"  # any light, brought to a focus on the image plane
COLLIMATE_SOURCE = "collimate"  # any light, collimated by the last lens
TASKS = (EXPAND, RELAY, FOCUS_TO_SPOT, COLLIMATE_SOURCE)
GOAL_OF_TASK = {
    EXPAND: COLLIMATE,
    RELAY: FOCUS,
    FOCUS_TO_SPOT: FOCUS,
    COLLIMATE_SOURCE: COLLIMATE,
}

MAGNIFICATION_TOLERANCE_PERCENT = 1.0
SMALLEST_GAP_MM = 0.5  # of air, where two facing surfaces come closest


@dataclass(frozen=True)
class DesignRequest:
    """What an optimised design is to do, and what may change to get there.

    Attributes
    ----------
    task : str
        EXPAND, RELAY, FOCUS_TO_SPOT or COLLIMATE_SOURCE.
    gap_indices : tuple of int
        The gaps that may change, each by the element in front of it;
        ``gaps.SOURCE_GAP_INDEX`` for the gap from the source plane. To relay or focus, the gap
        to the image plane may be one of them; if it is not, the image plane stays where it is.
    magnification : float or None
        For EXPAND and RELAY: the magnification to reach, without its sign.
    magnification_tolerance_percent : float
        How far from it the result may be.
    longest_mm : float or None
        The longest total length: from the object plane (object points) or the first element's
        front (beams), to the image plane (relay, focus) or the last element's back.
    smallest_gap_mm : float
        The least air between two elements, where their surfaces come closest. A gap that is
        shorter now need only not get any shorter.
    """

    task: str
    gap_indices: tuple[int, ...]
    magnification: float | None = None
    magnification_tolerance_percent: float = MAGNIFICATION_TOLERANCE_PERCENT
    longest_mm: float | None = None
    smallest_gap_mm: float = SMALLEST_GAP_MM

    @property
    def goal(self) -> str:
        """What the light is to do: ``gap_optimisation.COLLIMATE`` or ``FOCUS``."""
        return GOAL_OF_TASK[self.task]

    @property
    def quality_unit(self) -> str:
        """What the quality is measured in: "µrad" or "µm"."""
        return MERIT_UNITS[self.goal]

    def moves_image_gap(self, state: OpticalState) -> bool:
        """True if the gap to the image plane is one of those that may change."""
        return len(state.elements) - 1 in self.gap_indices


def task_problem(state: OpticalState, task: str) -> str | None:
    """Why this design cannot do a task at all, or None if it may."""
    if task == EXPAND and state.has_finite_object:
        return (
            'Only beams can be expanded, and this design has object points: use "relay" to '
            'image them or "collimate" to collimate their light'
        )
    if task == RELAY and not state.has_finite_object:
        return (
            'Only object points can be relayed, and this design has beams: use "focus" to '
            'focus them or "expand" to keep them collimated'
        )
    return None


def checked_request(
    state: OpticalState, request: DesignRequest, image_gap_alone: bool = False
) -> DesignRequest:
    """The request with its gaps in order, each once, and a gap the light meets on its way back
    (#588) given as that of the first pass.

    The gap to the image plane on its own is autofocus's business, and refused, unless
    ``image_gap_alone`` (for ``lens_swap``, which looks for other lenses for a design of one lens).

    Raises
    ------
    ValueError
        If the request makes no sense for this design, or one of the gaps cannot be moved.
    """
    if request.task not in TASKS:
        raise ValueError(f"The task must be one of {', '.join(TASKS)}, not {request.task!r}")
    _check_numbers(request)
    if request.magnification is not None and request.task not in (EXPAND, RELAY):
        raise ValueError(f'A magnification can be asked for with "{EXPAND}" and "{RELAY}" only')
    problem = task_problem(state, request.task)
    if problem is not None:
        raise ValueError(problem)
    if not request.gap_indices:
        raise ValueError("Say which gaps may change")
    places = return_pass.layout(state)
    chosen = {gap if places is None else places.first_pass_gap(gap) for gap in request.gap_indices}
    for gap in sorted(chosen):
        image_gap_too = image_gap_alone or len(chosen) > 1
        check_can_optimise(state, gap, request.goal, image_gap_too=image_gap_too)
    return replace(request, gap_indices=tuple(sorted(chosen)))


def _check_numbers(request: DesignRequest) -> None:
    """Raise ValueError unless the targets and limits are numbers that make sense."""
    for name, value in (
        ("magnification", request.magnification),
        ("magnification tolerance", request.magnification_tolerance_percent),
        ("longest length", request.longest_mm),
    ):
        if value is not None and not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"The {name} must be more than 0")
    if not (math.isfinite(request.smallest_gap_mm) and request.smallest_gap_mm >= 0.0):
        raise ValueError("The smallest gap must be 0 mm or more")
