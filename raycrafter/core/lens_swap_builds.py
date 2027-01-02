"""How good the lenses that a swap found are once they are built (#626).

Near the diffraction limit the spot of the perfect design says little of what one gets: of three lenses
one with a spot of 4.35 um came to a Strehl ratio of 0.35 in the middle simulated build, and one with
5.70 um to 0.79. There the lenses are put in order by their builds. Further from it the two orders agree
better, a Strehl ratio near 0 tells nothing apart, and the spot stays the measure.

The builds are those of the tolerance analysis, with the bench's own tolerances (``quick_builds``; for a
beam expander ``expander_measures``). It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from raycrafter.core.design_request import EXPAND
from raycrafter.core.expander_measures import adjusted_gap, expander_as_built
from raycrafter.core.gap_optimisation import FOCUS
from raycrafter.core.lens_swap_request import LensSwapRequest
from raycrafter.core.searched_design import AsBuilt, Stopped, as_built
from raycrafter.core.state import BeamField, OpticalState

FIRST_LOOK = (
    3  # of the best by their spots; if none is near the diffraction limit, no builds are made
)
NEAR_THE_LIMIT = 0.4  # the Strehl ratio of the perfect design from which the builds decide
SAME_STREHL = 0.02  # lenses whose middle builds are this close are as good
PREFERRED_STREHL = 0.05  # by which another supplier's lens must be better than the preferred one's


@dataclass(frozen=True)
class SwapBuilds:
    """The simulated builds of a design with one lens.

    Attributes
    ----------
    each : tuple of float
        The Strehl ratio of every build, at the worst place and colour.
    middle, low, high : float
        Their median, and the range of eight in ten.
    designed : float
        The same of the design without errors.
    """

    each: tuple[float, ...]
    middle: float
    low: float
    high: float
    designed: float


def _builds_of(
    state: OpticalState, request: LensSwapRequest, builds: int, stop: Callable[[], bool] | None
) -> AsBuilt:
    if request.design_request().goal == FOCUS:
        wavelengths_nm = sorted({light.wavelength_nm for light in state.fields})
        return as_built(state, wavelengths_nm, builds, stop=stop)
    lights = [
        light for light in state.fields if isinstance(light, BeamField) and light.angle_deg == 0.0
    ]
    if request.task != EXPAND or len(lights) < len(state.fields):
        raise ValueError("Builds are simulated for an image, or a beam expander on the axis")
    return expander_as_built(state, lights, adjusted_gap(state, lights), True, builds, stop=stop)[0]


def builds_of_designs(
    designs: list[OpticalState],
    request: LensSwapRequest,
    tell: Callable[[int], None],
    stop: Callable[[], bool] | None,
    in_any_case: bool = False,
) -> list[SwapBuilds | str] | None:
    """The builds of each design, given best spot first, or why one could not be toleranced.

    None if they are not to be the measure: none of the first few is near the diffraction limit
    (unless ``in_any_case``), none can be toleranced, or the search was stopped.

    ``tell`` is told the number of the design before each.
    """
    # On one flat plane, as the spots that chose these designs are judged (#646)
    designs = [replace(state, ignore_field_curvature=False) for state in designs]
    try:
        if not in_any_case and not any(
            _is_near_the_limit(state, request, stop) for state in designs[:FIRST_LOOK]
        ):
            return None
        found: list[SwapBuilds | str] = []
        for number, state in enumerate(designs):
            tell(number)
            try:
                built = _builds_of(state, request, request.builds, stop)
            except ValueError as reason:  # this lens only; the others are still compared
                found.append(str(reason))
                continue
            found.append(
                SwapBuilds(
                    tuple(built.each),
                    built.median_strehl,
                    built.low_strehl,
                    built.high_strehl,
                    built.design_strehl,
                )
            )
    except Stopped:
        return None
    return found if any(isinstance(each, SwapBuilds) for each in found) else None


def _is_near_the_limit(
    state: OpticalState, request: LensSwapRequest, stop: Callable[[], bool] | None
) -> bool:
    try:
        return _builds_of(state, request, 1, stop).design_strehl >= NEAR_THE_LIMIT
    except ValueError:
        return False
