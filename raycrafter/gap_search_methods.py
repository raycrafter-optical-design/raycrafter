"""The ``Bench`` method that sets several gaps at once for a task and its targets (#593).

``Bench`` (``raycrafter.api``) inherits it. The search runs here, on a copy of the design, with the
same core function as the agents' background job (``raycrafter.core.gap_search``); setting the gaps goes
through ``Bench._call``, so it is one undo step in a connected window.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from raycrafter.control.gap_search_tools import request_for, result_to_plain
from raycrafter.core.design_request import MAGNIFICATION_TOLERANCE_PERCENT, SMALLEST_GAP_MM
from raycrafter.core.gap_search import GapsOptimisation, optimise_gaps

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class GapSearchMethods:
    """Setting several gaps at once, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        def _state(self, field_index: int | None = None) -> OpticalState: ...

    def optimise_gaps(
        self,
        task: str,
        gaps: Sequence[int | str],
        magnification: float | None = None,
        longest_mm: float | None = None,
        magnification_tolerance_percent: float = MAGNIFICATION_TOLERANCE_PERCENT,
        smallest_gap_mm: float = SMALLEST_GAP_MM,
        apply: bool = True,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> GapsOptimisation:
        """Find, and by default set, the lengths of several gaps that do a task best; the lenses
        stay as they are. It takes seconds to minutes, and uses all the fields of the design.

        Parameters
        ----------
        task : str
            "expand": beams in, a collimated beam of another width out. "relay": the object points
            are imaged on the image plane. "focus": the smallest spot on the image plane.
            "collimate": the light leaving the last lens is collimated.
        gaps : sequence of int or str
            The gaps that may change, each by the element in front, as an index or id; -1 for the
            gap from the source plane. For "relay" and "focus" the last element's gap, to the image
            plane, may be one of them; if it is not, the image plane stays where it is.
        magnification : float, optional
            For "expand" the beam's width out over in, for "relay" the size of the image over that
            of the object; without its sign.
        longest_mm : float, optional
            The longest total length: from the object plane or, for beams, the first element, to the
            image plane ("relay", "focus") or the last element.
        magnification_tolerance_percent : float
            How far from the magnification the result may be.
        smallest_gap_mm : float
            The least air between two elements, where their surfaces come closest.
        apply : bool
            If False, only report what was found; the bench is not changed.
        progress : callable, optional
            Called with the fraction done (0 to 1) and what is being done.
        stop : callable, optional
            Asked before every trial; once it returns True the search ends with the best so far.

        Returns
        -------
        GapsOptimisation
            ``notes()`` says what to know: targets that are not met, gaps that the request does not
            settle, starting points that ended at other designs. ``changes`` has each gap
            before and after, ``before`` and ``after`` the quality and the targets.
            Where the targets cannot be met, it is the design with the best light of those nearest
            to them (within a tolerance, or a tenth of the miss), as far as the search has found.

        Raises
        ------
        ValueError
            If the request makes no sense for the design, or a gap cannot be moved; or if the design
            in a connected window was changed during the search, so that the gaps were not set.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> for focal_length_mm in (50.0, 150.0):  # a 3x beam expander
        ...     _ = bench.add_paraxial_lens(focal_length_mm)
        >>> result = bench.optimise_gaps("expand", [0], magnification=3.0)
        >>> round(bench.elements[0].gap_after_mm, 3), result.after.missed
        (200.0, ())
        """
        state = self._state()
        request = request_for(
            state,
            task,
            gaps,
            magnification,
            magnification_tolerance_percent,
            longest_mm,
            smallest_gap_mm,
        )
        result = optimise_gaps(state, request, progress, stop)
        if apply and result.improved:
            plain = result_to_plain(result)
            asked = {name: plain[name] for name in ("task", "gaps", "design")}
            self._call("apply_optimised_gaps", **asked)
        return result
