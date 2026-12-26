"""The agent tool that sets several gaps found by ``raycrafter.core.gap_search`` (#593), and how a
request and a result are written as plain data.

``DesignTools`` (``raycrafter.control.tools``) inherits it. The search itself runs as a background
job (``gap_search_jobs``), whose tools the MCP server publishes, and the Python ``Bench`` runs it
where it is (``raycrafter.gap_search_methods``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from raycrafter.core.design_check import DesignCheck
from raycrafter.core.design_request import (
    MAGNIFICATION_TOLERANCE_PERCENT,
    SMALLEST_GAP_MM,
    DesignRequest,
)
from raycrafter.core.gap_optimisation import FOCUS, current_gap_mm
from raycrafter.core.gap_search import GapChange, GapsOptimisation
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState


def gap_index(state: OpticalState, element: int | str) -> int:
    """The gap behind an element given as an index or an id; -1 is the gap from the source plane."""
    return SOURCE_GAP_INDEX if element == SOURCE_GAP_INDEX else state.element_index(element)


def request_for(
    state: OpticalState,
    task: str,
    gaps: Sequence[int | str],
    magnification: float | None = None,
    magnification_tolerance_percent: float = MAGNIFICATION_TOLERANCE_PERCENT,
    longest_mm: float | None = None,
    smallest_gap_mm: float = SMALLEST_GAP_MM,
) -> DesignRequest:
    """A request with its gaps given by the element in front of each, as an index or an id."""
    return DesignRequest(
        task=task,
        gap_indices=tuple(gap_index(state, element) for element in gaps),
        magnification=magnification,
        magnification_tolerance_percent=magnification_tolerance_percent,
        longest_mm=longest_mm,
        smallest_gap_mm=smallest_gap_mm,
    )


def _number(value: float) -> float | None:
    """A float for JSON, which has no NaN or infinity: None for those."""
    return float(value) if math.isfinite(value) else None


def check_to_plain(check: DesignCheck) -> dict:
    """A design's full check as plain data."""
    return {
        "quality": _number(check.quality),
        "quality_unit": check.quality_unit,
        "targets": [
            {
                "name": target.name,
                "wanted": target.wanted,
                "reached": _number(target.reached),
                "tolerance": target.tolerance,
                "unit": target.unit,
                "met": target.met,
                "text": target.describe(),
            }
            for target in (check.task, *check.targets)
        ],
        "rays_through": list(check.rays_through),
        "rays_launched": list(check.rays_launched),
        "magnification": _number(check.magnification),
        "length_mm": _number(check.length_mm),
    }


def result_to_plain(result: GapsOptimisation, gap_names: Mapping[int, str] | None = None) -> dict:
    """A result as plain data, for JSON. ``gap_names`` is for ``GapsOptimisation.notes``."""
    return {
        "task": result.request.task,
        "design": result.design,
        "improved": result.improved,
        "stopped": result.stopped,
        "gaps": [
            {
                "element": change.front_id or SOURCE_GAP_INDEX,
                "element_index": change.element_index,
                "before_mm": change.before_mm,
                "after_mm": change.after_mm,
            }
            for change in result.changes
        ],
        "before": check_to_plain(result.before),
        "after": check_to_plain(result.after),
        "notes": result.notes(gap_names),
        "starting_points": result.starting_points,
        "ended_at_this_design": result.same_design,
        "unsettled_gaps": list(result.unsettled_gaps),
        "gaps_at_limit": list(result.gaps_at_limit),
        "designs_traced": result.trials,
    }


class GapSearchTools:
    """Setting several gaps at once, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def image_plane_placed(self) -> None: ...

    def apply_optimised_gaps(self, task: str, gaps: list[dict], design: str) -> dict:
        """Set the gaps a gap search found (start_gap_search), all in one edit.

        ``task``, ``gaps`` and ``design`` are those of gap_search_result: each gap has ``element``
        (the id of the element in front, or -1 for the gap from the source plane) and
        ``after_mm``; ``design`` says which design they were found for. For "relay" and "focus" the
        image plane stays where it is unless its gap is one of them; for "expand" and "collimate"
        it goes where ``autofocus`` would put it for a collimated output. Refused, with nothing
        changed, if a lens, a field, a gap or anything else that the light depends on has changed
        since the search.
        """
        state = self.model.state
        changes = []
        for gap in gaps:
            missing = {"element", "after_mm"} - set(gap)
            if missing:
                raise ValueError(f"A gap needs {', '.join(sorted(missing))}")
            index = gap_index(state, gap["element"])
            front_id = "" if index == SOURCE_GAP_INDEX else state.elements[index].element_id
            before_mm = current_gap_mm(state, index)
            changes.append(GapChange(index, front_id, before_mm, float(gap["after_mm"])))
        request = DesignRequest(task, tuple(change.element_index for change in changes))
        self.model.apply_optimised_gaps(request, changes, design)
        if request.goal == FOCUS:  # for the image plane where it is
            self.image_plane_placed()
        return self.get_design()
