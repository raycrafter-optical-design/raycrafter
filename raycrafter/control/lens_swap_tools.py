"""The agent tool that puts one of the lenses found by ``raycrafter.core.lens_swap`` (#593) on the
bench, and how a request and a result are written as plain data.

``DesignTools`` (``raycrafter.control.tools``) inherits it. The search itself runs as a background
job (``lens_swap_jobs``), whose tools the MCP server publishes (``mcp_server.lens_swap_tools``), and
the Python ``Bench`` runs it where it is (``raycrafter.lens_swap_methods``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from raycrafter.control.gap_search_tools import check_to_plain, gap_index
from raycrafter.core.design_request import (
    MAGNIFICATION_TOLERANCE_PERCENT,
    SMALLEST_GAP_MM,
    DesignRequest,
)
from raycrafter.core.gap_optimisation import FOCUS, current_gap_mm
from raycrafter.core.gap_search import GapChange
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.lens_swap_request import (
    DESIGNS_LISTED,
    PREFERENCE_MARGIN_PERCENT,
    SWAP_BUILDS,
    LensSwapRequest,
)
from raycrafter.core.lens_swap_result import BestSoFar, LensAlternative, LensSwapResult
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState

if TYPE_CHECKING:
    from raycrafter.lenscatalog.catalog import CatalogEntry


def swap_request_for(
    state: OpticalState,
    element: int | str,
    task: str | None = None,
    gaps: Sequence[int | str] | None = None,
    magnification: float | None = None,
    magnification_tolerance_percent: float = MAGNIFICATION_TOLERANCE_PERCENT,
    longest_mm: float | None = None,
    smallest_gap_mm: float = SMALLEST_GAP_MM,
    suppliers: Sequence[str] | None = None,
    preferred_supplier: str | None = None,
    preference_margin_percent: float = PREFERENCE_MARGIN_PERCENT,
    same_kind: bool = False,
    focal_lengths_mm: Sequence[float] | None = None,
    largest_diameter_mm: float | None = None,
    known_coatings_only: bool = True,
    allow_discontinued: bool = False,
    designs: int = DESIGNS_LISTED,
    builds: int = SWAP_BUILDS,
    free_space_mm: float | None = None,
    free_space_at: int | str = "between",
    largest_gdd_fs2: float | None = None,
    pulse_fs: float | None = None,
    longest_pulse_fs: float | None = None,
    pulse_wavelength_nm: float | None = None,
) -> LensSwapRequest:
    """A request with the lens, and the element in front of each gap, given as an index or an id."""
    if focal_lengths_mm is not None and len(focal_lengths_mm) != 2:
        raise ValueError("Give the shortest and the longest focal length")
    return LensSwapRequest(
        element_index=state.element_index(element),
        task=task,
        gap_indices=None if gaps is None else tuple(gap_index(state, each) for each in gaps),
        magnification=magnification,
        magnification_tolerance_percent=magnification_tolerance_percent,
        longest_mm=longest_mm,
        smallest_gap_mm=smallest_gap_mm,
        suppliers=None if suppliers is None else tuple(suppliers),
        preferred_supplier=preferred_supplier,
        preference_margin_percent=preference_margin_percent,
        same_kind=same_kind,
        focal_lengths_mm=None
        if focal_lengths_mm is None
        else (float(focal_lengths_mm[0]), float(focal_lengths_mm[1])),
        largest_diameter_mm=largest_diameter_mm,
        known_coatings_only=known_coatings_only,
        allow_discontinued=allow_discontinued,
        designs=designs,
        builds=builds,
        free_space_mm=free_space_mm,
        free_space_at=str(free_space_at),
        largest_gdd_fs2=largest_gdd_fs2,
        pulse_fs=pulse_fs,
        longest_pulse_fs=longest_pulse_fs,
        pulse_wavelength_nm=pulse_wavelength_nm,
    )


def request_from_plain(asked: Mapping[str, Any]) -> LensSwapRequest:
    """A request from its ``dataclasses.asdict`` data (JSON turns its tuples into lists)."""
    values: dict[str, Any] = {
        name: tuple(each) if isinstance(each, list) else each for name, each in asked.items()
    }
    return LensSwapRequest(**values)


def best_so_far_to_plain(best: BestSoFar) -> dict:
    """The best lens so far as plain data, for a job's status."""
    of_the_bench = ("flipped", "changes")  # the window's: a status stays short
    plain = asdict(best)
    return {name: _known(each) for name, each in plain.items() if name not in of_the_bench}


def _known(value: Any) -> Any:
    """A value for JSON, which has no NaN or infinity: None in their place."""
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _alternative_to_plain(result: LensSwapResult, alternative: LensAlternative) -> dict:
    """One lens of the list as plain data; ``apply_lens_swap`` takes it as it is."""
    plain = asdict(alternative)
    del plain["changes"], plain["space_and_pulse"]
    return {
        "name": alternative.name,
        **plain,
        "same_shape": list(alternative.same_shape),
        "notes": list(alternative.notes),
        "transmission": _known(alternative.transmission),
        **alternative.space_and_pulse.to_plain(),  # with its gdd_fs2
        "in_words": result.in_words(alternative),
        "in_place_of": result.element_id,
        "gaps": [
            {
                "element": change.front_id or SOURCE_GAP_INDEX,
                "element_index": change.element_index,
                "before_mm": change.before_mm,
                "after_mm": change.after_mm,
            }
            for change in alternative.changes
        ],
        "check": check_to_plain(alternative.check),
    }


def swap_result_to_plain(result: LensSwapResult) -> dict:
    """A result as plain data, for JSON."""
    request = result.request
    return {
        "request": asdict(request),
        "task": request.task,
        "element_index": request.element_index,
        "design": result.design,
        "magnification_asked": request.magnification,
        "focal_lengths_mm": None
        if request.focal_lengths_mm is None
        else list(request.focal_lengths_mm),
        "wider_focal_lengths_mm": None
        if result.wider_focal_lengths_mm is None
        else list(result.wider_focal_lengths_mm),
        "before": check_to_plain(result.before),
        "designs": [_alternative_to_plain(result, each) for each in result.designs],
        "better_than_present": len(result.better),
        "as_good_not_listed": result.as_good_not_listed,
        "gdd_fs2": _known(result.gdd_fs2),
        "gdd_wavelength_nm": result.gdd_wavelength_nm,
        "stopped": result.stopped,
        "notes": result.notes(),
        "lens_shapes_in_catalogue": result.shapes_in_catalogue,
        "lens_shapes_tried": result.shapes_searched,
        "lens_shapes_left_out": dict(result.left_out),
        "designs_traced": result.trials,
    }


class LensSwapTools:
    """Swapping a lens for one that was found, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def image_plane_placed(self) -> None: ...

        def _catalog_entry(self, part_number: str, vendor: str | None = None) -> CatalogEntry: ...

    def apply_lens_swap(
        self, element: int | str, found_design: dict, task: str, design: str
    ) -> dict:
        """Put one of the lenses a lens swap search found (start_lens_swap_search) on the bench in
        place of ``element``, with its gaps, all in one edit.

        ``found_design`` is one entry of the result's ``designs`` as it is (needed of it:
        part_number, supplier, flipped, is_present_lens and gaps); ``task`` and ``design`` are the
        result's. The new lens takes over the name, the lock behind it, the stop, the tolerances and
        the medium. The design then has the figures the entry shows. Refused, with
        nothing changed, if anything that the light depends on has changed since the search, or the
        lens is in an assembly now.
        """
        missing = {"part_number", "supplier", "flipped", "is_present_lens", "gaps"} - set(
            found_design
        )
        if missing:
            raise ValueError(f"The found_design needs {', '.join(sorted(missing))}")
        state = self.model.state
        element_index = state.element_index(element)
        if found_design.get("in_place_of", state.elements[element_index].element_id) != (
            state.elements[element_index].element_id
        ):
            raise ValueError("This lens was found for another element of the design")
        changes = []
        for gap in found_design["gaps"]:
            index = gap_index(state, gap["element"])
            front_id = "" if index == SOURCE_GAP_INDEX else state.elements[index].element_id
            before_mm = current_gap_mm(state, index)
            changes.append(GapChange(index, front_id, before_mm, float(gap["after_mm"])))
        request = DesignRequest(task, tuple(change.element_index for change in changes))
        lens = None
        if not found_design["is_present_lens"]:
            entry = self._catalog_entry(found_design["part_number"], found_design["supplier"])
            lens = self.model.make_lens(entry.part_number, vendor=entry.vendor)
        self.model.apply_lens_swap(
            request, element_index, lens, bool(found_design["flipped"]), changes, design
        )
        if request.goal == FOCUS:  # for the image plane where it is
            self.image_plane_placed()
        return self.get_design()
