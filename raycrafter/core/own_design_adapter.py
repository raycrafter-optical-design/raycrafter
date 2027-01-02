"""A design of the user's own in the search window (#609): from a bench and what a search was asked, to one
more row of its report.

``judge`` is what the window's worker calls (``control.lens_search_worker``), after the search: the
designs found and what is said of them stay as they are. The same function serves a search that
has just ended and one that was saved. What is measured, and how, is in ``own_design_judged`` and
``own_design_collected``, and for a bench with a tissue phantom in ``own_design_phantom``. It has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from raycrafter.core import (
    collection_adapter,
    collection_scene,
    collimator_adapter,
    expander_adapter,
    imaging_adapter,
    lens_swap_adapter,
    scan_lens_adapter,
    scan_relay_adapter,
    tube_lens_adapter,
)
from raycrafter.core.adjustments import Progress, Stop
from raycrafter.core.collection_bench_form import TO_LENS, source_of
from raycrafter.core.expander_request import checked_expander
from raycrafter.core.imaging_request import checked_imaging
from raycrafter.core.lens_swap_request import complete_request
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.own_design import OwnLenses, own_lenses
from raycrafter.core.own_design_collected import collection_judged, swap_judged, with_builds
from raycrafter.core.own_design_judged import (
    collimator_judged,
    expander_judged,
    finished,
    imaging_judged,
    relay_judged,
    scan_lens_judged,
    tube_lens_judged,
)
from raycrafter.core.own_design_phantom import has_guide_path, has_phantom_path, path_judged
from raycrafter.core.relay_request import checked_relay
from raycrafter.core.scan_lens_request import checked_scan
from raycrafter.core.search_form import Values
from raycrafter.core.search_forms import (
    BETTER_LENS,
    EXPANDER,
    MIRROR_RELAY,
    ONTO_DETECTOR,
    PHANTOM_INTO_GUIDE,
    PHANTOM_PATH,
    SCAN_AND_TUBE,
    SCAN_LENS,
    TUBE_LENS,
    is_phantom,
)
from raycrafter.core.search_report import OWN, ReportedDesign
from raycrafter.core.source_forms import COLLIMATOR, IMAGING, is_wide
from raycrafter.core.state import OpticalState
from raycrafter.core.strehl_adapter import Reporter
from raycrafter.core.tube_lens_request import checked
from raycrafter.core.tube_lens_result import FoundDesign
from raycrafter.core.work_sharing import between_cores


@dataclass(frozen=True)
class OwnResult:
    """A design of the user's own, judged.

    Attributes
    ----------
    design : ReportedDesign
    bench : OpticalState
        As it was judged, in the light of the search.
    versions : list of NamedDesign
        As it goes on the bench, as ``SearchResult.on_bench``; may be empty.
    """

    design: ReportedDesign
    bench: OpticalState
    versions: list[NamedDesign] = field(default_factory=list)


@between_cores()
def judge(
    search: str,
    values: Values,
    bench: OpticalState,
    start: OpticalState | None = None,
    in_practice: bool = True,
    progress: Progress = lambda fraction, text: None,
    stop: Stop = lambda: False,
) -> OwnResult:
    """Judge a bench as the designs of a search are.

    Parameters
    ----------
    search : str
        The key of its form.
    values : dict
        Every value of the form, as the search was started with.
    bench : OpticalState
        The user's design; it is not changed.
    start : OpticalState, optional
        The bench that the search began with, for those that begin with one.
    in_practice : bool
        False if the report compares the designs without errors (``Measure.in_practice``), as after
        a search that was ended first, or for a better lens far from the diffraction limit.
    progress, stop : callable, optional

    Returns
    -------
    OwnResult
        Its design has no title and an empty key: those are for whoever lists it.

    Raises
    ------
    ValueError
        If it cannot be judged, with the reason in words for the user.
    searched_design.Stopped
        If it was stopped.
    """
    if not bench.elements:
        raise ValueError("There is nothing on it")
    if search == BETTER_LENS:
        return _judge_swap(values, bench, start, in_practice, stop)
    if search in (ONTO_DETECTOR, PHANTOM_PATH, PHANTOM_INTO_GUIDE):
        return _judge_collection(values, bench, start)
    own = own_lenses(bench, with_parabolas=search == MIRROR_RELAY)
    return _JUDGES[search](values, own, in_practice, progress, stop)


# ------------------------------------------------------------- judged by the Strehl ratio


def _judge_tube_lens(
    values: Values, own: OwnLenses, built: bool, progress: Progress, stop: Stop
) -> OwnResult:
    request = checked(tube_lens_adapter.request_of(values))
    reporter = tube_lens_adapter.reporter_of(request)
    return _finished(tube_lens_judged(own, request), reporter, built, progress, stop)


def _judge_scan_lens(
    values: Values, own: OwnLenses, built: bool, progress: Progress, stop: Stop
) -> OwnResult:
    request = checked_scan(scan_lens_adapter.request_of(values))
    reporter = scan_lens_adapter.reporter_of(request)
    return _finished(scan_lens_judged(own, request), reporter, built, progress, stop)


def _judge_expander(
    values: Values, own: OwnLenses, built: bool, progress: Progress, stop: Stop
) -> OwnResult:
    request = checked_expander(expander_adapter.request_of(values))
    design, spacing = expander_judged(own, request)
    return _finished(design, expander_adapter.reporter_of(request), built, progress, stop, spacing)


def _judge_relay(
    values: Values, own: OwnLenses, built: bool, progress: Progress, stop: Stop
) -> OwnResult:
    request = checked_relay(scan_relay_adapter.request_of(values))
    reporter = scan_relay_adapter.reporter_of(request)
    design = relay_judged(own, request)
    assert design.state is not None
    # How well its mirrors are aligned is the user's own, as on the bench (#642)
    design.state.tolerances = replace(
        design.state.tolerances,
        mirror_coarse_tilt_deg=own.bench.tolerances.mirror_coarse_tilt_deg,
        mirror_fine_tilt_deg=own.bench.tolerances.mirror_fine_tilt_deg,
    )
    return _finished(design, reporter, built, progress, stop)


def _judge_collimator(
    values: Values, own: OwnLenses, built: bool, progress: Progress, stop: Stop
) -> OwnResult:
    reporter = collimator_adapter.reporter_of(values)
    design = collimator_judged(own, reporter.request)
    judged = _finished(design, reporter, built and not is_wide(values), progress, stop)
    assert design.state is not None
    return replace(judged, bench=reporter.bench(design.state))


def _judge_imaging(
    values: Values, own: OwnLenses, built: bool, progress: Progress, stop: Stop
) -> OwnResult:
    request = checked_imaging(imaging_adapter.request_of(values))
    reporter = imaging_adapter.reporter_of(request)
    return _finished(imaging_judged(own, request), reporter, built, progress, stop)


_JUDGES: dict[str, Callable[[Values, OwnLenses, bool, Progress, Stop], OwnResult]] = {
    TUBE_LENS: _judge_tube_lens,
    SCAN_LENS: _judge_scan_lens,
    EXPANDER: _judge_expander,
    SCAN_AND_TUBE: _judge_relay,
    MIRROR_RELAY: _judge_relay,
    COLLIMATOR: _judge_collimator,
    IMAGING: _judge_imaging,
}


def _finished(
    design: FoundDesign,
    reporter: Reporter,
    built: bool,
    progress: Progress,
    stop: Stop,
    spacing: Any = None,
) -> OwnResult:
    """The design as built, and as the window shows it."""
    request = reporter.request if built else replace(reporter.request, as_built=False)
    finished(design, request, progress, stop, spacing)
    assert design.state is not None
    shown = reporter.design(design, "", OWN, 0, built)
    opened = replace(design.state, selected_field_index=len(request.wavelengths_nm) // 2)
    return OwnResult(shown, opened, design.on_bench)


# ------------------------------------------------------------- judged by other figures


def _judge_collection(values: Values, bench: OpticalState, start: OpticalState | None) -> OwnResult:
    source = None
    if is_phantom(values):
        if start is None:
            raise ValueError("The bench that this search began with is not known")
        source = source_of(values, start)
    scene = collection_adapter.scene_of(values, source)
    has_path = has_guide_path if source is None else has_phantom_path
    if has_path(bench):  # however it is built
        design = path_judged(bench, scene)
    else:
        design = collection_judged(own_lenses(bench, True), scene, values.get(TO_LENS, 0.0))
    assert design.state is not None
    shown = collection_adapter.reported(
        design, "", OWN, 0, replace(scene, images_back=False), collection_scene.ceiling(scene)
    )
    return OwnResult(shown, design.state)


def _judge_swap(
    values: Values, bench: OpticalState, start: OpticalState | None, built: bool, stop: Stop
) -> OwnResult:
    if start is None:
        raise ValueError("The bench that this search began with is not known")
    request = complete_request(start, lens_swap_adapter.request_of(values, start))
    judged = swap_judged(bench, start, request)
    if built:
        judged = with_builds(judged, request, stop)
    return OwnResult(lens_swap_adapter.own_reported(judged, request), copy.deepcopy(judged.bench))
