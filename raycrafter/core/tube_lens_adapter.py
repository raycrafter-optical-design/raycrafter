"""The tube lens search (``tube_lens_search``) for the search window (#593).

``joined_form`` is its form, ``run`` the search from the form's values to a report. See
``search_adapter`` for what an adapter is, and ``strehl_adapter`` for what it shares with others.
It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.build_limits import FROM_OBJECTIVE
from raycrafter.core.focal_bow import at_sample_um, bow_words
from raycrafter.core.search_adapter import News, Stop, preferred_of, suppliers_of
from raycrafter.core.search_form import EXACTLY, SearchForm, Values, wavelengths_of
from raycrafter.core.search_forms import (
    ANY_DISTANCE,
    COLOURS,
    FOCAL_WITHIN,
    FOR_SCANNING,
    FREE_SPACE,
    TO_LENS_HOW,
    USED_FOR,
    must_be_flat,
    starting_with,
    tube_lens_form,
)
from raycrafter.core.search_limits import BEFORE
from raycrafter.core.search_objective import largest_angle_deg
from raycrafter.core.search_report import BOUGHT, SIMPLE, Fact, SearchResult
from raycrafter.core.strehl_adapter import (
    ADJUST,
    BUILD,
    CHECK,
    FEW,
    READ,
    THREES,
    Advice,
    Beside,
    Reporter,
    Steps,
    light_lost,
    request_limits,
    spot_facts,
    with_engine_check,
)
from raycrafter.core.tube_lens_distance import LEAST_FOR_MOUNTS_MM
from raycrafter.core.tube_lens_request import TubeLensRequest, checked
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult
from raycrafter.core.tube_lens_search import find_tube_lenses, shares_of

SINGLE_KEY, BOUGHT_KEY = "single", "bought"
# In seconds, measured in December 2026
TIMES = {READ: 5.0, FEW: 6.0, THREES: 290.0, CHECK: 25.0, BUILD: 60.0, ADJUST: 75.0}
READ_WITH_DISTANCES = 40.0  # where the search chooses the distance: several are tried first
THREES_WORDS = "Every group of three, by quick formulas at a few spacings"


def joined_form(for_scanning: bool = False) -> SearchForm:
    """The form of the search. ``for_scanning``: it starts on a lens for scanning, not for a camera."""
    form = tube_lens_form()
    if for_scanning:
        form = starting_with(form, USED_FOR, FOR_SCANNING)
    return with_engine_check(form, lambda values: checked(request_of(values)), "focal")


def request_of(values: Values) -> TubeLensRequest:
    """What the form asks for."""
    nearest_mm, farthest_mm = _distances(values)
    return TubeLensRequest(
        focal_length_mm=values["focal_mm"],
        beam_diameter_mm=values["beam_mm"],
        field_deg=largest_angle_deg(values),
        focal_tolerance_percent=values[FOCAL_WITHIN],
        wavelengths_nm=wavelengths_of(values),
        colours_together=values["together"],
        flat_field=must_be_flat(values),
        pupil_distance_mm=nearest_mm,
        farthest_pupil_distance_mm=farthest_mm,
        longest_mm=values["longest"],
        least_room_behind_mm=values["room_mm"],
        most_lenses=values["most_lenses"],
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        any_coating=values["any_coating"],
        **request_limits(values, FROM_OBJECTIVE),
    )


def _distances(values: Values) -> tuple[float, float | None]:
    """The nearest and the farthest that the first lens may stand; None for the farthest where the
    form gives the distance itself."""
    how = values[TO_LENS_HOW]
    if how == EXACTLY:
        return values["to_lens_mm"], None
    nearest_mm = LEAST_FOR_MOUNTS_MM if how == ANY_DISTANCE else values["to_lens_mm"]
    if values[FREE_SPACE] and values["free_where"] == BEFORE:
        nearest_mm = max(nearest_mm, values["free_mm"])
    return nearest_mm, nearest_mm + values["focal_mm"]


def run(values: Values, news: News, stop: Stop) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``).

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    request = checked(request_of(values))
    reporter = reporter_of(request)
    times = TIMES
    if request.farthest_pupil_distance_mm is not None:
        times = {**TIMES, READ: READ_WITH_DISTANCES}
    steps = Steps(times, shares_of(request), news, {FEW: "Trying every single lens and pair"})
    asked = tube_lens_form().asked(values)
    try:
        result = find_tube_lenses(
            # Not with every value filled in: the widest lens follows from the distance
            request_of(values),
            None,
            steps,
            stop,
            lambda design: steps.show_best(reporter, design),
        )
    except ValueError as reason:  # it makes sense, but there is no lens to try
        why, advice = _why_nothing(request, None)
        return reporter.nothing(asked, why, advice, None, engine_words=[str(reason)])
    if not result.designs:
        why, advice = _why_nothing(request, result)
        return reporter.nothing(asked, why, advice, result, THREES_WORDS, result.covered)
    beside = [
        Beside(result.single_achromat, SINGLE_KEY, SIMPLE, "Best single achromat"),
        Beside(result.bought_lens, BOUGHT_KEY, BOUGHT, "Pre-built"),
    ]
    lenses = {each.lens_count: each.lenses for each in result.coverage}
    fewer = lenses.get(3, 0) < lenses.get(1, lenses.get(2, 0)) and 3 in lenses
    left_out = ["Groups of three with the widest lenses: all would take too long."] if fewer else []
    return _with_the_distance(
        reporter.report(asked, result, beside, THREES_WORDS, left_out), result
    )


def _with_the_distance(found: SearchResult, result: TubeLensResult) -> SearchResult:
    """Say at which distance the numbers of lenses are compared, where the search chose it: one lens
    by itself may be several times as good at another (0.22 at 87 mm, 0.05 at the 20 mm of a pair)."""
    report, request = found.report, result.request
    assert isinstance(request, TubeLensRequest)
    if request.farthest_pupil_distance_mm is None or not report.summary:
        return found
    if request.most_lenses == request.fewest_lenses:
        return found
    said = (
        f"All with the first lens {request.pupil_distance_mm:.0f} mm from the objective: fewer "
        "lenses may do better at another distance."
    )
    return replace(found, report=replace(report, summary=f"{report.summary} {said}"))


def reporter_of(request: TubeLensRequest) -> Reporter:
    """What says of a design what the window shows."""
    return Reporter(
        request,
        lambda design: _facts(design, request),
        "at the worst place of the image and the worst colour",
    )


def _facts(design: FoundDesign, request: TubeLensRequest) -> list[Fact]:
    measures = design.measures
    return [
        Fact("Focal length", f"{measures.focal_length_mm:.1f} mm", "at the middle colour"),
        Fact("Length", f"{measures.length_mm:.0f} mm", "first glass to camera"),
        Fact("Room behind", f"{measures.room_behind_mm:.0f} mm", "last glass to camera"),
        *_bow_facts(design, request),
        *_distance_facts(design, request),
        light_lost(design, request.wavelengths_nm),
        *spot_facts(design, len(request.wavelengths_nm) > 1),
    ]


def _bow_facts(design: FoundDesign, request: TubeLensRequest) -> list[Fact]:
    """How far its focal plane bows, for a tube lens used for scanning; nothing for a camera's, whose
    Strehl ratios count it."""
    bow_mm = design.measures.bow_mm
    if request.flat_field or bow_mm is None:
        return []
    words = bow_words(at_sample_um(bow_mm, design.measures.focal_length_mm))
    return [Fact("Focal plane bows by", f"{bow_mm:.2f} mm", words)]


def _distance_facts(design: FoundDesign, request: TubeLensRequest) -> list[Fact]:
    """Where the first lens stands, and where else it might; nothing if the user said where."""
    if request.farthest_pupil_distance_mm is None:
        return []
    words = place = ""
    if design.good_pupil_range_mm is not None:
        nearest, farthest = design.good_pupil_range_mm
        if farthest - nearest > 1.0:
            place = f" ({nearest:.0f}–{farthest:.0f})"  # short: on one line of the side pane
        words = (
            f"about as good from {nearest:.0f} to {farthest:.0f} mm, focused again"
            if farthest - nearest > 1.0
            else "clearly less good farther away"
        )
    return [Fact("Objective to first lens", f"{design.pupil_distance_mm:.0f} mm{place}", words)]


def _why_nothing(
    request: TubeLensRequest, result: TubeLensResult | None
) -> tuple[str, list[Advice]]:
    """Why there is no design, and which rows of the form to change. ``result`` is None if there
    was no lens to try."""
    nearer = ("to_lens", "Bring the first lens nearer: the light is narrower there.")
    smaller = ("angle", "Ask for a smaller angle: the light is then narrower at the lenses.")
    narrower = ("beam", "Ask for narrower light.")
    coating = ("coating", "Allow any coating: there are more lenses, but each may lose more light.")
    colours = (COLOURS, "Ask for a shorter range of wavelengths: one coating has to suit it all.")
    makers = ("makers", "Take the lenses of both makers.")
    width = request.clear_diameter_needed_mm
    more_lenses: list[tuple[str, str]] = []
    if not request.any_coating:
        more_lenses.append(coating)
        if len(request.wavelengths_nm) > 1:
            more_lenses.append(colours)
    if len(request.suppliers) < 2:
        more_lenses.append(makers)
    for_width = [narrower]
    if request.field_deg > 0.0:
        for_width.insert(0, smaller)
        if (request.pupil_distance_mm or 0.0) > LEAST_FOR_MOUNTS_MM:
            for_width.insert(0, nearer)
    if result is None:
        suits = "lets" if request.any_coating else "has a coating that lets"
        why = (
            f"No lens of {' or '.join(request.suppliers)} is wide enough for the light, "
            f"{width:.0f} mm across at the first lens, and also {suits} these colours through."
        )
        advice = for_width + more_lenses
    elif not any(each.allowed for each in result.coverage):
        why = (
            f"No lenses wide enough for this light, {width:.0f} mm across at the first lens, give "
            f"a focal length of {request.focal_length_mm:g} mm with "
            f"{request.least_room_behind_mm:g} mm or more behind the last lens and "
            f"{request.longest_mm:g} mm or less in all."
        )
        advice = [("longest", "Allow a longer design.")]
        if request.least_room_behind_mm:
            advice.append(("room", "Ask for less room behind."))
        if request.most_lenses < 3:
            advice.append(("lenses", "Allow more lenses."))
        advice += more_lenses
    else:
        why = (
            "Every design with this focal length loses light at the rim of a lens, or failed "
            "RayCrafter's full check."
        )
        advice = for_width + more_lenses
    return why, advice
