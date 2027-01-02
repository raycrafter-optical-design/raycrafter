"""The scan lens search (``scan_lens_search``) for the search window (#593).

``joined_form`` is its form, ``run`` the search from the form's values to a report. See
``search_adapter`` for what an adapter is, and ``strehl_adapter`` for what it shares with others.
It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.build_limits import FROM_SCANNER
from raycrafter.core.focal_bow import bow_words
from raycrafter.core.lens_counts import COUNT_WORDS
from raycrafter.core.scan_lens_request import (
    MOST_LENSES,
    ScanLensRequest,
    checked_scan,
)
from raycrafter.core.scan_lens_result import ScanDesign, ScanLensResult
from raycrafter.core.scan_lens_search import find_scan_lenses, shares_of
from raycrafter.core.search_adapter import News, Stop, preferred_of, suppliers_of
from raycrafter.core.search_form import SearchForm, Values, wavelengths_of
from raycrafter.core.search_forms import (
    FOCAL_WITHIN,
    LARGEST_BOW,
    fill_words,
    largest_bow_of,
    must_be_flat,
    profile_of,
    scan_lens_form,
)
from raycrafter.core.search_report import BOUGHT, SIMPLE, Fact, SearchResult
from raycrafter.core.search_scanners import (
    furthest_deg,
    mirror_width_of,
    scanner_hints,
    scanner_problem,
)
from raycrafter.core.strehl_adapter import (
    ADJUST,
    BUILD,
    CHECK,
    FEW,
    FIVES,
    FOURS,
    READ,
    THREES,
    Advice,
    Beside,
    Reporter,
    Steps,
    doubt_of,
    light_lost,
    request_limits,
    spot_facts,
    with_engine_check,
)
from raycrafter.core.tube_lens_result import FoundDesign

SINGLE_KEY, PAIR_KEY, BOUGHT_KEY = "single", "pair", "bought"
# In seconds, measured in December 2026
TIMES = {
    READ: 6.0,
    FEW: 16.0,
    THREES: 228.0,
    FOURS: 200.0,
    FIVES: 240.0,
    CHECK: 51.0,
    BUILD: 72.0,
    ADJUST: 53.0,
}
THREES_WORDS = (
    "Every group of three of those that truly differ, by quick formulas at a few spacings"
)


def joined_form() -> SearchForm:
    """The form of the search, which knows what the scanner can do."""
    form = scan_lens_form()

    def hints(values: Values) -> dict[str, str]:
        words = form.hints(values)
        return {**words, **scanner_hints(values, values["angle_deg"], fill_words(values))}

    def problem(values: Values) -> tuple[str, str]:
        if values["scanner"]:
            most_deg = furthest_deg(values["scanner"])
            if values["angle_deg"] > most_deg:
                return "angle", f"This scanner turns the light at most {most_deg:g}\u00b0"
        row, why = scanner_problem(values, request_of(values))
        return (row, why) if row else form.problem(values)

    return with_engine_check(
        replace(form, hints=hints, problem=problem),
        lambda values: checked_scan(request_of(values)),
        "to_lens",
    )


def request_of(values: Values) -> ScanLensRequest:
    """What the form asks for."""
    return ScanLensRequest(
        focal_length_mm=values["focal_mm"],
        beam_diameter_mm=values["beam_mm"],
        beam_profile=profile_of(values),
        field_deg=values["angle_deg"],
        focal_tolerance_percent=values[FOCAL_WITHIN],
        wavelengths_nm=wavelengths_of(values),
        colours_together=values.get("together", False),  # an older search may say so
        longest_mm=values["longest"],
        most_lenses=values["most_lenses"],
        flat_field=must_be_flat(values),
        largest_bow_um=largest_bow_of(values),
        scanner=values["scanner"] or None,
        mirror_width_mm=mirror_width_of(values),
        least_mirror_room_mm=values["to_lens_mm"],
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        any_coating=values["any_coating"],
        **request_limits(values, FROM_SCANNER),
    )


def run(values: Values, news: News, stop: Stop) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``).

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    request = checked_scan(request_of(values))
    reporter = reporter_of(request)
    searched = (FEW, THREES, FOURS, FIVES) if request.one_at_a_time else ()  # these, twice
    times = {step: seconds * (2.0 if step in searched else 1.0) for step, seconds in TIMES.items()}
    steps = Steps(times, shares_of(request), news)
    asked = scan_lens_form().asked(values)
    try:
        result = find_scan_lenses(
            request, None, steps, stop, lambda design: steps.show_best(reporter, design)
        )
    except ValueError as reason:  # it makes sense, but there is no lens to try
        why, advice = _why_nothing(request, None)
        return reporter.nothing(asked, why, advice, None, engine_words=[str(reason)])
    if not result.designs:
        why, advice = _why_nothing(request, result)
        return reporter.nothing(asked, why, advice, result, THREES_WORDS, result.covered)
    beside = [
        Beside(result.single_achromat, SINGLE_KEY, SIMPLE, "Best single achromat"),
        Beside(result.achromat_pair, PAIR_KEY, SIMPLE, "One achromat, twice"),
        Beside(result.bought_lens, BOUGHT_KEY, BOUGHT, "Pre-built"),
    ]
    others = ", ".join(
        f"{design.name} (f = {design.measures.focal_length_mm:.0f} mm"
        + (f", {doubt})" if design.state and (doubt := doubt_of(design.state)) else ")")
        for design in result.others_to_buy
    )
    left_out = [f"Other scan lenses to buy near this focal length: {others}."] if others else []
    return reporter.report(asked, result, beside, THREES_WORDS, left_out)


def reporter_of(request: ScanLensRequest) -> Reporter:
    """What says of a design what the window shows."""
    return Reporter(
        request,
        lambda design: _facts(design, request),
        "at the worst place of the scan and the worst colour",
    )


def _facts(design: FoundDesign, request: ScanLensRequest) -> list[Fact]:
    assert isinstance(design, ScanDesign) and design.scan is not None
    measures, scan = design.measures, design.scan
    law = "angle" if request.scan_law == "f-theta" else "tangent of the angle"
    error = scan.f_theta_percent if request.scan_law == "f-theta" else scan.f_tan_theta_percent
    facts = [
        Fact("Focal length", f"{measures.focal_length_mm:.1f} mm", "at the middle colour"),
        Fact("Length", f"{measures.length_mm:.0f} mm", "first glass to image"),
        Fact("Scanner to first lens", f"{design.pupil_distance_mm:.0f} mm", "along the axis"),
        Fact("Room behind", f"{measures.room_behind_mm:.0f} mm", "last glass to image"),
        Fact(
            "Telecentric to within",
            f"{scan.telecentric_deg:.1f}\u00b0",
            "the middle of the beam, over the whole scan",
        ),
        light_lost(design, request.wavelengths_nm),
        Fact(
            "Spot out of place by",
            f"{error:.1f} %",
            f"at most, from a place in step with the {law}",
        ),
    ]
    if scan.edge_brightness is not None:
        bright = f"{100.0 * scan.edge_brightness:.0f} %"
        facts.append(Fact("Light at the edge", bright, "of that in the middle of the scan"))
    if scan.curvature_mm is not None:
        words = f"middle to edge; the light is sharp over \u00b1{scan.depth_of_focus_mm:.2f} mm"
        facts.append(Fact("Focus shifts by", f"{scan.curvature_mm:.2f} mm", words))
    if design.bow_um is not None:
        bow_mm = f"{design.measures.bow_mm:.2f} mm"
        facts.append(Fact("Focal plane bows by", bow_mm, bow_words(design.bow_um)))
    return facts + spot_facts(design, len(request.wavelengths_nm) > 1)


def _why_nothing(
    request: ScanLensRequest, result: ScanLensResult | None
) -> tuple[str, list[Advice]]:
    """Why there is no design, and which rows of the form to change. ``result`` is None if there
    was no lens to try."""
    for_width: list[Advice] = [
        ("to_lens", "Bring the first lens nearer: the light is narrower there."),
        ("angle", "Ask for a smaller scan angle."),
        ("beam", "Ask for a smaller beam diameter."),
    ]
    more_lenses: list[Advice] = []
    if not request.any_coating:
        words = "Allow any coating: there are more lenses, but each may lose more light."
        more_lenses.append(("coating", words))
    if len(request.suppliers) < 2:
        more_lenses.append(("makers", "Take the lenses of both makers."))
    if result is None:
        why = (
            f"No lens of {' or '.join(request.suppliers)} is wide enough for the light, "
            f"{request.clear_diameter_needed_mm:.0f} mm across at the first lens, and also suits "
            "these colours."
        )
        return why, for_width + more_lenses
    if not any(each.allowed for each in result.coverage):
        why = (
            f"No lenses wide enough for this light give a focal length of "
            f"{request.focal_length_mm:g} mm within {request.longest_mm:g} mm from the first glass "
            "to the image."
        )
        advice = [("longest", "Allow a longer design.")]
        if request.most_lenses < MOST_LENSES:
            advice.append(("lenses", f"Allow {COUNT_WORDS[request.most_lenses + 1]}."))
        return why, advice + for_width[:1] + more_lenses
    why = (
        "Every design with this focal length loses light at the rim of a lens, or is not "
        "telecentric enough."
    )
    if request.largest_bow_um is not None:
        why = f"{why[:-1]}, or its focal plane is more curved than allowed."
        more_lenses.insert(0, (LARGEST_BOW, "Allow a larger bow."))
    return why, for_width + more_lenses
