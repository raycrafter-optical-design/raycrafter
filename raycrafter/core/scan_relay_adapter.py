"""The search for a scan lens and a tube lens together (``relay_search``) for the search window
(#593).

``joined_form`` is its form: one for the light into an objective, one for a next scanning mirror.
``run`` is the search from the values of either to a report. See
``search_adapter`` for what an adapter is, and ``strehl_adapter`` for what it shares with others.
In a found design an ideal lens stands for the objective; the drawing ends at its back aperture.
It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from raycrafter.core.build_limits import FROM_SCANNER
from raycrafter.core.lens_counts import BEST, BEST_OF_FEWER, COUNT_WORDS, MORE_LENSES
from raycrafter.core.own_design_parabolas import is_parabola
from raycrafter.core.relay_measures import without_objective
from raycrafter.core.relay_request import LONGEST_SHARE, PLAIN, RelayRequest, checked_relay
from raycrafter.core.relay_result import (
    ALL_THE_LIGHT,
    RelayDesign,
    RelayResult,
    beats_the_best,
)
from raycrafter.core.relay_search import (
    ADVICE_SHARE,
    CHECK_SHARE,
    SEARCH_SHARE,
    find_scan_relays,
)
from raycrafter.core.relay_to_buy import not_kept_by_bought
from raycrafter.core.scan_lens_request import widest_beam_mm
from raycrafter.core.scan_relay_form import (
    PLOSSLS_KEY,
    RELAY_ROOM,
    TWICE_KEY,
    WANDER,
    angle_at_mirror_deg,
    asked_in_words,
    by_objective,
    light_goes_onto_mm,
    onto_mirror,
    scan_and_tube_form,
    three_wavelengths,
)
from raycrafter.core.search_adapter import (
    News,
    Stop,
    Teller,
    in_plain_units,
    preferred_of,
    suppliers_of,
)
from raycrafter.core.search_form import SearchForm, Values
from raycrafter.core.search_forms import (
    LARGEST_BOW,
    PULSE,
    fill_words,
    largest_bow_of,
    must_be_flat,
    profile_of,
)
from raycrafter.core.search_objective import ANGLE, FIELD, objective_focal_mm
from raycrafter.core.search_report import (
    BOUGHT,
    FOUND,
    SIMPLE,
    Fact,
    ReportedDesign,
    SearchReport,
    SearchResult,
)
from raycrafter.core.search_scanners import (
    furthest_deg,
    mirror_width_of,
    scanner_hints,
    scanner_problem,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.strehl_adapter import (
    ADJUST,
    BUILD,
    CHECK,
    READ,
    STAGE_NAMES,
    Advice,
    Beside,
    Reporter,
    doubt_of,
    light_lost,
    request_limits,
    which_design,
    why_not_the_first,
    with_engine_check,
)
from raycrafter.core.tube_lens_result import FoundDesign
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.scanners import find_scanner

APART_KEY, BOUGHT_KEY = "apart", "bought"
SEARCH = "search"
# In seconds, measured in December 2026 (six lenses, 5x). The checks and the builds take half as long
# again at 1:1, where more is shown to compare with: these are between the two
TIMES = {READ: 32.0, SEARCH: 1420.0, CHECK: 230.0, BUILD: 150.0, ADJUST: 166.0}
# How far the engine's bar is within the search, and the share of its time gone by then (measured:
# the first focal length takes longest, and the lists of single parts more than their share)
SEARCH_BAR = (0.0, 0.1, 0.2, 0.33, 0.43, 0.53, 0.67, 0.77, 0.87, 1.0)
SEARCH_TIME = (0.0, 0.2, 0.3, 0.51, 0.575, 0.66, 0.78, 0.845, 0.94, 1.0)
NAMES = {**STAGE_NAMES, SEARCH: "Trying scan and tube lens pairs"}
MIRROR_NAMES = {
    **NAMES,
    SEARCH: "Trying relay lens pairs",
}  # between scan mirrors neither is a tube lens
# What the engine is doing (the first words that fit), and how the window says it
DOING = (
    ("same lenses", "the same lenses in both halves"),
    ("adding", "adding up the errors of both"),
    ("moving", "setting the gaps of the best"),
    ("exchanging", "changing one lens at a time in the best"),
    ("", "optimising each element"),
)
SET_PARALLEL = "the distance between scan lens and tube lens"
SET_PARALLEL_TO_MIRROR = "the distance between the two relay lenses"


# ---------------------------------------------------------------------------- the form


def joined_form(to_mirror: bool = False) -> SearchForm:
    """The form of the search into an objective, or onto a next scanning mirror (``to_mirror``),
    which knows what the scanner can do."""
    form = scan_and_tube_form(_usual_length_mm, to_mirror)

    def hints(values: Values) -> dict[str, str]:
        words = form.hints(values)
        usual_mm = _usual_length_mm(values)
        if usual_mm is not None:
            simple_mm = usual_mm / LONGEST_SHARE
            goal = "next mirror" if onto_mirror(values) else "objective"
            words["longest"] = f"scanner to {goal}; two simple lenses take {simple_mm:.0f} mm"
        words |= scanner_hints(values, angle_at_mirror_deg(values), fill_words(values))
        if onto_mirror(values) and values["next_mirror"] != PLAIN:
            widest_mm = widest_beam_mm(find_scanner(values["next_mirror"]), 0.0)
            words["next"] += (
                f"; TOO WIDE for this mirror, which takes {widest_mm:.1f} mm"
                if values["next_mm"] > widest_mm
                else f"; this mirror takes up to {widest_mm:.1f} mm"
            )
        return words

    def problem(values: Values) -> tuple[str, str]:
        if values["scanner"]:
            most_deg = furthest_deg(values["scanner"])
            if angle_at_mirror_deg(values) > most_deg + 1e-6:
                row = FIELD if by_objective(values) else ANGLE
                return row, (
                    f"Needs \u00b1{angle_at_mirror_deg(values):.1f}\u00b0 at the mirror; this scanner "
                    f"turns the light at most {most_deg:g}\u00b0"
                )
        row, why = scanner_problem(values, request_of(values))
        return (row, why) if row else form.problem(values)

    return with_engine_check(
        replace(form, hints=hints, problem=problem),
        lambda values: checked_relay(request_of(values)),
        "longest",
    )


def _usual_length_mm(values: Values) -> float | None:
    """The length the engine allows for these values if none is given; None if it refuses them."""
    try:
        found = checked_relay(replace(request_of({**values, PULSE: False}), longest_mm=None))
    except ValueError:
        return None
    return None if found.longest_mm is None else float(round(found.longest_mm))


def request_of(values: Values) -> RelayRequest:
    """What the form asks for."""
    limits = {
        **request_limits({**values, "free_space": False}, FROM_SCANNER),
        "free_space_mm": values["room_mm"],
    }
    return RelayRequest(
        back_aperture_mm=light_goes_onto_mm(values),
        next_mirror=values["next_mirror"] if onto_mirror(values) else None,
        objective_focal_mm=objective_focal_mm(values) if by_objective(values) else None,
        flat_field=must_be_flat(values),
        largest_bow_um=largest_bow_of(values),
        scanner=values["scanner"] or None,
        mirror_width_mm=mirror_width_of(values),
        field_deg=angle_at_mirror_deg(values),
        beam_diameter_mm=values["beam_mm"],
        beam_profile=profile_of(values),
        wavelengths_nm=three_wavelengths(values),
        least_mirror_room_mm=values["to_lens_mm"],
        longest_mm=values["longest"],
        wander_limit_percent=values["wander_percent"],
        most_lenses=values["most_lenses"],
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        any_coating=values["any_coating"],
        **limits,
    )


# -------------------------------------------------------------------------- the search


def run(values: Values, news: News, stop: Stop) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``).

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    request = checked_relay(request_of(values))
    reporter = reporter_of(request)
    keys = tuple(TIMES)
    names = MIRROR_NAMES if onto_mirror(values) else NAMES
    teller = Teller(tuple(names[key] for key in keys), tuple(TIMES.values()), news)
    bounds = _bounds()

    def progress(fraction: float, text: str) -> None:
        if text.startswith("Reading"):
            key, doing = READ, ""
        elif text.startswith("Scan lens of"):
            words = next(said for start, said in DOING if start in text)
            key, doing = SEARCH, f"{text.partition(':')[0].lower()}, {words}"
        elif text.startswith("As built"):
            key, doing = BUILD, which_design(text.removeprefix("As built, "))
        elif text.startswith("What to adjust"):
            key, doing = ADJUST, which_design(text.removeprefix("What to adjust, "))
        elif text.startswith(("Checking", "Relays")):
            doing = text.removeprefix("Checking ").removesuffix(" with RayCrafter's analyses")
            key, doing = CHECK, doing if " of " in doing else ""
        else:
            return
        start, end = bounds[key]
        within = (fraction - start) / (end - start) if end > start else 0.0
        if key == SEARCH:
            within = float(np.interp(within, SEARCH_BAR, SEARCH_TIME))
        teller.tell(keys.index(key), within, doing, can_finish=teller.best is not None)

    def on_better(design: FoundDesign) -> None:
        built = design.measures.as_built is not None
        teller.best = reporter.design(design, "best", FOUND, 1, built, _title(design))
        teller.measure = reporter.measure([teller.best], built)

    asked = asked_in_words(values)
    try:
        result = find_scan_relays(request, None, progress, stop, on_better)
    except ValueError as reason:  # it makes sense, but there is no lens to try
        return reporter.nothing(asked, in_plain_units(str(reason)), _advice(request), None)
    if not result.designs:
        return _nothing(asked, result, reporter)
    return _report(asked, result, reporter)


def reporter_of(request: RelayRequest) -> Reporter:
    """What says of a design what the window shows."""
    return Reporter(
        request,
        lambda design: _facts(design, request),
        "at the worst scan angle and the worst colour",
        shown_as=_up_to_the_objective,
        set_parallel=SET_PARALLEL if request.next_mirror is None else SET_PARALLEL_TO_MIRROR,
    )


def _bounds() -> dict[str, tuple[float, float]]:
    """Where each stage begins and ends on the engine's own bar."""
    checked = SEARCH_SHARE + CHECK_SHARE
    return {
        READ: (0.0, 0.0),
        SEARCH: (0.0, SEARCH_SHARE),
        CHECK: (SEARCH_SHARE, checked),
        BUILD: (checked, 1.0 - ADVICE_SHARE),
        ADJUST: (1.0 - ADVICE_SHARE, 1.0),
    }


# -------------------------------------------------------------------------- the report


def _beside(result: RelayResult) -> list[Beside]:
    """What the designs are compared with, in the order of the list."""
    beside = [
        Beside(result.apart, APART_KEY, SIMPLE, "Each chosen alone"),
    ]
    bought = result.bought_lens
    if isinstance(bought, RelayDesign):
        beside.append(Beside(bought, BOUGHT_KEY, BOUGHT, f"Pre-built: fills {_share(bought)}"))
    beside.append(Beside(result.plossls, PLOSSLS_KEY, SIMPLE, "Two Plossl pairs"))
    beside.append(Beside(result.scan_lens_twice, TWICE_KEY, BOUGHT, "Two pre-built scan lenses"))
    return beside


def _title(design: FoundDesign) -> str:
    """What marks a design found in the list: that it is symmetric, and how few lenses that takes."""
    assert isinstance(design, RelayDesign)
    return design.symmetric_words


def _with_notes(report: SearchReport, result: RelayResult, request: RelayRequest) -> SearchReport:
    """The report with what the user must check in the notes of every design, the other lenses to buy
    in those of the one shown, and the symmetric designs marked."""
    others = [
        f"{each.name} (fills {_share(each)}"
        + (
            f", {each.measures.as_built.median_strehl:.2f} in practice"
            if each.measures.as_built is not None
            else ""
        )
        + (f", {doubt})" if each.state and (doubt := doubt_of(each.state)) else ")")
        for each in result.others_to_buy
    ]
    first_notes = {}
    if others:
        first_notes[BOUGHT_KEY] = f"Other pairs to buy: {'; '.join(others)}."
    if result.other_scan_lenses_twice:
        named = "; ".join(map(_twice_in_brief, result.other_scan_lenses_twice))
        first_notes[TWICE_KEY] = f"Others bought twice: {named}."
    housing = _housing_words(request)

    def noted(design: ReportedDesign) -> ReportedDesign:
        first = (housing, first_notes.get(design.key, ""))
        return replace(design, notes=(*filter(None, first), *design.notes))

    return replace(
        report,
        designs=tuple(
            replace(noted(shown), title=_title(design))
            for shown, design in zip(report.designs, result.designs, strict=True)
        ),
        beside=tuple(map(noted, report.beside)),
    )


def _report(asked: str, result: RelayResult, reporter: Reporter) -> SearchResult:
    found = reporter.report(asked, result, _beside(result), "", [])
    request = reporter.request
    assert isinstance(request, RelayRequest)
    report = _with_notes(found.report, result, request)
    return replace(
        found,
        report=replace(
            report,
            summary=_summary(result, report),
            # The tiles have the figures: what is said of them, and how they compare, stands here
            searched=(
                *filter(None, (report.summary.strip(), _gain_words(result))),
                *map(in_plain_units, _searched(result)),
                *report.searched,
            ),
        ),
    )


def _nothing(asked: str, result: RelayResult, reporter: Reporter) -> SearchResult:
    """The report when no design does all that was asked: why, what would help, and what there is to
    compare with all the same."""
    request = reporter.request
    assert isinstance(request, RelayRequest)
    if result.stopped:
        why = "You ended the search before it had found a design."
    else:
        pair = "scan lens and tube lens" if request.next_mirror is None else "pair of relay lenses"
        verb = "do" if request.next_mirror is None else "does"
        why = f"No {pair} of the catalogue {verb} all this together."
        twice = result.scan_lens_twice
        if twice is not None:
            through = twice.measures.light_through >= ALL_THE_LIGHT
            does_it = through and not not_kept_by_bought(twice, request)
            start = (
                "Two pre-built scan lenses do"
                if does_it
                else "Two pre-built scan lenses, to compare with"
            )
            why += f" {_figures_of_twice(twice, start, request)}."
    found = reporter.nothing(asked, why, _advice(request), None)
    report = replace(found.report, stopped=result.stopped)
    if result.stopped:  # they were not judged alike
        return replace(found, report=report)
    others = reporter.report(asked, result, _beside(result), "", [])
    shown = _with_notes(others.report, result, request)
    report = replace(report, beside=shown.beside, measure=shown.measure)
    return SearchResult(report, others.benches, others.on_bench)


def _summary(result: RelayResult, report: SearchReport) -> str:
    """What to take from it, in two or three short sentences: whether two bought lenses do better,
    which design to take, and what symmetry costs."""
    return " ".join(
        filter(None, (_twice_words(result), _take(result, report), _symmetry_words(result)))
    )


def _take(result: RelayResult, report: SearchReport) -> str:
    """How many lenses to take, with their figure; why, and which, the tiles and the list say."""
    advice = result.lens_count_advice
    chosen = next(
        (row for row in result.by_lens_count if row.position and advice.endswith(f": {row.name}.")),
        None,
    )
    if chosen is None or not chosen.position:  # it is not in the list
        return advice[max(advice.rfind(BEST), 0) :]
    design = report.designs[chosen.position - 1]
    figure = report.measure.text(design.value) + (
        " in practice" if report.measure.in_practice else ""
    )
    start = BEST_OF_FEWER if f"{BEST_OF_FEWER}: " in advice else BEST
    start += " found" if _twice_words(result) else ""
    said = f"{start}: {COUNT_WORDS[chosen.lenses]}, {figure}."
    more = f" {MORE_LENSES}" if MORE_LENSES in advice else ""
    return f"{said}{why_not_the_first(result, list(report.designs))}{more}"


def _share(design: RelayDesign) -> str:
    assert design.relay is not None
    return f"{100.0 * min(design.relay.fills, 1.0):.0f} %"


def _fills(design: RelayDesign) -> str:
    whole = "the back aperture" if design.next_mirror is None else "the width asked for"
    return f"{_share(design)} of {whole}"


def _gain_words(result: RelayResult) -> str:
    """What choosing both together gains."""
    best, apart = result.designs[0], result.apart
    if apart is None or best.measures.as_built is None or apart.measures.as_built is None:
        return ""
    ours, theirs = best.measures.as_built.median_strehl, apart.measures.as_built.median_strehl
    return f"In practice {ours:.2f} chosen together, {theirs:.2f} with each lens chosen alone."


def _twice_in_brief(design: RelayDesign) -> str:
    """One more scan lens bought twice: its name and its figures."""
    built, through = design.measures.as_built, design.measures.light_through
    strehl = min(design.measures.strehl) if built is None else built.median_strehl
    said = [f"{strehl:.2f}" + ("" if built is None else " in practice")]
    if through < 0.999:
        said.append(f"{100.0 * through:.0f} % of the light gets through")
    if design.state and (doubt := doubt_of(design.state)):
        said.append(doubt)
    return f"{design.parts[0].part_number}: {', '.join(said)}"


def _figures_of_twice(twice: RelayDesign, start: str, request: RelayRequest) -> str:
    """Two pre-built scan lenses and their figure, with what is not known of it."""
    built = twice.measures.as_built
    strehl = min(twice.measures.strehl) if built is None else built.median_strehl
    doubt = doubt_of(twice.state) if twice.state else ""
    said = ["errors in their own making not counted", doubt]
    if twice.measures.light_through < ALL_THE_LIGHT:
        said.append(f"{100.0 * twice.measures.light_through:.0f} % of the light gets through")
    if not_kept_by_bought(twice, request):
        said.append("not all that was asked is kept: see the notes")
    known = "; ".join(filter(None, said))
    name = whitebox.short_name(twice.parts[0].part_number)
    figure = f"{strehl:.2f}" + ("" if built is None else " in practice")
    return f"{start}: two {name} back to back, {figure} ({known})"


def _twice_words(result: RelayResult) -> str:
    """That two pre-built scan lenses do better than the best design, plainly; else nothing."""
    best, twice = result.designs[0], result.scan_lens_twice
    if twice is None or not isinstance(best, RelayDesign) or not beats_the_best(best, twice):
        return ""
    assert isinstance(result.request, RelayRequest)
    start = "Two pre-built scan lenses do better than every design found"
    return f"{_figures_of_twice(twice, start, result.request)}."


def _symmetry_words(result: RelayResult) -> str:
    """What symmetry costs, or that the best design is symmetric; empty where the beam's width
    changes. Why no design is symmetric is said with what was searched."""
    if result.symmetric is None:
        return ""
    return result.symmetry.replace(" as built", " in practice").replace(" on paper", "")


def _housing_words(request: RelayRequest) -> str:
    """What the user must check at a next mirror, which the search knows only as a mirror."""
    if request.next_mirror is None:
        return ""
    return (
        f"Check that the next mirror's housing fits behind the last lens: at least "
        f"{request.free_space_mm:g} mm to the mirror's middle."
    )


def _searched(result: RelayResult) -> list[str]:
    """What the engine says of the lists it made, without the sentences for scripts, and why no
    design is symmetric."""
    said = [said for said in result.covered if said.startswith(("The lists were", "Their wave"))]
    if result.symmetric is None and result.symmetry:
        said.append(result.symmetry)
    return said


def _up_to_the_objective(design: FoundDesign) -> OpticalState:
    assert design.state is not None
    return without_objective(design.state)


def _facts(design: FoundDesign, request: RelayRequest) -> list[Fact]:
    assert isinstance(design, RelayDesign) and design.relay is not None
    relay = design.relay
    cut = 100.0 * (1.0 - relay.edge_share)
    # The user's own relay may be of off-axis parabolas (#631)
    of_mirrors = design.state is not None and any(map(is_parabola, design.state.elements))
    part = "mirror" if of_mirrors else "lens"
    goal, plane = request.goes_to.removeprefix("the "), request.arrives_at
    facts = [
        Fact("Fills", _fills(design), f"beam diameter there: {relay.beam_mm:.1f} mm"),
        Fact(
            "Beam moves by",
            f"{relay.wander_mm:.2f} mm ({100.0 * relay.wander_share:.1f} %)"
            if math.isfinite(relay.wander_share)
            else "not known: no light arrives",
            (
                f"on {plane}, over the scan"
                + (
                    f"; costs {cut:.1f} % of the light at most"
                    if request.next_mirror is None
                    else ", in per cent of its width"
                )
            ),
        ),
        Fact("Magnification", f"{relay.magnification:.2f}\u00d7", "of the beam diameter"),
        Fact(
            "Focal lengths",
            f"{relay.scan_focal_length_mm:.1f} and {relay.tube_focal_length_mm:.0f} mm",
            "scan lens and tube lens"
            if request.next_mirror is None
            else f"first and second relay {part}",
        ),
        Fact("Length", f"{relay.relay_length_mm:.0f} mm", f"scanner to {goal}"),
        Fact(f"Scanner to first {part}", f"{design.pupil_distance_mm:.0f} mm", "along the axis"),
        Fact(
            f"Angle at the {goal}", f"\u00b1{relay.objective_angle_deg:.2f}\u00b0", "at full scan"
        ),
        light_lost(design, request.wavelengths_nm),
    ]
    if design.objective is not None:
        focal = f"f = {design.objective.focal_length_mm:.4g} mm"
        facts.append(
            Fact(
                "Scan at the sample",
                f"{design.objective.field_mm:.2f} mm wide",
                f"on the bench, with an ideal objective of {focal}, {design.objective.words}",
            )
        )
    if relay.curvature_depths is not None:
        depths = f"{relay.curvature_depths:.1f} depths of focus"
        facts.append(
            Fact("Focus shifts by", depths, "middle to edge of the scan; within 1 is sharp")
        )
    if design.bow_um is not None:
        bow = f"{design.bow_um:.1f} \u00b5m"
        facts.append(Fact("Focal plane bows by", bow, design.bow_sentence))
    apart = f"{relay.lateral_colour_airy:.1f} Airy radii"
    facts.append(Fact("Colours apart at the edge", apart, "in the focus, at full scan"))
    return facts


def _advice(request: RelayRequest) -> list[Advice]:
    """Which rows of the form to change where nothing is found."""
    advice: list[Advice] = [
        (WANDER, f"Let the beam move further on {request.arrives_at}."),
        ("longest", "Allow a longer design."),
        (RELAY_ROOM, f"Ask for less room in front of {request.goes_to}."),
    ]
    if request.gdd_limit_fs2 is not None:
        advice.insert(0, (PULSE, "Allow the pulses to be stretched more."))
    if request.largest_bow_um is not None:
        advice.insert(0, (LARGEST_BOW, "Allow a larger bow."))
    if request.most_lenses < 6:
        advice.insert(0, ("lenses", "Allow more lenses."))
    if not request.any_coating:
        advice.append(("coating", "Allow any coating: each lens may lose more light."))
    if len(request.suppliers) < 2:
        advice.append(("makers", "Take the lenses of both makers."))
    return advice
