"""The beam expander search (``expander_search``) for the search window (#593).

``joined_form`` is its form, ``run`` the search from the form's values to a report. See
``search_adapter`` for what an adapter is, and ``strehl_adapter`` for what it shares with others.
It has no Qt code.
"""

from __future__ import annotations

from raycrafter.core.build_limits import FROM_BEAM
from raycrafter.core.expander_measures import LARGEST_DECENTRE_MM, ExpanderMeasures
from raycrafter.core.expander_request import (
    FOCUS_ALLOWED,
    NO_FOCUS,
    ExpanderRequest,
    checked_expander,
)
from raycrafter.core.expander_result import ExpanderDesign
from raycrafter.core.expander_search import find_beam_expanders, shares_of
from raycrafter.core.search_adapter import News, Stop, preferred_of, suppliers_of
from raycrafter.core.search_form import SearchForm, Values, wavelengths_of
from raycrafter.core.search_forms import OUT_WITHIN, expander_form, profile_of
from raycrafter.core.search_report import SIMPLE, Fact, SearchResult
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
    with_engine_check,
)
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult

SIMPLE_KEY = "simple"
# About what share of the time each stage takes
TIMES = {READ: 0.05, FEW: 0.01, THREES: 0.23, CHECK: 0.09, BUILD: 0.56, ADJUST: 0.06}
THREES_WORDS = "Groups of three of those that truly differ, by quick formulas"


def joined_form() -> SearchForm:
    """The form of the search."""
    return with_engine_check(
        expander_form(), lambda values: checked_expander(request_of(values)), "out"
    )


def request_of(values: Values) -> ExpanderRequest:
    """What the form asks for."""
    return ExpanderRequest(
        beam_in_mm=values["in_mm"],
        beam_profile=profile_of(values),
        wavelengths_nm=wavelengths_of(values),
        beam_out_mm=values["out_mm"],
        ratio_tolerance_percent=values[OUT_WITHIN],
        longest_mm=values["longest"],
        focus=FOCUS_ALLOWED if values["focus"] else NO_FOCUS,
        most_lenses=values["most_lenses"],
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        any_coating=values["any_coating"],
        **request_limits(values, FROM_BEAM),
    )


def run(values: Values, news: News, stop: Stop) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``).

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    request = checked_expander(request_of(values))
    reporter = reporter_of(request)
    steps = Steps(TIMES, shares_of(request), news)
    asked = expander_form().asked(values)
    try:
        result = find_beam_expanders(
            request, None, steps, stop, lambda design: steps.show_best(reporter, design)
        )
    except ValueError as reason:  # it makes sense, but there is no lens to try
        why, advice = _why_nothing(request, None)
        return reporter.nothing(asked, why, advice, None, engine_words=[str(reason)])
    if not result.designs:
        why, advice = _why_nothing(request, result)
        return reporter.nothing(asked, why, advice, result, THREES_WORDS, result.covered)
    beside = [Beside(result.simple_pair, SIMPLE_KEY, SIMPLE, "Best two simple lenses")]
    return reporter.report(asked, result, beside, THREES_WORDS)


def reporter_of(request: ExpanderRequest) -> Reporter:
    """What says of a design what the window shows."""
    return Reporter(request, _facts, "at the worst colour", has_image=False)


def _facts(design: FoundDesign) -> list[Fact]:
    assert isinstance(design, ExpanderDesign) and design.expander is not None
    measures, expander = design.measures, design.expander
    focus = expander.inner_focus
    facts = [
        Fact(
            "Beam out",
            f"{expander.beam_out_mm:.2f} mm",
            f"{expander.ratio:.3g} times as wide as before",
        ),
        Fact("Length", f"{measures.length_mm:.0f} mm", "first glass to last"),
        light_lost(design, expander.wavelengths_nm),
        Fact(
            "Focus between lenses",
            "none"
            if focus is None
            else f"{focus.distance_mm:.0f} mm behind lens {focus.behind_lens}",
            "" if focus is None else "a strong pulse can spark in the air there",
        ),
        Fact(
            "Space may be off by",
            f"{expander.spacing_error_mm:.2g} mm",
            f"{_what_is_set(design, expander)} alone, until the Strehl ratio is a fifth lower",
        ),
    ]
    if len(expander.wavelengths_nm) > 1:
        apart = max(expander.spacing_change_mm) - min(expander.spacing_change_mm)
        words = "between the space that is best for one colour and for another"
        facts.append(Fact("Colours move the space by", f"{apart:.2f} mm", words))
    off_mm = min(expander.decentre_error_mm)
    most = off_mm >= LARGEST_DECENTRE_MM
    facts.append(
        Fact(
            "Lens may be off centre by",
            f"{'more than ' if most else ''}{off_mm:.2g} mm",
            "one lens alone, until the Strehl ratio is a fifth lower",
        )
    )
    return facts


def _what_is_set(design: ExpanderDesign, expander: ExpanderMeasures) -> str:
    """The distance that makes the light parallel, in words."""
    if expander.focused_part:
        return f"the focus of the {expander.focused_part}"
    return f"the gap behind {design.parts[expander.adjusted_gap - 1].part_number}"


def _why_nothing(
    request: ExpanderRequest, result: TubeLensResult | None
) -> tuple[str, list[Advice]]:
    """Why there is no design, and which rows of the form to change. ``result`` is None if there
    was no lens to try."""
    advice: list[Advice] = []
    if result is not None:
        advice.append(("longest", "Allow a longer design."))
    if request.most_lenses < 3:
        advice.append(("lenses", "Allow three lenses."))
    if request.focus == NO_FOCUS:
        advice.append(
            ("focus", "Allow a focus between the lenses, if the laser is not too strong.")
        )
    if not request.any_coating:
        words = "Allow any coating: there are more lenses, but each may lose more light."
        advice.append(("coating", words))
    if len(request.suppliers) < 2:
        advice.append(("makers", "Take the lenses of both makers."))
    advice.append(("out", "Ask for a beam that changes less in width."))
    makers = " or ".join(request.suppliers)
    if result is None:
        return f"No lens of {makers} is wide enough and suits these colours.", advice
    if not any(each.allowed for each in result.coverage):
        focus = " without a focus between them" if request.focus == NO_FOCUS else ""
        why = (
            f"No lenses of {makers}{focus} make a beam of {request.beam_in_mm:g} mm "
            f"{request.beam_out_mm:g} mm wide within {request.longest_mm:g} mm."
        )
        return why, advice
    return "Every design with this ratio loses light at the rim of a lens.", advice
