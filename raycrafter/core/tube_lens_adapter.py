"""The tube lens search (``tube_lens_search``) for the search window (#593).

``joined_form`` is its form, ``run`` the search from the form's values to a report. See
``search_adapter`` for what an adapter is. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import replace

from raycrafter.core.lens_search import Coverage
from raycrafter.core.mount_presets import DEFAULT_MOUNT
from raycrafter.core.search_adapter import (
    News,
    Stop,
    Teller,
    air_lengths,
    in_plain_units,
    part_of,
    preferred_of,
    suppliers_of,
    tie_groups,
)
from raycrafter.core.search_form import SearchForm, Values, wavelengths_of, without_rows
from raycrafter.core.search_forms import FREE_SPACE, PULSE, tube_lens_form
from raycrafter.core.search_report import (
    BOUGHT,
    FOUND,
    SIMPLE,
    Fact,
    LensCount,
    Measure,
    ReportedDesign,
    SearchReport,
    SearchResult,
    drawing_of,
)
from raycrafter.core.searched_design import GOOD_STREHL
from raycrafter.core.state import OpticalState
from raycrafter.core.tube_lens_request import TubeLensRequest, checked
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult
from raycrafter.core.tube_lens_search import AS_BUILT_SHARE, SEARCH_SHARE, find_tube_lenses

NOT_TAKEN = (FREE_SPACE, PULSE)  # rows of the form that the search has no choice for yet
SINGLE_KEY, BOUGHT_KEY = "single", "bought"
WORDS = ((0.9, "very sharp"), (0.8, "sharp"), (0.5, "soft"), (0.0, "blurred"))
USUAL_LOWEST = 0.7  # of the scale, unless a design is below it
READ, FEW, THREES, CHECK, BUILD = "read", "few", "threes", "check", "build"
# Each stage: its name, and about what share of the time it takes (f = 200 mm, three colours)
STAGES = {
    READ: ("Read the lenses", 0.01),
    FEW: ("Try every single lens and pair", 0.01),
    THREES: ("Try groups of three", 0.10),
    CHECK: ("Check the best in full", 0.08),
    BUILD: ("Build the best on paper, many times", 0.80),
}


def joined_form() -> SearchForm:
    """The form, with only the rows the search takes."""
    form = without_rows(tube_lens_form(), *NOT_TAKEN)

    def problem(values: Values) -> tuple[str, str]:
        row, why = form.problem(values)
        if not row:
            try:
                checked(request_of(values))
            except ValueError as refused:
                return "focal", str(refused)
        return row, why

    return replace(form, problem=problem)


def request_of(values: Values) -> TubeLensRequest:
    """What the form asks for."""
    return TubeLensRequest(
        focal_length_mm=values["focal_mm"],
        beam_diameter_mm=values["beam_mm"],
        field_deg=values["angle_deg"],
        wavelengths_nm=wavelengths_of(values["wavelengths"]),
        colours_together=values["together"],
        pupil_distance_mm=values["to_lens_mm"],
        longest_mm=values["longest"],
        least_room_behind_mm=values["room_mm"],
        most_lenses=values["most_lenses"],
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        any_coating=values["any_coating"],
        adjustments=False,  # the window does not show the advice yet, and it takes time
    )


# ------------------------------------------------------------------- the progress


class _Progress:
    """Turns the engine's progress, a share of its own bar and a sentence, into the window's."""

    def __init__(self, request: TubeLensRequest, news: News) -> None:
        self.request = request
        self.keys = [key for key in STAGES if key != THREES or request.most_lenses > 2]
        names, shares = zip(*(STAGES[key] for key in self.keys), strict=True)
        self.teller = Teller(names, shares, news)
        self.best_is_built = False

    def __call__(self, fraction: float, text: str) -> None:
        """What the engine calls."""
        searched, checked_all = SEARCH_SHARE, 1.0 - AS_BUILT_SHARE
        if text.startswith("As built"):
            within = (fraction - checked_all) / AS_BUILT_SHARE
            doing = text.removeprefix("As built, ").rsplit("): ", 1)[0]
            self._tell(BUILD, within, doing + ")" * (doing.count("(") - doing.count(")")))
        elif text.startswith("Checking"):
            within = (fraction - searched) / (checked_all - searched)
            doing = text.removeprefix("Checking ").removesuffix(" with RayCrafter's analyses")
            self._tell(CHECK, within, doing if " of " in doing else "")
        elif text.startswith("Three lenses"):
            is_moving = "moving" in text
            words = "setting the gaps of the best" if is_moving else "every group, quickly"
            self._tell(THREES, fraction / searched, words)
        elif text.startswith("Two lenses"):
            self._tell(FEW, 0.5)
        elif text.startswith("Reading"):
            self._tell(READ, 0.0)

    def _tell(self, key: str, within: float, doing: str = "") -> None:
        stage = self.keys.index(key)
        self.teller.tell(stage, within, doing, can_finish=stage > self.keys.index(FEW))

    def better(self, design: FoundDesign) -> None:
        """The engine has a new best design."""
        built = design.measures.as_built is not None
        self.teller.best = _reported(design, "best", FOUND, 1, self.request, built)
        self.teller.measure = _measure([self.teller.best], built)


def run(values: Values, news: News, stop: Stop) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``).

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    request = checked(request_of(values))
    progress = _Progress(request, news)
    asked = tube_lens_form().asked({**tube_lens_form().starting_values(), **values})
    try:
        result = find_tube_lenses(request, None, progress, stop, progress.better)
    except ValueError:  # it makes sense, but there is no lens to try
        return SearchResult(_nothing(asked, request, None), {})
    return report_of(asked, result, request)


# --------------------------------------------------------------------- the report


def report_of(asked: str, result: TubeLensResult, request: TubeLensRequest) -> SearchResult:
    """The search's result as the window shows it. ``request`` has every value filled in."""
    if not result.designs:
        return SearchResult(_nothing(asked, request, result), {})
    built = any(design.measures.as_built is not None for design in result.designs)
    groups = tie_groups([design.rank for design in result.designs])
    reported: list[ReportedDesign] = []
    benches: dict[str, OpticalState] = {}

    def add(design: FoundDesign, key: str, kind: str, group: int, title: str = "") -> None:
        reported.append(_reported(design, key, kind, group, request, built, title))
        assert design.state is not None
        benches[key] = design.state

    for number, (design, group) in enumerate(zip(result.designs, groups, strict=True), start=1):
        add(design, f"found {number}", FOUND, group)
    single, bought = result.single_achromat, result.bought_lens
    if single is not None and all(each.name != single.name for each in result.designs):
        add(single, SINGLE_KEY, SIMPLE, 0, "Best single achromat")
    if bought is not None:
        add(bought, BOUGHT_KEY, BOUGHT, 0, "Bought whole")
    found = tuple(each for each in reported if each.kind == FOUND)
    beside = tuple(each for each in reported if each.kind != FOUND)
    has_ties = len(set(groups)) < len(groups)
    report = SearchReport(
        asked=asked,
        measure=_measure(reported, built),
        designs=found,
        beside=beside,
        lens_counts=_lens_counts(found, beside, result, request),
        range_words="Eight builds in ten",
        order_words=(
            "Equally good designs are too close to tell apart: choose by size or lens count."
            if has_ties
            else ""
        ),
        searched=_searched(result, request, built),
        left_out=_left_out(result),
        stopped=result.stopped,
    )
    return SearchResult(report, benches)


def _measure(designs: list[ReportedDesign], built: bool) -> Measure:
    """The Strehl ratio when built; on paper if no design was built."""
    figures = [
        figure
        for design in designs
        if design.kind == FOUND
        for figure in (design.value, design.low)
        if figure is not None
    ]
    lowest = math.floor(10.0 * min(figures, default=1.0)) / 10.0
    where = "at the worst place of the image and the worst colour; 1 is perfect"
    return Measure(
        name="Strehl ratio when built" if built else "Strehl ratio on paper",
        explanation=(
            f"The middle one of many builds with the usual errors, {where}"
            if built
            else f"With no errors in the building, {where}"
        ),
        lowest=max(0.0, min(lowest, USUAL_LOWEST)),
        highest=1.0,
        words=WORDS,
    )


def _reported(
    design: FoundDesign,
    key: str,
    kind: str,
    group: int,
    request: TubeLensRequest,
    built: bool,
    title: str = "",
) -> ReportedDesign:
    """One design. ``built`` says which Strehl ratio the report compares by."""
    assert design.state is not None
    measures, as_built = design.measures, design.measures.as_built
    gaps = [*design.gaps_mm, measures.room_behind_mm]
    value = low = high = None
    if not built:
        value = min(measures.strehl)
    elif as_built is not None:
        value, low, high = as_built.median_strehl, as_built.low_strehl, as_built.high_strehl
    wavelengths = request.wavelengths_nm
    return ReportedDesign(
        key=key,
        kind=kind,
        parts=tuple(
            part_of(part.part_number, part.reversed, gap)
            for part, gap in zip(design.parts, gaps, strict=True)
        ),
        value=value,
        low=low,
        high=high,
        drawing=drawing_of(design.state, wavelengths[len(wavelengths) // 2]),
        tie_group=group,
        facts=_facts(design, request),
        adjustments_known=False,
        lengths=air_lengths(design.state),
        notes=_notes(design),
        title=title,
    )


def _facts(design: FoundDesign, request: TubeLensRequest) -> tuple[Fact, ...]:
    measures, as_built = design.measures, design.measures.as_built
    places = "middle, half way, edge" if len(measures.strehl) > 1 else "middle"
    passed = measures.transmission
    lost = (
        "not known"
        if any(share is None for share in passed)
        else f"{100.0 * (1.0 - min(share for share in passed if share is not None)):.0f} %"
    )
    facts = [
        Fact("Focal length", f"{measures.focal_length_mm:.1f} mm", "at the middle colour"),
        Fact("Length", f"{measures.length_mm:.0f} mm", "first glass to camera"),
        Fact("Room behind", f"{measures.room_behind_mm:.0f} mm", "last glass to camera"),
        Fact("Light lost", lost, "in glass and coatings, at the worst colour"),
        Fact(
            "Strehl ratio on paper",
            " / ".join(f"{each:.2f}" for each in measures.strehl),
            f"{places}; worst colour",
        ),
    ]
    if as_built is not None:
        good = f"{100.0 * as_built.share_good:.0f} %"
        facts.append(Fact("Builds that are sharp", good, f"Strehl ratio {GOOD_STREHL:g} or more"))
    facts.append(
        Fact(
            "Spot radius",
            " / ".join(f"{each:.1f}" for each in measures.rms_spot_um) + " \u00b5m",
            f"{places}; RMS, worst colour",
        )
    )
    facts.append(Fact("Airy radius", f"{measures.airy_radius_um:.1f} \u00b5m", "smallest possible"))
    if len(request.wavelengths_nm) > 1 and request.field_deg > 0.0:
        apart = f"{measures.lateral_colour_um:.1f} \u00b5m"
        facts.append(Fact("Colours apart at the edge", apart, "in the image"))
    return tuple(facts)


def _notes(design: FoundDesign) -> tuple[str, ...]:
    notes = [*design.notes, *design.measures.transmission_notes]
    as_built = design.measures.as_built
    if as_built is not None:
        gap = ", and one gap set for the best image" if as_built.shimmed_gap else ""
        notes.append(f"The figure when built is with the camera focused anew in each build{gap}.")
    return tuple(in_plain_units(note) for note in dict.fromkeys(notes))


def _lens_counts(
    found: tuple[ReportedDesign, ...],
    beside: tuple[ReportedDesign, ...],
    result: TubeLensResult,
    request: TubeLensRequest,
) -> tuple[LensCount, ...]:
    """The best design with each number of lenses that was asked for."""
    finished = {each.lens_count: each.finished for each in result.coverage}
    counts = []
    for lenses in range(request.fewest_lenses, request.most_lenses + 1):
        best = next((design for design in found if design.lens_count == lenses), None)
        if best is None and lenses == 1:
            best = next((design for design in beside if design.kind == SIMPLE), None)
        words = "none fits" if finished.get(lenses, False) else "not searched to the end"
        counts.append(LensCount(lenses, best.key) if best else LensCount(lenses, "", words))
    return tuple(counts)


# ------------------------------------------------------ what was searched, or in the way


def _searched(result: TubeLensResult, request: TubeLensRequest, built: bool) -> tuple[str, ...]:
    lines = [_coverage_words(each) for each in result.coverage]
    lines.append("The best were checked with RayCrafter's own analyses.")
    if built:
        mount = DEFAULT_MOUNT
        lines.append(
            f"Each was then built on paper up to {request.as_built_builds} times, every lens up to "
            f"{mount.decentre_mm:g} mm off centre, {mount.tilt_deg:.2g}\u00b0 tilted and "
            f"{mount.gap_mm:g} mm out of place, as in Thorlabs' lens tubes, and with the makers' "
            "own tolerances."
        )
    narrowest = {each.lens_count: each.lenses for each in result.coverage}
    if narrowest.get(3, 0) < narrowest.get(1, narrowest.get(2, 0)) and 3 in narrowest:
        lines.append(
            "Groups of three were tried among the narrower lenses only: all take too long."
        )
    return tuple(lines)


def _coverage_words(coverage: Coverage) -> str:
    """How many of one number of lenses were tried."""
    if coverage.lens_count == 1:
        return f"All {coverage.lenses:,} lenses alone, each way round counted."
    what = "pairs" if coverage.lens_count == 2 else "groups of three"
    if coverage.looked_at < coverage.combinations:
        return f"{coverage.looked_at:,} of the {coverage.combinations:,} {what} of these lenses."
    if coverage.lens_count == 2:
        return f"All {coverage.combinations:,} pairs of these lenses."
    return (
        f"All {coverage.combinations:,} {what}, by quick formulas at a few spacings; "
        f"{coverage.traced:,} of them with real rays. A good one may have been missed."
    )


def _left_out(result: TubeLensResult) -> tuple[str, ...]:
    start = "Catalogue parts left out: "
    lines = [
        f"Parts of the catalogue: {line.removeprefix(start)}"
        for line in result.covered
        if line.startswith(start)
    ]
    lines += [f"{note}." for note in result.comparison_notes]
    lines.append("Designs that are nearly the same as a better one.")
    return tuple(in_plain_units(line) for line in lines)


def _nothing(asked: str, request: TubeLensRequest, result: TubeLensResult | None) -> SearchReport:
    """The report when there is no design: why, and which values would help."""
    stopped = result is not None and result.stopped
    nothing = SearchReport(asked, _measure([], False), (), stopped=stopped)
    if stopped:
        return replace(nothing, why_nothing="You ended the search before it had found a design.")
    nearer = ("to_lens", "Bring the first lens nearer: the light is narrower there.")
    smaller = ("angle", "Ask for a smaller angle: the light is then narrower at the lenses.")
    narrower = ("beam", "Ask for narrower light.")
    coating = ("coating", "Allow any coating: there are more lenses, but each may lose more light.")
    colours = ("colours", "Ask for fewer colours: one coating has to suit them all.")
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
        if request.pupil_distance_mm:
            for_width.insert(0, nearer)
    searched: tuple[str, ...] = ()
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
            f"a focal length of {request.focal_length_mm:g} mm with {request.least_room_behind_mm:g} "
            f"mm or more behind the last lens and {request.longest_mm:g} mm or less in all."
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
    if result is not None:
        searched = tuple(_coverage_words(each) for each in result.coverage)
    return replace(nothing, why_nothing=why, try_instead=tuple(advice[:4]), searched=searched)
