"""The search for lenses that make the light of a source parallel (#618), for the search window and for
scripts.

Light takes the same path backwards, so this is the tube lens search (``tube_lens_search``) for a lens
that focuses a parallel beam onto the source, and what it finds is turned round
(``turned_design``). The parallel beam's angles are those from the centre and the edge of the source;
it turns about the front focal point, as each point of a fibre or an LED shines about the axis.

**Two figures.** The lenses for a source no wider than a few diffraction spots are judged by their
Strehl ratio as built, as every search does. A wider source (``source_forms.is_wide``) spreads the
beam by its own width, and an error of many waves may add nothing to that. Its designs are
compared by ``parallel_share``: the spread by the source alone over that with the lenses' blur added.
They have no simulated builds, whose Strehl ratios would all be about 0.

See ``search_adapter`` for what an adapter is. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from raycrafter.core.lens_counts import (
    LENS_COUNTS,
    CountRule,
    LensCountQuality,
    lens_count_advice,
    quality_by_lens_count,
)
from raycrafter.core.search_adapter import News, Stop, air_lengths, preferred_of, suppliers_of
from raycrafter.core.search_form import SearchForm, Values, wavelengths_of
from raycrafter.core.search_forms import COLOURS, FOCAL_WITHIN
from raycrafter.core.search_report import (
    SIMPLE,
    Curve,
    Fact,
    Measure,
    ReportedDesign,
    SearchResult,
    drawing_of,
)
from raycrafter.core.searched_design import PlacedPart
from raycrafter.core.source_forms import (
    BEAM,
    NA,
    ROOM,
    SOURCE,
    SOURCE_MM,
    SOURCE_NA,
    collimator_form,
    focal_length_mm,
    is_wide,
    source_spread_deg,
)
from raycrafter.core.state import OpticalState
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
from raycrafter.core.tube_lens_adapter import SINGLE_KEY, THREES_WORDS
from raycrafter.core.tube_lens_request import MOST_DESIGNS, TubeLensRequest, checked
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult
from raycrafter.core.tube_lens_search import find_tube_lenses, shares_of
from raycrafter.core.turned_design import adjustments_turned, collimating

TIMES = {READ: 5.0, FEW: 6.0, THREES: 150.0, CHECK: 25.0, BUILD: 45.0, ADJUST: 50.0}
LISTED = 10
SAME_SHARE = 0.005  # designs whose shares differ by less are as good
EVEN_DISC = 1.0 / (2.0 * math.sqrt(2.0))  # the RMS radius of an evenly lit disc, over its width


def joined_form() -> SearchForm:
    """The form of the search."""
    return with_engine_check(
        collimator_form(), lambda values: checked(request_of(values)), SOURCE_NA
    )


def request_of(values: Values) -> TubeLensRequest:
    """What the form asks for, as a lens that focuses a parallel beam onto the source."""
    focal_mm = focal_length_mm(values)
    wide = is_wide(values)
    return TubeLensRequest(
        focal_length_mm=focal_mm,
        beam_diameter_mm=values["beam_mm"],
        field_deg=0.5 * source_spread_deg(values),
        focal_tolerance_percent=values[FOCAL_WITHIN],
        wavelengths_nm=wavelengths_of(values),
        colours_together=True,
        pupil_distance_mm=focal_mm,
        longest_mm=values["longest"],
        least_room_behind_mm=values["room_mm"],
        most_lenses=values["most_lenses"],
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        any_coating=values["any_coating"],
        # A wide source's are put in another order afterwards, from more of them
        designs=MOST_DESIGNS if wide else LISTED,
        as_built=not wide,
        adjustments=not wide,
        **request_limits(values),
    )


# ------------------------------------------------------------------------- a wide source


def parallel_share(design: FoundDesign, source_mm: float) -> float:
    """How much of the spread of the light is the source's own (0 to 1): the RMS radius of the
    source over that with the lenses' blur in it added, where that is worst."""
    source_um = 1000.0 * EVEN_DISC * source_mm
    return source_um / math.hypot(source_um, max(design.measures.rms_spot_um))


def _by_share(result: TubeLensResult, source_mm: float) -> TubeLensResult:
    """The result with its designs in the order of ``parallel_share``, and the numbers of lenses
    compared by it."""

    def share(design: FoundDesign) -> float:
        return parallel_share(design, source_mm)

    def row(
        design: FoundDesign, position: int, searched: bool, compared: int, note: str = ""
    ) -> LensCountQuality:
        return LensCountQuality(
            len(design.parts),
            searched,
            design.name,
            position,
            share(design),
            strehl_on_paper=share(design),
            length_mm=design.measures.length_mm,
            compared=compared,
            note=note,
        )

    rule = CountRule(
        row=row,
        score=lambda design: (0.0, share(design)),
        as_good=SAME_SHARE,
        worth=0.02,
        differ=SAME_SHARE,
        needed=math.inf,
        good=math.inf,
        figure=_percent,
        gain=lambda gain: f"{100.0 * gain:.0f} %",
        change=lambda before, now: f"{_percent(before)} \u2192 {_percent(now)}",
        how=("", ""),
    )
    judged = sorted(result.designs, key=share, reverse=True)
    listed = judged[:LISTED]
    # The best with each number of lenses is listed, in the place of the last
    for count in LENS_COUNTS:
        best = next((each for each in judged if len(each.parts) == count), None)
        if best is not None and best not in listed:
            listed[-1:] = [best]
            listed.sort(key=share, reverse=True)
    rank = 0
    for number, design in enumerate(listed, start=1):
        if number == 1 or share(listed[rank - 1]) - share(design) > SAME_SHARE:
            rank = number
        design.rank = rank
    searched = range(result.request.fewest_lenses, result.request.most_lenses + 1)
    achromat = result.single_achromat
    beside = [(achromat, "the best single achromat")] if achromat is not None else []
    rows = quality_by_lens_count(
        judged, beside, list(searched), listed=listed, ended=result.stopped, rule=rule
    )
    advice = lens_count_advice(rows, rule, max(LENS_COUNTS)) if judged else ""
    return replace(result, designs=listed, by_lens_count=rows, lens_count_advice=advice)


def _percent(share: float) -> str:
    return f"{100.0 * share:.0f} %"


# ----------------------------------------------------------------------------- the report


class CollimatorReporter(Reporter):
    """Says of a design that focuses what the window shows of it turned round."""

    def __init__(self, request: TubeLensRequest, values: Values) -> None:
        super().__init__(
            request,
            lambda design: _facts(design, values),
            "at the worst place of the source and the worst colour",
            set_parallel="the distance to the source",
        )
        # A frozen dataclass
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "wide", is_wide(values))

    values: Values
    wide: bool

    def bench(self, state: OpticalState) -> OpticalState:
        """A design's bench turned round, with the source."""
        values = self.values
        return collimating(state, values[SOURCE_MM], values[NA], self.request.wavelengths_nm)

    def _as_opened(self, state: OpticalState) -> OpticalState:
        return self.bench(state)

    def measure(self, designs: Sequence[ReportedDesign], built: bool) -> Measure:
        """The Strehl ratio, or of a wide source how much of the spread is its own."""
        if not self.wide:
            return super().measure(designs, built)
        lowest = min((each.value for each in designs if each.value is not None), default=90.0)
        return Measure(
            name="Parallel light",
            explanation=(
                "100 %: as parallel as the width of this source allows. Less: the lenses' blur "
                "spreads it further."
            ),
            lowest=min(80.0, 10.0 * math.floor(0.1 * lowest)),
            highest=100.0,
            unit=" %",
            words=((98.0, "as good as it gets"), (90.0, "good"), (70.0, "fair"), (0.0, "poor")),
        )

    def design(
        self, design: FoundDesign, key: str, kind: str, group: int, built: bool, title: str = ""
    ) -> ReportedDesign:
        """One design, turned round."""
        assert design.state is not None
        turned = [replace(part, reversed=not part.reversed) for part in reversed(design.parts)]
        count, advice = len(turned), design.adjustments
        measures = design.measures
        as_built = measures.as_built
        if as_built is not None and as_built.adjusted_gap is not None:
            as_built = replace(as_built, adjusted_gap=count - as_built.adjusted_gap)
        about = replace(
            design,
            name=_name(turned),
            parts=turned,
            gaps_mm=design.gaps_mm[::-1],
            adjustments=None if advice is None else adjustments_turned(advice, count),
            measures=replace(measures, as_built=as_built),
        )
        shown = super().design(about, key, kind, group, built, title)
        bench = self.bench(design.state)
        wavelengths = self.request.wavelengths_nm
        last = replace(shown.parts[-1], gap_after_mm=None)
        shown = replace(
            shown,
            parts=(*shown.parts[:-1], last),
            drawing=drawing_of(bench, wavelengths[len(wavelengths) // 2], with_image=False),
            lengths=air_lengths(bench, to_image=False),
        )
        if not self.wide:
            return shown
        share = 100.0 * parallel_share(design, self.values[SOURCE_MM])
        return replace(shown, value=share, low=None, high=None, places=())

    def curve(self, design: FoundDesign) -> Curve | None:
        """None for a wide source, which is not judged by the Strehl ratio. What lies between its points
        is not worked out: the bench has a source there and no beams at angles."""
        curve = None if self.wide else super().curve(design)
        return None if curve is None else replace(curve, can_be_finer=False)

    def _order_words(self, built: bool, has_ties: bool) -> str:
        if not self.wide:
            return super()._order_words(built, has_ties)
        said = "In order of how little the lenses add to the spread of the beam."
        return f"{said} Equally good: choose by size or lens count." if has_ties else said

    def _lens_count_words(self, advice: str, built: bool) -> str:
        return advice if self.wide else super()._lens_count_words(advice, built)


def _name(parts: Sequence[PlacedPart]) -> str:
    return " + ".join(
        part.part_number + (" (turned round)" if part.reversed else "") for part in parts
    )


def reporter_of(values: Values) -> CollimatorReporter:
    """What says of a design what the window shows. ``values`` are the form's."""
    return CollimatorReporter(checked(request_of(values)), values)


def _facts(design: FoundDesign, values: Values) -> list[Fact]:
    measures = design.measures
    focal_mm = measures.focal_length_mm
    source_deg = math.degrees(2.0 * math.atan(0.5 * values[SOURCE_MM] / focal_mm))
    blur_deg = math.degrees(max(measures.rms_spot_um) * 1e-3 / focal_mm)
    facts = [
        Fact(
            "Beam diameter",
            f"{2.0 * focal_mm * values[NA]:.1f} mm",
            f"f = {focal_mm:.1f} mm at the middle colour",
        ),
        Fact("Source to first lens", f"{measures.room_behind_mm:.1f} mm", "to its glass"),
        Fact("Length", f"{measures.length_mm:.0f} mm", "source to last glass"),
    ]
    if values[SOURCE_MM]:
        facts.append(
            Fact(
                "Spread by the source", f"{source_deg:.2g}\u00b0", "the full angle, from its width"
            )
        )
    facts.append(
        Fact("Spread by the lenses", f"{blur_deg:.2g}\u00b0", "RMS angle, worst place and colour")
    )
    facts.append(light_lost(design, wavelengths_of(values)))
    return facts


# ----------------------------------------------------------------------------- the search


def find(
    values: Values, catalog: Any = None, progress: Any = None, stop: Any = None, better: Any = None
) -> TubeLensResult:
    """The designs, still as lenses that focus; of a wide source in the order of ``parallel_share``."""
    result = find_tube_lenses(request_of(values), catalog, progress, stop, better)
    return _by_share(result, values[SOURCE_MM]) if is_wide(values) else result


def run(values: Values, news: News, stop: Stop) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``).

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    reporter = reporter_of(values)
    request = reporter.request
    steps = Steps(TIMES, shares_of(request), news, {FEW: "Try every single lens and pair"})
    asked = collimator_form().asked(values)
    try:
        result = find(values, None, steps, stop, lambda design: steps.show_best(reporter, design))
    except ValueError as reason:  # it makes sense, but there is no lens to try
        why, advice = _why_nothing(request)
        return reporter.nothing(asked, why, advice, None, engine_words=[str(reason)])
    if not result.designs:
        why, advice = _why_nothing(request)
        return reporter.nothing(asked, why, advice, result, THREES_WORDS, result.covered)
    beside = [Beside(result.single_achromat, SINGLE_KEY, SIMPLE, "Best single achromat")]
    return reporter.report(asked, result, beside, THREES_WORDS)


def _why_nothing(request: TubeLensRequest) -> tuple[str, list[Advice]]:
    """Why there is no design, and which rows of the form to change."""
    why = (
        f"No lenses of {' or '.join(request.suppliers)} make a beam {request.beam_diameter_mm:g} mm "
        f"wide of this light (f = {request.focal_length_mm:.3g} mm) with "
        f"{request.least_room_behind_mm:g} mm or more at the source and "
        f"{request.longest_mm:g} mm or less in all, and let these colours through."
    )
    advice = [
        ("longest", "Allow a longer design."),
        (BEAM, "Ask for another beam diameter, or one that may be further off."),
        (ROOM, "Ask for less room at the source."),
    ]
    if request.most_lenses < 3:
        advice.append(("lenses", "Allow more lenses."))
    if request.field_deg > 5.0:
        advice.append((SOURCE, "Ask for a smaller source."))
    if not request.any_coating:
        advice.append(("coating", "Allow any coating: each lens may then lose more light."))
        if len(request.wavelengths_nm) > 1:
            advice.append((COLOURS, "Ask for a shorter range of wavelengths."))
    return why, advice
