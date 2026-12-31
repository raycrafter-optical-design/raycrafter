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
Their builds are judged by the same share (``wide_source_builds``), and order the list.

See ``search_adapter`` for what an adapter is. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import fields, replace
from typing import Any

import numpy as np

from raycrafter.core.adjustments import beside_as_built
from raycrafter.core.build_limits import FROM_SOURCE
from raycrafter.core.collimator_request import CollimatorRequest
from raycrafter.core.lens_counts import (
    LENS_COUNTS,
    CountRule,
    LensCountQuality,
    lens_count_advice,
    quality_by_lens_count,
)
from raycrafter.core.light_guide import DIAMETER_RANGE_MM
from raycrafter.core.search_adapter import News, Stop, air_lengths, preferred_of, suppliers_of
from raycrafter.core.search_form import SearchForm, Values, wavelengths_of
from raycrafter.core.search_forms import COLOURS, FOCAL_WITHIN
from raycrafter.core.search_limits import BETWEEN, SearchLimits
from raycrafter.core.search_report import (
    SIMPLE,
    Curve,
    Fact,
    Measure,
    ReportedDesign,
    SearchResult,
    drawing_of,
)
from raycrafter.core.searched_design import Stopped, median_error
from raycrafter.core.source_forms import (
    BEAM,
    LONGEST_SHARE,
    MOST_NA,
    NA,
    ROOM,
    ROOM_SHARE,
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
from raycrafter.core.tube_lens_request import (
    MOST_DESIGNS,
    TubeLensRequest,
    as_list,
    checked,
    checked_wavelengths,
)
from raycrafter.core.tube_lens_result import TIE_WORDS, FoundDesign, TubeLensResult
from raycrafter.core.tube_lens_search import find_tube_lenses, shares_of
from raycrafter.core.turned_design import adjustments_turned, collimating, to_judge
from raycrafter.core.wide_source_builds import EVEN_DISC, SpreadBuilds, spread_builds

TIMES = {READ: 5.0, FEW: 6.0, THREES: 150.0, CHECK: 25.0, BUILD: 45.0, ADJUST: 50.0}
LISTED = 10
SAME_SHARE = 0.005  # designs whose shares differ by less are as good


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
        fixed_na=True,
        **request_limits(values, FROM_SOURCE),
    )


# ------------------------------------------------------------------------- a wide source


RANKED = (
    "Ranked by how much of the spread of the beam is that of the source itself, from its width. "
    "The Strehl ratios are for a single point of it, and say little here."
)


def parallel_share(design: FoundDesign, source_mm: float) -> float:
    """How much of the spread of the light is the source's own (0 to 1): the RMS radius of the
    source over that with the lenses' blur in it added, where that is worst."""
    source_um = 1000.0 * EVEN_DISC * source_mm
    return source_um / math.hypot(source_um, max(design.measures.rms_spot_um))


def _by_share(result: TubeLensResult, source_mm: float) -> TubeLensResult:
    """The result with its designs in the order of ``parallel_share``, and the numbers of lenses
    compared by it."""
    request = result.request
    assert isinstance(request, TubeLensRequest)

    def share(design: FoundDesign) -> float:
        """As built where that is known."""
        built = design.spread_builds
        return parallel_share(design, source_mm) if built is None else built.median

    def is_built(design: FoundDesign) -> bool:
        return design.spread_builds is not None

    def row(
        design: FoundDesign, position: int, searched: bool, compared: int, note: str = ""
    ) -> LensCountQuality:
        return LensCountQuality(
            len(design.parts),
            searched,
            design.name,
            position,
            share(design),
            strehl_on_paper=_perfect_share(design, source_mm),
            as_built=is_built(design),
            strehl_error=_median_error(design),
            length_mm=design.measures.length_mm,
            compared=compared,
            note=note,
        )

    rule = CountRule(
        row=row,
        score=lambda design: (float(is_built(design)), share(design)),
        as_good=SAME_SHARE,
        worth=0.02,
        differ=SAME_SHARE,
        needed=math.inf,
        good=math.inf,
        figure=_percent,
        reach=(
            "keeps the beam parallel to about {} of what the source allows",
            "keep the beam parallel to about {} of what the source allows",
        ),
        how=("", ""),
    )
    judged = sorted(result.designs, key=lambda each: (is_built(each), share(each)), reverse=True)
    # The best with each number of lenses is always listed, in the place of the last of the others
    first = {each.lens_count: each for each in reversed(judged)}
    kept = {id(each) for each in first.values()}
    others = [each for each in judged if id(each) not in kept][: max(LISTED - len(kept), 0)]
    kept |= {id(each) for each in others}
    listed = [each for each in judged if id(each) in kept]
    rank = 0
    for number, design in enumerate(listed, start=1):
        if (
            number == 1
            or is_built(design) != is_built(listed[rank - 1])
            or share(listed[rank - 1]) - share(design) > SAME_SHARE
        ):
            rank = number
        design.rank = rank
    searched = range(request.fewest_lenses, request.most_lenses + 1)
    achromat = result.single_achromat
    beside = [(achromat, "the best single achromat")] if achromat is not None else []
    rows = quality_by_lens_count(
        judged, beside, list(searched), listed=listed, ended=result.stopped, rule=rule
    )
    advice = lens_count_advice(rows, rule, max(LENS_COUNTS)) if judged else ""
    covered = [line for line in result.covered if TIE_WORDS not in line and line != RANKED]
    covered.append(RANKED)
    return replace(
        result, designs=listed, by_lens_count=rows, lens_count_advice=advice, covered=covered
    )


def _perfect_share(design: FoundDesign, source_mm: float) -> float:
    """With every part in its place: focused as its builds are, where it has been built."""
    built = design.spread_builds
    return parallel_share(design, source_mm) if built is None else built.designed


def _median_error(design: FoundDesign) -> float:
    """How far the median of so few builds is likely to be from that of very many."""
    built = design.spread_builds
    return 0.0 if built is None else median_error(np.asarray(built.each))


def _built(
    result: TubeLensResult,
    source_mm: float,
    progress: Any,
    stop: Any,
) -> TubeLensResult:
    """The result with the builds of its designs, and in their order (``_by_share``, which was
    called first: only the listed are built)."""
    request = result.request
    assert isinstance(request, TubeLensRequest)
    achromat = result.single_achromat
    jobs = [*result.designs, *([] if achromat is None else [achromat])]
    shares = shares_of(replace(request, as_built=True, adjustments=False))
    stopped = result.stopped
    for number, design in enumerate(jobs):
        if stopped or design.state is None:
            break

        def tell(fraction: float, text: str, number: int = number, name: str = design.name) -> None:
            if progress is not None:
                done = shares.search + shares.check + shares.build * (number + fraction) / len(jobs)
                progress(done, f"As built, design {number + 1} of {len(jobs)} ({name}): {text}")

        try:
            design.spread_builds = builds_of(design, request, source_mm, tell, stop)
        except Stopped:
            stopped = True
        except ValueError as reason:
            design.notes.append(f"Not judged as built: {reason}")
    ordered = _by_share(replace(result, stopped=stopped), source_mm)
    # The numbers of designs compared are those of the whole search, not of the ones built
    compared = {row.lenses: row.compared for row in result.by_lens_count}
    rows = [
        replace(row, compared=compared.get(row.lenses, row.compared))
        for row in ordered.by_lens_count
    ]
    covered = list(ordered.covered)
    if stopped and not result.stopped:
        covered.append(
            "STOPPED while the builds were simulated: designs without them are ranked behind the "
            "others, by the design on paper."
        )
    return replace(ordered, by_lens_count=rows, covered=covered)


def builds_of(
    design: FoundDesign,
    request: TubeLensRequest,
    source_mm: float,
    progress: Any = None,
    stop: Any = None,
) -> SpreadBuilds:
    """The builds of one design for a wide source; ``request`` is that for the lens that focuses.

    Raises
    ------
    searched_design.Stopped, ValueError
        As ``wide_source_builds.spread_builds``.
    """
    assert design.state is not None
    judged = request.build_limits.put_on(to_judge(design.state, request))
    return spread_builds(
        judged,
        [float(each) for each in request.wavelengths_nm],
        source_mm,
        design.measures.focal_length_mm,
        request.as_built_builds,
        progress,
        stop,
    )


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
            only_place="",  # a point has no middle
            gap_set_too=True,
        )
        # A frozen dataclass
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "wide", is_wide(values))

    values: Values
    wide: bool

    def is_built(self, design: FoundDesign) -> bool:
        """A wide source's builds are not Strehl ratios (``FoundDesign.spread_builds``)."""
        return design.spread_builds is not None if self.wide else super().is_built(design)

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
        figures = [each for design in designs for each in (design.value, design.low)]
        lowest = min((each for each in figures if each is not None), default=90.0)
        built = built or any(design.builds for design in designs)
        return Measure(
            name="Parallel light",
            explanation=(
                "100 %: as parallel as the width of this source allows. Less: the lenses' blur "
                "spreads it further."
                + (
                    " In practice: the middle one of many builds with the usual errors, the distance "
                    "to the source set in each."
                    if built
                    else ""
                )
            ),
            in_practice=built,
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
        about = turned(design)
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
        as_built = design.spread_builds
        if as_built is None:
            if built:  # its figure on paper is no figure in practice
                perfect = (("perfect", share),)
                return replace(shown, value=None, low=None, high=None, places=perfect)
            return replace(shown, value=share, low=None, high=None, places=())
        return replace(
            shown,
            value=100.0 * as_built.median,
            low=100.0 * as_built.low,
            high=100.0 * as_built.high,
            builds=tuple(round(100.0 * each, 1) for each in as_built.each),
            places=(("perfect", 100.0 * as_built.designed),),
        )

    def curve(self, design: FoundDesign) -> Curve | None:
        """None for a wide source, which is not judged by the Strehl ratio. What lies between its points
        is not worked out: the bench has a source there and no beams at angles."""
        curve = None if self.wide else super().curve(design)
        return None if curve is None else replace(curve, can_be_finer=False)

    def report(
        self,
        asked: str,
        result: TubeLensResult,
        beside: Sequence[Beside],
        threes: str,
        left_out: Sequence[str] = (),
    ) -> SearchResult:
        """As ``Reporter.report``, with the advice on the number of lenses in the turned order."""
        result = replace(result, **_advice_turned(result))
        return super().report(asked, result, beside, threes, left_out)

    def _order_words(self, built: bool, has_ties: bool) -> str:
        if not self.wide:
            return super()._order_words(built, has_ties)
        said = "In order of how little the lenses add to the spread of the beam"
        said += ", in practice." if built else "."
        return f"{said} Equally good: choose by size or lens count." if has_ties else said

    def _lens_count_words(self, advice: str, built: bool) -> str:
        return advice if self.wide else super()._lens_count_words(advice, built)


TURNED = " (turned round)"


def turned_name(name: str) -> str:
    """The name of a design (its parts, front to back) once it is turned round."""
    parts = name.split(" + ") if name else []
    return " + ".join(
        part.removesuffix(TURNED) if part.endswith(TURNED) else part + TURNED
        for part in reversed(parts)
    )


def _advice_turned(result: TubeLensResult) -> dict[str, Any]:
    """What a result says of the numbers of lenses, with the designs' names turned round."""
    advice, rows = result.lens_count_advice, []
    for row in result.by_lens_count:
        name = turned_name(row.name)
        if row.name:
            advice = advice.replace(f": {row.name}.", f": {name}.")
        rows.append(replace(row, name=name))
    return {"by_lens_count": rows, "lens_count_advice": advice}


def turned(design: FoundDesign) -> FoundDesign:
    """What is said of a design, turned round: its parts, gaps and what to adjust are counted from the
    source. Its measures and its bench stay those of the lens that focuses."""
    count, advice = len(design.parts), design.adjustments
    as_built = design.measures.as_built
    if as_built is not None and as_built.adjusted_gap is not None:
        as_built = replace(as_built, adjusted_gap=count - as_built.adjusted_gap)
    space = design.space_and_pulse
    if space is not None:
        space = replace(
            space,
            free_before_mm=space.free_behind_mm,
            free_between_mm=space.free_between_mm[::-1],
            free_behind_mm=space.free_before_mm,
        )
    if advice is not None:
        advice = adjustments_turned(advice, count)
        if as_built is not None:  # says again how the listed figure differs, with the turned gap
            advice = beside_as_built(
                advice, as_built.median_strehl, as_built.low_strehl, as_built.adjusted_gap
            )
    return replace(
        design,
        name=turned_name(design.name),
        parts=[replace(part, reversed=not part.reversed) for part in reversed(design.parts)],
        part_focal_lengths_mm=design.part_focal_lengths_mm[::-1],
        coatings=design.coatings[::-1],
        gaps_mm=design.gaps_mm[::-1],
        space_and_pulse=space,
        adjustments=advice,
        measures=replace(design.measures, as_built=as_built),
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
    if design.spread_builds is not None:
        facts.insert(
            0,
            Fact(
                "Nine builds in ten reach",
                f"{100.0 * design.spread_builds.low:.0f} %",
                "parallel light, the distance to the source set in each",
            ),
        )
    return facts


# ----------------------------------------------------------------------------- the search


def find(
    values: Values,
    catalog: Any = None,
    progress: Any = None,
    stop: Any = None,
    better: Any = None,
) -> TubeLensResult:
    """The designs, still as lenses that focus; of a wide source in the order of ``parallel_share``."""
    request = request_of(values)
    if not is_wide(values):
        return find_tube_lenses(request, catalog, progress, stop, better)
    return _find_wide(request, values[SOURCE_MM], True, catalog, progress, stop, better)


def _find_wide(
    request: TubeLensRequest,
    source_mm: float,
    with_builds: bool,
    catalog: Any,
    progress: Any,
    stop: Any,
    better: Any = None,
) -> TubeLensResult:
    """The search for a wide source: the designs on paper, then the builds of those listed."""
    scale = shares_of(replace(request, as_built=True, adjustments=False))
    searching = None
    if progress is not None:

        def searching(fraction: float, text: str) -> None:
            # The engine knows of no builds: its whole bar is what comes before them
            progress(fraction * (scale.search + scale.check) if with_builds else fraction, text)

    result = find_tube_lenses(request, catalog, searching, stop, better)
    result = _by_share(result, source_mm)
    return _built(result, source_mm, progress, stop) if with_builds else result


def _complete(
    values: Values, changes: dict[str, Any], lengths_mm: tuple[float | None, float | None]
) -> tuple[Values, TubeLensRequest]:
    """The values with the lengths filled in, and the request for a lens that focuses. See
    ``find_turned``."""
    if not 0.0 < values[NA] <= MOST_NA:
        raise ValueError(f"The NA of the source must be above 0 and at most {MOST_NA:g}")
    if not values["beam_mm"] > 0.0 or not values[SOURCE_MM] >= 0.0:
        raise ValueError("The beam must be wider than 0, and the source not less than 0")
    least_mm, most_mm = DIAMETER_RANGE_MM
    if values[SOURCE_MM] and not least_mm <= values[SOURCE_MM] <= most_mm:
        raise ValueError(
            f"The source must be {least_mm:g} to {most_mm:g} mm wide, or 0 for a point"
        )
    focal_mm = focal_length_mm(values)
    longest_mm, room_mm = lengths_mm
    values = {
        **values,
        "longest": LONGEST_SHARE * focal_mm if longest_mm is None else longest_mm,
        "room_mm": ROOM_SHARE * focal_mm if room_mm is None else room_mm,
    }
    request = replace(request_of(values), **changes)
    return values, request


def find_turned(
    values: Values,
    changes: dict[str, Any],
    lengths_mm: tuple[float | None, float | None],
    catalog: Any = None,
    progress: Any = None,
    stop: Any = None,
) -> TubeLensResult:
    """The designs turned round, on benches with the source, for scripts.

    Parameters
    ----------
    values : dict
        Of the form.
    changes : dict
        Fields of the request to set otherwise than the form does.
    lengths_mm : (float or None, float or None)
        The greatest length and the least room at the source; None for the form's own.
    """
    values, request = _complete(values, changes, lengths_mm)
    if is_wide(values):
        with_builds = changes.get("as_built", True)
        result = _find_wide(request, values[SOURCE_MM], with_builds, catalog, progress, stop)
    else:
        result = find_tube_lenses(request, catalog, progress, stop)

    def on_its_bench(design: FoundDesign | None) -> FoundDesign | None:
        if design is None or design.state is None:
            return design
        bench = collimating(design.state, values[SOURCE_MM], values[NA], request.wavelengths_nm)
        design = replace(
            turned(design), state=bench, pupil_distance_mm=design.measures.room_behind_mm
        )
        if is_wide(values):
            share = 100.0 * _perfect_share(design, values[SOURCE_MM])
            said = f"{share:.1f} % of the spread of its beam is that of the source itself"
            if design.spread_builds is not None:
                low = 100.0 * design.spread_builds.low
                said += f" with every part in its place; nine builds in ten reach {low:.1f} %"
            design.notes = [*design.notes, said]
        return design

    return replace(
        result,
        designs=[each for each in map(on_its_bench, result.designs) if each is not None],
        single_achromat=on_its_bench(result.single_achromat),
        # A tube lens bought whole is nothing to compare a collimator with
        bought_lens=None,
        **_advice_turned(result),
    )


def _as_values(
    request: CollimatorRequest,
) -> tuple[Values, dict[str, Any], tuple[float | None, float | None]]:
    """A script's request as ``find_turned`` wants it."""
    wavelengths = checked_wavelengths(request.wavelengths_nm)
    if request.free_space_mm is not None and request.free_space_at != BETWEEN:
        raise ValueError(
            "A space can be kept free between the lenses; at the source ask for room there"
        )
    values = {
        **collimator_form().starting_values(),
        NA: request.numerical_aperture,
        SOURCE_MM: request.source_mm,
        "beam_mm": request.beam_diameter_mm,
        "from_nm": wavelengths[0],
        "to_nm": wavelengths[-1],
        "most_lenses": request.most_lenses,
        "any_coating": request.any_coating,
    }
    changes = {
        "wavelengths_nm": wavelengths,
        "focal_tolerance_percent": request.beam_tolerance_percent,
        "fewest_lenses": request.fewest_lenses,
        "suppliers": tuple(as_list(request.suppliers)),
        "preferred_supplier": request.preferred_supplier,
        "leave_out": tuple(as_list(request.leave_out)),
        **{each.name: getattr(request, each.name) for each in fields(SearchLimits)},
    }
    if not request.as_built:
        changes["as_built"] = False
    if not request.adjustments:
        changes["adjustments"] = False
    return values, changes, (request.longest_mm, request.least_room_at_source_mm)


def check_collimator(request: CollimatorRequest) -> None:
    """Raise ValueError, with the reason, if the request makes no sense."""
    checked(_complete(*_as_values(request))[1])


def find_collimators(
    request: CollimatorRequest, catalog: Any = None, progress: Any = None, stop: Any = None
) -> TubeLensResult:
    """The search for scripts and agents: each design as it stands on the bench, with the source. Its
    ``pupil_distance_mm`` is the distance from the source to its first lens. See
    ``tube_lens_search.find_tube_lenses`` for the rest."""
    result = find_turned(*_as_values(request), catalog, progress, stop)
    return replace(result, request=request)


def run(values: Values, news: News, stop: Stop) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``).

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    reporter = reporter_of(values)
    request = reporter.request
    shares = shares_of(replace(request, as_built=True) if reporter.wide else request)
    steps = Steps(TIMES, shares, news, {FEW: "Trying every single lens and pair"})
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
