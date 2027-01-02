"""What the adapters of the tube lens, scan lens and beam expander searches share (#593): these
judge designs by the Strehl ratio that tolerancing suggests in practice
(``tube_lens_result.FoundDesign``).

``request_limits`` turns the form's rows of limits into the request's; ``Steps`` an engine's
progress into the window's stages; ``Reporter`` a design and a whole result into the window's
report: the scale, the facts, what to make adjustable, the best with each number of lenses, and
why there is nothing. What only one search has to say it is given. See ``search_adapter`` for
what an adapter is. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from raycrafter.core.adjustments import (
    CENTRING,
    GAP,
    ORDINALS,
    AdjustmentAdvice,
    travel_words,
)
from raycrafter.core.black_box_notes import past_vendor_field
from raycrafter.core.build_limits import SET_TO_MM, limits_of
from raycrafter.core.collection_results import CollectionSearchResult, LensCountLight
from raycrafter.core.lens_counts import LensCountQuality
from raycrafter.core.lens_search import Coverage
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.report_in_use import FOCUS_EACH, use_facts, use_warning
from raycrafter.core.scanner_figures import ScannerFigures, setting_steps
from raycrafter.core.search_adapter import (
    News,
    Teller,
    air_lengths,
    in_plain_units,
    part_of,
    tie_groups,
)
from raycrafter.core.search_curve import image_places_mm
from raycrafter.core.search_finish import StepShares
from raycrafter.core.search_form import SearchForm, Values
from raycrafter.core.search_forms import FREE_SPACE, PULSE
from raycrafter.core.search_limits import BEFORE, BEHIND, BETWEEN, SearchLimits
from raycrafter.core.search_report import (
    ANGLE_UNIT,
    FOUND,
    Adjustment,
    Curve,
    CurvePoint,
    Fact,
    LensCount,
    Measure,
    ReportedDesign,
    SearchReport,
    SearchResult,
    UseFigures,
    drawing_of,
    length_words,
)
from raycrafter.core.searched_design import (
    GOOD_STREHL,
    REPORTED_FIELDS,
    AsBuilt,
    median_error,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_set import ToleranceSet
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult

WORDS = ((0.9, "very sharp"), (0.8, "sharp"), (0.5, "soft"), (0.0, "blurred"))
WORDS_WITHOUT_IMAGE = ((0.9, "nearly perfect"), (0.8, "good"), (0.5, "fair"), (0.0, "poor"))
FIELD_NAMES: tuple[str, ...] = ("middle", "half way", "edge")  # of ``REPORTED_FIELDS``
USUAL_LOWEST = 0.7  # of the scale, unless a design is below it
MOST_ADVICE = 4  # what is said to help a request that nothing can meet
IN_THE_WAY = "IN THE WAY: "  # in the engines' sentences on the two limits

# The stages, in order
READ, FEW, THREES, CHECK, BUILD, ADJUST = "read", "few", "threes", "check", "build", "adjust"
FOURS, FIVES = "fours", "fives"
LARGER = {"Three lenses": (3, THREES), "Four lenses": (4, FOURS), "Five lenses": (5, FIVES)}
STAGE_NAMES = {
    READ: "Reading the lenses",
    FEW: "Trying every pair",
    THREES: "Trying groups of three",
    FOURS: "Adding a fourth lens",
    FIVES: "Adding a fifth lens",
    CHECK: "Checking the best in full",
    BUILD: "Tolerancing the best designs",
    ADJUST: "Looking for compensators",
}
# What the engines are doing with groups of three, and how the window says it
DOING_THREES = (
    ("moving", "setting the gaps of the best"),
    ("exchanging", "changing one lens at a time in the best"),
    ("tracing", "the best, with real rays"),
    ("adding", "in every place of the best with fewer"),
    ("diverging lens first", "beginning with a diverging lens"),
    ("equal achromats", "ending with two equal achromats"),
    ("", "every group, quickly"),
)
Advice = tuple[str, str]  # the key of a row of the form, and what to do there


# --------------------------------------------------------------- what the form asks for


def request_limits(values: Values, source_name: str = "") -> dict[str, Any]:
    """The two limits of the form, as the fields of a request (``SearchLimits``), and how far the parts may
    be off in its simulated builds. ``source_name``: what the light comes from (``build_limits``); empty for
    a search that makes no builds."""
    limits: dict[str, Any] = {}
    if source_name:
        limits["build_limits"] = limits_of(values, source_name)
    if values[FREE_SPACE]:
        limits["free_space_mm"] = values["free_mm"]
        limits["free_space_at"] = values.get("free_where", BETWEEN)
    if values[PULSE]:
        limits["pulse_fs"] = values["pulse_fs"]
        limits["longest_pulse_fs"] = values["stretched_fs"]
    return limits


def with_engine_check(
    form: SearchForm, check: Callable[[Values], Any], first_row: str
) -> SearchForm:
    """The form, whose ``problem`` also says what the search itself would refuse.

    Parameters
    ----------
    form : SearchForm
    check : callable
        Makes the values the search's request; raises ValueError with the reason if they make no
        sense together.
    first_row : str
        The row to point at if it is none of the limits' doing.
    """

    def problem(values: Values) -> tuple[str, str]:
        row, why = form.problem(values)
        if row:
            return row, why
        try:
            check(values)
        except ValueError as refused:
            for limit in (FREE_SPACE, PULSE):
                try:
                    if values.get(limit):  # not every form has both
                        check({**values, limit: False})
                        return limit, str(refused)
                except ValueError:
                    pass  # it is refused without this limit too
            return first_row, str(refused)
        return "", ""

    return replace(form, problem=problem)


# ------------------------------------------------------------------------ the progress


class Steps:
    """Turns an engine's progress, a share of its own bar and a sentence, into the window's.

    Parameters
    ----------
    times : mapping of str to float
        About how long each stage takes, one against another.
    shares : StepShares
        The engine's own bar.
    news : callable
        Where the progress goes.
    names : mapping of str to str, optional
        Stages that this search calls something else.
    """

    def __init__(
        self,
        times: Mapping[str, float],
        shares: StepShares,
        news: News,
        names: Mapping[str, str] | None = None,
    ) -> None:
        self.shares = shares
        absent = {
            **{key: count not in shares.by_count for count, key in LARGER.values()},
            BUILD: not shares.build,
            ADJUST: not shares.adjust,
        }
        self.keys = [key for key in STAGE_NAMES if not absent.get(key, False)]
        called = {**STAGE_NAMES, **(names or {})}
        self.teller = Teller(
            tuple(called[key] for key in self.keys), tuple(times[key] for key in self.keys), news
        )

    def __call__(self, fraction: float, text: str) -> None:
        """What the engine calls."""
        shares = self.shares
        few = sum(share for count, share in shares.by_count.items() if count < 3)
        checked = shares.search + shares.check
        if text.startswith("Reading"):
            self._tell(READ, 0.0, text.partition(": ")[2])
        elif text.startswith(("One lens", "Two lenses")):
            self._tell(FEW, fraction / few if few else 1.0)
        elif text.startswith(tuple(LARGER)):
            doing = next(words for start, words in DOING_THREES if start in text)
            count, stage = LARGER[text.partition(":")[0]]
            before = sum(share for fewer, share in shares.by_count.items() if fewer < count)
            if count in shares.by_count:  # else it is only what larger ones are grown from
                self._tell(stage, (fraction - before) / shares.by_count[count], doing)
        elif text.startswith("Checking"):
            doing = text.removeprefix("Checking ").removesuffix(" with RayCrafter's analyses")
            within = (fraction - shares.search) / shares.check
            self._tell(CHECK, within, doing if " of " in doing else "")
        elif text.startswith("As built"):
            within = (fraction - checked) / shares.build
            self._tell(BUILD, within, which_design(text.removeprefix("As built, ")))
        elif text.startswith("What to adjust"):
            within = (fraction - checked - shares.build) / shares.adjust
            self._tell(ADJUST, within, which_design(text.removeprefix("What to adjust, ")))

    def _tell(self, key: str, within: float, doing: str = "") -> None:
        stage = self.keys.index(key)
        self.teller.tell(stage, within, doing, can_finish=stage > self.keys.index(FEW))

    def show_best(self, reporter: Reporter, design: FoundDesign) -> None:
        """The engine has a new best design."""
        built = design.measures.as_built is not None
        self.teller.best = reporter.design(design, "best", FOUND, 1, built)
        self.teller.measure = reporter.measure([self.teller.best], built)


def which_design(text: str) -> str:
    """ "design 2 of 9 (LA1 + LB2)" of an engine's "design 2 of 9 (LA1 + LB2): tracing"."""
    doing = text.rsplit("): ", 1)[0]
    return doing + ")" * (doing.count("(") - doing.count(")"))


# -------------------------------------------------------------------------- the report


@dataclass(frozen=True)
class Beside:
    """A design to compare with: its key, its kind and what it is called."""

    design: FoundDesign | None
    key: str
    kind: str
    title: str


@dataclass(frozen=True)
class Reporter:
    """Says of a search's designs what the window shows.

    Attributes
    ----------
    request : SearchLimits
        Every value filled in; also with ``wavelengths_nm`` and ``as_built_builds``.
    facts : callable
        What this search has to say of a design: the facts, the most important first.
    judged_at : str
        Where the worst Strehl ratio is taken, e.g. "at the worst place of the image".
    has_image : bool
        False if the light leaves parallel.
    shown_as : callable, optional
        The bench to draw a design from, if not its own.
    set_parallel : str
        What is set to make the light parallel, where a design has an image only because an ideal
        lens stands for the objective behind it; empty for all others.
    only_place : str
        What the place is called where a design is measured at one only.
    gap_set_too : bool
        With ``set_parallel``: True if a build may have a gap set beside it (``AsBuilt.adjusted_gap``).
    focus_moves : str
        What is moved to focus an image.
    """

    request: Any
    facts: Callable[[FoundDesign], list[Fact]]
    judged_at: str
    has_image: bool = True
    shown_as: Callable[[FoundDesign], OpticalState] | None = None
    set_parallel: str = ""
    only_place: str = "middle"
    gap_set_too: bool = False
    focus_moves: str = "the camera or image plane"

    def measure(self, designs: Sequence[ReportedDesign], built: bool) -> Measure:
        """The Strehl ratio in practice; the design's own if none was toleranced."""
        figures = [
            figure
            for design in designs
            if design.kind == FOUND
            for figure in (design.value, design.low, *(value for _where, value in design.places))
            if figure is not None
        ]
        lowest = math.floor(10.0 * min(figures, default=1.0)) / 10.0
        design = "The design itself is without errors"
        if self.set_parallel:
            design += (
                f", with one focus for all angles{FOCUS_EACH}"
                if getattr(self.request, "one_at_a_time", False)
                else ", with one focus for all angles and colours"
            )
        elif self.has_image:
            design += ", focused where the image as a whole is sharpest"
            if getattr(self.request, "one_at_a_time", False):
                design += FOCUS_EACH
        practice = (
            f". In practice: the middle one of many builds with the usual errors, {self.judged_at}"
        )
        return Measure(
            name="Strehl ratio",
            explanation=f"1 is perfect. {design}{practice if built else ''}.",
            lowest=max(0.0, min(lowest, USUAL_LOWEST)),
            highest=1.0,
            words=WORDS if self.has_image else WORDS_WITHOUT_IMAGE,
            in_practice=built,
        )

    def design(
        self, design: FoundDesign, key: str, kind: str, group: int, built: bool, title: str = ""
    ) -> ReportedDesign:
        """One design. ``built`` says which Strehl ratio the report compares by."""
        assert design.state is not None
        measures, as_built = design.measures, design.measures.as_built
        gaps: list[float | None] = [*design.gaps_mm]
        gaps.append(measures.room_behind_mm if self.has_image else None)
        value = low = high = None
        if not built:
            value = min(measures.strehl)
        elif as_built is not None:
            value, low, high = as_built.median_strehl, as_built.low_strehl, as_built.high_strehl
        wavelengths = self.request.wavelengths_nm
        advice, focuses = design.adjustments, self.has_image and not self.set_parallel
        set_gap = None  # the one set in each build beside the focus
        if as_built is not None and (focuses or self.gap_set_too):
            set_gap = as_built.adjusted_gap
        shown = design.state if self.shown_as is None else self.shown_as(design)
        reported = ReportedDesign(
            key=key,
            kind=kind,
            parts=tuple(
                part_of(part.part_number, part.reversed, gap)
                for part, gap in zip(design.parts, gaps, strict=True)
            ),
            value=value,
            low=low,
            high=high,
            builds=() if as_built is None else tuple(round(each, 3) for each in as_built.each),
            builds_unset=()
            if as_built is None
            else tuple(round(each, 3) for each in as_built.each_unset),
            scanner=None if as_built is None else as_built.scanner,
            places=self.places(design),
            curve=self.curve(design),
            drawing=drawing_of(
                shown, wavelengths[len(wavelengths) // 2], with_image=self.has_image
            ),
            tie_group=group,
            facts=self._every_fact(design),
            adjustments=(
                *self._scanner_steps(as_built),
                *(() if advice is None else _adjustments(advice, as_built, focuses, set_gap)),
            ),
            adjustments_known=advice is not None,
            advice=()
            if advice is None
            else _advice(advice, as_built, self.focus_moves if focuses else "", set_gap),
            lengths=air_lengths(shown, self.has_image),
            notes=self._notes(design),
            title=title,
            also=design.same_optics,
            doubt=doubt_of(design.state),
            uses=self._uses(as_built),
        )
        if not reported.uses:
            return reported
        return replace(
            reported,
            facts=(*reported.facts, *use_facts(reported)),
            warning=use_warning(reported),
        )

    def _uses(self, as_built: AsBuilt | None) -> tuple[UseFigures, ...]:
        """The builds with some wavelengths in one focus, as the report has them."""
        if as_built is None or not as_built.in_one_focus:
            return ()
        _across, _unit, largest = self._across()
        uses = []
        for each in as_built.in_one_focus:
            low, middle, high = np.percentile(each.each, (10, 50, 90))
            own = dict(each.design)
            strehls = [own[share] for share in REPORTED_FIELDS if share in own]
            uses.append(
                UseFigures(
                    tuple(each.wavelengths_nm),
                    value=round(float(middle), 4),
                    low=round(float(low), 4),
                    high=round(float(high), 4),
                    error=round(median_error(np.array(each.each)), 4),
                    places=self._named(FIELD_NAMES, strehls),
                    builds=tuple(round(value, 3) for value in each.each),
                    points=tuple(
                        CurvePoint(
                            there.at * largest,
                            round(own[there.at], 4),
                            *(
                                round(value, 4)
                                for value in (
                                    there.median_strehl,
                                    there.low_strehl,
                                    there.high_strehl,
                                )
                            ),
                        )
                        for there in each.by_place
                    ),
                )
            )
        return tuple(uses)

    def _every_fact(self, design: FoundDesign) -> tuple[Fact, ...]:
        """The search's own facts; behind the second what was limited, near the end the rest."""
        facts = self.facts(design)
        asked, others = _limit_facts(design, self.request)
        facts[2:2] = asked
        as_built = design.measures.as_built
        if as_built is not None:
            good = f"{100.0 * as_built.share_good:.0f} %"
            words = f"Strehl ratio {GOOD_STREHL:g} or more"
            name = "Builds that are sharp" if self.has_image else "Builds that are good"
            facts.append(Fact(name, good, words))
            if as_built.fine is not None and design.state is not None:
                facts[0:0] = _alignment_facts(as_built, as_built.fine, design.state.tolerances)
            if as_built.scanner is not None:
                facts[0:0] = self._scanner_facts(as_built.scanner)
        return (*facts, *others)

    @property
    def _light_goes_onto(self) -> str:
        """Where a relay brings the light; empty for another search."""
        return getattr(self.request, "arrives_at", "")

    def _scanner_facts(self, scanner: ScannerFigures) -> list[Fact]:
        """The light that arrives, which no Strehl ratio shows, and whether the scanner must be movable."""
        facts = []
        if scanner.knows_light:
            before = f"; {100.0 * scanner.light_unset:.0f} % before the scanner is set"
            facts.append(
                Fact(
                    f"Light into {self._light_goes_onto}".replace("into the next", "onto the next"),
                    f"{100.0 * scanner.light:.0f} %",
                    "at the worst angle, in the middle build"
                    + (before if scanner.is_moved else ""),
                )
            )
        does = "adds" if scanner.is_moved else "would add"
        gain = (
            f"setting it {does} {scanner.gain:.2f} to the Strehl ratio"
            if scanner.needs_centring
            else f"setting it {does} nothing to speak of to the Strehl ratio"
        )
        return [*facts, Fact("Scanner", scanner.label, gain)]

    def _scanner_steps(self, as_built: AsBuilt | None) -> tuple[Adjustment, ...]:
        """How the scanner is set, before anything else is."""
        if as_built is None or as_built.scanner is None:
            return ()
        scanner = as_built.scanner
        steps = setting_steps(scanner, self._light_goes_onto)
        gains = [""] * len(steps)
        if steps and scanner.knows_light:
            gains[-1] = (
                f"The light goes from {100.0 * scanner.light_unset:.0f} to "
                f"{100.0 * scanner.light:.0f} % at the worst angle."
            )
        return tuple(
            Adjustment(what, travel_mm, SET_TO_MM, gain)
            for (what, travel_mm), gain in zip(steps, gains, strict=True)
        )

    def _notes(self, design: FoundDesign) -> tuple[str, ...]:
        notes = [*design.notes, *design.measures.transmission_notes]
        as_built = design.measures.as_built
        if as_built is not None:
            gap = as_built.adjusted_gap
            if self.set_parallel:
                said = f"{self.set_parallel} set anew"
                if self.gap_set_too and gap is not None:
                    said += f", and the {ORDINALS[gap - 1]} gap set for the most parallel light,"
            elif not self.has_image:
                between = "the space between the lenses set anew"
                focused = getattr(getattr(design, "expander", None), "focused_part", "")
                said = f"the focus of the {focused} set anew" if focused else between
            else:
                said = "the focus set anew"
                if gap is not None:
                    said += f", and the {ORDINALS[gap - 1]} gap set for the best image,"
            notes.append(f"The figure in practice is with {said} in each build")
        return tuple(f"{in_plain_units(note).rstrip('.')}." for note in dict.fromkeys(notes))

    def report(
        self,
        asked: str,
        result: TubeLensResult,
        beside: Sequence[Beside],
        threes: str,
        left_out: Sequence[str] = (),
    ) -> SearchResult:
        """A result with designs as the window shows it.

        Parameters
        ----------
        asked : str
            What was asked for, in one line.
        result : TubeLensResult
        beside : sequence of Beside
            What the designs are compared with; those that are None, or are in the list too, are
            left out.
        threes : str
            How groups of three were tried, for ``coverage_words``.
        left_out : sequence of str
            What only this search has to say was left out.
        """
        # With no design there may still be something to compare with, which a caller may show
        judged = result.designs or [each.design for each in beside if each.design is not None]
        built = any(design.measures.as_built is not None for design in judged)
        groups = tie_groups([design.rank for design in result.designs])
        benches: dict[str, OpticalState] = {}
        on_bench: dict[str, list[NamedDesign]] = {}
        found, others = [], []
        for number, (design, group) in enumerate(zip(result.designs, groups, strict=True), 1):
            found.append(self.design(design, f"found {number}", FOUND, group, built))
            assert design.state is not None
            benches[found[-1].key] = self._as_opened(design.state)
            on_bench[found[-1].key] = design.on_bench
        names = {design.name for design in result.designs}
        for each in beside:
            if each.design is not None and each.design.name not in names:
                others.append(self.design(each.design, each.key, each.kind, 0, built, each.title))
                assert each.design.state is not None
                benches[each.key] = self._as_opened(each.design.state)
                on_bench[each.key] = each.design.on_bench
                names.add(each.design.name)
        has_ties = len(set(groups)) < len(groups)
        report = SearchReport(
            asked=asked,
            measure=self.measure(found, built),
            designs=tuple(found),
            beside=tuple(others),
            lens_counts=lens_counts_shown(result.by_lens_count, found, others),
            summary=self._lens_count_words(result.lens_count_advice, built)
            + why_not_the_first(result, found)
            # The figure is named in front of it already
            + f" {result.other_coatings.replace(' as built', '').replace(' on paper', '')}".rstrip(),
            range_words="Eight builds in ten",
            order_words=self._order_words(built, has_ties),
            searched=self.searched(result, built, threes),
            left_out=(*_catalogue_left_out(result), *map(in_plain_units, left_out)),
            stopped=result.stopped,
        )
        return SearchResult(report, benches, {key: each for key, each in on_bench.items() if each})

    def _as_opened(self, state: OpticalState) -> OpticalState:
        """The design with the middle colour's beam selected, straight on: the bench then says the
        same focal length and stretching of pulses as the window."""
        return replace(state, selected_field_index=len(self.request.wavelengths_nm) // 2)

    def places(self, design: FoundDesign) -> tuple[tuple[str, float], ...]:
        """The Strehl ratio of the design itself: in the middle of the image and at its edge, or
        at the shortest and the longest wavelength; between these too where it is worst there."""
        measures = design.measures
        names, values = FIELD_NAMES, measures.strehl
        if not self.has_image:
            expander = design.expander  # type: ignore[attr-defined]
            names = tuple(f"at {each:g} nm" for each in expander.wavelengths_nm)
            values = expander.strehl
        return self._named(names, values)

    def _named(
        self, names: Sequence[str], values: Sequence[float]
    ) -> tuple[tuple[str, float], ...]:
        named = list(zip(names, values, strict=False))
        if len(named) == 1:
            return ((self.only_place if self.has_image else "", named[0][1]),)
        lowest = min(named[1:-1], key=lambda each: each[1], default=None)
        ends = (named[0], named[-1])
        if lowest is not None and lowest[1] < min(ends[0][1], ends[1][1]) - 0.005:
            return (ends[0], lowest, ends[1])
        return ends

    def curve(self, design: FoundDesign) -> Curve | None:
        """The Strehl ratio against the angle, or against the wavelength of light that leaves
        parallel; None if there is only one."""
        as_built = design.measures.as_built
        built = [] if as_built is None else as_built.by_place
        if self.has_image:
            across, unit, largest = self._across()
            words = "sharp above this"
            shares = REPORTED_FIELDS[: len(design.measures.strehl)]
            known = [(each, each * largest) for each in shares]
            strehls = design.measures.strehl
        else:
            across, unit, words = "Wavelength", " nm", "good above this"
            expander = design.expander  # type: ignore[attr-defined]
            known = [(each, each) for each in expander.wavelengths_nm]
            strehls = expander.strehl
        if len(known) < 2:
            return None
        places: list[float | None] = [None] * len(known)
        against_angle = unit == ANGLE_UNIT
        if against_angle and not self.set_parallel and design.state is not None:
            places = image_places_mm(design.state, [at for _key, at in known])
        points = []
        for (key, at), strehl, place in zip(known, strehls, places, strict=True):
            there = next((each for each in built if math.isclose(each.at, key)), None)
            practice, low, high = (
                (None, None, None)
                if there is None
                else (there.median_strehl, there.low_strehl, there.high_strehl)
            )
            points.append(CurvePoint(at, strehl, practice, low, high, place))
        in_an_image = not self.set_parallel
        # A finer one is worked out with one focus for all wavelengths
        finer = against_angle and not design.measures.strehl_in_one_focus
        return Curve(across, unit, tuple(points), GOOD_STREHL, words, finer, in_an_image)

    def _across(self) -> tuple[str, str, float]:
        """What changes from the middle of an image to its edge: its name, its unit, and how much."""
        return "Angle", ANGLE_UNIT, self.request.field_deg

    def _order_words(self, built: bool, has_ties: bool) -> str:
        """What the list is ordered by, in one line."""
        by = "the Strehl ratio in practice" if built else "the Strehl ratio of the design"
        said = f"In order of {by}, {self.judged_at}."
        if has_ties:
            said += " Equally good: too close to tell apart, so choose by size or lens count."
        return said

    def _lens_count_words(self, advice: str, built: bool) -> str:
        """The engine's advice on the number of lenses, in the words of the window."""
        if not advice:
            return ""
        for words, plain in (
            (" as built", " in practice"),
            (" on paper", " with perfect alignment"),
        ):
            advice = advice.replace(words, plain)
        return advice

    def searched(self, result: TubeLensResult, built: bool, threes: str) -> tuple[str, ...]:
        """What was looked at, in short sentences."""
        lines = [coverage_words(each, threes) for each in result.coverage]
        lines.append("The best were checked with RayCrafter's own analyses.")
        if built:
            lines.append(
                f"Tolerancing: up to {self.request.as_built_builds} builds of each, with errors of up to: "
                f"{self.request.build_limits.words}; and the makers' own tolerances."
            )
        return tuple(lines)

    def nothing(
        self,
        asked: str,
        why: str,
        advice: Sequence[Advice],
        result: TubeLensResult | None,
        threes: str = "",
        engine_words: Sequence[str] = (),
    ) -> SearchResult:
        """The report when there is no design: why, and which values would help.

        Parameters
        ----------
        asked : str
        why : str
            The reason, unless the user ended the search or a limit is it.
        advice : sequence of (str, str)
            The most useful first.
        result : TubeLensResult or None
            None if there was no lens to try.
        threes : str
            As for ``report``.
        engine_words : sequence of str
            The engine's own sentences, that say so if a limit is in the way.
        """
        report = SearchReport(asked, self.measure([], False), ())
        if result is not None:
            searched = tuple(coverage_words(each, threes) for each in result.coverage)
            report = replace(report, searched=searched, stopped=result.stopped)
            if result.stopped:
                why = "You ended the search before it had found a design."
                return SearchResult(replace(report, why_nothing=why), {})
        limits = [
            sentence.split(IN_THE_WAY, 1)[1] for sentence in engine_words if IN_THE_WAY in sentence
        ]
        if limits:
            why = " ".join(first_sentence(each) for each in limits)
            advice = _limit_advice(self.request)
        report = replace(report, why_nothing=why, try_instead=tuple(advice[:MOST_ADVICE]))
        return SearchResult(report, {})


def first_sentence(text: str) -> str:
    """The first sentence of an engine's, as one begins."""
    first = in_plain_units(text.split(". ")[0]).rstrip(".")
    return f"{first[0].upper()}{first[1:]}."


def _limit_advice(request: SearchLimits) -> list[Advice]:
    advice = []
    if request.free_space_mm is not None:
        advice.append((FREE_SPACE, "Keep a shorter space free, or one in another place."))
        advice.append(("longest", "Allow a longer design."))
    if request.gdd_limit_fs2 is not None:
        advice.append((PULSE, "Allow the pulses to be stretched more."))
        advice.append(("lenses", "Take fewer lenses: less glass."))
    return advice


# ----------------------------------------------------------------------- facts


def light_lost(design: FoundDesign, wavelengths_nm: Sequence[float] = ()) -> Fact:
    """What glass and coatings take at the worst colour, and which that is, where there are several:
    the bench shows it at one wavelength."""
    passed = design.measures.transmission
    known = [share for share in passed if share is not None]
    lost = "not known" if len(known) < len(passed) else f"{100.0 * (1.0 - min(known)):.0f} %"
    if len(known) == len(passed) == len(wavelengths_nm) > 1:
        lost += f" at {wavelengths_nm[known.index(min(known))]:g} nm"
    return Fact("Light lost", lost, "in glass and coatings, at the worst colour")


def field_places(design: FoundDesign) -> str:
    """Where in the image the lists of ``DesignMeasures`` are."""
    return "middle, half way, edge" if len(design.measures.strehl) > 1 else "middle"


def spot_facts(design: FoundDesign, has_colours: bool) -> list[Fact]:
    """The spots in the image; ``has_colours`` if several are used at the same time."""
    measures, places = design.measures, field_places(design)
    spots = ", ".join(f"{each:.1f}" for each in measures.rms_spot_um)
    name = "Spot radius to the edge" if len(measures.rms_spot_um) > 1 else "Spot radius"
    facts = [
        Fact(name, f"{spots} \u00b5m", f"{places}; RMS, worst colour"),
        Fact(
            "Airy radius",
            f"{measures.airy_radius_um:.1f} \u00b5m",
            "how far light itself spreads: rays closer together than this gain nothing",
        ),
    ]
    if has_colours and len(measures.strehl) > 1:
        apart = f"{measures.lateral_colour_um:.1f} \u00b5m"
        facts.append(Fact("Colours apart at the edge", apart, "in the image"))
    return facts


def _limit_facts(design: FoundDesign, request: SearchLimits) -> tuple[list[Fact], list[Fact]]:
    """The free space and the pulse: those that were limited, and what is good to know anyway."""
    measured = design.space_and_pulse
    if measured is None:
        return [], []
    asked, others = [], []
    if request.free_space_mm is not None:
        between = max(measured.free_between_mm, default=0.0)
        free_mm, where = {
            BEFORE: (measured.free_before_mm, "before the first lens"),
            BEHIND: (measured.free_behind_mm, "behind the last lens"),
        }.get(request.free_space_at, (between, "between two lenses"))
        asked.append(Fact("Free space", f"{free_mm:.0f} mm", f"{where}, from glass to glass"))
    known = measured.gdd_fs2 is not None
    glass = f"{measured.gdd_fs2:,.0f} fs\u00b2" if known else "not known"
    if measured.pulse_fs is not None and measured.pulse_behind_fs is not None:
        behind = f"{measured.pulse_behind_fs:.0f} fs"
        nm = measured.gdd_wavelength_nm
        from_words = f"from {measured.pulse_fs:g} fs, by a GDD of {glass} at {nm:g} nm"
        asked.append(Fact("Pulses behind", behind, from_words))
    else:
        glass += f" at {measured.gdd_wavelength_nm:g} nm" if known else ""
        others.append(Fact("Stretches pulses by", glass, "GDD of the glass"))
    return asked, others


def _adjustments(
    advice: AdjustmentAdvice, as_built: AsBuilt | None, has_image: bool, set_gap: int | None
) -> tuple[Adjustment, ...]:
    """What is worth making adjustable beside the focus, and what each wins.

    The figure of the list and these differ where the builds of the list had a gap set too
    (``set_gap``): it is said which."""
    has_it = [each.kind == GAP and each.number == set_gap for each in advice.needed]
    made = []
    for number, each in enumerate(advice.needed):
        before = "With only the focus set" if has_image else "With only the light set parallel"
        if number:
            before = "With the one before"
        gain = (
            f"{before}, {each.strehl_before:.2f} in practice; with this too, {each.strehl_with:.2f}"
        )
        gain += "." if each.is_sure else ", though that is not sure."
        if as_built is not None:
            figure = f"The {as_built.median_strehl:.2f} above"
            if has_it[number]:
                gain += f" {figure} has it set already."
            elif number == 0 and set_gap is not None and not any(has_it):
                gain += f" {figure} has the {ORDINALS[set_gap - 1]} gap set instead."
        made.append(
            Adjustment(
                what=each.what[0].upper() + each.what[1:] + _both_ways(each.kind),
                travel_mm=each.travel_mm,
                precision_mm=each.precision_mm,
                gain=gain,
            )
        )
    return tuple(made)


def _alignment_facts(coarse: AsBuilt, fine: AsBuilt, tolerances: ToleranceSet) -> list[Fact]:
    """Of a design with mirrors (#642): what it is worth after each alignment of their angles."""
    return [
        Fact(
            f"After {name} (\u00b1{60.0 * angle_deg:.3g}\u2032)",
            f"{built.median_strehl:.2f}",
            f"Strehl ratio in practice; 9 builds in 10 reach {built.low_strehl:.2f}. {note}",
        )
        for name, angle_deg, built, note in (
            (
                "coarse alignment only",
                tolerances.mirror_coarse_tilt_deg,
                coarse,
                "The design is listed by this",
            ),
            (
                "fine alignment",
                tolerances.mirror_fine_tilt_deg,
                fine,
                "Finer may be possible, depending on skill and equipment (e.g. a wavefront sensor)",
            ),
        )
    ]


def _both_ways(kind: str) -> str:
    return ", sideways and up and down" if kind == CENTRING else ""


def _advice(
    advice: AdjustmentAdvice, as_built: AsBuilt | None, focus_moves: str, set_gap: int | None
) -> tuple[str, ...]:
    """The focus, which is always set by moving ``focus_moves`` (empty: the light is set parallel), and
    what can be fixed."""
    if focus_moves:
        said = [f"The focus is always set, by moving {focus_moves}"]
    else:
        said = [
            f"The light is always set parallel, by {advice.focus_what.split(',')[0].split(' (')[0]}"
        ]
    said[0] += (
        f": \u00b1{travel_words(advice.focus_travel_mm)}, to within "
        f"{length_words(advice.focus_precision_mm)}."
    )
    if advice.fixed_gaps:
        *others, last = [f"the {ORDINALS[gap - 1]}" for gap in advice.fixed_gaps]
        named = f"{', '.join(others)} and {last}" if others else last
        some = len(advice.fixed_gaps) > 1
        said.append(
            f"{named[0].upper()}{named[1:]} gap{'s' if some else ''} can be "
            f"{'plain spacers' if some else 'a plain spacer'}."
        )
    if as_built is not None and set_gap is not None and not advice.needed:
        only = "With only the focus set" if focus_moves else "With only the light set parallel"
        said.append(
            f"The {as_built.median_strehl:.2f} above is with the {ORDINALS[set_gap - 1]} gap set too. "
            f"{only}, {advice.strehl_focus_only:.2f} in practice."
        )
    if advice.builds == advice.checked_builds:
        said.append(f"This is known only roughly, from {advice.builds} builds.")
    return tuple(said)


# ------------------------------------------------------------- the numbers of lenses


def lens_counts_shown(
    rows: Sequence[LensCountQuality | LensCountLight],
    found: list[ReportedDesign],
    beside: list[ReportedDesign],
) -> tuple[LensCount, ...]:
    """The best design with each number of lenses that was searched, or that is known anyway."""
    counts = []
    for row in rows:
        design = None
        if row.position:
            design = found[row.position - 1]
        elif row.name:
            design = next((each for each in beside if each.name == row.name), None)
        if design is not None or row.searched:
            words = row.note or ("" if design is not None else "not in the list")
            counts.append(LensCount(row.lenses, design.key if design else "", words))
    return tuple(counts)


def why_not_the_first(
    result: TubeLensResult | CollectionSearchResult, found: list[ReportedDesign]
) -> str:
    """Why the design to take is not the first in the list with as many lenses, where it is not."""
    for row in result.by_lens_count:
        if not row.position or not result.lens_count_advice.endswith(f": {row.name}."):
            continue
        if any(each.lens_count == row.lenses for each in found[: row.position - 1]):
            return " It is the shortest of those that are about as good."
    return ""


# -------------------------------------------------------------- what was searched


def doubt_of(state: OpticalState) -> str:
    """That a bought lens's figures are for light at a larger angle than its maker's file is made for
    (``ReportedDesign.doubt``); empty if they are not."""
    past = past_vendor_field(state)
    return "" if past is None else f"beyond the maker's data ({past[1]:g}\u00b0)"


def coverage_words(coverage: Coverage, threes: str) -> str:
    """How many of one number of lenses were tried. ``threes`` says how groups of three were."""
    if coverage.lens_count == 1:
        return f"All {coverage.lenses:,} lenses alone, each way round counted."
    what = "pairs" if coverage.lens_count == 2 else f"groups of {coverage.lens_count}"
    if not coverage.finished:
        return f"Not all {what} of these lenses: the search was ended."
    if coverage.lens_count == 2:
        return f"All {coverage.combinations:,} pairs of these lenses."
    if coverage.lens_count > 3:
        return (
            f"{coverage.lens_count} lenses: grown from the best of {coverage.lens_count - 1} and from two other "
            f"beginnings, {coverage.traced:,} of them with real rays. Not every combination can be "
            "tried: a good one may have been missed."
        )
    return f"{threes}, {coverage.traced:,} of them with real rays. A good one may have been missed."


def _catalogue_left_out(result: TubeLensResult) -> list[str]:
    start = "Catalogue parts left out: "
    lines = [
        f"Parts of the catalogue: {line.removeprefix(start)}"
        for line in result.covered
        if line.startswith(start)
    ]
    lines += [f"{note.rstrip('.')}." for note in result.comparison_notes]
    lines.append("Designs that are nearly the same as a better one.")
    return [in_plain_units(line) for line in lines]
