"""A search's report for one use of its wavelengths: one at a time, two at once or all of them (#636).

The report has its designs with one wavelength at a time, each in its own focus, and for every other
use the figures of the same simulated builds (``search_report.UseFigures``). ``report_in_use`` puts
those of one use in the place of the first, and the designs in the order that follows: no new search
is needed. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import replace

from raycrafter.core.search_report import (
    Fact,
    LensCount,
    ReportedDesign,
    SearchReport,
    UseFigures,
)
from raycrafter.core.searched_design import GOOD_STREHL, LIKELY_ERRORS
from raycrafter.core.tube_lens_result import SAME_STREHL
from raycrafter.core.wavelength_uses import Use, use_words

FOCUS_EACH = ", set for each colour by itself"  # of the measure's words: only for one at a time
SHARP_BUILDS = "Builds that are sharp"  # the fact that goes with the figure in practice


def uses_known(report: SearchReport) -> list[Use]:
    """The uses that the report has figures for; empty if its wavelengths are judged in one way."""
    return next(
        (
            [each.wavelengths_nm for each in design.uses]
            for design in report.everything
            if design.uses
        ),
        [],
    )


def figures_of(design: ReportedDesign, use: Use) -> UseFigures | None:
    """A design's figures with these wavelengths in one focus; None if they are not known."""
    return next((each for each in design.uses if each.wavelengths_nm == tuple(use)), None)


def report_in_use(report: SearchReport, use: Use | None) -> SearchReport:
    """The report with the designs judged and ranked for some wavelengths in one focus.

    Parameters
    ----------
    report : SearchReport
        As the search gave it.
    use : tuple of float or None
        The wavelengths (nm), one of ``uses_known``; None for one at a time, which is the report itself.
    """
    if use is None or tuple(use) not in uses_known(report):
        return report
    found = sorted(
        (_in_use(design, use) for design in report.designs),
        key=lambda design: -math.inf if design.value is None else design.value,
        reverse=True,
    )
    designs = _with_ties(found, use)
    words = use_words(use)
    focus = "in its own focus" if len(use) == 1 else "in one focus"
    measure = report.measure
    explanation = f"{measure.explanation.replace(FOCUS_EACH, '')} Here: {words} {focus}.".strip()
    beside, own = (
        tuple(_in_use(design, use) for design in some) for some in (report.beside, report.own)
    )
    lows = [each.low for each in (*designs, *beside, *own) if each.low is not None]
    lowest = min([measure.lowest, *(math.floor(10.0 * low + 1e-6) / 10.0 for low in lows)])
    return replace(
        report,
        measure=replace(measure, explanation=explanation, lowest=max(lowest, 0.0)),
        designs=designs,
        beside=beside,
        own=own,
        lens_counts=tuple(_best_of(count, designs) for count in report.lens_counts),
        summary=_summary(report, designs, words) if designs else report.summary,
    )


def _in_use(design: ReportedDesign, use: Use) -> ReportedDesign:
    """One design with the figures of a use in the place of its own; without any if it has none."""
    figures = figures_of(design, use)
    if figures is None:
        return replace(
            design,
            value=None,
            low=None,
            high=None,
            places=(),
            builds=(),
            builds_unset=(),
            curve=None,
        )
    good = 100.0 * sum(each >= GOOD_STREHL for each in figures.builds) / max(len(figures.builds), 1)
    facts = tuple(
        replace(fact, value=f"{good:.0f} %") if fact.name == SHARP_BUILDS else fact
        for fact in design.facts
    )
    curve = design.curve
    return replace(
        design,
        value=figures.value,
        low=figures.low,
        high=figures.high,
        places=figures.places,
        builds=figures.builds,
        builds_unset=(),
        curve=None if curve is None else replace(curve, points=figures.points),
        facts=facts,
        warning="",
    )


def _with_ties(designs: list[ReportedDesign], use: Use) -> tuple[ReportedDesign, ...]:
    """Designs in order with their ``tie_group``, by the rule of ``tube_lens_result.are_tied``."""
    grouped: list[ReportedDesign] = []
    leader: ReportedDesign | None = None
    for design in designs:
        if leader is None or not _are_tied(leader, design, use):
            leader = replace(design, tie_group=leader.tie_group + 1 if leader else 1)
        grouped.append(replace(design, tie_group=leader.tie_group))
    return tuple(grouped)


def _are_tied(one: ReportedDesign, other: ReportedDesign, use: Use) -> bool:
    if one.value is None or other.value is None:
        return one.value is other.value
    errors = [figures.error for each in (one, other) if (figures := figures_of(each, use))]
    return abs(one.value - other.value) <= max(SAME_STREHL, LIKELY_ERRORS * math.hypot(*errors))


def _best_of(count: LensCount, designs: tuple[ReportedDesign, ...]) -> LensCount:
    """The best design listed with a number of lenses."""
    best = next((each for each in designs if each.lens_count == count.lenses), None)
    return count if best is None else LensCount(count.lenses, best.key)


def _summary(report: SearchReport, designs: tuple[ReportedDesign, ...], words: str) -> str:
    """The best design for the use, against that for one wavelength at a time."""
    best, usual = designs[0], report.designs[0]
    measure = report.measure
    said = f"For {words}: {best.name}, {measure.text(best.value)} in practice."
    if best.key != usual.key:
        then = next(each for each in designs if each.key == usual.key)
        said += f" The best for one wavelength at a time, {usual.name}, has {measure.text(then.value)} here."
    return said


def use_facts(design: ReportedDesign) -> tuple[Fact, ...]:
    """What a design does with wavelengths used at once, for its facts: the worst pair and all."""
    pairs = [each for each in design.uses if len(each.wavelengths_nm) == 2]
    whole = next((each for each in design.uses if len(each.wavelengths_nm) > 2), None)
    if not pairs:
        return ()
    worst = min(pairs, key=lambda each: each.value)
    facts = [
        Fact(
            "Two colours at once",
            f"{worst.value:.2f} at worst",
            f"in practice, with {use_words(worst.wavelengths_nm)} in one focus",
        )
    ]
    if whole is not None:
        facts.append(
            Fact(
                "All colours at once",
                f"{whole.value:.2f}",
                f"in practice, with {use_words(whole.wavelengths_nm)} in one focus",
            )
        )
    return tuple(facts)


def use_warning(design: ReportedDesign) -> str:
    """That a design is sharp with one wavelength at a time, but not with some two at once; else
    empty."""
    pairs = [each for each in design.uses if len(each.wavelengths_nm) == 2]
    if design.value is None or design.value < GOOD_STREHL or not pairs:
        return ""
    worst = min(pairs, key=lambda each: each.value)
    if worst.value >= GOOD_STREHL:
        return ""
    return f"{use_words(worst.wavelengths_nm)}: {worst.value:.2f}"
