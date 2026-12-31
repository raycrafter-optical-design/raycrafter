"""The search for a better lens in the place of one of the design's (``lens_swap``) for the search
window (#593).

``joined_form`` makes its form for the design on the bench, ``run`` the search from the form's
values to a report; ``swapped_bench`` puts what was found on the bench as it is by then. The figures
are the design's own, spot or angle, smaller is better: tolerancing is no part of this search. See
``search_adapter`` for what an adapter is. It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Collection, Sequence
from dataclasses import replace

from raycrafter.core.better_lens_form import (
    LONGEST,
    TIMES,
    TIMES_DECIMALS,
    TIMES_WITHIN,
    better_lens_form,
)
from raycrafter.core.cylinders import is_shaped
from raycrafter.core.design_check import DesignCheck
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_form import design_now, starting_magnification
from raycrafter.core.design_request import (
    COLLIMATE_SOURCE,
    EXPAND,
    FOCUS_TO_SPOT,
    RELAY,
    TASKS,
    task_problem,
)
from raycrafter.core.gap_optimisation import FOCUS
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.lens_swap import find_better_lenses
from raycrafter.core.lens_swap_bench import apply_lens_swap
from raycrafter.core.lens_swap_builds import SAME_STREHL, SwapBuilds
from raycrafter.core.lens_swap_limits import PARALLEL_LIGHT_SENTENCE, numbered_lenses
from raycrafter.core.lens_swap_request import (
    LensSwapRequest,
    complete_request,
    likely_task,
    swap_problem,
)
from raycrafter.core.lens_swap_result import (
    SAME_RANK_PERCENT,
    BestSoFar,
    LensAlternative,
    LensSwapResult,
    quality_text,
)
from raycrafter.core.own_design_collected import OwnSwap
from raycrafter.core.placement import make_lens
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
from raycrafter.core.search_form import SearchForm, Values
from raycrafter.core.search_forms import FREE_SPACE, PULSE
from raycrafter.core.search_report import (
    FOUND,
    OWN,
    PRESENT,
    Fact,
    Measure,
    Part,
    ReportedDesign,
    SearchReport,
    SearchResult,
    drawing_of,
)
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.strehl_adapter import (
    MOST_ADVICE,
    USUAL_LOWEST,
    WORDS,
    first_sentence,
    request_limits,
)
from raycrafter.lenscatalog.vendors import load_catalog

CHANGED = (
    "The design on the bench has changed since this search. Use the lens's menu again to look for a "
    "better one."
)
TASK_WORDS = {
    EXPAND: "change the width of the beam",
    RELAY: "make an image",
    FOCUS_TO_SPOT: "bring the light to a focus",
    COLLIMATE_SOURCE: "make the light parallel",
}
MOST_NAMED = 4  # wavelengths; more are given as a range
LIGHT_LOST = "Light lost in the lens"
# The list says it of a lens that lets through this much less of the light than the one it replaces
LESS_LIGHT_WORTH_SAYING = 0.05
CHANGED_BEFORE = "the design on the bench has changed. Use the lens's menu again"
PRESENT_KEY, TURNED_KEY = "present", "present turned"
# Each stage: how its sentences begin, and its name
STAGES = (
    ("Checking the design", "Looking at your design"),
    ("The present lens", "Setting the gaps again with your own lens"),
    ("Choosing", "Choosing the lenses to try"),
    ("Lens ", "Trying each lens, the most promising first"),
    ("A second look", "Looking again at the best"),
    ("The full search", "Setting the gaps of the best in full"),
    ("Checking the best", "Checking the best in full"),
    ("Simulating", "Simulating builds of the best"),
)


# -------------------------------------------------------------------------- the form


def joined_form(state: OpticalState, element_index: int) -> SearchForm:
    """The form for a design, started on one of its lenses.

    Raises
    ------
    ValueError
        If that lens cannot be swapped, with the reason.
    """
    problem = swap_problem(state, element_index)
    if problem is not None:
        raise ValueError(problem)
    indices = [index for index in range(len(state.elements)) if not swap_problem(state, index)]
    lenses = tuple((index, _name_of(state, index)) for index in indices)
    now = {task: design_now(state, task) for task in TASKS if not task_problem(state, task)}
    likely = likely_task(state) or next(iter(now))
    return better_lens_form(
        lenses,
        element_index,
        {task: TASK_WORDS[task] for task in now},
        likely,
        {task: _times_now(task, now[task]) for task in (EXPAND, RELAY) if task in now},
        now[likely].length_mm,
        _wavelength_words(state),
        drawing_of(state, state.selected_field.wavelength_nm),
        next((words for words in map(_slow_words, state.elements) if words), ""),
        len(numbered_lenses(state)) > 1,
    )


def _times_now(task: str, now: DesignCheck) -> float | None:
    """How many times wider or larger the design makes it, for a task that has that."""
    return starting_magnification(now) if task in (EXPAND, RELAY) else None


def _wavelength_words(state: OpticalState) -> str:
    found = sorted({light.wavelength_nm for light in state.fields})
    if len(found) > MOST_NAMED:
        return f"{found[0]:g} to {found[-1]:g} nm"
    return f"{', '.join(f'{each:g}' for each in found)} nm"


def _name_of(state: OpticalState, index: int) -> str:
    """A lens in the form: its part, and which one it is if there are several alike."""
    element = state.elements[index]
    assert isinstance(element, PlacedLens)
    name = element.part_number or element.name
    alike = [
        place
        for place, each in enumerate(state.elements)
        if isinstance(each, PlacedLens) and (each.part_number or each.name) == name
    ]
    return name if len(alike) == 1 else f"{name}, number {alike.index(index) + 1}"


def _slow_words(element: object) -> str:
    """What this part is, if the quick tracing cannot take it, so that the search needs much
    longer; empty for any other."""
    if not isinstance(element, PlacedLens):
        return ""
    if element.is_objective or element.is_black_box:
        return "an objective or a lens known only from the outside"
    if element.is_ideal_thin_lens:
        return "an ideal lens"
    if element.is_tilted:
        return "a tilted plate"
    return "a cylindrical or rectangular lens" if is_shaped(element) else ""


def request_of(values: Values, state: OpticalState) -> LensSwapRequest:
    """What the form asks for."""
    now = _times_now(values["task"], design_now(state, values["task"]))
    asked = values[TIMES]
    is_as_now = now is not None and asked == round(now, TIMES_DECIMALS)
    return LensSwapRequest(
        element_index=values["lens"],
        task=values["task"],
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        same_kind=values["same_kind"],
        magnification=None if now is None or is_as_now else asked,  # None: exactly as it is
        magnification_tolerance_percent=values[TIMES_WITHIN],
        longest_mm=values["longest"] if values[LONGEST] else None,
        **request_limits(values),
    )


# ------------------------------------------------------------------------- the search


def run(values: Values, news: News, stop: Stop, state: OpticalState) -> SearchResult:
    """Search with the values of the form for a better lens in this design (see
    ``search_adapter``).

    Raises
    ------
    ValueError
        If the lens cannot be swapped or the values make no sense, with the reason.
    """
    try:
        request = complete_request(state, request_of(values, state))
    except ValueError as problem:  # in the window there are no names of arguments
        raise ValueError(str(problem).replace(" (gaps)", "")) from problem
    form = joined_form(state, request.element_index)
    names = tuple(name for _start, name in STAGES)
    teller = Teller(names, tuple(1.0 for _ in names), news)

    def progress(fraction: float, text: str) -> None:
        stage = next(
            (number for number, (start, _) in enumerate(STAGES) if text.startswith(start)), 0
        )
        doing = text.split(". Best so far")[0] if " of " in text else ""
        doing = doing.replace("A second look at the best, ", "lens ")
        doing = doing.replace("The full search for the best, ", "lens ")
        gone = fraction * sum(teller.shares)
        teller.tell_gone(stage, gone, doing[:1].lower() + doing[1:], can_finish=stage > 1)

    design = design_fingerprint(state)

    def on_best(best: BestSoFar) -> None:
        bench = _bench_with(state, request, design, best)
        teller.best = _reported(
            bench,
            request.element_index,
            "best",
            FOUND,
            best.quality,
            best.is_present_lens,
            _has_image(request),
        )
        teller.measure = _measure(best.quality_unit, [best.quality])

    result = find_better_lenses(state, request, progress, stop, on_best=on_best)
    return report_of(form.asked(values), result, state)


def _has_image(request: LensSwapRequest) -> bool:
    return request.design_request().goal == FOCUS


def _measure(unit: str, qualities: list[float]) -> Measure:
    """Spot or angle, on a scale from 0 to the worst that is shown."""
    known = [each for each in qualities if math.isfinite(each)]
    worst = max(known, default=1.0) or 1.0
    is_spot = unit.endswith("m")
    return Measure(
        name="Spot radius" if is_spot else "Spread of the light",
        explanation=(
            ("RMS radius of the spots" if is_spot else "RMS angle of the light from parallel")
            + ", over all beams and colours of your design; smaller is better. "
            + ("" if is_spot else "1 \u00b5rad is 1 \u00b5m in a metre. ")
            + "It is the design's own figure: in practice it is larger"
        ),
        lowest=0.0,
        highest=_round_up(1.05 * worst),
        decimals=2 if worst < 10.0 else 1 if worst < 100.0 else 0,
        unit=f" {unit}",
        higher_is_better=False,
    )


def _measure_of_builds(designs: Sequence[SwapBuilds]) -> Measure:
    """The Strehl ratio of the middle build."""
    lowest = min(min(each.low, each.designed) for each in designs)
    return Measure(
        name="Strehl ratio",
        explanation="1 is perfect. In practice: the middle one of many builds with the tolerances of your "
        "design, at the worst place and colour.",
        lowest=max(0.0, min(lowest, USUAL_LOWEST)),
        highest=1.0,
        words=WORDS,
        in_practice=True,
    )


def _round_up(value: float) -> float:
    """The next number of two digits."""
    step = 10.0 ** (math.floor(math.log10(value)) - 1)
    return step * math.ceil(value / step)


# --------------------------------------------------------------------------- the report


def report_of(asked: str, result: LensSwapResult, state: OpticalState) -> SearchResult:
    """The result as the window shows it: the other lenses in the list, and beside it the present
    one with its gaps set again, as it stands and, where that helps, turned round."""
    index = result.request.element_index
    benches: dict[str, OpticalState] = {}
    unit = result.before.quality_unit

    def add(design: LensAlternative, key: str, kind: str, group: int, title: str = ""):
        benches[key] = _bench_with(state, result.request, result.design, design)
        return _reported(
            benches[key],
            index,
            key,
            kind,
            design.check.quality,
            design.is_present_lens,
            _has_image(result.request),
            group,
            _facts(design, result),
            tuple(f"{in_plain_units(note)}." for note in design.notes) + _other_parts(design),
            title,
            _light_warning(design, result.present),
            design.builds,
            result.is_by_builds,
        )

    others = [design for design in result.designs if not design.is_present_lens]
    groups = tie_groups([design.rank for design in others])
    found = [
        add(design, f"found {number}", FOUND, group)
        for number, (design, group) in enumerate(zip(others, groups, strict=True), start=1)
    ]
    beside = [
        add(design, TURNED_KEY, PRESENT, 0, "Your lens, turned round")
        if design.turned_round
        else add(design, PRESENT_KEY, PRESENT, 0, "Your lens, gaps set again")
        for design in result.designs
        if design.is_present_lens
    ]
    report = SearchReport(
        asked=asked,
        measure=_measure_of_builds([each.builds for each in result.designs if each.builds])
        if result.is_by_builds
        else _measure(unit, [each.value or 0.0 for each in (*found, *beside)]),
        designs=tuple(found),
        beside=tuple(beside),
        summary=_summary(result),
        order_words=_order_by_builds(len(set(groups)) < len(groups))
        if result.is_by_builds
        else (
            f"In order of the {'spots' if _has_image(result.request) else 'spreads'} of the designs, "
            "the smallest first; in practice they are larger."
            + (
                f" Equally good: no more than {SAME_RANK_PERCENT:g} % apart, so choose by price or "
                "size."
                if len(set(groups)) < len(groups)
                else ""
            )
        ),
        searched=_searched(result),
        left_out=tuple(
            f"{count:,}: {in_plain_units(reason)}."
            for reason, count in sorted(result.left_out.items(), key=lambda each: -each[1])
        ),
        stopped=result.stopped,
    )
    if not found:
        magnifies = result.request.magnification is not None
        in_the_way = result.limits_in_the_way
        why = (
            "You ended the search before it had tried another lens."
            if result.stopped
            else " ".join(map(first_sentence, in_the_way))
            or "No other lens of the catalogue can stand in this place and do the same."
        )
        report = SearchReport(
            asked,
            report.measure,
            (),
            searched=report.searched,
            left_out=report.left_out,
            stopped=result.stopped,
            why_nothing=why,
            try_instead=(
                *(_limit_advice(result.request) if in_the_way else ()),
                ("kind", "Allow lenses of any kind."),
                ("makers", "Take the lenses of both makers."),
                ("lens", "Swap another lens of the design."),
                *((("times", "Allow the magnification to be further off."),) if magnifies else ()),
            )[:MOST_ADVICE],
        )
        return SearchResult(report, {})
    return SearchResult(report, benches)


def _limit_advice(request: LensSwapRequest) -> list[tuple[str, str]]:
    """Which limit to ease."""
    advice = []
    if request.free_space_mm is not None:
        advice.append((FREE_SPACE, "Keep a shorter space free, or one in another place."))
    if request.gdd_limit_fs2 is not None:
        advice.append((PULSE, "Allow the pulses to be stretched more."))
    return advice


def _summary(result: LensSwapResult) -> str:
    """What the search brings, from the design as it is to the best lens."""
    present, best = result.present, result.designs[0]
    said = f"Your design now: {quality_text(result.before)}. "
    said += f"With its gaps set again: {quality_text(present.check)}. "
    if not result.better:
        return said + "No other lens is better than that."
    if best.is_present_lens:
        return said + f"With your lens turned round: {quality_text(best.check)}, the best of all."
    return said + f"With the best lens: {quality_text(best.check)}."


def _searched(result: LensSwapResult) -> tuple[str, ...]:
    lines = [
        f"{result.shapes_searched:,} lenses of different shape were tried in this place, of "
        f"{result.shapes_in_catalogue:,} in the catalogue, each way round where it matters."
    ]
    focal = result.request.focal_lengths_mm
    if focal is not None:
        lines.append(f"Their focal lengths are {focal[0]:.4g} to {focal[1]:.4g} mm.")
    if result.request.magnification is not None:
        lines.append(f"The magnification is held at {result.request.magnification:.4g}.")
    wider = result.wider_focal_lengths_mm
    if wider is not None:
        lines.append(
            "The best lens has nearly the longest or shortest of these: one beyond may be better."
        )
    lines.append(
        "The figures are those of the design only. Analyse the tolerances of the one you choose to see "
        "what to expect in practice."
    )
    if result.request.free_space_mm is not None and not result.request.free_space_gaps:
        lines.append(f"{PARALLEL_LIGHT_SENTENCE}.")
    if result.gdd_not_counted:
        lines.append(f"{result.gdd_not_counted}.")
    if result.coatings_unknown:
        lines.append(
            f"The coating of {result.coatings_unknown} lenses is not known: they are taken as "
            "uncoated."
        )
    if result.scanner_not_imaged:
        lines.append("Where the scanned beams cross behind the lenses may move: check it.")
    return tuple(lines)


def _light_lost(design: LensAlternative) -> str:
    lost = 1.0 - design.transmission
    return f"{100.0 * lost:.1f} %" if math.isfinite(lost) else "not known"


def _light_warning(design: LensAlternative, present: LensAlternative) -> str:
    """For the list, which is in order of sharpness alone: the light lost in a lens that lets through
    clearly less than the one it replaces, as ``_facts`` has it. Empty otherwise."""
    less = present.transmission - design.transmission  # not a number where one is not known
    if not less >= LESS_LIGHT_WORTH_SAYING:
        return ""
    said = f"{LIGHT_LOST[:1].lower()}{LIGHT_LOST[1:]} {_light_lost(design)}"
    return f"{said} if not coated" if design.coating_unknown else said


def _order_by_builds(has_ties: bool) -> str:
    return "In order of the Strehl ratio in practice, at the worst place and colour." + (
        f" Equally good: no more than {SAME_STREHL:g} apart, so choose by price or size."
        if has_ties
        else ""
    )


def _facts(design: LensAlternative, result: LensSwapResult) -> tuple[Fact, ...]:
    present, check = result.present, design.check
    gained = "the same lens"
    if design is not present and present.check.quality > 0.0:
        percent = 100.0 * (check.quality / present.check.quality - 1.0)
        gained = f"{abs(percent):.0f} % {'smaller' if percent < 0.0 else 'larger'}"
    facts = [
        Fact("Against your lens", gained, "the light, with the gaps set for each"),
        *_spot_fact(design),
        Fact("Length", f"{check.length_mm:.1f} mm", _length_words(check, present.check)),
        Fact("Focal length of the lens", f"{design.focal_length_mm:.1f} mm", "the maker's figure"),
    ]
    if math.isfinite(check.magnification):
        facts.append(Fact("Magnification", f"{check.magnification:.4g}", "of the whole design"))
    facts.append(
        Fact(
            LIGHT_LOST,
            _light_lost(design),
            "if it is not coated: its coating is not known"
            if design.coating_unknown
            else "in glass and coating, at the worst colour",
        )
    )
    request, measured = result.request, design.space_and_pulse
    if request.free_space_mm is not None and request.free_space_gaps:
        free_mm = max(request.free_at_place_mm(measured), 0.0)
        facts.insert(1, Fact("Free space", f"{free_mm:.1f} mm", request.free_space_words))
    if measured.pulse_fs is not None and measured.pulse_behind_fs is not None:
        behind = f"{measured.pulse_behind_fs:.0f} fs"
        facts.insert(1, Fact("Pulses behind", behind, f"from {measured.pulse_fs:g} fs"))
    known = math.isfinite(design.gdd_fs2)
    pulse = f"{design.gdd_fs2:,.0f} fs\u00b2 at {result.gdd_wavelength_nm:g} nm"
    facts.append(
        Fact("Stretches pulses by", pulse if known else "not known", "GDD of the whole design")
    )
    for change in design.changes:
        where = (
            "Gap before the first part"
            if change.element_index == SOURCE_GAP_INDEX
            else f"Gap behind part {change.element_index + 1}"
        )
        facts.append(Fact(where, f"{change.after_mm:.2f} mm", f"now {change.before_mm:.2f} mm"))
    return tuple(facts)


def _spot_fact(design: LensAlternative) -> list[Fact]:
    """The spot, or the spread of parallel light, where the list goes by the builds."""
    if design.builds is None:
        return []
    check = design.check
    name = "Spot radius" if check.quality_unit.endswith("m") else "Spread of the light"
    return [Fact(name, f"{check.quality:.2f} {check.quality_unit}", "RMS, with perfect alignment")]


def _length_words(check: DesignCheck, present: DesignCheck) -> str:
    longer_mm = check.length_mm - present.length_mm
    if abs(longer_mm) < 0.05:
        return "as long as with your lens"
    return f"{abs(longer_mm):.1f} mm {'longer' if longer_mm > 0.0 else 'shorter'} than with yours"


def _other_parts(design: LensAlternative) -> tuple[str, ...]:
    """What else to know of the part itself."""
    notes = []
    if design.same_shape:
        notes.append(f"The same lens with another coating: {', '.join(design.same_shape)}.")
    if design.discontinued:
        notes.append("This lens is no longer sold.")
    return tuple(notes)


def _reported(
    bench: OpticalState,
    index: int,
    key: str,
    kind: str,
    quality: float,
    is_present: bool,
    has_image: bool,
    group: int = 0,
    facts: tuple[Fact, ...] = (),
    notes: tuple[str, ...] = (),
    title: str = "",
    warning: str = "",
    builds: SwapBuilds | None = None,
    is_by_builds: bool = False,
) -> ReportedDesign:
    """One design; ``index`` is the element that is swapped, and ``has_image`` is False where the
    light leaves parallel, so that the image plane is anywhere."""
    elements = bench.elements
    if is_by_builds and builds is None:
        quality = math.nan  # a spot has no place on the scale of Strehl ratios
    is_straight = not any(isinstance(each, PlacedMirror) for each in elements)
    ends = [*(each.z for each in elements[1:]), bench.image_z]
    parts = []
    catalog = load_catalog()
    for number, (element, end) in enumerate(zip(elements, ends, strict=True)):
        has_air = is_straight and (has_image or number < len(elements) - 1)
        gap_mm = float(end - element.back_z) if has_air else None
        part_number = element.part_number if isinstance(element, PlacedLens) else ""
        is_new = number == index
        if isinstance(element, PlacedLens) and part_number in catalog:
            part = part_of(part_number, element.flipped, gap_mm)
            part = replace(part, is_new=is_new)
        else:
            part = Part(
                part_number or element.name or "part", "", gap_after_mm=gap_mm, is_new=is_new
            )
        parts.append(part)
    return ReportedDesign(
        key=key,
        kind=PRESENT if is_present else kind,
        parts=tuple(parts),
        value=builds.middle if builds else quality if math.isfinite(quality) else None,
        low=builds.low if builds else None,
        high=builds.high if builds else None,
        places=(("perfect", builds.designed),) if builds else (),
        builds=builds.each if builds else (),
        drawing=drawing_of(bench, bench.selected_field.wavelength_nm),
        tie_group=group,
        facts=facts,
        adjustments_known=False,
        lengths=air_lengths(bench, to_image=has_image) if is_straight else (),
        notes=notes,
        title=title,
        warning=warning,
    )


def own_reported(own: OwnSwap, request: LensSwapRequest) -> ReportedDesign:
    """A design of the user's own beside those found; its key is for whoever lists it."""
    check, measured = own.check, own.space_and_pulse
    facts = [Fact("Length", f"{check.length_mm:.1f} mm")]
    if math.isfinite(check.magnification):
        facts.append(Fact("Magnification", f"{check.magnification:.4g}", "of the whole design"))
    if measured.gdd_fs2 is not None:
        pulse = f"{measured.gdd_fs2:,.0f} fs\u00b2 at {measured.gdd_wavelength_nm:g} nm"
        facts.append(Fact("Stretches pulses by", pulse, "GDD of the whole design"))
    return _reported(
        own.bench,
        -1,  # none of its lenses is the one that was swapped
        "",
        OWN,
        check.quality,
        False,
        _has_image(request),
        facts=tuple(facts),
        notes=tuple(f"{in_plain_units(note).rstrip('.')}." for note in own.notes),
        builds=own.builds,
    )


# --------------------------------------------------------------------------- on the bench


def _bench_with(
    state: OpticalState,
    request: LensSwapRequest,
    design: str,
    found: BestSoFar | LensAlternative,
) -> OpticalState:
    """The design, whose fingerprint is ``design``, with a lens that was found, as it was
    measured."""
    bench = copy.deepcopy(state)
    lens = None if found.is_present_lens else make_lens(load_catalog()[found.part_number])
    apply_lens_swap(
        bench,
        request.design_request(),
        request.element_index,
        lens,
        found.flipped,
        found.changes,
        design,
    )
    return bench


def swapped_bench(
    now: OpticalState, known: Collection[str], found: OpticalState, index: int
) -> OpticalState:
    """A design that was found, made from the bench as it is now, so that names, colours and what
    else does not change the light are kept.

    Parameters
    ----------
    now : OpticalState
        The bench; it is not changed.
    known : collection of str
        The ``design_fingerprint`` of the bench that the search started with, and of each design it
        found: one after the other can be looked at on the bench.
    found : OpticalState
        That bench with the lens in it and the gaps set.
    index : int
        The element that is swapped.

    Raises
    ------
    ValueError
        If the light of the bench is no longer the one that was searched for.
    """
    if design_fingerprint(now) not in known:
        raise ValueError(CHANGED)
    bench = copy.deepcopy(now)
    new = copy.deepcopy(found.elements[index])
    new.label = now.elements[index].label
    bench.elements[index] = new
    for element, moved in zip(bench.elements, found.elements, strict=True):
        element.z = moved.z
    bench.image_z, bench.source_z = found.image_z, found.source_z
    return bench
