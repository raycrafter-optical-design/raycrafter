"""The comparison page of the searches judged by an image: scan lens, scan relays, tube lens, imaging,
collimator and beam expander (#622).

In the order of what decides: which design is best once built (every simulated build is a dot), how the
image holds over the scan or the field, which errors cost the most, and what there is to buy and place. The
plots of a design report follow side by side (``comparison``). A relay is judged as an image through the
ideal lens that stands at the back aperture, and its page also shows the beam there over the scan.
"""

from __future__ import annotations

import html
import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from raycrafter import palette
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.beam_profile import BeamProfile
from raycrafter.core.build_limits import IN_XYZ, MOVES, SCANNER_ADJUSTED
from raycrafter.core.distortion import compute_distortion
from raycrafter.core.field_sweep import compute_back_aperture
from raycrafter.core.fields import chief_ray_angle_deg
from raycrafter.core.focus_curves import compute_field_curvature
from raycrafter.core.image_scene import F_THETA, ImageScene
from raycrafter.core.own_design_parabolas import is_parabola
from raycrafter.core.relay_measures import share_inside
from raycrafter.core.relay_symmetric import is_symmetric_bench
from raycrafter.core.scanner_figures import setting_steps
from raycrafter.core.search_forms import SCAN_LENS, TUBE_LENS
from raycrafter.core.single_errors import KIND, KINDS, Cost, SingleErrors, room
from raycrafter.core.state import BeamField, OpticalState, PlacedMirror
from raycrafter.core.telecentricity import compute_incident_angles
from raycrafter.core.turned_design import with_ideal_lens
from raycrafter.core.wavefront_results import compute_wavefront_vs_field
from raycrafter.report.charts import DASHED, MARKERS, Chart, Reference, Series, chart_html
from raycrafter.report.comparison_metrics import SearchFigures
from raycrafter.report.comparison_parts import (
    PERFECT,
    STREHLS,
    Lane,
    Lettered,
    Strip,
    builds_strips,
    card,
    listed,
    table,
)

ALIKE = 0.025  # Strehl ratios closer than this are called equally good
WORTH_SAYING = 0.03
SHARP = 0.8  # or more is diffraction limited
LIGHT_LOSS = 0.05
LOSS = 0.05  # what a part off its place may cost in "to lose at most"
SCAN_POINTS = 9  # of the footprints
MOST_THREADS = 3
CURVES = ("source", "source_along", "lens", "lens_along")  # of ``KINDS``: those with a chart
MIRROR_CURVES = ("tilt", "turn")  # and beside curved mirrors, which mind these most
CURVE_REACH, LEAST_REACH = 2.0, 0.2  # how far it goes: this many times the limit, or this (mm)
BETTER_THAN_PERFECT = (
    " Some builds do better than that: an error can happen to cancel some of a design\u2019s own aberration, or "
    "let a rim cut off the light that is aberrated the most."
)
FEW_BUILDS = 40  # with fewer, what nine in ten reach rests on two or three of them
LEAST_LIGHT = 0.01  # a smaller share of the light lost is not worth a word
LEAST_LOSS = 0.005  # a smaller one is not told from none
FULL_BAR = 0.02  # the Strehl ratio lost that a whole bar stands for, at least
NO_BUILDS = "<b>This search simulates no builds:</b> every figure is for parts that are exactly in their places."
MADE_HERE = ("Builds that are sharp", "Builds that are good", SCANNER_ADJUSTED)


@dataclass(frozen=True)
class ImagingDesign(Lettered):
    """One design with all that the page says of it; what could not be worked out is None or empty."""

    state: OpticalState
    figures: SearchFigures
    errors: Any  # SingleErrors
    costs: list[Cost] = field(default_factory=list)
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    sweep: Any = None  # WavefrontVsFieldResult
    curvature: Any = None  # FieldCurvatureResult
    distortion: Any = None  # DistortionResult
    beams: Any = None  # BackApertureResult
    slants: Any = None  # IncidentAngleResult
    is_symmetric: bool = False  # of a relay: its second half is the first one turned round

    @property
    def reach(self) -> float:
        """The Strehl ratio that nine builds in ten have at least, as the design is judged."""
        return float(np.percentile(self.judged_builds, 10))

    @property
    def judged_builds(self) -> tuple[float, ...]:
        """The builds that the search ranks by: with the scanner set, if it can be."""
        scanner = self.figures.scanner
        is_set = scanner is not None and scanner.is_moved and self.figures.builds_set
        return self.figures.builds_set if is_set else self.figures.builds

    @property
    def reach_unset(self) -> float:
        """``reach`` with the scanner left where it was put."""
        return float(np.percentile(self.figures.builds, 10))

    @property
    def middle(self) -> float:
        return float(np.median(self.judged_builds))

    @property
    def reach_set(self) -> float | None:
        """``reach`` with the scanner set to its place."""
        builds = self.figures.builds_set
        return float(np.percentile(builds, 10)) if builds else None

    @property
    def designed(self) -> float | None:
        return None if self.errors is None else self.errors.designed

    @property
    def spread(self) -> tuple[float, float] | None:
        """Of a relay: how many times wider the beam is where it goes than at the scanner, and how wide it is
        there (mm)."""
        if self.beams is None:
            return None
        middle = self.beams.scan_footprints[len(self.beams.scan_footprints) // 2]
        wide_mm = float(np.ptp(middle.rim_y))
        light = self.state.fields[0]
        beam_mm = float(getattr(light, "diameter_mm", 0.0) or 0.0)
        return (wide_mm / beam_mm, wide_mm) if beam_mm and math.isfinite(wide_mm) else None

    def light_kept(self, off_mm: float, aperture_mm: float) -> float | None:
        """Of a relay: the share of the light that still falls inside the aperture with the scanner this far off
        centre, over that with it in its place, in the light of the design."""
        if self.spread is None:
            return None
        times, wide_mm = self.spread
        is_gaussian = self.state.beam_profile == BeamProfile.GAUSSIAN
        fill = self.state.gaussian_fill_factor if is_gaussian else None
        inside = share_inside(aperture_mm, wide_mm, times * off_mm, fill)
        return inside / share_inside(aperture_mm, wide_mm, 0.0, fill)

    def fact(self, name: str) -> tuple[str, str] | None:
        """What the search says of ``name``: the figure, and what it is of."""
        return next((each[1:] for each in self.figures.facts if each[0] == name), None)


def in_every_colour(state: OpticalState, wavelengths_nm: Sequence[float]) -> OpticalState:
    """The design with its field furthest off the axis, once in each colour: what the curves over the field
    are worked out from."""
    angles = [abs(chief_ray_angle_deg(state, light)) for light in state.fields]
    furthest = state.fields[int(np.argmax(angles))]
    fields = [replace(furthest, wavelength_nm=float(each)) for each in wavelengths_nm]
    return replace(state, fields=fields, selected_field_index=len(fields) // 2)


def _wanted(work: Callable[..., Any], *arguments: Any) -> Any:
    """What ``work`` gives, or None if it says that it cannot or has nothing to show."""
    try:
        found = work(*arguments)
    except (ValueError, IndexError):
        return None
    return None if getattr(found, "unavailable_reason", "") else found


def study(
    designs: Sequence[tuple[str, str, OpticalState, OpticalState, SearchFigures]], scene: ImageScene
) -> list[ImagingDesign]:
    """Work out everything that the page says of these designs: name, note, bench, the design as the search
    judged it (the same, or without the scan mirror of the bench), and what the search knows."""
    threads = max(1, min(MOST_THREADS, (os.cpu_count() or 2) // 2))
    has_parabolas = any(is_parabola(part) for each in designs for part in each[3].elements)
    kinds = CURVES + MIRROR_CURVES * has_parabolas
    with ThreadPoolExecutor(threads) as pool:
        return list(
            pool.map(lambda job: _studied(job[0], job[1], scene, kinds), enumerate(designs))
        )


def _studied(
    number: int,
    design: tuple[str, str, OpticalState, OpticalState, SearchFigures],
    scene: ImageScene,
    kinds: Sequence[str],
) -> ImagingDesign:
    """One design of ``study``, with a curve for each of ``kinds`` of error."""
    name, note, state, judged, figures = design
    colours = figures.wavelengths_nm or tuple(
        sorted({light.wavelength_nm for light in judged.fields})
    )
    whole = in_every_colour(judged, colours)
    judged_with = with_ideal_lens(judged) if scene.leaves_parallel and figures.builds else judged
    errors: Any = None
    if figures.builds:
        errors = _wanted(
            SingleErrors, whole if scene.is_parallel else judged_with, colours, scene.is_parallel
        )
    costs = [] if errors is None else errors.costs()
    curves = {}
    for key in kinds if errors is not None else ():
        limits = [CURVE_REACH * cost.limit for cost in costs if cost.kind == key]
        curves[key] = errors.curve(KIND[key], max([LEAST_REACH, *limits]))
    beams = None
    if scene.is_relay and back_aperture_index(whole) is not None:
        beams = _wanted(lambda whole=whole: compute_back_aperture(whole, points=SCAN_POINTS))
    is_beam = isinstance(whole.fields[0], BeamField)
    is_wide = (
        not scene.is_parallel
        and not scene.leaves_parallel
        and chief_ray_angle_deg(whole, whole.selected_field) != 0.0
    )
    return ImagingDesign(
        name,
        note,
        chr(ord("A") + number % 26),
        palette.design_colour(number),
        state,
        figures,
        errors,
        costs,
        curves,
        _wanted(compute_wavefront_vs_field, whole) if is_wide and is_beam else None,
        _wanted(compute_field_curvature, whole) if is_wide else None,
        _wanted(lambda whole=whole: compute_distortion(whole, mapping=scene.mapping))
        if is_wide
        else None,
        beams,
        _wanted(compute_incident_angles, whole)
        if is_wide and scene.key in (SCAN_LENS, TUBE_LENS)
        else None,
        scene.is_relay and is_symmetric_bench(judged),
    )


# ------------------------------------------------------------------ which one to build


def _strehl(value: float) -> str:
    return f"{value:.2f}"


def _cost_words(cost: Cost, scene: ImageScene) -> str:
    kind = KIND[cost.kind]
    what = kind.name.format(scene.source_name.lower()).lower()
    part = f"{cost.part}: " if cost.part else ""
    return html.escape(f"{part}{what} by {_limit(cost)}")


def _limit(cost: Cost) -> str:
    unit = KIND[cost.kind].unit
    return f"{cost.limit:.3g}{'' if unit == chr(0x2032) else ' '}{unit}"


def whole_bench_line(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """That the design chosen needs a tolerance report of its own, as HTML; empty on the page of one
    design, which may be that report."""
    if len(designs) < 2:
        return ""
    rest = "your real scan mirrors, for example" if scene.is_scanned else "its other optics"
    line = (
        "<b>Before you buy,</b> put the design you choose on the complete bench and run "
        "<i>Analyse &gt; Tolerance analysis</i>, whether it is made of lenses or of mirrors. The builds here "
        f"are of each design without the rest of the bench ({rest}), so a real one may do worse."
    )
    if any(is_parabola(element) for each in designs for element in each.state.elements):
        line += (
            " This matters most for off-axis parabolas: they are judged along the scan only, and how well "
            "they are aligned decides the result. The report gives it after coarse and after fine alignment."
        )
    return line


def verdict(designs: Sequence[ImagingDesign], scene: ImageScene) -> list[str]:
    """What to take from the page, as sentences (HTML)."""
    ordered = sorted(designs, key=lambda each: -each.reach)
    best = ordered[0]
    alike = [each for each in ordered if best.reach - each.reach < ALIKE]
    behind = [each for each in ordered if each not in alike]
    against = ""
    if behind:
        against = (
            f", against {listed([f'{_strehl(each.reach)} for {each.badge}' for each in behind])}"
        )
    where = "at the worst colour" if scene.is_parallel else "at the worst place and colour"
    badges = listed([each.badge for each in alike])
    if len(designs) == 1:
        lines = [
            f"In nine builds of ten the Strehl ratio {where} is at least <b>{_strehl(best.reach)}</b>."
        ]
    elif len(alike) > 1:
        lines = [
            f"{badges} are <b>equally sharp once built</b>: in nine builds of ten the Strehl ratio "
            f"{where} is at least {_strehl(alike[-1].reach)}{against}."
        ]
    else:
        lines = [
            f"{badges} is <b>the sharpest once built</b>: in nine builds of ten the Strehl ratio "
            f"{where} is at least <b>{_strehl(best.reach)}</b>{against}."
        ]
    sharp = [each for each in designs if round(each.reach, 2) >= SHARP]  # as it is read
    if not sharp:
        lines.append(
            f"{'None of them is' if len(designs) > 1 else 'It is not'} <b>diffraction limited</b> "
            f"(a Strehl ratio of {SHARP:g} or more) in nine builds of ten."
        )
    elif len(sharp) < len(designs):
        verb = "are" if len(sharp) > 1 else "is"
        lines.append(
            f"Only {listed([each.badge for each in sharp])} {verb} <b>diffraction limited</b> (a Strehl ratio "
            f"of {SHARP:g} or more) in nine builds of ten."
        )
    minds = [
        f"{each.badge} {_cost_words(each.costs[0], scene)} (\u2212{max(each.costs[0].lost, 0.0):.2f})"
        for each in designs
        if each.costs and each.costs[0].lost >= LEAST_LOSS
    ]
    if any(each.costs for each in designs) and not minds:
        lines.append("No single error within its limit costs any sharpness worth speaking of.")
    if minds:
        lines.append(f"The one error that costs the most: {'; '.join(minds)}.")
    scanner_lines = _scanner_lines(designs, scene)
    light = "" if scanner_lines else _light_line(designs, scene)
    lines += filter(
        None, [*scanner_lines, light, _parabolas_line(designs), _symmetry_line(designs)]
    )
    if scanner_lines:
        return lines
    if all(each.reach_set is not None for each in designs):
        gaining = [each for each in designs if (each.reach_set or 0.0) - each.reach >= WORTH_SAYING]
        found = [
            f"{_strehl(each.reach_set or 0.0)} for {each.badge} (from {_strehl(each.reach)})"
            for each in gaining
        ]
        if gaining:
            lines.append(
                f"<b>Mount the scanner so that it can be moved.</b> With its position adjusted, nine builds "
                f"in ten reach {listed(found)}."
            )
        else:
            lines.append("Adjusting the scanner's position gains little sharpness.")
    return lines


def _scanner_lines(designs: Sequence[ImagingDesign], scene: ImageScene) -> list[str]:
    """Which designs need the scanner moved, how that is done on the bench, and the light it brings."""
    figures = {
        each.letter: each.figures.scanner for each in designs if each.figures.scanner is not None
    }
    known = [each for each in designs if each.letter in figures]
    if not known:
        return []
    onto = f"the {scene.goes_onto}" if scene.is_relay else ""
    needing = [each for each in known if figures[each.letter].needs_centring]
    others = [each for each in known if each not in needing]
    lines = []
    if needing:
        gains = listed(
            [f"{each.badge} (Strehl ratio {figures[each.letter].gain:+.2f})" for each in needing]
        )
        lines.append(f"<b>The scanner must be centred in x and y</b> for {gains}.")
    if others:
        verb = "is" if len(others) == 1 else "are"
        lines.append(
            f"{listed([each.badge for each in others])} {verb} <b>as sharp with a fixed scanner</b>."
        )
    light = [each for each in known if figures[each.letter].knows_light]
    if light:
        shares = [
            f"{100.0 * figures[each.letter].light:.0f}\u00a0% for {each.badge}"
            + (
                f" (from {100.0 * figures[each.letter].light_unset:.0f}\u00a0%)"
                if figures[each.letter].is_moved
                else ""
            )
            for each in light
        ]
        how = (
            "once the scanner is set"
            if figures[light[0].letter].is_moved
            else "with the scanner fixed"
        )
        lines.append(
            f"<b>Light into {onto}</b> at the worst angle, {how}: {listed(shares)}. The Strehl ratio does "
            "not show this."
        )
    first = figures[known[0].letter]
    travels = [[travel for _what, travel in setting_steps(each, onto)] for each in figures.values()]
    steps = [
        f"{html.escape(what)} (allow \u00b1{max(each[number] for each in travels):g} mm)."
        for number, (what, _travel) in enumerate(setting_steps(first, onto))
    ]
    if steps:
        pair = (
            " With two mirrors apart, z is a compromise between them."
            if onto and first.moves == IN_XYZ
            else ""
        )
        lines.append(f"<b>To set the scanner:</b> {' '.join(steps)}{pair}")
    return lines


def _angle(angle_deg: float) -> str:
    """A scan angle with its sign, but 0 without one."""
    return "0\u00b0" if abs(angle_deg) < 0.05 else f"{angle_deg:+.1f}\u00b0"


def _light_line(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """Of relays: what a scanner off centre does to the light, which no Strehl ratio shows."""
    limits = [cost.limit for each in designs for cost in each.costs if cost.kind == "source"]
    if not scene.is_relay or not scene.aperture_mm or not limits:
        return ""
    off_mm = max(limits)
    found = []
    for each in designs:
        kept = each.light_kept(off_mm, scene.aperture_mm)
        if kept is not None and each.spread is not None and kept < 1.0 - LEAST_LIGHT:
            moved = each.spread[0] * off_mm
            found.append(
                f"{100.0 * (1.0 - kept):.0f}\u00a0% for {each.badge} (moved by {moved:.1f} mm)"
            )
    if not found:
        return ""
    return (
        f"<b>Centre the scanner:</b> {off_mm:g} mm off, it moves the beam across the {scene.goes_onto}, and the light "
        f"that misses it is lost: {listed(found)}. The Strehl ratio does not show this."
    )


def _parabolas_line(designs: Sequence[ImagingDesign]) -> str:
    """Of relays of off-axis parabolas (#631): that their figures are for one direction of the scan."""
    found = [each.badge for each in designs if any(map(is_parabola, each.state.elements))]
    if not found:
        return ""
    return (
        f"<b>{listed(found)} must be scanned in one direction only</b>, that of the scanner in front on the bench it "
        "is from, and is judged for that one: the next mirror adds the other direction behind the relay. With both "
        "scanners in front of them, off-axis parabolas may do far worse."
    )


def _symmetry_line(designs: Sequence[ImagingDesign]) -> str:
    """Of relays of which some are symmetric and some not: what the difference is good for."""
    alike = [each.badge for each in designs if each.is_symmetric]
    others = [each.badge for each in designs if not each.is_symmetric]
    if not alike or not others:
        return ""
    are, halves = ("are", "their halves") if len(others) > 1 else ("is", "its halves")
    return (
        f"<b>Symmetric or not:</b> {listed(alike)} {'are' if len(alike) > 1 else 'is'} symmetric: the second half is "
        "the first one turned round. Coma, distortion and lateral colour then cancel, but spherical aberration, "
        f"astigmatism, field curvature and axial colour double. {listed(others)} {are} non-symmetric: nothing cancels "
        f"by itself, but {halves} can correct some of each other\u2019s errors."
    )


def _count_words(designs: Sequence[ImagingDesign]) -> str:
    """How many builds there are: a design that is clearly behind has fewer."""
    counts = [len(each.figures.builds) for each in designs]
    if len(set(counts)) == 1:
        return f"{counts[0]} simulated builds" + " of each design" * (len(designs) > 1)
    each_has = ", ".join(
        f"{count} of {each.letter}" for each, count in zip(designs, counts, strict=True)
    )
    rough = "; the figures from few builds are rough" if min(counts) < FEW_BUILDS else ""
    return f"simulated builds ({each_has}{rough})"


def builds_picture(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """Every simulated build as a dot."""
    strips = []
    for each in designs:
        scanner = each.figures.scanner
        before = "No adjustment" if scanner is None else "Scanner as mounted"
        lanes = [
            Lane(before if each.figures.builds_set else "", each.figures.builds, each.reach_unset)
        ]
        if each.reach_set is not None:
            after = (
                "Scanner position adjusted"
                if scanner is None
                else f"Scanner set in {MOVES[scanner.moves]}"
            )
            lanes.append(Lane(after, each.figures.builds_set, each.reach_set))
        designed = each.designed if each.designed is not None else each.middle
        strips.append(Strip(each, designed, tuple(lanes)))
    note = f"Each dot is one simulated build, with {_set_anew(scene)} set anew. {PERFECT}"
    if any(max(each.figures.builds) > (each.designed or math.inf) for each in designs):
        note += BETTER_THAN_PERFECT
    if any(each.figures.builds_set and each.figures.scanner is None for each in designs):
        note += (
            " \u201cScanner position adjusted\u201d: the same builds with the scanner moved to within 0.1 mm of "
            "where it belongs, across and along the axis."
        )
    label = f"Strehl ratio of {_count_words(designs)}"
    return builds_strips(strips, STREHLS, label, note)


def _row(name: str, hint: str, values: Sequence[str], kind: str = "") -> str:
    small = f"<small>{html.escape(hint)}</small>" if hint else ""
    cells = "".join(f"<td>{value}</td>" for value in values)
    return f'<tr class="{kind}"><th>{html.escape(name)}{small}</th>{cells}</tr>'


def fact_rows(designs: Sequence[ImagingDesign], left_out: Sequence[str] = MADE_HERE) -> list[str]:
    """What the search says of the designs, a row for each fact that one of them has."""
    names: dict[str, None] = {}
    for each in designs:
        names.update({name: None for name, _value, _detail in each.figures.facts})
    rows = []
    for name in names:
        if name in left_out:
            continue
        found = [each.fact(name) for each in designs]
        details = {fact[1] for fact in found if fact is not None}
        shared = details.pop() if len(details) == 1 else ""
        cells = [
            "\u2013"
            if fact is None
            else html.escape(fact[0])
            + ("" if shared or not fact[1] else f"<small>{html.escape(fact[1])}</small>")
            for fact in found
        ]
        rows.append(_row(name, shared, cells))
    return rows


def _set_anew(scene: ImageScene) -> str:
    """What is set again in each build."""
    return "the space between the lenses" if scene.is_parallel else "the focus"


def figures_table(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """The figures behind the picture, and all else that the search knows."""
    if not all(each.figures.builds for each in designs):
        return table(designs, fact_rows(designs), "What the search found")
    rows = [
        _row(
            "Nine builds in ten reach",
            f"Strehl ratio, the worst {'colour' if scene.is_parallel else 'place and colour'}",
            [_strehl(each.reach) for each in designs],
            "main",
        ),
    ]
    if all(each.reach_set is not None for each in designs):
        is_set = all(each.figures.scanner is not None for each in designs)
        rows.append(
            _row(
                "\u2026 with the scanner as mounted"
                if is_set
                else "\u2026 with the scanner position adjusted",
                "",
                [
                    _strehl(each.reach_unset if is_set else each.reach_set or 0.0)
                    for each in designs
                ],
            )
        )
    rows.append(
        _row(
            "The middle build",
            "what the list of the search goes by"
            if len(designs) > 1
            else "half of the builds do better",
            [_strehl(each.middle) for each in designs],
        )
    )
    if any(each.designed is not None for each in designs):
        rows.append(
            _row(
                "Perfect alignment",
                "every part exactly in its place",
                ["\u2013" if each.designed is None else _strehl(each.designed) for each in designs],
            )
        )
    rows.append(
        _row(
            f"Builds of {SHARP:g} or more",
            "diffraction limited",
            [
                f"{100.0 * np.mean(np.array(each.judged_builds) >= SHARP):.0f}\u00a0%"
                for each in designs
            ],
        )
    )
    if any(each.is_symmetric for each in designs):
        rows.append(
            _row(
                "Symmetry",
                "is the second half the first one turned round?",
                ["symmetric" if each.is_symmetric else "non-symmetric" for each in designs],
            )
        )
    return table(designs, rows + fact_rows(designs), "Strehl ratio, and what else decides")


# ------------------------------------------------------------------ over the field


def _span(values: Sequence[np.ndarray], least: float) -> tuple[float, float]:
    """An even range about 0 that holds all of ``values``."""
    sizes = [np.nanmax(np.abs(each)) for each in values if np.isfinite(each).any()]
    most = max([least, *(1.08 * float(size) for size in sizes)])
    return -most, most


def field_charts(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """A card for each curve over the scan or the field, every design on one pair of axes."""
    cards = []
    swept = [each for each in designs if each.sweep is not None]
    if swept:
        lowest = min(float(np.nanmin(each.sweep.strehl)) for each in swept)
        chart = Chart(
            swept[0].sweep.angle_label,
            "Strehl ratio, worst colour",
            (0.0, max(float(each.sweep.angles_deg[-1]) for each in swept)),
            (max(0.0, 0.1 * math.floor(10.0 * lowest - 0.5)), 1.0),
            [
                Series(
                    each.letter,
                    each.sweep.angles_deg,
                    np.nanmin(each.sweep.strehl, axis=0),
                    each.colour,
                    marker=MARKERS[number % len(MARKERS)],
                )
                for number, each in enumerate(swept)
            ],
            [Reference(SHARP, False, palette.TEXT_SECONDARY, DASHED, 1.5, "diffraction limit")],
            name="strehl_over_field",
        )
        cards.append(
            _field_card("Sharpness", "With perfect alignment, at one focus for all", chart)
        )
    curved = [each for each in designs if each.curvature is not None]
    if curved:
        shifts = {
            each.letter: [
                one - each.curvature.axial_shift_mm
                for one in (each.curvature.tangential_shift, each.curvature.sagittal_shift)
            ]
            for each in curved
        }
        chart = Chart(
            curved[0].curvature.angle_label,
            "focus shift from the axis (mm)",
            (0.0, max(each.curvature.max_angle_deg for each in curved)),
            _span([one for pair in shifts.values() for one in pair], 0.01),
            [
                Series(f"{each.letter} {what}", each.curvature.angles, shift, each.colour, style)
                for each in curved
                for shift, what, style in zip(
                    shifts[each.letter], ("tangential", "sagittal"), ("solid", DASHED), strict=True
                )
            ],
            [Reference(0.0, False, palette.FAINT)],
            name="field_curvature",
        )
        behind = (
            "Behind the ideal lens"
            if scene.is_relay
            else "Flat is best; the gap between the two is astigmatism"
        )
        cards.append(_field_card("Field curvature", behind, chart))
    warped = [each for each in designs if each.distortion is not None and each.distortion.has_grid]
    if warped:

        def percent(each: ImagingDesign) -> np.ndarray:
            found = each.distortion
            if not found.is_angle_field:
                return found.height_distortion_percent
            return found.f_theta_percent if scene.mapping == F_THETA else found.f_tan_percent

        rule = (
            "from even in the scan angle (f-theta)"
            if scene.mapping == F_THETA
            else "from the angle growing evenly (by its tangent) behind the relay"
            if scene.is_relay
            else "from a true image"
        )
        chart = Chart(
            warped[0].distortion.curve_label,
            "distortion (%)",
            (0.0, max(float(each.distortion.curve_values[-1]) for each in warped)),
            _span([percent(each) for each in warped], 0.1),
            [
                Series(
                    each.letter,
                    each.distortion.curve_values,
                    percent(each),
                    each.colour,
                    marker=MARKERS[number % len(MARKERS)],
                )
                for number, each in enumerate(warped)
            ],
            [Reference(0.0, False, palette.FAINT)],
            name="distortion",
        )
        cards.append(_field_card("Distortion", f"How far the image is off, {rule}", chart))
    slanted = [each for each in designs if each.slants is not None]
    if slanted:
        angles = [each.slants.angles_deg[0] for each in slanted]
        chart = Chart(
            swept[0].sweep.angle_label if swept else "field angle (deg)",
            "angle at the image (\u00b0)",
            (0.0, max(float(each.slants.field_angles_deg[-1]) for each in slanted)),
            _span(angles, 0.5),
            [
                Series(
                    each.letter,
                    each.slants.field_angles_deg,
                    slant,
                    each.colour,
                    marker=MARKERS[number % len(MARKERS)],
                )
                for number, (each, slant) in enumerate(zip(slanted, angles, strict=True))
            ],
            [Reference(0.0, False, palette.FAINT)],
            name="telecentricity",
        )
        cards.append(
            _field_card(
                "Telecentricity",
                "The angle of the middle ray at the image; 0 is telecentric",
                chart,
            )
        )
    if scene.is_parallel:
        cards.append(_colours_card(designs))
    walks = [each for each in designs if each.beams is not None]
    if walks:
        chart = Chart(
            "scan angle (\u00b0)",
            "beam off the middle (mm)",
            (float(walks[0].beams.angles_deg[0]), float(walks[0].beams.angles_deg[-1])),
            _span([_walk(each) for each in walks], 0.05),
            [
                Series(
                    each.letter,
                    each.beams.angles_deg,
                    _walk(each),
                    each.colour,
                    marker=MARKERS[number % len(MARKERS)],
                )
                for number, each in enumerate(walks)
            ],
            [Reference(0.0, False, palette.FAINT)],
            name="beam_wander",
        )
        cards.append(
            _field_card(
                "Beam wander", f"On the {scene.goes_onto}, from where it is on the axis", chart
            )
        )
    return f'<div class="grid">{"".join(cards)}</div>' if cards else ""


def _field_card(title: str, subtitle: str, chart: Chart) -> str:
    return card(title, subtitle, chart_html(chart), "span-3")


def _walk(each: ImagingDesign) -> np.ndarray:
    """Along the scan, signed: how far the middle of the beam is from where it is on the axis."""
    centres = each.beams.scan_centres
    off = centres - centres[len(centres) // 2]
    along = int(np.argmax(np.nanmax(np.abs(off), axis=0)))
    return off[:, along]


def _colours_card(designs: Sequence[ImagingDesign]) -> str:
    """Of light that leaves parallel: the Strehl ratio in each colour, at the one spacing."""
    found = [(each, each.errors.at_each_colour()) for each in designs if each.errors is not None]
    if not found:
        return ""
    colours = [light.wavelength_nm for light in found[0][0].errors.lights]
    if len(colours) < 2:
        return ""
    lowest = min(min(strehls) for _each, strehls in found)
    chart = Chart(
        "wavelength (nm)",
        "Strehl ratio",
        (min(colours), max(colours)),
        (max(0.0, 0.1 * math.floor(10.0 * lowest - 0.5)), 1.0),
        [
            Series(
                each.letter, colours, strehls, each.colour, marker=MARKERS[number % len(MARKERS)]
            )
            for number, (each, strehls) in enumerate(found)
        ],
        [Reference(SHARP, False, palette.TEXT_SECONDARY, DASHED, 1.5, "diffraction limit")],
        name="strehl_by_colour",
    )
    return _field_card(
        "Sharpness in each colour", "With perfect alignment, at one spacing for all", chart
    )


def _mix(share: float) -> str:
    """A colour of the scan: from blue at one end over grey to orange at the other."""
    ends = (
        np.array([0x2F, 0x6D, 0xA8]),
        np.array([0xB8, 0xB2, 0xA6]),
        np.array([0xC8, 0x6A, 0x12]),
    )
    first, second, along = (
        (ends[0], ends[1], 2 * share) if share < 0.5 else (ends[1], ends[2], 2 * share - 1)
    )
    red, green, blue = (first + (second - first) * along).astype(int)
    return f"#{red:02x}{green:02x}{blue:02x}"


def footprints(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """The rim of the beam on the back aperture or the next mirror at each angle of the scan, a picture for each
    design, all at one scale."""
    shown = [each for each in designs if each.beams is not None]
    if not shown:
        return ""
    opening_mm = scene.aperture_mm or scene.asked_mm or 0.0
    aperture = 0.5 * opening_mm
    is_edge = (
        scene.aperture_mm is not None
    )  # of the mirror or the aperture, or only the width asked for
    wide = "opening" if is_edge else "width asked for"
    rims = [
        np.concatenate([np.stack([one.rim_x, one.rim_y], 1) for one in each.beams.scan_footprints])
        for each in shown
    ]
    reach = 1.12 * max([aperture, *(float(np.nanmax(np.abs(rim))) for rim in rims)])
    size = 300.0
    scale = size / (2.0 * reach)

    def at(value: float, sign: float = 1.0) -> str:
        return f"{0.5 * size + sign * scale * value:.1f}"

    pictures = []
    for each in shown:
        lines = []
        angles = each.beams.angles_deg
        order = sorted(range(len(angles)), key=lambda number: -abs(number - len(angles) // 2))
        for number in order:
            one = each.beams.scan_footprints[number]
            colour = _mix(number / (len(angles) - 1))
            points = " ".join(
                f"{at(x)},{at(y, -1.0)}"
                for x, y in zip(one.rim_x, one.rim_y, strict=True)
                if math.isfinite(x) and math.isfinite(y)
            )
            middle_x, middle_y = one.centre
            lines.append(
                f"<g><title>{_angle(angles[number])}</title>"
                f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="1.8"/>'
            )
            if math.isfinite(middle_x) and math.isfinite(middle_y):
                lines.append(
                    f'<circle cx="{at(middle_x)}" cy="{at(middle_y, -1.0)}" r="2.4" fill="{colour}"/>'
                )
            lines.append("</g>")
        opening = (
            f'<circle cx="{at(0.0)}" cy="{at(0.0)}" r="{aperture * scale:.1f}" fill="none" '
            f'stroke="{palette.TEXT}" stroke-width="2" stroke-dasharray="5 4"/>'
        )
        walk = np.nanmax(np.abs(_walk(each)))
        pictures.append(
            f'<figure><svg viewBox="0 0 {size:.0f} {size:.0f}" role="img" aria-label="The beam of design '
            f'{each.letter} on the {scene.goes_onto} over the scan"><rect width="100%" height="100%" '
            f'fill="{palette.PANEL}"/>{opening}{"".join(lines)}</svg><figcaption>{each.heading}'
            f'<p class="said">{_roundness(each)}; wanders {walk:.2f} mm at most, '
            f"{100.0 * walk / opening_mm:.1f}\u00a0% of the {wide}.</p></figcaption></figure>"
        )
    columns = max(len(shown), 3)
    ends = shown[0].beams.angles_deg
    key = "".join(
        f'<span><i style="background:{_mix(share)}"></i>{_angle(angle)}</span>'
        for share, angle in ((0.0, ends[0]), (0.5, 0.0), (1.0, ends[-1]))
    )
    return (
        f'<div class="fate-key">{key}</div>'
        f'<div class="maps" style="grid-template-columns:repeat({columns},minmax(0,1fr));margin-top:12px">'
        f"{''.join(pictures)}</div>"
        f'<p class="said">The rim of the beam at {SCAN_POINTS} angles of the scan, with a dot at its middle; at the '
        f"middle colour. Dashed: {_dashed_words(scene)}. The ideal lens that the image is "
        "judged with stands there. Rims that lie on one another mean that the beam only turns about that "
        "place and does not move across it.</p>"
    )


def _dashed_words(scene: ImageScene) -> str:
    if scene.aperture_mm is None:
        return f"the width asked for there, {scene.asked_mm:g} mm"
    if scene.ends_at_mirror:
        return f"the widest beam that the {scene.goes_onto} takes, {scene.aperture_mm:.3g} mm"
    return f"the {scene.goes_onto}, {scene.aperture_mm:g} mm wide"


def _roundness(each: ImagingDesign) -> str:
    """How round the beam stays, in words: its narrow over its wide side where that is worst."""
    ratios = []
    for one in each.beams.scan_footprints:
        sides = sorted((float(np.ptp(one.rim_x)), float(np.ptp(one.rim_y))))
        if math.isfinite(sides[0]) and sides[1] > 0.0:
            ratios.append(sides[0] / sides[1])
    if not ratios:
        return "Not worked out how round"
    middle = each.beams.scan_footprints[len(each.beams.scan_footprints) // 2]
    return f"{float(np.ptp(middle.rim_y)):.1f} mm wide; at worst {100.0 * min(ratios):.0f}\u00a0% as narrow as wide"


# ------------------------------------------------------------------ what has to be right


def costs_table(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """Each kind of error, and what it costs each design alone at the part that minds it most."""
    worst = {
        kind.key: [
            next((cost for cost in each.costs if cost.kind == kind.key), None) for each in designs
        ]
        for kind in KINDS
    }

    def most(costs: Sequence[Cost | None]) -> float:
        return max((cost.lost for cost in costs if cost is not None), default=0.0)

    largest = max(FULL_BAR, *map(most, worst.values()))
    rows = []
    for key in sorted(worst, key=lambda key: -most(worst[key])):
        if not any(worst[key]):
            continue
        limits = {_limit(cost) for cost in worst[key] if cost is not None}
        shared = f"\u00b1 {limits.pop()}" if len(limits) == 1 else "the maker's limit"
        cells = []
        for each, cost in zip(designs, worst[key], strict=True):
            if cost is None:
                cells.append("\u2013")
                continue
            lost = max(cost.lost, 0.0)
            text = "< 0.005" if lost < LEAST_LOSS else f"\u2212{lost:.2f}"
            which = f"<small>{html.escape(cost.part)}</small>" if cost.part else ""
            cells.append(
                f'<div class="cost" title="\u00b1 {html.escape(_limit(cost))}"><span>{html.escape(text)}{which}</span>'
                f'<i style="width:{100.0 * lost / largest:.0f}%;background:{each.colour}"></i></div>'
            )
        rows.append(_row(KIND[key].name.format(scene.source_name), shared, cells))
    return table(designs, rows, "Strehl ratio lost") + (
        '<p class="said">Each error alone, at the end of its limit and in the worse direction, with '
        f"{_set_anew(scene)} set anew and all else in its place: \u22120.05 takes 0.90 to 0.85. Of several "
        "parts, the one that minds it most is given. In the simulated builds every part has all of its "
        "errors at once, each drawn evenly within its limit.</p>"
    )


def curve_charts(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """A card for each part that matters most: the sharpness as it goes off its place, and how far it may go."""
    found = [strehls for each in designs for _at, strehls in each.curves.values() if len(strehls)]
    if not found:
        return ""
    y_range = max(0.0, 0.1 * math.floor(10.0 * min(map(np.min, found)))), 1.0
    cards = []
    for key in CURVES + MIRROR_CURVES:
        if key == "source" and scene.is_relay and scene.aperture_mm:
            cards += _light_card(designs, scene)
            continue
        shown = [each for each in designs if key in each.curves and len(each.curves[key][0])]
        if not shown:
            continue
        kind = KIND[key]
        limits = {cost.limit for each in shown for cost in each.costs if cost.kind == key}
        furthest = max(float(each.curves[key][0][-1]) for each in shown)
        chart = Chart(
            f"{'off its angle' if key in MIRROR_CURVES else 'off its place'} ({kind.unit})",
            f"Strehl ratio, worst {'colour' if scene.is_parallel else 'place'}",
            (0.0, furthest),
            y_range,
            [
                Series(
                    each.letter,
                    *each.curves[key],
                    each.colour,
                    marker=MARKERS[number % len(MARKERS)],
                )
                for number, each in enumerate(shown)
            ],
            [Reference(max(limits), True, palette.TEXT_SECONDARY, DASHED, 1.5, "limit")]
            if limits
            else [],
            name=f"off_{key}",
        )
        rooms = "".join(
            f"<span>{each.badge}{_room_words(room(*each.curves[key], LOSS), furthest, kind.unit)}</span>"
            for each in shown
        )
        cards.append(
            card(
                kind.name.format(scene.source_name),
                "" if kind.of_source else "The part that minds it most",
                f'{chart_html(chart)}<div class="rooms">To lose at most {LOSS:g}: {rooms}</div>',
                "span-3",
            )
        )
    return f'<div class="grid">{"".join(cards)}</div>'


def _light_card(designs: Sequence[ImagingDesign], scene: ImageScene) -> list[str]:
    """The light that a relay still brings into the aperture as the scanner goes off centre."""
    shown = [each for each in designs if each.spread is not None]
    limits = [cost.limit for each in shown for cost in each.costs if cost.kind == "source"]
    if not shown or not limits or not scene.aperture_mm:
        return []
    at = np.linspace(0.0, CURVE_REACH * max(limits), 21)
    kept = [
        np.array([each.light_kept(float(off), scene.aperture_mm) for off in at]) for each in shown
    ]
    chart = Chart(
        "off its place (mm)",
        f"light into the {scene.goes_onto} (%)",
        (0.0, float(at[-1])),
        (10.0 * math.floor(10.0 * min(float(one.min()) for one in kept)), 100.0),
        [
            Series(each.letter, at, 100.0 * one, each.colour, marker=MARKERS[number % len(MARKERS)])
            for number, (each, one) in enumerate(zip(shown, kept, strict=True))
        ],
        [Reference(max(limits), True, palette.TEXT_SECONDARY, DASHED, 1.5, "limit")],
        name="light_off_source",
    )
    rooms = "".join(
        f"<span>{each.badge}{_room_words(room(at, one, LIGHT_LOSS), float(at[-1]), 'mm')}</span>"
        for each, one in zip(shown, kept, strict=True)
    )
    return [
        card(
            f"{scene.source_name} off centre",
            "The light that still gets in",
            f'{chart_html(chart)}<div class="rooms">To lose at most {100.0 * LIGHT_LOSS:.0f}\u00a0%: {rooms}</div>',
            "span-3",
        )
    ]


def _room_words(found: float, reach: float, unit: str) -> str:
    if math.isinf(found):
        return f"over {reach:g} {unit}"
    return f"\u00b1 {found:.2f} {unit}"


# ------------------------------------------------------------------ what there is to build


def parts_tables(designs: Sequence[ImagingDesign], scene: ImageScene) -> str:
    """The parts of each design with the air in front of each, side by side."""
    tables = []
    for each in designs:
        rows, behind_z = [], float(each.state.source_z)
        for element in each.state.elements:
            if scene.ends_at_mirror and getattr(element, "is_ideal_thin_lens", False):
                continue  # stands there only to show the light
            name = getattr(element, "part_number", None) or element.name
            if isinstance(element, PlacedMirror):
                name = element.name or "Mirror"
            maker = getattr(element, "vendor", None) or ""
            if getattr(element, "flipped", False):
                maker = f"{maker}, turned round".lstrip(", ")
            rows.append((str(name), maker, float(element.z) - behind_z))
            behind_z = float(element.back_z)
        if not (scene.is_parallel or scene.leaves_parallel or scene.ends_at_mirror):
            rows.append(("Image plane", "", float(each.state.image_z) - behind_z))
        body = "".join(
            f"<tr><td>{html.escape(name)}<small>{html.escape(maker)}</small></td><td>{air:.2f}</td></tr>"
            for name, maker, air in rows
        )
        tables.append(
            f'<div><table class="plain-table"><thead><tr><th>{each.badge}</th><th>air in front (mm)</th></tr>'
            f"</thead><tbody>{body}</tbody></table></div>"
        )
    return (
        f'<div class="parts" style="grid-template-columns:repeat({max(len(designs), 2)},minmax(0,1fr))">'
        f"{''.join(tables)}</div>"
        '<p class="said">Along the axis, from the last surface of the part before; for the first part, from '
        f"where the light starts ({scene.source_name.lower()}).</p>"
    )


# ------------------------------------------------------------------ the page


def sections(
    designs: Sequence[ImagingDesign], scene: ImageScene, ray_diagrams: str, more: str
) -> list[tuple[str, str, str, str]]:
    """The page's sections: id, title, the reading beside it and its HTML. ``ray_diagrams`` and ``more``: the
    row of them, and those of the other plots, as HTML."""

    def stack(*cards: str) -> str:
        return f'<div class="stack">{"".join(cards)}</div>'

    if all(each.figures.builds for each in designs):
        lines = [*verdict(designs, scene), whole_bench_line(designs, scene)]
        said = "".join(f"<p>{line}</p>" for line in lines if line)
        worst = "colour" if scene.is_parallel else "place and colour"
        picture = card(
            "Sharpness, once built",
            f"Strehl ratio of {_count_words(designs)}, at the worst {worst}; 1 is perfect",
            builds_picture(designs, scene),
        )
        first = [f'<div class="card verdict">{said}</div>', picture]
    else:
        first = [f'<div class="card verdict"><p>{NO_BUILDS}</p></div>']
    found = [
        (
            "verdict",
            "Which one to build" if len(designs) > 1 else "How sharp a real one is",
            "",
            stack(*first, card("The figures", "", figures_table(designs, scene))),
        )
    ]
    over = field_charts(designs, scene)
    beams = footprints(designs, scene)
    if beams:
        beams = card(
            f"The beam on the {scene.goes_onto}", "Over the scan, with perfect alignment", beams
        )
    if beams or "card" in over:
        title = "Over the scan" if scene.is_scanned else "Over the field"
        if scene.is_parallel:
            title = "Over the colours"
        found.append(("field", title, "every part in its place", stack(beams, over)))
    if any(each.costs for each in designs):
        found.append(
            (
                "tolerances",
                "What has to be right",
                "",
                stack(
                    card(
                        "The errors assumed, and what each costs",
                        f"Limits: {scene.limits}",
                        costs_table(designs, scene),
                    ),
                    curve_charts(designs, scene),
                ),
            )
        )
    found.append(
        (
            "paths",
            "What there is to build",
            "",
            ray_diagrams + stack(card("Parts and distances", "", parts_tables(designs, scene))),
        )
    )
    if more:
        reading = "plots in a row share their scales"
        if scene.ends_at_mirror:
            reading = f"behind the ideal lens at the {scene.goes_onto}; {reading}"
        found.append(("plots", "Side by side", reading, more))
    return found


def subject_line(scene: ImageScene, has_builds: bool = True) -> str:
    """What was asked for, and how a relay is judged."""
    if scene.leaves_parallel and has_builds:
        return f"{scene.asked}. The Strehl ratio is that of the image an ideal lens makes of the parallel light."
    if not scene.is_relay:
        return f"{scene.asked}."
    the_rest = "the objective and any relay in front"
    if scene.ends_at_mirror:
        the_rest = "the scan lens and tube lens behind it"
    return (
        f"{scene.asked}. These Strehl ratios are of the relay alone: {the_rest} will change them, mostly for "
        f"the worse. The light behind a relay is parallel, so an ideal lens at the {scene.goes_onto} makes "
        "an image of it: it adds no error of its own, and the Strehl ratio, field curvature and distortion "
        "are those of the relay."
    )
