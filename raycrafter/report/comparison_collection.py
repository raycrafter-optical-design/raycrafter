"""The comparison page of a search for a tissue phantom's collection path (#609).

What such a path is for is light on a detector, so nothing here judges an image: no spot, Strehl ratio,
MTF or distortion. The page answers four questions, in this order:

1. *Which one to build?* A few sentences, each design's simulated builds on one scale, the figures.
2. *What has to be right?* The errors assumed, what each costs each design alone, and the light as the
   parts that matter most go off their places, with how much room there is.
3. *Where does the light go?* All of it accounted for, and where it lands on the detector.
4. *What is there to build?* The paths at one scale, and every part with its distance to the next.

Everything is worked out again from the designs with what the search was asked for (its
``CollectionScene``), by ``core.collection_builds``, whose draws are fixed: so the figures are those of
the search window's list. Designs of searches from before there were builds get them too. It has no Qt
code.
"""

from __future__ import annotations

import html
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from raycrafter import palette
from raycrafter.core.collection_build_errors import KIND, KINDS, errors_in_words
from raycrafter.core.collection_builds import (
    BUILDS,
    CUT,
    FEW_POINTS,
    LANDS,
    LOST_IN_GLASS,
    MISSES,
    TRAVEL_MM,
    BuildablePath,
    Builds,
    Fate,
    Loss,
    curve,
    cut_most_by,
    one_at_a_time,
    room,
    simulated,
    where_light_goes,
)
from raycrafter.core.collection_phantom import (
    CENTRE,
    EDGE,
    PhantomSource,
    bench_of,
    figure_rays_from,
)
from raycrafter.core.collection_scene import CollectionScene
from raycrafter.core.collection_trace import _through_window
from raycrafter.core.face_reflection import ASSUMED
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.state import OpticalState, PlacedCubeSection, PlacedMirror
from raycrafter.lenscatalog.catalog import UNCOATED
from raycrafter.report.charts import DASHED, MARKERS, Chart, Reference, Series, chart_html

MOST_THREADS = 4
ALIKE = 0.01  # designs closer than this once built are called equally good: 1 point
WORTH_SAYING = 0.02  # what setting the detector by hand must gain to be advised
# Of ``KINDS``: the title of its chart, how far it goes (mm), and whether it has two ways
CURVES = (
    ("objective_mm", "Objective off centre", 2.0, False),
    ("detector_mm", "Detector off centre", 1.5, False),
    ("detector_along_mm", "Detector along the axis", 2.0, True),
    ("lens_along_mm", "Last lens along the axis", 2.0, True),
)
CURVE_STEPS = 9  # to one side
# Told apart by colour-blind readers too (the dataviz checks); every share is also in the table
FATE_COLOURS = {LANDS: "#3478a8", LOST_IN_GLASS: "#d08a10", MISSES: "#a83a5e", CUT: "#6a50b8"}
BESIDE_COLOUR = "#857a68"  # a quiet grey: what no lens behind it can change
MAP_BINS, MAP_REACH = 44, 1.9  # of the landing maps: tiles across, half widths of the detector

STYLE = """
header { margin-bottom: 26px; }
.verdict { font-size: 17px; line-height: 1.6; }
.verdict p { margin: 0 0 8px; max-width: 64em; } .verdict p:last-child { margin: 0; }
.verdict .badge { margin-right: 0; vertical-align: -4px; }
.badge { display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px;
  border-radius: 50%; color: #fff; font-size: 12px; font-weight: 700; margin-right: 7px; flex: none; }
.stack { display: grid; gap: 20px; grid-template-columns: minmax(0, 1fr); }
.plain-table { width: 100%; border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }
.plain-table th, .plain-table td { padding: 8px 12px 8px 0; border-bottom: 1px solid var(--faint);
  text-align: left; vertical-align: top; }
.plain-table thead th { font-size: 13px; color: var(--text); border-bottom: 1px solid var(--line-strong); }
.plain-table tbody th { font-weight: 500; color: var(--text-2); }
.plain-table small { display: block; color: var(--muted); font-weight: 400; font-size: 12px; }
.plain-table tr.main td { font-size: 20px; font-weight: 650; }
.plain-table tr.main th, .plain-table tr.strong th, .plain-table tr.strong td { font-weight: 650; color: var(--text); }
.head-name { display: flex; align-items: flex-start; overflow-wrap: anywhere; }
.cost { display: grid; grid-template-columns: 5.2em 1fr; align-items: start; gap: 8px; }
.cost i { display: block; height: 12px; margin-top: 5px; border-radius: 0 4px 4px 0; min-width: 1px; }
.fate-row { display: grid; grid-template-columns: 250px 1fr; gap: 14px; align-items: center;
  margin: 12px 0; font-size: 13px; }
.fate-bar { display: flex; gap: 2px; height: 28px; }
.fate-bar span { border-radius: 4px; color: #fff; font-size: 12px; font-weight: 600; line-height: 28px;
  text-indent: 7px; white-space: nowrap; min-width: 2px; }
.fate-key { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; }
.fate-key i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px;
  vertical-align: -1px; }
.maps, .parts { display: grid; gap: 20px; align-items: start; }
.maps figure { margin: 0; } .maps figcaption { font-size: 13px; margin-top: 6px; }
.card p.said { font-size: 13px; color: var(--muted); margin: 10px 0 0; }
.rooms { display: flex; flex-wrap: wrap; gap: 6px 18px; align-items: center; font-size: 13px; margin-top: 8px; }
.rooms > span { display: inline-flex; align-items: center; }
.scroll { overflow-x: auto; }
.parts td:last-child, .parts th:last-child { text-align: right; padding-right: 0; }
@media (max-width: 960px) { .fate-row { grid-template-columns: 1fr; gap: 4px; }
  .maps, .parts { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; } }
"""


@dataclass(frozen=True)
class CollectionDesign:
    """One design with all that the page says of it."""

    name: str
    note: str
    letter: str
    colour: str
    path: BuildablePath
    builds: Builds
    losses: list[Loss]
    fates: list[Fate]
    curves: dict[str, tuple[np.ndarray, np.ndarray]]

    @property
    def badge(self) -> str:
        """Its letter in its colour, as HTML."""
        return f'<span class="badge" style="background:{self.colour}">{self.letter}</span>'

    @property
    def heading(self) -> str:
        """Its letter and name, as HTML."""
        return f'<span class="head-name">{self.badge}<span>{html.escape(self.name)}</span></span>'

    @property
    def without_losses(self) -> float:
        """The share that would land if glass and coatings took nothing."""
        return sum(fate.share for fate in self.fates if fate.key in (LANDS, LOST_IN_GLASS))

    @property
    def worst(self) -> Loss:
        """The error that costs the most alone."""
        return self.losses[0]


def study(
    names: Sequence[tuple[str, str]], states: Sequence[OpticalState], scene: CollectionScene
) -> list[CollectionDesign]:
    """Work out everything that the page says of these designs; ``names``: name and note of each."""
    threads = max(1, min(MOST_THREADS, (os.cpu_count() or 2) // 2))
    studied = []
    for number, ((name, note), state) in enumerate(zip(names, states, strict=True)):
        path = BuildablePath(state, scene)
        curves = {}
        for kind, _title, reach, both_ways in CURVES:
            reach = max(reach, 1.25 * getattr(scene.build_errors, kind))
            steps = 2 * CURVE_STEPS - 1 if both_ways else CURVE_STEPS
            at = np.linspace(-reach if both_ways else 0.0, reach, steps)
            curves[kind] = at, curve(path, kind, at)
        studied.append(
            CollectionDesign(
                name,
                note,
                chr(ord("A") + number % 26),
                palette.design_colour(number),
                path,
                simulated(path, scene.build_errors, threads=threads),
                one_at_a_time(path, scene.build_errors),
                where_light_goes(path),
                curves,
            )
        )
    return studied


def _percent(share: float, decimals: int = 0) -> str:
    return f"{100.0 * share:.{decimals}f}\u00a0%"


def _points(share: float) -> str:
    """A loss, in per cent of all the light: 2 % takes 89 % to 87 %."""
    return _percent(max(share, 0.0), 1)


def _listed(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


# ------------------------------------------------------------------ which one to build

_HOW = {
    "objective_mm": "{} off centre",
    "detector_mm": "{} off centre",
    "detector_along_mm": "{} off along the axis",
    "lens_mm": "{} off centre",
    "lens_along_mm": "{} off along the axis",
    "tilt_arcmin": "tilted by {}",
    "focal_percent": "{} off in focal length",
}


def _in_words(loss: Loss, scene: CollectionScene) -> str:
    """An error at its limit: "its detector 0.5 mm off centre"."""
    kind = KIND[loss.kind]
    off = _HOW[loss.kind].format(f"{getattr(scene.build_errors, loss.kind):g}{kind.unit}")
    number = f" ({loss.part_number})" if loss.part_number else ""
    return html.escape(f"{loss.part.lower()}{number} {off}")


def verdict(designs: Sequence[CollectionDesign], scene: CollectionScene) -> list[str]:
    """What to take from the page, as sentences (HTML)."""
    ordered = sorted(designs, key=lambda each: -each.builds.at_least)
    best = ordered[0]
    alike = [each for each in ordered if best.builds.at_least - each.builds.at_least < ALIKE]
    behind = [each for each in ordered if each not in alike]
    against = ""
    if behind:
        reach = [f"{_percent(each.builds.at_least)} for {each.badge}" for each in behind]
        against = f", against {_listed(reach)}"
    if len(alike) > 1:
        lines = [
            f"{_listed([each.badge for each in alike])} are <b>equally good once built</b>: in nine "
            f"builds of ten at least {_percent(alike[-1].builds.at_least)} of the light lands on the "
            f"detector{against}."
        ]
    else:
        lines = [
            f"{best.badge} <b>delivers the most once built</b>: in nine builds of ten at least "
            f"<b>{_percent(best.builds.at_least)}</b> of the light lands on the detector{against}."
        ]
    hidden = [
        each
        for each in behind
        if each.builds.designed > best.builds.designed - ALIKE
        and best.builds.at_least - each.builds.at_least >= WORTH_SAYING
    ]
    if hidden:
        many = len(hidden) > 1
        lines.append(
            f"With every part in its place {_listed([each.badge for each in hidden])} "
            f"{'look' if many else 'looks'} as good "
            f"({_listed([_percent(each.builds.designed) for each in hidden])}, and {best.badge} "
            f"{_percent(best.builds.designed)}), but {'lose' if many else 'loses'} more when a part is "
            "off its place."
        )
    minds = [
        f"{each.badge} {_in_words(each.worst, scene)} (\u2212{_points(each.worst.lost)})"
        for each in designs
    ]
    lines.append(f"The one error that costs the most: {'; '.join(minds)}.")
    gains = [each.builds.adjusted_at_least - each.builds.at_least for each in designs]
    if max(gains) >= WORTH_SAYING:
        reach = [f"{_percent(each.builds.adjusted_at_least)} for {each.badge}" for each in designs]
        lines.append(
            "<b>If the detector can be adjusted</b> in x, y and z for the most signal, "
            f"nine builds in ten reach {_listed(reach)}.{_lead_once_set(designs, alike)}"
        )
    return lines


def _lead_once_set(designs: Sequence[CollectionDesign], alike: Sequence[CollectionDesign]) -> str:
    """That others lead once the detector is set, where they do: the choice is then another."""
    most = max(each.builds.adjusted_at_least for each in designs)
    lead = [each for each in designs if most - each.builds.adjusted_at_least < ALIKE]
    if any(each in alike for each in lead):
        return ""
    leads = "lead" if len(lead) > 1 else "leads"
    return f" <b>Then {_listed([each.badge for each in lead])} {leads}.</b>"


def _symbols_key(right: float) -> str:
    """What the ring and the bar are, at the top right of ``builds_picture``."""
    bar_x, ring_x = right - 172.0, right - 310.0
    return (
        f'<g fill="{palette.TEXT}"><circle cx="{ring_x}" cy="14" r="6" fill="{palette.PAPER}" '
        f'stroke="{palette.TEXT}" stroke-width="2"/><text x="{ring_x + 13}" y="18.5">as designed</text>'
        f'<line x1="{bar_x}" x2="{bar_x}" y1="3" y2="25" stroke="{palette.TEXT}" stroke-width="3"/>'
        f'<text x="{bar_x + 10}" y="18.5">nine builds in ten reach this</text></g>'
    )


def builds_picture(designs: Sequence[CollectionDesign]) -> str:
    """Every simulated build as a dot, two lanes to a design, as SVG."""
    width, left, right, lane, gap, top = 1120, 210, 24, 32, 22, 48
    row = 2 * lane + gap
    height = top + len(designs) * row + 26
    placed = [share for each in designs for share in each.builds.as_placed]
    low = 5.0 * math.floor(20.0 * float(np.quantile(placed, 0.005)))
    high = min(100.0, 5.0 * math.ceil(20.0 * max(max(each.builds.adjusted) for each in designs)))
    low = max(0.0, min(low, high - 10.0))

    def across(share: float) -> float:
        inside = min(max((100.0 * share - low) / (high - low), 0.0), 1.0)
        return left + inside * (width - left - right)

    step = 5 if high - low <= 45 else 10
    drawn = []
    for tick in np.arange(math.ceil(low / step) * step, high + 0.1, step):
        x = across(tick / 100.0)
        drawn.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 10}" y2="{height - 26}" '
            f'stroke="{palette.TABLE_RULE}"/><text x="{x:.1f}" y="{height - 8}" text-anchor="middle" '
            f'fill="{palette.TEXT_SECONDARY}">{tick:.0f} %</text>'
        )
    drawn.append(_symbols_key(width - right))
    jitter = np.random.default_rng(1).uniform(-9.0, 9.0, BUILDS)
    for number, each in enumerate(designs):
        first_y = top + number * row + 0.5 * lane
        drawn.append(
            f'<circle cx="13" cy="{first_y + 16:.1f}" r="12" fill="{each.colour}"/>'
            f'<text x="13" y="{first_y + 20.5:.1f}" text-anchor="middle" fill="#fff" '
            f'font-weight="700">{each.letter}</text>'
        )
        lanes = (
            ("No adjustment", each.builds.as_placed, each.builds.at_least),
            ("Adjusting detector x/y/z", each.builds.adjusted, each.builds.adjusted_at_least),
        )
        for which, (words, shares, reach) in enumerate(lanes):
            y = first_y + which * lane
            drawn.append(
                f'<text x="{left - 16}" y="{y + 4.5:.1f}" text-anchor="end" '
                f'fill="{palette.TEXT}">{words}</text>'
            )
            drawn += [
                f'<circle cx="{across(share):.1f}" cy="{y + off:.1f}" r="2.6" fill="{each.colour}" '
                'fill-opacity="0.35"/>'
                for share, off in zip(shares, jitter, strict=False)
            ]
            x = across(reach)
            title = f"{each.letter}, {words}: nine builds in ten reach {100.0 * reach:.1f} %"
            ends = f'x1="{x:.1f}" x2="{x:.1f}" y1="{y - 13:.1f}" y2="{y + 13:.1f}"'
            drawn.append(
                f'<g><title>{title}</title><line {ends} stroke="{palette.PAPER}" stroke-width="7"/>'
                f'<line {ends} stroke="{palette.TEXT}" stroke-width="3"/>'
                f'<text x="{x - 8:.1f}" y="{y + 5:.1f}" text-anchor="end" font-weight="700" '
                f'font-size="15" fill="{palette.TEXT}" stroke="{palette.PAPER}" stroke-width="5" '
                f'paint-order="stroke">{100.0 * reach:.0f} %</text></g>'
            )
        x = across(each.builds.designed)
        drawn.append(
            f"<g><title>{each.letter} as designed: {100.0 * each.builds.designed:.1f} %</title>"
            f'<circle cx="{x:.1f}" cy="{first_y:.1f}" r="6" fill="{palette.PAPER}" '
            f'stroke="{palette.TEXT}" stroke-width="2"/></g>'
        )
    return (
        f'<div class="scroll"><svg viewBox="0 0 {width} {height}" role="img" style="min-width:680px" '
        f'font-size="13" aria-label="Light on the detector in {BUILDS} simulated builds of each design">'
        f"{''.join(drawn)}</svg></div>"
        '<p class="said">Each dot is one simulated build. As designed: with every part in its place. '
        f"\u201cAdjusting detector x/y/z\u201d: the same builds with the detector moved, by up to {TRAVEL_MM:g} mm "
        "along x, y and z, to where most light lands.</p>"
    )


def _card(title: str, subtitle: str, body: str, span: str = "") -> str:
    sub = f'<p class="sub">{html.escape(subtitle)}</p>' if subtitle else ""
    return (
        f'<div class="card {span}"><div class="card-head"><div><h2>{html.escape(title)}</h2>{sub}</div>'
        f"</div>{body}</div>"
    )


def _table(designs: Sequence[CollectionDesign], rows: Sequence[str], first: str = "") -> str:
    """A table with a column for each design; ``rows`` are HTML."""
    heads = "".join(f"<th>{each.heading}</th>" for each in designs)
    column = f'<col style="width:{76 / len(designs):.1f}%">'
    return (
        f'<div class="scroll"><table class="plain-table"><colgroup><col>{column * len(designs)}</colgroup>'
        f"<thead><tr><th>{html.escape(first)}</th>{heads}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def figures_table(designs: Sequence[CollectionDesign], scene: CollectionScene) -> str:
    """The figures behind the picture, those that matter most first."""
    source = scene.source

    def row(name: str, hint: str, values: Sequence[str], kind: str = "") -> str:
        cells = "".join(f"<td>{value}</td>" for value in values)
        small = f"<small>{html.escape(hint)}</small>" if hint else ""
        return f'<tr class="{kind}"><th>{html.escape(name)}{small}</th>{cells}</tr>'

    def from_place(each: CollectionDesign, place: str) -> str:
        assert isinstance(source, PhantomSource)
        among = figure_rays_from(source, place)
        return _percent(each.path.whole.score(each.path.detector, among=among))

    rows = [
        row(
            "Nine builds in ten reach",
            "no adjustment",
            [_percent(each.builds.at_least) for each in designs],
            "main",
        ),
        row(
            "\u2026 adjusting detector x/y/z",
            "moved to where most light lands",
            [_percent(each.builds.adjusted_at_least) for each in designs],
        ),
        row(
            "As designed",
            "every part in its place",
            [_percent(each.builds.designed, 1) for each in designs],
        ),
        row(
            "\u2026 without transmission losses",
            "what the choice and the places of the lenses decide",
            [_percent(each.without_losses, 1) for each in designs],
            "strong",
        ),
        row(
            "Length",
            f"{scene.source_name} to detector",
            [f"{each.path.state.image_z - each.path.start_z:.0f} mm" for each in designs],
        ),
        row("Lenses", "", [str(len(each.path.lenses)) for each in designs]),
    ]
    if scene.from_objective:  # a guide has no scanned field
        rows.insert(
            4,
            row(
                "\u2026 from the centre and from the edge of the field",
                "of what the objective collects from there",
                [f"{from_place(each, CENTRE)} and {from_place(each, EDGE)}" for each in designs],
            ),
        )
    return _table(designs, rows, "Share of the light, with transmission losses")


# ------------------------------------------------------------------ what has to be right


def costs_table(designs: Sequence[CollectionDesign], scene: CollectionScene) -> str:
    """Each error assumed, and what it costs each design alone, as a number and a bar."""
    worst: dict[str, list[Loss | None]] = {
        kind.key: [
            next((loss for loss in each.losses if loss.kind == kind.key), None) for each in designs
        ]
        for kind in KINDS
    }  # the losses are in order, the most first

    def most(losses: Sequence[Loss | None]) -> float:
        return max((loss.lost for loss in losses if loss is not None), default=0.0)

    largest = max(max(map(most, worst.values())), 1e-6)
    rows = []
    for key in sorted(worst, key=lambda key: -most(worst[key])):
        cells = []
        for each, loss in zip(designs, worst[key], strict=True):
            if loss is None:
                cells.append("<td>\u2013</td>")
                continue
            lost = 100.0 * max(loss.lost, 0.0)
            text = "< 0.1\u00a0%" if lost < 0.05 else f"\u2212{lost:.1f}\u00a0%"
            which = f"<small>{html.escape(loss.part)}</small>" if loss.part_number else ""
            cells.append(
                f'<td title="{html.escape(f"{loss.part} {loss.part_number}")}"><div class="cost">'
                f"<span>{html.escape(text)}{which}</span>"
                f'<i style="width:{lost / largest:.0f}%;background:{each.colour}"></i></div></td>'
            )
        kind = KIND[key]
        limit = kind.text(getattr(scene.build_errors, key))
        rows.append(
            f"<tr><th>{kind.name_for(scene.source_name)}<small>{limit}</small></th>{''.join(cells)}</tr>"
        )
    return _table(designs, rows, "Light lost") + (
        f'<p class="said">Per cent of all the light that leaves the {scene.source_name}: \u22122\u00a0% takes '
        "89\u00a0% on the detector to 87\u00a0%. Each error alone, at the end of its limit and in the worse direction, "
        "with all else in its place. Of several lenses, the one that minds it most is given. In the simulated "
        "builds every part has all of its errors at once, each drawn evenly within its limit; those "
        "across the axis and the tilts in x and in y each.</p>"
    )


def _room_words(found: float, reach_mm: float) -> str:
    if math.isinf(found):
        return f"over {reach_mm:g} mm"
    return f"\u00b1 {found:.{2 if found < 0.095 else 1}f} mm"


def curve_charts(designs: Sequence[CollectionDesign], scene: CollectionScene) -> str:
    """A card for each part that matters most: the light as it goes off its place, and how far it may
    go."""
    found = [
        100.0 * float(e) for each in designs for _at, shares in each.curves.values() for e in shares
    ]
    y_range = 10.0 * math.floor(min(found) / 10.0), min(100.0, max(found) + 2.0)
    cards = []
    for kind, title, _reach, both_ways in CURVES:
        title = title.replace("Objective", scene.source_name.capitalize())
        limit = getattr(scene.build_errors, kind)
        at = designs[0].curves[kind][0]
        series = [
            Series(
                each.letter,
                list(at),
                list(100.0 * each.curves[kind][1]),
                each.colour,
                marker=MARKERS[number % len(MARKERS)],
            )
            for number, each in enumerate(designs)
        ]
        ends = [limit, -limit] if both_ways else [limit]
        lines = [
            Reference(end, True, palette.TEXT_SECONDARY, DASHED, 1.5, "" if number else "limit")
            for number, end in enumerate(ends)
        ]
        chart = Chart(
            f"off its place (mm); below 0 is towards the {scene.source_name}"
            if both_ways
            else "off centre (mm)",
            "light on the detector (%)",
            (float(at[0]), float(at[-1])),
            y_range,
            series,
            lines,
            name=f"collection_{kind}",
        )
        rooms = "".join(
            f"<span>{each.badge}"
            f"{_room_words(room(*each.curves[kind], each.builds.designed), float(at[-1]))}</span>"
            for each in designs
        )
        most = f'<div class="rooms">To lose at most {100.0 * FEW_POINTS:.0f}\u00a0%: {rooms}</div>'
        cards.append(_card(title, "", chart_html(chart) + most, "span-3"))
    return f'<div class="grid">{"".join(cards)}</div>'


# ------------------------------------------------------------------ where the light goes


def fates_picture(designs: Sequence[CollectionDesign]) -> str:
    """All of the light by where it ends: a bar for each design, and the shares in a table."""
    fates = designs[0].fates
    colours = [FATE_COLOURS.get(fate.key, BESIDE_COLOUR) for fate in fates]
    key = "".join(
        f'<span><i style="background:{colour}"></i>{html.escape(fate.what)}</span>'
        for fate, colour in zip(fates, colours, strict=True)
    )
    bars = []
    for each in designs:
        parts = "".join(
            f'<span style="flex:{max(fate.share, 0.0):.5f} 0 0;background:{colour}" '
            f'title="{html.escape(fate.what)}: {100.0 * fate.share:.1f} %">'
            + (f"{100.0 * fate.share:.0f} %" if fate.share >= 0.05 else "")
            + "</span>"
            for fate, colour in zip(each.fates, colours, strict=True)
        )
        bars.append(
            f'<div class="fate-row"><div>{each.heading}</div><div class="fate-bar">{parts}</div></div>'
        )
    rows = []
    for number, fate in enumerate(fates):
        cells = []
        for each in designs:
            most_by = ""
            if fate.key == CUT:
                name, share = cut_most_by(each.path)
                if name:
                    most_by = f"<small>most by {html.escape(name)}: {_percent(share, 1)}</small>"
            cells.append(f"<td>{_percent(each.fates[number].share, 1)}{most_by}</td>")
        rows.append(f"<tr><th>{html.escape(fate.what)}</th>{''.join(cells)}</tr>")
    return f'<div class="fate-key">{key}</div>{"".join(bars)}{_table(designs, rows)}'


def landing_maps(designs: Sequence[CollectionDesign]) -> str:
    """Where the light lands on the detector's plane, a map for each design, all at one scale."""
    half_x, half_y, is_square = (float(each) for each in designs[0].path.detector[:3])
    reach = MAP_REACH * max(half_x, half_y)
    edges = np.linspace(-reach, reach, MAP_BINS + 1)
    grids = []
    for each in designs:
        whole = each.path.whole
        weight = whole.weight[ASSUMED]
        lands = np.array(
            [
                _through_window(each.path.detector, *ray)
                for ray in zip(whole.x, whole.y, whole.slope_x, whole.slope_y)
            ]
        )
        grid = np.histogram2d(lands[:, 0], lands[:, 1], bins=(edges, edges), weights=weight)[0]
        grids.append(grid / len(whole.x))
    most = max(float(grid.max()) for grid in grids) or 1.0
    size = 240.0
    tile, scale = size / MAP_BINS, size / (2.0 * reach)
    middle = 0.5 * size
    if is_square:
        shape = (
            f'<rect x="{middle - half_x * scale:.1f}" y="{middle - half_y * scale:.1f}" '
            f'width="{2 * half_x * scale:.1f}" height="{2 * half_y * scale:.1f}"'
        )
        words = f"{2 * half_x:g} \u00d7 {2 * half_y:g} mm"
    else:
        shape = f'<circle cx="{middle}" cy="{middle}" r="{half_x * scale:.1f}"'
        words = f"{2 * half_x:g} mm wide"
    outline = f'{shape} fill="none" stroke="{palette.TEXT}" stroke-width="1.6"/>'
    maps = []
    for each, grid in zip(designs, grids, strict=True):
        tiles = "".join(
            f'<rect x="{column * tile:.2f}" y="{size - (line + 1) * tile:.2f}" '
            f'width="{tile + 0.15:.2f}" height="{tile + 0.15:.2f}" '
            f'fill-opacity="{math.sqrt(grid[column, line] / most):.2f}"/>'
            for column in range(MAP_BINS)
            for line in range(MAP_BINS)
            if grid[column, line] > 0.0004 * most
        )
        maps.append(
            f'<figure><svg viewBox="0 0 {size:.0f} {size:.0f}" role="img" '
            f'aria-label="Where the light of design {each.letter} lands">'
            f'<rect width="100%" height="100%" fill="{palette.PANEL}"/>'
            f'<g fill="{FATE_COLOURS[LANDS]}">{tiles}</g>{outline}</svg>'
            f"<figcaption>{each.heading}</figcaption></figure>"
        )
    columns = max(len(designs), 3)
    return (
        f'<div class="maps" style="grid-template-columns:repeat({columns},minmax(0,1fr))">'
        f"{''.join(maps)}</div>"
        f'<p class="said">Outline: the active area, {words}. Light close to it is what a detector off its '
        "place loses first. Darker is more light, on one scale for all (its square root, so that faint "
        "light shows).</p>"
    )


# ------------------------------------------------------------------ what there is to build


def parts_of(path: BuildablePath) -> list[tuple[str, str, float]]:
    """Every part behind the objective or the guide in order: what it is, its maker, and the air in front of it (mm);
    the detector last. A cage cube is one part, with the mirror in it."""
    state = path.state
    found: list[tuple[str, str, float]] = []
    behind_z, cube = path.start_z, None
    for place in range(path.last + 1, len(state.elements)):
        each = state.elements[place]
        if cube is not None and each.assembly_id == cube:
            behind_z = float(each.back_z)
            continue
        cube = each.assembly_id if isinstance(each, PlacedCubeSection) else None
        name = getattr(each, "part_number", None) or each.name
        instrument = None if cube is None else state.instruments.get(cube)
        if instrument is not None:
            name = str(instrument.inputs.get("part", name))
        elif isinstance(each, PlacedMirror):
            name = each.name or "Mirror"
        elif place in path.lenses:
            name = f"{name} (lens {path.lenses.index(place) + 1})"
        found.append((name, getattr(each, "vendor", None) or "", float(each.z - behind_z)))
        behind_z = float(each.back_z)
    window = "with its window in front" if path.has_window else ""
    found.append(("Detector", window, float(state.image_z - behind_z)))
    return found


def _housing_words(path: BuildablePath) -> str:
    """That the detector's housing does not fit behind the last part, where it does not."""
    if path.free_mm >= 0.0:
        return ""
    return (
        f'<p class="said"><b>The detector\'s housing does not fit:</b> it lacks {-path.free_mm:.1f} mm '
        "behind the last part.</p>"
    )


def parts_tables(designs: Sequence[CollectionDesign], source_name: str) -> str:
    """The parts of each design with the air in front of each, side by side."""
    tables = []
    for each in designs:
        rows = "".join(
            f"<tr><td>{html.escape(name)}<small>{html.escape(maker)}</small></td><td>{air:.1f}</td></tr>"
            for name, maker, air in parts_of(each.path)
        )
        tables.append(
            f'<div><table class="plain-table"><thead><tr><th>{each.badge}</th><th>air in front (mm)</th></tr>'
            f"</thead><tbody>{rows}</tbody></table>{_housing_words(each.path)}</div>"
        )
    columns = max(len(designs), 2)
    return (
        f'<div class="parts" style="grid-template-columns:repeat({columns},minmax(0,1fr))">'
        f"{''.join(tables)}</div>"
        '<p class="said">Along the axis, from the last surface of the part before; for the first part, '
        f"from the {'back of the objective' if source_name == 'objective' else 'end of the guide'}.</p>"
    )


# ------------------------------------------------------------------ the page


def _window_words(scene: CollectionScene) -> str:
    """The detector's own window, which every design has."""
    part = scene.detector.part
    if part is None or part.window is None:
        return ""
    window = part.window
    coated = "uncoated" if window.coating == UNCOATED else f"{window.coating} coated"
    return f" behind its window ({window.material}, {window.thickness_mm:g} mm, {coated})"


def subject_line(scene: CollectionScene) -> str:
    """What the light is and where it goes, in a sentence or two."""
    source = scene.source
    detector = scene.detector.part_number or (
        "a detector of your own" if scene.detector.numerical_aperture is None else "a light guide"
    )
    if isinstance(source, PhantomSource):
        phantom, emitter = design_phantom(bench_of(source))
        light = (
            f"Light of {phantom.wavelength_nm:g} nm from {emitter.depth_um:g} \u00b5m deep in tissue, "
            f"over a field {source.field_width_mm:g} mm wide"
        )
    else:
        colours = [f"{each:g}" for each in scene.wavelengths_nm]
        light = (
            f"Light of {_listed(colours)} nm from a guide {source.diameter_mm:g} mm wide with an NA of "
            f"{source.numerical_aperture:g}"
        )
    return (
        f"{light}, onto {detector}{_window_words(scene)}. Every share is of the light that leaves the "
        f"{scene.source_name}, with the transmission losses (reflection and absorption in glass and "
        "coatings) behind it taken off."
    )


def sections(
    designs: Sequence[CollectionDesign], scene: CollectionScene, ray_diagrams: str
) -> list[tuple[str, str, str, str]]:
    """The page's sections: id, title, the reading beside it and its HTML. ``ray_diagrams``: the row of
    them, as HTML."""
    if scene.detector.numerical_aperture is not None:
        plain = replace(scene, detector=replace(scene.detector, numerical_aperture=None))
        return [
            (key, title, reading, body.replace("detector", "guide").replace("Detector", "Guide"))
            for key, title, reading, body in sections(designs, plain, ray_diagrams)
        ]
    said = "".join(f"<p>{line}</p>" for line in verdict(designs, scene))

    def stack(*cards: str) -> str:
        return f'<div class="stack">{"".join(cards)}</div>'

    return [
        (
            "verdict",
            "Which one to build",
            "",
            stack(
                f'<div class="card verdict">{said}</div>',
                _card(
                    "Light on the detector, once built",
                    f"{BUILDS} simulated builds of each design, with transmission losses",
                    builds_picture(designs),
                ),
                _card("The figures", "", figures_table(designs, scene)),
            ),
        ),
        (
            "tolerances",
            "What has to be right",
            "",
            stack(
                _card(
                    "The errors assumed, and what each costs",
                    f"Limits: {errors_in_words(scene.build_errors, source=scene.source_name)}",
                    costs_table(designs, scene),
                ),
                curve_charts(designs, scene),
            ),
        ),
        (
            "light",
            "Where the light goes",
            "every part in its place",
            stack(
                _card("All of the light", "", fates_picture(designs)),
                _card("On the detector", "", landing_maps(designs)),
            ),
        ),
        (
            "paths",
            "What there is to build",
            "",
            ray_diagrams
            + stack(_card("Parts and distances", "", parts_tables(designs, scene.source_name))),
        ),
    ]


def footer(scene: CollectionScene) -> str:
    """What the figures leave out."""
    own = " The objective's own losses are left out." if scene.from_objective else ""
    return (
        "Not in the simulated builds: windows, irises and the walls of cubes off their places, a tilted "
        f"{scene.source_name} or detector, wedged glass, and dirt. Light outside a lens's stated clear "
        f"aperture is not counted, as a mount may block it.{own}"
    )
