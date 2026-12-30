"""What the comparison pages of the searches share (#619, #622): a design's letter and colour, the cards and
tables, and the picture of all simulated builds (``builds_strips``)."""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from raycrafter import palette

STYLE = """
header { margin-bottom: 26px; }
.verdict { font-size: 17px; line-height: 1.6; }
.verdict p { margin: 0 0 8px; max-width: 64em; } .verdict p:last-child { margin: 0; }
.verdict .badge { margin-right: 0; vertical-align: 1px; }
.badge { display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px;
  border-radius: 50%; color: #fff; font-size: 12px; font-weight: 700; margin-right: 7px; flex: none; }
.compare + .stack { margin-top: 20px; }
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


PERFECT = "Perfect alignment: every part exactly in its place and as its maker specifies."


@dataclass(frozen=True)
class Lettered:
    """A design of the page, by its letter and colour."""

    name: str
    note: str
    letter: str
    colour: str

    @property
    def badge(self) -> str:
        """Its letter in its colour, as HTML."""
        return f'<span class="badge" style="background:{self.colour}">{self.letter}</span>'

    @property
    def heading(self) -> str:
        """Its letter and name, as HTML."""
        return f'<span class="head-name">{self.badge}<span>{html.escape(self.name)}</span></span>'


def listed(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def card(title: str, subtitle: str, body: str, span: str = "") -> str:
    sub = f'<p class="sub">{html.escape(subtitle)}</p>' if subtitle else ""
    return (
        f'<div class="card {span}"><div class="card-head"><div><h2>{html.escape(title)}</h2>{sub}</div>'
        f"</div>{body}</div>"
    )


def table(designs: Sequence[Lettered], rows: Sequence[str], first: str = "") -> str:
    """A table with a column for each design; ``rows`` are HTML."""
    heads = "".join(f"<th>{each.heading}</th>" for each in designs)
    column = f'<col style="width:{76 / len(designs):.1f}%">'
    return (
        f'<div class="scroll"><table class="plain-table"><colgroup><col>{column * len(designs)}</colgroup>'
        f"<thead><tr><th>{html.escape(first)}</th>{heads}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


@dataclass(frozen=True)
class Scale:
    """How a figure of the builds is drawn and said.

    Attributes
    ----------
    text : callable
        The figure as it is read.
    step : float
        Between two ticks; twice that where the scale is long.
    reached : str
        What the upright bar is.
    says : str
        The same for the bar's own words.
    """

    text: Callable[[float], str]
    step: float
    reached: str
    says: str


SHARES = Scale(
    lambda share: f"{100.0 * share:.0f} %",
    0.05,
    "nine builds in ten reach this",
    "nine builds in ten",
)
STREHLS = Scale(
    lambda strehl: f"{strehl:.2f}", 0.05, "nine builds in ten reach this", "nine builds in ten"
)


@dataclass(frozen=True)
class Lane:
    """The builds of a design set up in one way: what that is called, each build's figure, and the one that
    nine in ten reach."""

    words: str
    figures: Sequence[float]
    reach: float


@dataclass(frozen=True)
class Strip:
    """A design's lanes, and its figure without errors."""

    design: Lettered
    designed: float
    lanes: tuple[Lane, ...]


def _symbols_key(right: float, reached: str) -> str:
    """What the ring and the bar are, at the top right of ``builds_strips``."""
    bar_x, ring_x = right - 172.0, right - 326.0
    return (
        f'<g fill="{palette.TEXT}"><circle cx="{ring_x}" cy="14" r="6" fill="{palette.PAPER}" '
        f'stroke="{palette.TEXT}" stroke-width="2"/><text x="{ring_x + 13}" y="18.5">perfect alignment</text>'
        f'<line x1="{bar_x}" x2="{bar_x}" y1="3" y2="25" stroke="{palette.TEXT}" stroke-width="3"/>'
        f'<text x="{bar_x + 10}" y="18.5">{html.escape(reached)}</text></g>'
    )


def builds_strips(strips: Sequence[Strip], scale: Scale, label: str, note: str) -> str:
    """Every simulated build as a dot, a lane for each way of setting it up, as SVG. ``label`` says what it is to a
    reader who cannot see it, ``note`` stands below."""
    width, left, right, lane, gap, top = 1120, 210, 24, 32, 22, 48
    rows = [len(each.lanes) * lane + gap for each in strips]
    height = top + sum(rows) + 26
    placed = [figure for each in strips for figure in each.lanes[0].figures]
    all_of = [figure for each in strips for one in each.lanes for figure in one.figures]
    step = scale.step
    low = step * math.floor(float(np.quantile(placed, 0.005)) / step + 1e-9)
    highest = max(*all_of, *(each.designed for each in strips))
    high = min(1.0, step * math.ceil(highest / step - 1e-9))
    low = max(0.0, min(low, high - 2.0 * step))
    if high - low > 9.5 * step:
        step *= 2.0

    def across(figure: float) -> float:
        inside = min(max((figure - low) / (high - low), 0.0), 1.0)
        return left + inside * (width - left - right)

    drawn = []
    for tick in np.arange(math.ceil(low / step - 1e-9) * step, high + 1e-6, step):
        x = across(tick)
        drawn.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 10}" y2="{height - 26}" '
            f'stroke="{palette.TABLE_RULE}"/><text x="{x:.1f}" y="{height - 8}" text-anchor="middle" '
            f'fill="{palette.TEXT_SECONDARY}">{scale.text(tick)}</text>'
        )
    drawn.append(_symbols_key(width - right, scale.reached))
    most = max(len(one.figures) for each in strips for one in each.lanes)
    jitter = np.random.default_rng(1).uniform(-9.0, 9.0, most)
    row_y = float(top)
    for each, row in zip(strips, rows, strict=True):
        letter, colour = each.design.letter, each.design.colour
        first_y = row_y + 0.5 * lane
        badge_y = first_y + 0.5 * lane * (len(each.lanes) - 1)
        row_y += row
        drawn.append(
            f'<circle cx="13" cy="{badge_y:.1f}" r="12" fill="{colour}"/>'
            f'<text x="13" y="{badge_y + 4.5:.1f}" text-anchor="middle" fill="#fff" '
            f'font-weight="700">{letter}</text>'
        )
        for which, one in enumerate(each.lanes):
            y = first_y + which * lane
            drawn.append(
                f'<text x="{left - 16}" y="{y + 4.5:.1f}" text-anchor="end" '
                f'fill="{palette.TEXT}">{html.escape(one.words)}</text>'
            )
            drawn += [
                f'<circle cx="{across(figure):.1f}" cy="{y + off:.1f}" r="2.6" fill="{colour}" '
                'fill-opacity="0.35"/>'
                for figure, off in zip(one.figures, jitter, strict=False)
            ]
            x = across(one.reach)
            title = html.escape(f"{letter}, {one.words}: {scale.says}: {scale.text(one.reach)}")
            ends = f'x1="{x:.1f}" x2="{x:.1f}" y1="{y - 13:.1f}" y2="{y + 13:.1f}"'
            text_x, anchor = (x - 8, "end") if x - left > 60 else (x + 8, "start")
            drawn.append(
                f'<g><title>{title}</title><line {ends} stroke="{palette.PAPER}" stroke-width="7"/>'
                f'<line {ends} stroke="{palette.TEXT}" stroke-width="3"/>'
                f'<text x="{text_x:.1f}" y="{y + 5:.1f}" text-anchor="{anchor}" font-weight="700" '
                f'font-size="15" fill="{palette.TEXT}" stroke="{palette.PAPER}" stroke-width="5" '
                f'paint-order="stroke">{scale.text(one.reach)}</text></g>'
            )
        x = across(each.designed)
        drawn.append(
            f"<g><title>{letter}, perfect alignment: {scale.text(each.designed)}</title>"
            f'<circle cx="{x:.1f}" cy="{first_y:.1f}" r="6" fill="{palette.PAPER}" '
            f'stroke="{palette.TEXT}" stroke-width="2"/></g>'
        )
    return (
        f'<div class="scroll"><svg viewBox="0 0 {width} {height:.0f}" role="img" style="min-width:680px" '
        f'font-size="13" aria-label="{html.escape(label)}">{"".join(drawn)}</svg></div>'
        f'<p class="said">{html.escape(note)}</p>'
    )
