"""The tolerance report (#252): a self-contained HTML page of a tolerance analysis.

It is written for whoever builds the design, to be read on its own: how good a real build
will be, what drives the losses, and what to do about it (which holders need care, which gap
to shim and by how much). Every card has a "?" note (``tolerance_explanations``) and the last
card gives the assumptions and method. The verdict's numbers come from
``core.tolerance_advice``, so scripts and agents get the same ones. The page uses the main
report's style sheet and scripts (``assets``), and its plots are ``tolerance_figures``.

Example
-------
>>> from raycrafter.core.tolerance_analyses import run_tolerance_analysis
>>> page = build_tolerance_report(run_tolerance_analysis(state))  # doctest: +SKIP
"""

from __future__ import annotations

import html
import math
from datetime import datetime

from raycrafter.core.tolerance_advice import (
    CARE,
    CARE_FACTOR,
    DIFFRACTION_LIMITED_STREHL,
    MUST,
    RELAXED,
    HolderAdvice,
    ToleranceAdvice,
    advise,
)
from raycrafter.core.tolerance_analyses import (
    ERROR_WORDS,
    MOST_LIMIT_FACTOR,
    TWIN_OF,
    ToleranceResult,
)
from raycrafter.core.tolerance_set import TOLERANCE_NAMES
from raycrafter.report import tolerance_figures
from raycrafter.report.figures import figure_to_inline_svg
from raycrafter.report.html_report import card_html, chip_html
from raycrafter.report.tolerance_explanations import TOLERANCE_EXPLANATIONS
from raycrafter.report.tolerance_figures import tolerance_text
from raycrafter.report.viewer_3d import json_for_script, read_asset

STATUS_WORDS = {MUST: "must", CARE: "take care", RELAXED: "relaxed"}
# The words of an error that stands for x and y alike on a round design.
BOTH_AXES_WORDS = {
    "decentre_x_mm": "decentre",
    "tilt_x_deg": "tilt",
    "wedge_x_deg": "wedge",
}
TOLERANCE_WORDS = {
    "decentre_mm": "Decentre",
    "tilt_deg": "Tilt",
    "gap_mm": "Gap behind",
    "focal_length_percent": "Focal length",
    "centre_thickness_mm": "Centre thickness",
    "wedge_deg": "Wedge",
}
# The x error that a tolerance's holder-spec column shows (its y twin costs the same).
ERROR_OF_COLUMN = {
    "decentre_mm": "decentre_x_mm",
    "tilt_deg": "tilt_x_deg",
    "gap_mm": "gap_mm",
    "focal_length_percent": "focal_length_percent",
    "centre_thickness_mm": "centre_thickness_mm",
    "wedge_deg": "wedge_x_deg",
}


def build_tolerance_report(result: ToleranceResult, title: str = "") -> str:
    """The whole report of a tolerance analysis as one HTML document.

    Parameters
    ----------
    result : ToleranceResult
        What ``tolerance_analyses.run_tolerance_analysis`` found.
    title : str
        The design's name, for the heading; by default its elements are listed.
    """
    advice = advise(result)
    design_name = title or ", ".join(result.element_names)
    cards = [_verdict_card(result, advice)]
    if result.monte_carlo is not None:
        cards.append(
            card_html(
                "tol_yield",
                "Share of builds against image quality",
                html.escape(
                    f"{result.monte_carlo.builds} simulated builds; "
                    f"{_share(advice.diffraction_limited_share)} are diffraction-limited "
                    f"(worst Strehl ratio at least {DIFFRACTION_LIMITED_STREHL:g})"
                ),
                figure_to_inline_svg(tolerance_figures.draw_yield(result)),
                "span-3",
            )
        )
    cards.append(
        card_html(
            "tol_ranked",
            "Which errors cost most",
            "Each error alone at its tolerance; the costliest first"
            + (", with or without the shim" if result.compensator_gaps else ""),
            figure_to_inline_svg(tolerance_figures.draw_ranked(result)),
            "span-3" if result.monte_carlo is not None else "span-6",
        )
    )
    cards.append(
        card_html(
            "tol_holder",
            "Holder spec",
            html.escape(
                f"The tolerance assumed for each lens, and the limit: how large the error may be, "
                f"alone, before the worst Strehl ratio drops by "
                f"{result.tolerance_set['strehl_drop']:g}"
            ),
            _holder_table(result, advice),
            "span-6",
        )
    )
    if result.monte_carlo is not None:
        cards.append(
            card_html(
                "tol_focal",
                "The focal plane of real builds",
                html.escape(_focal_subtitle(advice)),
                figure_to_inline_svg(tolerance_figures.draw_focal_plane(result)),
                "span-3",
            )
        )
        for number, shim in enumerate(advice.shims):
            cards.append(
                card_html(
                    "tol_shim",
                    f"Shim: {shim.name}",
                    html.escape(
                        f"Design length {shim.nominal_mm:.2f} mm; 9 builds in 10 need it "
                        f"changed by {shim.range_90_mm[0]:+.2f} to {shim.range_90_mm[1]:+.2f} mm"
                    ),
                    figure_to_inline_svg(tolerance_figures.draw_shim(result, number)),
                    "span-3",
                )
            )
        cards.append(
            card_html(
                "tol_other",
                "Other effects of the build errors",
                "Over the simulated builds: the median build, and the range 9 in 10 are within",
                _other_effects_table(result),
                "span-6",
            )
        )
    cards.append(
        card_html(
            "tol_method",
            "Assumptions and method",
            "What every number on this page depends on",
            _method_html(result),
            "span-6",
        )
    )

    explanation_json = json_for_script(
        {
            key: {"title": heading, "paragraphs": paragraphs}
            for key, (heading, paragraphs) in TOLERANCE_EXPLANATIONS.items()
        }
    )
    generated = datetime.now().strftime("%d %B %Y, %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tolerance report</title>
<style>{read_asset("report.css")}</style>
</head>
<body>
<main>
  <header>
    <h1>Tolerance report</h1>
    <p class="when">{html.escape(design_name)} &middot; generated {generated} by RayCrafter
      in {result.seconds:.0f} s</p>
  </header>
  <div class="chips">{"".join(_chips(result, advice))}</div>
  <div class="grid">{"".join(cards)}</div>
  <footer>Click the ? beside any card to see what it shows. Esc closes the note.</footer>
</main>

<div id="explain" role="dialog" hidden><button class="close" aria-label="Close">&times;</button>
  <h3></h3><div class="body"></div></div>
<script id="explanation-data" type="application/json">{explanation_json}</script>
<script>{read_asset("report.js")}</script>
</body>
</html>
"""


def _chips(result: ToleranceResult, advice: ToleranceAdvice) -> list[str]:
    estimated = "" if advice.from_monte_carlo else " (estimated)"
    chips = [
        chip_html(
            "As designed",
            f"{advice.design_strehl:.3f}",
            "The worst Strehl ratio over the field of the design itself, refocused "
            "(and shimmed, where a gap is)",
        ),
        chip_html(
            "Typical build" + estimated,
            f"{advice.median_strehl:.3f}",
            "The worst Strehl ratio of the median build",
        ),
        chip_html(
            "9 builds in 10 at least" + estimated,
            f"{advice.nine_in_ten_strehl:.3f}",
            "The worst Strehl ratio that 90 % of builds reach or beat",
        ),
    ]
    if advice.diffraction_limited_share is not None:
        chips.append(
            chip_html(
                "Diffraction-limited",
                _share(advice.diffraction_limited_share),
                f"The share of builds whose worst Strehl ratio is at least "
                f"{DIFFRACTION_LIMITED_STREHL:g}",
            )
        )
    compensators = "Refocus"
    if result.compensator_gaps:
        compensators += " + shim " + ", ".join(
            result.gap_name(index) for index in result.compensator_gaps
        )
    chips.append(chip_html("Compensators", html.escape(compensators)))
    chips.append(
        chip_html(
            "Field",
            f"±{result.grid.max_angle_deg:.3g}°"
            if result.grid.max_angle_deg
            else "on the axis only",
        )
    )
    return chips


def _verdict_card(result: ToleranceResult, advice: ToleranceAdvice) -> str:
    """The verdict: one sentence on the quality of a build, then what to do."""
    if advice.from_monte_carlo:
        quality = (
            f"A real build will be <b>{advice.quality}</b>: 9 builds in 10 have a worst Strehl "
            f"ratio of at least {advice.nine_in_ten_strehl:.2f} (the design itself: "
            f"{advice.design_strehl:.3f}), and {_share(advice.diffraction_limited_share)} are "
            f"diffraction-limited over the whole field."
        )
    else:
        quality = (
            f"A real build will be about <b>{advice.quality}</b>. This is an estimate, without "
            f"simulated builds: the design's worst Strehl ratio ({advice.design_strehl:.3f}) "
            f"less the root-sum-square of each error's loss at its tolerance gives "
            f"{advice.median_strehl:.2f}. Run the Monte Carlo for the spread over real builds."
        )
    drivers = ", ".join(_drivers(result))
    parts = [f'<p class="headline">{quality}</p>']
    if drivers:
        parts.append(f"<p>The losses come mostly from {html.escape(drivers)}.</p>")
    parts.append("<h3>What to do</h3><ul>")
    for item in _actions(result, advice):
        parts.append(f"<li>{item}</li>")
    parts.append("</ul>")
    body = f'<div class="verdict">{"".join(parts)}</div>'
    return card_html("tol_verdict", "Verdict", "For whoever builds it", body, "span-6")


def _actions(result: ToleranceResult, advice: ToleranceAdvice) -> list[str]:
    """The verdict's list of things to do, most important first (HTML)."""
    actions = []
    for holder in advice.of_status(MUST):
        actions.append(
            f'<span class="status must">must</span> {html.escape(_holder_words(holder))}: hold it '
            f"to ±{html.escape(_limit_text(holder))} or better (±"
            f"{html.escape(tolerance_text(holder.tolerance, holder.error))} assumed costs "
            f"{-holder.strehl_change:.3f} of Strehl ratio alone). Use a better holder, or make "
            f"it adjustable and align it."
        )
    for shim in advice.shims:
        gain = ""
        if shim.yield_gain > 0.005:
            gain = (
                f" It lifts the share of diffraction-limited builds by "
                f"{shim.yield_gain * 100:.0f} points."
            )
        actions.append(
            f'<span class="status care">shim</span> Make the gap {html.escape(shim.name)} '
            f"({shim.nominal_mm:.2f} mm as designed) adjustable by ±{shim.largest_95_mm:.2f} mm "
            f"(that covers 95 % of builds; ±{shim.largest_90_mm:.2f} mm covers 90 %) and set it "
            f"for the best image after assembly.{gain}"
        )
    if not result.compensator_gaps and result.gap_pick_scores:
        actions.append(
            '<span class="status relaxed">no shim</span> No gap is worth shimming: refocusing '
            "the image plane takes up the focal-length errors as well as any gap would."
        )
    care = advice.of_status(CARE)
    if care:
        names = "; ".join(
            f"{_holder_words(holder)} (limit ±{_limit_text(holder)}, "
            f"±{tolerance_text(holder.tolerance, holder.error)} assumed)"
            for holder in care
        )
        actions.append(
            f'<span class="status care">take care</span> These need a holder at least as good '
            f"as assumed: {html.escape(names)}."
        )
    relaxed = advice.of_status(RELAXED)
    if relaxed:
        actions.append(
            f'<span class="status relaxed">relaxed</span> {len(relaxed)} other errors stay '
            f"within the allowed loss at {CARE_FACTOR:g} times their tolerance or more: standard "
            "holders and catalogue parts will do (see the holder spec)."
        )
    if math.isfinite(advice.edge_defocus_90_um) and advice.edge_defocus_90_um > 0.0:
        actions.append(
            f"The focal plane of 9 builds in 10 is tilted by up to {advice.focal_tilt_90_mrad:.1f} "
            f"mrad, which puts the edge of the field {advice.edge_defocus_90_um:.0f} µm out of "
            f"focus; compare it with the design's own {advice.focal_flatness_design_um:.0f} µm of "
            "field curvature and your depth of focus. Tilting the detector or sample can take "
            "it out."
        )
    if math.isfinite(advice.axis_shift_90_um) and advice.axis_shift_90_um >= 1.0:
        actions.append(
            f"Expect the image of the axis to land up to {advice.axis_shift_90_um:.0f} µm from "
            f"where the design puts it (9 builds in 10), and allow "
            f"{_travel_text(advice.refocus_range_90_um[0])} to "
            f"{_travel_text(advice.refocus_range_90_um[1])} of focus travel from the design's "
            "distance behind the last lens (90 % of builds)."
        )
    return actions


def _holder_table(result: ToleranceResult, advice: ToleranceAdvice) -> str:
    """The holder spec: a row for each lens, a column for each kind of tolerance."""
    by_lens: dict[int, dict[str, HolderAdvice]] = {}
    for holder in advice.holders:
        by_lens.setdefault(holder.element_index, {})[holder.error] = holder
    rows_by_error = {(row.term.element_index, row.term.error): row for row in result.sensitivity}
    lenses = {lens["element"]: lens for lens in result.tolerance_set["lenses"]}
    columns = [
        name for name in TOLERANCE_NAMES if name in result.tolerance_set["included_tolerances"]
    ]
    head = "".join(f"<th>{TOLERANCE_WORDS[name]}</th>" for name in columns)
    body = []
    for index, lens in lenses.items():
        cells = []
        for name in columns:
            found = by_lens.get(index, {}).get(ERROR_OF_COLUMN[name])
            if found is None:  # no such error: the gap shimmed, to the image, or no glass
                shimmed = name == "gap_mm" and index in result.compensator_gaps
                cells.append(f"<td>{'shimmed' if shimmed else 'n/a'}</td>")
                continue
            holder = found
            limit_text = "–" if holder.limit is None else _limit_text(holder)
            row = rows_by_error.get((index, holder.error))
            drop = "" if row is None else f"<br>drop {-row.strehl_change:.3f}"
            cells.append(
                f'<td class="{holder.status}" title="{html.escape(lens["basis"][name])}">'
                f"±{tolerance_text(holder.tolerance, holder.error)} → "
                f"{html.escape(limit_text)}{drop}</td>"
            )
        body.append(f"<tr><td>{html.escape(lens['name'])}</td>{''.join(cells)}</tr>")
    note = (
        "<ul class='notes'><li>Each cell: the tolerance assumed → the limit, and the drop of the "
        "worst Strehl ratio at the tolerance (with compensators). Red: the limit is below the "
        f"tolerance; amber: within {CARE_FACTOR:g} times it; a dash: no limit within "
        f"{MOST_LIMIT_FACTOR:g} times it. Hover over a cell for where its tolerance comes "
        "from.</li><li>Decentre, tilt and wedge are each for x and y alike on a round design."
        "</li></ul>"
    )
    return f'<table class="data numbers"><tr><th>Lens</th>{head}</tr>{"".join(body)}</table>{note}'


def _other_effects_table(result: ToleranceResult) -> str:
    monte_carlo = result.monte_carlo
    assert monte_carlo is not None
    rows = [
        ("Image of the axis moved (µm)", monte_carlo.axis_image_um, "{:.1f}"),
        ("Chief ray angle on the axis (°)", monte_carlo.axis_angle_deg, "{:.3f}"),
        ("Field scale change (%)", monte_carlo.scale_change_percent, "{:+.3f}"),
        ("Focus travel from the last lens (µm)", monte_carlo.refocus_um, "{:+.0f}"),
        ("Image plane position on the bench (µm)", monte_carlo.image_shift_um, "{:+.0f}"),
        ("Focal plane tilt (mrad)", monte_carlo.focal_tilt_mrad, "{:.2f}"),
        ("Focal surface P-V, tilt included (µm)", monte_carlo.focal_pv_um, "{:.0f}"),
    ]
    body = []
    for label, values, form in rows:
        p10, p50, p90 = monte_carlo.percentiles(values)
        if not math.isfinite(p50):
            continue
        body.append(
            f"<tr><td>{html.escape(label)}</td><td>{form.format(p50)}</td>"
            f"<td>{form.format(p10)} to {form.format(p90)}</td></tr>"
        )
    vignetted = float(monte_carlo.vignetted.mean())
    note = ""
    if vignetted > 0.0:
        note = (
            f"<ul class='notes'><li>{_share(vignetted)} of builds lose some light at a rim or "
            "aperture in some field.</li></ul>"
        )
    return (
        '<table class="data numbers"><tr><th>Effect</th><th>Median build</th>'
        f"<th>9 builds in 10 (10th to 90th percentile)</th></tr>{''.join(body)}</table>{note}"
    )


def _method_html(result: ToleranceResult) -> str:
    settings = result.tolerance_set
    grid = result.grid
    wavelengths = ", ".join(f"{value:g} nm" for value in grid.wavelengths_nm)
    compensators = "the image plane, refocused for each build"
    if result.compensator_gaps:
        how = "picked automatically" if result.gap_was_picked else "chosen for the design"
        gaps = ", ".join(result.gap_name(index) for index in result.compensator_gaps)
        compensators += f"; the gap {gaps} ({how}), shimmed for each build"
    elif settings["auto_pick_gap"]:
        compensators += "; no gap was worth shimming (each was tried)"
    errors = ", ".join(TOLERANCE_WORDS[name].lower() for name in settings["included_tolerances"])
    lens_rows = "".join(
        f"<tr><td>{html.escape(lens['name'])}</td>"
        + "".join(
            f'<td title="{html.escape(lens["basis"][name])}">'
            + (f"±{tolerance_text(lens[name], ERROR_OF_COLUMN[name])}" if lens[name] else "n/a")
            + "</td>"
            for name in TOLERANCE_NAMES
        )
        + f"<td>{html.escape(_bases(lens))}</td></tr>"
        for lens in settings["lenses"]
    )
    head = "".join(f"<th>{TOLERANCE_WORDS[name]}</th>" for name in TOLERANCE_NAMES)
    monte_carlo = (
        f"{result.monte_carlo.builds} builds, every error drawn at once, independently and "
        f"uniformly within ± its tolerance (seed {result.monte_carlo.seed}: the same seed gives "
        "the same builds)."
        if result.monte_carlo is not None
        else "not run; the build quality is only an estimate from the sensitivities: the "
        "design's worst Strehl ratio less the root-sum-square of each error's loss at its "
        "tolerance (x and y errors each counted)."
    )
    items = [
        f"<b>Fields</b>: 13 points from the largest field (±{grid.max_angle_deg:.3g}°): the "
        "axis, half and full field in +x, −x, +y and −y, and the four diagonals at full field. "
        "A build's errors break the design's symmetry, so one side of the field is not enough.",
        f"<b>Wavelengths</b>: {wavelengths}.",
        "<b>Image quality</b>: the Strehl ratio of each field, from the peak of its point spread "
        "function (RayCrafter's own wavefront, rays on a square grid over the pupil so each "
        "stands for the same area, as the window's Strehl ratio). A build scores its "
        "<b>worst</b> field.",
        f"<b>Compensators</b>: {compensators}. The image plane is put where the worst field is "
        "best (one plane for all), searched around each build's own focus. A shimmed gap is set "
        "for the smallest mean wavefront error over the fields, within ±2 mm and at least 0.1 mm "
        "from touching.",
        f"<b>Errors included</b>: {html.escape(errors)}. Decentre moves a whole lens across the "
        "axis; tilt turns it about the middle of its thickness; wedge turns its back surface "
        "(a centring error of the glass); a focal-length error scales every radius; a "
        "centre-thickness or gap error moves everything behind along the axis.",
        f"<b>Monte Carlo</b>: {monte_carlo}",
        f"<b>Holder spec</b>: each error alone, searched up to {MOST_LIMIT_FACTOR:g} times its "
        f"tolerance for where the worst Strehl ratio has dropped by {settings['strehl_drop']:g}. "
        "On a round design a y error costs what the same x error does, so only x is searched.",
        "<b>Left out</b>: surface form (irregularity, λ/4 for Thorlabs), glass index and its "
        "homogeneity, decentre between the two halves of a cemented doublet, coatings, mount "
        "stress, and the placing of the source or scanner. Allow some margin for them.",
    ]
    items += [f"<b>Note</b>: {html.escape(note)}." for note in result.notes]
    return (
        '<div class="method"><ul>'
        + "".join(f"<li>{item}</li>" for item in items)
        + "</ul></div>"
        + f'<table class="data numbers"><tr><th>Lens</th>{head}<th>Basis</th></tr>{lens_rows}'
        "</table>"
    )


def _bases(lens: dict) -> str:
    """The distinct sources of one lens's tolerances, in one line."""
    seen: list[str] = []
    for name in TOLERANCE_NAMES:
        basis = lens["basis"][name]
        if basis not in seen:
            seen.append(basis)
    return "; ".join(seen)


def _focal_subtitle(advice: ToleranceAdvice) -> str:
    return (
        f"9 builds in 10 tilt it by at most {advice.focal_tilt_90_mrad:.1f} mrad "
        f"({advice.edge_defocus_90_um:.0f} µm at the edge of the field); once untilted it is "
        f"flat to {advice.focal_flatness_90_um:.0f} µm (the design: "
        f"{advice.focal_flatness_design_um:.0f} µm)"
    )


def _holder_words(holder: HolderAdvice) -> str:
    """e.g. "AC300-100-B decentre" (x and y) or "AC300-100-B decentre x"."""
    if holder.both_axes:
        return f"{holder.lens} {BOTH_AXES_WORDS[holder.error]}"
    return f"{holder.lens} {ERROR_WORDS[holder.error]}"


def _limit_text(holder: HolderAdvice) -> str:
    if holder.limit is None:
        return f"no limit within {MOST_LIMIT_FACTOR:g}×"
    return tolerance_text(holder.limit, holder.error)


def _drivers(result: ToleranceResult, count: int = 3) -> list[str]:
    """The costliest errors in words, an x and y pair named once (e.g. "AC300-100-B:
    decentre (−0.013 each)")."""
    words: list[str] = []
    seen: set[tuple[int, str]] = set()
    for row in result.ranked():
        if row.strehl_change >= 0.0 or len(words) == count:
            break
        error = TWIN_OF.get(row.term.error, row.term.error)
        if (row.term.element_index, error) in seen:
            continue
        seen.add((row.term.element_index, error))
        paired = error in BOTH_AXES_WORDS and any(
            other.term.element_index == row.term.element_index
            and TWIN_OF.get(other.term.error) == error
            for other in result.sensitivity
        )
        if paired:
            lens = result.element_names[row.term.element_index]
            words.append(
                f"{lens}: {BOTH_AXES_WORDS[error]} (−{-row.strehl_change:.3f} each in x and y)"
            )
        else:
            words.append(f"{row.term.name} (−{-row.strehl_change:.3f})")
    return words


def _travel_text(value_um: float) -> str:
    """A focus travel in µm, or in mm from 1 mm."""
    return f"{value_um / 1000:+.2f} mm" if abs(value_um) >= 1000.0 else f"{value_um:+.0f} µm"


def _share(fraction: float | None) -> str:
    return "–" if fraction is None else f"{fraction * 100:.0f}%"
