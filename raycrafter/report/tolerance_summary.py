"""The top of the tolerance report (#252): the finding in one sentence, the verdict in plain
terms with what to do (must do, take care, relaxed), the design drawn and marked, and the key
numbers beside the yield curve.

It also words the verdict's pieces that the rest of the report uses (``holder_words``,
``limit_text``, ``share_text``, ``travel_text``), and the banner of a report that is still
filling in (``live_banner_html``), whose page reloads itself until the analysis ends.
"""

from __future__ import annotations

import html
import math

import numpy as np

from raycrafter.core.focal_bow import OBJECTIVE_MM, is_large
from raycrafter.core.mount_presets import MOUNT_PRESETS
from raycrafter.core.perturbation import SOURCE_INDEX
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_advice import (
    CARE,
    CARE_FACTOR,
    DIFFRACTION_LIMITED_STREHL,
    LEAST_STREHL_TO_JUDGE,
    MUST,
    RELAXED,
    HolderAdvice,
    ShimAdvice,
    ToleranceAdvice,
)
from raycrafter.core.tolerance_analyses import (
    MOST_LIMIT_FACTOR,
    TWIN_OF,
    MonteCarloResult,
    ToleranceResult,
)
from raycrafter.core.tolerance_terms import ERROR_WORDS, SOURCE_ERROR_WORDS
from raycrafter.core.tolerancing import GAP_SEARCH_SPAN_MM, MIN_COMPENSATOR_GAP_MM
from raycrafter.report import (
    chart_specs,
    tolerance_charts,
    tolerance_checked,
    tolerance_figures,
)
from raycrafter.report.figures import figure_to_inline_svg
from raycrafter.report.report_cards import card_html
from raycrafter.report.tolerance_adjustable import adjustments_card
from raycrafter.report.tolerance_figures import tolerance_text

# The words of an error that stands for x and y alike on a round design.
BOTH_AXES_WORDS = {
    "decentre_x_mm": "decentre",
    "tilt_x_deg": "tilt",
    "wedge_x_deg": "wedge",
}
END_OF_RANGE = (
    f"the end of the range it may be set in (±{GAP_SEARCH_SPAN_MM:g} mm, at least "
    f"{MIN_COMPENSATOR_GAP_MM:g} mm from touching)"
)
# What a tolerance stands for (#642): the builds are not aligned any further than this.
ALIGNMENT_ERROR_WORDS = (
    "These are alignment errors: what is left in each part once it is mounted and, if it can be, "
    "adjusted."
)
FINER_ALIGNMENT_WORDS = (
    "Finer alignment may be possible, depending on your skill and equipment (e.g. a wavefront "
    "sensor)."
)
# How often a report that is still filling in reloads itself (ms). The script keeps the
# reader's place on the page across reloads; the finished report has no such script.
RELOAD_MS = 15000
LIVE_START = "<!--live-->"
LIVE_END = "<!--/live-->"


def headline(result: ToleranceResult, advice: ToleranceAdvice) -> tuple[str, str]:
    """The finding in one sentence, and what to read it against, in plain text.

    The finding comes first, e.g. "9 builds in 10 should have a Strehl ratio of at least
    0.86 everywhere in the ±5° field". The second part gives the perfect design's ratio, what was
    assumed, and what is to be set after assembly: "The perfectly built design has a Strehl ratio of
    0.95. Assumes lenses held to ±150 µm (Thorlabs parts). It will need refocusing after assembly."
    (Rob chose this wording: the result first, the conditions after.)
    """
    field = (
        f"everywhere in the ±{result.grid.max_angle_deg:.3g}° field"
        if result.grid.max_angle_deg
        else "on the axis"
    )
    strehl = f"{advice.nine_in_ten_strehl:.2f}"
    if advice.design_is_blurred:
        finding = (
            "The design is blurred before any build error: its Strehl ratio "
            f"{'falls to' if result.grid.max_angle_deg else 'is'} {advice.design_strehl:.2f} "
            f"{field.replace('everywhere in', 'within')}"
        )
    elif not advice.from_monte_carlo:
        finding = (
            f"A real build should have a Strehl ratio of about {strehl} {field} (an estimate: "
            "no builds were simulated)"
        )
    else:
        finding = f"9 builds in 10 should have a Strehl ratio of at least {strehl} {field}"
        monte_carlo = result.monte_carlo
        if math.isfinite(advice.fine_nine_in_ten):
            finding += (
                f" after coarse alignment only of the mirrors, and {advice.fine_nine_in_ten:.2f} after "
                "fine alignment"
            )
            fine = result.fine_alignment
            if fine is not None and not fine.is_complete:
                finding += f" (so far: {fine.builds} of {fine.planned_builds} builds)"
        if monte_carlo is not None and not monte_carlo.is_complete:
            finding += f" (so far: {monte_carlo.builds} of {monte_carlo.planned_builds} builds)"

    settings = result.tolerance_set
    assumed = []
    if settings.get("decentre_mm") and "decentre_mm" in settings["included_tolerances"]:
        parts = "lenses and mirrors" if settings.get("mirrors") else "lenses"
        held = f"{parts} held to ±{settings['decentre_mm'] * 1000:.0f} µm"
        included = settings["included_tolerances"]
        if settings.get("tilt_deg") and "tilt_deg" in included:
            held += f", ±{settings['tilt_deg'] * 60:.3g}′ tilt"
            if settings.get("mirrors"):
                held += " of the lenses"
        if settings.get("gap_mm") and "gap_mm" in included:
            held += f", ±{settings['gap_mm']:.3g} mm along the axis"
        # The kind of mount (#259); None for the user's own values, and a report made before
        # there was a choice does not say
        mount = settings.get("mount")
        assumed.append(f"{held} ({MOUNT_PRESETS[mount].name})" if mount in MOUNT_PRESETS else held)
        if any(not each.get("is_one_part") for each in settings.get("assemblies", [])):
            assumed.append("each assembly moved as one body")
    coarse_deg = settings.get("mirror_coarse_tilt_deg", 0.0)  # missing from an older report
    fine_deg = settings.get("mirror_fine_tilt_deg", 0.0)
    if (
        settings.get("mirrors")
        and coarse_deg
        and {"tilt_deg", "turn_deg"} & set(settings["included_tolerances"])
    ):
        angles = f"mirrors' angles within ±{coarse_deg * 60:.3g}′"
        if math.isfinite(advice.fine_nine_in_ten):
            angles += f" (coarse alignment only) or ±{fine_deg * 60:.3g}′ (fine alignment)"
        assumed.append(angles)
    # Three figures, so that a design at 0.997 does not read as a perfect 1.00.
    said = [f"The perfectly built design has a Strehl ratio of {advice.design_strehl:.3g}."]
    if result.grid.own_focus:
        said.append("Field curvature and tilt of the focal plane are not counted.")
    if assumed:
        said.append(f"Assumes {' and '.join(assumed)}.")
        said.append(ALIGNMENT_ERROR_WORDS)
        if math.isfinite(advice.fine_nine_in_ten):
            said.append(FINER_ALIGNMENT_WORDS)
    if result.evaluation_z_mm is not None:
        said.append(
            "The evaluation plane, where builds are judged, will need refocusing after assembly."
        )
    elif result.grid.sets_object:
        said.append("The object's distance and the focus will need setting after assembly.")
    else:
        said.append("It will need refocusing after assembly.")
    said += _compensator_words(result, advice)
    context = " ".join(said)
    if unchecked := result.unchecked_optics:
        count = len(unchecked)
        finding += f" ({count} {'part' if count == 1 else 'parts'} not checked)"
    return finding, context


def _compensator_words(result: ToleranceResult, advice: ToleranceAdvice) -> list[str]:
    """Which gaps are the design's compensators, and what they are for."""
    if not result.compensator_gaps:
        return []
    names = [
        result.gap_name(index).replace(" \u2192 ", " and ") for index in result.compensator_gaps
    ]
    where = f"at the gap between {names[0]}"
    what, this = "a compensator", "This"
    if len(names) > 1:
        what, this = "compensators", "These"
        where = f"at the gaps between {'; and between '.join(names)}"
    if advice.shims and not any(shim.helps for shim in advice.shims):
        return [
            f"The design includes {what} {where}, but adjusting {this.lower()} gains too little to matter."
        ]
    return [
        f"The design includes {what} (arrowed in the bench below) {where}. {this} can be shimmed or "
        "adjusted to improve performance."
    ]


def live_banner_html(result: ToleranceResult) -> str:
    """For a report still filling in: a banner saying how far the Monte Carlo has got, and the
    script that reloads the page (between ``LIVE_START`` and ``LIVE_END``, so that
    ``stopped_page`` can take it out). Empty for a finished report."""
    monte_carlo = result.monte_carlo
    if monte_carlo is None or result.is_complete:
        return ""
    done, what = monte_carlo.builds, "Monte Carlo"
    if monte_carlo.is_complete:
        what = "Monte Carlo after fine alignment"
        done = 0 if result.fine_alignment is None else result.fine_alignment.builds
    return (
        f"{LIVE_START}"
        f'<div class="live-banner">{what} under way: <b>{done} of '
        f"{monte_carlo.planned_builds}</b> builds so far. This page updates itself as more "
        "come in; the numbers firm up as it goes.</div>"
        f"<script>{_reload_script()}</script>"
        f"{LIVE_END}"
    )


def stopped_page(page: str, builds: int) -> str:
    """A report that was filling in, once its analysis was stopped: no longer reloading, and
    saying so. ``builds`` is how many builds it holds."""
    start, end = page.find(LIVE_START), page.find(LIVE_END)
    if start < 0 or end < 0:
        return page
    note = (
        f'<div class="live-banner stopped">The analysis was stopped after <b>{builds}</b> '
        "builds: the numbers below are from those alone. One that says <i>so far</i> is from fewer."
        "</div>"
    )
    return page[:start] + note + page[end + len(LIVE_END) :]


def keep_place_script() -> str:
    """Put the reader back where they were after a reload (the reloading script saves it)."""
    return (
        "(function(){try{var y=sessionStorage.getItem('rcTolScroll');"
        "if(y!==null){sessionStorage.removeItem('rcTolScroll');"
        "window.addEventListener('load',function(){window.scrollTo(0,+y);});}}catch(e){}})();"
    )


def _reload_script() -> str:
    return (
        "setTimeout(function(){try{sessionStorage.setItem('rcTolScroll',String(window.scrollY));}"
        f"catch(e){{}}location.reload();}},{RELOAD_MS});"
    )


def top_cards(
    result: ToleranceResult, advice: ToleranceAdvice, state: OpticalState | None
) -> list[str]:
    """The cards at the top of the report: the verdict, the design (if ``state`` is given)
    and the key numbers beside the yield curve."""
    cards = [_verdict_html(result, advice)]
    if state is not None:
        cards.append(_design_card(result, advice, state))
    cards.append(_numbers_card(result, advice))
    if result.adjustments is not None:
        cards.append(adjustments_card(result.adjustments))
    return cards


def _design_card(result: ToleranceResult, advice: ToleranceAdvice, state: OpticalState) -> str:
    rank = {MUST: 2, CARE: 1}
    lens_status: dict[int, str] = {}
    for holder in advice.holders:
        if holder.status in rank and rank[holder.status] > rank.get(
            lens_status.get(holder.element_index, ""), 0
        ):
            lens_status[holder.element_index] = holder.status
    shims = [
        (shim.gap_index, float("nan") if shim.runs_to_limit else shim.largest_95_mm)
        for shim in advice.shims
        if shim.helps  # the others need not be adjustable
    ]
    shims += [
        (index, float("nan"))
        for index in result.compensator_gaps
        if index not in {shim.gap_index for shim in advice.shims}
    ]
    marks = []
    if any(status == MUST for status in lens_status.values()):
        marks.append("red: a holder must be better than assumed")
    if any(status == CARE for status in lens_status.values()):
        marks.append("orange: a holder needs care")
    if shims:
        marks.append("the arrow over a gap: a compensator")
    subtitle = "Every part, and how far it was moved in the simulated builds" + (
        f" &middot; {html.escape('; '.join(marks))}" if marks else ""
    )
    figure = tolerance_checked.draw_checked(state, result.checked_parts, lens_status, shims)
    body = figure_to_inline_svg(figure) + tolerance_checked.checked_table_html(result.checked_parts)
    return card_html("tol_design", "What was checked", subtitle, body, "span-6")


def _verdict_html(result: ToleranceResult, advice: ToleranceAdvice) -> str:
    """The verdict: the build's quality in plain terms, then what must be done, first the gap to
    shim, and below it side by side what needs care and what does not."""
    if advice.design_is_blurred:
        quality = (
            f"The design itself is <b>already blurred</b>, without any build error: its worst "
            f"Strehl ratio in the field is {advice.design_strehl:.3f}, where "
            f"{DIFFRACTION_LIMITED_STREHL:g} is diffraction-limited. "
            + (
                "Build errors have next to nothing left to spoil"
                if advice.design_strehl < LEAST_STREHL_TO_JUDGE
                else "An error is allowed to cost "
                f"{result.tolerance_set['strehl_drop']:g} here, more than there is to lose"
            )
            + ", so this analysis cannot say which of them matter."
        )
    elif advice.from_monte_carlo:
        quality = (
            f"A real build will be <b>{advice.quality}</b>: "
            f"9 builds in 10 have a Strehl ratio of at least {advice.nine_in_ten_strehl:.2f}, and "
            f"{share_text(advice.diffraction_limited_share)} are diffraction-limited (at least "
            f"{DIFFRACTION_LIMITED_STREHL:g}), over the whole field."
        )
    else:
        quality = (
            f"A real build will be about <b>{advice.quality}</b>. This is an estimate, without "
            f"simulated builds: the design's worst Strehl ratio ({advice.design_strehl:.3f}) "
            f"less the root-sum-square of each error's loss at its tolerance gives "
            f"{advice.median_strehl:.2f}. Run the Monte Carlo for the spread over real builds."
        )
    # Where parts must be held better, the table of them says where the losses come from.
    if not advice.design_is_blurred and not advice.of_status(MUST):
        if drivers := ", ".join(_drivers(result)):
            quality += f" The losses come mostly from {html.escape(drivers)}."
    must, care, relaxed, also = _tiers(result, advice)

    def tier(kind: str, heading: str, body: str) -> str:
        return f'<div class="tier {kind}"><div class="th">{heading}</div>{body}</div>'

    extra = "".join(f"<li>{item}</li>" for item in also)
    help_button = (
        '<button class="help" data-key="tol_verdict" '
        'aria-label="What does the verdict show?">?</button>'
    )
    return (
        '<section class="card span-6 verdict-box" data-card="tol_verdict" id="card-tol_verdict">'
        f'<div class="card-head"><p class="plain"><b>In plain terms:</b> {quality}</p>'
        f"{help_button}</div>"
        f"{tier('must', 'Must do', must)}"
        f'<div class="tiers">{tier("care", "Take care", care)}'
        f"{tier('relaxed', 'Relaxed', relaxed)}</div>"
        + (
            f'<div class="also">Also expect, in 9 builds in 10:<ul>{extra}</ul></div>'
            if extra
            else ""
        )
        + "</section>"
    )


def _holds_table(holders: list[HolderAdvice], limit_heading: str) -> str:
    """The errors to hold, a row for each part, the costliest part and error first: each
    error's limit, in bold, and the tolerance the analysis assumed for it."""
    of_part: dict[int, list[HolderAdvice]] = {}
    for holder in sorted(holders, key=lambda each: each.strehl_change):
        of_part.setdefault(holder.element_index, []).append(holder)
    rows = []
    for index, errors in of_part.items():
        limits = "".join(
            f'<span class="hold">{html.escape(_error_words(each))} '
            f"<b>±{html.escape(limit_text(each))}</b> "
            f"<small>(assumed ±{html.escape(tolerance_text(each.tolerance, each.error))}"
            f"{'; fine alignment is enough' if each.is_met_by_fine_alignment else ''})</small>"
            "</span>"
            for each in errors
        )
        source = "<br><small>place and align it</small>" if index == SOURCE_INDEX else ""
        rows.append(
            f"<tr><td><b>{html.escape(errors[0].lens)}</b>{source}</td><td>{limits}</td>"
            f"<td>{max(0.0, -errors[0].strehl_change):.3f}</td></tr>"
        )
    return (
        f'<table class="data holds"><thead><tr><th>Part</th><th>{limit_heading}</th>'
        f"<th>Strehl ratio lost to the costliest alone</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _shim_step(shim: ShimAdvice, advice: ToleranceAdvice) -> str:
    """The step that sets a compensator gap: what to do in bold, how far, then why."""
    gain = ""
    if shim.nine_in_ten_gain or shim.median_gain:
        low, middle = advice.nine_in_ten_strehl, advice.median_strehl
        gain = (
            f" With it set, 9 builds in 10 reach {low:.2f} (not {low - shim.nine_in_ten_gain:.2f}) "
            f"and the typical build {middle:.2f} (not {middle - shim.median_gain:.2f})."
        )
    if shim.yield_gain > 0.005:
        gain += f" It makes {shim.yield_gain * 100:.0f} more builds in 100 diffraction-limited."
    if shim.runs_to_limit:
        detail = (
            f"<b>How far is not known yet</b>: {share_text(shim.at_limit_share)} of builds ran to "
            f"{END_OF_RANGE}. First find its best length in the design (Optimise > Gaps…), then run "
            "this again."
        )
    else:
        detail = (
            f"Allow <b>±{shim.largest_95_mm:.2f} mm</b> for 95 % of builds "
            f"(±{shim.largest_90_mm:.2f} mm for 90 %)."
        )
    return (
        f'<p class="step shim-step"><b class="do">Shim the gap {html.escape(shim.name)}</b> '
        f"At assembly, set it for the best image, as you would refocus; it is "
        f"{shim.nominal_mm:.2f} mm as designed. {detail}{gain}</p>"
    )


def _tiers(result: ToleranceResult, advice: ToleranceAdvice) -> tuple[str, str, str, list[str]]:
    """What to do, as the HTML of three tiers (must do, take care, relaxed), and what else to
    expect, as items."""
    must = ""
    if advice.design_is_blurred:
        must += (
            '<p class="step"><b class="do">Improve the design first</b> or judge it over a smaller '
            "field or with a narrower beam, and run the analysis again.</p>"
        )
    must += "".join(_shim_step(shim, advice) for shim in advice.shims if shim.helps)
    if holders := advice.of_status(MUST):
        must += (
            '<p class="step"><b class="do">Hold these parts better than assumed</b> '
            "Use a better holder, or make it adjustable and align it"
            + (
                " (<b>What to make adjustable</b>, below, says which are enough)"
                if result.adjustments is not None and result.adjustments.adjustments
                else ""
            )
            + ".</p>"
            + _holds_table(holders, "Hold to")
        )
    if not must:
        must = "<p>Nothing: every error is within what its holder or vendor allows.</p>"

    if holders := advice.of_status(CARE):
        care = "<p>Hold these at least as well as assumed: they are close to their limit.</p>"
        care += _holds_table(holders, "Can take")
    elif advice.design_is_blurred:
        care = "<p>Not known: the design is too blurred to tell.</p>"
    else:
        care = "<p>Nothing close to its limit.</p>"

    relaxed_items = []
    relaxed = advice.of_status(RELAXED)
    if advice.design_is_blurred:
        relaxed_items.append(
            "Not known: that no error lowers the Strehl ratio here does not mean that any holder "
            "will do."
        )
    elif relaxed:
        relaxed_items.append(
            f"{len(relaxed)} other errors take at least {CARE_FACTOR:g} times their tolerance "
            "before the image suffers: standard holders and catalogue parts will do (see the "
            "holder spec)."
        )
    relaxed_items += [_needless_shim_text(shim, advice) for shim in advice.shims if not shim.helps]
    if not result.compensator_gaps and result.gap_pick_scores and not advice.design_is_blurred:
        relaxed_items.append(
            "No gap is worth shimming: refocusing takes up the costliest focal-length errors as "
            "well as any gap would."
        )

    also = []
    if advice.loses_light:
        also.append(
            f"<b>Light</b>: at least {advice.nine_in_ten_through * 100:.0f} % gets through in the "
            f"worst field (as designed, {advice.design_through * 100:.0f} %)."
        )
    if math.isfinite(advice.edge_defocus_90_um) and advice.edge_defocus_90_um > 0.0:
        also.append(
            f"<b>Tilted focal plane</b>: up to {advice.focal_tilt_90_mrad:.1f} mrad, which puts "
            f"the edge of the field {advice.edge_defocus_90_um:.0f} µm out of focus (the design's "
            f"own field curvature: {advice.focal_flatness_design_um:.0f} µm). Tilting the detector "
            "or sample can take it out."
        )
    if math.isfinite(advice.other_way_median):
        also.append(_other_way_words(advice))
    if math.isfinite(advice.bow_at_sample_90_um):
        large = "LARGE: " if is_large(advice.bow_at_sample_90_um) else ""
        also.append(
            f"<b>Bow and tilt of the focal plane</b>: {large}up to about "
            f"{advice.bow_at_sample_90_um:.1f} \u00b5m in the sample, from the nearest focus of the scan "
            f"to the farthest (with an objective of {OBJECTIVE_MM:g} mm and the lenses in front of it "
            "assumed, unless they are on the bench)."
        )
    if math.isfinite(advice.axis_shift_90_um) and advice.axis_shift_90_um >= 1.0:
        also.append(
            f"<b>Shifted image</b>: up to {advice.axis_shift_90_um:.0f} µm sideways on the axis. "
            f"Allow {travel_text(advice.refocus_range_90_um[0])} to "
            f"{travel_text(advice.refocus_range_90_um[1])} of focus travel from the "
            "design's distance behind the last lens."
        )
    return must, care, "".join(f"<p>{item}</p>" for item in relaxed_items), also


def _other_way_words(advice: ToleranceAdvice) -> str:
    """What the builds reach judged the other way, on one flat plane or each scan point in its own
    focus (#642, #646), as HTML."""
    reached = (
        f"9 in 10 builds reach {advice.other_way_nine_in_ten:.2f} (not "
        f"{advice.nine_in_ten_strehl:.2f}) and the typical build {advice.other_way_median:.2f} (not "
        f"{advice.median_strehl:.2f})"
    )
    if advice.ignores_field_curvature:
        return (
            "<b>If the focal plane must be flat</b>: this report does not count field curvature or "
            f"tilt. On one flat plane, as for a camera or a thin sample, {reached}."
        )
    return (
        "<b>If the focal plane may be curved or tilted</b>: this report judges the image on one flat "
        f"plane. With each point of the field in its own focus, as in thick tissue, {reached}; the "
        "rest of the loss is blur."
    )


def _needless_shim_text(shim: ShimAdvice, advice: ToleranceAdvice) -> str:
    """That a gap chosen to be shimmed wins too little to matter, as HTML."""
    ran_out = (
        f" In {share_text(shim.at_limit_share)} of builds it ran to {END_OF_RANGE}."
        if shim.runs_to_limit
        else ""
    )
    return (
        f"The gap {html.escape(shim.name)} need not be adjustable: setting it wins too little to matter. "
        f"9 builds in 10 reach {advice.nine_in_ten_strehl:.3f} with it set, and "
        f"{advice.nine_in_ten_strehl - shim.nine_in_ten_gain:.3f} with refocusing alone.{ran_out} "
        f"A plain spacer of {shim.nominal_mm:.2f} mm will do."
    )


def _numbers_card(result: ToleranceResult, advice: ToleranceAdvice) -> str:
    """The key numbers, the 9-in-10 build first and largest, beside the yield curve."""
    estimated = "" if advice.from_monte_carlo else " (estimated)"
    has_fine = math.isfinite(advice.fine_nine_in_ten)
    coarsely = ", coarse alignment only" if has_fine else ""
    kpis = [
        _kpi(
            f"{advice.nine_in_ten_strehl:.2f}",
            f"Worst Strehl ratio that 9 builds in 10 reach{coarsely}{estimated}",
            hero=True,
        ),
    ]
    if has_fine:
        kpis.append(
            _kpi(
                f"{advice.fine_nine_in_ten:.2f}",
                "The same after fine alignment of the mirrors" + _so_far(result.fine_alignment),
                hero=True,
            )
        )
    kpis += [
        _kpi(f"{advice.design_strehl:.3f}", "As designed (no errors)"),
        _kpi(f"{advice.median_strehl:.2f}", f"Typical (median) build{coarsely}{estimated}"),
    ]
    if has_fine:
        kpis.append(
            _kpi(
                f"{advice.fine_median:.2f}",
                "Typical build, fine alignment" + _so_far(result.fine_alignment),
            )
        )
    if advice.diffraction_limited_share is not None:
        kpis.append(
            _kpi(
                share_text(advice.diffraction_limited_share),
                f"Builds diffraction-limited (Strehl ≥ {DIFFRACTION_LIMITED_STREHL:g}) everywhere"
                f"{coarsely}",
            )
        )
    if advice.loses_light:
        kpis.append(
            _kpi(
                f"{advice.nine_in_ten_through * 100:.0f} %",
                "Light that 9 builds in 10 let through in the worst field (design: "
                f"{advice.design_through * 100:.0f} %)",
            )
        )
    needed = [shim for shim in advice.shims if shim.helps]
    for shim in needed:
        if shim.runs_to_limit:
            kpis.append(_kpi("Shim", f"{shim.name}: how far is not known, see above"))
            continue
        kpis.append(_kpi(f"±{shim.largest_95_mm:.2f} mm", f"Shim {shim.name}, for 95 % of builds"))
    if not needed:
        only = "The only adjustment needed" if advice.shims else "The only adjustment"
        kpis.append(_kpi("Refocus", f"{only} after assembly"))
    monte_carlo = result.monte_carlo
    body = f'<div class="kpis wide">{"".join(kpis)}</div>'
    if monte_carlo is None:
        subtitle = "Estimated from each error alone: no builds were simulated"
    else:
        subtitle = html.escape(
            f"{monte_carlo.builds} simulated builds"
            + ("" if monte_carlo.is_complete else f" of {monte_carlo.planned_builds}, so far")
            + "; each draws every error at random within its tolerance"
        )
    if monte_carlo is not None and monte_carlo.builds:  # no curve before the first build
        plot = chart_specs.plot_html(
            tolerance_charts.yield_chart(result), lambda: tolerance_figures.draw_yield(result)
        )
        body = (
            f'<div class="top-band"><div class="kpis">{"".join(kpis)}</div><div>{plot}</div></div>'
        )
    return card_html("tol_yield", "How good real builds are", subtitle, body, "span-6")


def _so_far(builds: MonteCarloResult | None) -> str:
    """How many builds a figure is from, while not all are done; else empty."""
    if builds is None or builds.is_complete:
        return ""
    return f" (so far: {builds.builds} of {builds.planned_builds} builds)"


def _kpi(value: str, label: str, hero: bool = False) -> str:
    kind = "kpi hero" if hero else "kpi"
    return (
        f'<div class="{kind}"><div class="v">{html.escape(value)}</div>'
        f'<div class="l">{html.escape(label)}</div></div>'
    )


SAME_LOSS = 0.0005  # of Strehl ratio: the same in the three decimals shown


def _drivers(result: ToleranceResult, count: int = 3) -> list[str]:
    """The costliest errors in words, an x and y pair that costs the same named once (e.g.
    "AC300-100-B: decentre (−0.013 each)"); a mirror's x and y seldom do (#613)."""
    words: list[str] = []
    seen: set[tuple[int, str]] = set()
    for row in result.ranked():
        if row.strehl_change >= 0.0 or len(words) == count:
            break
        error = TWIN_OF.get(row.term.error, row.term.error)
        if (row.term.element_index, error) in seen:
            continue
        paired = error in BOTH_AXES_WORDS and any(
            other.term.element_index == row.term.element_index
            and other.term.error != row.term.error
            and TWIN_OF.get(other.term.error, other.term.error) == error
            and abs(other.strehl_change - row.strehl_change) < SAME_LOSS
            for other in result.sensitivity
        )
        if paired:
            seen.add((row.term.element_index, error))
            lens = result.name_of(row.term.element_index)
            words.append(
                f"{lens}: {BOTH_AXES_WORDS[error]} (−{-row.strehl_change:.3f} each in x and y)"
            )
        else:
            words.append(f"{row.term.name} (−{-row.strehl_change:.3f})")
    return words


def _error_words(holder: HolderAdvice) -> str:
    """e.g. "decentre" (x and y alike) or "decentre x"."""
    if holder.both_axes:
        return BOTH_AXES_WORDS[holder.error]
    words = SOURCE_ERROR_WORDS if holder.element_index == SOURCE_INDEX else ERROR_WORDS
    return words[holder.error]


def holder_words(holder: HolderAdvice) -> str:
    """e.g. "AC300-100-B decentre" (x and y) or "AC300-100-B decentre x"."""
    return f"{holder.lens} {_error_words(holder)}"


def limit_text(holder: HolderAdvice) -> str:
    """A holder's limit in words, or that none was found within the search."""
    if holder.limit is None:
        return f"no limit within {MOST_LIMIT_FACTOR:g}×"
    return tolerance_text(holder.limit, holder.error)


def share_text(fraction: float | None) -> str:
    """A share as a percentage; a dash for none."""
    return "–" if fraction is None or not np.isfinite(fraction) else f"{fraction * 100:.0f}%"


def travel_text(value_um: float) -> str:
    """A focus travel in µm, or in mm from 1 mm."""
    return f"{value_um / 1000:+.2f} mm" if abs(value_um) >= 1000.0 else f"{value_um:+.0f} µm"
