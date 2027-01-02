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
from datetime import datetime

import numpy as np

from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_advice import (
    CARE,
    CARE_FACTOR,
    MUST,
    RELAXED,
    HolderAdvice,
    ShimAdvice,
    ToleranceAdvice,
    advise,
)
from raycrafter.core.tolerance_analyses import (
    MOST_LIMIT_FACTOR,
    ToleranceResult,
)
from raycrafter.core.tolerance_set import (
    MIRROR_ERRORS_OF_TOLERANCE,
    SOURCE_KIND,
    SOURCE_TOLERANCE_OF,
    TOLERANCE_NAMES,
)
from raycrafter.core.tolerancing import FieldGrid
from raycrafter.report import (
    report_page,
    report_sections,
    tolerance_charts,
    tolerance_checked,
    tolerance_figures,
)
from raycrafter.report.figures import figure_to_inline_svg
from raycrafter.report.page_server import with_file_save_button
from raycrafter.report.report_cards import card_html
from raycrafter.report.tolerance_data import data_script
from raycrafter.report.tolerance_explanations import TOLERANCE_EXPLANATIONS
from raycrafter.report.tolerance_figures import tolerance_text
from raycrafter.report.tolerance_light import light_words
from raycrafter.report.tolerance_summary import (
    END_OF_RANGE,
    headline,
    keep_place_script,
    limit_text,
    live_banner_html,
    share_text,
    top_cards,
)
from raycrafter.report.viewer_3d import json_for_script

STATUS_WORDS = {MUST: "must", CARE: "take care", RELAXED: "relaxed"}
# A shape for each, so that the status does not rest on colour alone.
STATUS_MARKS = {MUST: "■", CARE: "▲", RELAXED: "●"}
TOLERANCE_WORDS = {
    "decentre_mm": "Decentre",
    "tilt_deg": "Tilt",
    "gap_mm": "Gap behind",
    "focal_length_percent": "Focal length",
    "centre_thickness_mm": "Centre thickness",
    "wedge_deg": "Wedge",
    "turn_deg": "Turn",
}
# The x error that a tolerance's holder-spec column shows (its y twin costs the same).
ERROR_OF_COLUMN = {
    "decentre_mm": "decentre_x_mm",
    "tilt_deg": "tilt_x_deg",
    "gap_mm": "gap_mm",
    "focal_length_percent": "focal_length_percent",
    "centre_thickness_mm": "centre_thickness_mm",
    "wedge_deg": "wedge_x_deg",
    "turn_deg": "turn_deg",
}


# Which kind of tolerance an error is of, and its direction in words.
KIND_OF_ERROR = {
    error: name for name, errors in MIRROR_ERRORS_OF_TOLERANCE.items() for error in errors
}
AXIS_WORDS = {
    "decentre_x_mm": "in x",
    "decentre_y_mm": "in y",
    "decentre_z_mm": "along the axis",
    "tilt_x_deg": "about x",
    "tilt_y_deg": "about y",
    "wedge_x_deg": "about x",
    "wedge_y_deg": "about y",
}


def build_tolerance_report(
    result: ToleranceResult, title: str = "", state: OpticalState | None = None
) -> str:
    """The whole report of a tolerance analysis as one HTML document.

    Parameters
    ----------
    result : ToleranceResult
        What ``tolerance_analyses.run_tolerance_analysis`` found. While its Monte Carlo is
        still running (``monte_carlo.is_complete`` False) the page says how far it has got and
        reloads itself (``tolerance_summary.live_banner_html``).
    title : str
        The design's name, for the heading; by default its elements are listed.
    state : OpticalState, optional
        The design, drawn at the top of the report; left out if not given. With it the page
        also holds its numbers and the design, to be read again (``tolerance_data``).
    """
    advice = advise(result)
    finding, finding_context = headline(result, advice)
    # The elements of a part in one housing all have its name
    repeated = {
        index
        for each in result.tolerance_set.get("assemblies", [])
        if each.get("is_one_part")
        for index in each["elements"][1:]
    }
    design_name = title or ", ".join(
        name for index, name in enumerate(result.element_names) if index not in repeated
    )
    cards = top_cards(result, advice, state)
    cards.append(
        card_html(
            "tol_ranked",
            "Which errors cost most",
            "Each error alone at its tolerance; the costliest first"
            + (", with or without the shim" if result.compensator_gaps else ""),
            tolerance_charts.ranked_html(result),
            "span-6",
        )
    )
    cards.append(
        card_html(
            "tol_holder",
            "Holder spec",
            html.escape(
                f"The tolerance assumed for each part, and the limit: how large the error may be, "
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
                    html.escape(_shim_subtitle(shim)),
                    figure_to_inline_svg(tolerance_figures.draw_shim(result, number)),
                    "span-3",
                )
            )
        if advice.loses_light:
            cards.append(
                card_html(
                    "tol_light",
                    "Light lost in real builds",
                    "What the rims and apertures let through, in the field that loses most",
                    _light_table(result, advice),
                    "span-6",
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
    header = f"""<header class="hero tolerance">
    <p class="when">Tolerance report &middot; {html.escape(design_name)} &middot; generated
      {generated} by RayCrafter in {result.seconds:.0f} s</p>
    <h1 class="finding">{html.escape(finding)}</h1>
    <p class="finding-context">{html.escape(finding_context)}</p>
    <p class="finding-context"><b>Light</b>: {html.escape(light_words(result, state))}.</p>
  </header>"""
    readings = {
        "verdict": "The design is blurred before any build error"
        if advice.design_is_blurred
        else f"9 builds in 10 reach a worst Strehl ratio of {advice.nine_in_ten_strehl:.2f}, "
        f"the typical build {advice.median_strehl:.2f}",
        "errors": f"{len(result.sensitivity)} errors tested, each alone at its tolerance",
    }
    if result.monte_carlo is not None:
        readings["builds"] = f"{result.monte_carlo.builds} simulated builds"
    parts, part_names = report_sections.parts_html(
        cards,
        readings,
        sections=report_sections.TOLERANCE_SECTIONS,
        cards_of_section=report_sections.TOLERANCE_CARDS_OF_SECTION,
    )
    page = report_page.page_html(
        title=f"Tolerance report: {design_name}",
        header=header,
        notes=tolerance_checked.not_checked_html(result.checked_parts) + live_banner_html(result),
        sections=parts,
        section_names=part_names,
        legend="",
        explanation_json=explanation_json,
        # no 3D view here: the numbers, for reading the page again (``tolerance_data``)
        scene_scripts="" if state is None else data_script(result, state, title),
        scripts=("charts.js", "tolerance.js"),
        head_script=keep_place_script(),
        footer="Click the ? beside any card to see what it shows. Esc closes the note. "
        "Keys: j and k between sections, / to jump to a card.",
    )
    return with_file_save_button(page)


def _shown_names(parts: list[dict]) -> list[str]:
    """The kinds of tolerance the tables have a column for: all but the turn, which only a
    cylindrical or rectangular lens has (#402), unless one of ``parts`` has one."""
    has_turn = any(part.get("turn_deg") for part in parts)
    return [name for name in TOLERANCE_NAMES if name != "turn_deg" or has_turn]


def _placed_parts(settings: dict) -> list[dict]:
    """The rows of the tables of tolerances: the source first (#254), if its placing is
    included and any of its tolerances means something for the design, then each lens and mirror, that
    which sends the light back (#588) too, in the order the light meets them."""
    source = settings.get("source")
    has_source = (
        source is not None
        and SOURCE_KIND in settings["included_tolerances"]
        and any(source[name] for name in TOLERANCE_NAMES)
    )
    parts: list[dict] = [*settings["lenses"], *settings["mirrors"]]
    if "return_mirror" in settings:
        parts.append(settings["return_mirror"])
    parts += [
        {
            **body,
            "name": body["name"] if body.get("is_one_part") else f"{body['name']}, as one body",
        }
        for body in settings.get("assemblies", [])
    ]
    parts.sort(key=lambda part: part.get("elements", [part["element"]])[0])
    return [source, *parts] if source is not None and has_source else parts


def _holder_table(result: ToleranceResult, advice: ToleranceAdvice) -> str:
    """The holder spec: a row for the source and for each lens and mirror, a column for each kind of
    tolerance. Where its errors in x, y and z differ, the cell is the tightest one's, and says so."""
    by_lens: dict[int, dict[str, list[HolderAdvice]]] = {}
    placed = _placed_parts(result.tolerance_set)
    # A part in one housing has one row: the gap behind it is that behind its last element
    row_of = {part["elements"][-1]: part["element"] for part in placed if part.get("is_one_part")}
    for holder in advice.holders:
        kind = KIND_OF_ERROR[holder.error]
        row_index = row_of.get(holder.element_index, holder.element_index)
        by_lens.setdefault(row_index, {}).setdefault(kind, []).append(holder)
    rows_by_error = {(row.term.element_index, row.term.error): row for row in result.sensitivity}
    lenses = {lens["element"]: lens for lens in placed}
    shimmed_rows = {row_of.get(gap, gap) for gap in result.compensator_gaps}
    included = result.tolerance_set["included_tolerances"]
    columns = [
        name
        for name in _shown_names(list(lenses.values()))
        if name in included or (SOURCE_KIND in included and name in SOURCE_TOLERANCE_OF)
    ]
    head = "".join(f'<th data-sort="number">{TOLERANCE_WORDS[name]}</th>' for name in columns)
    body: list[str] = []
    for index, lens in lenses.items():
        cells = []
        for name in columns:
            found = by_lens.get(index, {}).get(name)
            if not found:  # no such error: the gap shimmed, to the image, or no glass
                shimmed = name == "gap_mm" and index in shimmed_rows
                cells.append(f'<td data-value="-1">{"shimmed" if shimmed else "n/a"}</td>')
                continue
            holder = min(found, key=_room)
            axis = f"<br>{AXIS_WORDS[holder.error]}" if len(found) > 1 else ""
            limit_words = "–" if holder.limit is None else limit_text(holder)
            row = rows_by_error.get((holder.element_index, holder.error))
            drop = "" if row is None else f"<br>drop {-row.strehl_change:.3f}"
            lost = 0.0 if row is None else -row.strehl_change
            mark = f"{STATUS_MARKS[holder.status]} {STATUS_WORDS[holder.status]}"
            if advice.design_is_blurred and holder.status == RELAXED:
                mark = "not known"
            cells.append(
                f'<td class="{holder.status}" data-element="{holder.element_index}" '
                f'data-error="{html.escape(holder.error)}" data-value="{lost:.6f}" '
                f'title="{html.escape(lens["basis"][name])}">'
                f'<span class="status-mark">{mark}</span><br>'
                f"±{tolerance_text(holder.tolerance, holder.error)} → "
                f"{html.escape(limit_words)}{drop}{axis}</td>"
            )
        body.append(
            f'<tr data-value="{len(body)}"><td>{html.escape(lens["name"])}</td>{"".join(cells)}</tr>'
        )
    note = (
        "<ul class='notes'><li>Each cell: the tolerance assumed → the limit, and the drop of the "
        "worst Strehl ratio at the tolerance (with compensators). Red: the limit is below the "
        f"tolerance; amber: within {CARE_FACTOR:g} times it; a dash: no limit within "
        f"{MOST_LIMIT_FACTOR:g} times it. Hover over a cell for where its tolerance comes "
        "from.</li><li>Decentre, tilt and wedge are each for x and y alike on a round design; "
        "on any other the direction that can take least is shown.</li>"
        "<li>The source's gap behind is its distance to the first lens.</li></ul>"
    )
    return (
        f'<div class="table-scroll"><table class="data numbers sortable holder-table">'
        f'<thead><tr><th data-sort="order">Part</th>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
        f"{note}{_one_lens_note(result)}"
    )


def _room(holder: HolderAdvice) -> tuple[float, float]:
    """How much room an error has, to find the tightest: its limit against its tolerance, then the
    Strehl ratio it costs."""
    ratio = float("inf") if holder.limit is None else holder.limit / holder.tolerance
    return ratio, holder.strehl_change


def _one_lens_note(result: ToleranceResult) -> str:
    """Under the holder spec: the window's dialog sets the tolerances of every lens at once;
    one lens's own are set through an AI assistant or a script (#255). The example names the
    lens whose error costs most."""
    ranked = result.ranked()
    of_parts = [each.term.element_index for each in ranked if each.term.element_index >= 0]
    index = of_parts[0] if of_parts else 0  # not the source nor a whole assembly: they are no part
    lens = html.escape(result.name_of(index)) if result.element_names else "the first lens"
    return (
        '<div class="ask-ai"><b>Want to try a better holder for one lens, or a different spec '
        "for one part?</b> Ask the AI assistant connected to RayCrafter, e.g. "
        f"<i>“Re-run the tolerance analysis with the {lens} held to ±20 µm”</i> or "
        f"<i>“What if the {lens} is decentred 80 µm?”</i>. It can set any lens's own "
        "tolerances, try what-if builds and explain this report. The Tolerance analysis dialog "
        "sets every lens at once. From a script: <code>bench.set_element_tolerances(...)</code>."
        "</div>"
    )


# The middle 9 builds in 10, as the focus travel of the verdict.
NINE_IN_TEN_PERCENTILES = (5, 50, 95)


def _other_effects_table(result: ToleranceResult) -> str:
    """What the errors do besides blurring: the median build and the range of 9 in 10."""
    monte_carlo = result.monte_carlo
    assert monte_carlo is not None
    rows = [
        ("Image of the axis moved (µm)", monte_carlo.axis_image_um, "{:.1f}"),
        ("Chief ray angle on the axis (°)", monte_carlo.axis_angle_deg, "{:.3f}"),
        ("Field scale change (%)", monte_carlo.scale_change_percent, "{:+.3f}"),
        ("Focus travel from the last lens (µm)", monte_carlo.refocus_um, "{:+.0f}"),
        (
            "Object focus travel, away from the first lens (µm)",
            monte_carlo.object_change_um,
            "{:+.0f}",
        ),
        ("Image plane position on the bench (µm)", monte_carlo.image_shift_um, "{:+.0f}"),
        ("Focal plane tilt (mrad)", monte_carlo.focal_tilt_mrad, "{:.2f}"),
        ("Focal surface P-V, tilt included (µm)", monte_carlo.focal_pv_um, "{:.0f}"),
    ]
    body = []
    for label, values, form in rows:
        finite = values[np.isfinite(values)]
        if not finite.size:
            continue
        low, middle, high = np.percentile(finite, NINE_IN_TEN_PERCENTILES)
        body.append(
            f"<tr><td>{html.escape(label)}</td><td>{form.format(middle)}</td>"
            f"<td>{form.format(low)} to {form.format(high)}</td></tr>"
        )
    vignetted = float(monte_carlo.vignetted.mean())
    note = ""
    if vignetted > 0.0:
        note = (
            f"<ul class='notes'><li>{share_text(vignetted)} of builds lose some light at a rim or "
            "aperture in some field.</li></ul>"
        )
    return (
        '<div class="table-scroll"><table class="data numbers"><tr><th>Effect</th>'
        "<th>Median build</th>"
        f"<th>9 builds in 10 (5th to 95th percentile)</th></tr>{''.join(body)}</table></div>{note}"
    )


MOST_LIGHT_ERRORS = 5  # listed


def _light_table(result: ToleranceResult, advice: ToleranceAdvice) -> str:
    """The light through in the design and in builds, and the errors that cost most of it."""
    rows = [
        ("Perfect alignment", advice.design_through),
        ("Typical (median) build", advice.median_through),
        ("9 builds in 10 let through at least", advice.nine_in_ten_through),
    ]
    first = "".join(
        f"<tr><td>{words}</td><td>{share * 100:.1f} %</td></tr>" for words, share in rows
    )
    costly = sorted(result.sensitivity, key=lambda row: row.light_change)[:MOST_LIGHT_ERRORS]
    second = "".join(
        f"<tr><td>{html.escape(row.term.name)}</td>"
        f"<td>±{html.escape(tolerance_text(row.term.tolerance, row.term.error))}</td>"
        f"<td>−{-row.light_change * 100:.1f} %</td></tr>"
        for row in costly
        if row.light_change < -0.0005
    )
    if second:
        second = (
            '<div class="table-scroll"><table class="data numbers"><tr><th>Error, alone</th>'
            f"<th>Its tolerance</th><th>Light lost</th></tr>{second}</table></div>"
        )
    return (
        '<div class="table-scroll"><table class="data numbers"><tr><th></th>'
        f"<th>Light through</th></tr>{first}</table></div>{second}"
        "<ul class='notes'><li>Only what is stopped at a rim or an aperture: reflections and "
        "absorption are not counted. The Strehl ratio says nothing of this light: it is measured on "
        "what gets through.</li></ul>"
    )


def _method_html(result: ToleranceResult) -> str:
    settings = result.tolerance_set
    grid = result.grid
    wavelengths = ", ".join(f"{value:g} nm" for value in grid.wavelengths_nm)
    if result.evaluation_z_mm is None:
        compensators = "the image plane, refocused for each build"
        if result.grid.sets_object:
            compensators = "the object's distance and the image plane, set for each build"
    else:  # the plane every build is judged at (#253)
        compensators = (
            f"the evaluation plane (z = {result.evaluation_z_mm:.1f} mm, where every build is "
            "judged; the image plane is not moved), refocused for each build"
        )
    if result.compensator_gaps:
        how = "picked automatically" if result.gap_was_picked else "chosen for the design"
        gaps = ", ".join(result.gap_name(index) for index in result.compensator_gaps)
        compensators += f"; the gap {gaps} ({how}), shimmed for each build"
    elif settings["auto_pick_gap"]:
        compensators += (
            "; no gap was worth shimming (each that can be adjusted was tried, against the two "
            "focal-length errors that cost most)"
            if result.gap_pick_scores
            else "; no gap was tried (none can be adjusted, or no focal-length error is included)"
        )
    errors = ", ".join(
        "the source's placing" if name == SOURCE_KIND else TOLERANCE_WORDS[name].lower()
        for name in settings["included_tolerances"]
    )
    parts = _placed_parts(settings)
    lens_rows, footnotes = _tolerance_rows(parts)
    head = "".join(f"<th>{TOLERANCE_WORDS[name]}</th>" for name in _shown_names(parts))
    monte_carlo = (
        f"{result.monte_carlo.builds} builds, every error drawn at once, independently and "
        f"uniformly within ± its tolerance (seed {result.monte_carlo.seed}: the same seed gives "
        "the same builds)."
        + (
            " With refocus alone they are the same builds, but the gap not shimmed has its own "
            "error too."
            if result.compensator_gaps
            else ""
        )
        if result.monte_carlo is not None
        else "not run; the build quality is only an estimate from the sensitivities: the "
        "design's worst Strehl ratio less the root-sum-square of each error's loss at its "
        "tolerance (x and y errors each counted)."
    )
    items = [
        f"<b>Fields</b>: {_fields_text(grid)}",
        f"<b>Wavelengths</b>: {wavelengths}.",
        "<b>Image quality</b>: the Strehl ratio of each field, from the peak of its point spread "
        "function (RayCrafter's own wavefront, rays on a square grid over the pupil so each "
        "stands for the same area, as the window's Strehl ratio). A build scores its "
        "<b>worst</b> field.",
        f"<b>Compensators</b>: {compensators}. The plane is put where the worst field is "
        "best (one plane for all), searched around each build's own focus. "
        + (
            "Each field is then judged at its own best focus, so field curvature and a tilted "
            "focal plane do not count. "
            if grid.own_focus
            else ""
        )
        + "A shimmed gap is set "
        "for the smallest mean wavefront error over the fields, within ±2 mm and at least 0.1 mm "
        "from touching.",
        f"<b>Errors included</b>: {html.escape(errors)}. Decentre moves a whole lens across the "
        "axis; tilt turns it about the middle of its thickness; a mirror is moved as one body, along "
        "the axis too, tipped, and turned in its mount, about the point where the axis meets it, "
        "while everything else stays put, so the light leaves the axis; wedge turns its back surface "
        "(a centring error of the glass); a focal-length error scales the shape of every surface, "
        "aspheric terms included, and the air inside a lens; a "
        "centre-thickness or gap error moves everything behind along the axis; a turn turns a "
        "cylindrical or rectangular lens about its own axis. The source "
        "(the scanner, input beam or object) may be off the axis, turned about where its light "
        "crosses the source plane, or nearer or further from the first lens; the lenses and "
        "the image plane stay put.",
        f"<b>Monte Carlo</b>: {monte_carlo}",
        f"<b>Holder spec</b>: each error alone, searched up to {MOST_LIMIT_FACTOR:g} times its "
        f"tolerance for where the worst Strehl ratio has dropped by {settings['strehl_drop']:g}. "
        "On a round design a y error costs what the same x error does, so only x is searched.",
        "<b>Left out</b>: surface form (irregularity, λ/4 for Thorlabs), glass index and its "
        "homogeneity, decentre between the two halves of a cemented doublet, coatings, mount stress "
        "and temperature; the detector's tilt; a stop off centre; a wave plate or polariser turned "
        "from its angle"
        + (
            ""
            if any(not each.get("is_one_part") for each in settings.get("assemblies", []))
            else "; and an assembly moving as one body (its lenses move one by one)"
        )
        + ". Allow some margin for them. Light that is lost costs nothing here: only sharpness is judged. Mirrors "
        "are taken as left with these errors, after any aligning.",
    ]
    items += [f"<b>Note</b>: {html.escape(note)}." for note in result.notes]
    return (
        '<div class="method"><ul>'
        + "".join(f"<li>{item}</li>" for item in items)
        + "</ul></div>"
        + f'<div class="table-scroll"><table class="data numbers"><tr><th>Part</th>{head}</tr>{lens_rows}</table></div>'
        + footnotes
    )


def _fields_text(grid: FieldGrid) -> str:
    """The points of the field a build is judged at, in words."""
    count = len(grid.points)
    if count == 1:
        return "the axis alone, as the design has no field off it."
    both_sides = (
        "A build's errors break the design's symmetry, so one side of the field is not enough."
    )
    start = f"{count} points from the largest field (±{grid.max_angle_deg:.3g}°): the axis, half "
    if grid.is_symmetric:
        return (
            f"{start}and full field in +x, −x, +y and −y, and the four diagonals at full field. "
            f"{both_sides}"
        )
    return f"{start}and full scan to both sides along the one scanner's line. {both_sides}"


# The marks that tie each tolerance to where it comes from, in the order they are first needed;
# numbers once these run out.
FOOTNOTE_MARKS = ("*", "†", "‡", "§", "¶", "‖")


def _tolerance_rows(lenses: list[dict]) -> tuple[str, str]:
    """The rows of the table of tolerances, each value marked with where it comes from, and
    the list of those sources below the table. The same source (e.g. "Thorlabs spec") has the
    same mark everywhere, so a long text is written once, not on every row."""
    marks: dict[str, str] = {}

    def mark(basis: str) -> str:
        if basis not in marks:
            count = len(marks)
            marks[basis] = FOOTNOTE_MARKS[count] if count < len(FOOTNOTE_MARKS) else str(count + 1)
        return marks[basis]

    rows = []
    for lens in lenses:
        cells = []
        for name in _shown_names(lenses):
            value = f"±{tolerance_text(lens[name], ERROR_OF_COLUMN[name])}" if lens[name] else "n/a"
            basis = lens["basis"][name]
            if not basis:  # nothing to say: the source has no focal length, say
                cells.append(f"<td>{value}</td>")
                continue
            cells.append(
                f'<td title="{html.escape(basis)}">{value}'
                f"<sup>{html.escape(mark(basis))}</sup></td>"
            )
        rows.append(f"<tr><td>{html.escape(lens['name'])}</td>{''.join(cells)}</tr>")
    notes = "".join(
        f"<li><sup>{html.escape(symbol)}</sup> {html.escape(basis)}</li>"
        for basis, symbol in marks.items()
    )
    return "".join(rows), f'<ul class="footnotes">{notes}</ul>'


def _shim_subtitle(shim: ShimAdvice) -> str:
    """How far a gap was changed over the builds, or that it ran to the end of its range."""
    moved = (
        f"{share_text(shim.at_limit_share)} of builds put it at {END_OF_RANGE}"
        if shim.runs_to_limit
        else f"9 builds in 10 change it by {shim.range_90_mm[0]:+.2f} to "
        f"{shim.range_90_mm[1]:+.2f} mm"
    )
    needless = "" if shim.helps else "; it wins too little to matter"
    return f"Design length {shim.nominal_mm:.2f} mm; {moved}{needless}"


def _focal_subtitle(advice: ToleranceAdvice) -> str:
    return (
        f"9 builds in 10 tilt it by at most {advice.focal_tilt_90_mrad:.1f} mrad "
        f"({advice.edge_defocus_90_um:.0f} µm at the edge of the field); once untilted it is "
        f"flat to {advice.focal_flatness_90_um:.0f} µm (the design: "
        f"{advice.focal_flatness_design_um:.0f} µm)"
    )
