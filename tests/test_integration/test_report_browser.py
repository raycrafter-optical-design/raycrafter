"""The HTML report in a real browser (skipped where no browser is installed)."""

import io
import re
import threading
import time
from pathlib import Path

import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.examples import parabolic_scan_engine, parabolic_scan_engine_catalogue
from raycrafter.core.state import state_to_dict
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerances import set_tolerances
from raycrafter.report import build_report_html, two_photon_images_report
from raycrafter.report.html_report import build_report_from_data
from raycrafter.report.late_panel import LatePanel
from raycrafter.report.live_report import LiveReport
from raycrafter.report.live_server import LiveReportServer
from raycrafter.report.tolerance_data import read_data
from raycrafter.report.tolerance_process import _answer
from raycrafter.report.tolerance_report import build_tolerance_report
from tests.test_unit.test_bench_tolerances import expander
from tests.test_unit.test_tolerance_analyses import doublet_pair_state
from tests.test_unit.test_tolerance_coverage import FOLD, folded_bench
from tests.test_unit.test_two_photon_images import made_up_images, scan_bench


@pytest.fixture
def report_page(browser, focused_model, tmp_path):
    """The report of ``focused_model`` open in a page, with the errors the page raised."""
    path = tmp_path / "report.html"
    path.write_text(build_report_html(focused_model), encoding="utf-8")
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    page.wait_for_timeout(1000)
    yield page, errors
    page.close()


def test_the_3d_view_unpacks_and_draws(report_page):
    """The viewer, three.js and the scene are packed in the page and unpacked on loading."""
    page, errors = report_page
    assert errors == []
    assert page.evaluate("globalThis.raycrafterScene.format") == "raycrafter-scene"
    message = page.locator("#viewer3d-message")
    if message.is_visible():  # no WebGL here; the page then says so
        pytest.skip(message.text_content())
    assert page.locator("#viewer3d canvas").count() == 1


def popover_places(page, align: str) -> list[dict]:
    """For every visible "?": the boxes of the icon and of the note it opens, and the window's
    height, with the "?" scrolled to ``align`` ("center" or "end") of the window."""
    places = []
    for button in page.locator(".help:visible").all():
        button.evaluate("(element, align) => element.scrollIntoView({block: align})", align)
        button.click()
        places.append(
            page.evaluate(
                """(key) => {
                  const icon = document.querySelector(`.help[data-key="${key}"]`).getBoundingClientRect();
                  const note = document.getElementById('explain').getBoundingClientRect();
                  return {key, icon: [icon.top, icon.bottom], note: [note.top, note.bottom],
                          height: window.innerHeight};
                }""",
                button.get_attribute("data-key"),
            )
        )
        page.keyboard.press("Escape")
    return places


def check_popovers_open_below_the_icon(page):
    """Where there is room the note opens below its "?"; otherwise above; never off the window."""
    centred = popover_places(page, "center")
    assert len(centred) >= 5
    for place in centred:
        assert place["note"][0] >= place["icon"][1], place["key"]  # below, with room below
        assert place["note"][1] <= place["height"], place["key"]  # and on the screen
    for place in popover_places(page, "end"):  # no room below: it may flip up, still on screen
        assert place["note"][0] >= 0 and place["note"][1] <= place["height"], place["key"]
        assert place["note"][0] >= place["icon"][1] or place["note"][1] <= place["icon"][0]


def test_the_design_reports_notes_open_below_their_question_mark(report_page):
    check_popovers_open_below_the_icon(report_page[0])


def test_the_tolerance_reports_notes_open_below_their_question_mark(browser, tmp_path):
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["tilt_deg"])
    result = run_tolerance_analysis(state, monte_carlo=False)
    path = tmp_path / "tolerance.html"
    path.write_text(build_tolerance_report(result, "Pair", state), encoding="utf-8")
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.goto(path.as_uri())
    check_popovers_open_below_the_icon(page)
    page.close()


def mtf_chart(page):
    """The MTF card's chart, scrolled into view."""
    chart = page.locator(".card:has(.help[data-key='mtf']) .chart")
    chart.scroll_into_view_if_needed()
    return chart


def test_the_curves_are_drawn_and_a_hover_reads_every_series(report_page):
    page, errors = report_page
    chart = mtf_chart(page)
    assert errors == []
    assert page.locator(".chart-frame > svg").count() >= 10  # the report's curves
    box = chart.locator(".chart-frame > svg").bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    tip = chart.locator(".chart-tip")
    assert tip.is_visible()
    text = tip.inner_text()
    assert text.startswith("spatial frequency (cycles/mm) =")
    assert "tangential:" in text and "sagittal:" in text and "diffraction limit:" in text
    page.mouse.move(0, 0)
    assert not tip.is_visible()


def test_the_legend_hides_a_series_and_a_box_zooms_until_double_click(report_page):
    page, _errors = report_page
    chart = mtf_chart(page)
    curves = chart.locator(".chart-frame > svg g[clip-path] > path[fill='none']")
    shown = curves.count()
    chart.get_by_role("button", name="tangential", exact=True).click()
    assert curves.count() == shown - 1
    chart.get_by_role("button", name="tangential", exact=True).click()
    assert curves.count() == shown

    svg = chart.locator(".chart-frame > svg")
    first_tick = svg.locator(".chart-text text").first.text_content()
    box = svg.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.4, box["y"] + box["height"] * 0.3)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.7, box["y"] + box["height"] * 0.6, steps=4)
    page.mouse.up()
    assert chart.get_by_role("button", name="Reset zoom").is_visible()
    assert svg.locator(".chart-text text").first.text_content() != first_tick
    svg.dblclick(position={"x": box["width"] * 0.5, "y": box["height"] * 0.5})
    assert not chart.get_by_role("button", name="Reset zoom").is_visible()
    assert svg.locator(".chart-text text").first.text_content() == first_tick


def test_a_chart_downloads_its_numbers_as_csv(report_page):
    page, _errors = report_page
    chart = mtf_chart(page)
    with page.expect_download() as download_info:
        chart.get_by_role("button", name="CSV").click(force=True)
    download = download_info.value
    assert download.suggested_filename == "mtf.csv"
    lines = Path(download.path()).read_text(encoding="utf-8").splitlines()
    assert lines[0] == '"series","spatial frequency (cycles/mm)","modulation"'
    assert any(line.startswith('"tangential",') for line in lines)


def test_a_chart_follows_the_width_of_its_card(report_page):
    page, errors = report_page
    chart = mtf_chart(page)
    wide = chart.locator(".chart-frame > svg").bounding_box()["width"]
    page.set_viewport_size({"width": 1100, "height": 900})
    page.wait_for_timeout(300)
    narrow = mtf_chart(page).locator(".chart-frame > svg").bounding_box()["width"]
    assert narrow < wide and errors == []


def test_the_page_fits_a_phone(report_page):
    page, errors = report_page
    page.set_viewport_size({"width": 390, "height": 800})
    page.wait_for_timeout(300)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    assert errors == []


def test_a_section_folds_and_a_link_to_it_opens_it(report_page):
    page, _errors = report_page
    part = page.locator("#sec-image")
    part.locator(".part-toggle").click()
    assert not part.locator(".part-body").is_visible()
    page.locator("nav.sections a[href='#sec-image']").click()
    assert part.locator(".part-body").is_visible()


def test_the_page_stays_warm_paper_in_a_dark_browser_and_prints_plain(report_page):
    """Rob 261206: no dark theme; the browser's dark setting changes nothing."""
    page, _errors = report_page
    light = page.evaluate("getComputedStyle(document.body).backgroundColor")
    page.emulate_media(color_scheme="dark")
    assert page.evaluate("getComputedStyle(document.body).backgroundColor") == light
    page.emulate_media(media="print", color_scheme="dark")
    assert page.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(255, 255, 255)"
    assert not page.locator("nav.sections").is_visible()
    page.emulate_media(media="screen", color_scheme="light")


@pytest.fixture
def fields_page(browser, focused_model, tmp_path):
    """The report of a design with two fields, open in a page."""
    focused_model.add_field().angle_deg = 3.0
    path = tmp_path / "report.html"
    path.write_text(build_report_html(focused_model), encoding="utf-8")
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    page.wait_for_timeout(1000)
    yield page, errors
    page.close()


def visible_count(page, selector: str) -> int:
    return page.evaluate(
        "(selector) => [...document.querySelectorAll(selector)]"
        ".filter(element => getComputedStyle(element).display !== 'none').length",
        selector,
    )


def test_a_field_chip_hides_and_shows_that_field_in_every_plot_and_in_3d(fields_page):
    page, errors = fields_page
    assert page.locator(".field-chip").count() == 2
    before = visible_count(page, '.linked[data-field="1"]')
    assert before > 0 and visible_count(page, '.linked[data-field="0"]') > 0
    page.locator('.field-chip[data-field="1"]').click()
    assert visible_count(page, '.linked[data-field="1"]') == 0
    assert visible_count(page, '.linked[data-field="0"]') > 0
    assert page.evaluate("[...globalThis.raycrafterHiddenFields]") == [1]
    page.locator('.field-chip[data-field="1"]').click()
    assert visible_count(page, '.linked[data-field="1"]') == before
    assert errors == []


def test_the_grid_of_scan_points_hides_a_whole_line(browser, tmp_path):
    """The angle at the end of a row hides its five scan points, and brings them back."""
    model = OpticalModel(empty=True)
    model.state = parabolic_scan_engine()
    path = tmp_path / "scan.html"
    path.write_text(build_report_html(model), encoding="utf-8")
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.goto(path.as_uri())
    line = page.locator(".scan-line").first
    numbers = [int(each) for each in line.get_attribute("data-fields").split()]
    line.click()
    assert page.evaluate("[...globalThis.raycrafterHiddenFields]") == numbers
    assert page.locator('.scan-dot[aria-pressed="false"]').count() == 5
    assert page.locator("#card-footprint_diagram .linked.field-hidden").count() >= 5
    line.click()
    assert page.evaluate("[...globalThis.raycrafterHiddenFields]") == []
    for width in (1400, 800):  # the bar is higher where it wraps: a section stays clear of it
        page.set_viewport_size({"width": width, "height": 900})
        page.wait_for_timeout(200)
        page.evaluate("document.querySelector('#sec-wavefront').scrollIntoView()")
        page.wait_for_timeout(200)
        bar = page.locator("nav.sections").bounding_box()
        section = page.locator("#sec-wavefront").bounding_box()
        assert section["y"] >= bar["y"] + bar["height"]
    page.close()


def test_the_maps_over_a_scan_are_drawn_and_a_hover_reads_the_cell(browser, tmp_path):
    """#645: both maps, every cell with its value, and both values in the read-out."""
    model = OpticalModel(empty=True)
    model.state = parabolic_scan_engine_catalogue()
    path = tmp_path / "scan.html"
    path.write_text(build_report_html(model), encoding="utf-8")
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    card = page.locator("#card-scan_map")
    assert card.locator(".scan-map-view").count() == 2
    assert card.locator(".scan-cell-text").count() == 2 * 81
    card.locator(".scan-cell").first.hover()
    said = card.locator(".chart-tip:visible").text_content()
    assert "x=-10.00°, y=-10.00°" in said and "Strehl ratio" in said and "RMS wavefront" in said
    assert "waves astigmatism" in said and "defocus" not in said
    # With field curvature counted the values are worse, and the hover says why (#647)
    before = card.locator(".scan-cell-text").all_text_contents()
    box = card.get_by_label("Ignore field curvature and tilt")
    assert box.is_checked() and card.locator(".scan-map-notes:visible").count() <= 1
    box.click()
    after = card.locator(".scan-cell-text").all_text_contents()
    assert len(after) == 2 * 81 and float(after[0]) < float(before[0])
    card.locator(".scan-cell").first.hover()
    assert "waves defocus" in card.locator(".chart-tip:visible").text_content()
    box.click()
    assert card.locator(".scan-cell-text").all_text_contents() == before
    assert errors == []
    page.close()


def test_resting_on_a_field_chip_dims_the_other_fields(fields_page):
    page, _errors = fields_page
    page.locator('.field-chip[data-field="1"]').hover()
    assert page.locator('.linked[data-field="0"].field-dim').count() > 0
    assert page.locator('.linked[data-field="1"].field-dim').count() == 0
    page.mouse.move(5, 500)
    assert page.locator(".field-dim").count() == 0


def test_a_lens_in_the_ray_diagram_names_itself_and_picks_its_row(fields_page):
    page, _errors = fields_page
    lens = page.locator('#card-rays .linked[data-element="0"]').first
    lens.scroll_into_view_if_needed()
    box = lens.bounding_box()
    page.mouse.move(
        box["x"] + box["width"] / 2, box["y"] + 0.15 * box["height"]
    )  # clear of the rays
    tip = page.locator("#part-tip")
    assert (
        tip.is_visible()
        and "ACT508-200-A" in tip.text_content()
        and "f = 200" in tip.text_content()
    )
    page.mouse.down()
    page.mouse.up()
    assert "picked" in page.locator('tr.part-row[data-element="0"]').get_attribute("class")


def test_the_3d_layers_and_a_hidden_field_switch_the_scene_objects(fields_page):
    page, _errors = fields_page
    if page.locator("#viewer3d-message").is_visible():
        pytest.skip("no WebGL here")
    page.locator('.layer[data-layer="rays"]').click()
    assert page.locator('.layer[data-layer="rays"]').get_attribute("aria-pressed") == "false"
    page.locator('.layer[data-layer="rays"]').click()
    with page.expect_download() as download:
        page.locator("#snapshot").click()
    assert download.value.suggested_filename == "raycrafter-3d.png"
    page.locator("#section-cut").fill("50")


@pytest.fixture(scope="module")
def tolerance_html():
    """A tolerance report with a few simulated builds (built once)."""
    state = doublet_pair_state()
    set_tolerances(
        state, included_tolerances=["decentre_mm", "tilt_deg"], monte_carlo_builds=12, seed=1
    )
    result = run_tolerance_analysis(state, monte_carlo=True)
    return build_tolerance_report(result, "Pair", state)


@pytest.fixture
def tolerance_page(browser, tolerance_html, tmp_path):
    path = tmp_path / "tolerance.html"
    path.write_text(tolerance_html, encoding="utf-8")
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    page.wait_for_timeout(500)
    yield page, errors
    page.close()


def test_the_tolerance_report_has_the_same_shell_and_fits_a_phone(tolerance_page):
    page, errors = tolerance_page
    assert page.locator("nav.sections a").count() == 4
    page.set_viewport_size({"width": 390, "height": 800})
    page.wait_for_timeout(300)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    assert errors == []


def test_the_yield_curve_reads_the_share_of_builds_and_a_click_keeps_it(tolerance_page):
    page, errors = tolerance_page
    chart = page.locator("#card-tol_yield .chart-frame")
    chart.scroll_into_view_if_needed()
    box = chart.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.5)
    tip = page.locator("#card-tol_yield .chart-tip")
    assert tip.is_visible() and "Worst Strehl ratio over the field = " in tip.text_content()
    assert "with compensators" in tip.text_content()
    page.mouse.click(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.5)
    kept = tip.bounding_box()  # where the kept read-out sits
    page.mouse.move(box["x"] + box["width"] * 0.12, box["y"] + box["height"] * 0.5)
    assert tip.bounding_box() == kept  # pinned: the pointer moving away does not move it
    page.mouse.click(box["x"] + box["width"] * 0.12, box["y"] + box["height"] * 0.5)  # frees it
    page.mouse.move(box["x"] + box["width"] * 0.14, box["y"] + box["height"] * 0.5)
    assert tip.bounding_box() != kept
    assert errors == []


def test_the_holder_table_sorts_by_the_column_clicked(tolerance_page):
    page, _errors = tolerance_page
    table = page.locator("table.holder-table")
    table.scroll_into_view_if_needed()
    names = lambda: table.locator("tbody tr td:first-child").all_text_contents()  # noqa: E731
    bench_order = names()
    values = lambda: [  # noqa: E731
        float(value)
        for value in table.locator("tbody tr td:nth-child(2)").evaluate_all(
            "cells => cells.map(cell => cell.dataset.value)"
        )
    ]
    table.locator("thead th:nth-child(2)").click()
    assert values() == sorted(values(), reverse=True)  # the largest loss first
    table.locator("thead th:first-child").click()
    assert names() == bench_order  # the first column restores the bench's order
    assert table.locator("td .status-mark").first.text_content().strip()  # status in words too


def test_a_ranked_bar_finds_its_error_in_the_holder_table(tolerance_page):
    page, _errors = tolerance_page
    rank = page.locator("li.rank").first
    rank.scroll_into_view_if_needed()
    element, error = rank.get_attribute("data-element"), rank.get_attribute("data-error")
    rank.hover()
    assert page.locator("td.linked-cell").count() == 1
    rank.click()
    cell = page.locator(f'.holder-table td[data-element="{element}"][data-error="{error}"]')
    assert "picked-cell" in cell.get_attribute("class")


@pytest.fixture
def comparison_page(browser, focused_model, tmp_path):
    from raycrafter.core import OpticalModel
    from raycrafter.report.comparison import ComparedDesign, build_comparison_html

    designs = []
    for number, shift in enumerate((0.0, 0.5, 1.0)):
        model = OpticalModel()
        model.autofocus()
        model.state.image_z += shift
        designs.append(ComparedDesign(f"Design {number}", "", model.state))
    path = tmp_path / "compare.html"
    path.write_text(build_comparison_html(designs), encoding="utf-8")
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    page.wait_for_timeout(500)
    yield page, errors
    page.close()


def test_three_designs_fit_a_wide_window_without_scrolling_sideways(comparison_page):
    page, errors = comparison_page
    wide = page.evaluate(
        "(() => { const box = document.querySelector('.compare'); return [box.scrollWidth, box.clientWidth]; })()"
    )
    assert wide[0] <= wide[1]  # nothing is cut off at 1400 px
    assert errors == []


def test_the_design_names_stay_below_the_bar_while_the_page_scrolls(comparison_page):
    page, errors = comparison_page
    page.locator(".compare tbody").last.scroll_into_view_if_needed()
    page.wait_for_timeout(100)
    bar = page.locator("nav.sections").bounding_box()
    head = page.locator(".compare thead th").first.bounding_box()
    assert abs(head["y"] - (bar["y"] + bar["height"])) < 3
    assert errors == []


def test_a_click_on_a_row_title_folds_the_row_and_moves_nothing_beside_it(comparison_page):
    page, errors = comparison_page
    group = page.locator(".compare tbody.row-group").nth(1)
    toggle = group.locator(".row-toggle")
    toggle.scroll_into_view_if_needed()
    toggle.click()
    assert not group.locator("tr.row-cells").is_visible()
    assert toggle.get_attribute("aria-expanded") == "false"
    toggle.click()
    assert group.locator("tr.row-cells").is_visible()
    assert errors == []


def test_an_overlay_chart_reads_every_design(comparison_page):
    page, errors = comparison_page
    chart = page.locator("#sec-overlay .chart-frame").first
    chart.scroll_into_view_if_needed()
    box = chart.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    tip = page.locator("#sec-overlay .chart-tip").first
    assert tip.is_visible()
    for name in ("Design 0", "Design 1", "Design 2"):
        assert name in tip.text_content()
    assert errors == []


def test_a_click_on_a_plot_shows_it_large_and_the_arrows_step_through_the_designs(comparison_page):
    page, errors = comparison_page
    cell = page.locator("td.plot").first
    cell.scroll_into_view_if_needed()
    cell.click()
    assert page.locator("#enlarged").is_visible()
    title = page.locator(".enlarged-title").text_content()
    page.keyboard.press("ArrowRight")
    assert page.locator(".enlarged-title").text_content() != title
    page.keyboard.press("Escape")
    assert not page.locator("#enlarged").is_visible()
    assert errors == []


def current_section(page) -> str:
    return page.evaluate(
        "[...document.querySelectorAll('.part')]"
        ".filter(part => part.getBoundingClientRect().top <= 120).pop()?.id || ''"
    )


def test_j_and_k_step_between_sections(report_page):
    page, errors = report_page
    page.mouse.move(5, 300)
    page.keyboard.press("j")
    page.wait_for_timeout(900)
    first = current_section(page)
    assert first == "sec-layout"
    page.keyboard.press("j")
    page.wait_for_timeout(900)
    assert current_section(page) == "sec-rays"
    page.keyboard.press("k")
    page.wait_for_timeout(900)
    assert current_section(page) == "sec-layout"
    assert errors == []


def test_the_slash_jump_list_filters_and_goes_to_a_plot(report_page):
    page, _errors = report_page
    page.keyboard.press("/")
    assert page.locator("#jump").is_visible()
    page.keyboard.type("through")
    items = page.locator("#jump li")
    assert items.count() >= 1 and "Through-focus" in items.first.text_content()
    page.keyboard.press("Enter")
    page.wait_for_timeout(900)
    assert not page.locator("#jump").is_visible()
    box = page.locator("#card-through_focus").bounding_box()
    assert 0 <= box["y"] < 400  # scrolled into view


def test_the_data_button_downloads_every_plotted_curve_as_json(report_page):
    import json

    page, _errors = report_page
    with page.expect_download() as download:
        page.locator("#download-data").click()
    path = download.value.path()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["page"] and len(data["charts"]) >= 10
    assert {"plot", "name", "x_label", "series"} <= set(data["charts"][0])
    assert data["charts"][0]["series"][0]["x"]


def test_keys_typed_into_the_slider_or_with_a_modifier_do_not_move_the_page(report_page):
    page, _errors = report_page
    before = page.evaluate("window.scrollY")
    page.keyboard.press("Control+j")
    page.wait_for_timeout(300)
    assert page.evaluate("window.scrollY") == before


def test_the_live_report_saves_a_copy_that_does_not_poll_the_server(
    browser, focused_model, tmp_path
):
    """Save (top right of the live report) downloads a file that opens with no server and sends
    no request to it; the live page has no floating bar."""
    report = build_report_html(focused_model, "Test design")
    live_report = LiveReport(lambda design: report, min_interval_s=0.1)
    live_report.set_design(focused_model.state, "Test design")
    server = LiveReportServer(live_report)
    server.start()
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    try:
        deadline = time.monotonic() + 30
        while live_report.latest()[0] == 0:
            assert time.monotonic() < deadline, "no report built"
            time.sleep(0.05)
        page.goto(server.url)
        page.wait_for_selector("#save-button")
        save, bar = (
            page.locator("#save-button").bounding_box(),
            page.locator("nav.sections").bounding_box(),
        )
        assert save["y"] < bar["y"] + bar["height"] and save["x"] > bar["x"] + bar["width"] / 2
        with page.expect_download() as download:
            page.locator("#save-button").click()
        saved = tmp_path / download.value.suggested_filename
        assert re.fullmatch(r"Test_design_\d{8}\.html", saved.name)
        download.value.save_as(saved)
    finally:
        page.close()
        server.stop()
        live_report.stop()
    requests: list[str] = []
    offline = browser.new_page()
    offline.on("request", lambda request: requests.append(request.url))
    offline.goto(saved.as_uri())
    offline.wait_for_timeout(1500)
    assert offline.locator("#save-button").count() == 0
    assert [url for url in requests if url.startswith("http")] == []
    assert "revision?after" not in saved.read_text(encoding="utf-8")
    offline.close()


def test_the_tolerance_reports_save_button_saves_a_working_copy(browser, tmp_path):
    state = doublet_pair_state()
    set_tolerances(state, monte_carlo_builds=20)
    result = run_tolerance_analysis(state)
    path = tmp_path / "tolerance.html"
    path.write_text(build_tolerance_report(result, "doublets", state), encoding="utf-8")
    page = browser.new_page(accept_downloads=True)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    with page.expect_download() as download:
        page.locator("#save-button").click()
    assert download.value.suggested_filename.startswith("Tolerance_report_doublets_")
    saved = tmp_path / "saved.html"
    download.value.save_as(saved)
    assert read_data(saved.read_text(encoding="utf-8")) == read_data(
        path.read_text(encoding="utf-8")
    )

    # The copy draws the same charts, once, and can be saved again.
    charts = page.locator(".chart svg").count()
    page.goto(saved.as_uri())
    assert page.locator(".chart svg").count() == charts
    with page.expect_download() as download:
        page.locator("#save-button").click()
    again = tmp_path / "again.html"
    download.value.save_as(again)
    assert again.read_text(encoding="utf-8") == saved.read_text(encoding="utf-8")
    assert errors == []
    page.close()


def test_a_beam_expanders_tolerance_report_saves_with_its_numbers(browser, tmp_path):
    """Its numbers are put in at the end of the page's body once the page is built."""
    state = expander()
    set_tolerances(state, monte_carlo_builds=12)
    path = tmp_path / "expander.html"
    _answer({"state": state_to_dict(state), "title": "Wider", "path": str(path)}, io.StringIO())
    page = browser.new_page(accept_downloads=True)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    with page.expect_download() as download:
        page.locator("#save-button").click()
    saved = tmp_path / "saved.html"
    download.value.save_as(saved)
    numbers = read_data(path.read_text(encoding="utf-8"))
    assert numbers is not None
    assert read_data(saved.read_text(encoding="utf-8")) == numbers
    assert errors == []
    page.close()


def test_a_report_with_a_part_not_checked_can_be_saved_and_an_unfinished_one_not(browser, tmp_path):
    tools = folded_bench()
    tools.set_element_tolerances(FOLD, **{k: 0.0 for k in ("decentre_mm", "tilt_deg", "turn_deg")})
    state = tools.model.state
    result = run_tolerance_analysis(state, monte_carlo=False)
    html = build_tolerance_report(result, "Folded", state)
    path = tmp_path / "folded.html"
    path.write_text(html, encoding="utf-8")
    page = browser.new_page()
    page.goto(path.as_uri())
    assert page.locator(".live-banner.not-checked").count() == 1
    assert page.locator("#save-button").count() == 1
    filling_in = html.replace("live-banner not-checked", "live-banner")
    path.write_text(filling_in, encoding="utf-8")
    page.goto(path.as_uri())
    assert page.locator("#save-button").count() == 0
    page.close()


# ---------------------------------------- what a scan does to a two-photon image (#649)


@pytest.fixture
def images_page(browser, tmp_path, monkeypatch):
    """The report of a two-photon scan, its images made up, and the errors the page raised."""
    monkeypatch.setattr(
        two_photon_images_report, "compute_two_photon_images", lambda state: made_up_images()
    )
    model = OpticalModel(empty=True)
    model.state = scan_bench()
    path = tmp_path / "report.html"
    path.write_text(build_report_html(model), encoding="utf-8")
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    page.wait_for_timeout(800)
    yield page, errors
    page.close()


def test_the_pictures_of_a_scan_are_reached_with_tab_and_shown_large(images_page):
    page, errors = images_page
    pictures = page.locator(".scan-picture")
    tops = [pictures.nth(index).bounding_box()["y"] for index in range(3)]
    assert max(tops) - min(tops) < 2.0  # side by side
    pictures.nth(0).focus()
    page.keyboard.press("Tab")
    focused = "document.activeElement.dataset.title || document.activeElement.className"
    assert page.evaluate(focused) == "Dendrites with spines"
    page.keyboard.press("Enter")
    large, title = page.locator("#enlarged"), page.locator(".enlarged-title")
    assert large.is_visible() and title.text_content() == "Dendrites with spines"
    assert page.locator(".enlarged-plot image").count() == 9
    wide = page.locator(".enlarged-plot svg").bounding_box()["height"]
    assert wide > 1.4 * pictures.nth(1).bounding_box()["height"]
    page.keyboard.press("ArrowRight")
    assert title.text_content() == "Axons"
    page.keyboard.press("Tab")  # stays in it
    assert page.evaluate(focused) == "enlarged-close"
    page.keyboard.press("Enter")
    assert not large.is_visible() and page.evaluate(focused) == "Dendrites with spines"
    for close in (
        lambda: page.keyboard.press("Escape"),
        lambda: page.locator(".enlarged-plot").click(),
        lambda: page.mouse.click(5, 450),
    ):
        pictures.nth(2).click()
        assert large.is_visible()
        close()
        assert not large.is_visible()
    assert errors == []


def test_a_map_of_the_brightness_reads_out_under_the_pointer(images_page):
    page, errors = images_page
    drawing = page.locator(".brightness-map svg").nth(2)
    drawing.scroll_into_view_if_needed()
    box = drawing.bounding_box()
    left, bottom, width, height = two_photon_images_report.MAP_PLACE
    for share, strehl in ((0.5, 1.0), (0.0, 0.5)):  # the middle, and the left edge
        x = box["x"] + (left + (share + 0.002) * width) * box["width"]
        page.mouse.move(x, box["y"] + (1.0 - bottom - 0.5 * height) * box["height"])
        said = page.locator(".brightness-map .chart-tip").nth(2).inner_text().split("\n")
        assert said[0].startswith(f"x={10.0 * share - 5.0:.1f}°")
        assert said[1:] == [
            f"{100.0 * strehl:.0f} % of the brightest scan point",
            f"{strehl**-0.5:.2f} times the laser power makes up for it",
            f"Strehl ratio {strehl:.2f}",
        ]
    assert errors == []


def test_on_a_narrow_page_the_pictures_are_one_under_the_other(images_page):
    page, _errors = images_page
    page.set_viewport_size({"width": 420, "height": 800})
    page.wait_for_timeout(300)
    boxes = [page.locator(".scan-picture").nth(index).bounding_box() for index in range(3)]
    assert boxes[0]["y"] + boxes[0]["height"] < boxes[1]["y"] < boxes[2]["y"]
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_the_live_page_fills_the_images_in_when_they_are_ready(browser):
    ready = threading.Event()

    def work_out(design: dict) -> str:
        assert ready.wait(30.0)
        return two_photon_images_report.images_html(made_up_images())

    live_report = LiveReport(build_report_from_data, 0.1, LatePanel(work_out, ready.set))
    live_report.set_design(scan_bench(), "Test design")
    server = LiveReportServer(live_report)
    server.start()
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        deadline = time.monotonic() + 60
        while live_report.latest()[0] == 0:
            assert time.monotonic() < deadline, "no report built"
            time.sleep(0.05)
        page.goto(server.url)
        card = page.locator("#card-two_photon_images")
        for words in ("Image", "Map", "Graph"):
            assert card.get_by_text(f"{words} generating…").first.is_visible()
        height = card.bounding_box()["height"]
        assert page.locator("#card-two_photon svg").count() >= 1  # the rest is there
        ready.set()
        card.locator("button.scan-picture").first.wait_for(timeout=10_000)
        assert card.locator(".chart svg").count() >= 1 and "generating" not in card.inner_text()
        assert card.bounding_box()["height"] == pytest.approx(height, abs=150)  # the notes come
        card.locator(".scan-picture").first.click()
        assert page.locator("#enlarged").is_visible()
        assert errors == []
    finally:
        ready.set()
        page.close()
        server.stop()
        live_report.stop()
