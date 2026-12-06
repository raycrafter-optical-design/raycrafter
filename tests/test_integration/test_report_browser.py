"""The HTML report in a real browser (skipped where no browser is installed)."""

import pytest

from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerances import set_tolerances
from raycrafter.report import build_report_html
from raycrafter.report.tolerance_report import build_tolerance_report
from tests.test_unit.test_tolerance_analyses import doublet_pair_state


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
