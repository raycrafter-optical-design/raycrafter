"""The design report in sections, with a title and its one look (stage 2 of the report redesign)."""

import re
import time
from importlib import resources

import pytest

from raycrafter.core.state import state_to_dict
from raycrafter.report import build_report_html, report_sections
from raycrafter.report.html_report import REPORT_TITLE_KEY, build_report_from_data
from raycrafter.report.live_report import LiveReport
from raycrafter.report.theme import DESK, SHEET_VARIABLES, theme_css


@pytest.fixture
def page(focused_model):
    focused_model.state.selected_field.angle_deg = 3.0
    return build_report_html(focused_model)


def test_every_card_is_in_a_named_section_and_none_is_lost(page):
    keys = re.findall(r'<section class="card [^"]*" data-card="([^"]+)"', page)
    assert len(keys) > 15
    named = {key for keys_of in report_sections.CARDS_OF_SECTION.values() for key in keys_of}
    assert set(keys) <= named, set(keys) - named  # a new card must be given a section
    assert 'data-part="other"' not in page
    assert len(keys) == len(set(keys))  # ids of the cards are unique


def test_the_bar_of_names_links_to_the_sections_in_page_order(page):
    linked = re.findall(r'<a href="#(sec-[a-z]+)">', page)
    parts = re.findall(r'<section class="part" id="(sec-[a-z]+)"', page)
    assert linked == parts and parts[0] == "sec-layout"
    assert page.count("<h1>") == 1
    assert 'id="print-button"' in page


def test_a_card_not_listed_goes_to_more_rather_than_being_dropped():
    cards = ['<section class="card span-6" data-card="brand_new" id="card-brand_new">x</section>']
    parts, names = report_sections.parts_html(cards, {})
    assert names == [("other", "More")] and "brand_new" in parts


def test_the_title_is_the_designs_name(focused_model, tmp_path):
    assert "<title>Lens system report</title>" in build_report_html(focused_model)
    assert "<h1>Doublet &lt;pair&gt;</h1>" in build_report_html(focused_model, "Doublet <pair>")
    focused_model.project_path = tmp_path / "scan lens.raycrafter"
    assert "<h1>scan lens</h1>" in build_report_html(focused_model)


def test_a_report_built_from_data_takes_its_title_from_the_request(focused_model):
    data = state_to_dict(focused_model.state) | {REPORT_TITLE_KEY: "From the window"}
    assert "<h1>From the window</h1>" in build_report_from_data(data)
    assert REPORT_TITLE_KEY in data  # the request was not changed


def test_the_page_has_one_look_and_defines_every_variable_the_style_uses(page):
    css = theme_css()
    # Rob 261206: always the warm paper, whatever the browser's dark setting; no theme button.
    assert "prefers-color-scheme" not in page and "data-theme" not in page
    assert 'id="theme-toggle"' not in page and "raycrafter-theme" not in page
    defined = set(SHEET_VARIABLES) | set(DESK)
    assert css.startswith(":root")
    style = resources.files("raycrafter.report").joinpath("assets", "report.css").read_text("utf-8")
    used = set(re.findall(r"var\(--([a-z0-9-]+)", style))
    assert used - {"swatch"} <= defined, used - defined  # --swatch is set by charts.js


def test_the_live_report_carries_the_designs_name_to_the_builder(focused_model):
    built: list[dict] = []
    live = LiveReport(lambda design: built.append(design) or "<html></html>", min_interval_s=0.0)
    try:
        live.set_design(focused_model.state, "My lens")
        deadline = time.monotonic() + 5.0
        while not built and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        live.stop()
    assert built and built[0][REPORT_TITLE_KEY] == "My lens"


def test_the_page_has_its_icon_in_the_file_and_the_key_help(page):
    assert '<link rel="icon" href="data:image/svg+xml,' in page
    assert "Keys: j and k between sections" in page and 'id="download-data"' in page
    assert "http://" not in page.replace("http://www.w3.org", "").replace("%3A//", "")
