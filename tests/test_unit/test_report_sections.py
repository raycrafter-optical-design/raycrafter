"""The design report in sections, with a title and its one look (stage 2 of the report redesign)."""

import re
import time
from importlib import resources

import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.placement import make_lens
from raycrafter.core.state import BeamField, OpticalState, state_to_dict
from raycrafter.lenscatalog import vendors, whitebox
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


def _widths(*widths: int) -> list[int]:
    cards = [f'<section class="card span-{width}" data-card="x">' for width in widths]
    filled = report_sections.fill_rows(cards)
    return [int(re.search(r"span-(\d)", card).group(1)) for card in filled]


def test_the_cards_of_a_section_fill_its_rows():
    assert _widths(3, 3, 3, 3) == [3, 3, 3, 3]
    assert _widths(2, 3, 2, 3) == [2, 4, 2, 4]  # a narrow plot stays narrow beside a wide one
    assert _widths(3, 3, 2, 2, 2) == [3, 3, 2, 2, 2]
    assert _widths(3, 3, 3) == [2, 2, 2]  # none alone in a row
    assert _widths(6, 3, 6, 3) == [6, 3, 6, 3]
    assert _widths(6, 3) == [6, 3]


def test_wide_low_plots_never_stand_three_to_a_row():
    cards = [
        f'<section class="card span-3" data-card="{key}" id="card-{key}">'
        for key in ("phantom-angle", "phantom-focus", "phantom-radius")
    ]
    assert report_sections.fill_rows(cards) == cards


def test_the_plots_across_the_field_stand_in_pairs(page):
    """Rob 261231: field of view | grid distortion, field curvature | RMS radius, and so on."""
    keys = re.findall(r'data-card="([^"]+)"', page[page.index('id="sec-field"') :])[:6]
    assert keys == [
        "footprint",
        "grid_distortion",
        "field",
        "rms_vs_field",
        "vignetting",
        "distortion",
    ]
    assert "Zeroed on the axial focus" in page


def test_the_title_is_the_designs_name(focused_model, tmp_path):
    assert "<title>Lens system report</title>" in build_report_html(focused_model)
    assert "<h1>Doublet &lt;pair&gt;</h1>" in build_report_html(focused_model, "Doublet <pair>")
    focused_model.project_path = tmp_path / "scan lens.raycrafter"
    assert "<h1>scan lens</h1>" in build_report_html(focused_model)


def test_the_title_says_which_of_several_designs_it_is(focused_model, tmp_path):
    focused_model.project_path = tmp_path / "scan lens.raycrafter"
    focused_model.add_named_design("First")
    assert "<h1>scan lens</h1>" in build_report_html(focused_model)  # the only one
    focused_model.state.image_z += 1.0
    focused_model.add_named_design("Wide <field>")
    assert "<h1>scan lens: Wide &lt;field&gt;</h1>" in build_report_html(focused_model)
    focused_model.choose_named_design("First")
    assert "<h1>scan lens: First</h1>" in build_report_html(focused_model)


def test_a_report_built_from_data_takes_its_title_from_the_request(focused_model):
    data = state_to_dict(focused_model.state) | {REPORT_TITLE_KEY: "From the window"}
    assert "<h1>From the window</h1>" in build_report_from_data(data)
    assert REPORT_TITLE_KEY in data  # the request was not changed


def test_the_page_has_one_look_and_defines_every_variable_the_style_uses(page):
    css = theme_css()
    # Rob 261206: always the warm paper, whatever the browser's dark setting.
    assert "prefers-color-scheme" not in page and "data-theme" not in page
    defined = set(SHEET_VARIABLES) | set(DESK)
    assert css.startswith(":root")
    style = resources.files("raycrafter.report").joinpath("assets", "report.css").read_text("utf-8")
    used = set(re.findall(r"var\(--([a-z0-9-]+)", style))
    assert used - {"swatch", "bar-height"} <= defined, used - defined  # set by charts.js, keys.js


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
    assert '<link rel="icon" href="data:image/png;base64,' in page
    assert "Keys: j and k between sections" in page and 'id="download-data"' in page
    assert "http://" not in page.replace("http://www.w3.org", "").replace("%3A//", "")


# Rob 261206: no plot, and no note, for an analysis with no data.
def _chart_names(page: str) -> set[str]:
    return set(re.findall(r'"name": ?"([a-z_]+)"', page))


def _black_box_model() -> OpticalModel:
    part = "Thorlabs LSM54-850"
    surrogate = whitebox.surrogate(part)
    model = OpticalModel(empty=True)
    model.state = OpticalState(
        elements=[make_lens(vendors.load_catalog()[part], surrogate.lens_front_z_mm)],
        image_z=surrogate.image_z_mm,
        fields=[BeamField(diameter_mm=8.0, angle_deg=a, wavelength_nm=850.0) for a in (0.0, 5.0)],
    )
    return model


def test_a_black_box_design_has_no_transmission_card_or_data_but_its_gdd():
    """A box with no measured transmission has none, but its GDD comes from its surrogate's
    optical path (#289), so the pulse dispersion card stays."""
    page = build_report_html(_black_box_model())
    assert 'data-card="transmission"' not in page
    assert "transmission" not in _chart_names(page)  # nor in the Data
    assert 'data-card="dispersion"' in page and "dispersion" in _chart_names(page)
    assert 'data-card="through_focus"' in page and "through_focus" in _chart_names(page)


def test_a_design_of_real_glass_keeps_its_transmission_and_dispersion_cards():
    model = OpticalModel()
    model.autofocus()
    page = build_report_html(model)
    assert 'data-card="transmission"' in page and 'data-card="dispersion"' in page
    assert {"transmission", "dispersion"} <= _chart_names(page)


def _dangling_links(page: str) -> set[str]:
    """The ``#card-...`` links of the page with no card of that id."""
    return set(re.findall(r'href="#(card-[^"]+)"', page)) - report_sections.card_ids(page)


def test_no_header_indicator_links_to_a_card_left_out():
    """A black box has no transmission card: its indicator still says "not assessed", but is
    not a link to a card that is not there."""
    page = build_report_html(_black_box_model())
    assert 'data-card="transmission"' not in page
    assert "Glass and coating transmission not assessed" in page
    assert _dangling_links(page) == set()
    assert 'href="#card-spot"' in page  # the indicators of cards present still link


def test_every_header_link_of_a_focal_design_finds_its_card(focused_model):
    page = build_report_html(focused_model)
    assert _dangling_links(page) == set()
    assert len(re.findall(r'<li class="indicator"[^>]*><a href="#card-', page)) == 6


def test_sections_follow_rays_field_wavefront_image_and_list_their_cards_in_order(page):
    parts = re.findall(r'<section class="part" id="sec-([a-z]+)"', page)
    assert parts[:5] == ["layout", "rays", "field", "wavefront", "image"]  # #346
    image = page[page.index('id="sec-image"') :]
    image = (
        image[: image.index('<section class="part"', 1)]
        if '<section class="part"' in image[1:]
        else image
    )
    keys = re.findall(r'data-card="([^"]+)"', image)
    assert keys.index("psf") < keys.index("mtf")
