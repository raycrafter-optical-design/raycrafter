"""A light guide in the report, the agent tools and the plots by name (#331): the analyses
that follow one field say that they do not apply, as the window greys them out, and the spot
diagram is the image of the whole core."""

import re

import pytest
from matplotlib.figure import Figure

from raycrafter.control.tools import TOOL_NAMES, DesignTools
from raycrafter.core.availability import LIGHT_GUIDE_REASON, NOT_FOR_LIGHT_GUIDE
from raycrafter.core.model import OpticalModel
from raycrafter.report import build_report_html, figures
from raycrafter.report.report_header import HeaderFacts, indicators, key_numbers

# The agent tools of analyses that follow one field.
ONE_FIELD_TOOLS = [
    "get_mtf",
    "get_ray_fan",
    "get_through_focus",
    "get_field_curvature",
    "get_distortion",
    "get_focal_rays",
    "get_teaching_overlays",
    "get_psf",
    "get_seidel",
    "get_wavefront_vs_field",
    "get_polychromatic_spot",
    "get_polychromatic_mtf",
    "get_focal_shift",
    "get_vignetting",
    "get_rms_vs_field",
    "get_dispersion",
]


@pytest.fixture(scope="module")
def guide_model() -> OpticalModel:
    model = OpticalModel()  # the default design: one lens, three wavelengths
    model.set_light_guide(0.2, 0.22)
    return model


def card_keys(page: str) -> set[str]:
    return set(re.findall(r'data-card="([^"]+)"', page))


def test_the_report_leaves_out_one_field_cards_and_says_why(guide_model):
    page = build_report_html(guide_model)
    keys = card_keys(page)
    assert {"rays", "spot", "footprint"} <= keys
    for gone in ("mtf", "ray_fan", "field", "psf", "through_focus", "wavefront_map", "seidel"):
        assert gone not in keys
    assert "not one field" in page  # the note at the top
    assert "Image of the core: RMS radius" in page  # the spot card's subtitle
    assert "Core image RMS radius" in page  # the chip
    assert "Airy radius</span>" not in page  # no chip of one point's Airy radius
    assert "Strehl ratio not assessed: it does not apply to a light guide" in page


def test_the_reports_core_image_chip_follows_the_evaluation_plane():
    """Review of #330: the chip was the image plane's while the other chips followed the
    evaluation plane."""
    model = OpticalModel()
    model.set_light_guide(0.2, 0.22)
    model.set_evaluation_plane(model.state.image_z - 5.0)  # out of focus
    rms_um = model.compute_core_image().rms_radius_um
    page = build_report_html(model)
    assert "Core image RMS radius (at the evaluation plane)" in page
    assert f"{rms_um:.4g} µm" in page


def test_the_report_without_a_guide_keeps_its_cards():
    keys = card_keys(build_report_html(OpticalModel()))
    assert {"mtf", "ray_fan", "psf", "through_focus"} <= keys


def test_agent_tools_of_one_field_give_the_reason(guide_model):
    tools = DesignTools(guide_model)
    for name in ONE_FIELD_TOOLS:
        assert name in TOOL_NAMES
        assert getattr(tools, name)() == {"note": LIGHT_GUIDE_REASON}, name
    assert "tangential" in DesignTools(OpticalModel()).get_mtf()  # beams: numbers as before


def test_the_image_simulation_tool_draws_only_the_reason(guide_model, monkeypatch):
    drawn = []
    monkeypatch.setattr(
        figures, "not_applicable_figure", lambda reason: drawn.append(reason) or Figure()
    )
    assert isinstance(DesignTools(guide_model).get_image_simulation(pixels=16), bytes)
    assert drawn == [LIGHT_GUIDE_REASON]


def test_the_summary_gives_the_core_image_not_spots(guide_model):
    summary = DesignTools(guide_model).get_summary()
    assert summary["spots"] == []
    expected = guide_model.compute_core_image().rms_radius_um
    assert summary["core_image"]["rms_radius_um"] == pytest.approx(expected, rel=1e-4)
    assert "core_image" not in DesignTools(OpticalModel()).get_summary()


def test_plots_by_name_say_why_and_the_spot_is_the_core(guide_model):
    state = guide_model.state
    for kind in NOT_FOR_LIGHT_GUIDE:
        figure = figures.draw_named_plot(state, kind)
        assert figure.axes[0].get_title() == LIGHT_GUIDE_REASON, kind
    spot = figures.draw_named_plot(state, "spot_diagram")
    drawn = sum(len(collection.get_offsets()) for collection in spot.axes[0].collections)
    assert drawn == guide_model.compute_core_image().x_um.size


def test_the_header_judges_nothing_of_one_field():
    facts = HeaderFacts(
        spot=None,
        plane_note="",
        has_image=True,
        through_focus=None,
        sweep=None,
        vignetting=None,
        transmission=OpticalModel().compute_transmission(),
        stop_warnings=[],
        has_stop=False,
        light_guide=True,
    )
    words = {indicator.name: indicator.sentence for indicator in indicators(facts)}
    assert "does not apply to a light guide" in words["Spot size"]
    assert "does not apply to a light guide" in words["Wavefront"]
    tiles = key_numbers(
        None, "", True, None, None, None, None, facts.transmission, core_rms_um=12.5
    )
    assert any("image of the core" in tile for tile in tiles)
    assert not any("Strehl" in tile for tile in tiles)
