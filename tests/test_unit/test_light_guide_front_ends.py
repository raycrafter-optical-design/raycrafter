"""A light guide in the report, the agent tools, ``Bench`` and the plots by name (#331): the
analyses that follow one field say that they do not apply, as the window greys them out, and
the spot diagram is the image of the whole core. The rule is in the ``compute_`` functions
(``light_guide.light_guide_reason``), so each front end only passes on their reason."""

import re

import pytest

from raycrafter.api import Bench
from raycrafter.control.tool_names import TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core import (
    analysis,
    dispersion,
    distortion,
    encircled_energy,
    field_sweep,
    focal_rays,
    focus_curves,
    image_simulation,
    mtf,
    overlays,
    polychromatic,
    seidel,
    telecentricity,
    vignetting,
    wavefront_map,
    wavefront_results,
    zernike,
)
from raycrafter.core.light_guide import LIGHT_GUIDE_REASON, NOT_FOR_LIGHT_GUIDE
from raycrafter.core.light_guide_image import compute_core_image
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
    "get_zernike",
    "get_wavefront_vs_field",
    "get_polychromatic_spot",
    "get_polychromatic_mtf",
    "get_focal_shift",
    "get_vignetting",
    "get_rms_vs_field",
    "get_dispersion",
]


# The core functions of the analyses that follow one field, each given only the state.
ONE_FIELD_COMPUTES = [
    analysis.compute_ray_fan,
    overlays.compute_annotations,
    mtf.compute_mtf,
    lambda state: focus_curves.compute_through_focus(state, analysis.trace_fast(state)),
    focus_curves.compute_field_curvature,
    wavefront_results.compute_psf,
    wavefront_results.compute_wavefront_vs_field,
    wavefront_map.compute_wavefront_map,
    wavefront_map.compute_opd_fan,
    seidel.compute_seidel,
    zernike.compute_zernike,
    focal_rays.compute_focal_rays,
    dispersion.compute_dispersion,
    dispersion.compute_dispersion_spectrum,
    polychromatic.compute_polychromatic_spot,
    polychromatic.compute_polychromatic_mtf,
    polychromatic.compute_focal_shift,
    field_sweep.compute_rms_vs_field,
    vignetting.compute_vignetting,
    distortion.compute_distortion,
    telecentricity.compute_incident_angles,
    encircled_energy.compute_encircled_energy,
    lambda state: image_simulation.compute_image_simulation(state, None, None, pixels=50),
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
    for gone in (
        "mtf",
        "ray_fan",
        "field",
        "psf",
        "through_focus",
        "wavefront_map",
        "seidel",
        "zernike",
    ):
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


@pytest.mark.parametrize("compute", ONE_FIELD_COMPUTES)
def test_the_core_analyses_of_one_field_give_only_the_reason(guide_model, compute):
    assert compute(guide_model.state).unavailable_reason == LIGHT_GUIDE_REASON
    assert compute(OpticalModel().state).unavailable_reason != LIGHT_GUIDE_REASON


def test_a_guide_keeps_its_back_aperture_but_has_no_scan():
    model = OpticalModel()
    model.set_light_guide(0.2, 0.22)
    model.set_back_aperture(0)
    result = model.compute_back_aperture()
    assert len(result.field_footprints) == len(model.state.fields)
    assert result.angles_deg.size == 0
    assert result.unavailable_reason == LIGHT_GUIDE_REASON
    keys = card_keys(build_report_html(model))
    assert "back_aperture" in keys
    assert not {"pupil_walk", "pupil_power"} & keys


def test_agent_tools_of_one_field_give_the_reason(guide_model):
    tools = DesignTools(guide_model)
    for name in ONE_FIELD_TOOLS:
        assert name in TOOL_NAMES
        assert getattr(tools, name)()["note"] == LIGHT_GUIDE_REASON, name
    assert DesignTools(guide_model).get_mtf()["tangential"] == []
    assert DesignTools(OpticalModel()).get_mtf()["tangential"]  # beams: numbers as before


def test_bench_gives_the_reason():
    bench = Bench()
    bench.set_light_guide(diameter_mm=0.2, numerical_aperture=0.22)
    assert bench.mtf().unavailable_reason == LIGHT_GUIDE_REASON
    assert bench.ray_fan().unavailable_reason == LIGHT_GUIDE_REASON


def test_the_image_simulation_tool_draws_only_the_reason(guide_model, monkeypatch):
    from raycrafter.report import image_figures

    reasons = []
    draw = image_figures.draw_image_simulation
    monkeypatch.setattr(
        image_figures,
        "draw_image_simulation",
        lambda result: reasons.append(result.unavailable_reason) or draw(result),
    )
    result = DesignTools(guide_model).get_image_simulation(pixels=50)
    assert result["png_base64"]
    assert result["pixel_um"] is None and result["spots_smaller_than_pixel"] is None
    assert reasons == [LIGHT_GUIDE_REASON]


def test_the_summary_gives_the_core_image_not_spots(guide_model):
    summary = DesignTools(guide_model).get_summary()
    assert summary["spots"] == []
    expected = guide_model.compute_core_image().rms_radius_um
    assert summary["core_image"]["rms_radius_um"] == pytest.approx(expected, rel=1e-4)
    assert "core_image" not in DesignTools(OpticalModel()).get_summary()


def test_plots_by_name_say_why_and_the_spot_is_the_core(guide_model):
    marked = OpticalModel()
    marked.set_light_guide(0.2, 0.22)
    marked.set_back_aperture(0)  # else the pupil plots say that none is marked
    state = marked.state
    # The eyepiece view is a tab of the window only, with no plot by name.
    for kind in set(NOT_FOR_LIGHT_GUIDE) - {"eyepiece_view"}:
        said = [  # in a title, or in the middle of the plot
            text
            for axes in figures.draw_named_plot(state, kind).axes
            for text in [axes.get_title(), *(each.get_text() for each in axes.texts)]
        ]
        assert LIGHT_GUIDE_REASON in said, kind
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


def test_bench_and_the_tool_give_the_same_summary():
    """#520: ``Bench.summary`` listed the near-zero spots of the guide's own points, while
    ``get_summary`` gave the image of its core."""
    bench = Bench()
    bench.add_lens("ACT508-200-A")
    bench.set_light_guide(diameter_mm=1.0, numerical_aperture=0.22)

    script, agent = bench.summary(), bench._tools.get_summary()

    assert script.rms_spot_radius_um == script.airy_radius_um == []
    assert script.airy_half_widths_um == script.chief_ray_image_mm == agent["spots"] == []
    assert agent["core_image"]["rms_radius_um"] == pytest.approx(
        script.core_image_rms_radius_um, abs=1e-3
    )
    assert agent["core_image"]["centroid_mm"] == pytest.approx(
        script.core_image_centroid_mm, abs=1e-4
    )
    # The same image as the report and the plots draw.
    assert script.core_image_rms_radius_um == pytest.approx(
        compute_core_image(bench._state()).rms_radius_um
    )
    for name in ("effective_focal_length", "back_focal_length"):
        assert agent[f"{name}_mm"] == pytest.approx(getattr(script, f"{name}_mm"), abs=1e-3)
    assert agent["warnings"] == script.warnings
    assert Bench().summary().core_image_rms_radius_um is None
