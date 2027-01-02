"""Analyses that mean nothing for a design give a reason instead of a number (#114)."""

import json

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import availability, examples
from raycrafter.core.eyepiece_sky import compute_eyepiece_view
from raycrafter.core.model import OpticalModel
from raycrafter.report import build_report_html, figures
from tests.act508 import act508_bench, act508_model


def issue_expander() -> Bench:
    """The beam expander of issue #114: paraxial lenses of 100 and 50 mm, 150 mm apart,
    with a second field off the axis."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.add_paraxial_lens(50.0, 250.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_field(angle_deg=2.0)
    bench.set_image_z(300.0)
    return bench


def test_a_collimated_output_has_no_best_focus():
    bench = issue_expander()

    through = bench.through_focus(0)
    curvature = bench.field_curvature(0)

    assert through.unavailable_reason == "No focus: the output is collimated"
    assert np.isnan(through.best_offset)
    assert through.offsets.size == through.rms_current.size == 0
    assert curvature.unavailable_reason == "No focus: the output is collimated"
    assert curvature.angles.size == curvature.tangential_shift.size == 0
    assert bench.psf(0).far_field is not None  # an angle, not an image (#596)


def test_a_later_lens_that_focuses_the_light_brings_the_curves_back():
    bench = issue_expander()
    bench.add_paraxial_lens(80.0, 320.0)

    focus_mm = bench.image_z_mm + bench.through_focus(0).best_offset
    assert focus_mm == pytest.approx(320.0 + 80.0, abs=1e-6)
    assert not bench.field_curvature(0).unavailable_reason


def test_a_focus_far_from_the_image_plane_is_still_where_it_is_marked():
    bench = act508_bench()
    bench.autofocus()
    focus_z = bench.image_z_mm
    bench.set_image_z(focus_z + 150.0)

    result = bench.through_focus()

    assert result.best_offset == pytest.approx(-150.0, abs=1e-6)
    assert result.offsets[0] <= -150.0 and result.offsets[-1] >= 0.0
    assert np.all(np.diff(result.offsets) > 0.0)
    assert result.offsets[np.argmin(result.rms_current)] == result.best_offset


def test_field_curvature_needs_a_field_off_the_axis():
    bench = act508_bench()
    bench.autofocus()

    assert "every field is on the axis" in bench.field_curvature().unavailable_reason
    assert not bench.through_focus().unavailable_reason

    bench.add_field(angle_deg=3.0)
    assert not bench.field_curvature().unavailable_reason


def test_a_diverging_output_and_a_blocked_one_say_so():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(-100.0, 100.0)
    assert "comes to none" in bench.through_focus().unavailable_reason

    bench = act508_bench()
    bench.set_field(0, offset_mm=100.0)
    assert bench.through_focus().unavailable_reason == "No light reaches the image plane"
    assert (
        Bench(empty=True).through_focus().unavailable_reason
        == Bench(empty=True).field_curvature().unavailable_reason
        == "No lens on the bench"
    )


def test_the_rules_the_window_uses_match_the_results():
    for bench in (issue_expander(), act508_bench()):
        bench.autofocus()
        reasons = availability.unavailable_reasons(bench.state())

        assert reasons == {
            "through_focus": bench.through_focus().unavailable_reason,
            "field_curvature": bench.field_curvature().unavailable_reason,
            "psf": bench.psf().unavailable_reason,
            "two_photon": bench.two_photon_spot().unavailable_reason,
            "two_photon_scan": bench.two_photon_scan().unavailable_reason,
            "mtf": bench.mtf().unavailable_reason,
            "star_field": bench.star_field().unavailable_reason,
            "star_test": bench.star_test().unavailable_reason,
            "eyepiece_view": compute_eyepiece_view(
                bench.state(), "albireo", None
            ).unavailable_reason,
            "scan_map": bench.scan_map().unavailable_reason,
        }


def test_agents_plots_and_the_report_give_the_reason():
    state = issue_expander().state()
    model = OpticalModel(empty=True)
    model.state = state
    tools = DesignTools(model)

    results = [tools.get_through_focus(), tools.get_field_curvature()]
    json.dumps(results, allow_nan=False)
    assert all("collimated" in result["note"] for result in results)
    assert results[0]["best_offset_mm"] is None
    for kind in ("through_focus", "field_curvature"):
        (axes,) = figures.draw_named_plot(state, kind).axes
        assert "collimated" in axes.get_title() and not axes.lines
    page = build_report_html(model)
    # No card, and no word of it, for what means nothing here (Rob, 261206).
    assert 'class="unavailable' not in page and "unavailable-card" not in page
    for key in ("through_focus", "field", "encircled_energy", "incident_angles"):
        assert f'data-card="{key}"' not in page


def telescope(spacing_error_mm: float) -> Bench:
    """f = 300 and 30 mm: afocal when 330 mm apart."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(300.0, 100.0)
    bench.add_paraxial_lens(30.0, 430.0 + spacing_error_mm)
    bench.set_field(0, diameter_mm=10.0)
    return bench


@pytest.mark.parametrize("name", ["scan_relay", "galilean_beam_expander"])
def test_a_nearly_afocal_example_has_no_focal_length_or_f_number(name):
    """They are 219 m and -126 m long, through rounding and lens data (#130)."""
    model = act508_model()
    model.state = getattr(examples, name)()

    summary = DesignTools(model).get_summary()
    for key in ("effective_focal_length_mm", "back_focal_length_mm", "f_number"):
        assert summary[key] is None
    report = build_report_html(model)
    assert ">EFL<" not in report and ">f-number<" not in report


def test_a_telescope_slightly_out_of_adjustment_counts_as_afocal():
    summary = telescope(1.0).summary()  # f = -9 m
    assert summary.effective_focal_length_mm == np.inf
    assert summary.back_focal_length_mm == np.inf
    assert summary.f_number is None


def test_a_telescope_whose_output_is_not_collimated_keeps_its_focal_length():
    # f = 300 x 30 / (330 - 340) = -900 mm
    assert telescope(10.0).summary().effective_focal_length_mm == pytest.approx(-900.0)


@pytest.mark.parametrize(("focal_length_mm", "diameter_mm"), [(1000.0, 1.0), (20000.0, 5.0)])
def test_a_weak_lens_keeps_its_focal_length_though_its_output_is_collimated(
    focal_length_mm, diameter_mm
):
    bench = Bench(empty=True)
    bench.add_paraxial_lens(focal_length_mm, 100.0)
    bench.set_field(0, diameter_mm=diameter_mm)
    assert bench.collimation().is_collimated

    summary = bench.summary()
    assert summary.effective_focal_length_mm == pytest.approx(focal_length_mm)
    assert summary.f_number == pytest.approx(focal_length_mm / diameter_mm)


def test_a_lens_that_collimates_a_diverging_beam_keeps_its_focal_length():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.set_field(0, diameter_mm=5.0, vergence_dioptres=-10.0)
    assert bench.collimation().is_collimated
    assert bench.summary().effective_focal_length_mm == pytest.approx(100.0)


def test_a_telescope_s_edge_field_does_not_give_it_a_focal_length():
    """#459: through an eyepiece the edge beam leaves 2.7 mrad out of collimation (the
    eyepiece's astigmatism there), which made the afocal refractor's EFL -168 m and BFL 2.5 m.
    The focal length is the axis's: judged by the beam put on the axis."""
    model = OpticalModel(empty=True)
    model.add_instrument("refractor", {"eyepiece": "plossl", "eyepiece_focal_length_mm": 15.0})
    edge_index = max(range(len(model.state.fields)), key=lambda i: model.state.fields[i].angle_deg)
    model.select_field(edge_index)
    assert not model.compute_collimation().is_collimated
    assert model.is_nearly_afocal()
    bench = Bench(empty=True)
    bench.add_instrument("refractor", eyepiece="plossl", eyepiece_focal_length_mm=15.0)
    bench.select_field(1)
    summary = bench.summary()
    assert np.isinf(summary.effective_focal_length_mm) and summary.f_number is None
