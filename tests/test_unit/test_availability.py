"""Analyses that mean nothing for a design give a reason instead of a number (#114)."""

import json

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import availability
from raycrafter.core.model import OpticalModel
from raycrafter.mcp_server.tools import DesignTools
from raycrafter.report import build_report_html, figures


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
    assert "collimated" in bench.psf(0).unavailable_reason


def test_a_later_lens_that_focuses_the_light_brings_the_curves_back():
    bench = issue_expander()
    bench.add_paraxial_lens(80.0, 320.0)

    focus_mm = bench.image_z_mm + bench.through_focus(0).best_offset
    assert focus_mm == pytest.approx(320.0 + 80.0, abs=1e-6)
    assert not bench.field_curvature(0).unavailable_reason


def test_a_focus_far_from_the_image_plane_is_still_where_it_is_marked():
    bench = Bench()
    bench.autofocus()
    focus_z = bench.image_z_mm
    bench.set_image_z(focus_z + 150.0)

    result = bench.through_focus()

    assert result.best_offset == pytest.approx(-150.0, abs=1e-6)
    assert result.offsets[0] <= -150.0 and result.offsets[-1] >= 0.0
    assert np.all(np.diff(result.offsets) > 0.0)
    assert result.offsets[np.argmin(result.rms_current)] == result.best_offset


def test_field_curvature_needs_a_field_off_the_axis():
    bench = Bench()
    bench.autofocus()

    assert "every field is on the axis" in bench.field_curvature().unavailable_reason
    assert not bench.through_focus().unavailable_reason

    bench.add_field(angle_deg=3.0)
    assert not bench.field_curvature().unavailable_reason


def test_a_diverging_output_and_a_blocked_one_say_so():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(-100.0, 100.0)
    assert "comes to none" in bench.through_focus().unavailable_reason

    bench = Bench()
    bench.set_field(0, offset_mm=100.0)
    assert bench.through_focus().unavailable_reason == "No light reaches the image plane"
    assert (
        Bench(empty=True).through_focus().unavailable_reason
        == Bench(empty=True).field_curvature().unavailable_reason
        == "No lens on the bench"
    )


def test_the_rules_the_window_uses_match_the_results():
    for bench in (issue_expander(), Bench()):
        bench.autofocus()
        reasons = availability.unavailable_reasons(bench.state())

        assert reasons == {
            "through_focus": bench.through_focus().unavailable_reason,
            "field_curvature": bench.field_curvature().unavailable_reason,
            "psf": bench.psf().unavailable_reason,
        }


def test_agents_plots_and_the_report_give_the_reason():
    state = issue_expander().state()
    model = OpticalModel(add_default_lens=False)
    model.state = state
    tools = DesignTools(model)

    results = [tools.get_through_focus(), tools.get_field_curvature(), tools.get_psf()]
    json.dumps(results, allow_nan=False)
    assert all("collimated" in result["note"] for result in results)
    assert results[0]["best_offset_mm"] is None
    for kind in ("through_focus", "field_curvature"):
        (axes,) = figures.draw_named_plot(state, kind).axes
        assert "collimated" in axes.get_title() and not axes.lines
    page = build_report_html(model)
    assert page.count('<p class="unavailable">No focus: the output is collimated</p>') == 2
    assert page.count('<p class="unavailable">No diffraction image') == 1
