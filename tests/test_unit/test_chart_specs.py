"""The interactive curves of the report draw the numbers of the core's results (stage 4 of the
report redesign): each chart's data is read back and compared with the result it came from."""

import json
import math

import numpy as np
import pytest

from raycrafter.core import media
from raycrafter.core.plot_geometry import field_curvature_axis
from raycrafter.report import chart_specs, figures
from raycrafter.report.charts import Chart, Series, chart_html


@pytest.fixture
def swung_model(focused_model):
    """The one-lens bench with its beam off the axis, so that the sweeps have something to show."""
    focused_model.state.selected_field.angle_deg = 3.0
    return focused_model


def series_named(chart: Chart, label: str) -> Series:
    return next(each for each in chart.series if each.label == label)


def test_the_mtf_chart_has_the_mtf_of_the_result(swung_model):
    result = swung_model.compute_mtf()
    chart = chart_specs.mtf_chart(result)
    assert chart.independent == "x" and chart.name == "mtf"
    sent = chart.to_dict()
    expected = {"tangential": result.tangential, "sagittal": result.sagittal}
    for each in sent["series"]:
        if each["label"] in expected:
            np.testing.assert_allclose(each["y"], expected[each["label"]], rtol=1e-5, atol=1e-9)
            np.testing.assert_allclose(each["x"], result.frequency, rtol=1e-5, atol=1e-9)
    assert sent["x_range"][1] == pytest.approx(result.frequency[-1], rel=1e-5)


def test_the_through_focus_chart_is_in_micrometres_with_the_best_focus(swung_model):
    result = swung_model.compute_through_focus(swung_model.trace_fast())
    chart = chart_specs.through_focus_chart(result)
    np.testing.assert_allclose(chart.series[0].y, result.rms_current * 1000.0)
    verticals = {each.label: each.value for each in chart.references if each.vertical}
    assert verticals["best focus"] == result.best_offset and verticals["image plane"] == 0.0


def test_the_ray_fan_chart_is_in_micrometres(swung_model):
    fan = swung_model.compute_ray_fan()
    chart = chart_specs.ray_fan_chart(fan)
    np.testing.assert_allclose(series_named(chart, "tangential").y, fan.tangential_error * 1000.0)
    np.testing.assert_allclose(series_named(chart, "sagittal").y, fan.sagittal_error * 1000.0)


def test_the_field_curvature_chart_follows_the_angle_axis(swung_model):
    result = swung_model.compute_field_curvature()
    chart = chart_specs.field_curvature_chart(result, -3.0)
    assert chart.independent == "y"
    tangential = result.tangential_shift - result.axial_shift_mm
    sagittal = result.sagittal_shift - result.axial_shift_mm
    scale, unit, half_range = field_curvature_axis(
        max(np.nanmax(np.abs(tangential)), np.nanmax(np.abs(sagittal)))
    )
    assert chart.x_label == f"focus shift from axial focus ({unit})"
    assert chart.x_range == (-half_range, half_range)
    np.testing.assert_allclose(series_named(chart, "tangential").x, tangential * scale)
    np.testing.assert_allclose(series_named(chart, "tangential").y, result.angles)
    assert 3.0 in [each.value for each in chart.references if not each.vertical]


def test_the_field_curvature_is_zeroed_on_the_axis_and_says_where_that_is(swung_model):
    """Moving the image plane does not move the curves: only the line that says how far off it is."""
    swung_model.autofocus()
    before = chart_specs.field_curvature_chart(swung_model.compute_field_curvature(), 0.0)
    swung_model.state.image_z += 2.0
    result = swung_model.compute_field_curvature()
    after = chart_specs.field_curvature_chart(result, 0.0)
    assert series_named(after, "tangential").x[0] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(
        series_named(after, "sagittal").x, series_named(before, "sagittal").x, atol=1e-3
    )
    words = chart_specs.field_curvature_zero_text(swung_model.state, result)
    assert words.startswith("Zeroed on the axial focus") and "mm in front of the image" in words


def test_the_distance_said_is_the_real_one_in_a_medium(swung_model):
    """The curves are in air, about 1/n of the distance in water; the sentence is not."""
    swung_model.set_gap_medium(len(swung_model.state.elements) - 1, "water")
    state = swung_model.state
    first = swung_model.compute_field_curvature().axial_shift_mm * media.image_index(
        state, state.selected_field.wavelength_nm
    )
    state.image_z += first + 2.0
    words = chart_specs.field_curvature_zero_text(state, swung_model.compute_field_curvature())
    assert "which is 2 mm in front of the image plane (the plot is in air)" in words


def test_the_rms_chart_marks_the_cut_off_points_and_the_airy_radius(swung_model):
    result = swung_model.compute_rms_vs_field()
    chart = chart_specs.rms_vs_field_chart(result)
    first = chart.series[0]
    np.testing.assert_allclose(first.y, result.rms_radius[0] * 1000.0)
    np.testing.assert_array_equal(first.hollow, result.vignetted[0])
    airy_um = result.airy_radius[0] * 1000.0
    assert airy_um in [each.value for each in chart.references]


def test_the_strehl_charts_have_a_curve_per_wavelength_and_the_limit(swung_model):
    result = swung_model.compute_wavefront_vs_field()
    strehl, rms = chart_specs.wavefront_vs_field_charts(result)
    np.testing.assert_allclose(strehl.series[0].y, result.strehl[0])
    np.testing.assert_allclose(rms.series[0].y, result.rms_waves[0])
    assert strehl.references[0].value == pytest.approx(0.8)


def test_the_glass_charts_are_in_percent_and_fs2(swung_model):
    spectrum = swung_model.compute_transmission_spectrum()
    chart = chart_specs.transmission_chart(spectrum, 555.0)
    np.testing.assert_allclose(series_named(chart, "through the lenses").y, 100.0 * spectrum.total)
    dispersion = swung_model.compute_dispersion_spectrum()
    np.testing.assert_allclose(
        chart_specs.dispersion_chart(dispersion, 555.0).series[0].y, dispersion.gdd_fs2
    )


def test_nothing_to_plot_gives_no_chart_and_the_figure_says_why(swung_model):
    result = swung_model.compute_mtf()
    result.unavailable_reason = "no image"  # as for a collimated output
    assert chart_specs.mtf_chart(result) is None
    page = chart_specs.plot_html(None, lambda: figures.draw_mtf(result))
    assert "<svg" in page and "no image" in page


def test_a_chart_goes_into_the_page_as_plain_json_with_gaps_for_missing_values():
    chart = Chart(
        "x",
        "y",
        (0.0, 1.0),
        (0.0, 1.0),
        [Series("a", [0.0, 0.5, 1.0], [0.123456789, math.nan, 1.0], "#000")],
    )
    page = chart_html(chart)
    sent = json.loads(page[page.index(">", page.index("<script")) + 1 : page.index("</script>")])
    assert sent["series"][0]["y"] == [0.123457, None, 1.0]  # six figures; NaN is a gap


def test_the_evaluation_plane_section_draws_its_curves_at_the_plane(swung_model):
    swung_model.set_evaluation_plane(swung_model.state.image_z - 20.0)
    state = swung_model.state
    at_plane = chart_specs.evaluation_plane_chart(state, "ray_fan")
    swung_model.couple_evaluation_plane()
    at_image = chart_specs.ray_fan_chart(swung_model.compute_ray_fan())
    assert at_plane.series[0].y[-1] != at_image.series[0].y[-1]  # not the image plane's fan
    assert chart_specs.evaluation_plane_chart(state, "mtf") is not None
    assert chart_specs.evaluation_plane_chart(state, "spot_diagram") is None  # stays a figure
