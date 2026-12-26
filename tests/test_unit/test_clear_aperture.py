"""The warning about light outside a lens's stated clear aperture (#145)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core.analysis import trace_fast
from raycrafter.core.clear_aperture import LIGHT_SHARE_MIN, light_outside, stated_clear_mm
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import vignetting_notes
from raycrafter.lenscatalog import vendors
from raycrafter.report.html_report import build_report_html
from tests.return_pass_benches import double_pass_bench, tools_for_empty_bench


def bench_with(part_number: str, beam_mm: float, **settings) -> Bench:
    """This lens alone, a beam of this diameter arriving along the axis."""
    bench = Bench(empty=True)
    bench.add_lens(part_number, 100.0)
    bench.set_image_z(150.0)
    bench.set_field(0, diameter_mm=beam_mm, **settings)
    return bench


def outside(bench: Bench):
    return light_outside(bench.state())


def test_the_share_of_an_even_beam_is_that_of_the_ring_outside():
    """AC508-100-A: 45.72 of 50.8 mm stated, so 1 - 0.9^2 of a beam as wide as the glass."""
    (light,) = outside(bench_with("AC508-100-A", 50.8))
    assert light.fraction[0] == pytest.approx(0.19, abs=0.005)
    assert light.text() == (
        "19 % of the light is outside AC508-100-A's clear aperture (45.7 mm); a mount may block it"
    )


def test_the_share_of_a_gaussian_beam_goes_by_its_brightness():
    """The beam's edge, the glass's, is its 1/e^2 radius: brightness exp(-2 r^2) to r = 1."""
    bench = bench_with("AC508-100-A", 50.8)
    bench.set_beam_profile("gaussian")
    (light,) = outside(bench)
    expected = (math.exp(-2.0 * 0.81) - math.exp(-2.0)) / (1.0 - math.exp(-2.0))
    assert light.fraction[0] == pytest.approx(expected, abs=0.003)


def test_light_the_rim_stops_is_not_counted_twice():
    """Of a beam twice as wide as the glass, a quarter gets in, 0.19 of that outside."""
    bench = bench_with("AC508-100-A", 101.6)
    (light,) = outside(bench)
    assert light.fraction[0] == pytest.approx(0.25 * 0.19, abs=0.005)
    assert trace_fast(bench.state()).lit_outside_clear == [0]  # though no traced ray is there


def test_light_an_iris_behind_the_lens_stops_anyway_is_not_warned_about():
    """Only what reaches the image counts: a mount in the way of the rest would change nothing."""
    bench = bench_with("AC508-100-A", 50.8)
    iris = bench.add_aperture(125.0, diameter_mm=20.0)
    assert not outside(bench)
    assert not bench.summary().warnings
    assert not bench.vignetting(max_angle_deg=1.0, points=2).outside_clear
    bench.set_aperture(iris.index, diameter_mm=50.0)
    assert outside(bench)[0].fraction[0] == pytest.approx(0.19, abs=0.005)


def test_light_outside_the_image_s_own_opening_is_not_warned_about():
    bench = bench_with("AC508-100-A", 50.8)
    bench.set_image_z(125.0)  # the beam is still wide: its outer rays land furthest out
    assert outside(bench)
    bench.set_image_semi_aperture(5.0)
    assert not outside(bench)


@pytest.mark.parametrize(
    ("part_number", "beam_mm"),
    [
        ("AC508-100-A", 45.7),  # inside the stated aperture
        ("AC508-100-A", 45.9),  # 0.8 % outside, under the limit
        ("MAP105050-A", 25.4),  # Thorlabs states none
        ("32919", 25.0),  # Edmund's stops the light there
    ],
)
def test_there_is_nothing_to_say(part_number, beam_mm):
    bench = bench_with(part_number, beam_mm)
    assert not outside(bench)
    assert not bench.summary().warnings
    assert not bench.vignetting(max_angle_deg=1.0, points=2).outside_clear


def test_the_limit():
    just_over_mm = 45.72 / math.sqrt(1.0 - 1.5 * LIGHT_SHARE_MIN)
    assert outside(bench_with("AC508-100-A", just_over_mm))


def test_a_part_of_the_user_s_own_has_no_stated_aperture():
    lens = bench_with("AC508-100-A", 50.8).state().lenses[0]
    assert stated_clear_mm(lens) == pytest.approx((45.72,))
    lens.vendor = None
    assert stated_clear_mm(lens) is None


def test_every_field_is_looked_at_and_the_worst_one_named():
    bench = bench_with("AC508-100-A", 10.0)
    bench.add_field(diameter_mm=50.8)
    (light,) = outside(bench)
    assert light.fraction == pytest.approx([0.0, 0.19], abs=0.005)
    (warning,) = bench.summary().warnings
    assert warning.startswith("Field 1: 19 % of the light is outside AC508-100-A's")


def test_a_rectangular_lens_turned_a_quarter_keeps_its_own_sides():
    """LJ1075L1 is 22 mm along its axis and 20 mm across, stated clear over 19.8 x 18 mm."""
    bench = bench_with("LJ1075L1", 19.0)
    upright = outside(bench)[0].fraction[0]
    bench.set_lens_rotation(0, 90.0)
    turned = outside(bench)[0]
    assert turned.clear_mm == pytest.approx((19.8, 18.0))
    assert turned.fraction[0] == pytest.approx(upright, abs=0.005)
    # The two segments of a disc 19 mm across that are more than 9 mm from its middle
    half_angle = math.acos(9.0 / 9.5)
    assert upright == pytest.approx(
        (2.0 * half_angle - math.sin(2.0 * half_angle)) / math.pi, abs=0.005
    )


def test_a_lens_met_twice_is_told_apart_by_its_element():
    model = double_pass_bench(behind=False).model  # no lens behind to stop the outer rays
    model.state.elements[0].diameter_mm = 30.0  # the aperture in front lets all of it in
    model.state.fields[0].diameter_mm = 25.4
    texts = [light.text() for light in light_outside(model.state)]
    assert len(texts) == len(set(texts)) > 0
    assert any("AC254-100-A's clear aperture (element 1, 22.9 mm)" in text for text in texts)


def test_nothing_traced_changes(monkeypatch):
    state = bench_with("AC508-100-A", 50.8).state()
    with_it = trace_fast(state)
    monkeypatch.setattr("raycrafter.core.analysis.lenses_lit_outside", lambda *_args: [])
    without = trace_fast(state)
    assert with_it.lit_outside_clear and not without.lit_outside_clear
    assert with_it.spot.rms_radius == without.spot.rms_radius
    np.testing.assert_array_equal(with_it.spot.x, without.spot.x)


def test_vignetting_the_report_scripts_and_agents_say_it():
    bench = bench_with("AC508-100-A", 50.8)
    sentence = "of the light is outside AC508-100-A's clear aperture (45.7 mm); a mount may block"
    result = bench.vignetting(max_angle_deg=2.0, points=3)
    assert result.transmitted[0] == pytest.approx(1.0)  # traced on, and not lost
    assert result.outside_clear[0].fraction.shape == (3,)
    assert any(sentence in note for note in vignetting_notes(result))
    assert sentence in bench.summary().warnings[0]

    tools = tools_for_empty_bench()
    tools.add_lens("AC508-100-A")
    tools.set_field(0, diameter_mm=50.8)
    assert sentence in tools.get_summary()["warnings"][0]
    (light,) = tools.get_vignetting(1.0, 2)["outside_clear_aperture"]
    assert (light["element_index"], light["clear_aperture_mm"]) == (0, [45.72])
    assert light["light_percent"][0] == pytest.approx(19.0, abs=0.5)

    model = OpticalModel()
    model.state = bench.state()
    assert build_report_html(model).count("outside AC508-100-A&#x27;s clear aperture") >= 2


def test_a_catalogue_lens_tells_agents_its_sizes():
    tools = tools_for_empty_bench()
    lens = tools.get_lens("LA1509-A")
    assert (lens["clear_diameter_mm"], lens["outside_diameter_mm"]) == (25.4, 25.4)
    assert lens["stated_clear_aperture_mm"] == [22.86]
    assert vendors.load_catalog()["32919"].stated_clear_mm is None
    assert "stated_clear_aperture_mm" not in tools.get_lens("32919")
