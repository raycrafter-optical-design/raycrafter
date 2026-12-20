"""Vignetting and relative illumination against field angle (#50), against known values."""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import examples
from raycrafter.core.detector import pupil_points
from raycrafter.core.model import OpticalModel
from raycrafter.core.vignetting import compute_vignetting, covered_area
from raycrafter.report import build_report_html


def thin_lens_at_the_stop(diameter_mm: float = 1.0) -> Bench:
    """An ideal lens of 50 mm that is its own stop, with the image plane at its focus."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 200.0, diameter_mm=diameter_mm)
    bench.set_image_z(250.0)
    bench.set_field(0, diameter_mm=0.5 * diameter_mm)  # all of it enters the lens
    return bench


def test_a_thin_lens_at_the_stop_follows_the_cos_fourth_law():
    result = thin_lens_at_the_stop().vignetting(max_angle_deg=30.0, points=4)

    expected = np.cos(np.radians(result.angles_deg)) ** 4
    assert result.relative_illumination == pytest.approx(expected, rel=1e-3)
    assert result.transmitted == pytest.approx(1.0)
    assert not result.blockers


def test_the_cos_fourth_law_for_a_finite_object_too():
    bench = thin_lens_at_the_stop()
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(100.0)  # 100 mm in front, imaged 100 mm behind
    bench.set_image_z(300.0)

    result = bench.vignetting(max_angle_deg=20.0, points=3)

    expected = np.cos(np.radians(result.angles_deg)) ** 4
    assert result.relative_illumination == pytest.approx(expected, rel=1e-3)


def test_an_image_plane_out_of_focus_keeps_the_energy():
    """The light from a patch of the scene lands on a larger patch of a plane further on, so
    the relative illumination is unchanged for a thin lens (every ray magnified alike)."""
    bench = thin_lens_at_the_stop()
    bench.set_image_z(260.0)

    result = bench.vignetting(max_angle_deg=20.0, points=3)

    expected = np.cos(np.radians(result.angles_deg)) ** 4
    assert result.relative_illumination == pytest.approx(expected, rel=1e-3)


def overlap_fraction(radius: float, separation: float) -> float:
    """The share of a disc that lies inside an equal disc whose centre is this far off."""
    half = separation / (2.0 * radius)
    return 2.0 / np.pi * (np.arccos(half) - half * np.sqrt(1.0 - half**2))


def test_an_aperture_off_the_beam_cuts_the_share_that_two_discs_overlap():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0, diameter_mm=40.0)
    bench.add_aperture(150.0, diameter_mm=10.0)
    bench.set_image_z(200.0)
    bench.set_field(0, diameter_mm=20.0)  # converging to half its width at the aperture

    result = bench.vignetting(max_angle_deg=4.0, points=5)

    offsets_mm = 50.0 * np.tan(np.radians(result.angles_deg))  # of the beam's centre there
    # The beam is 10 mm wide at the aperture, as wide as the opening.
    expected = [overlap_fraction(5.0, offset) for offset in offsets_mm]
    assert result.transmitted == pytest.approx(expected, abs=0.01)
    (blocker,) = result.blockers
    assert blocker.element_index == 1 and "Aperture" in blocker.name
    assert result.transmitted + blocker.fraction == pytest.approx(1.0)


def test_each_thing_that_stops_light_is_named_and_the_shares_add_up():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0, diameter_mm=14.0)
    bench.add_paraxial_lens(100.0, 160.0, diameter_mm=12.0)

    result = bench.vignetting(max_angle_deg=12.0, points=7)

    total = result.transmitted + sum(blocker.fraction for blocker in result.blockers)
    assert total == pytest.approx(1.0)
    assert [blocker.element_index for blocker in result.blockers] == [1]
    assert result.blocked_at(-1)[0][0].endswith("(element 1)")
    assert result.blocked_at(0) == []
    assert np.all(np.diff(result.transmitted) <= 1e-9)


def test_relative_illumination_falls_for_a_real_lens():
    bench = Bench()  # an ACT508-200-A
    bench.autofocus()

    result = bench.vignetting(max_angle_deg=20.0, points=5)

    assert np.all(np.diff(result.relative_illumination) < 0.0)
    assert result.relative_illumination[-1] == pytest.approx(0.76, abs=0.03)
    assert not result.stop_chosen and result.stop_name == "ACT508-200-A"


@pytest.mark.parametrize(
    "build, reason",
    [(examples.scan_relay, "collimated"), (examples.galilean_beam_expander, "collimated")],
)
def test_a_collimated_output_has_no_relative_illumination(build, reason):
    result = compute_vignetting(build(), points=3)

    assert reason in result.illumination_note
    assert np.isnan(result.relative_illumination).all()
    assert result.transmitted[0] == pytest.approx(1.0)


def test_a_narrow_cone_brought_to_a_focus_still_has_an_image_to_light():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(500.0, 100.0)
    bench.set_field(0, diameter_mm=1.0)
    bench.add_aperture(90.0, 1.0)
    bench.set_stop(0)
    bench.autofocus()

    result = bench.vignetting()

    assert result.illumination_note == ""
    assert result.relative_illumination[0] == pytest.approx(1.0)


def test_a_diverging_beam_has_no_relative_illumination():
    bench = thin_lens_at_the_stop()
    bench.set_field(0, vergence_dioptres=-2.0)

    result = bench.vignetting(max_angle_deg=5.0, points=3)

    assert "diverging" in result.illumination_note


def test_the_area_covered_is_that_of_the_part_that_gets_through():
    pupil_x, pupil_y = pupil_points(2000)
    all_through = np.ones(2000, dtype=bool)
    stretched = covered_area(pupil_x, pupil_y, 3.0 * pupil_x, 2.0 * pupil_y, all_through)
    half = covered_area(pupil_x, pupil_y, 3.0 * pupil_x, 2.0 * pupil_y, pupil_x > 0)

    assert stretched == pytest.approx(6.0 * np.pi, rel=1e-6)
    assert half == pytest.approx(3.0 * np.pi, rel=0.01)
    assert covered_area(pupil_x, pupil_y, pupil_x, pupil_y, ~all_through) == 0.0


def test_no_lens_gives_a_reason():
    result = Bench(empty=True).vignetting(max_angle_deg=5.0, points=3)

    assert "No lens" in result.unavailable_reason and result.angles_deg.size == 0


def test_the_agent_tool_and_the_report():
    answer = DesignTools(OpticalModel()).get_vignetting(max_angle_deg=5.0, points=3)

    assert answer["transmitted_percent"] == [100.0, 100.0, 100.0]
    assert answer["relative_illumination_percent"][0] == 100.0
    page = build_report_html(OpticalModel())
    assert 'data-key="vignetting"' in page and "transmitted" in page


def lens_then_iris_then_lens() -> Bench:
    """A lens, an iris that is the stop (at 160 mm) and a second lens; image plane at 600 mm."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(200.0, 50.0, diameter_mm=25.4)
    bench.add_aperture(160.0, diameter_mm=4.0)
    bench.add_paraxial_lens(80.0, 400.0, diameter_mm=25.4)
    bench.set_field(0, diameter_mm=8.0)
    bench.set_stop(1)
    bench.set_fields_fill_stop(True)
    bench.set_image_z(600.0)
    return bench


def test_an_evaluation_plane_in_front_of_the_stop_keeps_the_designs_stop():
    """#263: the iris is behind the plane, so it is not in the cut-off design, but it is still
    the stop whose filled aperture the relative illumination is worked out for. Between ideal
    lenses a plane in front of it changes the image's size but not the ratio of the brightness
    at an angle to that on the axis, so the whole design's answer is the one to match."""
    bench = lens_then_iris_then_lens()
    whole = bench.vignetting(0, max_angle_deg=1.0, points=3)
    bench.evaluation_plane = 140.0  # in front of the iris

    cut = bench.vignetting(0, max_angle_deg=1.0, points=3)

    assert cut.stop_name == whole.stop_name and "Aperture" in cut.stop_name
    assert cut.stop_chosen and whole.stop_chosen
    assert cut.relative_illumination[0] == pytest.approx(1.0)
    assert cut.relative_illumination == pytest.approx(whole.relative_illumination, rel=1e-3)
    assert cut.relative_illumination[-1] < 1.0  # not the flat answer of a missing stop
    assert cut.transmitted == pytest.approx(whole.transmitted)


def test_an_evaluation_plane_in_front_of_an_unchosen_stop_is_not_reported_as_chosen():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 200.0, diameter_mm=1.0)
    bench.add_paraxial_lens(50.0, 300.0, diameter_mm=1.0)
    bench.set_field(0, diameter_mm=0.5)
    bench.set_image_z(500.0)
    bench.evaluation_plane = 250.0  # in front of the second lens

    result = bench.vignetting(0, max_angle_deg=5.0, points=3)

    assert not result.stop_chosen and not result.illumination_note


@pytest.mark.parametrize("angle_x_deg, angle_deg", [(5.0, 0.0), (-5.0, 0.0), (3.0, 4.0)])
def test_relative_illumination_is_the_same_whichever_way_the_field_leans(angle_x_deg, angle_deg):
    """#473: a field leaning in x gave NaN at every angle (at 0 the beam turned "to the side"
    was turned along the sweep, so the image area there was 0). For a lens of revolution the
    way the field leans does not matter."""

    def relative_illumination(angle_x: float, angle_y: float) -> np.ndarray:
        bench = Bench(empty=True)
        bench.add_lens("LA1509-A", front_z_mm=20.0)
        bench.set_field(0, diameter_mm=10.0, angle_deg=angle_y, angle_x_deg=angle_x)
        bench.set_image_z(120.0)
        return np.asarray(bench.vignetting().relative_illumination)

    leaning = relative_illumination(angle_x_deg, angle_deg)
    assert np.all(np.isfinite(leaning))
    # Alike to 2e-5 (the finite steps of the image area); NaN before the fix.
    assert leaning == pytest.approx(relative_illumination(0.0, 5.0), abs=1e-4)
