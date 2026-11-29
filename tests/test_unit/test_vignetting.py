"""Vignetting and relative illumination against field angle (#50), against known values."""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import examples
from raycrafter.core.detector import pupil_points
from raycrafter.core.model import OpticalModel
from raycrafter.core.vignetting import compute_vignetting, covered_area
from raycrafter.mcp_server.tools import DesignTools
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


def test_a_mount_bore_is_named_as_what_cuts_the_light():
    bench = thin_lens_at_the_stop(diameter_mm=20.0)
    bench.add_custom_mount(
        "Tube", 150.0, length_mm=5.0, outer_size_mm=30.0, bores=[{"diameter_mm": 14.0}]
    )

    result = bench.vignetting(max_angle_deg=12.0, points=4)

    assert [blocker.mount_index for blocker in result.blockers] == [0]
    assert result.blockers[0].name == "Tube"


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
