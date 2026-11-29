"""Where autofocus and "Collimate" put the image plane (#57)."""

import math

import pytest

from raycrafter.api import Bench
from raycrafter.core import focusing, key_planes
from raycrafter.core.analysis import trace_fast
from raycrafter.core.overlays import compute_annotations

SCAN_LENS_Z_MM = 100.0
SCAN_F_MM = 50.0
TUBE_F_MM = 200.0


def four_f(source_in_front_mm: float = SCAN_F_MM) -> Bench:
    """Three beams at infinity, a scan lens, and a tube lens 10 mm behind it, not yet collimated.

    The source plane (a scan mirror) stands ``source_in_front_mm`` in front of the scan lens.
    """
    bench = Bench(empty=True)
    for angle_deg in (2.5, 5.0):
        bench.add_field(angle_deg=angle_deg)
    bench.add_paraxial_lens(SCAN_F_MM, SCAN_LENS_Z_MM, diameter_mm=40.0)
    if source_in_front_mm > 0.0:
        bench.lock_source_gap(False)
        bench.set_source_z(SCAN_LENS_Z_MM - source_in_front_mm)
    bench.add_paraxial_lens(TUBE_F_MM, diameter_mm=120.0)  # wide enough to clip nothing
    bench.select_field(0)
    return bench


def tube_focal_plane_z(bench: Bench) -> float:
    return bench.elements[1].front_z_mm + TUBE_F_MM


def test_collimating_a_4f_system_puts_the_image_plane_at_the_tube_lens_focus():
    bench = four_f()

    bench.optimise_gap(0, "collimate", lock=True)

    assert bench.elements[1].front_z_mm == pytest.approx(SCAN_LENS_Z_MM + SCAN_F_MM + TUBE_F_MM)
    assert bench.image_z_mm == pytest.approx(tube_focal_plane_z(bench), abs=0.01)


def test_autofocus_on_a_4f_system_returns_to_the_tube_lens_focus():
    bench = four_f()
    bench.optimise_gap(0, "collimate")
    bench.set_image_z(700.0)

    assert bench.autofocus() == pytest.approx(tube_focal_plane_z(bench), abs=0.01)


@pytest.mark.parametrize("source_in_front_mm", [20.0, 50.0, 60.0])
def test_a_collimated_output_images_the_source_plane(source_in_front_mm):
    bench = four_f(source_in_front_mm)
    bench.optimise_gap(0, "collimate")

    # An afocal pair images a plane d in front of f1 to f2 + (f2/f1)^2 (f1 - d) behind f2.
    behind_tube_mm = TUBE_F_MM + (TUBE_F_MM / SCAN_F_MM) ** 2 * (SCAN_F_MM - source_in_front_mm)
    expected_z = bench.elements[1].front_z_mm + behind_tube_mm

    assert bench.autofocus() == pytest.approx(expected_z, abs=0.01)


def test_a_beam_expander_with_the_source_at_its_first_lens_keeps_the_image_plane():
    bench = four_f(source_in_front_mm=0.0)
    image_before = bench.image_z_mm
    result = bench.optimise_gap(0, "collimate")

    # The image plane moved with the lens behind the gap, as for any typed gap, no further.
    moved_mm = result.gap_after_mm - result.gap_before_mm
    assert bench.image_z_mm == pytest.approx(image_before + moved_mm)
    with pytest.raises(ValueError, match="collimated"):
        bench.autofocus()
    assert bench.image_z_mm == pytest.approx(image_before + moved_mm)


def test_a_locked_image_gap_moves_with_the_lens_when_collimating():
    bench = four_f()
    image_gap_mm = bench.image_z_mm - bench.elements[1].front_z_mm
    bench.lock_gap(1)

    bench.optimise_gap(0, "collimate")

    assert bench.image_z_mm - bench.elements[1].front_z_mm == pytest.approx(image_gap_mm)


def test_diverging_light_leaves_the_image_plane_where_it_is():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(-50.0, 100.0)
    image_before = bench.image_z_mm

    with pytest.raises(ValueError, match="no focus"):
        bench.autofocus()
    assert bench.image_z_mm == image_before


def test_swapping_the_tube_lens_does_not_send_the_image_plane_back_to_it():
    bench = four_f()
    bench.set_field(0, diameter_mm=2.0)  # narrow enough for the replacement lens
    bench.optimise_gap(0, "collimate")
    image_before = bench.image_z_mm

    # A longer tube lens in the same place: the output now diverges.
    bench.replace_lens(1, paraxial_focal_length_mm=400.0)
    assert bench.image_z_mm == image_before
    with pytest.raises(ValueError):
        bench.autofocus()
    assert bench.image_z_mm == image_before

    bench.optimise_gap(0, "collimate")
    assert bench.image_z_mm == pytest.approx(bench.elements[1].front_z_mm + 400.0, abs=0.01)


def test_a_narrow_beam_with_a_distant_focus_is_still_focused():
    # Its rays are within 1 mrad of each other, so it also counts as "collimated".
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=0.5)
    bench.add_paraxial_lens(400.0, 100.0)

    assert bench.autofocus() == pytest.approx(500.0, abs=0.1)


def test_a_real_4f_system_focuses_near_the_tube_lens_back_focal_plane():
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=4.0)  # the output beam is four times as wide
    bench.add_field(diameter_mm=4.0, angle_deg=2.5)
    bench.add_lens("AC254-050-A", 100.0)
    bench.lock_source_gap(False)
    front_focus_z = min(plane.z_mm for plane in key_planes.focal_planes(bench.state(), (0,)))
    bench.set_source_z(front_focus_z)
    bench.add_lens("AC254-200-A")
    bench.select_field(0)
    bench.optimise_gap(0, "collimate")

    rear_focus_z = max(plane.z_mm for plane in key_planes.focal_planes(bench.state(), (1,)))
    assert bench.autofocus() == pytest.approx(rear_focus_z, abs=1.0)


@pytest.fixture
def rounded_telescope() -> Bench:
    """f = 300 and 30 mm, 330 mm apart: afocal, but rounding leaves f = -3.8e17 mm."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(300.0, 100.0)
    bench.add_paraxial_lens(30.0, 430.0)
    return bench


def test_an_afocal_system_has_infinite_focal_lengths(rounded_telescope):
    summary = rounded_telescope.summary()

    assert summary.effective_focal_length_mm == math.inf
    assert summary.back_focal_length_mm == math.inf
    assert summary.f_number is None


def test_an_afocal_system_has_no_focal_points(rounded_telescope):
    state = rounded_telescope.state()

    assert focusing.source_image_z(state) is None
    assert any("afocal" in note for note in compute_annotations(state).notes)
    state.elements[0].assembly_id = state.elements[1].assembly_id = 1
    state.assembly_names[1] = "Telescope"
    assert key_planes.focal_planes(state, (0, 1)) == []
    assert trace_fast(state).summary.effective_focal_length == math.inf
