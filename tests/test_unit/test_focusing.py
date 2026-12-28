"""Where autofocus and "Collimate" put the image plane (#57)."""

import math
from pathlib import Path

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import availability, focusing, key_planes
from raycrafter.core.analysis import trace_fast, trace_spot
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts

SCAN_LENS_Z_MM = 100.0
SCAN_F_MM = 50.0
TUBE_F_MM = 200.0


def four_f(source_in_front_mm: float = SCAN_F_MM) -> Bench:
    """Three beams at infinity, a scan lens, and a tube lens 10 mm behind it, not yet collimated.

    The source plane stands ``source_in_front_mm`` in front of the scan lens;
    0 puts it on the lens, which a lens placed on the bench no longer does by itself (#286).
    """
    bench = Bench(empty=True)
    for angle_deg in (2.5, 5.0):
        bench.add_field(angle_deg=angle_deg)
    bench.add_paraxial_lens(SCAN_F_MM, SCAN_LENS_Z_MM, diameter_mm=40.0)
    bench.lock_source_gap(False)
    bench.set_source_z(SCAN_LENS_Z_MM - source_in_front_mm)
    if source_in_front_mm == 0.0:
        bench.lock_source_gap(True)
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


def virtual_source_image() -> Bench:
    """A collimated 4f system whose source plane is 80 mm in front of the scan lens, 30 mm
    in front of its F: the source plane has only a virtual image (280 mm in front of the
    tube lens's F')."""
    bench = four_f(source_in_front_mm=80.0)
    bench.optimise_gap(0, "collimate")
    return bench


def test_autofocus_names_a_source_plane_off_the_front_focal_point_as_the_cause():
    bench = virtual_source_image()

    with pytest.raises(focusing.SourceOffFocusError) as refusal:
        bench.autofocus()

    assert str(refusal.value) == (
        "The beams cross nowhere behind the lenses: the source plane is 30.0 mm in front of the front "
        "focal point (F) of Paraxial f=+50 mm. Put it on F (50.0 mm from the glass) and they "
        f"cross at z = {bench.elements[1].front_z_mm + TUBE_F_MM:.1f} mm."
    )


def test_putting_the_source_plane_on_the_focal_point_makes_autofocus_work():
    bench = virtual_source_image()

    bench.put_source_on_focus()

    assert bench.source_z_mm == pytest.approx(SCAN_LENS_Z_MM - SCAN_F_MM)
    assert bench.autofocus() == pytest.approx(tube_focal_plane_z(bench), abs=0.01)


def test_the_refusal_for_object_points_says_object_plane():
    """The first lens images the object 80 mm in front of it onto the second lens's F, so the
    output is collimated (an infinity-corrected system) and the object has no real image."""
    bench = Bench(empty=True)
    bench.set_finite_object(True)
    bench.add_paraxial_lens(50.0, SCAN_LENS_Z_MM, diameter_mm=40.0)
    bench.lock_source_gap(False)
    bench.set_source_z(SCAN_LENS_Z_MM - 80.0)
    image_z = SCAN_LENS_Z_MM + 80.0 * 50.0 / 30.0  # of the first lens
    bench.add_paraxial_lens(30.0, image_z + 30.0, diameter_mm=40.0)
    bench.select_field(0)

    with pytest.raises(focusing.SourceOffFocusError) as refusal:
        bench.autofocus()
    assert str(refusal.value).startswith(
        "The object points have no real image behind the lenses: the object plane is 30.0 mm in "
        "front of the front focal point (F) of Paraxial f=+50 mm. Put it on F (50.0 mm from the "
        "glass) and they are imaged at z = "
    )


def test_a_source_plane_on_the_focal_point_gets_the_plain_refusal():
    """With the plane on F the cause is not the plane, so nothing is said of it."""
    error = focusing.no_source_image_error(four_f().state())

    assert not isinstance(error, focusing.SourceOffFocusError)
    assert str(error).startswith("The output is collimated and the source plane has no real image")


SCANNER_OFF_FOCUS_DESIGN = Path(__file__).parent.parent / "data" / "scanner_off_focus.raycrafter"


def test_the_scanner_off_focus_design_of_issue_279():
    """A scanner 31.9 mm in front of the scan plane of a whitebox scan lens, a tube lens whose F
    is on its F': autofocus names the cause; with the scanner put there it puts the image where the
    beams cross. (The scanner was the source plane then; #482 made it a mirror on the bench, which
    #501 moves again. The vendor's scan plane is 0.47 mm from F, which the relay magnifies to
    10 mm short of the tube lens's F', #529.)"""
    bench = Bench.from_project(SCANNER_OFF_FOCUS_DESIGN)
    scan_plane_z = key_planes.scan_plane_z_mm(bench.state(), (1,))

    with pytest.raises(focusing.SourceOffFocusError) as refusal:
        bench.autofocus()
    assert str(refusal.value) == (
        "The scanned beams cross nowhere behind the lenses: the scanner is 31.9 mm in front of "
        "the scan plane (the vendor's scan mirror position) of Thorlabs SL50-2P2. Put it there "
        "(37.8 mm from the glass) and they cross at z = 643.5 mm."
    )

    assert scan_plane_z - bench.elements[0].front_z_mm == pytest.approx(31.90, abs=0.01)
    source_z = bench.source_z_mm
    bench.put_source_on_focus()
    assert bench.elements[0].front_z_mm == pytest.approx(scan_plane_z, abs=1e-6)
    assert bench.source_z_mm == source_z  # only the scanner moves
    assert bench.autofocus() == pytest.approx(643.5, abs=0.1)


def beam_expander(source_in_front_mm: float = 0.0) -> Bench:
    """One beam along the axis into lenses of 50 and 200 mm, not yet collimated."""
    bench = four_f(source_in_front_mm)
    bench.remove_fields([1, 2])
    return bench


def last_element_z(bench: Bench) -> float:
    return bench.elements[-1].back_z_mm


@pytest.mark.parametrize("source_in_front_mm", [0.0, 11.4, 50.0])
def test_collimating_one_beam_angle_puts_the_planes_on_the_lenses(source_in_front_mm):
    """With the source plane 11.4 mm in front, the image once went 800 mm behind the lenses."""
    bench = beam_expander(source_in_front_mm)
    bench.lock_source_gap(False)
    bench.optimise_gap(0, "collimate")

    assert bench.image_z_mm == pytest.approx(last_element_z(bench) + 1.0)
    assert bench.source_z_mm == pytest.approx(bench.elements[0].front_z_mm)


def test_autofocus_brings_back_an_image_plane_left_far_from_a_beam_expander():
    bench = beam_expander(11.4)
    bench.optimise_gap(0, "collimate")
    bench.set_source_z(bench.elements[0].front_z_mm - 11.4)
    bench.set_image_z(1700.0)

    assert bench.autofocus() == pytest.approx(last_element_z(bench) + 1.0)
    assert bench.source_z_mm == pytest.approx(bench.elements[0].front_z_mm)


@pytest.mark.parametrize(
    "change", [{"angle_deg": 1.0}, {"offset_mm": 1.0}, {"vergence_dioptres": 0.1}]
)
def test_the_source_plane_stays_put_if_moving_it_would_change_the_beam(change):
    bench = beam_expander(11.4)
    bench.set_field(0, **change)
    source_z = bench.source_z_mm
    bench.optimise_gap(0, "collimate")

    assert bench.source_z_mm == source_z
    assert bench.image_z_mm == pytest.approx(last_element_z(bench) + 1.0)


def test_a_locked_source_gap_is_left_alone():
    bench = beam_expander(11.4)
    bench.lock_source_gap(True)
    bench.optimise_gap(0, "collimate")

    assert bench.source_gap_mm == pytest.approx(11.4)


def test_beams_at_one_angle_with_different_offsets_count_as_one_angle():
    bench = beam_expander(11.4)
    bench.add_field(offset_mm=2.0)
    bench.optimise_gap(0, "collimate")

    assert bench.image_z_mm == pytest.approx(last_element_z(bench) + 1.0)


def test_with_several_angles_and_the_source_on_the_first_lens_the_image_is_where_they_cross():
    bench = four_f(source_in_front_mm=0.0)
    bench.optimise_gap(0, "collimate")

    behind_tube_mm = TUBE_F_MM + (TUBE_F_MM / SCAN_F_MM) ** 2 * SCAN_F_MM
    assert bench.image_z_mm == pytest.approx(
        bench.elements[1].front_z_mm + behind_tube_mm, abs=0.01
    )
    assert bench.source_z_mm == pytest.approx(SCAN_LENS_Z_MM)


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


def weak_narrow_lens(image_z_mm: float) -> Bench:
    """#167: a 1 mm beam through an f = 1000 mm lens at 100 mm, so collimated to 1 mrad."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(1000.0, 100.0)
    bench.set_field(0, diameter_mm=1.0)
    bench.set_image_z(image_z_mm)
    return bench


@pytest.mark.parametrize("image_z_mm", [101.0, 600.0, 1050.0])
def test_every_analysis_finds_the_same_focus_wherever_the_image_plane_is(image_z_mm):
    # Autofocus and through-focus once allowed a collimated output a focus only within 600 mm
    # of the image plane, and rays through focus within 2000 mm (#167).
    bench = weak_narrow_lens(image_z_mm)

    assert bench.through_focus().best_offset == pytest.approx(1100.0 - image_z_mm, abs=0.1)
    assert bench.focal_shift().shift_mm == pytest.approx(1100.0 - image_z_mm, abs=0.1)
    (rays,) = bench.rays_through_focus().wavelengths
    assert rays.best_focus_mm == pytest.approx(1100.0 - image_z_mm, abs=0.1)
    assert bench.autofocus() == pytest.approx(1100.0, abs=0.1)


def test_a_narrow_beam_through_the_longest_catalogue_lens_is_focused():
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=1.0)
    bench.add_paraxial_lens(2500.0, 100.0)

    assert bench.autofocus() == pytest.approx(2600.0, abs=0.5)


def test_a_focus_further_than_the_limit_behind_the_last_lens_is_none():
    # A point 1 mm beyond the focal point of an f = 100 mm lens images 10 m away, as an f/2000
    # cone (a 5 mm beam): slower than f/100, so it is none (#167).
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 200.0)
    bench.set_finite_object(True)
    bench.set_source_gap(101.0)
    spot = trace_spot(bench.state())

    assert focusing.real_focus_z(bench.state(), spot) is None
    assert bench.rays_through_focus().unavailable_reason


def test_a_far_focus_counts_only_as_a_real_cone_faster_than_the_limit():
    # A paraxial lens of f = 5000 mm takes a 100 mm beam to a focus 5 m behind it, an f/50 cone:
    # beyond FURTHEST_FOCUS_MM but faster than f/SLOWEST_FAR_FOCUS_F_NUMBER, so it counts. With
    # a 25 mm beam it is f/200 and does not (#422).
    for diameter_mm, counts in [(100.0, True), (25.0, False)]:
        bench = Bench(empty=True)
        bench.set_field(0, diameter_mm=diameter_mm)
        bench.add_paraxial_lens(5000.0, 100.0, diameter_mm=150.0)
        state = bench.state()
        found = focusing.real_focus_z(state, trace_spot(state))

        assert (found is not None) == counts
        if counts:
            assert found == pytest.approx(5100.0, abs=1.0)


def test_the_focus_limit_rule():
    assert focusing.focus_is_near_enough(2999.0, 1.0)
    assert focusing.focus_is_near_enough(6400.0, 6400.0 / focusing.SLOWEST_FAR_FOCUS_F_NUMBER)
    assert not focusing.focus_is_near_enough(6400.0, 6400.0 / 101.0)
    assert not focusing.focus_is_near_enough(-1.0, 100.0)
    assert not focusing.focus_is_near_enough(float("nan"), 100.0)


@pytest.mark.parametrize("delta_mm", [0.5, 1.0, 2.0])
def test_a_beam_reducer_a_little_out_of_adjustment_has_no_far_focus(delta_mm):
    # A 2:1 beam reducer (f = 200 then f = 100 mm) with the second lens delta_mm too far back
    # leaves slightly converging light whose focus is 20, 10 and 5.5 m behind it: a 5 mm beam
    # at f/4000 to f/1100, which is collimated for practical purposes (#167).
    bench = Bench(empty=True)
    bench.add_paraxial_lens(200.0, front_z_mm=100.0, diameter_mm=25.4)
    bench.add_paraxial_lens(100.0, front_z_mm=400.0 + delta_mm, diameter_mm=25.4)
    state = bench.state()
    spot = trace_spot(state)

    assert focusing.real_focus_z(state, spot) is None
    assert focusing.is_collimated(spot)
    assert availability.focus_reason(state, spot) == "No focus: the output is collimated"
    assert bench.autofocus() < 400.0 + delta_mm + 3.0  # just behind the last lens


@pytest.mark.parametrize("kind", ["refractor", "newtonian", "sct"])
def test_a_telescope_eyepiece_output_is_collimated_not_focused_metres_away(kind):
    # The output of a 25 mm Plossl (the eyepiece view, #419) is afocal to within a micro-radian
    # or so; its "focus" lies 7 to 14 m behind it, an f/800 or slower cone, so it is none.
    bench = Bench(empty=True)
    bench.add_instrument(
        kind, eyepiece="plossl", eyepiece_focal_length_mm=25.0, eyepiece_view="eyepiece"
    )
    state = bench._tools.model.state
    exit_pupil_z = state.image_z  # where the eyepiece put the image plane
    spot = trace_spot(state)
    last_z = state.last_back_z_ignoring_mirrors()

    assert focusing.real_focus_z(state, spot) is None
    assert availability.focus_reason(state, spot) == "No focus: the output is collimated"
    # With the telescope's edge field (#459) the beams cross at the exit pupil: it stays there.
    assert bench.autofocus() == pytest.approx(exit_pupil_z, abs=0.5)
    # With beams on the axis alone, the image plane goes just behind the last lens.
    bench.remove_fields([index for index, light in enumerate(bench.fields) if light.angle_deg])
    assert bench.autofocus() - last_z < 3.0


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

    # The source plane, on the first lens, is still imaged: at the exit pupil.
    assert focusing.source_image_z(state) == pytest.approx(463.0)
    assert any("afocal" in note for note in compute_annotations(state).notes)
    state.elements[0].assembly_id = state.elements[1].assembly_id = 1
    state.assembly_names[1] = "Telescope"
    assert key_planes.focal_planes(state, (0, 1)) == []
    assert trace_fast(state).summary.effective_focal_length == math.inf


# ------------------------------------------------------------ what best focus means


def singlet(angle_deg: float = 0.0) -> Bench:
    """A plano-convex lens, flat side first: plenty of spherical aberration."""
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A", 100.0)
    bench.flip_lens(0)
    bench.set_field(0, diameter_mm=10.0, angle_deg=angle_deg)
    return bench


def crossing_z(bench: Bench, diameter_mm: float) -> float:
    """Where the edge of a beam along the axis crosses it."""
    bench.set_field(0, diameter_mm=diameter_mm)
    spot = trace_spot(bench.state())
    edge = np.argmax(np.hypot(spot.slope_x, spot.slope_y))
    position = np.array([spot.position_x[edge], spot.position_y[edge]])
    slope = np.array([spot.slope_x[edge], spot.slope_y[edge]])
    return bench.image_z_mm - position @ slope / (slope @ slope)


def test_with_spherical_aberration_the_wavefront_is_best_midway_to_the_marginal_focus():
    """The textbook result for primary spherical aberration. The smallest RMS spot is further
    towards the marginal focus (2/3 of the way with the pupil sampled evenly)."""
    bench = singlet()
    bench.set_image_z(250.0)
    paraxial_z, marginal_z = crossing_z(bench, 0.1), crossing_z(bench, 10.0)
    aberration_mm = marginal_z - paraxial_z
    assert aberration_mm < -1.0

    way_to_marginal = {
        criterion: (bench.autofocus(criterion) - paraxial_z) / aberration_mm
        for criterion in ("spot", "wavefront")
    }

    assert way_to_marginal["wavefront"] == pytest.approx(0.5, abs=0.02)
    assert 0.6 < way_to_marginal["spot"] < 0.8


@pytest.mark.parametrize("angle_deg", [0.0, 4.0])
@pytest.mark.parametrize("profile", ["uniform", "gaussian"])
def test_no_plane_nearby_has_a_smaller_wavefront_error(angle_deg, profile):
    bench = singlet(angle_deg)
    bench.set_beam_profile(profile)
    bench.set_image_z(230.0)  # far from focus: the answer must not depend on the start
    best_z = bench.autofocus("wavefront")

    def rms_waves(image_z: float) -> float:
        bench.set_image_z(image_z)
        state = bench.state()
        # The RMS as the window shows it (the quadrature, #271), as autofocus counts it (#275).
        (wave,) = trace_wavefronts(state, [state.selected_field], 33, quadrature=True)
        return wave.rms_waves

    at_best = rms_waves(best_z)
    assert at_best < rms_waves(best_z - 0.02)
    assert at_best < rms_waves(best_z + 0.02)
    assert bench.autofocus("wavefront") == pytest.approx(best_z, abs=1e-4)


def test_an_ideal_lens_focuses_alike_by_either_criterion():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0, diameter_mm=40.0)
    assert bench.autofocus("wavefront") == pytest.approx(200.0, abs=1e-3)
    assert bench.autofocus("spot") == pytest.approx(200.0, abs=1e-3)


def test_a_collimated_output_is_treated_alike_by_either_criterion():
    bench = four_f()
    bench.optimise_gap(0, "collimate")
    bench.set_image_z(700.0)
    assert bench.autofocus("wavefront") == pytest.approx(tube_focal_plane_z(bench), abs=0.01)


def test_an_unknown_criterion_is_refused_and_moves_nothing():
    bench = singlet()
    before = bench.image_z_mm
    with pytest.raises(ValueError, match="wavefront"):
        bench.autofocus("sharpest")
    assert bench.image_z_mm == before


def biconvex_at_two_degrees() -> Bench:
    """The evaluation's 100mm_TL_biconvex_obj_at_infinity: a 40 mm beam through an f = 100 mm
    biconvex lens, selected at 2 degrees. Its wavefront is steep enough that the grid's RMS
    (33 across) and the quadrature's have their minima 30 um apart (#275)."""
    bench = Bench(empty=True)
    bench.add_lens("LB1630-A", 100.0)
    bench.set_field(0, diameter_mm=40.0, angle_deg=2.0)
    return bench


def rms_waves_at(bench: Bench, image_z_mm: float, quadrature: bool) -> float:
    """The selected field's RMS wavefront (waves) with the image plane at ``image_z_mm``."""
    bench.set_image_z(image_z_mm)
    state = bench.state()
    (wave,) = trace_wavefronts(
        state, [state.selected_field], SWEEP_PUPIL_SAMPLES, quadrature=quadrature
    )
    return wave.rms_waves


def best_focus_offset_at(bench: Bench, quadrature: bool) -> float:
    """How far behind the image plane the RMS wavefront is smallest, by the grid or by the
    quadrature (``PupilWave.best_focus_offset_mm``)."""
    state = bench.state()
    (wave,) = trace_wavefronts(
        state, [state.selected_field], SWEEP_PUPIL_SAMPLES, quadrature=quadrature
    )
    return wave.best_focus_offset_mm()


def test_wavefront_autofocus_lands_at_the_best_focus_of_the_quadrature_rms():
    """Autofocus counts the pupil as the RMS wavefront does (#271, #275): at the plane it
    chooses the quadrature has nothing left to move (to a tenth of a micrometre), where the
    grid's best focus is 28 um further on. (Moving the plane also moves the reference sphere,
    which the offset ignores, so the RMS re-traced at planes near it has its lowest point 33 um on:
    0.07 % lower, of 9.8 waves.)"""
    bench = biconvex_at_two_degrees()
    bench.set_image_z(230.0)

    best_z = bench.autofocus("wavefront")

    assert best_focus_offset_at(bench, quadrature=True) == pytest.approx(0.0, abs=1e-4)
    assert abs(best_focus_offset_at(bench, quadrature=False)) > 0.02  # where the sampling matters
    at_best = rms_waves_at(bench, best_z, quadrature=True)
    for nearby_mm in (-0.1, -0.05, 0.05, 0.1):
        assert rms_waves_at(bench, best_z + nearby_mm, quadrature=True) > at_best * 0.998


def test_the_offset_of_best_focus_is_the_lowest_point_of_the_rms_over_the_same_nodes():
    """``best_focus_offset_mm`` and ``focus_parabola`` use ``PupilWave.nodes``, the RMS's own
    samples: with the quadrature the variance at no shift is its ``rms_waves`` squared, and the
    parabola gives the variance at a shifted plane."""
    bench = biconvex_at_two_degrees()
    bench.autofocus("wavefront")
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], SWEEP_PUPIL_SAMPLES, quadrature=True)
    assert wave.quadrature is not None

    variance, cross, curvature = wave.focus_parabola()

    assert variance == pytest.approx(wave.rms_waves**2, rel=1e-9)
    assert wave.best_focus_offset_mm() == pytest.approx(-cross / curvature, rel=1e-12)
    # A plane moved along the axis: the parabola, less the reference sphere's move with it (0.5 %).
    shifted_z = bench.image_z_mm + 0.05
    expected = variance + 2.0 * cross * 0.05 + curvature * 0.05**2
    assert rms_waves_at(bench, shifted_z, True) ** 2 == pytest.approx(expected, rel=1e-2)


def test_with_quadrature_alone_leaves_a_cut_pupil_on_the_grid_for_its_best_focus():
    """``with_quadrature`` leaves a cut pupil alone, so the nodes are the rays. (The autofocus adds
    ``with_cut_quadrature``: ``test_cut_pupil_quadrature``.)"""
    bench = biconvex_at_two_degrees()
    bench.set_field(0, diameter_mm=60.0)  # wider than the 50.8 mm lens
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], SWEEP_PUPIL_SAMPLES, quadrature=True)

    assert wave.some_rays_cut
    assert wave.quadrature is None
    weight = wave.amplitude
    defocus = wave.without_tilt(np.sqrt(wave.image_index**2 - wave.cosine_l**2 - wave.cosine_m**2))
    by_rays = -np.sum(weight * wave.without_tilt(wave.phase_mm) * defocus) / np.sum(
        weight * defocus**2
    )
    assert wave.best_focus_offset_mm() == pytest.approx(by_rays, rel=1e-9)


def test_the_image_plane_keeps_its_gap_when_dragged_and_stays_behind_the_lenses_when_set():
    # One rule for dragging in the side view and the Focus rays plot (#11 of the review), and one
    # for set_image_z and autofocus, whose focus may be nearer.
    from raycrafter.core.gaps import MIN_IMAGE_GAP_MM
    from tests.act508 import act508_model

    model = act508_model()
    state = model.state
    lowest_z = state.last_back_z() + MIN_IMAGE_GAP_MM
    assert focusing.image_z_within_limits(state, 0.0) == lowest_z
    assert focusing.image_z_within_limits(state, 500.0, highest_z=400.0) == 400.0
    assert focusing.image_z_within_limits(state, 250.0) == 250.0
    with pytest.raises(ValueError, match="behind the lenses"):
        model.set_image_z(state.last_back_z())
    with pytest.raises(ValueError, match="finite"):
        model.set_image_z(math.inf)
    model.set_image_z(lowest_z - 0.1)
    assert state.image_z == lowest_z - 0.1
    model.set_gap_locked(0, True)
    with pytest.raises(ValueError, match="locked"):
        model.set_image_z(300.0)
