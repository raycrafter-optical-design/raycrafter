"""The curves against angle, the map over a scan and the comparison page with field curvature and tilt
not counted (#646): every point at its own best focus."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.lens_search_jobs import _judged_as_then
from raycrafter.control.tolerance_report_view import design_changes
from raycrafter.core.evaluation_plane import evaluated_state
from raycrafter.core.examples import (
    galvo_pair_scan_tube_catalogue,
    parabolic_scan_engine_catalogue,
    relay_4f_galvos_catalogue,
    two_photon_cousa,
)
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.focal_bow import (
    LARGE_BOW_UM,
    focal_sheet,
    parallel_at_sample_um,
    sample_scale,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.own_focus import ignores_field_curvature, own_shift_mm
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.placement import append_element
from raycrafter.core.plot_geometry import psf_text
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.report.comparison_metrics import BOW, STREHL, design_metrics, judged_alike


def curved_singlet(ignore: bool | None = None) -> OpticalModel:
    """A lens with little but field curvature and astigmatism at 4 degrees, focused on the axis."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A", "Thorlabs")
    model.state.fields[0].diameter_mm = 5.0
    model.add_field()
    model.state.fields[1].diameter_mm = 5.0
    model.state.fields[1].angle_deg = 4.0
    model.select_field(0)
    model.autofocus()
    model.set_ignore_field_curvature(ignore)
    return model


def test_each_angle_is_judged_at_its_own_focus():
    flat = curved_singlet().compute_wavefront_vs_field(points=5)
    own = curved_singlet(True).compute_wavefront_vs_field(points=5)
    assert flat.sheet is None and own.sheet is not None
    assert (own.rms_waves <= flat.rms_waves + 1e-6).all()
    assert own.rms_waves[0, -1] < 0.8 * flat.rms_waves[0, -1]
    assert own.strehl[0, -1] > flat.strehl[0, -1]
    assert any("own best focus" in note for note in own.notes)


def test_it_is_what_the_plane_moved_there_gives():
    model = curved_singlet(True)
    own = model.compute_wavefront_vs_field(points=3)
    model.set_ignore_field_curvature(False)
    there = []
    focus = model.state.image_z
    for shift_mm in np.linspace(-3.0, 1.0, 81):
        model.set_image_z(focus + shift_mm)
        there.append(model.compute_wavefront_vs_field(points=3).rms_waves[0, -1])
    assert own.rms_waves[0, -1] == pytest.approx(min(there), rel=0.02)


def test_the_plane_makes_no_difference():
    model = curved_singlet(True)
    before = model.compute_wavefront_vs_field(points=3)
    spots = model.compute_rms_vs_field(points=3)
    model.set_image_z(model.state.image_z + 0.3)
    after = model.compute_wavefront_vs_field(points=3)
    assert after.strehl == pytest.approx(before.strehl, abs=0.005)
    assert after.sheet.bow_mm == pytest.approx(before.sheet.bow_mm, rel=0.01)
    assert model.compute_rms_vs_field(points=3).rms_radius == pytest.approx(
        spots.rms_radius, rel=0.01
    )


def test_wavelengths_share_a_focus_so_that_colour_still_counts():
    model = curved_singlet(True)
    model.set_image_z(model.state.image_z + 0.5)
    alone = model.compute_wavefront_vs_field(points=2).rms_waves[0, 0]
    model.add_field()
    model.state.fields[2].diameter_mm = 5.0
    model.state.fields[2].wavelength_nm = 1000.0
    both = model.compute_wavefront_vs_field(points=2).rms_waves[:, 0]
    assert both.max() > alone + 0.02


def test_the_spot_is_smallest_at_its_own_focus():
    flat = curved_singlet().compute_rms_vs_field(points=5)
    own = curved_singlet(True).compute_rms_vs_field(points=5)
    assert flat.sheet is None and own.sheet is not None
    assert (own.rms_radius <= flat.rms_radius + 1e-9).all()
    assert own.rms_radius[0, -1] < 0.8 * flat.rms_radius[0, -1]


@pytest.fixture(scope="module")
def scanned() -> Bench:
    bench = Bench()
    bench._tools.model.state = two_photon_cousa()
    return bench


def test_a_scan_is_judged_so_by_itself_and_its_map_follows(scanned):
    assert scanned.ignores_field_curvature
    own = scanned.scan_map(points=3)
    scanned.set_ignore_field_curvature(False)
    flat = scanned.scan_map(points=3)
    scanned.set_ignore_field_curvature(None)
    assert not own.sheet.is_counted and flat.sheet.is_counted
    assert (own.rms_waves <= flat.rms_waves + 1e-4).all()
    curve = scanned.wavefront_vs_field(points=3)
    middle = own.strehl[1, 1]
    assert middle == pytest.approx(curve.strehl[0, 0], abs=0.005)
    # Behind an objective the foci lie in the sample itself
    assert own.sheet.at_sample_um == pytest.approx(1000.0 * own.sheet.bow_mm)


def test_a_bow_is_large_over_its_limit_for_the_assumed_objective(scanned):
    state = curved_singlet().state
    assert not focal_sheet(state, np.array([0.0, 5.0])).is_large  # no scan: no sample to speak of
    assert focal_sheet(state, np.array([1.0, np.nan])) is None
    bow_um = LARGE_BOW_UM / 1000.0
    assert focal_sheet(scanned._state(), np.array([0.0, 1.1 * bow_um])).is_large
    assert not focal_sheet(scanned._state(), np.array([0.0, 0.9 * bow_um])).is_large


def test_designs_compared_are_all_judged_one_way():
    flat, own = curved_singlet().state, curved_singlet(True).state
    alike, said = judged_alike([flat, flat])
    assert said == "" and alike[0] is flat
    alike, said = judged_alike([flat, own])
    assert "every design here" in said
    assert [state.ignore_field_curvature for state in alike] == [True, True]
    assert flat.ignore_field_curvature is None  # the design itself is left alone
    first, second = (design_metrics(state) for state in alike)
    assert first[STREHL] == pytest.approx(second[STREHL])
    assert first[STREHL] > design_metrics(flat)[STREHL]


def test_the_psf_says_what_it_would_be_refocused():
    """Its picture and its Strehl ratio stay those of the image plane."""
    flat, own = curved_singlet(), curved_singlet(True)
    for model in (flat, own):
        model.select_field(1)
    plain, refocused = flat.compute_psf(), own.compute_psf()
    assert refocused.strehl == pytest.approx(plain.strehl)
    assert "refocused" not in psf_text(plain)
    assert f"({refocused.strehl_refocused:.3f} refocused)" in psf_text(refocused)
    swept = own.compute_wavefront_vs_field(points=2).strehl[0, -1]
    assert refocused.strehl_refocused == pytest.approx(swept, abs=0.01)


def test_the_comparison_gives_the_bow_however_it_is_judged():
    model = OpticalModel(empty=True)
    model.state = two_photon_cousa()
    for ignore in (True, False):
        model.set_ignore_field_curvature(ignore)
        sheet = model.compute_scan_map().sheet
        assert sheet.is_counted is not ignore
        assert design_metrics(model.state)[BOW] == pytest.approx(sheet.at_sample_um)


def test_a_large_bow_is_said_where_it_counts_too():
    model = OpticalModel(empty=True)
    model.state = galvo_pair_scan_tube_catalogue()
    model.set_ignore_field_curvature(False)
    scan_map = model.compute_scan_map()
    assert scan_map.sheet.is_large
    (said,) = [note for note in scan_map.notes if "LARGE" in note]
    assert "are counted" in said and "not counted" not in said
    small = model.compute_wavefront_vs_field()
    assert not small.sheet.is_large and not small.sheet.note
    camera = curved_singlet()  # no mirror scans: nobody asks
    assert camera.compute_wavefront_vs_field().sheet is None


def test_the_numbers_do_not_depend_on_where_the_plane_is():
    model = curved_singlet(True)
    here = model.compute_wavefront_vs_field(points=3)
    z_mm = model.state.image_z
    for moved_mm in (3.0, 15.0):
        model.set_image_z(z_mm + moved_mm)
        there = model.compute_wavefront_vs_field(points=3)
        assert there.strehl == pytest.approx(here.strehl, abs=1e-3)
        assert there.rms_waves == pytest.approx(here.rms_waves, abs=3e-4)


def test_a_tilt_is_seen_on_both_sides_of_the_axis():
    model = OpticalModel(empty=True)
    state = two_photon_cousa()
    model.state = perturbed(state, {4: ElementErrors(tilt_x_deg=2.0, tilt_y_deg=2.0)})
    one_side = own_focus_shifts(model, [0.0, 0.5, 1.0])
    sheet = model.compute_wavefront_vs_field().sheet
    assert sheet.at_sample_um > 1.1 * 1000.0 * np.ptp(one_side)


def own_focus_shifts(model, shares):
    state = model.state
    largest = max(model.compute_wavefront_vs_field().angles_deg)
    lights = [swung_to_angle(state, state.selected_field, share * largest) for share in shares]
    return [own_shift_mm([wave]) for wave in trace_wavefronts(state, lights, 33)]


def test_a_relay_to_a_next_mirror_is_not_taken_for_one_to_an_objective():
    relay = relay_4f_galvos_catalogue()
    scale = sample_scale(relay, collimated=True)
    assert scale.um_per_mm == pytest.approx(parallel_at_sample_um(1e-6, to_mirror=True))
    assert "next mirror" in scale.assumed
    onto_objective = sample_scale(galvo_pair_scan_tube_catalogue(), collimated=True)
    assert onto_objective.um_per_mm == pytest.approx(parallel_at_sample_um(1e-6))


def test_what_is_behind_the_evaluation_plane_is_not_assumed():
    """The same bow seen at the intermediate image comes to the same in the sample."""
    model = OpticalModel(empty=True)
    model.state = two_photon_cousa()
    at_sample = model.compute_scan_map().sheet.at_sample_um
    model.set_evaluation_plane(model.state.elements[3].back_z + 40.0)
    before = model.compute_scan_map().sheet
    scale = sample_scale(evaluated_state(model.state))
    assert not scale.assumed
    assert 0.2 * at_sample < before.at_sample_um < 5.0 * at_sample


def test_a_report_is_out_of_date_once_it_is_judged_otherwise():
    model = OpticalModel(empty=True)
    model.state = two_photon_cousa()
    then = state_to_dict(model.state)
    model.set_ignore_field_curvature(True)  # as it was, by itself
    assert design_changes(then, state_to_dict(model.state)) == []
    model.set_ignore_field_curvature(False)
    now = state_to_dict(model.state)
    assert design_changes(then, now) == ["ignore_field_curvature"]
    before_the_choice = {k: v for k, v in then.items() if k != "ignore_field_curvature"}
    assert design_changes(before_the_choice, now) == []


def test_a_search_saved_before_the_choice_opens_judged_on_a_flat_plane():
    bench = state_to_dict(two_photon_cousa())
    del bench["ignore_field_curvature"]
    assert not ignores_field_curvature(state_from_dict(_judged_as_then(bench)))
    chosen = state_to_dict(two_photon_cousa())
    assert _judged_as_then(chosen) is chosen


def test_a_scan_lens_marked_as_the_back_aperture_is_no_objective():
    scale = sample_scale(parabolic_scan_engine_catalogue())
    assert "assumed objective" in scale.assumed and "tube lens" in scale.assumed
    assert not sample_scale(two_photon_cousa()).assumed


def expander_before_the_scanners(image_moved_mm: float) -> OpticalModel:
    """A beam expander, scan mirrors and a lens, looked at right behind the expander."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-A", "Thorlabs")
    model.insert_lens("AC254-100-A", model.state.elements[0].back_z + 140.0, "Thorlabs")
    model.add_scanner("GVS002")
    model.add_lens("AC254-100-A", "Thorlabs")
    model.state.fields[0].diameter_mm = 3.0
    model.autofocus()
    model.set_image_z(model.state.image_z + image_moved_mm)
    model.set_evaluation_plane(model.state.elements[1].back_z + 5.0)
    return model


@pytest.mark.parametrize("image_moved_mm", [0.0, 60.0])
def test_in_front_of_the_scan_mirrors_there_is_no_scan_to_bow(image_moved_mm):
    model = expander_before_the_scanners(image_moved_mm)
    for ignore in (None, False):
        model.set_ignore_field_curvature(ignore)
        sheet = model.compute_wavefront_vs_field(points=3).sheet
        assert sheet is None or not sheet.is_large


def test_an_objective_from_its_datasheet_needs_no_mark():
    model = OpticalModel(empty=True)
    model.add_scanner("GVS002")
    assert sample_scale(model.state).assumed
    append_element(model.state, model.make_objective(AplanaticObjective(15.0, 0.3, 1.0)))
    assert not sample_scale(model.state).assumed


@pytest.mark.parametrize("moved_mm", [6.0, -8.0])
def test_a_tube_lens_out_of_place_does_not_make_the_bow_large(moved_mm):
    """Its light is then nearly parallel, with an NA so small that the bow came to 2 mm."""
    model = OpticalModel(empty=True)
    model.state = two_photon_cousa()
    model.delete_element(6)
    model.delete_element(5)  # the objective: the bench ends with the tube lens
    model.move_to(4, model.state.elements[4].z + moved_mm)
    model.set_evaluation_plane(model.state.elements[3].back_z + 40.0)
    sheet = model.compute_wavefront_vs_field().sheet
    assert sheet.at_sample_um == pytest.approx(1.3, abs=0.1)
    assert not sheet.is_large


def test_an_objective_in_front_of_the_mirrors_is_not_the_one_at_the_sample():
    model = OpticalModel(empty=True)
    append_element(model.state, model.make_objective(AplanaticObjective(15.0, 0.3, 1.0)))
    model.add_scanner("GVS002")
    model.add_lens("AC254-100-A", "Thorlabs")
    assert "an assumed objective" in sample_scale(model.state).assumed
