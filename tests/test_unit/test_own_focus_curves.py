"""The curves against angle, the map over a scan and the comparison page with field curvature and tilt
not counted (#646): every point at its own best focus."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.examples import two_photon_cousa
from raycrafter.core.focal_bow import LARGE_BOW_UM, focal_sheet
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import psf_text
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
    assert own.sheet is not None and flat.sheet is None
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


def test_the_comparison_gives_the_bow_where_it_is_not_counted():
    model = OpticalModel(empty=True)
    model.state = two_photon_cousa()
    model.set_ignore_field_curvature(True)
    sheet = model.compute_scan_map().sheet or model.compute_wavefront_vs_field().sheet
    assert design_metrics(model.state)[BOW] == pytest.approx(sheet.at_sample_um)
    model.set_ignore_field_curvature(False)
    assert BOW not in design_metrics(model.state)
