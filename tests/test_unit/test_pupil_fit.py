"""Spots, focus and collimation of a beam cut to a small part of itself (#129)."""

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import analysis

FOCAL_LENGTH_MM = 50.0
LENS_Z = 100.0


def _stopped_down(aperture_mm: float) -> Bench:
    """A 10 mm beam through an aperture 5 mm in front of an ideal 50 mm lens."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, LENS_Z)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_aperture(LENS_Z - 5.0, diameter_mm=aperture_mm)
    return bench


@pytest.mark.parametrize("aperture_mm", [3.0, 1.6, 1.0, 0.5])
def test_autofocus_finds_the_focus_of_a_stopped_down_beam(aperture_mm):
    assert _stopped_down(aperture_mm).autofocus() == pytest.approx(150.0, abs=0.01)


@pytest.mark.parametrize("aperture_mm", [3.0, 1.0, 0.5])
def test_divergence_is_that_of_the_light_that_gets_through(aperture_mm):
    # The RMS radius of an evenly lit disc is its radius / sqrt(2); each ray's angle is r / f.
    expected_urad = aperture_mm / 2.0 / np.sqrt(2.0) / FOCAL_LENGTH_MM * 1e6

    result = _stopped_down(aperture_mm).collimation()

    assert result.divergence_urad == pytest.approx(expected_urad, rel=0.006)


def test_spot_is_sampled_over_the_opening():
    bench = _stopped_down(1.0)
    bench.set_image_z(160.0)  # 10 mm behind the focus: a disc of 0.2 mm diameter

    (spot,) = analysis.trace_fast(bench.state()).spots

    assert spot.x.size >= analysis.MIN_SPOT_RAYS
    assert spot.pattern_rays_through == 1  # of the pattern over the whole beam
    assert spot.rms_radius == pytest.approx(0.1 / np.sqrt(2.0), rel=0.006)


def test_an_uncut_beam_keeps_its_pattern():
    bench = _stopped_down(20.0)

    (spot,) = analysis.trace_fast(bench.state()).spots

    assert spot.x.size == spot.pattern_rays_through == 127


def test_a_blocked_beam_stays_dark():
    bench = _stopped_down(1.0)
    bench.set_field(0, offset_mm=20.0)

    (spot,) = analysis.trace_fast(bench.state()).spots

    assert not spot.has_light


def test_an_opening_off_the_middle_of_the_beam_is_found():
    bench = _stopped_down(1.0)
    bench.set_field(0, offset_mm=3.0)  # the opening is now 3 mm from the beam's middle
    bench.set_image_z(160.0)

    (spot,) = analysis.trace_fast(bench.state()).spots

    assert spot.x.size >= analysis.MIN_SPOT_RAYS
    assert spot.rms_radius == pytest.approx(0.1 / np.sqrt(2.0), rel=0.006)
    assert bench.autofocus() == pytest.approx(150.0, abs=0.01)


def test_through_focus_and_focus_rays_see_the_focus():
    bench = _stopped_down(1.0)
    bench.autofocus()

    assert bench.through_focus().unavailable_reason == ""
    assert bench.focal_shift().unavailable_reason == ""


def _relay(aperture_mm: float) -> Bench:
    """Two ideal 100 mm lenses, 190 mm apart, behind an aperture in a 10 mm beam."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.add_paraxial_lens(100.0, 290.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_aperture(95.0, diameter_mm=aperture_mm)
    return bench


@pytest.mark.parametrize("aperture_mm", [10.0, 3.0, 1.0, 0.5])
def test_collimate_finds_the_confocal_gap_of_a_stopped_down_relay(aperture_mm):
    result = _relay(aperture_mm).optimise_gap(1, "collimate")

    assert result.gap_after_mm == pytest.approx(200.0, abs=0.01)


def test_focus_gap_of_a_stopped_down_beam():
    bench = _stopped_down(1.0)
    bench.set_image_z(170.0)  # the lens, 50 mm focal length, belongs at 120

    result = bench.optimise_gap(0, "focus")

    assert result.gap_after_mm == pytest.approx(25.0, abs=0.01)  # from the aperture at 95


@pytest.mark.parametrize(
    "aperture_mm, offset_mm", [(3.0, 0.0), (1.001, 0.0), (1.0, 3.0), (0.73, 1.234), (0.6, -2.1)]
)
def test_the_fitted_pattern_reaches_the_edge_of_the_opening(aperture_mm, offset_mm):
    bench = _stopped_down(aperture_mm)
    bench.set_field(0, offset_mm=offset_mm)
    bench.set_image_z(160.0)  # 10 mm behind the focus: the opening, a fifth of its size

    (spot,) = analysis.trace_fast(bench.state()).spots

    radius = np.hypot(spot.x, spot.y).max()
    assert radius == pytest.approx(aperture_mm / 10.0, rel=0.006)
    assert spot.x.size == 127  # no ray of the fitted pattern misses the opening


# A beam cut to a third of its area: 37 of the 127 drawn rays still get through, more than the
# 19 below which a spot was once fitted to the opening (#4: the edge lay between two rings, and
# the RMS spot and the radius of the light came out 8% too small).
MODERATE_CUT_APERTURE_MM = 5.48  # a 10 mm beam: (5.48 / 10)^2 = 30% of its area


def test_a_beam_cut_moderately_is_sampled_out_to_the_edge_of_the_light():
    bench = _stopped_down(MODERATE_CUT_APERTURE_MM)
    bench.set_image_z(160.0)  # 10 mm behind the focus: a disc of the opening's size / 5

    (spot,) = analysis.trace_fast(bench.state()).spots

    radius_mm = MODERATE_CUT_APERTURE_MM / 2.0 / 5.0
    assert spot.pattern_rays_through == 37
    assert np.hypot(spot.x, spot.y).max() == pytest.approx(radius_mm, rel=0.005)
    assert spot.rms_radius == pytest.approx(radius_mm / np.sqrt(2.0), rel=0.006)


def test_divergence_of_a_beam_cut_moderately_is_that_of_the_light_that_gets_through():
    expected_urad = MODERATE_CUT_APERTURE_MM / 2.0 / np.sqrt(2.0) / FOCAL_LENGTH_MM * 1e6

    result = _stopped_down(MODERATE_CUT_APERTURE_MM).collimation()

    assert result.divergence_urad == pytest.approx(expected_urad, rel=0.006)


def test_a_beam_with_only_its_rim_ring_cut_keeps_an_rms_spot_of_the_light_that_gets_through():
    bench = _stopped_down(9.5)  # stops only the outermost ring of the 6 drawn
    bench.set_image_z(160.0)

    (spot,) = analysis.trace_fast(bench.state()).spots

    assert spot.pattern_rays_through == 91
    assert spot.rms_radius == pytest.approx(9.5 / 2.0 / 5.0 / np.sqrt(2.0), rel=0.006)


def test_a_beam_cut_moderately_to_a_lens_shape_keeps_its_pattern():
    # The beam's disc and an aperture's, off to one side, leave a lens-shaped patch of light.
    # An ellipse fitted to it leaves out its corners, so the plain pattern is the better sample.
    bench = _stopped_down(8.0)
    bench.set_field(0, offset_mm=4.0)
    bench.set_image_z(160.0)

    (spot,) = analysis.trace_fast(bench.state()).spots

    assert analysis.MIN_SPOT_RAYS <= spot.pattern_rays_through < 127
    assert spot.x.size == spot.pattern_rays_through  # not fitted


def test_a_fit_replaces_the_pattern_only_where_it_is_of_a_round_opening():
    assert analysis.fit_is_better(1, 5)  # a heavy cut: the fit, if it has more rays
    assert not analysis.fit_is_better(5, 5)
    assert analysis.fit_is_better(37, 127)  # a round opening: every fitted ray gets through
    assert not analysis.fit_is_better(87, 109)  # a moderate cut, the fit sticks out of the light
