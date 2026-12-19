"""The RMS wavefront of a cut pupil, with the edge of the light in its place (#261): a grid of
rays counted whole or not at all along a rim moved it by 0.6 to 1.6 % at 65 rays across on
US005899585 at 15.12 mm, and not steadily towards its converged value as the grid was refined."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.wavefront_map import compute_wavefront_map
from raycrafter.core.wavefront_results import compute_psf

FOCAL_LENGTH_MM = 50.0
CONVERGED_RAYS_ACROSS = 513
COARSE_RAYS_ACROSS = 17


def _defocused_through_an_opening(offset_mm: float = 0.0):
    """A 10 mm beam through a 3 mm opening 5 mm in front of an ideal 50 mm lens, the image plane
    2 mm behind the focus: a bowl of wavefront over the light that gets through (steepest at
    its rim). With an offset the opening is off the beam's middle, so the chief ray is blocked."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, 100.0)
    bench.set_field(0, diameter_mm=10.0, offset_mm=offset_mm)
    bench.add_aperture(95.0, diameter_mm=3.0)
    bench.set_image_z(152.0)
    state = bench.state()
    return state, state.selected_field


def _rms(state, light, samples_across: int, edge_rays: bool) -> float:
    (wave,) = trace_wavefronts(state, [light], samples_across, edge_rays=edge_rays)
    return wave.rms_waves


def test_a_coarse_grid_with_edge_rays_gives_the_converged_rms_of_a_cut_pupil():
    state, light = _defocused_through_an_opening()
    converged = _rms(state, light, CONVERGED_RAYS_ACROSS, edge_rays=False)

    with_edge = _rms(state, light, COARSE_RAYS_ACROSS, edge_rays=True)
    without = _rms(state, light, COARSE_RAYS_ACROSS, edge_rays=False)

    assert with_edge == pytest.approx(converged, rel=0.006)
    assert abs(without / converged - 1.0) > 0.015  # the staircase of the rim


def test_edge_rays_give_the_same_rms_with_the_chief_ray_blocked():
    # The opening off the beam's middle bows the same way, but the phases are then measured from
    # the blocked chief ray (``trace_wavefronts``, #235): the edge rays share it.
    centred = _rms(*_defocused_through_an_opening(0.0), COARSE_RAYS_ACROSS, edge_rays=True)
    off_centre = _rms(*_defocused_through_an_opening(2.5), COARSE_RAYS_ACROSS, edge_rays=True)

    assert off_centre == pytest.approx(centred, rel=1e-3)


def test_edge_rays_lie_on_the_edge_and_are_lit():
    state, light = _defocused_through_an_opening()

    (wave,) = trace_wavefronts(state, [light], COARSE_RAYS_ACROSS, edge_rays=True)

    assert wave.rim is not None
    assert wave.rim.phase_mm.size > 20
    # The opening is a circle of radius 1.5 mm in a 5 mm beam: 0.3 of the pupil radius.
    radius = np.hypot(wave.rim.pupil_x, wave.rim.pupil_y)
    assert np.all(radius < 0.3 * 1.001)
    assert np.all(radius > 0.3 * 0.9)
    assert wave.triangle_areas.sum() == pytest.approx(
        np.pi * 0.3**2 / ((2 * 0.3 / 16) ** 2), rel=0.03
    )


def test_edge_rays_are_not_traced_unless_asked_for_nor_where_nothing_is_cut():
    state, light = _defocused_through_an_opening()
    uncut = Bench(empty=True)
    uncut.add_paraxial_lens(FOCAL_LENGTH_MM, 100.0)
    uncut.set_image_z(152.0)
    uncut_state = uncut.state()

    (plain,) = trace_wavefronts(state, [light], COARSE_RAYS_ACROSS)
    (not_cut,) = trace_wavefronts(
        uncut_state, [uncut_state.selected_field], COARSE_RAYS_ACROSS, edge_rays=True
    )

    assert plain.rim is None
    assert not not_cut.some_rays_cut
    assert not_cut.rim is None
    weights = not_cut.nodes.weight
    np.testing.assert_array_equal(weights, not_cut.amplitude)  # the rays alone, as before


def test_a_collimated_comparison_follows_the_edge_rays():
    state, light = _defocused_through_an_opening()
    (coarse,) = trace_wavefronts(state, [light], COARSE_RAYS_ACROSS, edge_rays=True)
    (converged,) = trace_wavefronts(state, [light], CONVERGED_RAYS_ACROSS)

    against_plane = coarse.against_plane_wave()

    assert against_plane.rim is not None
    np.testing.assert_array_equal(against_plane.rim.phase_mm, coarse.rim.plane_phase_mm)
    assert against_plane.rms_waves == pytest.approx(
        converged.against_plane_wave().rms_waves, rel=0.006
    )


def test_the_map_window_and_the_reported_rms_are_the_converged_number_at_default_sampling():
    state, light = _defocused_through_an_opening()
    converged = _rms(state, light, CONVERGED_RAYS_ACROSS, edge_rays=False)

    wavefront_map = compute_wavefront_map(state)
    psf = compute_psf(state)

    assert wavefront_map.rms_without_tilt_waves == pytest.approx(converged, rel=0.003)
    assert psf.rms_wavefront_waves == pytest.approx(converged, rel=0.003)
    # The edge rays carry the bowl's rim values, which a grid of 65 stops short of.
    assert wavefront_map.peak_to_valley_waves >= np.nanmax(wavefront_map.opd_waves) - np.nanmin(
        wavefront_map.opd_waves
    )


def test_a_wavefront_that_jumps_from_ray_to_ray_is_left_to_the_grid():
    state, light = _defocused_through_an_opening()
    (wave,) = trace_wavefronts(state, [light], COARSE_RAYS_ACROSS)
    jumpy = replace(
        wave, phase_mm=wave.phase_mm * np.where(np.arange(wave.phase_mm.size) % 2, 50, 1)
    )

    assert wave.is_smooth_between_rays
    assert not jumpy.is_smooth_between_rays
