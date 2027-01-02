"""What reads the rays at a datasheet objective that faces the sample (#648): they are recorded at
its principal plane, or in a medium it is not made for at its front, while its back aperture is in
front of both. And the plane where a scan's beams move least, with other things on the bench."""

import copy

import numpy as np
import pytest

from raycrafter.core import apertures, examples, placement, windows
from raycrafter.core.analysis import trace_fast, trace_ray_bundles
from raycrafter.core.back_aperture import set_back_aperture
from raycrafter.core.field_sweep import compute_back_aperture, trace_to_surface
from raycrafter.core.footprint_diagram import FootprintSurface, vertex_z_mm
from raycrafter.core.glass_path import central_ray_path
from raycrafter.core.key_planes import (
    BACK_APERTURE_ANCHOR,
    SCANNER,
    Anchor,
    KeyPlane,
    least_walk_at_objective,
    least_walk_plane,
    takes,
)
from raycrafter.core.media import medium_index
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.placement import make_objective, make_paraxial_lens
from raycrafter.core.rim_diffraction import diffracting_rims
from raycrafter.core.scan_map import GRID_SIZES, compute_scan_map, compute_scan_map_both_ways
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.thin_lens_note import share_kept
from raycrafter.core.wavefront import trace_wavefronts

WAVELENGTH_NM = 920.0
LENS_Z_MM = 50.0
WATER = medium_index("Water", WAVELENGTH_NM)
MEDIA = ["Water", "air"]  # the one the objective is made for, and a wrong one


def one_objective(medium: str, diameter_mm: float, angle_deg: float = 0.0) -> OpticalState:
    """A 9 mm water objective of 2 mm working distance, the beam pivoting on its back aperture."""
    objective = AplanaticObjective(9.0, 0.8, WATER, working_distance_mm=2.0)
    lens = make_objective(objective, LENS_Z_MM, to_sample=True)
    lens.medium_after = medium
    return OpticalState(
        elements=[lens],
        fields=[BeamField(diameter_mm, angle_deg, wavelength_nm=WAVELENGTH_NM)],
        source_z=LENS_Z_MM - 9.0,
        image_z=LENS_Z_MM + objective.focus_behind_plane_mm(medium_index(medium, WAVELENGTH_NM)),
    )


def scan_bench() -> OpticalState:
    """Two galvos, a scan lens and a tube lens, with nothing behind."""
    state = examples.galvo_pair_scan_tube_catalogue()
    state.elements.pop()
    return state


def test_only_the_medium_outside_the_housing_absorbs():
    (piece,) = central_ray_path(one_objective("Water", 4.0)).media
    assert piece.length_mm == pytest.approx(2.0, abs=1e-6)


@pytest.mark.parametrize("medium", MEDIA)
def test_a_ray_stopped_in_front_is_not_drawn_to_the_objective(medium):
    state = one_objective(medium, 13.0)
    state.source_z = 10.0
    placement.insert_elements(state, [apertures.make_aperture(20.0, 6.0)])
    (paths,) = trace_fast(state).paths
    outside = np.abs(paths.y[1]) > 3.0
    assert outside.any() and not outside.all()
    assert np.nanmax(paths.z[:, outside]) == pytest.approx(20.0)
    (bundle,) = trace_ray_bundles(state, 3)
    reach = np.isfinite(bundle.z).sum(axis=1)
    assert set(reach[2:]) == {reach[-1]}


@pytest.mark.parametrize("medium", MEDIA)
def test_the_footprint_on_an_objective_is_on_its_back_aperture(medium):
    state = one_objective(medium, 8.0, angle_deg=2.0)
    set_back_aperture(state, 0)
    seen = compute_back_aperture(state, None, 2.0)
    assert seen.z_mm == pytest.approx(LENS_Z_MM - 9.0)
    assert seen.max_walk_mm == pytest.approx(0.0, abs=1e-9)
    assert np.ptp(seen.field_footprints[0].rim_y) == pytest.approx(8.0, rel=1e-3)
    assert vertex_z_mm(state, FootprintSurface("", 0, 0)) == pytest.approx(seen.z_mm)


def test_the_stated_walk_is_that_on_the_back_aperture_of_an_objective_put_there():
    state = scan_bench()
    (plane,) = least_walk_plane(state)
    objective = AplanaticObjective(12.0, 0.8, WATER, working_distance_mm=3.0)
    state.elements.append(make_objective(objective, plane.z_mm + 12.0, to_sample=True))
    state.image_z = state.elements[-1].z + 15.2
    footprints, _ = trace_to_surface(state, len(state.elements) - 1, state.fields)
    chiefs = np.array([each.chief_ray_point for each in footprints])
    walk_mm = np.hypot(*(chiefs - chiefs.mean(axis=0)).T).max()
    assert plane.owner == f"least beam walk, {walk_mm:.2f} mm"


@pytest.mark.parametrize("in_front_mm", [100.0, 60.0, 10.0])
def test_a_window_does_not_hide_the_least_walk(in_front_mm):
    state = scan_bench()
    (plane,) = least_walk_plane(state)
    state.elements.append(windows.make_window(50.0, 1.0, z=plane.z_mm - in_front_mm))
    (behind_window,) = least_walk_plane(state)
    assert 0.0 < behind_window.z_mm - plane.z_mm < 1.0  # glass sets it back by t (1 - 1/n)


def test_a_coverslip_is_not_taken_for_the_objective():
    state = scan_bench()
    (plane,) = least_walk_plane(state)
    objective = AplanaticObjective(12.0, 0.8, WATER, working_distance_mm=3.0)
    state.elements.append(make_objective(objective, plane.z_mm + 17.0, to_sample=True))
    state.elements.append(windows.make_window(25.0, 0.17, z=plane.z_mm + 30.5))
    (found,) = least_walk_at_objective(state)
    assert found.z_mm == pytest.approx(plane.z_mm, abs=1e-6)


def test_the_plane_offered_is_in_front_of_an_objective_of_real_lenses():
    state = examples.two_photon_cousa()
    (plane,) = least_walk_at_objective(state)
    cousa = next(each for each in state.elements if "Cousa" in each.name)
    assert plane.z_mm < cousa.back_z < state.image_z
    assert plane.z_mm == pytest.approx(567.5, abs=0.5)


def test_a_scanner_behind_the_last_lens_counts():
    """A relay's second mirror off its place: what is stated is the walk in an aperture there."""
    state = examples.relay_4f_galvos_catalogue()
    state.elements[3].z = 490.0
    (plane,) = least_walk_plane(state, (4,))
    probe = copy.deepcopy(state)
    probe.elements[4].z = max(plane.z_mm, 490.5)
    probe.elements[4].diameter_mm = None
    probe.image_z = probe.elements[4].z + 1.0
    footprints, _ = trace_to_surface(probe, 4, probe.fields)
    chiefs = np.array([each.chief_ray_point for each in footprints])
    walk_mm = np.hypot(*(chiefs - chiefs.mean(axis=0)).T).max()
    assert float(plane.owner.split()[3]) == pytest.approx(walk_mm, abs=0.1)
    # The mirror itself goes where the first one's scan stands still.
    (for_mirror,) = least_walk_plane(state, (3,))
    assert for_mirror.owner == "least beam walk, 0.00 mm"
    assert for_mirror.z_mm == pytest.approx(509.12, abs=0.05)


def test_blocked_scan_positions_are_counted_in_words():
    state = scan_bench()
    (plane,) = least_walk_plane(state)
    state.elements.append(windows.make_window(8.0, 1.0, z=plane.z_mm - 100.0))
    (cut,) = least_walk_plane(state)
    assert "of 9 positions blocked" in cut.owner


def test_a_back_aperture_goes_on_a_scanner():
    plane = KeyPlane(10.0, SCANNER, (0,), "fast")
    assert takes(plane, Anchor(-20.0, BACK_APERTURE_ANCHOR, takes_scanned_beams=True))


def test_no_rim_is_blamed_for_light_that_narrows_inside_the_objective():
    """The same light in front of the objective in either medium: the same lens rims matter."""
    found = []
    for medium in MEDIA:
        state = scan_bench()
        (plane,) = least_walk_plane(state)
        objective = AplanaticObjective(12.0, 0.8, WATER, working_distance_mm=3.0)
        lens = make_objective(objective, plane.z_mm + 12.0, to_sample=True)
        lens.medium_after = medium
        state.elements.append(lens)
        index = medium_index(medium, WAVELENGTH_NM)
        state.image_z = lens.z + objective.focus_behind_plane_mm(index)
        found.append(
            [[rim.element_index for rim in rims] for rims in diffracting_rims(state, state.fields)]
        )
    assert found[0] == found[1]


def test_the_share_a_thin_lens_keeps_goes_by_the_angle_in_the_medium():
    lens = make_paraxial_lens(12.0, 10.0)
    lens.medium_after = "Water"
    state = OpticalState(
        elements=[lens],
        fields=[BeamField(5.0, wavelength_nm=WAVELENGTH_NM)],
        image_z=10.0 + 12.0 * WATER,
    )
    (wave,) = trace_wavefronts(state, state.fields, 65)
    tangents = np.linspace(0.0, 2.5, 2001) / (12.0 * WATER)
    cubes = (1.0 + tangents**2) ** -1.5
    expected = np.sum(cubes * tangents) / np.sum(tangents)
    assert share_kept(wave) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("medium", MEDIA)
def test_the_working_distance_drawn_is_from_the_front(medium):
    state = one_objective(medium, 4.0)
    (length,) = (
        each for each in compute_annotations(state).lengths if each.kind == "working_distance"
    )
    assert length.end_z_mm - length.start_z_mm == pytest.approx(
        2.0 * medium_index(medium, WAVELENGTH_NM) / WATER, rel=1e-3
    )


def test_both_ways_of_the_reports_map_are_those_traced_by_themselves():
    """They share one trace; neither changes the waves for the other."""
    state = scan_bench()
    state.elements.append(make_paraxial_lens(200.0, 900.0))
    state.image_z = 1100.0
    shown, other = compute_scan_map_both_ways(state)
    assert other is not None
    turned = copy.copy(state)
    turned.ignore_field_curvature = not shown.at_own_foci
    alone = compute_scan_map(turned, GRID_SIZES[1], with_sources=True)
    for name in ("strehl", "rms_waves"):
        np.testing.assert_allclose(getattr(other, name), getattr(alone, name), rtol=1e-12)
    assert other.sources == alone.sources
