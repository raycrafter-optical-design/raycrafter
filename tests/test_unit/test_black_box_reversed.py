"""A black box turned round (#299): traced backwards through the inverse of its surrogate.

The Cousa objective reversed, with point sources one focal length in front of its sample side,
collects their light into a collimated beam: the use that asked for it.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter import Bench
from raycrafter.core import project_file, project_upgrades
from raycrafter.core.assemblies import flip_assembly, flip_lens
from raycrafter.core.black_box import BlackBoxInteraction
from raycrafter.core.black_box_inverse import solve_input_ray
from raycrafter.core.black_box_notes import black_box_warnings
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens, make_paraxial_lens
from raycrafter.core.plot_geometry import black_box_facing, black_box_side_text, lens_outline
from raycrafter.core.ray_launch import launch_rays, pupil_points, trace_rays
from raycrafter.core.state import BeamField, OpticalState, state_from_dict, state_to_dict
from raycrafter.lenscatalog import vendors, whitebox

COUSA = "Pacific Optica Cousa"
WAVELENGTH_UM = 0.92
RAYS = 400


@pytest.fixture(scope="module")
def surrogate():
    return whitebox.surrogate(COUSA)


def forward_rays(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random rays on the Cousa's input plane inside its stop and fitted beam: (x, y, l, m)
    and the cosine along the axis."""
    rng = np.random.default_rng(seed)
    position = rng.uniform(-1.0, 1.0, (count, 2)) * 6.9
    direction = rng.uniform(-1.0, 1.0, (count, 2)) * 0.06
    return np.column_stack([position, direction]), np.sqrt(1.0 - (direction**2).sum(1))


def real_rays(position: np.ndarray, direction: np.ndarray, cos_z: np.ndarray) -> RealRays:
    count = len(position)
    return RealRays(
        position[:, 0],
        position[:, 1],
        np.zeros(count),
        direction[:, 0],
        direction[:, 1],
        cos_z,
        np.ones(count),
        np.full(count, WAVELENGTH_UM),
    )


def at_leaving_plane(rays: RealRays, referred_length_mm: float) -> tuple[np.ndarray, ...]:
    """Where, and with what optical path, the rays a box handed on are on the plane they leave
    the surrogate on (Optiland goes on from a point referred back to the box's surface)."""
    cos_z = np.asarray(rays.N)
    x = np.asarray(rays.x) + referred_length_mm * np.asarray(rays.L) / cos_z
    y = np.asarray(rays.y) + referred_length_mm * np.asarray(rays.M) / cos_z
    return x, y, np.asarray(rays.opd) + referred_length_mm / cos_z


# ---------------------------------------------------------------- 1: the round trip


def test_rays_sent_forwards_and_back_return_to_where_they_began(surrogate):
    """Forward through the box, reversed, backwards through the turned-round box: the same
    rays, with the same optical path (positions 1e-5 mm, directions 1e-7)."""
    start, cos_z = forward_rays(RAYS, seed=1)
    forwards = BlackBoxInteraction(None, surrogate, 0.0)  # its surface on the input plane
    rays = real_rays(start[:, :2], start[:, 2:], cos_z)
    forwards.interact_real_rays(rays)
    assert np.all(np.asarray(rays.i) == 1.0)
    out_x, out_y, path = at_leaving_plane(rays, forwards.referred_length_mm)

    # What arrives at a turned-round box's output plane is the reverse of what left: the same
    # point, the transverse direction reversed, going on in the direction of the axis
    arriving = real_rays(
        np.column_stack([out_x, out_y]),
        -np.column_stack([rays.L, rays.M]),
        np.asarray(rays.N),
    )
    backwards = BlackBoxInteraction(None, surrogate, surrogate.output_plane_z_mm, reverse=True)
    backwards.interact_real_rays(arriving)
    assert np.all(np.asarray(arriving.i) == 1.0)
    back_x, back_y, back_path = at_leaving_plane(arriving, backwards.referred_length_mm)

    assert back_x == pytest.approx(start[:, 0], abs=1e-5)
    assert back_y == pytest.approx(start[:, 1], abs=1e-5)
    assert np.asarray(arriving.L) == pytest.approx(-start[:, 2], abs=1e-7)
    assert np.asarray(arriving.M) == pytest.approx(-start[:, 3], abs=1e-7)
    assert back_path == pytest.approx(path, abs=1e-5)  # the same optical path (mm)


def test_the_inverse_finds_the_rays_to_the_precision_of_the_polynomials(surrogate):
    transfer = surrogate.at(WAVELENGTH_UM).transfer
    start, _ = forward_rays(2000, seed=3)
    image, path = transfer(start)
    found, found_path, solved = solve_input_ray(transfer, image)
    assert solved.all()
    assert np.abs(found - start).max() < 1e-8
    assert np.abs(found_path - path).max() < 1e-8


def test_the_round_trip_holds_at_a_wavelength_between_the_files(surrogate):
    wavelength_um = 1.0234  # interpolated, as a beam at any wavelength of the range is
    transfer = surrogate.at(wavelength_um).transfer
    start, _ = forward_rays(500, seed=4)
    found, _, solved = solve_input_ray(transfer, transfer(start)[0])
    assert solved.all()
    assert np.abs(found - start).max() < 1e-8


# ---------------------------------------------------------------- 2: collecting from points


def collection_bench(height_mm: float, wavelength_nm: float = 920.0) -> Bench:
    """The Cousa reversed, a point source on the axis and one ``height_mm`` off it at its sample
    side's focal plane, and a paraxial lens (100 mm) after it focusing onto the image plane."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=wavelength_nm)
    bench.add_lens(COUSA)
    assert bench.flip_lens(0).flipped
    bench.set_finite_object()  # puts the source plane on the objective's focal plane
    bench.add_field(height_y_mm=height_mm)
    box = bench.elements[0]
    bench.add_paraxial_lens(100.0, front_z_mm=box.back_z_mm + 60.0)
    bench.set_image_z(box.back_z_mm + 160.0)
    return bench


def leaving_box(bench: Bench, field_index: int) -> dict[str, np.ndarray]:
    """The rays of a field on the surface behind the box: where, which way, how much light,
    and the optical path from the source."""
    state = bench.state()
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    trace_rays(optic, launch_rays(state, state.fields[field_index], optic, pupil_x, pupil_y))
    surfaces = optic.surfaces
    behind = state.surface_range(0)[1]  # the box's last surface: its other end
    return {
        name: np.asarray(getattr(surfaces, name)[behind], dtype=float)
        for name in ("x", "y", "L", "M", "N", "intensity", "opd")
    }


def wavefront_rms_waves(rays: dict[str, np.ndarray], wavelength_nm: float) -> float:
    """The RMS (waves) of the optical path over the rays on a flat plane, about the best plane:
    zero for a collimated beam."""
    alive = rays["intensity"] > 0
    plane = np.column_stack([np.ones(alive.sum()), rays["x"][alive], rays["y"][alive]])
    path_mm = rays["opd"][alive]
    fit = np.linalg.lstsq(plane, path_mm, rcond=None)[0]
    return float((path_mm - plane @ fit).std() / (wavelength_nm * 1e-6))


def test_point_sources_at_the_focus_of_the_reversed_cousa_make_collimated_beams(surrogate):
    focal_length_mm = surrogate.paraxial(WAVELENGTH_UM)["effective_focal_length_mm"]
    bench = collection_bench(height_mm=1.5)
    for field_index, height_mm in enumerate((0.0, 1.5)):
        rays = leaving_box(bench, field_index)
        assert np.isfinite(rays["x"]).all() and np.isfinite(rays["N"]).all()
        assert (rays["intensity"] > 0).all()  # a cone of NA 0.1 is all inside the objective's
        assert wavefront_rms_waves(rays, 920.0) < 0.02  # a collimated beam: under 1/50 wave
        # one direction for all: the cone's rays leave parallel
        angles_deg = np.degrees(np.arctan2(rays["M"], rays["N"]))
        assert np.ptp(angles_deg) < 0.02
        # towards the lens's axis for a point above it (the image is inverted), at about
        # atan(h / f): within the objective's own distortion (0.5 % at 4.3 degrees)
        expected_deg = -math.degrees(math.atan(height_mm / focal_length_mm))
        assert angles_deg.mean() == pytest.approx(expected_deg, abs=0.01 + 0.01 * abs(expected_deg))


@pytest.mark.parametrize("wavelength_nm", [450.0, 510.0, 650.0, 790.0, 920.0])
def test_the_reversed_cousa_collimates_points_at_0_and_2_mm_at_each_wavelength_with_no_gap(
    wavelength_nm,
):
    """Rob's setup of #299 (points at 0 and 2 mm, NA 0.1), across 405 to 1300 nm. 790 nm was in
    the gap between the visible and infrared bands, which are now one range: every ray passes
    and each beam is collimated (the source plane is on the focus at that wavelength)."""
    bench = collection_bench(height_mm=2.0, wavelength_nm=wavelength_nm)
    for field_index in (0, 1):
        bench.set_field(field_index, wavelength_nm=wavelength_nm, numerical_aperture=0.1)
    assert bench.summary().warnings == []
    for field_index, height_mm in enumerate((0.0, 2.0)):
        rays = leaving_box(bench, field_index)
        assert np.isfinite(rays["x"]).all() and (rays["intensity"] > 0).all()
        assert wavefront_rms_waves(rays, wavelength_nm) < 0.05  # 0.029 at 450 nm, 0.001 at 790
        angles_deg = np.degrees(np.arctan2(rays["M"], rays["N"]))
        assert np.ptp(angles_deg) < 0.02
        expected_deg = -math.degrees(math.atan(height_mm / 20.0))  # f is 20.0 to 20.9 mm
        assert angles_deg.mean() == pytest.approx(expected_deg, abs=0.01 + 0.02 * abs(expected_deg))


def test_the_beams_leaving_the_reversed_cousa_are_focused_by_a_lens_after_it():
    bench = collection_bench(height_mm=1.5)
    spots = bench.spots()
    assert [round(spot.rms_radius * 1000.0, 1) for spot in spots] == pytest.approx(
        [0.4, 1.8], abs=0.3
    )
    # the point 1.5 mm above the axis is focused 100 mm * tan(4.31 degrees) below it
    assert spots[1].centroid_y == pytest.approx(-7.535, abs=0.02)
    assert abs(spots[0].centroid_y) < 1e-6
    assert max(spot.rms_radius for spot in spots) < 0.003  # mm


def test_the_beam_a_point_makes_through_the_reversed_cousa_focuses_back_on_it_the_right_way_round():
    """Reciprocity on a whole bench: the beam that left the reversed box, sent back the way it
    came (the other way round, so up for down) into the Cousa facing forwards, is focused on
    the point it came from."""
    rays = leaving_box(collection_bench(height_mm=1.5), 1)
    angle_deg = -np.degrees(np.arctan2(rays["M"], rays["N"])).mean()
    forward = Bench(empty=True)
    forward.set_field(0, wavelength_nm=920.0, diameter_mm=10.0, angle_deg=angle_deg)
    forward.add_lens(COUSA)
    forward.autofocus()
    (spot,) = forward.spots()[:1]
    assert spot.centroid_y == pytest.approx(1.5, abs=2e-3)
    assert spot.rms_radius < 0.002  # mm


# ---------------------------------------------------------------- 3: rays that cannot get through


def test_rays_beyond_the_objectives_acceptance_are_stopped_not_nan(surrogate):
    """A source's cone wider than the objective takes in: the outer rays are stopped (intensity
    0) and carried on, finite; the inner ones pass."""
    bench = collection_bench(height_mm=0.0)
    bench.set_field(0, numerical_aperture=0.9)  # the objective takes in about 0.5
    rays = leaving_box(bench, 0)
    assert np.isfinite(rays["x"]).all() and np.isfinite(rays["y"]).all()
    assert np.isfinite(rays["N"]).all() and np.isfinite(rays["opd"]).all()
    passed = rays["intensity"] > 0
    assert 0 < passed.sum() < len(passed)
    assert np.hypot(rays["x"], rays["y"])[passed].max() < 10.0 + 1e-6  # inside the input stop


def test_a_ray_outside_the_fit_is_stopped_whatever_its_direction(surrogate):
    arriving = real_rays(
        np.array([[0.0, 0.0], [30.0, 0.0], [0.0, 3.0], [200.0, 200.0]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.9], [0.3, -0.3]]),
        np.sqrt(1.0 - np.array([0.0, 0.0, 0.81, 0.18])),
    )
    box = BlackBoxInteraction(None, surrogate, surrogate.output_plane_z_mm, reverse=True)
    box.interact_real_rays(arriving)
    intensity = np.asarray(arriving.i)
    assert intensity[0] == 1.0  # the axis ray gets through
    assert (intensity[1:] == 0.0).all()
    for name in ("x", "y", "L", "M", "N", "opd"):
        assert np.isfinite(np.asarray(getattr(arriving, name))).all(), name


def test_a_ray_the_box_blocks_is_stopped_by_the_inverse_too(surrogate):
    """A ray that the forward box blocks (inside the domain, outside the stop) is blocked when
    reversed: the image of it, sent back, finds the ray and the clipping marks it."""
    transfer = surrogate.at(WAVELENGTH_UM).transfer
    start = np.array([[10.5, 0.0, 0.0, 0.0], [9.5, 0.0, 0.0, 0.0]])  # the stop is at 10 mm
    image, _ = transfer(start)
    arriving = real_rays(image[:, :2], -image[:, 2:], np.sqrt(1.0 - (image[:, 2:] ** 2).sum(1)))
    box = BlackBoxInteraction(None, surrogate, surrogate.output_plane_z_mm, reverse=True)
    box.interact_real_rays(arriving)
    assert list(np.asarray(arriving.i)) == [0.0, 1.0]


@pytest.mark.parametrize("wavelength_um", [0.405, 0.555, 0.92, 1.3])
def test_every_ray_the_box_sends_out_is_let_back_through(surrogate, wavelength_um):
    """Review of 0.0.11: brute force. Random rays across the domain that the box lets through
    forwards, their images sent back, are found again and passed, whichever start the
    inverse takes; at most a few in 10^4, exactly on the edge of the clipping, are lost
    (the start is on the blocked side by 1e-4 of the domain: far below the clipping fit's
    own 1e-3 of decisions wrong)."""
    entry = surrogate.at(wavelength_um)
    rng = np.random.default_rng(11)
    count = 40000
    radius = surrogate.domain.radius_mm * np.sqrt(rng.uniform(0.0, 1.0, count))
    sine = surrogate.domain.sine * np.sqrt(rng.uniform(0.0, 1.0, count))
    turn, tilt = rng.uniform(0.0, 2.0 * np.pi, (2, count))
    rays = np.column_stack(
        [radius * np.cos(turn), radius * np.sin(turn), sine * np.cos(tilt), sine * np.sin(tilt)]
    )
    rays = rays[~entry.clipping.blocked(rays) & (radius <= surrogate.input_stop_radius_mm)]
    image, _ = entry.transfer(rays)
    solved, _, found = solve_input_ray(entry.transfer, image, entry.clipping)
    passed = found.copy()
    passed[found] = ~entry.clipping.blocked(solved[found])
    assert passed.mean() > 1.0 - 1e-4
    assert np.abs(solved[passed] - rays[passed]).max() < 1e-9


def test_a_point_beyond_the_fitted_field_is_said_to_be_outside_the_fit_not_vignetted():
    """Review of 0.0.11: the Cousa was fitted to 7 degrees (about 2.4 mm at its focus). Light
    from a point 3 mm off the axis is stopped by the reversed box, as the surrogate has no ray
    for it, but that is not the lens's doing, and the bench says so, as it does forwards; the
    points inside the fitted field are not named."""
    bench = collection_bench(height_mm=1.5)
    bench.add_field(height_y_mm=3.0)
    warnings = black_box_warnings(bench.state())
    assert len(warnings) == 1 and warnings[0].startswith("Field 2: 100 %")  # the third
    assert "fitted to" in warnings[0]
    rays = leaving_box(bench, 2)
    assert np.isfinite(rays["x"]).all() and (rays["intensity"] == 0).all()  # stopped, finite
    # A cone far wider than the objective takes in, from points inside the field: the light
    # beyond its acceptance is truly stopped, and none of it is put down to the fit
    bench = collection_bench(height_mm=2.0)
    for index in (0, 1):
        bench.set_field(index, numerical_aperture=0.9)
    assert black_box_warnings(bench.state()) == []


def test_a_ray_going_backwards_is_still_refused(surrogate):
    arriving = real_rays(np.zeros((1, 2)), np.zeros((1, 2)), np.array([-1.0]))
    box = BlackBoxInteraction(None, surrogate, surrogate.output_plane_z_mm, reverse=True)
    with pytest.raises(ValueError, match="front to back"):
        box.interact_real_rays(arriving)


# ---------------------------------------------------------------- every packaged box


ALL_BOXES = sorted(whitebox.load_lenses())  # a box added to the catalogue is covered at once


@pytest.mark.parametrize("part_number", ALL_BOXES)
def test_every_packaged_box_can_be_turned_round_and_traced_backwards(part_number):
    """Rob: the flip is offered for every black box. Each is flipped through the Bench, traces
    a point source's cone to finite rays, and its round trip through the box is exact."""
    box_surrogate = whitebox.surrogate(part_number)
    wavelength_um = box_surrogate.wavelengths[len(box_surrogate.wavelengths) // 2].um
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=wavelength_um * 1000.0)
    bench.add_lens(part_number)
    assert bench.flip_lens(0).flipped
    bench.set_finite_object()
    state = bench.state()
    assert state.elements[0].flipped
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 3)
    trace_rays(optic, launch_rays(state, state.fields[0], optic, pupil_x, pupil_y))
    behind = state.surface_range(0)[1]
    for name in ("x", "y", "L", "M", "N", "opd"):
        assert np.isfinite(np.asarray(getattr(optic.surfaces, name)[behind], float)).all(), name
    assert (np.asarray(optic.surfaces.intensity[behind], dtype=float) > 0).any()
    assert not bench.flip_lens(0).flipped  # and back

    # the round trip, on rays half the fitted beam's size
    transfer = box_surrogate.at(wavelength_um).transfer
    domain = box_surrogate.domain
    rng = np.random.default_rng(5)
    start = np.column_stack(
        [
            rng.uniform(-0.5, 0.5, (200, 2)) * domain.radius_mm,
            rng.uniform(-0.5, 0.5, (200, 2)) * domain.sine,
        ]
    )
    found, _, solved = solve_input_ray(transfer, transfer(start)[0])
    assert solved.all()
    assert found == pytest.approx(start, abs=1e-6)


# ---------------------------------------------------------------- the box on the bench


def test_a_box_can_be_turned_round_alone_and_in_an_assembly_and_back():
    bench = collection_bench(height_mm=0.0)
    state = bench.state()
    assert state.elements[0].flipped
    flip_lens(state, 0)
    assert not state.elements[0].flipped
    state.elements[0].assembly_id = 0
    state.assembly_names[0] = "Objective"
    flip_assembly(state, 0)
    assert state.elements[0].flipped


def test_the_paraxial_matrix_of_the_turned_round_box_is_that_of_its_real_rays(surrogate):
    """Small rays through a turned-round box go as its matrix says (on its surface's plane, the
    slope being that of the ray as it travels), which is the inverse's with the signs of
    ``[[d, b], [c, a]]``: the same power, the focal length of the box the right way round."""
    forwards = BlackBoxInteraction(None, surrogate, 0.0)
    backwards = BlackBoxInteraction(None, surrogate, surrogate.output_plane_z_mm, reverse=True)
    (a, b), (c, d) = surrogate.at(WAVELENGTH_UM).transfer.paraxial_matrix()
    assert a * d - b * c == pytest.approx(1.0, abs=1e-6)
    assert forwards.paraxial_matrix(WAVELENGTH_UM)[1, 0] == pytest.approx(c)
    matrix = backwards.paraxial_matrix(WAVELENGTH_UM)
    assert matrix[1, 0] == pytest.approx(c)
    assert np.linalg.det(matrix) == pytest.approx(1.0, abs=1e-6)
    assert -1.0 / matrix[1, 0] == pytest.approx(20.0097, abs=1e-3)

    height_mm, slope = 1e-3, 1e-4  # in y, small
    for height, slope_in in ((height_mm, 0.0), (0.0, slope)):
        norm = math.hypot(1.0, slope_in)
        ray = real_rays(
            np.array([[0.0, height]]),
            np.array([[0.0, slope_in / norm]]),
            np.array([1.0 / norm]),
        )
        backwards.interact_real_rays(ray)
        height_out, slope_out = matrix @ np.array([height, slope_in])
        assert float(ray.y[0]) == pytest.approx(height_out, abs=1e-6)
        assert float(ray.M[0] / ray.N[0]) == pytest.approx(slope_out, abs=1e-7)


def test_the_reversed_cousa_has_the_vendors_focal_length_and_collects_from_its_focus():
    bench = collection_bench(height_mm=0.0)
    state = bench.state()
    assert float(build_optic(replace(state, elements=state.elements[:1])).paraxial.f2()) == (
        pytest.approx(20.0097, abs=1e-3)
    )
    # the sample side's focal point is where the source plane was put: 20.38 mm in front
    assert state.source_z == pytest.approx(bench.elements[0].front_z_mm - 20.3836, abs=2e-3)


def test_a_turned_round_box_narrows_towards_the_front_and_says_which_side_faces_the_light():
    """Rob (#299): which way round a box is must be obvious at a glance and stated in words."""
    box = make_lens(vendors.load_catalog()[COUSA], 100.0)
    ((z, y),) = lens_outline(box).bodies
    assert y[z == z.max()].max() < y[z == z.min()].max()  # forwards: narrow at the back
    assert black_box_facing(box) == "back aperture side faces the light"
    assert black_box_side_text(box) == "back aperture side faces the light"
    box.flipped = True
    ((z, y),) = lens_outline(box).bodies
    assert y[z == z.min()].max() < y[z == z.max()].max()  # turned round: narrow at the front
    assert black_box_facing(box) == "sample side faces the light"
    assert black_box_side_text(box) == "reversed: sample side faces the light"
    scan = make_lens(vendors.load_catalog()["Thorlabs LSM54-850"], 0.0)
    assert black_box_facing(scan) == "scan mirror side faces the light"
    scan.flipped = True
    assert black_box_side_text(scan) == "reversed: focus side faces the light"
    assert black_box_facing(make_paraxial_lens(50.0)) is None


@pytest.mark.parametrize("part_number", ALL_BOXES)
def test_the_api_says_which_way_round_every_box_is(part_number):
    bench = Bench(empty=True)
    surrogate = whitebox.surrogate(part_number)
    bench.set_field(0, wavelength_nm=1000.0 * surrogate.wavelengths[0].um)
    info = bench.add_lens(part_number)
    assert (info.reversed, info.flipped) == (False, False)
    assert info.facing.endswith("side faces the light")
    turned = bench.flip_lens(0)
    assert (turned.reversed, turned.flipped) == (True, True)
    assert turned.facing != info.facing
    assert bench.flip_lens(0).reversed is False
    glass = bench.add_lens("AC254-050-A")  # a lens turned round is not "reversed"
    assert (glass.reversed, glass.facing) == (False, None)
    assert bench.flip_lens(glass.index).reversed is False


def test_the_body_and_the_stop_of_a_turned_round_box_are_drawn_the_other_way_round():
    box = make_lens(vendors.load_catalog()[COUSA], 100.0)
    straight = lens_outline(box)
    box.flipped = True
    turned = lens_outline(box)
    assert len(straight.bodies) == len(turned.bodies) == 1
    straight_stop_z = {round(float(z[0]), 6) for z, _ in straight.lines if z[0] == z[1]}
    turned_stop_z = {round(float(z[0]), 6) for z, _ in turned.lines if z[0] == z[1]}
    # the stop is on the input plane: 1 mm behind the front, or 1 mm in front of the far end
    assert 101.0 in straight_stop_z
    assert round(box.z + box.thickness - 1.0, 6) in turned_stop_z
    assert 101.0 not in turned_stop_z


# ---------------------------------------------------------------- 4: the project file


def test_a_turned_round_box_is_saved_and_read_back(tmp_path):
    state = collection_bench(height_mm=1.5).state()
    path = tmp_path / "reversed.raycrafter"
    project_file.save_project(state, path)
    loaded = project_file.load_project(path)
    assert loaded.elements[0].flipped
    assert loaded.elements[0] == state.elements[0]
    assert state_from_dict(state_to_dict(state)).elements[0].flipped
    straight = state.elements[0]
    straight.flipped = False
    path = tmp_path / "straight.raycrafter"
    project_file.save_project(state, path)
    assert not project_file.load_project(path).elements[0].flipped


def test_a_file_saved_before_boxes_could_be_turned_round_opens_with_it_facing_forwards(tmp_path):
    state = OpticalState(
        elements=[make_lens(vendors.load_catalog()[COUSA], 100.0)],
        fields=[BeamField(wavelength_nm=920.0)],
    )
    data = project_file.project_to_dict(state)
    assert data["format_version"] == project_file.FORMAT_VERSION >= 30
    del data["elements"][0]["flipped"]
    data["format_version"] = 29
    assert project_upgrades.UPGRADES[29] is not None
    loaded = project_file.project_from_dict(data)
    assert loaded.elements[0].is_black_box and not loaded.elements[0].flipped


def test_a_turned_round_box_cannot_go_to_zmx_but_says_why(tmp_path):
    state = collection_bench(height_mm=0.0).state()
    from raycrafter.core import zmx_export

    with pytest.raises(ValueError, match="cannot be written to a ZMX file"):
        zmx_export.save_zmx(state, str(tmp_path / "never.zmx"))
