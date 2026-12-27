"""Build errors applied to a design for tolerancing (#252, ``raycrafter.core.perturbation``).

Each kind of error is checked against an exact result: a decentred ideal lens moves its image
by the decentre, a tilted plate shifts a beam sideways by Snell's law, a wedged plate turns it
by the prism's deviation, and a scaled singlet has its focal length scaled. The source's
placing (#254): a tilted beam is imaged f tan(tilt) off, a decentred object point by the
magnification, and a scanner off the axis moves every ray across.
"""

import copy
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.evaluation_plane import cut_off, evaluated_state, set_evaluation_plane
from raycrafter.core.field_launch import local_z
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.overlays import exit_pupil_distance_mm
from raycrafter.core.perturbation import (
    SOURCE_INDEX,
    ElementErrors,
    PerturbedEvaluatedState,
    PerturbedState,
    errors_from_plain,
    moved_light,
    perturbed,
)
from raycrafter.core.ray_launch import (
    launch_rays,
)
from raycrafter.core.state import ObjectPoint, PlacedLens
from raycrafter.core.wavefront import trace_wavefronts

PLATE_INDEX = 1.5  # a model glass, so the index is known
PLATE_THICKNESS_MM = 10.0


def chief_point_mm(state) -> np.ndarray:
    """Where the selected field's chief ray meets the image plane."""
    (wave,) = trace_wavefronts(state, [state.selected_field], 33)
    return np.array(wave.chief_point_mm)


def plate_bench() -> Bench:
    """A flat plate of index 1.5 in a collimated beam, the image plane 100 mm behind it."""
    bench = Bench(empty=True)
    bench.add_window(
        front_z_mm=100.0,
        thickness_mm=PLATE_THICKNESS_MM,
        refractive_index=PLATE_INDEX,
        abbe_number=60.0,
    )
    bench.set_field(
        0, diameter_mm=2.0, wavelength_nm=587.5618
    )  # the d line, where the index is 1.5
    bench.set_image_z(210.0)
    return bench


def test_no_errors_give_the_design_itself():
    state = Bench().state()
    for errors in ({}, {0: ElementErrors()}):
        copy = perturbed(state, errors)
        assert not isinstance(copy, PerturbedState) and copy == state
    (design,) = trace_wavefronts(state, [state.selected_field], 33)
    (build,) = trace_wavefronts(perturbed(state, {}), [state.selected_field], 33)
    np.testing.assert_array_equal(design.phase_mm, build.phase_mm)


def test_a_decentred_ideal_lens_moves_the_image_by_the_decentre():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=633.0)
    bench.autofocus()
    state = bench.state()
    for decentre_x_mm, decentre_y_mm in ((0.1, 0.0), (0.0, -0.25), (0.03, 0.04)):
        build = perturbed(state, {0: ElementErrors(decentre_x_mm, decentre_y_mm)})
        np.testing.assert_allclose(chief_point_mm(build), [decentre_x_mm, decentre_y_mm], atol=1e-9)
        (wave,) = trace_wavefronts(build, [state.selected_field], 33)
        assert wave.rms_waves < 1e-6  # still a perfect image (ideal-lens path, off its axis)


def test_a_decentred_singlet_moves_the_image_by_the_decentre():
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A")  # f = 100 mm
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=633.0)
    bench.autofocus()
    state = bench.state()
    build = perturbed(state, {0: ElementErrors(decentre_y_mm=0.1)})
    (wave,) = trace_wavefronts(build, [state.selected_field], 33)
    centre_mm = np.array(wave.chief_point_mm) + np.array(wave.psf_centre_mm())
    # The image of an infinite object is on the lens's axis, wherever the lens is.
    np.testing.assert_allclose(centre_mm, [0.0, 0.1], atol=0.5e-3)


def test_a_tilted_plate_shifts_the_beam_as_snells_law_says():
    state = plate_bench().state()
    tilt_deg = 2.0
    for errors, axis in (
        (ElementErrors(tilt_x_deg=tilt_deg), 1),
        (ElementErrors(tilt_y_deg=tilt_deg), 0),
    ):
        shift_mm = chief_point_mm(perturbed(state, {0: errors}))
        angle = math.radians(tilt_deg)
        expected_mm = (
            PLATE_THICKNESS_MM
            * math.sin(angle)
            * (1.0 - math.cos(angle) / math.sqrt(PLATE_INDEX**2 - math.sin(angle) ** 2))
        )
        # The model glass's index at the d line is 1.5 to a few parts in 10^6.
        assert abs(shift_mm[axis]) == pytest.approx(expected_mm, rel=1e-5)
        assert shift_mm[1 - axis] == pytest.approx(0.0, abs=1e-12)


def test_a_wedged_plate_turns_the_beam_by_the_prism_deviation():
    state = plate_bench().state()
    wedge_deg = 0.5
    shift_mm = chief_point_mm(perturbed(state, {0: ElementErrors(wedge_x_deg=wedge_deg)}))
    wedge = math.radians(wedge_deg)
    deviation = math.asin(PLATE_INDEX * math.sin(wedge)) - wedge
    # The ray leaves the back of the plate (z = 110 mm, on the axis) and goes 100 mm on.
    assert abs(shift_mm[1]) == pytest.approx(100.0 * math.tan(deviation), rel=1e-4)


def test_a_rigid_tilt_turns_the_lens_about_its_centre():
    """A plate turned about its own centre leaves a ray through that centre where it was."""
    state = plate_bench().state()
    build = perturbed(state, {0: ElementErrors(tilt_x_deg=1.0)})
    optic = build_optic(build)
    front, back = optic.surfaces.surfaces[1].geometry.cs, optic.surfaces.surfaces[2].geometry.cs
    # The two vertices move opposite ways across the axis, by half the thickness times sin.
    half_mm = 0.5 * PLATE_THICKNESS_MM * math.sin(math.radians(1.0))
    assert float(front.y) == pytest.approx(half_mm) and float(back.y) == pytest.approx(-half_mm)


def test_a_focal_length_error_scales_the_focal_length():
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A")
    bench.flip_lens(0)
    state = bench.state()
    design_mm = float(build_optic(state).paraxial.f2())
    build = perturbed(state, {0: ElementErrors(focal_length_percent=1.0)})
    assert float(build_optic(build).paraxial.f2()) == pytest.approx(1.01 * design_mm, rel=2e-4)
    # The flipped lens comes back unflipped, in the order the light meets its surfaces.
    lens = build.elements[0]
    assert isinstance(lens, PlacedLens) and not lens.flipped


def test_thickness_and_gap_errors_move_what_is_behind():
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A")
    bench.add_lens("AC254-050-A", front_z_mm=150.0)
    state = bench.state()
    build = perturbed(
        state, {0: ElementErrors(centre_thickness_mm=0.2, gap_mm=0.05), 1: ElementErrors(gap_mm=1)}
    )
    assert build.elements[0].z == state.elements[0].z
    assert build.elements[0].thickness == pytest.approx(state.elements[0].thickness + 0.2)
    assert build.elements[1].z == pytest.approx(state.elements[1].z + 0.25)
    assert build.image_z == pytest.approx(state.image_z + 1.25)
    with pytest.raises(ValueError, match="no glass"):
        perturbed(state, {0: ElementErrors(centre_thickness_mm=-100.0)})


def test_the_exit_pupil_of_a_misaligned_build_is_the_designs():
    """The pupil is found from the difference of two rays, so a decentre that bends the axis
    does not move it (a single near-axis ray put it 1 mm from the image)."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A")
    bench.add_lens("AC254-050-A", front_z_mm=150.0)
    bench.autofocus()
    state = bench.state()
    design_mm = exit_pupil_distance_mm(state)
    build = perturbed(state, {0: ElementErrors(decentre_x_mm=0.05, tilt_y_deg=0.05)})
    assert exit_pupil_distance_mm(build) == pytest.approx(design_mm, rel=1e-3)


# ------------------------------------------------------------- the source's placing (#254)


def ideal_lens_bench(focal_length_mm: float = 100.0) -> Bench:
    """An ideal lens with a collimated beam, the image plane at its focus."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(focal_length_mm, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=587.5618)
    bench.set_image_z(100.0 + focal_length_mm)
    return bench


def test_a_tilted_source_moves_the_image_by_f_tan_tilt():
    state = ideal_lens_bench(100.0).state()
    turned = moved_light(state.fields[0], ElementErrors(tilt_x_deg=0.5, tilt_y_deg=-0.25))
    (wave,) = trace_wavefronts(state, [turned], 33)
    # A positive tilt about x sends the beam down (the right-hand rule), about y to +x.
    # Turned about x first, so the tilt about y lengthens the way to the image a little.
    expected = 100.0 * np.tan(np.radians([-0.25, -0.5])) / [1.0, np.cos(np.radians(0.25))]
    np.testing.assert_allclose(wave.chief_point_mm, expected, atol=1e-6)


def turned_by_hand(point, tilt_x_deg: float, tilt_y_deg: float) -> np.ndarray:
    """A point (or direction) turned about x, then about y, by the right-hand rule."""
    x, y, z = point
    about_x, about_y = np.radians(tilt_x_deg), np.radians(tilt_y_deg)
    y, z = y * np.cos(about_x) - z * np.sin(about_x), y * np.sin(about_x) + z * np.cos(about_x)
    x, z = x * np.cos(about_y) + z * np.sin(about_y), z * np.cos(about_y) - x * np.sin(about_y)
    return np.array([x, y, z])


@pytest.mark.parametrize("vergence_dioptres", [0.0, -5.0])
def test_a_tilted_source_turns_every_beam_as_one_body(vergence_dioptres):
    """The rays launched are those of the untilted beam, turned in space about the point where the
    axis crosses the source plane, then moved by the decentre (#257). Adding the tilt to the two
    angles puts the direction of this beam out by 1e-3."""
    bench = ideal_lens_bench()
    bench.lock_source_gap(False)
    bench.set_source_gap(30.0)
    state = bench.state()
    optic = build_optic(state)
    beam = replace(
        state.fields[0],
        angle_x_deg=12.0,
        angle_deg=-15.0,
        offset_x_mm=3.0,
        offset_mm=-2.0,
        vergence_dioptres=vergence_dioptres,
    )
    tilts = (0.6, -0.9)
    moved = moved_light(beam, ElementErrors(0.2, -0.1, *tilts))
    middle_and_edge = np.array([0.0, 1.0]), np.zeros(2)
    rays = launch_rays(state, moved, optic, *middle_and_edge)
    way = np.array([rays.L, rays.M, rays.N])
    source_local_z = local_z(state, optic, state.source_z)  # the source plane, in the rays' z
    start = np.array([rays.x, rays.y, rays.z]) + np.array([[-0.2], [0.1], [-source_local_z]])

    ray = np.array([np.tan(np.radians(12.0)), np.tan(np.radians(-15.0)), 1.0])
    through = turned_by_hand([3.0, -2.0, 0.0], *tilts)
    along = turned_by_hand(ray / np.linalg.norm(ray), *tilts)
    np.testing.assert_allclose(way[:, 0], along, atol=1e-12)
    np.testing.assert_allclose(np.cross(start[:, 0] - through, along), 0.0, atol=1e-9)
    if vergence_dioptres:  # a ray from the edge comes from the turned common point too
        common = turned_by_hand(np.array([3.0, -2.0, 0.0]) - 200.0 * ray, *tilts)
        np.testing.assert_allclose(np.cross(start[:, 1] - common, way[:, 1]), 0.0, atol=1e-9)


def test_a_tilt_along_a_beams_own_lean_adds_to_its_angle():
    """So a beam on the axis, or off it in one direction, is where it always was."""
    beam = ideal_lens_bench().state().fields[0]
    in_y = moved_light(replace(beam, angle_deg=8.0), ElementErrors(tilt_x_deg=0.5))
    in_x = moved_light(replace(beam, angle_x_deg=8.0), ElementErrors(tilt_y_deg=0.5))
    np.testing.assert_allclose([in_y.angle_x_deg, in_y.angle_deg], [0.0, 7.5], atol=1e-13)
    np.testing.assert_allclose([in_x.angle_x_deg, in_x.angle_deg], [8.5, 0.0], atol=1e-13)
    assert in_y.offset_mm == in_y.offset_x_mm == in_x.offset_mm == in_x.offset_x_mm == 0.0
    # Without a tilt the beam is not turned at all, not even in the last digit.
    leaning = replace(beam, angle_deg=7.3, angle_x_deg=1.1)
    decentred = moved_light(leaning, ElementErrors(decentre_x_mm=0.1))
    assert decentred == replace(leaning, offset_x_mm=0.1)


def test_a_beam_aimed_through_a_filled_stop_is_turned_as_one_body():
    """Its place is the stop's to set; its direction is the turned one."""
    bench = ideal_lens_bench()
    bench.set_stop(0)
    state = bench.state()
    state.fields_fill_stop = True
    beam = replace(state.fields[0], angle_x_deg=10.0, angle_deg=10.0)
    turned = moved_light(beam, ElementErrors(tilt_x_deg=0.5, tilt_y_deg=0.5))
    rays = launch_rays(state, turned, build_optic(state), np.zeros(1), np.zeros(1))
    slope = np.tan(np.radians(10.0))
    along = turned_by_hand([slope, slope, 1.0], 0.5, 0.5)
    np.testing.assert_allclose([rays.L / rays.N, rays.M / rays.N], along[:2, None] / along[2])


def test_a_decentred_object_moves_its_image_by_the_magnification():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, front_z_mm=200.0)
    state = bench.state()
    state.source_gap_locked = False
    state.source_z = 100.0  # 2f in front: imaged at 1:1, inverted, 2f behind
    state.fields = [ObjectPoint(numerical_aperture=0.02, wavelength_nm=587.5618)]
    state.image_z = 300.0
    moved = moved_light(state.fields[0], ElementErrors(decentre_x_mm=0.2, decentre_y_mm=0.1))
    (wave,) = trace_wavefronts(state, [moved], 33)
    np.testing.assert_allclose(wave.chief_point_mm, [-0.2, -0.1], atol=1e-6)


def test_the_source_gap_moves_the_source_plane_only():
    state = ideal_lens_bench().state()
    build = perturbed(state, {SOURCE_INDEX: ElementErrors(gap_mm=2.0)})
    assert build.source_z == state.source_z - 2.0
    assert build.elements[0].z == state.elements[0].z and build.image_z == state.image_z
    assert errors_from_plain({"source": {"gap_mm": 2.0}}) == {
        SOURCE_INDEX: ElementErrors(gap_mm=2.0)
    }


def test_a_beam_off_the_axis_moves_every_ray_across():
    bench = ideal_lens_bench()
    bench.lock_source_gap(False)
    bench.set_source_gap(30.0)
    state = bench.state()
    optic = build_optic(state)
    pupil_x, pupil_y = np.array([0.0, 0.5, -0.3]), np.array([0.0, 0.2, 0.6])
    beam = state.fields[0]
    centred = launch_rays(state, beam, optic, pupil_x, pupil_y)
    off = launch_rays(
        state,
        moved_light(beam, ElementErrors(decentre_x_mm=0.1, decentre_y_mm=0.3)),
        optic,
        pupil_x,
        pupil_y,
    )
    np.testing.assert_allclose(np.asarray(off.x) - np.asarray(centred.x), 0.1, atol=1e-12)
    np.testing.assert_allclose(np.asarray(off.y) - np.asarray(centred.y), 0.3, atol=1e-12)
    np.testing.assert_allclose(np.asarray(off.M), np.asarray(centred.M), atol=1e-15)


def test_cutting_a_misaligned_build_off_keeps_its_misalignments():
    """``cut_off`` must not drop a ``PerturbedState``'s misalignments (#253): the first lens
    decentred sends the chief ray off the axis at a plane behind it, and the second lens's
    misalignment is left out with the lens."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.add_lens("AC254-050-A", front_z_mm=300.0)
    bench.set_field(0, diameter_mm=8.0, wavelength_nm=587.6)
    state = bench.state()
    both = perturbed(
        state, {0: ElementErrors(decentre_y_mm=0.2), 1: ElementErrors(decentre_x_mm=0.1)}
    )
    cut = cut_off(both, 200.0)
    assert isinstance(cut, PerturbedEvaluatedState) and isinstance(cut, PerturbedState)
    assert list(cut.misalignments) == [state.elements[0].element_id]
    assert cut.whole_design is both and len(both.misalignments) == 2
    # What the ray trace sees: the decentred lens bends the axis chief ray to y != 0.
    (wave,) = trace_wavefronts(cut, [state.selected_field], 33)
    assert wave.chief_point_mm[1] != 0.0
    plain = cut_off(perturbed(state, {}), 200.0)
    assert not isinstance(plain, PerturbedState)
    (straight,) = trace_wavefronts(plain, [state.selected_field], 33)
    assert straight.chief_point_mm[1] == pytest.approx(0.0, abs=1e-9)
    # The same through the way the analyses cut a build.
    separate = copy.deepcopy(state)
    set_evaluation_plane(separate, 200.0)
    kept = evaluated_state(perturbed(separate, {0: ElementErrors(decentre_y_mm=0.2)}))
    assert isinstance(kept, PerturbedEvaluatedState) and kept.misalignments


def test_the_evaluation_plane_goes_with_the_lens_behind_it():
    """The evaluation plane keeps its distance from the lens behind it (Rob, #253): the
    thickness and gap errors in front of it, and the gap it is in, carry it along; an error of
    that lens or behind it does not. The image plane, behind them all, goes with all of them."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.add_lens("AC254-050-A", front_z_mm=300.0)
    state = bench.state()
    set_evaluation_plane(state, 203.7)
    in_front = perturbed(state, {0: ElementErrors(centre_thickness_mm=0.2, gap_mm=0.05)})
    assert in_front.evaluation_z == pytest.approx(203.7 + 0.25)
    assert in_front.elements[1].z == pytest.approx(300.0 + 0.25)
    assert in_front.image_z == pytest.approx(state.image_z + 0.25)
    # The distance to the lens behind it is what is kept.
    assert in_front.elements[1].z - in_front.evaluation_z == pytest.approx(300.0 - 203.7)
    behind = perturbed(state, {1: ElementErrors(centre_thickness_mm=0.2, gap_mm=1.0)})
    assert behind.evaluation_z == 203.7
    assert behind.image_z == pytest.approx(state.image_z + 1.2)


def _two_lenses():
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.add_lens("AC254-050-A", front_z_mm=300.0)
    return bench.state()


def _planes_at(z_mm: float):
    state = _two_lenses()
    set_evaluation_plane(state, z_mm)
    return state


def test_a_plane_behind_the_last_lens_keeps_its_distance_from_that_lens():
    """With no lens behind it the plane follows the image plane's rule: it keeps its distance
    from the back of the last lens (its thickness error carries it, the image gap does not)."""
    last_back_z = _two_lenses().elements[1].back_z
    state = _planes_at(last_back_z + 20.0)
    assert state.evaluation_z == pytest.approx(last_back_z + 20.0)
    build = perturbed(state, {1: ElementErrors(centre_thickness_mm=0.2, gap_mm=1.0)})
    assert build.evaluation_z == pytest.approx(state.evaluation_z + 0.2)
    assert build.image_z == pytest.approx(state.image_z + 1.2)
    assert build.evaluation_z - build.elements[1].back_z == pytest.approx(20.0)


def test_a_plane_on_a_lens_face_stays_out_of_the_lens():
    """On the front face of the lens behind it the plane goes with that lens, and on the back
    face of the lens in front it stays on that face, so a gap error of either sign cannot put
    it inside a lens."""
    front_face = _planes_at(300.0)
    assert front_face.elements[1].z == 300.0
    moved = perturbed(front_face, {0: ElementErrors(gap_mm=-0.4, centre_thickness_mm=0.1)})
    assert moved.evaluation_z == moved.elements[1].z == pytest.approx(300.0 - 0.3)
    back_z = _planes_at(250.0).elements[0].back_z
    back_face = _planes_at(back_z)
    assert back_face.evaluation_z == back_z
    moved = perturbed(back_face, {0: ElementErrors(gap_mm=-0.4, centre_thickness_mm=0.1)})
    assert moved.evaluation_z == moved.elements[0].back_z == pytest.approx(back_z + 0.1)


def test_a_plane_near_the_back_face_is_kept_out_of_the_lens_in_front():
    """A plane a little behind a lens goes with the lens behind it; a gap error larger than its
    distance from the lens in front leaves it on that lens's back face, not inside the lens
    (where the lens would count as behind it and be cut off)."""
    back_z = _two_lenses().elements[0].back_z
    state = _planes_at(back_z + 0.1)
    moved = perturbed(state, {0: ElementErrors(gap_mm=-0.4)})
    assert moved.evaluation_z == pytest.approx(moved.elements[0].back_z) == pytest.approx(back_z)
    small = perturbed(state, {0: ElementErrors(gap_mm=-0.05)})
    assert small.evaluation_z == pytest.approx(back_z + 0.05)
