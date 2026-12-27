"""Tests of variable apertures (irises): their optics, their place on the bench and files."""

import json
from dataclasses import astuple

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.examples import basic_microscope
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.optic_apertures import (
    RectangularOpening,
    face_outline,
    radial_aperture,
    reach_over_rim_mm,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import load_project
from raycrafter.core.state import PlacedAperture, PlacedLens, state_from_dict, state_to_dict
from raycrafter.core.zmx_import import load_zmx
from tests.act508 import act508_model


@pytest.fixture
def model() -> OpticalModel:
    """Two achromats: ACT508-200-A at z = 100 mm and AC254-100-A at z = 160 mm."""
    bench = act508_model()
    bench.insert_element(bench.make_lens("AC254-100-A", front_z=160.0))
    bench.state.image_z = 300.0
    bench.state.fields[0].angle_deg = 1.0
    return bench


def add_iris(bench: OpticalModel, z: float, diameter_mm: float | None = None) -> int:
    return bench.insert_element(bench.make_aperture(z, diameter_mm))


def results(bench: OpticalModel) -> list:
    """Everything the analyses say about a design, as plain arrays."""
    fast = bench.trace_fast()
    mtf = bench.compute_mtf()
    f_number = bench.compute_f_number()
    curvature = bench.compute_field_curvature()
    arrays = [
        *[spot.position_y for spot in fast.spots],
        *[spot.position_x for spot in fast.spots],
        *[paths.y[-1] for paths in fast.paths],
        np.array(astuple(fast.summary)[:2]),
        mtf.tangential,
        curvature.tangential_shift,
        bench.compute_ray_fan().tangential_error,
    ]
    if f_number is not None:
        arrays.append(np.array([f_number.f_number]))
    return arrays


# ------------------------------------------------------------------ optics


@pytest.mark.parametrize("z", [50.0, 130.0, 220.0])  # in front of, between and behind
def test_an_open_aperture_changes_no_results(model, z):
    before = results(model)
    add_iris(model, z)
    after = results(model)
    assert len(before) == len(after)
    for old, new in zip(before, after):
        np.testing.assert_array_equal(old, new)


def test_an_open_aperture_changes_nothing_for_object_points():
    bench = OpticalModel(empty=True)
    bench.state = basic_microscope()
    before = bench.trace_fast()
    add_iris(bench, 80.0)
    after = bench.trace_fast()
    for old, new in zip(before.spots, after.spots):
        np.testing.assert_array_equal(old.position_y, new.position_y)
    assert after.summary.magnification == before.summary.magnification


@pytest.mark.parametrize("diameter_mm", [2.0, 6.0, 9.0])
def test_a_set_aperture_blocks_exactly_the_rays_outside_it(diameter_mm):
    """A collimated 10 mm beam meets the iris before any lens, so each ray's height there is
    its height in the beam."""
    bench = act508_model()
    add_iris(bench, 60.0, diameter_mm)
    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    inside = np.hypot(pupil_x, pupil_y) * 5.0 <= diameter_mm / 2.0 + 1e-9
    assert bench.trace_fast().spot.pattern_rays_through == inside.sum()


def test_a_set_aperture_behind_a_lens_blocks_by_the_height_there(model):
    model.state.fields[0].angle_deg = 0.0
    index = add_iris(model, 140.0)
    open_diameter = model.trace_fast().aperture_open_diameters_mm[index]
    # The open size is 10 % wider than the widest ray there.
    widest_radius = open_diameter / 2.0 / 1.1
    model.set_aperture_diameter(index, 2.0 * widest_radius * 0.55)
    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    getting_through = model.trace_fast().spot.pattern_rays_through
    # The rings of the pattern at up to half the beam's radius get through; the rest do not.
    assert getting_through == (np.hypot(pupil_x, pupil_y) <= 0.5 + 1e-9).sum()


@pytest.mark.parametrize("z", [60.0, 140.0])
def test_a_closed_aperture_blocks_every_ray(model, z):
    model.state.fields[0].angle_deg = 0.0  # the central ray is on the axis
    add_iris(model, z, 0.0)
    fast = model.trace_fast()
    assert not fast.spot.has_light
    blocked = model.compute_mtf()
    assert not blocked.frequency.size and blocked.unavailable_reason == "No light gets through"
    assert not np.isfinite(model.compute_f_number().f_number)


def test_a_wide_set_aperture_leaves_the_first_order_properties_alone(model):
    before = model.trace_fast().summary
    add_iris(model, 60.0, 40.0)
    after = model.trace_fast().summary
    assert after.effective_focal_length == pytest.approx(before.effective_focal_length)
    assert after.back_focal_length == pytest.approx(before.back_focal_length)


@pytest.mark.parametrize("vergence", [0.0, -3.0])
def test_a_wide_set_aperture_in_front_leaves_the_mtf_alone(model, vergence):
    model.state.fields[0].angle_deg = 0.0
    model.state.fields[0].vergence_dioptres = vergence
    before = model.compute_mtf()
    add_iris(model, 60.0, 40.0)
    np.testing.assert_allclose(model.compute_mtf().tangential, before.tangential, atol=1e-6)


def test_a_set_aperture_sets_the_f_number():
    bench = act508_model()  # ACT508-200-A: f = 200 mm
    add_iris(bench, 60.0, 5.0)
    result = bench.compute_f_number()
    assert result.beam_is_clipped
    assert result.f_number == pytest.approx(200.0 / 5.0, rel=0.02)


def test_the_open_size_follows_the_widest_ray_that_arrives():
    bench = act508_model()
    index = add_iris(bench, 60.0)
    assert bench.trace_fast().aperture_open_diameters_mm[index] == pytest.approx(11.0)
    bench.set_aperture_diameter(index, 2.0)  # set, it still reports its open size
    assert bench.trace_fast().aperture_open_diameters_mm[index] == pytest.approx(11.0)


def test_an_aperture_that_no_ray_reaches_has_a_default_size():
    bench = act508_model()
    add_iris(bench, 60.0, 0.0)
    behind = add_iris(bench, 200.0)
    assert bench.trace_fast().aperture_open_diameters_mm[behind] == DEFAULT_OPEN_DIAMETER_MM


def test_a_blocked_ray_is_drawn_up_to_the_aperture():
    bench = act508_model()
    add_iris(bench, 60.0, 2.0)
    paths = bench.trace_fast().paths[0]
    marginal_z = paths.z[:, -1]
    assert np.nanmax(marginal_z) == pytest.approx(60.0)


def test_surfaces_are_numbered_without_open_apertures(model):
    index = add_iris(model, 130.0)
    assert model.state.surface_range(index)[1] < model.state.surface_range(index)[0]
    assert len(build_optic(model.state).surfaces.surfaces) == 8  # object, 6 lens, image
    model.set_aperture_diameter(index, 8.0)
    assert model.state.surface_range(index) == (4, 4)
    assert len(build_optic(model.state).surfaces.surfaces) == 9


@pytest.mark.parametrize("diameter_mm", [-1.0, float("nan"), float("inf")])
def test_an_impossible_diameter_is_refused(model, diameter_mm):
    index = add_iris(model, 130.0, 4.0)
    with pytest.raises(ValueError, match="diameter"):
        model.set_aperture_diameter(index, diameter_mm)
    assert model.state.elements[index].diameter_mm == 4.0


def test_only_an_aperture_has_a_diameter(model):
    with pytest.raises(ValueError, match="not an aperture"):
        model.set_aperture_diameter(0, 4.0)


@pytest.mark.parametrize("goal", ["collimate", "focus"])
@pytest.mark.parametrize("diameter_mm", [None, 20.0])
def test_a_gap_beside_an_aperture_can_be_optimised(model, goal, diameter_mm):
    without = model.optimise_gap(0, goal)
    index = add_iris(model, 140.0, diameter_mm)
    assert index == 1
    # Two gaps now make up the one optimised before: optimise the one in front of the iris.
    result = model.optimise_gap(0, goal)
    first_lens_back = model.state.elements[0].back_z
    behind_iris_mm = model.state.elements[2].z - 140.0
    assert result.gap_after_mm + behind_iris_mm == pytest.approx(without.gap_after_mm, abs=0.01)
    assert first_lens_back < 140.0


# ------------------------------------------------------------------ on the bench


def lens_positions(bench: OpticalModel) -> list[float]:
    return [lens.z for lens in bench.state.lenses]


def test_with_beams_an_aperture_can_stand_in_front_of_the_source_plane():
    bench = act508_model()  # the source plane is locked to the lens at z = 100
    index = add_iris(bench, 40.0)
    assert index == 0 and bench.state.source_z == 100.0
    assert bench.source_gap().width_mm == 0.0


def test_with_object_points_nothing_can_stand_in_front_of_the_object_plane():
    bench = OpticalModel(empty=True)
    bench.state = basic_microscope()  # object at z = 20, objective at 30
    bench.set_source_z(24.0)
    with pytest.raises(ValueError, match="object plane"):
        add_iris(bench, 22.0)
    assert bench.free_front_z([bench.make_aperture(0.0)], 0.0) == pytest.approx(24.0)
    add_iris(bench, 27.0)
    with pytest.raises(ValueError, match="at least"):
        bench.set_source_gap(2.0)  # the iris would end up in front of the object
    with pytest.raises(ValueError, match="between"):
        bench.set_source_z(29.0)


def test_switching_to_object_points_puts_the_object_in_front_of_every_aperture():
    bench = act508_model()
    add_iris(bench, 22.0)
    bench.set_finite_object(True)
    assert bench.state.source_z <= 22.0


def test_the_first_lens_added_behind_an_aperture_takes_the_source_plane():
    bench = OpticalModel(empty=True)
    bench.add_aperture()
    bench.add_lens("AC254-100-A")
    assert bench.state.source_z == bench.state.lenses[0].z


@pytest.mark.parametrize("requested_z", [60.0, 135.0, 230.0])
def test_dragging_an_aperture_never_moves_a_lens(model, requested_z):
    index = add_iris(model, 140.0)
    before = lens_positions(model)
    order = model.move_element(index, requested_z)
    new_index = index if order is None else order.index(index)
    assert model.state.elements[new_index].z == pytest.approx(requested_z)
    assert lens_positions(model) == before
    assert model.state.source_z == 100.0


def test_a_dragged_aperture_passes_a_lens_at_its_middle(model):
    index = add_iris(model, 140.0)
    second_lens = model.state.elements[2]
    model.move_element(index, second_lens.z + 1.0)  # just inside the lens: stays in front
    assert model.state.elements[1].z == pytest.approx(second_lens.z)
    model.move_element(1, second_lens.back_z - 1.0)  # past the middle: behind it
    assert model.state.elements[2].z == pytest.approx(second_lens.back_z)


def test_a_lens_dragged_past_an_aperture_leaves_it_where_it_is(model):
    add_iris(model, 140.0)
    order = model.move_element(0, 142.0)  # the first lens, carried beyond the iris
    iris = next(e for e in model.state.elements if isinstance(e, PlacedAperture))
    assert iris.z == 140.0
    assert order == [1, 0, 2]
    assert model.state.elements[1].z >= 140.0  # now wholly behind it
    assert model.state.source_z == model.state.lenses[0].z  # still locked to the first lens


def test_a_lens_never_covers_an_aperture(model):
    add_iris(model, 140.0)
    for front_z in np.arange(100.0, 150.0, 2.5):
        index = next(i for i, e in enumerate(model.state.elements) if isinstance(e, PlacedLens))
        model.move_element(index, float(front_z))
        for front, back in zip(model.state.elements, model.state.elements[1:]):
            assert back.z >= front.back_z - 1e-9


def test_lenses_still_swap_with_an_aperture_between_them(model):
    add_iris(model, 140.0)
    first, second = model.state.lenses
    model.move_element(0, 200.0)
    assert model.state.lenses == [second, first]
    assert (
        model.state.elements[[type(e) for e in model.state.elements].index(PlacedAperture)].z
        == 140.0
    )


def test_an_aperture_locked_to_a_lens_moves_with_it(model):
    index = add_iris(model, 140.0)
    model.set_gap_locked(index - 1, True)
    model.move_element(0, 105.0)
    assert model.state.elements[index].z == pytest.approx(145.0)


def test_a_gap_to_an_aperture_can_be_typed(model):
    add_iris(model, 140.0)
    model.set_gap(0, 10.0)
    assert model.state.elements[1].z == pytest.approx(model.state.elements[0].back_z + 10.0)


def test_deleting_an_aperture_leaves_the_lenses(model):
    index = add_iris(model, 140.0)
    before = lens_positions(model)
    model.delete_element(index)
    assert lens_positions(model) == before and len(model.state.elements) == 2


def test_an_aperture_has_no_sides_and_no_replacement(model):
    index = add_iris(model, 140.0)
    model.flip_lens(index)  # nothing happens
    assert model.reason_no_plossl(index) == "Only a lens can be made into a Plossl pair"
    with pytest.raises(ValueError, match="Only a lens"):
        model.replace_lens(index, model.make_paraxial_lens(50.0))


def test_an_assembly_with_an_aperture_flips_and_is_saved_as_a_part(model, tmp_path):
    index = add_iris(model, 140.0, 8.0)
    model.make_assembly(0, index, "stopped")
    gap_before = model.state.elements[1].z - model.state.elements[0].back_z
    model.flip_assembly(0)
    iris, lens = model.state.elements[:2]
    assert isinstance(iris, PlacedAperture) and iris.z == pytest.approx(100.0)
    assert lens.z - iris.z == pytest.approx(gap_before) and lens.flipped
    assert model.state.source_z == lens.z

    model.parts_folder = tmp_path
    model.save_user_part(0, "stopped")
    part = model.user_part("stopped")
    assert [type(element) for element in part.elements] == [PlacedAperture, PlacedLens]
    assert part.elements[0].diameter_mm == 8.0


# ------------------------------------------------------------------ files and undo


def test_apertures_are_saved_in_projects_and_cross_the_agent_link(model, tmp_path):
    add_iris(model, 60.0)
    add_iris(model, 140.0, 0.0)
    path = tmp_path / "irises.raycrafter"
    model.save_project(str(path))
    assert load_project(path) == model.state
    saved = json.loads(path.read_text())["elements"]
    assert [(e["type"], e.get("diameter_mm", "-")) for e in saved] == [
        ("aperture", None), ("lens", "-"), ("aperture", 0.0), ("lens", "-"),
    ]  # fmt: skip
    copied = state_from_dict(json.loads(json.dumps(state_to_dict(model.state))))
    assert copied == model.state


def test_adding_and_setting_an_aperture_can_be_undone(model):
    model.clear_undo_history()
    index = add_iris(model, 140.0)
    model.record_undo_step()
    model.set_aperture_diameter(index, 3.0)
    model.record_undo_step()
    assert model.undo() and model.state.elements[index].diameter_mm is None
    assert model.undo() and len(model.state.elements) == 2


@pytest.mark.parametrize("diameter_mm", [None, 8.0, 0.0])
def test_a_design_with_an_aperture_exports_to_zmx(model, tmp_path, diameter_mm):
    add_iris(model, 140.0, diameter_mm)
    zmx_path = tmp_path / "iris.zmx"
    model.save_zmx(str(zmx_path))
    loaded = load_zmx(str(zmx_path), model.catalog)
    lenses = [element for element in loaded.state.elements if hasattr(element, "part_number")]
    assert [lens.part_number for lens in lenses] == [
        "ACT508-200-A", "AC254-100-A",
    ]  # fmt: skip
    # A set aperture comes back as one (#22); an open one has no surface in the file, and a
    # closed one has no size, so is left out.
    imported = [element for element in loaded.state.elements if element not in lenses]
    assert [aperture.diameter_mm for aperture in imported] == ([8.0] if diameter_mm == 8.0 else [])


# ------------------------------------------------------------------ drag and settled (#415)


def test_an_open_aperture_behind_a_clipping_one_is_the_same_size_dragged_and_settled():
    """The lit-pupil grid of the settled trace (#412) must not change the drawn open size."""
    from raycrafter.core.analysis import trace_fast

    bench = act508_model()
    bench.state.fields[0].angle_deg = 3.0
    bench.add_obstruction(shape="rectangle", width_mm=4, height_mm=12, centre_x_mm=2)
    bench.add_aperture(diameter_mm=6.0)  # clips the beam
    open_index = len(bench.state.elements)
    bench.add_aperture()  # open, behind it
    dragged = trace_fast(bench.state, exact_lit_pupil=False).aperture_open_diameters_mm
    settled = trace_fast(bench.state, exact_lit_pupil=True).aperture_open_diameters_mm
    assert dragged[open_index] == settled[open_index]


@pytest.mark.parametrize(
    ("aperture", "over_mm"),
    [
        (radial_aperture(5.0), 2.0),  # a point at x = 7 mm is this far outside
        (RectangularOpening((8.0, 20.0)), 3.0),
        (face_outline(make_mirror(0.0, shape="ellipse_free", width_mm=10.0, length_mm=16.0)), 2.0),
        (
            face_outline(
                make_mirror(
                    0.0,
                    shape="polygon",
                    outline_mm=((6.0, -9.0), (6.0, 9.0), (-6.0, 9.0), (-6.0, -9.0)),
                )
            ),
            1.0,
        ),
    ],
)
def test_how_far_a_ray_is_over_a_rim_agrees_with_whether_it_passes(aperture, over_mm):
    """#593: a search comes back from a rim by this distance; only round rims had one at first."""
    assert reach_over_rim_mm(aperture, np.array([7.0]), np.array([0.0]))[0] == pytest.approx(
        over_mm
    )
    x, y = np.random.default_rng(1).uniform(-12.0, 12.0, (2, 500))
    reach_mm = reach_over_rim_mm(aperture, x, y)
    assert np.isfinite(reach_mm).all()
    np.testing.assert_array_equal(reach_mm <= 0.0, aperture.contains(x, y))
