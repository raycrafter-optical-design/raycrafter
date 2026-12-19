"""Edits that once lost work, corrupted the bench or wrote a file that could not be opened."""

import pytest

from raycrafter.api import Bench
from raycrafter.core.beam_crossing import compute_beam_crossing
from raycrafter.core.examples import scan_relay
from raycrafter.core.focal_links import FocusWatch, focal_links
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import ProjectFileError, load_project, save_project
from raycrafter.core.state import PlacedAperture
from tests.act508 import act508_bench, act508_model


def test_undo_after_choosing_a_design_gives_back_which_design_the_bench_was():
    model = act508_model()
    model.add_named_design("A")
    model.add_named_design("B")
    model.choose_named_design("A")
    model.record_undo_step()
    model.state.image_z += 5.0  # edit A
    model.record_undo_step()
    model.choose_named_design("B")  # "A" keeps the edit
    model.record_undo_step()

    model.undo()

    assert model.current_design() == "A" and not model.design_is_edited()
    model.redo()
    assert model.current_design() == "B"


def test_an_example_started_over_cannot_be_undone_to_an_empty_bench():
    model = act508_model()
    model.new_design_from_example(next(iter(__import__("raycrafter").core.examples.EXAMPLES)))
    model.record_undo_step()

    assert not model.undo()


def iris_in_front() -> Bench:
    """The default lens with an iris in front of it, the source gap locked at 0."""
    bench = act508_bench()
    bench.add_aperture(50.0, 10.0)
    return bench


def test_a_typed_gap_that_moves_the_first_lens_takes_the_source_plane_with_it(tmp_path):
    bench = iris_in_front()
    gap_to_source = bench.elements[1].front_z_mm - bench.source_z_mm

    bench.set_gap(0, 10.0)

    assert bench.elements[1].front_z_mm - bench.source_z_mm == pytest.approx(gap_to_source)
    path = bench.save_project(tmp_path / "design.raycrafter")
    load_project(path)


def test_adding_the_first_lens_never_puts_it_in_front_of_the_source_plane(tmp_path):
    bench = Bench(empty=True)
    bench.add_aperture(100.0, 10.0)
    bench.lock_source_gap(False)
    bench.set_source_z(200.0)

    bench.add_lens("AC254-100-A")

    assert bench.elements[-1].front_z_mm >= bench.source_z_mm
    load_project(bench.save_project(tmp_path / "design.raycrafter"))


def test_adding_the_first_lens_keeps_an_object_plane_in_front_of_everything(tmp_path):
    bench = Bench(empty=True)
    bench.add_aperture(100.0, 10.0)
    bench.set_finite_object()

    bench.add_lens("AC254-100-A")

    assert bench.source_z_mm <= bench.elements[0].front_z_mm
    load_project(bench.save_project(tmp_path / "design.raycrafter"))


def test_dragging_past_an_assembly_never_leaves_an_aperture_inside_it(tmp_path):
    model = OpticalModel(empty=True)
    for z in (50.0, 70.0, 90.0):
        model.insert_element(model.make_lens("LA1509", z))
    model.make_assembly(0, 1)
    model.insert_element(model.make_aperture(80.0, 5.0))

    model.move_element(3, 50.0)

    load_project(model.save_project(tmp_path / "design"))


def test_touching_elements_out_of_order_by_rounding_still_open(tmp_path):
    model = act508_model()
    model.insert_element(model.make_aperture(90.0, 5.0))
    iris, lens = model.state.elements
    iris.z = lens.z + 1e-13
    model.state.elements = [iris, lens]

    load_project(model.save_project(tmp_path / "design"))


def test_a_design_that_could_not_be_opened_again_is_not_saved(tmp_path):
    path = tmp_path / "design.raycrafter"
    model = act508_model()
    save_project(model.state, path)
    good = path.read_text()
    model.state.source_z = model.state.elements[0].z + 50.0  # behind the first lens

    with pytest.raises(ProjectFileError, match="not saved"):
        save_project(model.state, path)

    assert path.read_text() == good


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_position_that_is_not_a_number_is_refused(value):
    bench = act508_bench()
    before = bench.state()

    for edit in (
        lambda: bench.move_element(0, value),
        lambda: bench.add_lens("LA1509", value),
        lambda: bench.add_aperture(value),
    ):
        with pytest.raises(ValueError):
            edit()

    assert bench.state() == before


def test_putting_an_aperture_back_on_focus_moves_nothing_else():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 100.0)
    bench.add_aperture(250.0, 10.0)  # 50 mm behind F'
    bench.set_image_z(400.0)
    bench.lock_gap(0)
    state = bench.state()
    lens_z, source_z = state.elements[0].z, state.source_z
    link = next(each for each in focal_links(state) if each.plane == "aperture")

    from raycrafter.core.focal_links import put_back_on_focus

    put_back_on_focus(state, [link.key])

    assert (state.elements[0].z, state.source_z) == (lens_z, source_z)
    assert state.elements[1].z == pytest.approx(200.0)


def test_deleting_an_aperture_does_not_report_the_next_as_taken_off_the_focus():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, 100.0))
    model.insert_element(model.make_aperture(200.0, 10.0))  # on F'
    model.insert_element(model.make_aperture(230.0, 10.0))
    watch = FocusWatch()
    watch.update(model.state, include_image=False)

    model.delete_element(1)

    assert isinstance(model.state.elements[1], PlacedAperture)
    assert watch.update(model.state, include_image=False) == []


def test_the_beam_crossing_looks_behind_the_last_lens_not_the_last_aperture():
    state = scan_relay()

    result = compute_beam_crossing(state)

    assert result.last_lens_z_mm == state.lenses[-1].back_z
