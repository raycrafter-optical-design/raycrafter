"""The last lens, dragged towards the image plane, pushes it ahead."""

import pytest

from raycrafter.core.model import OpticalModel


def paraxial_bench(focal_length_mm: float = 100.0, image_gap_mm: float = 20.0) -> OpticalModel:
    """One ideal lens at z = 100 mm with the image plane ``image_gap_mm`` behind it."""
    model = OpticalModel()
    model.delete_element(0)  # the lens a new bench starts with
    model.insert_element(model.make_paraxial_lens(focal_length_mm, 100.0, 25.0))
    model.set_image_z(100.0 + image_gap_mm)
    return model


def image_gap_mm(model: OpticalModel) -> float:
    return model.state.image_z - model.state.elements[-1].back_z


@pytest.mark.parametrize("focal_length_mm, standoff_mm", [(100.0, 10.0), (-50.0, 5.0), (5.0, 1.0)])
def test_the_lens_pushes_the_image_plane(focal_length_mm, standoff_mm):
    model = paraxial_bench(focal_length_mm)

    model.move_element(0, 300.0, push_image_plane=True)

    assert model.state.elements[0].z == pytest.approx(300.0)
    assert image_gap_mm(model) == pytest.approx(standoff_mm)


def test_a_move_that_stays_clear_leaves_the_image_plane():
    model = paraxial_bench()

    model.move_element(0, 105.0, push_image_plane=True)
    model.move_element(0, 60.0, push_image_plane=True)

    assert model.state.image_z == pytest.approx(120.0)


def test_a_gap_already_shorter_is_kept_not_widened():
    model = paraxial_bench(image_gap_mm=4.0)

    model.move_element(0, 200.0, push_image_plane=True)

    assert image_gap_mm(model) == pytest.approx(4.0)


def test_the_image_plane_stays_when_the_lens_is_dragged_back():
    model = paraxial_bench()

    model.move_element(0, 200.0, push_image_plane=True)

    assert model.state.image_z == pytest.approx(210.0)


def test_the_last_lens_pushes_it_from_beyond_a_mirror():
    model = paraxial_bench(image_gap_mm=80.0)
    model.add_mirror()
    model.move_element(1, 140.0, push_image_plane=True)

    model.move_element(0, 300.0, push_image_plane=True)

    lens = model.state.elements[-1]
    assert lens.z == pytest.approx(300.0)
    assert image_gap_mm(model) == pytest.approx(10.0)


def test_a_mirror_dragged_alone_does_not_push_it():
    model = paraxial_bench()
    model.add_mirror()

    image_z_before = model.state.image_z
    model.move_element(1, 500.0, push_image_plane=True)

    assert model.state.image_z == image_z_before


def test_a_move_that_is_not_a_drag_stops_at_the_image_plane():
    model = paraxial_bench()

    model.move_element(0, 300.0)

    assert model.state.image_z == pytest.approx(120.0)
    assert model.state.elements[0].z < 120.0
