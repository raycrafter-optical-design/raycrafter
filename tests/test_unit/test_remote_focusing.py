"""The remote focusing examples (#603): the mirror moves, and the focus of a lens that stands still
follows, with little loss of image quality."""

import pytest

from raycrafter.core import examples
from raycrafter.core.arm_clashes import clash_warnings
from raycrafter.core.immersion import immersion_warnings
from raycrafter.core.light_on_target import compute_light_on_target
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedMirror
from raycrafter.core.wavefront_results import compute_psf

NAMES = ["Remote focusing", "Remote focusing, Olympus 40x"]


def opened(name: str) -> tuple[OpticalModel, int]:
    """The example as Help opens it, and the index of its mirror."""
    model = OpticalModel()
    model.new_design_from_example(name)
    (mirror,) = [e for e in model.state.elements if isinstance(e, PlacedMirror)]
    return model, model.state.elements.index(mirror)


def focus_shift_mm(model: OpticalModel, mirror_index: int, mirror_shift_mm: float) -> float:
    """How far the focus moves from the sample lens as the mirror moves away from its own."""

    def working_distance_mm() -> float:
        model.autofocus(move_source=False)
        return model.state.image_z - model.state.elements[-1].back_z

    before_mm = working_distance_mm()
    elements = model.state.elements
    gap_mm = elements[mirror_index].z - elements[mirror_index - 1].back_z
    model.set_gap(mirror_index - 1, gap_mm + mirror_shift_mm)
    return working_distance_mm() - before_mm


@pytest.mark.parametrize("name", NAMES)
def test_all_the_light_leaves_by_the_cubes_side_and_nothing_is_cut(name):
    state = opened(name)[0].state

    landed = compute_light_on_target(state)

    assert landed.polarisation == pytest.approx(1.0, abs=1e-6)
    assert landed.arrives == pytest.approx(1.0)
    assert clash_warnings(state) == [] and immersion_warnings(state) == []
    assert compute_psf(state, with_picture=False).strehl > 0.98


@pytest.mark.parametrize("mirror_shift_mm", [-0.05, 0.05])
def test_the_focus_of_an_equal_lens_moves_twice_as_far_as_the_mirror(mirror_shift_mm):
    model, mirror_index = opened("Remote focusing")

    shift_mm = focus_shift_mm(model, mirror_index, mirror_shift_mm)

    assert shift_mm == pytest.approx(-2.0 * mirror_shift_mm, rel=0.03)
    assert compute_psf(model.state, with_picture=False).strehl > 0.98


def test_the_focus_in_water_moves_by_the_ratio_of_the_focal_lengths():
    """The path the mirror adds, 2 d (1 - cos a), is what the sample takes away, n z (1 - cos b),
    with sin a = h / f_remote and sin b = h / (n f_sample): for small angles
    z = 2 d n (f_s / f_r)^2."""
    model, mirror_index = opened("Remote focusing, Olympus 40x")

    shift_mm = focus_shift_mm(model, mirror_index, -0.02)

    assert shift_mm == pytest.approx(2.0 * 0.02 * 1.328 * (4.5 / 8.0) ** 2, rel=0.05)


def test_the_menu_offers_both():
    menu = examples.EXAMPLE_MENUS["Examples: double pass"]
    assert list(menu) == NAMES


def test_the_image_plane_goes_where_autofocus_puts_it():
    """Autofocus may find a focus nearer the last lens than the 1 mm kept while dragging; asking
    for that place by name was refused."""
    model, _mirror_index = opened("Remote focusing")
    focus_z = model.autofocus()
    assert 0.0 < focus_z - model.state.last_back_z() < 1.0
    model.set_image_z(focus_z)
    assert model.state.image_z == focus_z
    with pytest.raises(ValueError, match="behind the lenses"):
        model.set_image_z(model.state.last_back_z())


@pytest.mark.parametrize("shift_mm", [-0.1, 0.01])
def test_a_small_move_of_the_last_lens_does_not_throw_it_back(shift_mm):
    """Its focus is 0.7 mm behind it: to keep the image plane 1 mm off, any move, even towards it,
    put the lens 0.3 mm further away."""
    model, _mirror_index = opened("Remote focusing")
    lens = model.state.elements[-2]
    before_z = lens.z
    model.move_element(len(model.state.elements) - 2, before_z + shift_mm)
    assert lens.z - before_z == pytest.approx(min(shift_mm, 0.0))
