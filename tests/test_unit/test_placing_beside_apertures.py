"""Dragging and placing beside apertures: faults once found by random edits (#164)."""

import copy

import pytest

from raycrafter.core import gaps, moving, placement
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState, PlacedAperture, PlacedLens


@pytest.fixture(scope="module")
def thick_lens() -> PlacedLens:
    model = OpticalModel()
    model.add_lens("LA1509-A")
    return model.state.elements[-1]


def at(lens: PlacedLens, z: float) -> PlacedLens:
    """A copy of the lens with its front at ``z``."""
    made = copy.deepcopy(lens)
    made.z, made.element_id = z, placement.new_element_id()
    made.locked_to_next = False
    return made


def bench(elements, image_z: float = 200.0) -> OpticalState:
    state = OpticalState()
    state.elements = elements
    state.source_gap_locked = False
    state.source_z, state.image_z = 0.0, image_z
    return state


def iris(z: float) -> PlacedAperture:
    return PlacedAperture(z=z, diameter_mm=5.0)


def test_a_lens_dragged_over_an_aperture_stays_clear_of_the_start_of_the_axis(thick_lens):
    aperture = iris(placement.FIRST_ELEMENT_MIN_Z + 2.0)
    lens = at(thick_lens, 40.0)
    state = bench([aperture, lens])

    moving.move_element(state, 1, placement.FIRST_ELEMENT_MIN_Z)

    assert state.elements[0].z >= placement.FIRST_ELEMENT_MIN_Z
    assert lens.z == pytest.approx(aperture.z)  # on the other side of the aperture instead


def test_a_lens_dragged_over_an_aperture_leaves_the_shortest_gap_to_the_image(thick_lens):
    thickness_mm = thick_lens.back_z - thick_lens.z
    image_z = 200.0
    aperture = iris(image_z - gaps.MIN_IMAGE_GAP_MM - thickness_mm + 0.5)
    lens = at(thick_lens, 40.0)
    state = bench([lens, aperture], image_z)

    moving.move_element(state, 0, image_z)

    assert image_z - state.elements[-1].back_z >= gaps.MIN_IMAGE_GAP_MM - 1e-9


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("paraxial", [False, True])
def test_a_place_offered_beside_a_touching_aperture_is_accepted(thick_lens, locked, paraxial):
    front = at(thick_lens, 50.0)
    front.locked_to_next = locked
    aperture = iris(front.back_z)
    state = bench([front, aperture])
    new = placement.make_paraxial_lens(80.0) if paraxial else at(thick_lens, 0.0)

    new.z = placement.free_front_z(state, new.back_z - new.z, front.back_z)
    placement.insert_elements(state, [new])

    # A thick lens must go behind the aperture; a paraxial one, with no thickness, may stand
    # on either side of it unless the lock to the aperture keeps it behind.
    in_front_of_aperture = paraxial and not locked
    expected = [front, new, aperture] if in_front_of_aperture else [front, aperture, new]
    assert all(found is wanted for found, wanted in zip(state.elements, expected, strict=True))
    assert front.locked_to_next == locked and aperture.z == front.back_z
