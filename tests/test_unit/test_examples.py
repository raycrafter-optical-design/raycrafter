"""The example designs (Help > Examples): each is built, and does what its name says."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter import palette
from raycrafter.core import analysis, examples
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import source_plane_problem


def rays_through(state, field_index: int = 0) -> int:
    return analysis.trace_fast(state).spots[field_index].x.size


@pytest.mark.parametrize("name", examples.EXAMPLES)
def test_every_example_is_a_sound_design_with_light_on_the_image(name):
    state = examples.EXAMPLES[name]()
    assert source_plane_problem(state) is None
    positions = [(element.z, element.back_z) for element in state.elements]
    assert all(front[1] <= back[0] + 1e-9 for front, back in zip(positions, positions[1:]))
    assert state.image_z >= positions[-1][1]
    assert all(rays_through(state, number) > 0 for number in range(len(state.fields)))


@pytest.mark.parametrize("name", examples.EXAMPLES)
def test_every_example_opens_as_a_saved_design(name):
    model = OpticalModel()
    model.new_design_from_example(name)
    assert not model.has_unsaved_changes()


def test_the_beam_expander_gives_a_four_times_wider_collimated_beam():
    state = examples.galilean_beam_expander()
    result = compute_collimation(state)
    assert result.divergence_urad < 50.0
    assert result.output_diameter_mm == pytest.approx(10.0, rel=0.02)
    assert state.elements[0].locked_to_next
    assert [light.wavelength_nm for light in state.fields] == [632.8]


@pytest.mark.parametrize("build", [examples.galilean_telescope, examples.keplerian_telescope])
def test_neither_telescope_cuts_off_any_of_its_beams(build):
    state = build()
    assert rays_through(state, 0) == rays_through(state, 1)
    assert [light.angle_deg for light in state.fields] == [0.0, 1.5]


def test_the_telescope_is_collimated_and_magnifies_ten_times():
    state = examples.galilean_telescope()
    telescope = replace(state, elements=state.elements[:2])  # without the eye
    result = compute_collimation(telescope)
    assert result.divergence_urad < 500.0  # what spherical aberration leaves
    assert result.angular_magnification == pytest.approx(10.0, rel=0.03)
    on_axis, tilted = analysis.trace_fast(state).chief_ray_image_points
    assert on_axis[1] == pytest.approx(0.0, abs=1e-6)
    # The eye's focal length times the tangent of the angle behind the eyepiece, which the
    # eyepiece's distortion makes a little larger than 10 tan 2 degrees.
    assert tilted[1] == pytest.approx(17.0 * 10.0 * np.tan(np.radians(1.5)), rel=0.15)
    red, blue = palette.field_colour(2), palette.field_colour(0)
    assert [light.colour for light in state.fields] == [red, blue]


def test_the_keplerian_telescope_matches_the_galilean_one_upside_down():
    state = examples.keplerian_telescope()
    result = compute_collimation(replace(state, elements=state.elements[:2]))  # without the eye
    assert result.divergence_urad < 500.0
    assert result.angular_magnification == pytest.approx(-10.0, rel=0.02)
    tilted = analysis.trace_fast(state).chief_ray_image_points[1]
    assert tilted[1] == pytest.approx(-17.0 * 10.0 * np.tan(np.radians(1.5)), rel=0.15)
    galilean = examples.galilean_telescope()
    assert state.fields == galilean.fields
    assert state.elements[0].part_number == galilean.elements[0].part_number


def test_the_scanned_beams_cross_at_the_back_aperture():
    state = examples.scan_relay()
    assert back_aperture_index(state) == len(state.elements) - 1
    assert state.image_z == pytest.approx(state.elements[-1].z, abs=1.5)
    chief_points = analysis.trace_fast(state).chief_ray_image_points
    assert all(abs(point[1]) < 0.2 for point in chief_points)  # 5 degrees included
    for number in range(3):
        result = compute_collimation(replace(state, selected_field_index=number))
        assert result.divergence_urad < 100.0
        assert result.output_diameter_mm == pytest.approx(19.6, abs=0.2)


def test_the_phantom_relay_has_the_zinter_phantom_and_an_emitter_300_um_deep():
    state = examples.phantom_relay()
    assert state.tissue_phantom.name == "Zinter 2011 l_s 100"
    assert state.emitter.depth_um == 300.0
    assert state.source_medium == "WATER" and back_aperture_index(state) == 1


def test_the_fibre_relay_has_a_light_guide():
    state = examples.light_guide_relay()
    assert (state.light_guide.diameter_mm, state.light_guide.numerical_aperture) == (0.2, 0.22)
