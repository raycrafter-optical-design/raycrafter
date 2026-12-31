"""The example designs (Help's example submenus): each is built, and does what its name says."""

from dataclasses import replace

import numpy as np
import pytest
from optiland.samples.objectives import CookeTriplet, ReverseTelephoto

from raycrafter import palette
from raycrafter.core import analysis, examples, focusing, polarisation_plates
from raycrafter.core.alignment_card import card_planes, compute_alignment_card
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.model import OpticalModel
from raycrafter.core.overlays import compute_annotations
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


@pytest.mark.parametrize("name", examples.EXAMPLES)
def test_no_example_says_that_it_comes_from_a_file(name):
    """The lenses taken from Optiland pass through a temporary ZMX file, whose name was in the
    window's title: "imported from tmpk2x1.zmx, modified"."""
    assert examples.EXAMPLES[name]().imported_from is None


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


def scaled_reverse_telephoto():
    """Optiland's reverse telephoto, scaled as the example is."""
    optic = ReverseTelephoto()
    optic.updater.scale_system(examples.REVERSE_TELEPHOTO_FOCAL_LENGTH_MM / optic.paraxial.f2())
    return optic


def scaled_cooke_triplet():
    """Optiland's Cooke triplet, scaled as the example is."""
    optic = CookeTriplet()
    optic.updater.scale_system(examples.COOKE_TRIPLET_SCALE)
    return optic


@pytest.mark.parametrize(
    "build, optiland_sample",
    [
        (examples.cooke_triplet, scaled_cooke_triplet),
        (examples.reverse_telephoto, scaled_reverse_telephoto),
    ],
)
def test_the_optiland_samples_image_as_in_optiland(build, optiland_sample):
    state = build()
    optic = optiland_sample()
    result = analysis.trace_fast(state)
    for number, light in enumerate(state.fields):
        field_height = light.angle_deg / optic.fields.max_field
        optic.trace_generic(0.0, field_height, 0.0, 0.0, light.wavelength_nm / 1000.0)
        optiland_y_mm = float(np.ravel(optic.surfaces.y)[-1])
        assert result.chief_ray_image_points[number][1] == pytest.approx(optiland_y_mm, abs=1e-5)
        # Sized to the light, no lens cuts off a ray.
        assert rays_through(state, number) == rays_through(state, 0)


def test_the_cooke_triplet_is_optilands_f5_lens_doubled():
    state = examples.cooke_triplet()
    assert [lens.part_number for lens in state.lenses] == [
        f"Cooke triplet lens {number}" for number in (1, 2, 3)
    ]
    assert state.lenses[1].is_stop
    assert [light.angle_deg for light in state.fields[:3]] == [0.0, 14.0, 20.0]
    assert {light.diameter_mm for light in state.fields} == {20.0}
    assert state.image_z - state.last_back_z() == pytest.approx(2 * 42.20778)


def test_the_reverse_telephoto_is_scaled_to_50_mm():
    state = examples.reverse_telephoto()
    focal_length = compute_annotations(state).length("efl")
    assert focal_length.end_z_mm - focal_length.start_z_mm == pytest.approx(
        50.0, rel=1e-5
    )  # glass data differ a little
    assert state.image_z - state.lenses[0].z == pytest.approx(5.20936147 * 50.0 / 2.00524, rel=1e-4)


@pytest.mark.parametrize(
    ("plate_deg", "share"), [(90.0, 0.95), (67.5, 0.4775), (45.0, 0.005), (0.0, 0.95)]
)
def test_turning_the_plate_sets_the_power_on_the_card(plate_deg, share):
    """Half-wave plate and polarising cube: the light on the card follows Malus's law at twice the
    plate's angle, between what the cube passes of p (95 %) and of s light (0.5 %)."""
    state = examples.laser_power_control()
    polarisation_plates.set_plate(state, 0, axis_deg=plate_deg)
    card = compute_alignment_card(state)
    assert card.light_share == pytest.approx(share, abs=1e-6)
    assert card.lights[0].share == card.light_share
    # In front of the cube the plate has taken nothing
    in_front = next(
        plane
        for plane in card_planes(state)
        if plane.key.endswith(":0") and plane.key.startswith(str(state.elements[1].element_id))
    )
    assert compute_alignment_card(state, in_front).light_share == pytest.approx(1.0)


def test_the_tunable_lens_moves_the_plane_the_camera_sees_and_not_the_magnification():
    """Fahrbach et al. 2013, traced from the camera to the sample: tuned, only the focus in the
    sample moves, by n f_r^2 P / M^2 for a power P (for thin lenses in contact), magnified 9.0 times
    (8.8 here) whatever the power."""
    model = OpticalModel(empty=True)
    model.new_design_from_example("Light-sheet detection with an ETL, camera to sample")
    state = model.state
    etl = 1
    assert state.elements[etl].part_number == "ETL cover window"
    others = [0, *range(3, len(state.elements))]
    places = [state.elements[index].z for index in others]
    camera_z, start_z = state.source_z, state.image_z
    assert focusing.focus_z(state) == pytest.approx(start_z, abs=0.001)

    focus_mm, magnifications = [], []
    for power_dpt in (10.0, 11.87, 14.0):
        model.set_instrument_inputs(etl, {"power_dpt": power_dpt})
        focus_mm.append(model.autofocus(move_source=False))
        assert state.source_z == camera_z
        assert places == [state.elements[index].z for index in others]
        centre, edge = analysis.trace_fast(state).spots
        assert centre.x.size == edge.x.size == 127  # no light is cut off
        on_camera_mm = state.fields[1].height_y_mm - state.fields[0].height_y_mm
        magnifications.append(on_camera_mm / abs(edge.centroid_y - centre.centroid_y))
        assert edge.rms_radius < 0.61 * 0.52e-3 / 0.3  # inside the Airy disc
    # More power brings the plane nearer the objective
    per_dioptre_mm = (focus_mm[0] - focus_mm[2]) / 4.0
    thin_in_contact_mm = 1.3355 * 100.0**2 / 10.0**2 / 1000.0
    # The offset lens, 9 mm from it, makes the beam wider at the ETL: by 1.1 to 1.15, squared
    assert 1.1**2 < per_dioptre_mm / thin_in_contact_mm < 1.15**2
    assert magnifications == pytest.approx([9.0] * 3, rel=0.03)
    assert np.ptp(magnifications) < 0.005 * 9.0
