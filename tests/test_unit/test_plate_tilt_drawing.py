"""Tilted plates (#425) drawn and kept clear: the side view's section and faint far rims, the
reach of a tilted rim towards its neighbours, the 3D scene, STEP export and scripting."""

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import gaps, scene
from raycrafter.core.element_drawing import lens_outline
from raycrafter.core.model import OpticalModel
from raycrafter.core.plate_tilt import plate_section, rim_reach_mm, set_plate_tilt

DIAMETER_MM = 25.0
THICKNESS_MM = 2.0
PLATE_Z = 50.0


def plate_bench(neighbour_gap_mm: float | None = None) -> OpticalModel:
    """A 25 mm window 2 mm thick, and if asked a second one that far behind it."""
    model = OpticalModel(empty=True)
    model.insert_element(
        model.make_window(diameter_mm=DIAMETER_MM, thickness_mm=THICKNESS_MM, z=PLATE_Z)
    )
    if neighbour_gap_mm is not None:
        back_z = PLATE_Z + THICKNESS_MM + neighbour_gap_mm
        model.insert_element(
            model.make_window(diameter_mm=DIAMETER_MM, thickness_mm=THICKNESS_MM, z=back_z)
        )
    model.state.image_z = PLATE_Z + 100.0
    return model


def tilted(model: OpticalModel, tilt_x_deg: float, tilt_y_deg: float):
    set_plate_tilt(model.state, 0, tilt_x_deg, tilt_y_deg)
    return model.state.elements[0]


def test_a_rim_reaches_as_far_as_the_turned_corner():
    plate = tilted(plate_bench(), 30.0, 0.0)
    radius, half = DIAMETER_MM / 2, THICKNESS_MM / 2
    angle = math.radians(30.0)
    # The back face's rim corner, turned about the centre, against the back vertex's plane
    corner_z = radius * math.sin(angle) + half * math.cos(angle)
    assert rim_reach_mm(plate) == pytest.approx(corner_z - half)
    # Within 5 mm of the axis: the back face's point (rho, half) turned to y = 5 mm reaches
    # furthest; its z beyond the back vertex's plane
    rho = (5.0 + half * math.sin(angle)) / math.cos(angle)
    assert rho * math.cos(angle) - half * math.sin(angle) == pytest.approx(5.0)
    assert rim_reach_mm(plate, height_mm=5.0) == pytest.approx(
        rho * math.sin(angle) + half * math.cos(angle) - half
    )
    assert rim_reach_mm(plate_bench().state.elements[0]) == 0.0  # untilted


def test_a_plate_tilted_about_x_is_drawn_as_a_slanted_slab_with_no_faint_rims():
    plate = tilted(plate_bench(), 30.0, 0.0)
    outline = lens_outline(plate)
    z_values, y_values = outline.bodies[0]
    centre_z = PLATE_Z + THICKNESS_MM / 2
    assert (z_values.min() + z_values.max()) / 2 == pytest.approx(centre_z, abs=1e-9)
    assert z_values.max() - centre_z == pytest.approx(rim_reach_mm(plate) + THICKNESS_MM / 2)
    assert y_values.max() == pytest.approx(
        DIAMETER_MM / 2 * math.cos(math.radians(30.0))
        + THICKNESS_MM / 2 * math.sin(math.radians(30.0))
    )
    assert outline.faint_lines == []


def test_a_plate_tilted_about_y_has_its_far_rims_faint():
    plate = tilted(plate_bench(), 0.0, 30.0)
    section = plate_section(plate)
    body_z = section.body[0]
    thick_mm = THICKNESS_MM / math.cos(math.radians(30.0))  # the cut through the centre
    assert body_z.max() - body_z.min() == pytest.approx(thick_mm)
    assert len(section.near_rims) == len(section.far_rims) == 2
    outline = lens_outline(plate)
    assert len(outline.faint_lines) == 2
    near_mean_z = np.mean(np.concatenate([z for z, _ in section.near_rims]))
    far_mean_z = np.mean(np.concatenate([z for z, _ in section.far_rims]))
    assert near_mean_z != pytest.approx(far_mean_z)  # the near and far halves lean apart


@pytest.mark.parametrize("tilt", [(40.0, 0.0), (0.0, -40.0)])
def test_a_tilted_rim_keeps_its_neighbour_away(tilt):
    roomy = plate_bench(neighbour_gap_mm=20.0)
    plate = tilted(roomy, *tilt)
    left, right = roomy.state.elements
    reach = rim_reach_mm(plate, DIAMETER_MM / 2)
    # How much nearer than the vertex gap the faces come: the rim's reach
    assert gaps.closest_sag_difference_mm(left, right) == pytest.approx(-reach, abs=1e-6)

    cramped = plate_bench(neighbour_gap_mm=1.0)
    with pytest.raises(ValueError, match="no room"):
        set_plate_tilt(cramped.state, 0, *tilt)
    assert cramped.state.elements[0].tilt_x_deg == cramped.state.elements[0].tilt_y_deg == 0.0


def test_the_3d_scene_turns_the_plate_about_its_centre():
    plate = tilted(plate_bench(), 0.0, 30.0)
    drawn = scene.lens_object(plate)
    vertices = np.concatenate([mesh.vertices for mesh in drawn.meshes])
    centre_z = PLATE_Z + THICKNESS_MM / 2
    assert np.mean(vertices[:, 2]) == pytest.approx(centre_z, abs=1e-6)
    # Tilted about y, the rim at +x moves along z, by r sin 30 at most (plus the half thickness)
    assert vertices[:, 2].max() - centre_z == pytest.approx(
        DIAMETER_MM / 2 * 0.5 + THICKNESS_MM / 2 * math.cos(math.radians(30.0)), rel=1e-3
    )
    assert np.abs(vertices[:, 0]).max() < DIAMETER_MM / 2 * math.cos(math.radians(30.0)) + 1.0


def test_a_script_tilts_a_window_and_reads_the_tilt_back():
    bench = Bench(empty=True)
    bench.add_window(front_z_mm=50.0, diameter_mm=25.0, thickness_mm=1.0)
    bench.set_plate_tilt(0, -20.0, axis="x")
    assert (bench.elements[0].tilt_x_deg, bench.elements[0].tilt_y_deg) == (-20.0, 0.0)
    with pytest.raises(ValueError, match="axis"):
        bench.set_plate_tilt(0, 10.0, axis="z")
    bench.set_plate_tilt(0, 0.0)
    assert bench.elements[0].tilt_x_deg == 0.0


def test_a_narrower_neighbour_is_kept_clear_of_the_face_beyond_its_rim():
    """Tilted 45 deg, a 25 mm plate's face reaches past a 6 mm neighbour's rim: the point of it
    within 3 mm of the axis that reaches furthest is (3 + 1 sin 45) / cos 45 along the face."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_window(diameter_mm=25.0, thickness_mm=2.0, z=PLATE_Z))
    model.insert_element(model.make_window(diameter_mm=6.0, thickness_mm=1.0, z=PLATE_Z + 4.5))
    model.state.image_z = PLATE_Z + 100.0
    angle = math.radians(45.0)
    along_face_mm = (3.0 + 1.0 * math.sin(angle)) / math.cos(angle)
    reach_mm = along_face_mm * math.sin(angle) - 1.0 * (1.0 - math.cos(angle))
    assert reach_mm == pytest.approx(3.41, abs=0.01)
    with pytest.raises(ValueError, match="no room"):  # 2.5 mm of gap, 3.41 mm of reach
        set_plate_tilt(model.state, 0, 45.0, 0.0)
    plate, neighbour = model.state.elements
    plate.tilt_x_deg = 45.0
    assert rim_reach_mm(plate, neighbour.semi_aperture) == pytest.approx(reach_mm)


def test_a_rectangular_plate_is_not_tilted_yet():
    model = plate_bench()
    model.state.elements[0].rectangle_mm = (30.0, 10.0)
    with pytest.raises(ValueError, match="round plate"):
        set_plate_tilt(model.state, 0, 10.0, 0.0)


def test_a_window_keeps_its_tilt_when_its_settings_change():
    model = plate_bench()
    set_plate_tilt(model.state, 0, 30.0, 0.0)
    model.set_window(0, coating=model.state.elements[0].window.coating, thickness_mm=3.0)
    window = model.state.elements[0]
    assert (window.tilt_x_deg, window.window.thickness_mm) == (30.0, 3.0)


def test_turning_a_plate_round_reverses_its_lean_about_x():
    model = plate_bench()
    set_plate_tilt(model.state, 0, 30.0, 0.0)
    model.flip_lens(0)
    assert model.state.elements[0].tilt_x_deg == -30.0
    set_plate_tilt(model.state, 0, 0.0, 20.0)
    model.flip_lens(0)
    assert model.state.elements[0].tilt_y_deg == 20.0  # the turn is about y: unchanged
