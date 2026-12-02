"""A curved image surface (#191), against geometry worked out by hand."""

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import OpticalModel, analysis
from raycrafter.core.beam_crossing import compute_beam_crossing
from raycrafter.core.image_surface import image_sag_mm, set_image_radius
from raycrafter.core.project_file import load_project, save_project
from raycrafter.core.scene import build_scene
from raycrafter.report.figures import draw_ray_diagram

FOCAL_MM = 100.0
BEAM_MM = 4.0
ANGLE_DEG = 8.0


def ideal_lens(angle_deg: float = ANGLE_DEG) -> OpticalModel:
    """An ideal 100 mm lens at the source plane, its image in the focal plane."""
    model = OpticalModel()
    model.state.elements.clear()
    model.insert_element(model.make_paraxial_lens(FOCAL_MM, z=100.0))
    model.state.source_z = 100.0
    model.state.image_z = 100.0 + FOCAL_MM
    model.set_field_value(0, "diameter_mm", BEAM_MM)
    model.set_field_value(0, "angle_deg", angle_deg)
    return model


def height_on_sphere(radius_mm: float) -> float:
    """Where the chief ray, y = (f + sag(y)) tan(angle), meets the sphere."""
    slope = math.tan(math.radians(ANGLE_DEG))
    y = FOCAL_MM * slope
    for _ in range(50):
        y = (FOCAL_MM + float(image_sag_mm(radius_mm, 0.0, y))) * slope
    return y


def test_sag_of_a_sphere_in_both_directions():
    assert image_sag_mm(50.0, 30.0, 0.0) == pytest.approx(10.0)
    assert image_sag_mm(-50.0, 0.0, 30.0) == pytest.approx(-10.0)
    assert image_sag_mm(math.inf, 3.0, 4.0) == 0.0


@pytest.mark.parametrize("radius_mm", [-120.0, 150.0])
def test_the_spot_is_where_and_as_large_as_a_sphere_makes_it(radius_mm):
    model = ideal_lens()
    sharp = analysis.trace_spot(model.state)

    set_image_radius(model.state, radius_mm)
    spot = analysis.trace_spot(model.state)

    y = height_on_sphere(radius_mm)
    sag = float(image_sag_mm(radius_mm, 0.0, y))
    # A cone from the lens, as wide as the beam, cut at |sag| from its tip: a uniform disc of
    # that fraction of the beam, whose RMS radius is its radius over root 2.
    blur_rms = BEAM_MM / 2 * abs(sag) / FOCAL_MM / math.sqrt(2)
    assert sharp.rms_radius < 1e-9
    assert spot.centroid_y == pytest.approx(y, rel=1e-3)
    assert spot.rms_radius == pytest.approx(blur_rms, rel=0.05)


def test_through_focus_moves_the_surface_with_its_shape():
    model = ideal_lens()
    set_image_radius(model.state, -120.0)
    spot = analysis.trace_spot(model.state)

    moved = float(analysis.rms_through_focus(spot, [0.5])[0])
    model.state.image_z += 0.5

    assert moved == pytest.approx(analysis.trace_spot(model.state).rms_radius, rel=0.01)


def test_where_beams_cross_is_about_planes_not_the_curved_image():
    model = OpticalModel()
    model.state.elements.clear()
    model.insert_element(model.make_paraxial_lens(100.0, z=100.0))
    model.insert_element(model.make_paraxial_lens(100.0, z=300.0))
    model.state.source_z = 0.0
    model.state.image_z = 420.0
    model.set_field_value(0, "diameter_mm", 2.0)
    model.add_field()
    model.set_field_value(1, "angle_deg", 3.0)
    flat = compute_beam_crossing(model.state)

    set_image_radius(model.state, -60.0)
    curved = compute_beam_crossing(model.state)

    assert not flat.unavailable_reason and not curved.unavailable_reason
    assert np.allclose(curved.centre_at(420.0), flat.centre_at(420.0), atol=1e-6)


@pytest.mark.parametrize("radius_mm", [0.5, -0.1, math.nan])
def test_a_radius_too_small_is_refused_and_changes_nothing(radius_mm):
    model = ideal_lens()
    with pytest.raises(ValueError, match="radius"):
        set_image_radius(model.state, radius_mm)
    assert math.isinf(model.state.image_radius_mm)


@pytest.mark.parametrize("radius_mm", [-113.236, None])
def test_the_radius_is_kept_in_the_project_file(tmp_path, radius_mm):
    model = ideal_lens()
    set_image_radius(model.state, radius_mm)
    path = tmp_path / "curved.raycrafter"

    save_project(model.state, str(path))

    expected = math.inf if radius_mm is None else radius_mm
    assert load_project(str(path)).image_radius_mm == expected


@pytest.mark.parametrize("fold", [False, True])
def test_zmx_export_and_import_keep_the_radius_also_behind_a_mirror(tmp_path, fold):
    model = OpticalModel()
    model.state.elements.clear()
    model.add_lens("AC254-100-A")
    if fold:
        model.add_mirror()
    model.state.image_z = model.state.last_back_z() + 100.0
    set_image_radius(model.state, -80.0)
    path = tmp_path / "curved.zmx"

    model.save_zmx(str(path))
    other = OpticalModel()
    other.load_zmx(str(path))

    assert other.state.image_radius_mm == pytest.approx(-80.0)
    assert len(other.state.elements) == len(model.state.elements)


def test_scripts_set_and_read_the_radius():
    bench = Bench()
    bench.set_image_radius(-120.0)
    assert bench.image_radius_mm == -120.0
    assert bench.state().image_radius_mm == -120.0
    with pytest.raises(ValueError, match="radius"):
        bench.set_image_radius(0.2)
    bench.set_image_radius(None)
    assert math.isinf(bench.image_radius_mm)


@pytest.mark.parametrize("radius_mm", [-80.0, math.inf])
def test_the_drawings_follow_the_surface(radius_mm):
    model = ideal_lens()
    model.set_image_radius(radius_mm)

    image = next(each for each in build_scene(model.state).objects if each.name == "image")
    z = image.meshes[0].vertices[:, 2]
    axes = draw_ray_diagram(model.state, analysis.trace_fast(model.state)).axes[0]

    if math.isinf(radius_mm):
        assert np.ptp(z) == 0.0
    else:
        assert z.min() < model.state.image_z - 0.5
        assert any(
            len(line.get_xdata()) > 2 and np.isclose(max(line.get_xdata()), model.state.image_z)
            for line in axes.lines
        )


def test_a_heavily_cut_beam_traced_again_stays_on_the_curved_image():
    model = OpticalModel()
    model.state.elements.clear()
    model.insert_element(model.make_aperture(z=150.0, diameter_mm=0.3))
    model.insert_element(model.make_paraxial_lens(FOCAL_MM, z=200.0))
    model.state.source_z = 100.0
    model.state.image_z = 200.0 + FOCAL_MM
    model.set_field_value(0, "diameter_mm", BEAM_MM)
    set_image_radius(model.state, -120.0)

    spot = analysis.trace_spot(model.state)

    assert spot.pattern_rays_through < spot.position_x.size  # it was traced again
    assert spot.image_radius_mm == -120.0
