"""A curved image surface (#191), against geometry worked out by hand."""

import math
import warnings

import numpy as np
import pytest
from optiland.fileio.zemax import save_zemax_file

from raycrafter.core import OpticalModel, analysis
from raycrafter.core.beam_crossing import compute_beam_crossing
from raycrafter.core.image_surface import ImageShape, image_sag_mm, image_shape, set_image_radius
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import load_project, save_project
from raycrafter.core.scene import build_scene
from raycrafter.report.ray_diagram_figures import draw_ray_diagram
from tests.act508 import act508_bench, act508_model

FOCAL_MM = 100.0
BEAM_MM = 4.0
ANGLE_DEG = 8.0


def bowl(radius_mm: float) -> ImageShape:
    return ImageShape(radius_mm, radius_mm)


def ideal_lens(angle_deg: float = ANGLE_DEG) -> OpticalModel:
    """An ideal 100 mm lens at the source plane, its image in the focal plane."""
    model = act508_model()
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
        y = (FOCAL_MM + float(image_sag_mm(bowl(radius_mm), 0.0, y))) * slope
    return y


def test_sag_of_a_sphere_in_both_directions():
    assert image_sag_mm(bowl(50.0), 30.0, 0.0) == pytest.approx(10.0)
    assert image_sag_mm(bowl(-50.0), 0.0, 30.0) == pytest.approx(-10.0)
    assert image_sag_mm(bowl(math.inf), 3.0, 4.0) == 0.0


@pytest.mark.parametrize("radius_mm", [-120.0, 150.0])
def test_the_spot_is_where_and_as_large_as_a_sphere_makes_it(radius_mm):
    model = ideal_lens()
    sharp = analysis.trace_spot(model.state)

    set_image_radius(model.state, radius_mm)
    spot = analysis.trace_spot(model.state)

    y = height_on_sphere(radius_mm)
    sag = float(image_sag_mm(bowl(radius_mm), 0.0, y))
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
    model = act508_model()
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
    assert math.isinf(model.state.image_tangential_radius_mm)


@pytest.mark.parametrize("radius_mm", [-113.236, None])
def test_the_radius_is_kept_in_the_project_file(tmp_path, radius_mm):
    model = ideal_lens()
    set_image_radius(model.state, radius_mm)
    path = tmp_path / "curved.raycrafter"

    save_project(model.state, str(path))

    expected = math.inf if radius_mm is None else radius_mm
    assert load_project(str(path)).image_tangential_radius_mm == expected


@pytest.mark.parametrize("fold", [False, True])
def test_zmx_export_and_import_keep_the_radius_also_behind_a_mirror(tmp_path, fold):
    model = act508_model()
    model.state.elements.clear()
    model.add_lens("AC254-100-A")
    if fold:
        model.add_mirror()
    model.state.image_z = model.state.last_back_z() + 100.0
    set_image_radius(model.state, -80.0)
    path = tmp_path / "curved.zmx"

    model.save_zmx(str(path))
    other = act508_model()
    other.load_zmx(str(path))

    assert other.state.image_tangential_radius_mm == pytest.approx(-80.0)
    assert len(other.state.elements) == len(model.state.elements)


def test_scripts_set_and_read_the_radius():
    bench = act508_bench()
    bench.set_image_radius(-120.0)
    assert bench.image_tangential_radius_mm == -120.0
    assert bench.state().image_tangential_radius_mm == -120.0
    with pytest.raises(ValueError, match="radius"):
        bench.set_image_radius(0.2)
    bench.set_image_radius(None)
    assert math.isinf(bench.image_tangential_radius_mm)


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
    model = act508_model()
    model.state.elements.clear()
    model.insert_element(model.make_aperture(z=150.0, diameter_mm=0.3))
    model.insert_element(model.make_paraxial_lens(FOCAL_MM, z=200.0))
    model.state.source_z = 100.0
    model.state.image_z = 200.0 + FOCAL_MM
    model.set_field_value(0, "diameter_mm", BEAM_MM)
    set_image_radius(model.state, -120.0)

    spot = analysis.trace_spot(model.state)

    assert spot.pattern_rays_through < spot.x.size  # it was traced again
    assert spot.image_shape == bowl(-120.0)


# ------------------------------------------------------------- separate radii: a toroid

TOROIDS = [(-120.0, -60.0), (-100.0, math.inf), (math.inf, -100.0), (80.0, -150.0)]


def test_one_radius_makes_a_bowl_and_two_a_toroid():
    model = ideal_lens()
    set_image_radius(model.state, -80.0)
    assert image_shape(model.state) == bowl(-80.0)
    set_image_radius(model.state, -80.0, 0.0)
    assert image_shape(model.state) == ImageShape(-80.0, math.inf)
    with pytest.raises(ValueError, match="radius"):
        set_image_radius(model.state, -70.0, 0.5)
    assert image_shape(model.state) == ImageShape(-80.0, math.inf)


def test_sag_of_a_toroid():
    shape = ImageShape(100.0, 50.0)
    assert image_sag_mm(shape, 30.0, 0.0) == pytest.approx(10.0)  # the sagittal circle
    assert image_sag_mm(shape, 0.0, 60.0) == pytest.approx(20.0)  # the tangential circle
    assert image_sag_mm(ImageShape(math.inf, 50.0), 30.0, 7.0) == pytest.approx(10.0)
    assert image_sag_mm(ImageShape(100.0, math.inf), 7.0, 60.0) == pytest.approx(20.0)
    # With both radii all but equal it is all but the sphere.
    nearly = image_sag_mm(ImageShape(100.0, 100.0 + 1e-9), 20.0, 30.0)
    assert nearly == pytest.approx(float(image_sag_mm(bowl(100.0), 20.0, 30.0)))


@pytest.mark.parametrize("radii", TOROIDS)
def test_optiland_traces_onto_the_toroid_that_the_sag_describes(radii):
    model = ideal_lens()
    set_image_radius(model.state, *radii)

    spot = analysis.trace_spot(model.state)
    flat = analysis.trace_spot(ideal_lens().state)

    # Each ray, carried back along itself from where Optiland put it on the toroid to the
    # vertex plane, is where it is on the flat image.
    sag = image_sag_mm(ImageShape(*radii), spot.position_x, spot.position_y)
    back_x = spot.position_x - spot.slope_x * sag
    back_y = spot.position_y - spot.slope_y * sag
    assert np.allclose(back_x, flat.position_x, atol=1e-7)
    assert np.allclose(back_y, flat.position_y, atol=1e-7)


@pytest.mark.parametrize("radii", TOROIDS)
def test_through_focus_moves_a_toroid_with_its_shape(radii):
    model = ideal_lens()
    set_image_radius(model.state, *radii)
    spot = analysis.trace_spot(model.state)

    moved = float(analysis.rms_through_focus(spot, [0.5])[0])
    model.state.image_z += 0.5

    assert moved == pytest.approx(analysis.trace_spot(model.state).rms_radius, rel=1e-3)


def test_each_fan_focuses_by_its_own_radius():
    """On axis a perfect lens focuses at the vertex whatever the radii; off axis in y only
    the tangential radius bends the surface under the beam."""
    model = ideal_lens()
    set_image_radius(model.state, math.inf, -120.0)
    cylinder = analysis.trace_spot(model.state)
    flat = analysis.trace_spot(ideal_lens().state)

    assert cylinder.centroid_y == pytest.approx(flat.centroid_y, abs=1e-6)
    assert cylinder.rms_radius < 1e-3


@pytest.mark.parametrize("radii", TOROIDS)
def test_a_toroid_is_kept_in_the_project_file(tmp_path, radii):
    model = ideal_lens()
    set_image_radius(model.state, *radii)
    path = tmp_path / "toroid.raycrafter"

    save_project(model.state, str(path))

    assert image_shape(load_project(str(path))) == ImageShape(*radii)


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("radii", TOROIDS)
def test_zmx_export_and_import_keep_a_toroid(tmp_path, radii, fold):
    model = act508_model()
    model.state.elements.clear()
    model.add_lens("AC254-100-A")
    if fold:
        model.add_mirror()
    model.state.image_z = model.state.last_back_z() + 100.0
    set_image_radius(model.state, *radii)
    path = tmp_path / "toroid.zmx"

    model.save_zmx(str(path))
    other = act508_model()
    other.load_zmx(str(path))

    assert image_shape(other.state) == pytest.approx(radii)

    # As Zemax has it: the radius of rotation in PARM 1, as a radius (after one mirror the
    # signs in the file are the other way round).
    image = path.read_text().split("SURF ")[-1]
    assert "TYPE TOROIDAL" in image
    parameter = float(image.split("PARM 1 ")[1].split()[0])
    written = 0.0 if math.isinf(radii[1]) else radii[1] * (-1 if fold else 1)
    assert parameter == pytest.approx(written)


def test_optiland_still_needs_the_toroid_workaround(tmp_path):
    """Fails once Optiland writes PARM 1 as a radius (its PR 1181): delete ``zmx_toroid``."""
    optic = build_optic(ideal_lens().state)
    optic.surfaces.add(
        index=len(optic.surfaces.surfaces), surface_type="toroidal", radius_x=-50.0, radius_y=-80.0
    )
    path = tmp_path / "optiland.zmx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        save_zemax_file(optic, str(path))

    toroid = path.read_text().split("TYPE TOROIDAL")[1]
    assert float(toroid.split("PARM 1 ")[1].split()[0]) == pytest.approx(1.0 / -50.0)


def test_a_toroid_is_drawn_in_3d_with_both_radii():
    model = ideal_lens()
    model.set_image_radius(-80.0, -40.0)

    image = next(each for each in build_scene(model.state).objects if each.name == "image")
    x, y, z = image.meshes[0].vertices.T

    expected = model.state.image_z + image_sag_mm(ImageShape(-80.0, -40.0), x, y)
    assert np.allclose(z, expected)
    assert np.ptp(z) > 0.5


@pytest.mark.parametrize("kind", ["round", "rectangle"])
@pytest.mark.parametrize("radii", [(-60.0, -60.0), (80.0, math.inf), (6.0, 6.0)])
def test_the_detector_is_drawn_on_the_curved_image(kind, radii):
    model = ideal_lens()
    set_image_radius(model.state, *radii)
    model.set_detector(shape=kind)
    state = model.state
    shape = image_shape(state)

    detector = next(each for each in build_scene(state).objects if each.name == "detector")
    (mesh,), (outline,) = detector.meshes, detector.lines
    for points in (mesh.vertices, outline):
        assert np.isfinite(points).all()
        sag = image_sag_mm(shape, points[:, 0], points[:, 1])
        assert points[:, 2] == pytest.approx(state.image_z + sag)

    # Every triangle faces the same way, towards the lenses.
    first, second, third = (mesh.vertices[mesh.faces[:, corner]] for corner in range(3))
    assert (np.cross(second - first, third - first)[:, 2] <= 1e-12).all()

    # The ray diagram's bar for the detector lies on the surface too.
    figure = draw_ray_diagram(state, analysis.trace_fast(state))
    bar = next(line for line in figure.axes[0].lines if line.get_linewidth() == 6)
    z, y = bar.get_data()
    assert z == pytest.approx(state.image_z + image_sag_mm(shape, 0.0 * y, y))
