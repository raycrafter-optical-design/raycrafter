"""A conic or aspheric image surface (#195), against closed forms and Optiland's own trace."""

import json
import math
import warnings

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel, analysis
from raycrafter.core.evaluation_plane import cut_off
from raycrafter.core.focus_curves import compute_field_curvature
from raycrafter.core.glass_path import central_ray_path
from raycrafter.core.image_surface import (
    ImageShape,
    image_profile,
    image_sag_mm,
    image_shape,
    on_shifted_image,
    set_image_radius,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import ProjectFileError, load_project, save_project
from raycrafter.core.ray_launch import launch_fields, trace_rays
from raycrafter.core.scene import build_scene
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.telecentricity import compute_incident_angles
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.zmx_import import load_zmx
from tests.act508 import act508_bench, act508_model
from tests.test_unit.test_image_surface import ANGLE_DEG, FOCAL_MM, ideal_lens

# Radius, conic constant and aspheric terms.
CONICS = [(-60.0, -1.0, ()), (45.0, -0.5, ()), (-50.0, 0.8, ()), (40.0, -3.0, ())]
ASPHERES = [
    (-60.0, -1.0, (0.0, 2e-6)),
    (50.0, 0.0, (1e-3, -1e-6, 3e-9)),
    (math.inf, 0.0, (-0.008, 0.0, 1e-9)),
]
SHAPES = CONICS + ASPHERES


def curve(state, shape) -> None:
    radius_mm, conic, coefficients = shape
    set_image_radius(state, radius_mm, conic=conic, aspheric_coefficients=coefficients)


def flat_and_curved_spots(shape):
    """The same rays where they meet a flat image and one of this shape at the same vertex."""
    model = ideal_lens()
    model.set_field_value(0, "diameter_mm", 12.0)
    flat = analysis.trace_spot(model.state)
    curve(model.state, shape)
    return flat, analysis.trace_spot(model.state)


# ------------------------------------------------------------------ where the rays land


@pytest.mark.parametrize("shape", CONICS)
def test_rays_meet_a_conic_where_the_closed_form_says(shape):
    radius_mm, conic, _ = shape
    flat, curved = flat_and_curved_spots(shape)

    # A ray at (x + p t, y + q t) at the height t above the vertex plane is on the conic
    # x^2 + y^2 + (1 + k) z^2 = 2 R z: a quadratic in t, solved by hand here.
    x, y, p, q = flat.position_x, flat.position_y, flat.slope_x, flat.slope_y
    a = p**2 + q**2 + 1.0 + conic
    b = 2.0 * (x * p + y * q - radius_mm)
    c = x**2 + y**2
    t = 2.0 * c / (-b + np.sign(radius_mm) * np.sqrt(b**2 - 4.0 * a * c))

    assert np.max(np.abs(t)) > 1.0
    assert np.allclose(curved.position_x, x + p * t, rtol=0, atol=1e-9)
    assert np.allclose(curved.position_y, y + q * t, rtol=0, atol=1e-9)
    assert np.allclose(image_sag_mm(image_shape_of(shape), curved.position_x, curved.position_y), t)


@pytest.mark.parametrize("shape", ASPHERES)
def test_rays_meet_an_asphere_where_its_sag_is(shape):
    flat, curved = flat_and_curved_spots(shape)
    radius_mm, conic, coefficients = shape
    r = np.hypot(curved.position_x, curved.position_y)
    sag = sum(a * r ** (2 * order) for order, a in enumerate(coefficients, start=1))
    if math.isfinite(radius_mm):
        sag = sag + r**2 / (radius_mm * (1 + np.sqrt(1 - (1 + conic) * (r / radius_mm) ** 2)))

    assert np.max(np.abs(sag)) > 1.0
    along_x, along_y = flat.slope_x * sag, flat.slope_y * sag
    assert np.allclose(curved.position_x, flat.position_x + along_x, rtol=0, atol=1e-9)
    assert np.allclose(curved.position_y, flat.position_y + along_y, rtol=0, atol=1e-9)


def image_shape_of(shape) -> ImageShape:
    radius_mm, conic, coefficients = shape
    return ImageShape(radius_mm, radius_mm, conic, coefficients)


def test_the_chief_ray_meets_a_paraboloid_and_an_ellipsoid_at_these_heights():
    """The chief ray leaves the middle of an ideal lens at 8 degrees, 100 mm from the vertex."""
    slope = math.tan(math.radians(ANGLE_DEG))
    model = ideal_lens()

    # Paraboloid, R = -60: y = (100 - y^2 / 120) slope.
    set_image_radius(model.state, -60.0, conic=-1.0)
    a = slope / 120.0
    height = (-1.0 + math.sqrt(1.0 + 4.0 * a * FOCAL_MM * slope)) / (2.0 * a)
    result = compute_incident_angles(model.state, max_angle_deg=ANGLE_DEG)
    assert result.image_height_mm[-1] == pytest.approx(height, abs=1e-9)
    # Its angle to the surface: the ray's 8 degrees less the slope of the normal, y / 60.
    assert result.angles_deg[0, -1] == pytest.approx(
        ANGLE_DEG + math.degrees(math.atan(-height / 60.0)), abs=1e-6
    )

    # Ellipsoid y^2 / 30^2 + (z - 45)^2 / 45^2 = 1: R = 30^2 / 45 = 20, 1 + k = (30 / 45)^2.
    set_image_radius(model.state, 20.0, conic=(30.0 / 45.0) ** 2 - 1.0)
    a = slope**2 / 900.0 + 1.0 / 2025.0
    b = 2.0 * (100.0 * slope**2 / 900.0 - 45.0 / 2025.0)
    c = (100.0 * slope) ** 2 / 900.0
    z = (-b - math.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)
    result = compute_incident_angles(model.state, max_angle_deg=ANGLE_DEG)
    assert result.image_height_mm[-1] == pytest.approx((100.0 + z) * slope, abs=1e-9)


def test_a_conic_constant_of_zero_is_the_sphere():
    sphere, conic = ideal_lens(), ideal_lens()
    set_image_radius(sphere.state, -80.0)
    set_image_radius(conic.state, -80.0, conic=0.0, aspheric_coefficients=[0.0, 0.0])
    assert image_shape(conic.state) == image_shape(sphere.state)
    first, second = analysis.trace_spot(sphere.state), analysis.trace_spot(conic.state)
    assert np.array_equal(first.position_y, second.position_y)

    # The conic's own solution, for a constant of all but 0, is the sphere's.
    rays = (first.position_x, first.position_y, first.slope_x, first.slope_y, 3.0)
    for one, other in zip(
        on_shifted_image(ImageShape(-80.0, -80.0), *rays),
        on_shifted_image(ImageShape(-80.0, -80.0, 1e-13), *rays),
    ):
        assert np.allclose(one, other, rtol=0, atol=1e-10)


def test_a_paraboloid_is_an_r_squared_term_on_a_flat_radius():
    _, conic = flat_and_curved_spots((-60.0, -1.0, ()))
    _, asphere = flat_and_curved_spots((math.inf, 0.0, (-1.0 / 120.0,)))
    assert np.allclose(conic.position_y, asphere.position_y, rtol=0, atol=1e-9)


def test_terms_of_a_conics_expansion_agree_with_it_to_the_next_order():
    """sag = c r^2 / 2 + q c^3 r^4 / 8 + q^2 c^5 r^6 / 16 + O(r^8), with q = 1 + k."""
    radius_mm, conic = 50.0, -0.4
    c = 1.0 / radius_mm
    # On a sphere of the same radius (q = 1): what the conic's terms differ by.
    terms = (0.0, conic * c**3 / 8.0, ((1.0 + conic) ** 2 - 1.0) * c**5 / 16.0)
    asphere = ImageShape(radius_mm, radius_mm, 0.0, terms)
    ellipsoid = ImageShape(radius_mm, radius_mm, conic)
    heights = np.array([5.0, 10.0])
    apart = np.abs(image_sag_mm(asphere, 0.0, heights) - image_sag_mm(ellipsoid, 0.0, heights))
    expected = 5.0 * (1.0 - (1.0 + conic) ** 3) * c**7 * heights**8 / 128.0
    assert apart == pytest.approx(expected, rel=0.1)
    assert apart[1] / apart[0] == pytest.approx(2.0**8, rel=0.1)

    _, on_asphere = flat_and_curved_spots((radius_mm, 0.0, terms))
    _, on_ellipsoid = flat_and_curved_spots((radius_mm, conic, ()))
    assert np.allclose(on_asphere.position_y, on_ellipsoid.position_y, rtol=0, atol=1e-3)
    assert not np.allclose(on_asphere.position_y, on_ellipsoid.position_y, rtol=0, atol=1e-7)


# ------------------------------------------------------------------ what follows the surface


@pytest.mark.parametrize("offset_mm", [-4.0, 0.5, 3.0])
@pytest.mark.parametrize("shape", SHAPES)
def test_moving_the_image_through_focus_is_building_the_bench_there(shape, offset_mm):
    model = ideal_lens()
    model.set_field_value(0, "diameter_mm", 12.0)
    curve(model.state, shape)
    spot = analysis.trace_spot(model.state)

    x, y, rate_x, rate_y = on_shifted_image(
        spot.image_shape, spot.position_x, spot.position_y, spot.slope_x, spot.slope_y, offset_mm
    )
    model.state.image_z += offset_mm
    there = analysis.trace_spot(model.state)

    assert np.allclose(x, there.position_x, rtol=0, atol=1e-8)
    assert np.allclose(y, there.position_y, rtol=0, atol=1e-8)

    step = 1e-4
    ahead, behind = (
        on_shifted_image(
            spot.image_shape, spot.position_x, spot.position_y, spot.slope_x, spot.slope_y, each
        )
        for each in (offset_mm + step, offset_mm - step)
    )
    assert np.allclose((ahead[1] - behind[1]) / (2 * step), rate_y, rtol=0, atol=1e-5)
    assert np.allclose((ahead[0] - behind[0]) / (2 * step), rate_x, rtol=0, atol=1e-5)


@pytest.mark.parametrize("shape", [CONICS[0], ASPHERES[0], ASPHERES[2]])
def test_autofocus_finds_the_smallest_spot_on_the_surface(shape):
    model = act508_model()
    model.set_field_value(0, "angle_deg", 4.0)
    curve(model.state, shape)
    model.autofocus()
    best = analysis.trace_spot(model.state).rms_radius
    for offset_mm in (-0.02, 0.02):
        model.state.image_z += offset_mm
        assert analysis.trace_spot(model.state).rms_radius > best
        model.state.image_z -= offset_mm


@pytest.mark.parametrize("shape", SHAPES)
def test_field_curvature_is_measured_from_the_surface(shape):
    model = act508_model()
    model.set_field_value(0, "angle_deg", 4.0)
    flat = compute_field_curvature(model.state)
    heights_flat = compute_incident_angles(model.state, 4.0).image_height_mm[-1]
    curve(model.state, shape)
    curved = compute_field_curvature(model.state)
    height = compute_incident_angles(model.state, 4.0).image_height_mm[-1]

    # The foci are where they were; the surface is its sag, at the chief ray, nearer to them.
    sag = float(image_sag_mm(image_shape(model.state), 0.0, height))
    assert abs(sag) > 0.1 and height != heights_flat
    assert curved.tangential_shift[-1] == pytest.approx(flat.tangential_shift[-1] - sag, abs=1e-6)
    assert curved.sagittal_shift[-1] == pytest.approx(flat.sagittal_shift[-1] - sag, abs=1e-6)


@pytest.mark.parametrize("shape", [CONICS[0], ASPHERES[1]])
def test_the_wavefront_is_that_at_the_chief_rays_point(shape):
    """The wavefront's reference is the chief ray's point on the surface, so it is that of a
    flat image plane through the point."""
    model = act508_model()
    model.set_field_value(0, "angle_deg", 4.0)
    light = model.state.selected_field
    curve(model.state, shape)
    (curved,) = trace_wavefronts(model.state, [light], 64)
    height = compute_incident_angles(model.state, 4.0).image_height_mm[-1]
    sag = float(image_sag_mm(image_shape(model.state), 0.0, height))

    set_image_radius(model.state, None)
    model.state.image_z += sag
    (flat,) = trace_wavefronts(model.state, [light], 64)

    assert curved.rms_waves == pytest.approx(flat.rms_waves, rel=2e-3)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_drawings_follow_the_surface(shape):
    model = ideal_lens()
    model.set_detector(shape="round")
    curve(model.state, shape)
    state = model.state
    for name in ("image", "detector"):
        drawn = next(each for each in build_scene(state).objects if each.name == name)
        x, y, z = drawn.meshes[0].vertices.T
        assert np.isfinite(z).all() and np.ptp(z) > 0.1
        assert np.allclose(z, state.image_z + image_sag_mm(image_shape(state), x, y))
    z, y = image_profile(state, 10.0)
    assert z.size > 2 and y.max() == 10.0


def test_a_steep_asphere_is_drawn_only_while_it_is_no_deeper_than_it_is_wide():
    model = ideal_lens()
    curve(model.state, (math.inf, 0.0, (0.0, 0.01)))  # 0.01 r^4 = r at r = 4.64 mm
    z, y = image_profile(model.state, 25.0)
    assert 4.3 < y.max() <= 4.65 and np.ptp(z) < 5.0
    image = next(each for each in build_scene(model.state).objects if each.name == "image")
    assert np.ptp(image.meshes[0].vertices[:, 2]) < 5.0


def test_a_medium_in_front_of_the_source_is_as_long_whatever_the_image():
    """The path from the source plane is found from the image's place, off its vertex here."""
    model = ideal_lens()
    model.state.source_z = 80.0
    model.state.source_medium = "WATER"
    lengths = []
    for radius_mm in (None, -60.0):
        set_image_radius(model.state, radius_mm)
        lengths.append(central_ray_path(model.state).media[0].length_mm)
    assert lengths[0] > 19.0
    assert lengths[1] == pytest.approx(lengths[0], abs=1e-9)


# ------------------------------------------------------------------ the rules


def test_a_toroid_may_not_be_a_conic_and_a_refusal_changes_nothing():
    model = ideal_lens()
    set_image_radius(model.state, -80.0, conic=-1.0)
    before = image_shape(model.state)
    refused = [
        dict(sagittal_radius_mm=-60.0, conic=-1.0),
        dict(sagittal_radius_mm=0.0, aspheric_coefficients=[0.0, 1e-6]),
        dict(conic=math.nan),
        dict(aspheric_coefficients=[math.inf]),
        dict(aspheric_coefficients=[0.0] * 8 + [1e-20]),
    ]
    for settings in refused:
        with pytest.raises(ValueError, match="conic|aspheric"):
            set_image_radius(model.state, -80.0, **settings)
        assert image_shape(model.state) == before


def test_a_flat_radius_has_no_conic_constant_and_a_new_radius_alone_is_a_sphere():
    model = ideal_lens()
    set_image_radius(model.state, None, conic=-1.0)
    assert image_shape(model.state).is_flat and model.state.image_conic == 0.0
    curve(model.state, ASPHERES[0])
    set_image_radius(model.state, -80.0)
    assert image_shape(model.state).is_spherical


def test_an_evaluation_plane_is_flat():
    model = ideal_lens()
    curve(model.state, ASPHERES[0])
    assert image_shape(cut_off(model.state, 150.0)).is_flat


# ------------------------------------------------------------------ files and scripts


@pytest.mark.parametrize("shape", SHAPES)
def test_the_project_file_and_the_link_to_the_window_keep_the_shape(tmp_path, shape):
    model = ideal_lens()
    curve(model.state, shape)
    path = tmp_path / "design.raycrafter"
    save_project(model.state, str(path))
    assert load_project(str(path)) == model.state
    sent = json.loads(json.dumps(state_to_dict(model.state)))
    assert image_shape(state_from_dict(sent)) == image_shape(model.state)


def test_a_project_file_without_the_new_keys_opens_and_a_conic_toroid_is_refused(tmp_path):
    model = ideal_lens()
    set_image_radius(model.state, -80.0, -60.0)
    path = tmp_path / "design.raycrafter"
    save_project(model.state, str(path))
    data = json.loads(path.read_text())
    data["image_conic"] = -1.0
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match="round about the axis"):
        load_project(str(path))
    del data["image_conic"], data["image_aspheric_coefficients"]
    path.write_text(json.dumps(data))
    assert image_shape(load_project(str(path))) == ImageShape(-80.0, -60.0)


def bench_for_zmx() -> OpticalModel:
    model = act508_model()
    model.state.elements.clear()
    model.add_lens("AC254-100-A")
    model.state.image_z = model.state.last_back_z() + 95.0
    model.set_field_value(0, "angle_deg", 5.0)
    model.set_field_value(0, "diameter_mm", 10.0)
    return model


@pytest.mark.parametrize("medium", ["air", "WATER", "N-BK7"])
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("shape", [CONICS[0], CONICS[1], ASPHERES[0], ASPHERES[1], ASPHERES[2]])
def test_zmx_export_and_import_keep_the_shape(tmp_path, shape, fold, medium):
    model = bench_for_zmx()
    if fold:
        model.add_mirror()
    for element in model.state.elements:
        element.medium_after = medium
    curve(model.state, shape)
    path = tmp_path / "image.zmx"
    model.save_zmx(str(path))
    result = load_zmx(str(path), model.catalog)

    read = image_shape(result.state)
    expected = image_shape(model.state)
    assert read.tangential_radius_mm == pytest.approx(expected.tangential_radius_mm, rel=1e-14)
    assert (read.conic, read.aspheric_coefficients) == (
        expected.conic,
        expected.aspheric_coefficients,
    )
    assert result.state.image_medium() == medium
    assert not any("made flat" in note for note in result.notes)
    # In the file the signs are the other way round after one mirror.
    lines = path.read_text().split("SURF ")[-1].splitlines()
    first_term = [float(line.split()[2]) for line in lines if line.split()[:2] == ["PARM", "1"]]
    if shape[2] and shape[2][0] != 0.0:
        assert first_term == [(-1 if fold else 1) * shape[2][0]]


@pytest.mark.parametrize("shape", SHAPES)
def test_optilands_reading_of_the_exported_file_lands_the_rays_in_the_same_places(tmp_path, shape):
    model = bench_for_zmx()
    curve(model.state, shape)
    path = tmp_path / "image.zmx"
    model.save_zmx(str(path))
    pupil_x, pupil_y = np.array([0.0, 0.0, 0.0, 0.7]), np.array([0.0, 1.0, -1.0, 0.3])

    optic = build_optic(model.state)
    (rays,) = launch_fields(model.state, model.state.fields, optic, pupil_x, pupil_y)
    trace_rays(optic, rays)
    with warnings.catch_warnings():  # of Zemax catalogues Optiland does not know
        warnings.simplefilter("ignore")
        read = load_zemax_file(str(path))
    if shape[2]:
        read.surfaces.surfaces[-1].geometry.tol = 1e-12  # Optiland reads it with 1e-6 mm
    wavelength_um = model.state.fields[0].wavelength_nm / 1000.0
    theirs = read.trace_generic(0.0, 1.0, pupil_x, pupil_y, wavelength_um)

    assert np.ptp(np.asarray(rays.z)) > 1e-3
    assert np.allclose(theirs.x, rays.x, rtol=0, atol=1e-9)
    assert np.allclose(theirs.y, rays.y, rtol=0, atol=1e-9)


def test_an_image_with_odd_terms_is_still_made_flat_with_a_note(tmp_path):
    model = bench_for_zmx()
    curve(model.state, ASPHERES[0])
    path = tmp_path / "odd.zmx"
    model.save_zmx(str(path))
    path.write_text(path.read_text().replace("TYPE EVENASPH", "TYPE ODDASPHE"))
    result = load_zmx(str(path), model.catalog)
    assert image_shape(result.state).is_flat
    assert any("made flat" in note for note in result.notes)


def test_scripts_and_agents_set_and_read_the_shape():
    bench = act508_bench()
    bench.set_image_radius(-120.0, conic=-1.0, aspheric_coefficients=(0.0, 2e-7))
    assert (bench.image_conic, bench.image_aspheric_coefficients) == (-1.0, (0.0, 2e-7))
    bench.set_image_radius(-120.0, -60.0)
    assert (bench.image_conic, bench.image_aspheric_coefficients) == (0.0, ())

    tools = DesignTools(act508_model())
    design = tools.set_image_radius(-120.0, conic=-0.5, aspheric_coefficients=[1e-4])
    assert (design["image_conic"], design["image_aspheric_coefficients"]) == (-0.5, [1e-4])
    design = tools.set_image_radius(0.0)
    assert (design["image_conic"], design["image_aspheric_coefficients"]) == (0.0, [])
