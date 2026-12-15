"""Curved mirrors traced unfolded (#373): the physics, and the bench rules.

The physics checks are those of the issue's stage 0, kept: the unfolded mirror
(``mirror_optiland``) against Optiland's own folded mirror; a paraboloid's spot on the axis and
its coma off it against the textbook values; a sphere's spherical aberration against the exact
value; and the first-order values (focal length, f-number) from the paraxial trace. On the
bench: the wavefront's reference sphere (a sphere's RMS wavefront error against its third-order
value), a convex mirror, clipping by the outline, and the rules for setting a mirror.
"""

from __future__ import annotations

import math

import numpy as np
import optiland.backend as be
import pytest
from optiland.optic import Optic

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import fold_mirrors, fold_path, folded_drawing, scene
from raycrafter.core.mirror_optiland import give_curved_mirror
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import (
    ProjectFileError,
    load_project,
    project_from_dict,
    project_to_dict,
    save_project,
)
from raycrafter.core.seidel import compute_seidel
from raycrafter.core.state import (
    BeamField,
    MirrorShape,
    ObjectPoint,
    is_focusing,
    is_thin_insert,
)
from raycrafter.core.zmx_export import save_zmx
from raycrafter.report import build_report_html

RADIUS_MM = 2000.0  # concave (RayCrafter's sign), so f = 1000 mm
FOCAL_LENGTH_MM = RADIUS_MM / 2
APERTURE_MM = 200.0  # f/5
F_NUMBER = FOCAL_LENGTH_MM / APERTURE_MM
WAVELENGTH_UM = 0.55
FIELD_ANGLES_DEG = (0.0, 0.25, 0.5)


# ------------------------------------------------------------------ the bare Optiland systems


def _optic() -> Optic:
    optic = Optic()
    optic.set_aperture("EPD", APERTURE_MM)
    optic.fields.set_type("angle")
    for angle in FIELD_ANGLES_DEG:
        optic.fields.add(y=angle)
    optic.wavelengths.add(WAVELENGTH_UM, is_primary=True)
    return optic


def native_mirror(conic: float) -> Optic:
    """Optiland's own mirror, folded: the light comes back along -z to the focus."""
    optic = _optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1,
        radius=-RADIUS_MM,
        conic=conic,
        material="mirror",
        is_stop=True,
        thickness=-FOCAL_LENGTH_MM,
    )
    optic.surfaces.add(index=2)
    return optic


def unfolded_mirror(conic: float) -> Optic:
    """The same mirror unfolded, as ``optic_builder`` makes it: the light goes on along +z."""
    optic = _optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=-RADIUS_MM, conic=conic, is_stop=True, thickness=FOCAL_LENGTH_MM
    )
    optic.surfaces.add(index=2)
    give_curved_mirror(optic.surfaces.surfaces[1], FOCAL_LENGTH_MM)
    return optic


def traced(optic: Optic, field: float, pupil_x, pupil_y) -> dict[str, np.ndarray]:
    rays = optic.trace_generic(
        0.0, field, np.asarray(pupil_x, float), np.asarray(pupil_y, float), WAVELENGTH_UM
    )
    return {
        name: be.to_numpy(getattr(rays, name)) for name in ("x", "y", "z", "L", "M", "N", "opd")
    }


def pupil_grid(count: int) -> tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(-1, 1, count)
    pupil_x, pupil_y = np.meshgrid(grid, grid)
    inside = pupil_x**2 + pupil_y**2 <= 1
    return pupil_x[inside], pupil_y[inside]


@pytest.mark.parametrize("conic", [-1.0, 0.0])
@pytest.mark.parametrize("field", [0.0, 0.5, 1.0])
def test_unfolded_mirror_traces_the_rays_of_optilands_folded_mirror(conic, field):
    pupil_x, pupil_y = pupil_grid(21)
    native = traced(native_mirror(conic), field, pupil_x, pupil_y)
    unfolded = traced(unfolded_mirror(conic), field, pupil_x, pupil_y)
    for name in ("x", "y", "L", "M", "opd"):
        np.testing.assert_allclose(unfolded[name], native[name], rtol=0, atol=1e-9)
    # Only the direction along the axis is turned over: forward, to the focus at +f.
    np.testing.assert_allclose(unfolded["N"], -native["N"], atol=1e-12)
    np.testing.assert_allclose(unfolded["z"], -native["z"], atol=1e-9)
    assert np.all(unfolded["N"] > 0)


def test_paraxial_values_are_those_of_the_mirror():
    """The unfolded mirror's are those of the real one, read forward; Optiland's folded mirror
    gives the same focal length with the sign of its backward-going light."""
    unfolded, native = unfolded_mirror(-1.0).paraxial, native_mirror(-1.0).paraxial
    assert float(unfolded.f2()) == pytest.approx(FOCAL_LENGTH_MM, abs=1e-9)
    assert float(native.f2()) == pytest.approx(-FOCAL_LENGTH_MM, abs=1e-9)
    assert float(unfolded.FNO()) == pytest.approx(F_NUMBER, abs=1e-12)
    assert float(native.FNO()) == pytest.approx(-F_NUMBER, abs=1e-12)
    assert float(unfolded.XPL()) == pytest.approx(-FOCAL_LENGTH_MM, abs=1e-9)


def test_paraboloid_has_no_spot_on_axis():
    pupil_x, pupil_y = pupil_grid(101)
    rays = traced(unfolded_mirror(-1.0), 0.0, pupil_x, pupil_y)
    rms_um = 1e3 * np.sqrt(np.mean(rays["x"] ** 2 + rays["y"] ** 2))
    assert rms_um < 1e-6


@pytest.mark.parametrize("angle_deg", [0.25, 0.5])
def test_paraboloid_coma_is_the_textbook_value(angle_deg):
    """Stop at the mirror, object at infinity: sagittal coma theta f / (16 N^2), tangential three
    times that (third order; the tangential has a little higher-order coma, 0.35 % at f/5)."""
    optic = unfolded_mirror(-1.0)
    field = angle_deg / FIELD_ANGLES_DEG[-1]
    chief_y = traced(optic, field, [0.0], [0.0])["y"][0]
    tangential_um = 1e3 * (traced(optic, field, [0.0, 0.0], [1.0, -1.0])["y"].mean() - chief_y)
    sagittal_um = 1e3 * (traced(optic, field, [1.0, -1.0], [0.0, 0.0])["y"].mean() - chief_y)
    sagittal_text_um = 1e3 * math.radians(angle_deg) * FOCAL_LENGTH_MM / (16 * F_NUMBER**2)
    assert sagittal_um == pytest.approx(sagittal_text_um, rel=2e-4)
    assert tangential_um == pytest.approx(3 * sagittal_text_um, rel=5e-3)
    assert chief_y == pytest.approx(FOCAL_LENGTH_MM * math.tan(math.radians(angle_deg)), rel=1e-6)


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_sphere_spherical_aberration_is_the_exact_value(fraction):
    """A ray at height h meets the axis R (1 / (2 cos theta) - 1 / 2) in front of the paraxial
    focus, sin theta = h / R."""
    height = fraction * APERTURE_MM / 2
    rays = traced(unfolded_mirror(0.0), 0.0, [0.0], [fraction])
    crossing_mm = FOCAL_LENGTH_MM - rays["y"][0] * rays["N"][0] / rays["M"][0]
    angle = math.asin(height / RADIUS_MM)
    exact_mm = RADIUS_MM * (1 / (2 * math.cos(angle)) - 0.5)
    assert FOCAL_LENGTH_MM - crossing_mm == pytest.approx(exact_mm, abs=1e-8)


# ------------------------------------------------------------------ on the bench


def mirror_bench(conic: float = -1.0, angle_deg: float = 0.0, radius_mm: float = RADIUS_MM):
    """A curved mirror alone, as a telescope's primary: the stop, filled by one beam."""
    model = OpticalModel(empty=True)
    state = model.state
    mirror = fold_mirrors.make_mirror(
        100.0, radius_mm=radius_mm, conic=conic, diameter_mm=APERTURE_MM
    )
    model.insert_elements([mirror])
    state.source_gap_locked = False
    state.source_z = 100.0
    state.image_z = 100.0 + FOCAL_LENGTH_MM
    state.fields = [BeamField(diameter_mm=150.0, angle_deg=angle_deg, wavelength_nm=550.0)]
    model.set_stop(0)
    state.fields_fill_stop = True
    return model


def test_first_order_values_on_the_bench():
    summary = DesignTools(mirror_bench()).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(FOCAL_LENGTH_MM, abs=1e-6)
    assert summary["back_focal_length_mm"] == pytest.approx(FOCAL_LENGTH_MM, abs=1e-6)
    assert summary["f_number"] == pytest.approx(F_NUMBER, abs=1e-6)
    assert summary["spots"][0]["rms_radius_um"] < 1e-3


def test_wavefront_reference_sphere():
    """On the axis a paraboloid is perfect; a sphere's RMS wavefront error at the paraxial focus
    is that of W040 rho^4 with the mean removed, sqrt(4/45) W040, W040 = h^4 / (4 R^3)."""
    perfect = mirror_bench(-1.0).compute_psf()
    assert perfect.rms_wavefront_waves == pytest.approx(0.0, abs=1e-6)
    assert perfect.strehl == pytest.approx(1.0, abs=1e-6)
    sphere = mirror_bench(0.0).compute_psf()
    w040_waves = (APERTURE_MM / 2) ** 4 / (4 * RADIUS_MM**3) / (WAVELENGTH_UM * 1e-3)
    assert sphere.rms_wavefront_waves == pytest.approx(math.sqrt(4 / 45) * w040_waves, rel=0.01)


def test_convex_mirror_diverges():
    model = mirror_bench(0.0, radius_mm=-RADIUS_MM)
    summary = DesignTools(model).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(-FOCAL_LENGTH_MM, abs=1e-6)
    assert model.state.elements[0].usual_name == "Convex mirror f -1000 mm"
    with pytest.raises(ValueError):
        model.autofocus()  # no real focus


def test_autofocus_finds_the_focus():
    model = mirror_bench()
    model.state.image_z += 37.0
    model.autofocus()
    assert model.state.image_z == pytest.approx(100.0 + FOCAL_LENGTH_MM, abs=1e-3)


def test_outline_clips_the_light():
    """A beam wider than the mirror: the outside of it is lost at the face."""
    model = mirror_bench()
    model.set_stop(None)
    model.state.fields = [BeamField(diameter_mm=2 * APERTURE_MM, wavelength_nm=550.0)]
    spot = model.trace_fast().summary
    transmitted = DesignTools(model).get_summary()["spots"][0]["rays_transmitted"]
    assert spot is not None
    total = DesignTools(mirror_bench()).get_summary()["spots"][0]["rays_transmitted"]
    assert 0 < transmitted < total


def test_seidel_is_refused_with_a_curved_mirror():
    result = compute_seidel(mirror_bench().state)
    assert "curved mirror" in result.unavailable_reason


# ------------------------------------------------------------------ rules


def test_a_curved_mirror_is_round_and_at_normal_incidence():
    mirror = fold_mirrors.make_mirror(50.0, radius_mm=300.0)
    assert (mirror.incidence_deg, mirror.shape, mirror.focal_length_mm) == (
        0.0,
        MirrorShape.ROUND,
        150.0,
    )
    assert is_focusing(mirror) and not is_thin_insert(mirror)
    with pytest.raises(ValueError, match="normal incidence"):
        fold_mirrors.make_mirror(50.0, radius_mm=300.0, incidence_deg=45.0)
    with pytest.raises(ValueError, match="round"):
        fold_mirrors.make_mirror(50.0, radius_mm=300.0, shape="rectangle")
    with pytest.raises(ValueError, match="does not reach"):
        fold_mirrors.make_mirror(50.0, radius_mm=10.0, diameter_mm=25.4)
    with pytest.raises(ValueError, match="conic"):
        fold_mirrors.make_mirror(50.0, conic=-1.0)  # flat


def test_set_mirror_makes_it_curved_and_flat_again():
    model = OpticalModel(empty=True)
    model.add_mirror()
    model.set_mirror(0, radius_mm=500.0, conic=-1.0)
    mirror = model.state.elements[0]
    assert (mirror.incidence_deg, mirror.shape, mirror.usual_name) == (
        0.0,
        MirrorShape.ROUND,
        "Parabolic mirror f 250 mm",
    )
    model.set_mirror(0, radius_mm=None)
    assert (mirror.radius_mm, mirror.conic, mirror.incidence_deg) == (None, 0.0, 45.0)
    assert mirror.usual_name == "Fold mirror"


def test_face_sag_is_the_unfolded_face():
    """Concave: the face (as the unfolded path sees it) curves towards +z, to the centre of
    curvature at z + R."""
    mirror = fold_mirrors.make_mirror(0.0, radius_mm=100.0, diameter_mm=50.0)
    assert fold_mirrors.face_sag_mm(mirror, 25.0) == pytest.approx(
        100.0 - math.sqrt(100**2 - 25**2)
    )
    z, y = fold_mirrors.face_profile_mm(mirror)
    assert y[0] == -25.0 and y[-1] == 25.0 and z.min() == pytest.approx(0.0)


# ------------------------------------------------------------------ files


def test_project_file_round_trip(tmp_path):
    model = mirror_bench(conic=-1.2)
    model.add_mirror()  # and a flat fold mirror behind it
    path = tmp_path / "primary.raycrafter"
    save_project(model.state, path)
    loaded = load_project(path)
    assert loaded.elements == model.state.elements
    curved = loaded.elements[0]
    assert (curved.radius_mm, curved.conic, curved.is_stop) == (RADIUS_MM, -1.2, True)
    assert loaded.elements[1].radius_mm is None


def test_a_file_without_the_mirror_keys_has_a_flat_mirror():
    """Files written before #373 have no radius_mm or conic: their mirrors are flat."""
    model = OpticalModel(empty=True)
    model.add_mirror()
    data = project_to_dict(model.state)
    for key in ("radius_mm", "conic"):
        del data["elements"][0][key]
    mirror = project_from_dict(data).elements[0]
    assert (mirror.radius_mm, mirror.conic) == (None, 0.0)


def test_a_flat_mirror_as_the_stop_is_refused_in_a_file():
    model = mirror_bench(conic=0.0)
    data = project_to_dict(model.state)
    data["elements"][0]["radius_mm"] = None
    data["elements"][0]["incidence_deg"] = 45.0
    with pytest.raises(ProjectFileError, match="fold mirror as its stop"):
        project_from_dict(data)


# ------------------------------------------------------------------ scripts and agents


def test_bench_and_tools_make_and_set_a_curved_mirror():
    bench = Bench(empty=True)
    mirror = bench.add_mirror(z_mm=200.0, radius_mm=800.0, conic=-1.0, diameter_mm=100.0)
    assert (mirror.kind, mirror.focal_length_mm, mirror.radius_mm, mirror.conic) == (
        "curved_mirror",
        400.0,
        800.0,
        -1.0,
    )
    assert (mirror.incidence_deg, mirror.shape) == (0.0, "round")
    flat = bench.set_mirror(mirror.index, radius_mm=0.0)
    assert (flat.kind, flat.radius_mm, flat.incidence_deg) == ("fold_mirror", None, 45.0)
    tools = DesignTools(OpticalModel(empty=True))
    tools.add_mirror(radius_mm=-500.0)
    element = tools.get_design()["elements"][0]
    assert (element["type"], element["focal_length_mm"]) == ("curved_mirror", -250.0)
    with pytest.raises(ValueError, match="normal incidence"):
        tools.set_mirror(0, incidence_deg=30.0)


# ------------------------------------------------------------------ drawings


def test_the_folded_drawing_and_the_3d_scene_turn_the_light_back_off_the_real_face():
    """The rays meet the real face (in front of the vertex for a concave mirror) and come back
    along the axis; the folded drawing draws the face there too."""
    model = mirror_bench()
    state = model.state
    mirror = state.elements[0]
    paths = model.trace_fast().paths[0]
    in_space = scene.rays_in_space(state, fold_path.legs(state), paths)
    row = state.surface_range(0)[0]
    rim_height = 0.5 * APERTURE_MM
    hit_heights = np.hypot(in_space.x[row], in_space.y[row])
    real_face_z = mirror.z - fold_mirrors.face_sag_mm(mirror, hit_heights)
    np.testing.assert_allclose(in_space.z[row], real_face_z, atol=1e-9)
    assert np.nanmax(in_space.z[-1]) == pytest.approx(mirror.z - FOCAL_LENGTH_MM, abs=1e-6)

    drawing = folded_drawing.folded_drawing(state, [paths])
    face_z, face_y = drawing.elements[0].lines[0]
    assert face_z.min() == pytest.approx(mirror.z - fold_mirrors.face_sag_mm(mirror, rim_height))
    assert face_z.max() == pytest.approx(mirror.z)
    mirror_object = next(each for each in scene.build_scene(state).objects if each.kind == "mirror")
    assert mirror_object.meshes[0].vertices[:, 2].min() == pytest.approx(face_z.min())


def test_the_report_draws_a_curved_mirror_as_the_stop():
    html = build_report_html(mirror_bench())
    assert "curved mirror" in html


def test_a_curved_mirror_is_refused_by_the_zmx_export_with_a_clear_message(tmp_path):
    with pytest.raises(ValueError, match="curved: a ZMX file of a curved mirror cannot be written"):
        save_zmx(mirror_bench().state, str(tmp_path / "mirror.zmx"))
    assert not (tmp_path / "mirror.zmx").exists()


def test_an_object_at_the_centre_of_curvature_is_imaged_onto_itself_turned_round():
    """A sphere images its centre of curvature onto itself, perfectly and at magnification -1:
    unfolded, the image is 2 R behind the mirror."""
    model = mirror_bench(conic=0.0)
    model.set_finite_object(True)
    state = model.state
    state.source_z = state.elements[0].z - RADIUS_MM
    state.fields = [ObjectPoint(0.0, 0.0, 0.01, 550.0), ObjectPoint(0.0, 20.0, 0.01, 550.0)]
    model.autofocus()
    assert state.image_z == pytest.approx(state.elements[0].z + RADIUS_MM, abs=1e-6)
    spots = DesignTools(model).get_summary()["spots"]
    assert spots[0]["rms_radius_um"] < 1e-6
    assert spots[1]["chief_ray_image_mm"] == pytest.approx([0.0, -20.0], abs=1e-9)
