"""Curved mirrors traced unfolded (#373): the physics, and the bench rules.

The physics checks are those of the issue's stage 0, kept: the unfolded mirror
(``mirror_optiland``) against Optiland's own folded mirror; a paraboloid's spot on the axis and
its coma off it against the textbook values; a sphere's spherical aberration against the exact
value; and the first-order values (focal length, f-number) from the paraxial trace. On the
bench: the wavefront's reference sphere (a sphere's RMS wavefront error against its third-order
value), a convex mirror, clipping by the outline, and the rules for setting a mirror.

The known problems of #373 fixed since: a mirror in a medium (#382) against Optiland's folded
mirror in water; the reason a mirror is not turned round (#383); clearance of the face's sag
(#384); ray aiming at 2 and 5 degrees against the folded trace (#385); and the Seidel terms
(#381) against the textbook values and Optiland's own sums for the folded mirror.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import optiland.backend as be
import pytest
from optiland.optic import Optic

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import apertures, fold_mirrors, fold_path, folded_drawing, gaps, media, scene
from raycrafter.core.materials import WATER
from raycrafter.core.mirror_optiland import give_curved_mirror
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.project_file import (
    ProjectFileError,
    load_project,
    project_from_dict,
    project_to_dict,
    save_project,
)
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.seidel import compute_seidel
from raycrafter.core.state import (
    BeamField,
    MirrorShape,
    ObjectPoint,
    is_focusing,
    is_thin_insert,
)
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
    for shape in ("rectangle", "ellipse"):  # #385 kept these refused, with the reason (#442)
        with pytest.raises(ValueError, match=r"round for now: .*\(#442\)"):
            fold_mirrors.make_mirror(50.0, radius_mm=300.0, shape=shape)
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


def test_a_file_with_a_flat_mirror_as_the_stop_opens_without_that_role(tmp_path):
    """Before #385 a curved stop mirror made flat stayed the stop, and the file it was saved in
    was refused. It opens now with the role dropped, the fields no longer filling a stop, and a
    note that says so (in the window's status line and the agent tool's result)."""
    model = mirror_bench(conic=0.0)
    data = project_to_dict(model.state)
    data["elements"][0]["radius_mm"] = None
    data["elements"][0]["incidence_deg"] = 45.0
    assert data["elements"][0]["is_stop"] and data["fields_fill_stop"]
    path = tmp_path / "broken.raycrafter"
    path.write_text(json.dumps(data))
    opened = OpticalModel()
    notes = opened.load_project(path)
    mirror = opened.state.elements[0]
    assert (mirror.is_curved, mirror.is_stop, opened.state.fields_fill_stop) == (
        False,
        False,
        False,
    )
    assert len(notes) == 1 and "no longer the stop" in notes[0]
    result = DesignTools(OpticalModel()).load_project(str(path))
    assert result["notes"] == notes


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


# ------------------------------------------------------------------ in a medium (#382)


def _in_water(optic_surfaces_kind: str, conic: float, focal_length_mm: float) -> Optic:
    """The mirror, folded (Optiland's own) or unfolded, with water on both sides of it and
    the image in water too."""
    water = glass(WATER)
    optic = _optic()
    optic.surfaces.add(index=0, thickness=np.inf, material=water)
    if optic_surfaces_kind == "native":
        optic.surfaces.add(
            index=1,
            radius=-RADIUS_MM,
            conic=conic,
            material="mirror",
            is_stop=True,
            thickness=-FOCAL_LENGTH_MM,
        )
    else:
        optic.surfaces.add(
            index=1,
            radius=-RADIUS_MM,
            conic=conic,
            is_stop=True,
            thickness=FOCAL_LENGTH_MM,
            material=water,
        )
        index = float(np.ravel(water.n(WAVELENGTH_UM))[0])
        give_curved_mirror(optic.surfaces.surfaces[1], focal_length_mm, index)
    optic.surfaces.add(index=2, material=water)
    return optic


@pytest.mark.parametrize("conic", [-1.0, 0.0])
def test_a_mirror_in_water_matches_optilands_folded_mirror(conic):
    """The paraxial focus is f behind the mirror, in water as in air; the paraxial values,
    the real rays and their focus are those of Optiland's own mirror in water."""
    native = _in_water("native", conic, FOCAL_LENGTH_MM)
    unfolded = _in_water("unfolded", conic, FOCAL_LENGTH_MM)
    assert float(unfolded.paraxial.f2()) == pytest.approx(FOCAL_LENGTH_MM, abs=1e-9)
    assert float(native.paraxial.f2()) == pytest.approx(-FOCAL_LENGTH_MM, abs=1e-9)
    assert float(unfolded.paraxial.FNO()) == pytest.approx(-float(native.paraxial.FNO()), abs=1e-12)
    assert float(unfolded.paraxial.XPL()) == pytest.approx(-float(native.paraxial.XPL()), abs=1e-9)
    pupil_x, pupil_y = pupil_grid(15)
    for field in (0.0, 1.0):
        native_rays = traced(native, field, pupil_x, pupil_y)
        unfolded_rays = traced(unfolded, field, pupil_x, pupil_y)
        for name in ("x", "y", "L", "M", "opd"):
            np.testing.assert_allclose(unfolded_rays[name], native_rays[name], rtol=0, atol=1e-9)
    # The real rays focus where the paraxial ones do (the paraboloid exactly).
    rays = traced(unfolded, 0.0, [0.0, 0.0], [1e-3, 1.0])
    crossings_mm = FOCAL_LENGTH_MM - rays["y"] * rays["N"] / rays["M"]
    assert crossings_mm[0] == pytest.approx(FOCAL_LENGTH_MM, abs=1e-5)
    if conic == -1.0:
        assert crossings_mm[1] == pytest.approx(FOCAL_LENGTH_MM, abs=1e-9)


def test_on_the_bench_a_mirror_in_water_focuses_f_behind_it():
    """Before #382 the paraxial focus was n f behind the mirror (1335 mm)."""
    model = mirror_bench()
    model.set_gap_medium(-1, WATER)
    assert model.state.elements[0].medium_after == WATER  # the gap behind it is joined
    summary = DesignTools(model).get_summary()
    assert summary["back_focal_length_mm"] == pytest.approx(FOCAL_LENGTH_MM, abs=1e-6)
    assert summary["spots"][0]["rms_radius_um"] < 1e-3
    model.state.image_z += 30.0
    model.autofocus()
    assert model.state.image_z == pytest.approx(100.0 + FOCAL_LENGTH_MM, abs=1e-3)


def test_a_mirror_is_not_made_curved_between_two_media():
    model = OpticalModel(empty=True)
    model.add_mirror()
    model.set_gap_medium(0, WATER)  # behind the flat mirror only
    with pytest.raises(ValueError, match="sends the light back into the medium in front"):
        model.set_mirror(0, radius_mm=500.0)
    assert model.state.elements[0].radius_mm is None
    model.set_gap_medium(-1, WATER)
    model.set_mirror(0, radius_mm=500.0)
    assert model.state.elements[0].is_curved


def test_a_file_with_a_curved_mirror_between_two_media_is_refused():
    model = mirror_bench()
    data = project_to_dict(model.state)
    data["elements"][0]["medium_after"] = WATER
    with pytest.raises(ProjectFileError, match="curved mirror"):
        project_from_dict(data)


def test_the_build_refuses_a_curved_mirror_between_two_media():
    """The last guard, for an edit that would leave one there."""
    model = mirror_bench()
    model.state.elements[0].medium_after = WATER
    with pytest.raises(ValueError, match="same medium"):
        build_optic(model.state)


# ------------------------------------------------------------------ turning round (#383)


def test_turning_a_curved_mirror_round_is_refused_with_the_way_to_a_convex_one():
    model = mirror_bench()
    with pytest.raises(
        ValueError, match="coated on one side.*negative radius.*positive is concave"
    ):
        model.flip_lens(0)
    with pytest.raises(ValueError, match="^Parabolic mirror f 1000 mm cannot be turned round"):
        model.flip_assembly(0)
    model.add_mirror()
    model.make_assembly(0, 1)
    with pytest.raises(ValueError, match="^An assembly that holds a curved mirror"):
        model.flip_assembly(1)
    # The sign convention the message gives: a negative radius is a convex mirror.
    model.set_mirror(0, radius_mm=-RADIUS_MM, conic=0.0)
    assert model.state.elements[0].usual_name == "Convex mirror f -1000 mm"


# ------------------------------------------------------------------ clearance (#384)


def _sag_bench(radius_mm: float) -> OpticalModel:
    """A mirror of diameter 200 mm at z = 500 (sag 2.5 mm at the rim for R = 2000 mm)."""
    model = OpticalModel(empty=True)
    mirror = fold_mirrors.make_mirror(500.0, radius_mm=radius_mm, diameter_mm=APERTURE_MM)
    model.insert_elements([mirror])
    return model


SAG_MM = RADIUS_MM - math.sqrt(RADIUS_MM**2 - (APERTURE_MM / 2) ** 2)


def test_nothing_is_placed_into_a_concave_faces_sag():
    """The face curves back towards the light by its sag at the rim; unfolded, its mirror image
    reaches as far into the gap behind. Both neighbours must keep clear of it."""
    assert SAG_MM == pytest.approx(2.5, abs=0.01)
    for z, side in ((500.0 - 1.0, "in front"), (500.0 + 1.0, "behind")):
        model = _sag_bench(RADIUS_MM)
        with pytest.raises(ValueError, match="overlap"):
            model.insert_elements([apertures.make_aperture(z, 20.0)])
    model = _sag_bench(RADIUS_MM)
    mirror = model.state.elements[0]
    iris = apertures.make_aperture(500.0 + SAG_MM + 0.01, 20.0)
    model.insert_elements([iris])
    assert gaps.touching_gap_mm(mirror, iris) == pytest.approx(SAG_MM, rel=1e-3)
    front_iris = apertures.make_aperture(0.0, 20.0)
    assert gaps.touching_gap_mm(front_iris, mirror) == pytest.approx(SAG_MM, rel=1e-3)


def test_a_convex_face_needs_no_room():
    """A convex face bulges towards the light from its vertex: the vertex is nearest both
    neighbours."""
    model = _sag_bench(-RADIUS_MM)
    mirror = model.state.elements[0]
    iris = apertures.make_aperture(0.0, 20.0)
    assert gaps.touching_gap_mm(mirror, iris) == 0.0
    assert gaps.touching_gap_mm(iris, mirror) == 0.0
    model.insert_elements([apertures.make_aperture(500.5, 20.0)])


def test_an_element_is_not_moved_into_a_concave_faces_sag():
    """Dragging and setting the gap keep the same clearance (``gaps.Clearances``)."""
    model = _sag_bench(RADIUS_MM)
    model.add_aperture(20.0)  # behind the mirror, clear of it
    aperture = model.state.elements[1]
    model.move_element(1, 501.0)  # stops where it touches the face
    assert aperture.z - 500.0 == pytest.approx(SAG_MM, abs=0.01)
    with pytest.raises(ValueError, match="overlap"):
        model.set_gap(0, 1.0)


# ------------------------------------------------------------------ ray aiming (#385)


@pytest.mark.parametrize("conic", [-1.0, 0.0])
@pytest.mark.parametrize("angle_deg", [2.0, 5.0])
def test_rays_aimed_at_a_mirror_alone_fill_it_and_trace_as_the_folded_mirror(conic, angle_deg):
    """The bench's own aiming fills the stop at the mirror (chief ray at its centre, the rim
    rays on its rim), and the aimed rays reach the image as through Optiland's folded mirror."""
    model = mirror_bench(conic, angle_deg)
    state = model.state
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_grid(9)
    rays = launch_rays(state, state.fields[0], optic, pupil_x, pupil_y)
    same_rays = copy.deepcopy(rays)
    trace_rays(optic, rays)
    face_x, face_y = (
        np.asarray(each[1], dtype=float).ravel() for each in (optic.surfaces.x, optic.surfaces.y)
    )
    image = {name: np.asarray(getattr(optic.surfaces, name)[-1], float).ravel() for name in "xyz"}
    chief = np.flatnonzero((pupil_x == 0) & (pupil_y == 0))[0]
    assert np.hypot(face_x[chief], face_y[chief]) < 1e-6
    rim = np.isclose(np.hypot(pupil_x, pupil_y), 1.0)
    np.testing.assert_allclose(np.hypot(face_x[rim], face_y[rim]), APERTURE_MM / 2, rtol=1e-6)

    native = native_mirror(conic)  # the image f in front of it, as f behind on the bench
    native.surfaces.trace(same_rays)
    for name, sign in (("x", 1.0), ("y", 1.0), ("z", -1.0)):
        folded = np.asarray(getattr(native.surfaces, name)[-1], float).ravel()
        np.testing.assert_allclose(image[name], sign * folded, rtol=0, atol=1e-9)
    if conic == -1.0:  # the chief ray meets the vertex, where the face is square to the axis
        expected = FOCAL_LENGTH_MM * math.tan(math.radians(angle_deg))
        assert abs(image["y"][chief]) == pytest.approx(expected, rel=1e-9)


# ------------------------------------------------------------------ Seidel terms (#381)


def native_seidel_mm(conic: float, stop_distance_mm: float, angle_deg: float) -> np.ndarray:
    """Optiland's own Seidel terms S1 to S5 of its folded mirror, Welford's sign, summed: the
    stop in front of the mirror by ``stop_distance_mm`` (0: at the mirror)."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    number = 1
    if stop_distance_mm:
        optic.surfaces.add(index=1, thickness=stop_distance_mm, is_stop=True)
        number = 2
    optic.surfaces.add(
        index=number,
        radius=-RADIUS_MM,
        conic=conic,
        material="mirror",
        is_stop=not stop_distance_mm,
        thickness=-FOCAL_LENGTH_MM,
    )
    optic.surfaces.add(index=number + 1)
    optic.set_aperture("EPD", APERTURE_MM)
    optic.fields.set_type("angle")
    optic.fields.add(y=angle_deg)
    optic.wavelengths.add(WAVELENGTH_UM, is_primary=True)
    third_order = optic.aberrations.third_order()
    transverse = np.column_stack([np.ravel(third_order[index]) for index in (0, 2, 4, 6, 8)])
    # As ``seidel.compute_seidel``: S = 2 n' u' T at the image, here in the folded light
    # (n' = -1, and u' of the light going back).
    _heights, slopes = optic.paraxial.marginal_ray()
    return (2.0 * -1.0 * float(np.ravel(slopes)[-1]) * transverse).sum(axis=0)


def stop_in_front_bench(conic: float, stop_distance_mm: float, angle_deg: float = 0.5):
    """The stop an aperture ``stop_distance_mm`` in front of a mirror twice as wide."""
    model = OpticalModel(empty=True)
    state = model.state
    iris = apertures.make_aperture(100.0, APERTURE_MM)
    mirror_z = 100.0 + stop_distance_mm
    mirror = fold_mirrors.make_mirror(
        mirror_z, radius_mm=RADIUS_MM, conic=conic, diameter_mm=2 * APERTURE_MM
    )
    model.insert_elements([iris, mirror])
    state.source_gap_locked = False
    state.source_z = 50.0
    state.image_z = mirror_z + FOCAL_LENGTH_MM
    state.fields = [BeamField(diameter_mm=150.0, angle_deg=angle_deg, wavelength_nm=550.0)]
    model.set_stop(0)
    state.fields_fill_stop = True
    return model


def test_seidel_of_a_sphere_at_its_stop_is_the_textbook_spherical_aberration():
    """W040 = S1 / 8 = h^4 / (4 R^3) (f/5: 5.68 waves at 550 nm), and the RMS wavefront error
    at the paraxial focus, sqrt(4 / 45) W040, is the traced one (1.69 waves)."""
    model = mirror_bench(0.0, 0.5)
    result = compute_seidel(model.state)
    assert result.unavailable_reason == ""
    assert result.surface_labels == ["Concave mirror f 1000 mm"]
    height = APERTURE_MM / 2
    assert result.sums[0] == pytest.approx(2 * height**4 / RADIUS_MM**3, rel=1e-12)
    w040_waves = result.wavefront_coefficients_waves["W040"]
    assert w040_waves == pytest.approx(height**4 / (4 * RADIUS_MM**3) / (WAVELENGTH_UM * 1e-3))
    traced_rms = mirror_bench(0.0).compute_psf().rms_wavefront_waves
    assert math.sqrt(4 / 45) * w040_waves == pytest.approx(traced_rms, rel=0.01)
    assert result.sums[5:] == pytest.approx([0.0, 0.0])  # a mirror has no colour


def test_seidel_of_a_parabola_is_coma_alone_to_third_order():
    """S1 = 0; sagittal coma S2 / (2 n' u') is theta f / (16 N^2) (with tan theta), as the
    traced coma of ``test_paraboloid_coma_is_the_textbook_value``."""
    result = compute_seidel(mirror_bench(-1.0, 0.5).state)
    assert result.sums[0] == pytest.approx(0.0, abs=1e-15)
    image_slope = 1 / (2 * F_NUMBER)
    sagittal_mm = abs(result.sums[1]) / (2 * image_slope)
    expected_mm = math.tan(math.radians(0.5)) * FOCAL_LENGTH_MM / (16 * F_NUMBER**2)
    assert sagittal_mm == pytest.approx(expected_mm, rel=1e-9)
    # With the stop at the mirror the sagittal field is flat: S3 + S4 = 0.
    assert result.sums[2] + result.sums[3] == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("conic", [0.0, -1.0])
@pytest.mark.parametrize("stop_distance_mm", [0.0, 500.0, RADIUS_MM])
def test_seidel_of_a_mirror_is_optilands_for_its_folded_mirror(conic, stop_distance_mm):
    """Stop at the mirror, half way to its centre of curvature, or at it; Optiland's own sums
    for its folded mirror."""
    if stop_distance_mm:
        model = stop_in_front_bench(conic, stop_distance_mm)
    else:
        model = mirror_bench(conic, 0.5)
    sums = compute_seidel(model.state).sums[:5]
    np.testing.assert_allclose(
        sums, native_seidel_mm(conic, stop_distance_mm, 0.5), rtol=1e-9, atol=1e-15
    )


def test_seidel_of_a_mirror_follows_the_stop_shift():
    """Moving the stop d in front of the mirror changes the terms by Welford's stop-shift
    formulas, with E = hbar / h at the mirror; a sphere with its stop at the centre of
    curvature has no coma, astigmatism or distortion (as a Schmidt camera)."""
    at_mirror = compute_seidel(mirror_bench(0.0, 0.5).state).sums[:5]
    s1, s2, s3, s4, s5 = at_mirror
    distance_mm = 500.0
    # The chief ray crosses the stop at the axis, so at the mirror it is d tan(theta) high.
    shift = distance_mm * math.tan(math.radians(0.5)) / (APERTURE_MM / 2)
    shifted = compute_seidel(stop_in_front_bench(0.0, distance_mm).state).sums[:5]
    expected = [
        s1,
        s2 + shift * s1,
        s3 + 2 * shift * s2 + shift**2 * s1,
        s4,
        s5 + shift * (3 * s3 + s4) + 3 * shift**2 * s2 + shift**3 * s1,
    ]
    np.testing.assert_allclose(shifted, expected, rtol=1e-9, atol=1e-15)
    at_centre = compute_seidel(stop_in_front_bench(0.0, RADIUS_MM).state).sums[:5]
    assert at_centre[[1, 2, 4]] == pytest.approx([0.0, 0.0, 0.0], abs=1e-15)


def test_seidel_of_a_mirror_in_water_is_optilands_for_its_folded_mirror():
    """In a medium the terms scale with its index (S1 = -2 n c^3 h^4 for a sphere)."""
    model = mirror_bench(0.0, 0.5)
    model.set_gap_medium(-1, WATER)
    result = compute_seidel(model.state)
    index = float(np.ravel(glass(WATER).n(WAVELENGTH_UM))[0])
    assert result.sums[0] == pytest.approx(index * 2 * (APERTURE_MM / 2) ** 4 / RADIUS_MM**3)


def test_seidel_is_refused_with_an_off_axis_parabola():
    model = mirror_bench()
    model.set_mirror(0, off_axis_deg=30.0)
    result = compute_seidel(model.state)
    assert "off-axis parabola" in result.unavailable_reason


# ------------------------------------------------- joined gaps after moves and deletions (#382)


def _joining_element(kind: str, z: float):
    """A curved mirror or an open aperture: neither holds two media apart."""
    if kind == "curved mirror":
        return fold_mirrors.make_mirror(z, radius_mm=-400.0, diameter_mm=25.4)
    return apertures.make_aperture(z, None)


def _lens_then(kind: str) -> OpticalModel:
    """A lens, then the element 100 mm behind it, with water in the gaps either side of it."""
    model = OpticalModel(empty=True)
    model.add_lens("LA1509-A")
    lens = model.state.elements[0]
    model.insert_elements([_joining_element(kind, lens.back_z + 100.0)])
    model.state.image_z = model.state.elements[1].z + 300.0
    model.set_gap_medium(0, WATER)
    assert [element.medium_after for element in model.state.elements] == [WATER, WATER]
    return model


def _still_works(model: OpticalModel) -> None:
    """The bench traces, and saves and opens again; its joined gaps hold one medium."""
    state = model.state
    for index in range(len(state.elements)):
        joined = {state.medium_behind(gap) for gap in media.joined_gaps(state, index)}
        assert len(joined) == 1
    build_optic(state)
    assert DesignTools(model).get_summary()["effective_focal_length_mm"] is not None
    assert project_from_dict(project_to_dict(state)).elements == state.elements


@pytest.mark.parametrize("kind", ["curved mirror", "open aperture"])
def test_moving_the_element_past_a_lens_keeps_its_gaps_one_medium(kind):
    model = _lens_then(kind)
    model.move_element(1, model.state.elements[0].z - 80.0)
    assert not isinstance(model.state.elements[1], type(model.state.elements[0]))
    _still_works(model)


@pytest.mark.parametrize("kind", ["curved mirror", "open aperture"])
def test_deleting_the_lens_in_front_keeps_its_gaps_one_medium(kind):
    model = _lens_then(kind)
    model.add_lens("LA1509-A")
    model.delete_element(0)
    _still_works(model)


def test_a_refused_set_mirror_changes_nothing():
    """The medium is checked before a scan is stopped, so the refusal leaves the scan on."""
    model = OpticalModel(empty=True)
    model.add_mirror()
    model.set_mirror_scan(0)
    model.set_gap_medium(0, WATER)
    scan = model.state.elements[0].scan
    fields = list(model.state.fields)
    assert scan is not None
    with pytest.raises(ValueError, match="cannot be made curved"):
        model.set_mirror(0, radius_mm=500.0, scan=None)
    assert model.state.elements[0].scan == scan
    assert model.state.fields == fields


def test_the_image_orientation_sentence_counts_a_curved_mirror():
    """#385: a curved mirror alone mirrors the image as a fold mirror does, and the sentence
    names curved mirrors; with a fold mirror too the two undo each other."""
    state = mirror_bench().state
    text = fold_path.image_orientation_text(state)
    assert "fold or curved" in text and "mirrored" in text
    state.elements.insert(0, fold_mirrors.make_mirror(50.0))
    assert fold_path.image_orientation_text(state) == ""
