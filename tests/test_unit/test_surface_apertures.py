"""A clear aperture for each lens surface (issue #146)."""

import json

import numpy as np
import pytest

from raycrafter.core import OpticalModel, user_parts
from raycrafter.core.analysis import trace_fast
from raycrafter.core.back_aperture import clear_radius_mm
from raycrafter.core.gaps import closest_sag_difference_mm
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plot_geometry import lens_outline
from raycrafter.core.prescription import (
    LensSurface,
    flipped_prescription,
    surface_sag,
)
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.scene import element_meshes, lens_object
from raycrafter.core.state import PlacedAperture, PlacedLens, state_from_dict, state_to_dict
from raycrafter.core.stop import stop_radius_mm

# The lens is ACT508-200-A: three surfaces, 25.4 mm semi-aperture, a 7.5 mm beam radius or more.
OWN_SEMI_APERTURES_MM = [20.0, None, 3.0]


@pytest.fixture
def model() -> OpticalModel:
    """The default design, with a narrow front surface and a much narrower back one."""
    bench_model = OpticalModel()
    for surface, semi_aperture_mm in zip(
        bench_model.state.elements[0].surfaces, OWN_SEMI_APERTURES_MM
    ):
        surface.semi_aperture_mm = semi_aperture_mm
    return bench_model


def surface_apertures_mm(state) -> list[float]:
    """The clear radius Optiland blocks rays at, for each surface of the first lens."""
    surfaces = build_optic(state).surfaces.surfaces[1:-1]
    return [surface.aperture.r_max for surface in surfaces]


def test_a_surface_without_its_own_aperture_has_the_lens_s(model):
    assert model.state.elements[0].surface_semi_apertures_mm() == [20.0, 25.4, 3.0]
    assert surface_apertures_mm(model.state) == [20.0, 25.4, 3.0]


def test_flipping_carries_each_aperture_with_its_surface(model):
    model.flip_lens(0)
    assert surface_apertures_mm(model.state) == [3.0, 25.4, 20.0]
    surfaces = model.state.elements[0].surfaces
    assert [
        surface.semi_aperture_mm for surface in flipped_prescription(flipped_prescription(surfaces))
    ] == OWN_SEMI_APERTURES_MM


def test_a_narrow_inner_surface_blocks_rays(model):
    open_spot = trace_fast(OpticalModel().state).spots[0]
    narrow_spot = trace_fast(model.state).spots[0]
    assert 0 < narrow_spot.x.size < open_spot.x.size


def test_the_stop_and_back_aperture_use_the_front_surface(model):
    lens = model.state.elements[0]
    assert stop_radius_mm(lens) == clear_radius_mm(lens) == 20.0
    model.flip_lens(0)
    assert stop_radius_mm(lens) == clear_radius_mm(lens) == 3.0


def test_gap_clearance_takes_a_narrow_surface_as_flat_beyond_its_rim():
    # A concave back face 10 mm in radius at its rim, in a 20 mm element, facing a flat face.
    front_surfaces = [
        LensSurface(np.inf, 5.0, "N-BK7"),
        LensSurface(50.0, 0.0, "air", semi_aperture_mm=10.0),
    ]
    back_surfaces = [LensSurface(-50.0, 5.0, "N-BK7"), LensSurface(np.inf, 0.0, "air")]
    left = PlacedLens("left", front_surfaces, semi_aperture=20.0, z=0.0)
    right = PlacedLens("right", back_surfaces, semi_aperture=20.0, z=10.0)
    rim_sag = float(surface_sag(50.0, np.array(10.0)))
    outer_sag = float(surface_sag(-50.0, np.array(20.0)))
    assert closest_sag_difference_mm(left, right) == pytest.approx(outer_sag - rim_sag)
    flat = PlacedAperture(z=10.0)
    assert closest_sag_difference_mm(left, flat) == pytest.approx(-rim_sag)


def test_surface_apertures_survive_a_project_file_and_the_agent_link(model):
    saved = json.loads(json.dumps(project_to_dict(model.state)))
    assert project_from_dict(saved) == model.state
    assert state_from_dict(json.loads(json.dumps(state_to_dict(model.state)))) == model.state


def test_a_version_11_project_loads_with_no_surface_apertures():
    state = OpticalModel().state
    data = project_to_dict(state)
    data["format_version"] = 11
    for surface in data["elements"][0]["surfaces"]:
        del surface["semi_aperture_mm"]
    assert project_from_dict(data) == state


def test_a_version_1_user_part_still_loads(tmp_path):
    lens = OpticalModel().state.elements[0]
    file_path = user_parts.save_part(user_parts.part_from_elements("old", [lens]), tmp_path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    data["format_version"] = 1
    for surface in data["lenses"][0]["surfaces"]:
        del surface["semi_aperture_mm"]
    file_path.write_text(json.dumps(data), encoding="utf-8")
    assert user_parts.load_part(file_path).elements[0].surfaces == lens.surfaces


def test_zmx_export_gives_each_surface_its_aperture(model, tmp_path):
    zmx_path = tmp_path / "design.zmx"
    model.save_zmx(str(zmx_path))
    text = zmx_path.read_text(encoding="utf-8", errors="replace")
    clap_radii = [float(line.split()[2]) for line in text.splitlines() if "CLAP" in line]
    assert clap_radii == [20.0, 25.4, 3.0]
    # With other apertures than the catalogue's, it is not taken for the catalogue lens.
    model.load_zmx(str(zmx_path))
    assert model.state.elements[0].part_number == "Imported lens 1"


# ----------------------------------------------------------------------------- drawing


@pytest.fixture
def design() -> PlacedLens:
    """Two flat-faced elements of different sizes with a narrow stop in the air between."""
    surfaces = [
        LensSurface(np.inf, 2.0, "N-BK7", semi_aperture_mm=10.0),
        LensSurface(np.inf, 3.0, "air", semi_aperture_mm=6.0),
        LensSurface(np.inf, 3.0, "air", semi_aperture_mm=2.0),
        LensSurface(np.inf, 2.0, "N-BK7", semi_aperture_mm=4.0),
        LensSurface(np.inf, 0.0, "air", semi_aperture_mm=5.0),
    ]
    return PlacedLens("design", surfaces, semi_aperture=10.0, z=100.0)


def test_a_catalogue_lens_is_drawn_as_one_body():
    lens = OpticalModel().state.elements[0]
    outline = lens_outline(lens)
    assert len(outline.bodies) == 1
    assert len(outline.lines) == len(lens.surfaces) + 2  # every surface, top and bottom


def test_a_design_is_drawn_element_by_element_with_flat_steps_and_stop_blades(design):
    outline = lens_outline(design)
    extents = [
        (body_z.min(), body_z.max(), np.abs(body_y).max()) for body_z, body_y in outline.bodies
    ]
    assert extents == [(100.0, 102.0, 10.0), (108.0, 110.0, 5.0)]  # the air is not filled
    blades = outline.lines[-2:]
    assert [list(blade_z) for blade_z, _y in blades] == [[105.0, 105.0]] * 2
    assert [list(blade_y) for _z, blade_y in blades] == [[2.0, 10.0], [-2.0, -10.0]]


def test_the_3d_view_gives_each_element_its_own_size(design):
    first, second = element_meshes(design)
    assert np.hypot(*first.vertices[:, :2].T).max() == pytest.approx(10.0)
    assert np.hypot(*second.vertices[:, :2].T).max() == pytest.approx(5.0)
    drawn = lens_object(design)
    assert len(drawn.meshes) == 3  # the two elements and the ring about the stop
    assert np.hypot(*drawn.meshes[2].vertices[:, :2].T).min() == pytest.approx(2.0)
