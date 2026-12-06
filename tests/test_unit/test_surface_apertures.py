"""A clear aperture for each lens surface (issue #146)."""

import json
import re
from dataclasses import replace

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
    prescription_from_zmx_text,
    surface_sag,
)
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.ray_launch import launch_fields
from raycrafter.core.scene import element_meshes, lens_object
from raycrafter.core.state import PlacedAperture, PlacedLens, state_from_dict, state_to_dict
from raycrafter.core.stop import (
    filled_stop,
    stop_index,
    stop_radius_mm,
    stop_surface_number,
    stop_z_mm,
)
from raycrafter.lenscatalog import other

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
    assert 0 < narrow_spot.pattern_rays_through < open_spot.pattern_rays_through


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
    rim_sag = float(surface_sag(LensSurface(50.0, 0.0, "air"), np.array(10.0)))
    outer_sag = float(surface_sag(LensSurface(-50.0, 0.0, "air"), np.array(20.0)))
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
        del surface["semi_aperture_mm"], surface["is_own_stop"]
    assert project_from_dict(data) == state


def test_a_version_1_user_part_still_loads(tmp_path):
    lens = OpticalModel().state.elements[0]
    file_path = user_parts.save_part(user_parts.part_from_elements("old", [lens]), tmp_path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    data["format_version"] = 1
    for surface in data["lenses"][0]["surfaces"]:
        del surface["semi_aperture_mm"], surface["is_own_stop"]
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


# --------------------------------------------------------------------- a design's own stop

# One design with its stop in air inside it, one in front of its glass and one behind it.
DESIGNS_WITH_STOPS = ["Note60-Fig1", "UK565851-1", "Note33-Fig1"]


def design_model(part_number: str) -> OpticalModel:
    """A bench with one design on it, filling its stop."""
    bench_model = OpticalModel(add_default_lens=False)
    bench_model.add_lens(part_number)  # it brings its stop, which the fields then fill
    return bench_model


def heights_at_the_stop(state, angle_deg: float) -> np.ndarray:
    """The heights (mm) at the stop surface of the chief ray and the two marginal rays."""
    optic = build_optic(state)
    stop = filled_stop(state)
    beam = replace(state.selected_field, angle_deg=angle_deg)
    rays = launch_fields(state, [beam], optic, np.zeros(3), np.array([0.0, -1.0, 1.0]))[0]
    optic.surfaces.trace(rays)
    return np.asarray(optic.surfaces.y, dtype=float)[stop.surface_index]


@pytest.mark.parametrize("part_number", DESIGNS_WITH_STOPS)
@pytest.mark.parametrize("flipped", [False, True])
def test_the_fields_fill_a_design_at_its_own_stop(part_number, flipped):
    bench_model = design_model(part_number)
    if flipped:
        bench_model.flip_lens(0)
    lens = bench_model.state.elements[0]
    number = stop_surface_number(lens)
    assert [surface.is_own_stop for surface in lens.surfaces_in_use()].index(True) == number
    assert build_optic(bench_model.state).surfaces.stop_index == number + 1
    radius_mm = stop_radius_mm(lens)
    assert radius_mm == lens.surface_semi_apertures_mm()[number]

    chief_off_axis = heights_at_the_stop(bench_model.state, angle_deg=2.0)[0]
    on_axis = heights_at_the_stop(bench_model.state, angle_deg=0.0)

    assert chief_off_axis == pytest.approx(0.0, abs=1e-4 * radius_mm)
    # Off the axis a marginal ray may be vignetted, so the stop's edges are checked on it.
    assert list(on_axis) == pytest.approx([0.0, -radius_mm, radius_mm], rel=1e-3, abs=1e-6)


def test_a_design_s_stop_is_where_its_surface_is():
    internal, front, rear = (design_model(name).state.elements[0] for name in DESIGNS_WITH_STOPS)
    assert internal.z < stop_z_mm(internal) < internal.back_z
    assert stop_z_mm(front) == front.z and front.surfaces[0].material_after == "air"
    assert stop_z_mm(rear) == pytest.approx(rear.back_z)


def test_a_stop_a_negative_distance_in_front_of_the_glass_is_not_kept():
    # An eyepiece's file with its front stop moved behind the first surface: a pupil, not a
    # part.
    zmx_text = other.load_lenses()["UK565851-1"].zmx_text
    first_surface = zmx_text.index("SURF 1")
    head, tail = zmx_text[:first_surface], zmx_text[first_surface:]
    zmx_text = head + re.sub(r"DISZ\s+\S+", "DISZ -4.0", tail, count=1)

    surfaces = prescription_from_zmx_text(zmx_text, surface_apertures=True)

    assert not any(surface.is_own_stop for surface in surfaces)
    assert surfaces[0].material_after != "air"


def test_without_a_filled_stop_the_optic_s_pupil_stays_at_the_front():
    bench_model = design_model("Note60-Fig1")
    bench_model.set_fields_fill_stop(False)
    assert build_optic(bench_model.state).surfaces.stop_index == 1


# Version 12 of release 0.0.7 has aspheres only. Development versions wrote 12 and 13 with a
# clear aperture, and a stop, but no aspheres.
ASPHERE_KEYS = ["conic", "aspheric_coefficients"]


@pytest.mark.parametrize(
    "version, lacks",
    [
        (12, ["semi_aperture_mm", "is_own_stop"]),
        (12, ["is_own_stop", *ASPHERE_KEYS]),
        (13, ASPHERE_KEYS),
        (13, ["is_own_stop"]),
    ],
)
def test_projects_of_versions_12_and_13_still_open(version, lacks):
    state = OpticalModel().state
    data = project_to_dict(state)
    data["format_version"] = version
    for surface in data["elements"][0]["surfaces"]:
        for key in lacks:
            del surface[key]
    assert project_from_dict(data) == state


@pytest.mark.parametrize(
    "version, lacks",
    [(2, ["semi_aperture_mm", "is_own_stop"]), (3, ASPHERE_KEYS)],
)
def test_user_parts_of_versions_2_and_3_still_load(tmp_path, version, lacks):
    lens = OpticalModel().state.elements[0]
    file_path = user_parts.save_part(user_parts.part_from_elements("old", [lens]), tmp_path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    data["format_version"] = version
    for surface in data["lenses"][0]["surfaces"]:
        for key in lacks:
            del surface[key]
    file_path.write_text(json.dumps(data), encoding="utf-8")
    assert user_parts.load_part(file_path).elements[0].surfaces == lens.surfaces


def test_an_aspheric_surface_keeps_its_own_aperture_and_shape_when_flipped():
    asphere = LensSurface(
        30.0, 2.0, "N-BK7", conic=-1.0, aspheric_coefficients=(0.0, 1e-6), semi_aperture_mm=4.0
    )
    back = LensSurface(np.inf, 0.0, "air", semi_aperture_mm=6.0)
    flipped = flipped_prescription([asphere, back])
    assert [surface.semi_aperture_mm for surface in flipped] == [6.0, 4.0]
    assert flipped[1].conic == -1.0 and flipped[1].aspheric_coefficients == (0.0, -1e-6)
    assert flipped_prescription(flipped) == [asphere, back]


# ------------------------------------------------------------- a design brings its stop


def test_a_design_put_on_a_bench_with_no_stop_becomes_it_and_is_filled():
    bench_model = OpticalModel()  # a doublet, not the stop
    bench_model.add_lens("Note60-Fig1")
    assert stop_index(bench_model.state) == 1
    assert bench_model.state.fields_fill_stop

    bench_model.delete_element(1)
    assert stop_index(bench_model.state) is None
    assert not bench_model.state.fields_fill_stop


def test_a_design_inserted_or_swapped_in_brings_its_stop_too():
    inserted = OpticalModel(add_default_lens=False)
    inserted.insert_element(inserted.make_lens("Note60-Fig1", 100.0))
    assert stop_index(inserted.state) == 0 and inserted.state.fields_fill_stop

    swapped = OpticalModel()
    swapped.replace_lens(0, swapped.make_lens("Note60-Fig1", 100.0))
    assert stop_index(swapped.state) == 0 and swapped.state.fields_fill_stop


def test_a_design_leaves_a_stop_already_chosen_alone():
    bench_model = OpticalModel()
    bench_model.set_stop(0)

    bench_model.add_lens("Note60-Fig1")

    assert stop_index(bench_model.state) == 0
    assert not bench_model.state.fields_fill_stop


def test_a_catalogue_lens_brings_no_stop():
    bench_model = OpticalModel()
    bench_model.add_lens("LA1509-A")
    assert stop_index(bench_model.state) is None


def test_with_the_scan_mirror_on_a_design_is_the_stop_but_the_beams_are_not_aimed():
    bench_model = OpticalModel(add_default_lens=False)
    bench_model.state.scan_mirror.enabled = True

    bench_model.add_lens("Note60-Fig1")

    assert stop_index(bench_model.state) == 0
    assert not bench_model.state.fields_fill_stop
