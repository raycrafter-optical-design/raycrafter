"""Cylindrical and rectangular lenses (#365) outside the trace: project files, ZMX export,
drawing in 2D and 3D, the refusals through the model, and the Bench and agent tools."""

import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import project_file, zmx_export
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import element_stamp, lens_label_text, lens_outline
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.scene import lens_object
from raycrafter.core.state import BeamField, PlacedLens

WAVELENGTH_NM = 587.6
RADIUS_MM = 25.84
WIDTH_MM, HEIGHT_MM = 30.0, 20.0


def cylinder(rotation_deg: float = 0.0, rectangle: bool = True) -> PlacedLens:
    """A plano-convex N-BK7 cylinder, power in its own y, 30 x 20 mm unless round."""
    surfaces = [
        LensSurface(RADIUS_MM, 5.0, "N-BK7", is_cylinder=True),
        LensSurface(math.inf, 0.0, "air"),
    ]
    rectangle_mm = (WIDTH_MM, HEIGHT_MM) if rectangle else None
    return PlacedLens(
        "CYL", surfaces, HEIGHT_MM / 2, 10.0, rotation_deg=rotation_deg, rectangle_mm=rectangle_mm
    )


def bench_of(lens: PlacedLens):
    """The lens alone, with one beam, the image plane 50 mm behind it."""
    state = lenses_alone([lens], WAVELENGTH_NM)
    state.image_z = lens.back_z + 46.7
    state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)]
    return state


# ------------------------------------------------------------------ project files


def test_a_turned_rectangular_cylinder_is_saved_and_read_back():
    state = bench_of(cylinder(rotation_deg=30.0))
    data = project_file.project_to_dict(state)
    lens_data = data["design"]["elements"][0] if "design" in data else data["elements"][0]
    assert lens_data["rotation_deg"] == 30.0 and lens_data["rectangle_mm"] == [30.0, 20.0]
    assert lens_data["surfaces"][0]["cylinder"] is True
    assert lens_data["surfaces"][1]["cylinder"] is False

    (lens,) = project_file.project_from_dict(data).lenses
    assert lens.rotation_deg == 30.0 and lens.rectangle_mm == (30.0, 20.0)
    assert lens.surfaces[0].is_cylinder and not lens.surfaces[1].is_cylinder


def test_a_file_from_before_cylinders_reads_as_round_lenses():
    data = project_file.project_to_dict(bench_of(cylinder()))
    lens_data = data["design"]["elements"][0] if "design" in data else data["elements"][0]
    del lens_data["rotation_deg"], lens_data["rectangle_mm"]
    for surface in lens_data["surfaces"]:
        del surface["cylinder"]
    (lens,) = project_file.project_from_dict(data).lenses
    assert lens.rotation_deg == 0.0 and lens.rectangle_mm is None and not lens.is_cylindrical


def test_a_rectangle_of_no_size_is_refused():
    data = project_file.project_to_dict(bench_of(cylinder()))
    lens_data = data["design"]["elements"][0] if "design" in data else data["elements"][0]
    lens_data["rectangle_mm"] = [0.0, 20.0]
    with pytest.raises(project_file.ProjectFileError):
        project_file.project_from_dict(data)


# ------------------------------------------------------------------ ZMX export


def zmx_lines(tmp_path, lens: PlacedLens) -> list[str]:
    """The ZMX file of the lens alone, as lines."""
    path = tmp_path / "cylinder.zmx"
    zmx_export.save_zmx(bench_of(lens), str(path))
    return path.read_text(encoding="utf-16" if _is_utf16(path) else "utf-8").splitlines()


def _is_utf16(path) -> bool:
    return path.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")


def surface_block(lines: list[str], kind: str) -> list[str]:
    """The lines of the first surface of this TYPE, stripped."""
    start = next(i for i, line in enumerate(lines) if line.strip() == f"TYPE {kind}")
    block_start = max(i for i in range(start) if lines[i].startswith("SURF"))
    block_end = next(i for i in range(start, len(lines)) if lines[i].startswith("SURF"))
    return [line.strip() for line in lines[block_start:block_end]]


def parameter(block: list[str], name: str) -> list[float]:
    """The numbers after a keyword such as CURV or PARM 1."""
    line = next(line for line in block if line.startswith(name + " "))
    return [float(word) for word in line[len(name) :].split()]


def test_a_cylinder_with_its_power_in_y_is_written_as_a_toroid(tmp_path):
    block = surface_block(zmx_lines(tmp_path, cylinder(0.0)), "TOROIDAL")
    assert parameter(block, "CURV")[0] == pytest.approx(1 / RADIUS_MM)
    assert parameter(block, "PARM 1")[0] == 0.0  # radius of rotation: none, a cylinder
    assert parameter(block, "SQAP")[:2] == pytest.approx([WIDTH_MM / 2, HEIGHT_MM / 2])


def test_a_cylinder_turned_90_degrees_is_written_with_its_power_in_x(tmp_path):
    block = surface_block(zmx_lines(tmp_path, cylinder(90.0)), "TOROIDAL")
    assert parameter(block, "CURV")[0] == 0.0
    assert parameter(block, "PARM 1")[0] == pytest.approx(RADIUS_MM)
    assert parameter(block, "SQAP")[:2] == pytest.approx([HEIGHT_MM / 2, WIDTH_MM / 2])


def test_a_cylinder_at_another_angle_is_not_written(tmp_path):
    with pytest.raises(ValueError, match="90"):
        zmx_lines(tmp_path, cylinder(45.0))


# ------------------------------------------------------------------ drawing


def test_the_side_view_draws_the_power_section_and_a_slab_when_turned():
    curved = lens_outline(cylinder(0.0))
    slab = lens_outline(cylinder(90.0))
    curved_z = np.concatenate([z for z, _y in curved.bodies])
    slab_z = np.concatenate([z for z, _y in slab.bodies])
    assert np.ptp(slab_z) == pytest.approx(5.0)  # the edge is as thick as the centre
    assert np.ptp(curved_z) == pytest.approx(5.0, abs=1e-3)  # centre thickness, sampled
    curved_front_at_edge = min(z for z, y in zip(*curved.bodies[0]) if abs(y) > 9.9)
    assert curved_front_at_edge > 10.0 + 1.0  # the curve's sag at the rim
    # A turned rectangle reaches as far as its section does: half the width at 90 deg.
    assert np.max(np.abs(np.concatenate([y for _z, y in slab.bodies]))) == pytest.approx(15.0)


def test_a_cylinder_is_stamped_with_the_direction_of_its_power():
    lens = cylinder(30.0)
    assert element_stamp(lens).text == "cyl 120°"
    assert "30x20" in lens_label_text(lens, 50.0) and "cyl 120°" in lens_label_text(lens, 50.0)
    assert element_stamp(PlacedLens("Round", cylinder().surfaces[1:], 5.0, 0.0)) is None


def test_the_3d_cylinder_is_flat_along_its_axis_and_turned_with_it():
    flat_along_x = lens_object(cylinder(0.0))
    turned = lens_object(cylinder(90.0))
    vertices = np.concatenate([mesh.vertices for mesh in flat_along_x.meshes])
    assert np.ptp(vertices[:, 0]) == pytest.approx(WIDTH_MM)
    assert np.ptp(vertices[:, 1]) == pytest.approx(HEIGHT_MM)
    # Along x (the cylinder's axis) the front face has the same z at every x.
    front = vertices[(vertices[:, 2] < 10.5) & (np.abs(vertices[:, 1]) < 1e-9)]
    assert front.size and np.ptp(front[:, 2]) == pytest.approx(0.0, abs=1e-9)
    turned_vertices = np.concatenate([mesh.vertices for mesh in turned.meshes])
    assert np.ptp(turned_vertices[:, 0]) == pytest.approx(HEIGHT_MM)
    assert np.ptp(turned_vertices[:, 1]) == pytest.approx(WIDTH_MM)


# ------------------------------------------------------------------ model and scripts


def test_the_model_turns_a_cylinder_and_refuses_the_mtf():
    model = OpticalModel(empty=True)
    model.state = bench_of(cylinder())
    model.set_lens_rotation(0, 270.0)
    assert model.state.lenses[0].rotation_deg == pytest.approx(90.0)
    assert model.compute_mtf().unavailable_reason
    sections = model.compute_section_summaries()
    assert sections is not None and sections.differ
    assert sections.x.back_focal_length < sections.y.back_focal_length
    model.set_lens_rotation(0, 20.0)
    assert model.compute_section_summaries().unavailable_reason == "turned cylinders"


def test_a_script_makes_a_cylinder_and_turns_it(tmp_path):
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path  # a headless bench keeps its own model
    name = bench.make_singlet_part(
        50.0, 20.0, wavelength_nm=WAVELENGTH_NM, shape="plano", cylinder=True, width_mm=30.0
    )
    assert name == "N-BK7 f=50 30x20 plano cylinder"
    bench.insert_user_part(name, front_z_mm=20.0)
    sections = bench.section_focal_lengths()
    assert sections["differ"]
    # 50 mm at the design's wavelength; the bench's beam is at its own (0.3 % off)
    focal_length_mm = sections["y"]["effective_focal_length_mm"]
    assert focal_length_mm == pytest.approx(50.0, rel=0.01)
    assert sections["x"]["effective_focal_length_mm"] is None

    bench.set_lens_rotation(0, 90.0)
    sections = bench.section_focal_lengths()
    assert sections["x"]["effective_focal_length_mm"] == pytest.approx(focal_length_mm)
    assert sections["y"]["effective_focal_length_mm"] is None

    design = bench._tools.get_design()
    lens = design["elements"][0]
    assert lens["is_cylindrical"] and lens["power_angle_deg"] == 0.0
    assert lens["rectangle_mm"] == [30.0, 20.0]

    bench.set_lens_rotation(0, 45.0)  # x and y coupled: no section focal lengths
    with pytest.raises(ValueError, match="turned cylinders"):
        bench.section_focal_lengths()
    assert bench.summary().effective_focal_length_mm is None
