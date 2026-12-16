"""Cylindrical and rectangular lenses (#365) outside the trace: project files, ZMX export,
drawing in 2D and 3D, the refusals through the model, and the Bench and agent tools."""

import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import project_file, zmx_export
from raycrafter.core.analysis import trace_spot
from raycrafter.core.cylinder_focus import section_summaries
from raycrafter.core.cylinders import CYLINDER_REASON
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import element_stamp, lens_label_text, lens_outline
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.scene import lens_object
from raycrafter.core.state import BeamField, PlacedLens
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_unfold import ZmxImportError
from raycrafter.lenscatalog.catalog import LensCatalog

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
    state = bench_of(cylinder(rotation_deg=90.0))
    data = project_file.project_to_dict(state)
    lens_data = data["design"]["elements"][0] if "design" in data else data["elements"][0]
    assert lens_data["rotation_deg"] == 90.0 and lens_data["rectangle_mm"] == [30.0, 20.0]
    assert lens_data["surfaces"][0]["cylinder"] is True
    assert lens_data["surfaces"][1]["cylinder"] is False

    (lens,) = project_file.project_from_dict(data).lenses
    assert lens.rotation_deg == 90.0 and lens.rectangle_mm == (30.0, 20.0)
    assert lens.surfaces[0].is_cylinder and not lens.surfaces[1].is_cylinder


def test_a_file_with_a_lens_turned_by_another_angle_is_refused():
    """Turns other than 0 and 90 degrees were possible for a day before #403 and were never
    released: such a file is refused, with the reason."""
    data = project_file.project_to_dict(bench_of(cylinder()))
    lens_data = data["design"]["elements"][0] if "design" in data else data["elements"][0]
    lens_data["rotation_deg"] = 30.0
    with pytest.raises(project_file.ProjectFileError, match="0° or 90° only, not 30°"):
        project_file.project_from_dict(data)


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


def test_an_acylinder_turned_90_degrees_is_not_written(tmp_path):
    """Zemax's TOROIDAL has no conic or terms across its x-z section (#403)."""
    lens = cylinder(90.0)
    lens.surfaces[0].conic = -0.5
    with pytest.raises(ValueError, match="acylinder turned by 90"):
        zmx_lines(tmp_path, lens)
    lens.rotation_deg = 0.0
    block = surface_block(zmx_lines(tmp_path, lens), "TOROIDAL")
    assert parameter(block, "CONI")[0] == -0.5


# ------------------------------------------------------------------ ZMX import (#403)


def round_trip(tmp_path, state):
    """The bench written to a ZMX file and read back, with the import's notes."""
    path = tmp_path / "round_trip.zmx"
    zmx_export.save_zmx(state, str(path))
    loaded = load_zmx(str(path), LensCatalog([]))
    return loaded.state, loaded.notes


def assert_same_optics(first, second):
    """The two benches have the same sections and the same spot."""
    sections = section_summaries(first), section_summaries(second)
    for name in ("y", "x"):
        before, after = (getattr(each, name) for each in sections)
        assert after.effective_focal_length == pytest.approx(before.effective_focal_length)
        assert after.back_focal_length == pytest.approx(before.back_focal_length)
    spots = trace_spot(first), trace_spot(second)
    assert spots[1].rms_radius == pytest.approx(spots[0].rms_radius, rel=1e-9, abs=1e-12)
    np.testing.assert_allclose(spots[1].position_x, spots[0].position_x, atol=1e-9)
    np.testing.assert_allclose(spots[1].position_y, spots[0].position_y, atol=1e-9)


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_a_cylinder_reads_back_from_its_zmx_file(tmp_path, rotation_deg):
    state = bench_of(cylinder(rotation_deg, rectangle=False))
    loaded, _notes = round_trip(tmp_path, state)
    (lens,) = loaded.lenses
    assert lens.rotation_deg == rotation_deg and lens.is_cylindrical
    assert lens.surfaces[0].is_cylinder and lens.surfaces[0].radius == pytest.approx(RADIUS_MM)
    assert not lens.surfaces[1].is_cylinder
    assert_same_optics(state, loaded)


def test_a_crossed_pair_reads_back_from_its_zmx_file(tmp_path):
    first = cylinder(0.0, rectangle=False)
    second = cylinder(90.0, rectangle=False)
    second.z = first.back_z + 10.0
    state = bench_of(first)
    state.elements.append(second)
    state.image_z = second.back_z + 40.0
    loaded, _notes = round_trip(tmp_path, state)
    assert [lens.rotation_deg for lens in loaded.lenses] == [0.0, 90.0]
    assert_same_optics(state, loaded)


def test_an_acylinder_reads_back_from_its_zmx_file(tmp_path):
    """Its conic and aspheric terms are the TOROIDAL's y-z terms, read as an even asphere's."""
    lens = cylinder(0.0, rectangle=False)
    lens.surfaces[0].conic = -0.8
    lens.surfaces[0].aspheric_coefficients = (0.0, 2e-6, -1e-9)
    state = bench_of(lens)
    loaded, _notes = round_trip(tmp_path, state)
    surface = loaded.lenses[0].surfaces[0]
    assert surface.is_cylinder and surface.conic == pytest.approx(-0.8)
    assert surface.aspheric_coefficients == pytest.approx((0.0, 2e-6, -1e-9))
    assert_same_optics(state, loaded)


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0])
def test_a_rectangular_cylinder_reads_back_from_its_zmx_file(tmp_path, rotation_deg):
    """The SQAP written for a rectangular lens reads back as its rectangle, in the lens's own
    axes, turned with it (#416); a beam wider than the rectangle is cut alike."""
    state = bench_of(cylinder(rotation_deg))
    state.fields = [BeamField(diameter_mm=26.0, wavelength_nm=WAVELENGTH_NM)]  # cut in y or x
    loaded, notes = round_trip(tmp_path, state)
    (lens,) = loaded.lenses
    assert lens.rotation_deg == rotation_deg and lens.is_cylindrical
    assert lens.rectangle_mm == pytest.approx((WIDTH_MM, HEIGHT_MM))
    assert lens.semi_aperture == pytest.approx(HEIGHT_MM / 2)
    assert not any("rectang" in note for note in notes)
    assert_same_optics(state, loaded)


def test_a_rectangular_lens_of_revolution_reads_back_from_its_zmx_file(tmp_path):
    """A spherical lens cut to a rectangle is no catalogue part: it stays rectangular."""
    lens = cylinder(0.0)
    lens.surfaces[0].is_cylinder = False
    state = bench_of(lens)
    loaded, _notes = round_trip(tmp_path, state)
    (read,) = loaded.lenses
    assert read.rectangle_mm == pytest.approx((WIDTH_MM, HEIGHT_MM)) and not read.is_cylindrical
    spots = trace_spot(state), trace_spot(loaded)
    np.testing.assert_allclose(spots[1].position_y, spots[0].position_y, atol=1e-9)


def rectangle_file(tmp_path, front: str, back: str):
    """The ZMX file of the 30 x 20 mm cylinder at 0 degrees, with these aperture lines on its
    front (surface 2) and back (surface 3) face in place of its own (SQAP and a fixed DIAM)."""
    blocks = "\n".join(zmx_lines(tmp_path, cylinder(0.0))).split("SURF ")
    for number, lines in ((2, front), (3, back)):
        kept = [
            line
            for line in blocks[number + 1].split("\n")
            if line.split()[:1] not in (["SQAP"], ["DIAM"], ["MEMA"])
        ]
        blocks[number + 1] = "\n".join(kept[:-1] + lines.splitlines() + kept[-1:])
    path = tmp_path / "rectangle.zmx"
    path.write_text("SURF ".join(blocks))
    return load_zmx(str(path), LensCatalog([]))


def test_a_rectangle_on_one_face_clips_the_whole_lens_with_a_note(tmp_path):
    loaded = rectangle_file(tmp_path, "  SQAP 15.0 10.0 0", "")
    (lens,) = loaded.state.lenses
    assert lens.rectangle_mm == pytest.approx((30.0, 20.0))
    assert any("surface 3 has no aperture in the file" in note for note in loaded.notes)


def test_faces_with_different_rectangles_give_the_rectangle_inside_both(tmp_path):
    loaded = rectangle_file(tmp_path, "  SQAP 15.0 8.0 0", "  SQAP 12.0 10.0 0")
    (lens,) = loaded.state.lenses
    assert lens.rectangle_mm == pytest.approx((24.0, 16.0))
    assert any("24 x 16 mm rectangle inside them all" in note for note in loaded.notes)


def test_a_round_aperture_beside_a_rectangle_is_noted(tmp_path):
    loaded = rectangle_file(tmp_path, "  SQAP 15.0 10.0 0", "  CLAP 0 12.0 0")
    (lens,) = loaded.state.lenses
    assert lens.rectangle_mm == pytest.approx((30.0, 20.0))
    assert any("surface 3 has a 24 mm round aperture" in note for note in loaded.notes)


def test_a_decentred_rectangle_is_centred_with_a_note(tmp_path):
    """RayCrafter's lenses are centred: the OBDC of a lens's SQAP is noted, not lost silently."""
    decentred = "  SQAP 15.0 10.0 0\n  OBDC 0 2.5\n"
    loaded = rectangle_file(tmp_path, decentred, decentred)
    (lens,) = loaded.state.lenses
    assert lens.rectangle_mm == pytest.approx((30.0, 20.0))
    assert any("centred off the axis on surface 2 and 3" in note for note in loaded.notes)


def edited_file(tmp_path, replacements: list[tuple[str, str]]):
    """The ZMX file of the round plano-convex cylinder at 0 degrees, edited."""
    path = tmp_path / "edited.zmx"
    path.write_text("\n".join(zmx_lines(tmp_path, cylinder(0.0, rectangle=False))))
    text = path.read_text()
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new, 1)
    path.write_text(text)
    return path


def test_a_toroid_curved_in_both_sections_is_refused(tmp_path):
    path = edited_file(tmp_path, [("  PARM 1 0.0", "  PARM 1 50.0")])
    with pytest.raises(ZmxImportError, match="curved in both sections"):
        load_zmx(str(path), LensCatalog([]))


def test_a_lens_with_its_cylinders_crossed_is_refused(tmp_path):
    """One turn per lens: a front face with its power in y and a back face (surface 3) with
    its power in x cannot be held."""
    turned_back = "SURF 3\n  TYPE TOROIDAL\n  PARM 1 -40.0"
    path = edited_file(tmp_path, [("SURF 3\n  TYPE STANDARD", turned_back)])
    with pytest.raises(ZmxImportError, match="power in y and in x"):
        load_zmx(str(path), LensCatalog([]))


def test_a_toroid_that_is_no_lens_face_is_refused(tmp_path):
    """Surface 1 is the stop, in air: a cylinder there would be silently lost."""
    path = edited_file(tmp_path, [("SURF 1\n  TYPE STANDARD", "SURF 1\n  TYPE TOROIDAL")])
    text = path.read_text().replace("  STOP\n  CURV 0.0\n", "  STOP\n  CURV 0.01\n", 1)
    path.write_text(text)
    with pytest.raises(ZmxImportError, match="no face of a lens"):
        load_zmx(str(path), LensCatalog([]))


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
    assert element_stamp(cylinder(0.0)).text == "cyl y"
    lens = cylinder(90.0)
    assert element_stamp(lens).text == "cyl x"
    assert "30x20" in lens_label_text(lens, 50.0) and "cyl x" in lens_label_text(lens, 50.0)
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


def test_a_diverging_cylinder_turned_90_degrees_reads_as_diverging():
    """Its sign is that of its power section, not of the flat y section it shows (#403)."""
    lens = cylinder(90.0)
    lens.surfaces[0].radius = -RADIUS_MM
    data = project_file.project_to_dict(bench_of(lens))
    (read,) = project_file.project_from_dict(data).lenses
    assert read.rotation_deg == 90.0 and read.is_negative


def test_the_model_turns_a_cylinder_and_gives_its_mtf():
    model = OpticalModel(empty=True)
    model.state = bench_of(cylinder())
    model.set_lens_rotation(0, 270.0)
    assert model.state.lenses[0].rotation_deg == pytest.approx(90.0)
    assert model.compute_mtf().unavailable_reason != CYLINDER_REASON  # #400
    sections = model.compute_section_summaries()
    assert sections is not None and sections.differ
    assert sections.x.back_focal_length < sections.y.back_focal_length
    with pytest.raises(ValueError, match="0° or 90° only"):
        model.set_lens_rotation(0, 20.0)
    assert model.state.lenses[0].rotation_deg == 90.0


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

    beam_mm = bench._tools.model.state.selected_field.diameter_mm  # not cut by the lens
    assert sections["x"]["f_number"] == pytest.approx(focal_length_mm / beam_mm, rel=1e-3)
    assert sections["y"]["f_number"] is None and sections["x"]["magnification"] is None
    assert bench.summary().f_number is None  # the single numbers are the y section's

    with pytest.raises(ValueError, match="0° or 90° only"):  # x and y would be coupled
        bench.set_lens_rotation(0, 45.0)
