"""Tests of importing a Zemax file with a finite object as object points (#65).

The physics check is Optiland's own trace of the original file: for each object point,
RayCrafter's chief ray and marginal ray land where Optiland's do, whatever the file's field
type and aperture type. The round trip of ``examples.basic_microscope`` checks its heights, NA
and magnification.
"""

import re
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel
from raycrafter.core.examples import basic_microscope
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.materials import WATER
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.prescription import model_glass_name
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import ColourRule, ObjectPoint, PlacedAperture
from raycrafter.core.stop import set_stop, stop_index, stop_surface_number
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx

OBJECT_DISTANCE_MM = 150.0

# A biconvex N-BK7 singlet imaging an object 150 mm in front of it. The stop is its front
# surface. APERTURE_LINE, FIELD_TYPE, FIELDS_Y and STOP_OR_NOT are filled in per test.
SINGLET_ZMX = """VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
APERTURE_LINE
GCAT SCHOTT
FTYP FIELD_TYPE 0 FIELD_COUNT 1 0 0 0
XFLN FIELDS_X
YFLN FIELDS_Y
WAVM 1 0.55 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ OBJECT_DISTANCE
SURF 1
  STOP_OR_NOT
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0
  FLAP 0 20 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 100
  FLAP 0 20 0
SURF 3
  TYPE STANDARD
  CURV 0.0
  DISZ 0
"""


def write_singlet(
    tmp_path: Path,
    aperture_line: str = "OBNA 0.05 0 0",
    field_type: int = 1,
    fields_y: str = "0 2 5",
    object_distance_mm: float = OBJECT_DISTANCE_MM,
    stop_surface: str = "STOP",
    fields_x: str | None = None,
) -> str:
    """Write SINGLET_ZMX with the aperture, field type and fields given."""
    count = len(fields_y.split())
    text = (
        SINGLET_ZMX.replace("APERTURE_LINE", aperture_line)
        .replace("FIELD_TYPE", str(field_type))
        .replace("FIELD_COUNT", str(count))
        .replace("FIELDS_X", fields_x or " ".join("0" for _ in range(count)))
        .replace("FIELDS_Y", fields_y)
        .replace("OBJECT_DISTANCE", repr(object_distance_mm))
        .replace("  STOP_OR_NOT\n", f"  {stop_surface}\n" if stop_surface else "")
    )
    path = tmp_path / "singlet.zmx"
    path.write_text(text, encoding="utf-8")
    return str(path)


def load_state(zmx_path: str):
    """The bench imported from a file, with its import notes."""
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    return loaded.state, loaded.notes


def optiland_of(zmx_path: str):
    """Optiland's own reading of the file."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_zemax_file(zmx_path)


def image_positions(state, field_count: int):
    """RayCrafter's image position (x, y, mm) of the chief ray and of the top marginal ray
    (pupil y = 1) of each of the first fields: two lists."""
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("line_y", 3)  # bottom, chief and top rays
    chief, marginal = [], []
    for point in state.fields[:field_count]:
        rays = trace_rays(optic, launch_rays(state, point, optic, pupil_x, pupil_y))
        x, y = np.asarray(rays.x), np.asarray(rays.y)
        chief.append((float(x[1]), float(y[1])))
        marginal.append((float(x[2]), float(y[2])))
    return chief, marginal


def optiland_image_positions(optic, relative_fields: list[tuple[float, float]]):
    """Optiland's chief ray and top marginal ray (pupil y = 1) image position, per field."""
    chief, marginal = [], []
    for hx, hy in relative_fields:
        for pupil_y, found in ((0.0, chief), (1.0, marginal)):
            optic.trace_generic(hx, hy, 0.0, pupil_y, 0.55)
            found.append(
                (
                    float(np.asarray(optic.surfaces.x)[-1][0]),
                    float(np.asarray(optic.surfaces.y)[-1][0]),
                )
            )
    return chief, marginal


# ------------------------------------------------------------------- the round trip


def test_the_basic_microscope_comes_back_from_zmx_with_its_heights_na_and_magnification(tmp_path):
    original = basic_microscope()
    path = str(tmp_path / "microscope.zmx")
    save_zmx(original, path)

    state, notes = load_state(path)

    assert notes == []
    assert state.has_finite_object
    assert [(point.height_x_mm, point.height_y_mm) for point in state.fields] == [
        (0.0, 0.0),
        (0.0, 0.5),
    ]
    assert [point.numerical_aperture for point in state.fields] == pytest.approx(
        [point.numerical_aperture for point in original.fields], abs=1e-6
    )
    assert not state.source_gap_locked
    assert state.source_medium == "air"
    assert state.colour_rule == ColourRule.ANGLE
    assert len(set(field_colours(state))) == 2
    # The object is as far in front of the first lens as it was.
    assert state.elements[0].z - state.source_z == pytest.approx(
        original.elements[0].z - original.source_z
    )
    for each in (original, state):
        model = OpticalModel()
        model.state = each
        magnification = model.trace_fast().summary.magnification
        assert magnification == pytest.approx(-20.0)
    # The image of the off-axis point is where the original's is, relative to the axis.
    positions = []
    for each in (original, state):
        model = OpticalModel()
        model.state = each
        positions.append(model.trace_fast().spots[1].position_y[0])
    assert positions[1] == pytest.approx(positions[0], abs=1e-9)


# ------------------------------------------------------------------ against Optiland


def check_against_optiland(zmx_path: str):
    """Import the file and compare each object point's rays with Optiland's trace of it.

    Returns the import's state and notes, and the largest differences found (chief, marginal).
    """
    state, notes = load_state(zmx_path)
    optic = optiland_of(zmx_path)
    max_field = float(optic.fields.max_field)
    relative = [(float(f.x) / max_field, float(f.y) / max_field) for f in optic.fields.fields]
    optiland_chief, optiland_marginal = optiland_image_positions(optic, relative)
    chief, marginal = image_positions(state, len(relative))
    primary = state.fields[: len(relative)]
    assert all(isinstance(point, ObjectPoint) for point in primary)
    return state, notes, (chief, optiland_chief), (marginal, optiland_marginal)


@pytest.mark.parametrize(
    ("aperture_line", "field_type", "fields_y"),
    [
        ("OBNA 0.05 0 0", 1, "0 2 5"),  # object-space NA, object heights
        ("ENPD 6", 0, "0 1.5 3"),  # entrance pupil diameter, field angles (degrees)
        ("OBNA 0.08 0 0", 3, "0 1 2"),  # real image heights
        ("FNUM 6 0 0", 2, "0 1 2"),  # image-space F/#, paraxial image heights
    ],
    ids=[
        "object NA and heights",
        "EPD and angles",
        "NA and real image heights",
        "F/# and paraxial",
    ],
)
def test_each_object_point_is_traced_as_optiland_traces_the_file(
    tmp_path, aperture_line, field_type, fields_y
):
    zmx_path = write_singlet(tmp_path, aperture_line, field_type, fields_y)
    state, notes, (chief, optiland_chief), (marginal, optiland_marginal) = check_against_optiland(
        zmx_path
    )

    assert state.has_finite_object and not state.source_gap_locked
    assert len(state.fields) == 3
    assert state.elements[0].z - state.source_z == pytest.approx(OBJECT_DISTANCE_MM)
    chief_error = np.abs(np.array(chief) - np.array(optiland_chief)).max(axis=1)
    marginal_error = np.abs(np.array(marginal) - np.array(optiland_marginal)).max(axis=1)
    # The chief rays and the on-axis marginal ray (which sets the NA) are Optiland's, and so is
    # the marginal ray of an off-axis point: both go to the edge of the entrance pupil (#220;
    # a round cone about the chief ray differed by up to 0.023 mm of 10 mm at the image).
    assert chief_error.max() < 1e-6
    assert marginal_error.max() < 1e-6


def test_fields_in_x_and_negative_heights_are_traced_as_optiland_traces_them(tmp_path):
    zmx_path = write_singlet(tmp_path, fields_y="0 2 -3", fields_x="0 1.5 0")
    state, _, (chief, optiland_chief), _ = check_against_optiland(zmx_path)

    heights = {(point.height_x_mm, point.height_y_mm) for point in state.fields}
    assert heights == {(0.0, 0.0), (1.5, 2.0), (0.0, -3.0)}  # in Zemax's directions: x, y up
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 1e-6


def test_the_object_stays_put_when_the_first_lens_moves(tmp_path):
    model = OpticalModel()
    model.load_zmx(write_singlet(tmp_path))
    source_z = model.state.source_z
    assert not model.state.source_gap_locked

    model.move_element(0, model.state.elements[0].z + 20.0)

    assert model.state.source_z == source_z
    assert model.state.elements[0].z - source_z == pytest.approx(OBJECT_DISTANCE_MM + 20.0)


# An object 100 mm in front of a surface in air that is the stop, then 50 mm to a paraxial lens.
LEADING_AIR_ZMX = """VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
ENPD 5
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.55 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ 100
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.0
  DISZ 50
SURF 2
  TYPE PARAXIAL
  CURV 0.0
  DISZ 100
  PARM 1 50
  PARM 2 1
SURF 3
  TYPE STANDARD
  CURV 0.0
  DISZ 0
"""


def test_the_object_distance_is_measured_to_the_first_surface_not_the_first_lens(tmp_path):
    zmx_path = tmp_path / "leading_air.zmx"
    zmx_path.write_text(LEADING_AIR_ZMX, encoding="utf-8")
    state, notes = load_state(str(zmx_path))

    # The lens is 150 mm from the object; the stop, which is the entrance pupil, 100 mm. The
    # stop is an aperture as wide as the entrance pupil, which the fields fill (#554).
    assert state.first_lens_z() - state.source_z == pytest.approx(150.0)
    assert state.elements[0].z - state.source_z == pytest.approx(100.0)
    assert state.elements[0].is_stop and state.fields_fill_stop
    assert state.fields[0].numerical_aperture == pytest.approx(2.5 / np.hypot(100.0, 2.5))
    assert not any("chief rays" in note for note in notes)  # on axis: nothing to miss


def test_an_object_far_away_is_put_on_the_bench_behind_the_start_of_the_axis(tmp_path):
    state, _ = load_state(write_singlet(tmp_path, object_distance_mm=400.0))

    assert state.source_z >= 0.0
    assert state.elements[0].z - state.source_z == pytest.approx(400.0)


def test_wavelengths_are_on_axis_points_and_the_heights_tell_the_colours_apart(tmp_path):
    path = Path(write_singlet(tmp_path))
    text = path.read_text().replace("FTYP 1 0 3 1", "FTYP 1 0 3 2")  # 3 fields, 2 wavelengths
    path.write_text(text.replace("WAVM 1 0.55 1", "WAVM 1 0.55 1\nWAVM 2 0.65 1"))
    state, notes = load_state(str(path))

    assert [point.wavelength_nm for point in state.fields] == [550.0] * 3 + [650.0]
    assert (state.fields[3].height_x_mm, state.fields[3].height_y_mm) == (0.0, 0.0)
    assert state.fields[3].numerical_aperture == state.fields[0].numerical_aperture
    assert state.colour_rule == ColourRule.ANGLE
    assert any("other wavelength as an on-axis point" in note for note in notes)


def test_a_floating_stop_in_air_is_filled_and_the_chief_rays_pass_its_centre(tmp_path):
    zmx_path = stop_behind_the_lens(tmp_path, aperture_line="FLOA")
    state, notes, (chief, optiland_chief), (marginal, optiland_marginal) = check_against_optiland(
        zmx_path
    )

    assert state.fields_fill_stop
    assert not any("chief rays" in note for note in notes)
    # Aimed through the stop's centre, the chief rays are Optiland's. Its rays go through the
    # paraxial pupil, not the real stop's rim, so the marginal rays differ by the pupil's
    # aberration: up to 0.9 mm of a 10 mm blur here.
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 1e-3
    assert np.abs(np.array(marginal) - np.array(optiland_marginal)).max() < 1.0


def test_a_stop_behind_the_lens_is_filled_with_an_object_na_too_and_the_chief_rays_pass_its_centre(
    tmp_path,
):
    # Until #204 only a floating stop was filled; an object NA left the chief rays aimed at the
    # first lens's centre, up to 0.118 mm off the stop's, so the chief rays landed 0.023 mm off
    # Optiland's. An interior stop is now always filled: they are Optiland's to 3.4e-7 mm.
    zmx_path = stop_behind_the_lens(tmp_path, aperture_line="OBNA 0.05 0 0")
    state, notes, (chief, optiland_chief), (marginal, optiland_marginal) = check_against_optiland(
        zmx_path
    )

    assert state.fields_fill_stop
    assert not any("chief rays" in note for note in notes)
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 1e-5  # 3.4e-7 measured
    # Optiland's rays go through the paraxial pupil, ours fill the real stop: 0.018 mm apart.
    assert np.abs(np.array(marginal) - np.array(optiland_marginal)).max() < 0.05


def test_a_stop_in_front_of_the_first_lens_is_not_filled_and_the_chief_ray_miss_is_reported(
    tmp_path,
):
    # The one case the importer still measures (it was also the case for a stop behind the lens
    # before #204): the stop 50 mm in front of the lens, so Zemax's chief rays cross the lens off
    # its centre, where RayCrafter aims them.
    path = Path(write_singlet(tmp_path, "OBNA 0.05 0 0", stop_surface=""))
    text = path.read_text().replace(
        "DISZ 150.0\nSURF 1\n",
        "DISZ 100.0\nSURF 1\n  STOP\n"
        "  TYPE STANDARD\n  CURV 0.0\n  DIAM 4 0 0 0 1\n  DISZ 50\nSURF 2\n",
        1,
    )
    text = text.replace(
        "SURF 2\n  TYPE STANDARD\n  CURV -0.02", "SURF 3\n  TYPE STANDARD\n  CURV -0.02"
    )
    text = text.replace(
        "SURF 3\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0",
        "SURF 4\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0",
    )
    path.write_text(text)
    state, notes = load_state(str(path))

    assert not state.fields_fill_stop
    (note,) = [note for note in notes if "chief rays" in note]
    assert "centre of the first lens (surface 2)" in note and "up to 2.5 mm" in note
    assert "stop is elsewhere (surface 1)" in note and "in front of it" in note


def front_stop_file(
    tmp_path: Path, aperture_line: str, stop_lines: str, gap_mm: float = 50.0, name: str = "front"
) -> str:
    """The singlet with its stop moved to a flat surface in air ``gap_mm`` in front of it (the
    object stays 150 mm from the lens), carrying ``stop_lines`` (its aperture lines)."""
    path = Path(write_singlet(tmp_path, aperture_line, stop_surface=""))
    text = path.read_text().replace(
        "DISZ 150.0\nSURF 1\n",
        f"DISZ {150.0 - gap_mm!r}\nSURF 1\n  STOP\n  TYPE STANDARD\n  CURV 0.0\n{stop_lines}"
        f"  DISZ {gap_mm!r}\nSURF 1\n",
        1,
    )
    numbered, number = [], 0
    for line in text.split("\n"):  # renumber the surfaces
        if line.startswith("SURF "):
            line, number = f"SURF {number}", number + 1
        numbered.append(line)
    written = tmp_path / f"{name}.zmx"
    written.write_text("\n".join(numbered), encoding="utf-8")
    return str(written)


def test_a_stop_the_file_floats_in_front_of_the_first_lens_is_filled_and_its_rays_are_optilands(
    tmp_path,
):
    # #547: "float by stop size", as Save ZMX writes a stop the fields fill. With nothing in front
    # of the stop it is its own paraxial pupil: Optiland's rays (and Zemax's) fill it.
    zmx_path = front_stop_file(tmp_path, "FLOA", '  DIAM 2 1 0 0 1 ""\n  CLAP 0 2 0\n')
    state, notes, (chief, optiland_chief), (marginal, optiland_marginal) = check_against_optiland(
        zmx_path
    )

    stop = state.elements[0]
    assert isinstance(stop, PlacedAperture) and stop.is_stop and state.fields_fill_stop
    assert stop.diameter_mm == pytest.approx(4.0)
    assert not any("chief rays" in note or "ray aiming" in note for note in notes)
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 1e-6
    assert np.abs(np.array(marginal) - np.array(optiland_marginal)).max() < 1e-6


def test_a_front_stop_smaller_than_an_object_na_clips_the_cone_and_is_not_filled(tmp_path):
    # With an object-space NA the cone is the file's, and a 4 mm stop 100 mm out (the NA's
    # pupil there is 10 mm across) only clips it, as Zemax does: not filled, which would
    # override the NA (the marginal ray -1.248 mm at the image, not Optiland's -3.496, #547).
    zmx_path = front_stop_file(tmp_path, "OBNA 0.05 0 0", "  CLAP 0 2 0\n")
    state, notes = load_state(zmx_path)
    optic = optiland_of(zmx_path)

    assert not state.fields_fill_stop
    assert not any(element.is_stop for element in state.elements)
    assert state.fields[0].numerical_aperture == pytest.approx(0.05)
    _, marginal = image_positions(state, 1)
    _, optiland_marginal = optiland_image_positions(optic, [(0.0, 0.0)])
    assert marginal[0] == pytest.approx(optiland_marginal[0], abs=1e-6)


def test_a_floating_stop_on_a_concave_first_face_is_imported_as_before(tmp_path):
    # A stop dummy with DISZ 0 on the lens's concave front is not clear of it: no aperture is
    # made there (it would overlap the lens, #547), and the rays are Optiland's.
    path = Path(front_stop_file(tmp_path, "FLOA", '  DIAM 4 1 0 0 1 ""\n', gap_mm=0.0))
    path.write_text(path.read_text().replace("CURV 0.02\n", "CURV -0.02\n", 1))
    state, _, (chief, optiland_chief), _ = check_against_optiland(str(path))

    assert not any(isinstance(element, PlacedAperture) for element in state.elements)
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 1e-6


def test_a_floating_stop_stepped_back_behind_the_first_lens_stays_in_z_order(tmp_path):
    # Patent files (e.g. US04174151-1) put the stop first and step back with a negative
    # thickness: the stop is behind the first lens's front along the axis, so it is not a stop
    # in front of the lenses (#547), and the elements stay in z order.
    path = Path(front_stop_file(tmp_path, "FLOA", '  DIAM 3 1 0 0 1 ""\n', gap_mm=-3.0))
    state, _ = load_state(str(path))

    z_values = [element.z for element in state.elements]
    assert z_values == sorted(z_values)
    assert not any(
        isinstance(element, PlacedAperture) and element.z < state.elements[0].z
        for element in state.elements
    )


def test_a_filled_stop_in_front_of_the_first_lens_comes_back_from_zmx_with_the_same_rays(tmp_path):
    # #547: an ACT508-200-A imaging points 300 mm away through a filled stop 260 mm in front
    # of it. The stop came back as an aperture that was not the stop, the chief rays aimed at
    # the lens's centre, off the stop's: the stop blocked much of the off-axis points' light.
    state = OpticalModel().state  # one ACT508-200-A
    (lens,) = state.elements
    lens.z = 300.0
    state.source_z, state.source_gap_locked = 0.0, False
    state.image_z = lens.back_z + 590.0
    state.elements.insert(0, PlacedAperture(z=40.0, diameter_mm=8.0))
    state.fields = [
        ObjectPoint(height_y_mm=height, numerical_aperture=0.05, wavelength_nm=550.0)
        for height in (0.0, 5.0, 10.0)
    ]
    set_stop(state, 0)
    state.fields_fill_stop = True
    path = str(tmp_path / "front_stop.zmx")
    save_zmx(state, path)

    back, notes = load_state(path)

    assert back.fields_fill_stop and back.elements[0].is_stop
    assert not any("chief rays" in note for note in notes)
    shift = back.elements[0].z - state.elements[0].z
    assert back.image_z - shift == pytest.approx(state.image_z)
    for written, read in zip(state.fields, back.fields, strict=True):
        expected, got = hexapolar_rays(state, written), hexapolar_rays(back, read)
        passed = np.asarray(expected.i) > 0
        assert np.array_equal(np.asarray(got.i) > 0, passed)
        for axis in "xy":
            assert np.asarray(getattr(got, axis))[passed] == pytest.approx(
                np.asarray(getattr(expected, axis))[passed], abs=1e-9
            )


def front_stop_bench(front: str):
    """Object points 150 mm in front of a stop the fields fill on the front of the first element,
    a concave mirror (spherical or parabolic) or a lens, imaged 300 mm behind it."""
    model = OpticalModel(empty=True)
    if front == "lens":
        model.add_lens("LB1676-A")  # biconvex: its front is curved
        heights_mm, numerical_aperture = (0.0, 5.0), 0.05
    else:
        conic = -1.0 if front == "parabolic mirror" else 0.0
        mirror = make_mirror(100.0, diameter_mm=25.4, radius_mm=-200.0, conic=conic)
        model.insert_elements([mirror])
        heights_mm, numerical_aperture = (0.0, 0.5), 0.1
    state = model.state
    state.source_gap_locked = False
    state.source_z = state.elements[0].z - 150.0
    state.image_z = state.elements[0].z + 300.0
    state.fields = [
        ObjectPoint(height_y_mm=height, numerical_aperture=numerical_aperture, wavelength_nm=550.0)
        for height in heights_mm
    ]
    set_stop(state, 0)
    state.fields_fill_stop = True
    return state


@pytest.mark.parametrize("front", ["spherical mirror", "parabolic mirror", "lens"])
def test_a_filled_stop_on_a_curved_first_face_comes_back_from_zmx_with_the_same_rays(
    tmp_path, front
):
    # #550: the file's stop on the front of the first element, floated, with real aiming. It
    # came back unfilled, the rays aimed at the plane of the face's vertex, not at the face: the
    # off-axis point lost light at the mirror's rim (432 of 469 rays got through, not 469), and
    # the rays at the image moved by up to 0.08 mm (0.005 mm behind the lens).
    state = front_stop_bench(front)
    path = str(tmp_path / "front_face_stop.zmx")
    save_zmx(state, path)

    back, notes = load_state(path)

    assert back.fields_fill_stop and back.elements[0].is_stop
    assert any("real ray aiming is reproduced" in note for note in notes)
    for written, read in zip(state.fields, back.fields, strict=True):
        expected, got = hexapolar_rays(state, written, 12), hexapolar_rays(back, read, 12)
        passed = np.asarray(expected.i) > 0
        assert np.array_equal(np.asarray(got.i) > 0, passed)
        for axis in "xy":
            assert np.asarray(getattr(got, axis))[passed] == pytest.approx(
                np.asarray(getattr(expected, axis))[passed], abs=1e-9
            )
    # Optiland reads the file's real aiming and traces the same rays.
    optic = optiland_of(path)
    max_field = float(optic.fields.max_field)
    relative = [(float(f.x) / max_field, float(f.y) / max_field) for f in optic.fields.fields]
    optiland_chief, optiland_marginal = optiland_image_positions(optic, relative)
    chief, marginal = image_positions(back, len(relative))
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 1e-5
    assert np.abs(np.array(marginal) - np.array(optiland_marginal)).max() < 1e-4


@pytest.mark.parametrize("front", ["spherical mirror", "lens"])
def test_a_filled_front_stop_smaller_than_its_element_fills_only_the_files_stop(tmp_path, front):
    # #550 review: a file that floats a 5 mm stop on the front of a 25.4 mm lens or mirror. The
    # fields fill the file's stop, a fraction of the rim, not the rim (0.889 mm off Optiland's
    # marginal ray behind the lens, 1.81 mm behind the mirror).
    path = tmp_path / "small_stop.zmx"
    save_zmx(front_stop_bench(front), str(path))
    text = path.read_text()
    stop_block = text[text.index("SURF 1\n") : text.index("SURF 2\n")]
    small = re.sub(r"  DIAM \S+", "  DIAM 5", re.sub(r"  CLAP .*\n", "", stop_block))
    path.write_text(text.replace(stop_block, small))

    state, notes, (chief, optiland_chief), (marginal, optiland_marginal) = check_against_optiland(
        str(path)
    )

    assert state.fields_fill_stop and state.stop_fill_fraction < 1.0
    assert any("fill 0." in note for note in notes)
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 1e-5
    assert np.abs(np.array(marginal) - np.array(optiland_marginal)).max() < 1e-4


@pytest.mark.parametrize("front", ["spherical mirror", "lens"])
def test_object_points_filling_part_of_a_front_stop_come_back_filling_the_same_part(
    tmp_path, front
):
    # #557: Save ZMX writes the part the fields fill as the stop's semi-diameter (DIAM), which
    # Zemax's floating stop fills, under the rim's clear aperture. It wrote the whole rim.
    state = front_stop_bench(front)
    state.stop_fill_fraction = 0.4
    path = str(tmp_path / "part_of_the_stop.zmx")
    save_zmx(state, path)

    back, _ = load_state(path)

    assert back.fields_fill_stop and back.stop_fill_fraction == pytest.approx(0.4, rel=1e-9)
    for written, read in zip(state.fields, back.fields, strict=True):
        expected, got = hexapolar_rays(state, written, 12), hexapolar_rays(back, read, 12)
        assert np.array_equal(np.asarray(got.i) > 0, np.asarray(expected.i) > 0)
        for axis in "xy":
            assert np.asarray(getattr(got, axis)) == pytest.approx(
                np.asarray(getattr(expected, axis)), abs=1e-9
            )


ZEMAX_FILES = Path(__file__).parents[1] / "data" / "zemax"


def test_optiland_still_aims_a_floating_stop_at_its_clear_aperture():
    # optiland_fix.md, "A floating stop's real aiming fills its clear aperture" (#557): when this
    # fails, Optiland aims at the semi-diameter, as Zemax, and the workaround can go.
    optic = optiland_of(str(ZEMAX_FILES / "floating_stop_diam5_clap12p7.zmx"))
    optic.ray_tracer.set_aiming("iterative")
    optic.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55)
    assert float(np.asarray(optic.surfaces.y)[1][0]) == pytest.approx(12.7, abs=1e-5)


def rays_on_the_stop(state, light, rings: int = 12):
    """How far from the axis (mm) a field's rays (hexapolar, ``rings`` rings) reach on the stop
    surface, the blocked ones too, and how many get to the image."""
    optic = build_optic(state)
    index = stop_index(state)
    surface = state.surface_range(index)[0] + stop_surface_number(state.elements[index])
    pupil_x, pupil_y = pupil_points("hexapolar", rings)
    rays = trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
    x, y = np.asarray(optic.surfaces.x)[surface], np.asarray(optic.surfaces.y)[surface]
    return float(np.max(np.hypot(x, y))), int(np.sum(np.asarray(rays.i) > 0)), rays


def test_a_floating_stop_under_a_wider_clear_aperture_is_filled_to_its_semi_diameter():
    # #557, evaluation floating_stop_diam5_clap12p7: an LB1676-A whose curved front is the stop,
    # "float by stop size" with real aiming, DIAM 5 under a CLAP of 12.7. Zemax (OpticStudio
    # 24.1.3) fills the semi-diameter: its rays reach 5.000 mm on the stop (EPD 10.000 mm) and
    # none is stopped. The import filled the 12.7 mm clear aperture, as Optiland's real aiming
    # does: unfilled, rays at 12.700 / 12.673 mm, -1.0712 mm at the image, not -0.1820.
    state, notes = load_state(str(ZEMAX_FILES / "floating_stop_diam5_clap12p7.zmx"))

    assert state.fields_fill_stop
    assert state.stop_fill_fraction == pytest.approx(5.0 / 12.7)
    assert any("the stop's semi-diameter in the file" in note for note in notes)
    # Zemax's top marginal ray (pupil y = 1) at the image, for the object at 0 and 5 mm.
    zemax_marginal_y_mm = (-0.18199615358167698, -10.03678740537989)
    _, marginal = image_positions(state, 2)
    for light, (_, marginal_y), zemax_y in zip(
        state.fields, marginal, zemax_marginal_y_mm, strict=True
    ):
        reach_mm, through, _ = rays_on_the_stop(state, light)
        assert reach_mm == pytest.approx(5.0, abs=1e-5)  # Zemax: 5.000 at both fields
        assert through == 469  # Zemax: none stopped
        assert marginal_y == pytest.approx(zemax_y, abs=1e-6)


def test_a_floating_stop_over_a_smaller_clear_aperture_sends_rays_to_its_semi_diameter():
    # #557, evaluation floating_stop_diam12p7_clap5: the same file with DIAM 12.7 over a CLAP
    # of 5. Zemax's rays reach 12.700 mm on the stop (EPD 25.400 mm) and the 5 mm clear aperture
    # stops 408 of the 469 rays of each field. The import's object points had the cone of
    # Optiland's real aiming, to the clear aperture: 5.000 mm on the stop, none stopped.
    state, _ = load_state(str(ZEMAX_FILES / "floating_stop_diam12p7_clap5.zmx"))

    # The stop's rim (the face's 5 mm clear aperture) is narrower than the pupil: not filled,
    # the points' cone reaches the stop's semi-diameter and the rim blocks the outer rays.
    assert not state.fields_fill_stop
    on_axis_reach_mm, _, _ = rays_on_the_stop(state, state.fields[0])
    assert on_axis_reach_mm == pytest.approx(12.7, abs=1e-6)
    for light in state.fields:
        reach_mm, through, _ = rays_on_the_stop(state, light)
        assert reach_mm == pytest.approx(12.7, abs=0.03)  # off axis, 12.727 (Zemax 12.700)
        assert through == 469 - 408
    # Zemax's ray at pupil y = 1/3 (4.23 mm on the stop) at the image, for 0 and 5 mm.
    for light, zemax_y in zip(state.fields, (-0.1436724808723815, -9.99841071865298), strict=True):
        optic = build_optic(state)
        rays = trace_rays(
            optic, launch_rays(state, light, optic, np.zeros(1), np.full(1, 1.0 / 3.0))
        )
        assert float(np.asarray(rays.y)[0]) == pytest.approx(zemax_y, abs=2e-3)


@pytest.mark.parametrize(
    ("source_in_front_mm", "medium"), [(0.0, "air"), (5.0, "air"), (-5.0, WATER)]
)
def test_a_diverging_beams_stop_at_its_source_plane_comes_back_filled(
    tmp_path, source_in_front_mm, medium
):
    # #554: a diverging beam (a point source 200 mm away) on, 5 mm in front of, or (in water,
    # #553) 5 mm behind an 8 mm aperture in front of an AC254-100-A. Save ZMX puts the stop at
    # the source plane, with the beam's width as the entrance pupil diameter. It came back as
    # object points aimed at the lens, not through the stop: 0.13 to 0.51 mm off at the image.
    model = OpticalModel(empty=True)
    model.state.fields[0] = replace(
        model.state.fields[0],
        diameter_mm=5.0,
        angle_deg=3.0,
        vergence_dioptres=-5.0,
        wavelength_nm=550.0,
    )
    model.add_aperture(diameter_mm=8.0)
    model.add_lens("AC254-100-A")
    model.set_gap_medium(0, medium)
    model.set_image_z(model.state.elements[-1].back_z + 140.0)
    model.state.source_z = model.state.elements[0].z - source_in_front_mm
    path = str(tmp_path / "diverging.zmx")
    save_zmx(model.state, path)

    back, notes = load_state(path)

    assert back.fields_fill_stop and back.has_finite_object
    (stop,) = [element for element in back.elements if element.is_stop]
    assert isinstance(stop, PlacedAperture) and stop.diameter_mm == pytest.approx(5.0)
    assert stop.medium_after == medium
    assert not any("chief rays" in note for note in notes)
    (written,), (read,) = model.state.fields, back.fields[:1]
    expected, got = hexapolar_rays(model.state, written), hexapolar_rays(back, read)
    for axis in "xy":
        assert np.asarray(getattr(got, axis)) == pytest.approx(
            np.asarray(getattr(expected, axis)), abs=1e-6
        )
    # Optiland traces the file's rays alike (its water, a model glass, is 1e-5 off in index).
    tolerance_mm = 1e-6 if medium == "air" else 2e-4
    optic = optiland_of(path)
    (optiland_chief,), (optiland_marginal,) = optiland_image_positions(optic, [(0.0, 1.0)])
    (chief,), (marginal,) = image_positions(back, 1)
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < tolerance_mm
    assert np.abs(np.array(marginal) - np.array(optiland_marginal)).max() < tolerance_mm


def entrance_pupil_stop_file(tmp_path: Path, aiming: str, stop_lines: str = "") -> str:
    """An object 100 mm in front of a stop in air, 20 mm in front of an N-BK7 biconvex singlet
    (R 50 mm, 5 mm thick) imaging it 100 mm behind; the aperture an entrance pupil diameter of
    5 mm; object heights 0, 3 and 5 mm. ``stop_lines`` are added to the stop's surface."""
    raim = {"off": "RAIM 0 0 1 1 0 1 0 0 0", "real": "RAIM 0 2 1 1 0 1 0 0 0"}[aiming]
    text = f"""VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
ENPD 5
GCAT SCHOTT
{raim}
FTYP 1 0 3 1 0 0 0
XFLN 0 0 0
YFLN 0 3 5
WAVM 1 0.55 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ 100
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.0
  DISZ 20
{stop_lines}SURF 2
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0
  FLAP 0 20 0
SURF 3
  TYPE STANDARD
  CURV -0.02
  DISZ 100
  FLAP 0 20 0
SURF 4
  TYPE STANDARD
  CURV 0.0
  DISZ 0
"""
    path = tmp_path / f"entrance_pupil_{aiming}.zmx"
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("aiming", ["off", "real"])
def test_a_stop_in_front_sized_by_an_entrance_pupil_diameter_is_filled(tmp_path, aiming):
    # #554 review: a Zemax file of the kind Save ZMX writes for a diverging beam's stop at its
    # source plane, with either aiming. The stop, with nothing in front of it, is its own
    # entrance pupil, 5 mm across: the points' rays fill it, as Optiland's do.
    path = entrance_pupil_stop_file(tmp_path, aiming)

    state, notes = load_state(path)

    assert state.fields_fill_stop
    (stop,) = [element for element in state.elements if element.is_stop]
    assert isinstance(stop, PlacedAperture) and stop.diameter_mm == pytest.approx(5.0)
    assert not any("chief rays" in note for note in notes)
    optiland_chief, optiland_marginal = optiland_image_positions(
        optiland_of(path), [(0.0, 0.0), (0.0, 0.6), (0.0, 1.0)]
    )
    chief, marginal = image_positions(state, 3)
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 1e-9
    assert np.abs(np.array(marginal) - np.array(optiland_marginal)).max() < 1e-6


def test_a_clear_aperture_narrower_than_the_entrance_pupil_is_the_stop_filled(tmp_path):
    # A 3 mm clear aperture on the stop, under a 5 mm entrance pupil diameter: Zemax's rays
    # beyond 1.5 mm are clipped there, so the light is the 3 mm stop filled. RayCrafter's top
    # marginal ray is Optiland's ray at 0.6 of the file's pupil, the clear aperture's edge.
    path = entrance_pupil_stop_file(tmp_path, "off", "  CLAP 0 1.5 0\n")

    state, _ = load_state(path)

    assert state.fields_fill_stop
    (stop,) = [element for element in state.elements if element.is_stop]
    assert stop.diameter_mm == pytest.approx(3.0)
    optic = optiland_of(path)
    _, marginal = image_positions(state, 3)
    for (_, height_y), relative_height in zip(marginal, (0.0, 0.6, 1.0), strict=True):
        optic.trace_generic(0.0, relative_height, 0.0, 0.6, 0.55)
        assert height_y == pytest.approx(float(np.asarray(optic.surfaces.y)[-1][0]), abs=1e-6)


def hexapolar_rays(state, light, rings: int = 6):
    """The rays of a field (hexapolar, ``rings`` rings) traced through the bench to the image."""
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", rings)
    return trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))


def stop_behind_the_lens(tmp_path: Path, aperture_line: str) -> str:
    """The singlet with its stop moved to a 6 mm wide surface in air 5 mm behind it."""
    path = Path(write_singlet(tmp_path, aperture_line, 1, "0 1 2", stop_surface=""))
    text = path.read_text().replace("DISZ 100\n  FLAP 0 20 0", "DISZ 5\n  FLAP 0 20 0")
    text = text.replace(
        "SURF 3\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0",
        "SURF 3\n  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 80\n  DIAM 6 0 0 0 1\n"
        "SURF 4\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0",
    )
    path.write_text(text)
    return str(path)


def object_in_glass(tmp_path: Path, glass_line: str) -> str:
    """The singlet with its object in the glass given (a GLAS line's text)."""
    path = Path(write_singlet(tmp_path))
    path.write_text(
        path.read_text().replace("DISZ 150.0\n", f"DISZ 150.0\n  GLAS {glass_line}\n", 1)
    )
    return str(path)


def test_an_object_in_a_model_glass_is_in_a_medium_and_its_rays_are_optilands(tmp_path):
    # The file's OBNA is the NA in the glass, n sin(theta): so is RayCrafter's.
    zmx_path = object_in_glass(tmp_path, "___BLANK 1 0 1.4 60 0 0 0 0 0 0")
    state, notes, (chief, optiland_chief), (marginal, optiland_marginal) = check_against_optiland(
        zmx_path
    )

    assert state.source_medium == model_glass_name(1.4, 60.0)
    assert state.fields[0].numerical_aperture == pytest.approx(0.05, rel=1e-6)
    assert any("the object is in Custom" in note for note in notes)
    # RayCrafter's model glass is Zemax's formula (#240); Optiland's reader uses its own Abbe
    # model, whose index differs by ~1e-6, so the chief rays agree to a few 1e-6 mm and the marginal to ~1e-5.
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 5e-6
    # The on-axis marginal ray sets the NA (the off-axis ones differ, see the test above).
    assert np.abs(np.array(marginal[0]) - np.array(optiland_marginal[0])).max() < 2e-5


def test_an_object_in_water_is_in_the_built_in_medium(tmp_path):
    state, _ = load_state(object_in_glass(tmp_path, "WATER 0 0 1.33 55"))

    assert state.source_medium == WATER
    # n sin(theta) with RayCrafter's water, whose index is 0.1 % from the one Optiland took.
    assert state.fields[0].numerical_aperture == pytest.approx(0.05, rel=3e-3)


def test_an_object_in_a_catalogue_glass_is_in_a_medium_and_its_rays_are_optilands(tmp_path):
    """#200: Optiland takes the same catalogue data, so the rays agree as in air."""
    zmx_path = object_in_glass(tmp_path, "N-BK7 0 0 1.5 64")
    state, notes, (chief, optiland_chief), (marginal, optiland_marginal) = check_against_optiland(
        zmx_path
    )

    assert state.source_medium == "N-BK7"
    assert state.fields[0].numerical_aperture == pytest.approx(0.05, rel=1e-6)
    assert any("the object is in N-BK7" in note for note in notes)
    assert np.abs(np.array(chief) - np.array(optiland_chief)).max() < 5e-6
    assert np.abs(np.array(marginal[0]) - np.array(optiland_marginal[0])).max() < 2e-5


def test_a_virtual_object_is_still_a_converging_beam(tmp_path):
    state, _ = load_state(write_singlet(tmp_path, object_distance_mm=-500.0, fields_y="0 2 5"))

    assert not state.has_finite_object
    assert state.fields[0].vergence_dioptres == pytest.approx(2.0)


def test_a_file_optiland_cannot_trace_gets_an_on_axis_point_and_a_default_na_with_notes(
    tmp_path, monkeypatch
):
    zmx_path = write_singlet(tmp_path)

    def cannot_aim(*arguments, **keywords):
        raise RuntimeError("cannot aim")

    monkeypatch.setattr("optiland.optic.Optic.trace_generic", cannot_aim)
    state, notes = load_state(zmx_path)

    assert [(point.height_x_mm, point.height_y_mm) for point in state.fields] == [(0.0, 0.0)]
    assert state.fields[0].numerical_aperture == 0.1
    assert any("numerical aperture could not be worked out" in note for note in notes)
    assert any("could not be traced to the object" in note for note in notes)


# ------------------------------------------------------------- a high NA (#311)

OLYMPUS_20X_WATER = (
    Path(__file__).parent.parent / "data" / "zemax" / "olympus_20x_water_us6501603_gauss_stop.zmx"
)


def test_a_high_na_water_objective_is_read_with_the_na_of_the_real_marginal_ray():
    # The file asks for real ray aiming, and its 10.43 mm stop is far from the paraxial pupil:
    # the ray aimed by the paraxial pupil has NA 0.725. A real ray from the object reaches the
    # stop's 5.215 mm edge at NA 0.9411 (a bisection on the launch angle gave the same, #311).
    state, notes = load_state(str(OLYMPUS_20X_WATER))

    assert state.fields[0].numerical_aperture == pytest.approx(0.941, abs=0.005)
    assert not any("numerical aperture" in note for note in notes)


def test_a_high_na_bench_comes_back_from_zmx_with_its_na(tmp_path):
    original = basic_microscope()
    # fields_fill_stop makes save_zmx write real ray aiming, which the import then uses.
    original = replace(
        original,
        fields_fill_stop=True,
        fields=[replace(point, numerical_aperture=0.9) for point in original.fields],
    )
    path = str(tmp_path / "high_na.zmx")
    save_zmx(original, path)

    state, _ = load_state(path)

    assert [point.numerical_aperture for point in state.fields] == pytest.approx(
        [0.9] * len(original.fields), abs=0.005
    )
