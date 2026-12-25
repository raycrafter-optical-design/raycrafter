"""Tests of loading Zemax files back into a bench (``raycrafter.core.zmx_import``)."""

import math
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
    beam_at_first_lens,
)
from raycrafter.core.materials import WATER
from raycrafter.core.state import ColourRule, VignettingFactors
from raycrafter.core.zmx_errors import read_zmx_text
from raycrafter.core.zmx_import import ZmxImportError, _read_optic, load_zmx
from tests.act508 import act508_model


@pytest.fixture
def mixed_bench() -> OpticalModel:
    """A catalogue doublet, a flipped one, a paraxial lens and a converging beam."""
    model = act508_model()
    model.add_lens("AC254-050-A")
    model.flip_lens(1)
    model.insert_element(model.make_paraxial_lens(-80.0, z=300.0))
    model.state.image_z = 400.0
    model.state.selected_field.vergence_dioptres = 2.0
    return model


def test_a_saved_design_loads_back_the_same(mixed_bench, tmp_path):
    zmx_path = str(tmp_path / "design.zmx")
    mixed_bench.save_zmx(zmx_path)
    original = mixed_bench.state

    loaded = load_zmx(zmx_path, mixed_bench.catalog)
    lenses = loaded.state.elements
    assert [lens.part_number for lens in lenses] == [lens.part_number for lens in original.elements]
    assert [lens.flipped for lens in lenses] == [False, True, False]
    assert [lens.z for lens in lenses] == pytest.approx([lens.z for lens in original.elements])
    assert lenses[2].paraxial_focal_length_mm == -80.0
    assert loaded.state.image_z == pytest.approx(400.0)
    assert loaded.state.selected_field.vergence_dioptres == pytest.approx(2.0)
    assert loaded.notes == []

    # Same optics, so the same focal length.
    efl_before = mixed_bench.trace_fast().summary.effective_focal_length
    mixed_bench.state = loaded.state
    assert mixed_bench.trace_fast().summary.effective_focal_length == pytest.approx(efl_before)


def test_a_vendor_zmx_file_is_recognised_as_the_catalogue_lens(tmp_path):
    model = OpticalModel()
    zmx_path = tmp_path / "LC1054.zmx"
    zmx_path.write_text(model.catalog["LC1054"].zmx_text, encoding="utf-8")
    lens = load_zmx(str(zmx_path), model.catalog).state.elements[0]
    assert lens.part_number == "LC1054" and lens.is_negative


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("part_number", ["LA1131-B", "LJ1014L1-A", "69847", "LA1131"])
def test_a_coated_lens_comes_back_as_the_coated_part(part_number, flipped, tmp_path):
    """#508: variants of one lens differ only in the coating, so the file names the part. With
    a medium behind the source too, whose marker is a comment as well."""
    model = OpticalModel(empty=True)
    model.add_lens(part_number)
    if flipped:
        model.flip_lens(0)
    model.set_gap_medium(0, WATER)
    path = tmp_path / "coated.zmx"
    model.save_zmx(path)
    (lens,) = load_zmx(path, model.catalog).state.elements
    assert (lens.part_number, lens.vendor) == (part_number, model.state.lenses[0].vendor)
    assert lens.flipped is model.state.lenses[0].flipped
    assert lens.medium_after == WATER


def test_the_named_part_is_used_only_if_its_prescription_is_the_files(tmp_path):
    model = OpticalModel(empty=True)
    model.add_lens("LA1131-B")
    path = tmp_path / "named.zmx"
    model.save_zmx(path)
    saved = path.read_text()
    for comment, expected in (
        ("  COMM la1131-b\n", "LA1131-B"),
        ("  COMM LA1509-B\n", "LA1131"),  # another lens
        ("  COMM first lens\n", "LA1131"),
        ("", "LA1131"),  # as before there was a comment: the first in the catalogue
    ):
        path.write_text(saved.replace("  COMM LA1131-B\n", comment))
        assert load_zmx(path, model.catalog).state.lenses[0].part_number == expected


def test_a_lens_not_in_the_catalogue_keeps_its_prescription(mixed_bench, tmp_path):
    zmx_path = tmp_path / "modified.zmx"
    mixed_bench.save_zmx(str(zmx_path))
    lens = mixed_bench.state.elements[0]
    # Change the first curvature slightly, so no catalogue lens matches.
    text = zmx_path.read_text()
    old_curvature = f"CURV {1.0 / lens.surfaces[0].radius:.16E}"
    assert old_curvature in text
    zmx_path.write_text(text.replace(old_curvature, "CURV 1.0E-02", 1))

    loaded = load_zmx(str(zmx_path), mixed_bench.catalog)
    imported = loaded.state.elements[0]
    assert imported.part_number == "Imported lens 1"
    assert imported.surfaces[0].radius == pytest.approx(100.0)
    assert imported.semi_aperture == pytest.approx(lens.semi_aperture)  # from the file's CLAP
    assert not imported.is_negative
    assert any("not in the catalogue" in note for note in loaded.notes)


# A small Zemax file written by hand, in the style of a laser scanning system: the stop (a
# scan mirror) is in air 40 mm in front of a biconvex N-BK7 singlet, then the image.
# SURFACES_AFTER_LENS is replaced by the surfaces each test wants between lens and image.
SCANNER_ZMX = """VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
ENPD 4
GCAT SCHOTT
FTYP 0 0 3 1 0 0 0
XFLN 0 0 0
YFLN 0 4 8
WAVM 1 0.55 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ INFINITY
SURF 1
  COMM scan mirror
  STOP
  TYPE STANDARD
  CURV 0.0
  DISZ 40
SURF 2
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0
  FLAP 0 12.7 0
SURF 3
  TYPE STANDARD
  CURV -0.02
  DISZ 30
  FLAP 0 12.7 0
SURFACES_AFTER_LENS
SURF IMAGE_NUMBER
  TYPE STANDARD
  CURV 0.0
  DISZ 0
"""


def write_scanner_zmx(tmp_path, surfaces_after_lens: list[str] = ()) -> str:
    """Write SCANNER_ZMX with the given surface blocks (text after "SURF n") after the lens."""
    blocks = [
        f"SURF {number}\n{block.strip(chr(10))}"
        for number, block in enumerate(surfaces_after_lens, start=4)
    ]
    text = SCANNER_ZMX.replace("SURFACES_AFTER_LENS", "\n".join(blocks))
    text = text.replace("IMAGE_NUMBER", str(4 + len(blocks))).replace("\n\n", "\n")
    zmx_path = tmp_path / "scanner.zmx"
    zmx_path.write_text(text, encoding="utf-8")
    return str(zmx_path)


def test_fields_are_aimed_through_a_stop_in_front_of_the_first_lens(tmp_path):
    zmx_path = write_scanner_zmx(tmp_path)
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    fields = loaded.state.fields
    assert [field.angle_deg for field in fields] == [0.0, 4.0, 8.0]
    # Defined at the stop, where every chief ray crosses the axis, so they reach the lens
    # 40 mm on, off axis.
    assert loaded.state.elements[0].z - loaded.state.source_z == pytest.approx(40.0)
    assert [field.offset_mm for field in fields] == [0.0, 0.0, 0.0]
    expected_offsets = [40.0 * np.tan(np.radians(field.angle_deg)) for field in fields]
    at_lens = [beam_at_first_lens(loaded.state, field).offset_mm for field in fields]
    assert at_lens == pytest.approx(expected_offsets)
    assert loaded.state.colour_rule == ColourRule.ANGLE
    assert len(set(field_colours(loaded.state))) == 3  # each angle its own colour

    # Each beam lands where Optiland, tracing the file itself, puts it, with the same spot.
    model = OpticalModel()
    model.state = loaded.state
    spots = model.trace_fast().spots
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(zmx_path)
    for field, spot in zip(fields, spots):
        relative_field = field.angle_deg / 8.0
        optic.trace_generic(0.0, relative_field, 0.0, 0.0, 0.55)
        chief_ray_y = float(np.asarray(optic.surfaces.y)[-1][0])
        assert spot.position_y[0] == pytest.approx(chief_ray_y, abs=1e-9)  # ray 0: the centre

        optic.trace(0.0, relative_field, 0.55, 6, "hexapolar")
        x, y = np.asarray(optic.surfaces.x)[-1], np.asarray(optic.surfaces.y)[-1]
        rms_radius = np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2))
        # Optiland counts every ray alike, so compare with RayCrafter's rays counted so.
        assert np.sqrt(spot.x.var() + spot.y.var()) == pytest.approx(rms_radius, rel=1e-6)


def test_apertures_in_the_file_are_read_reported_or_respected(tmp_path):
    zmx_path = write_scanner_zmx(
        tmp_path,
        [
            # A baffle in air that blocks the 8 degree beam, which reaches 8 mm off axis here.
            "  COMM baffle\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  CLAP 0 5 0",
            # A glass cube with a 12 x 16 mm rectangular aperture (which Optiland ignores).
            "  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0\n"
            "  SQAP 6 8 0",
            "  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  SQAP 6 8 0",
            # A paraxial lens drawn 2 mm across, with no aperture: Zemax blocks nothing there.
            '  TYPE PARAXIAL\n  CURV 0.0\n  PARM 1 50\n  PARM 2 1\n  DISZ 50\n  DIAM 1 1 0 0 1 ""',
        ],
    )
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    _singlet, baffle, cube, paraxial = loaded.state.elements
    notes = "\n".join(loaded.notes)

    # A rectangular lens now (#416), no longer the circle inside it.
    assert cube.rectangle_mm == pytest.approx((12.0, 16.0)) and not cube.is_negative
    assert cube.semi_aperture == pytest.approx(8.0) and "rectangular" not in notes
    assert "no clear aperture" not in notes

    # Kept at its drawn size, which blocks rays Zemax would let through; the user is told.
    assert paraxial.semi_aperture == pytest.approx(1.0)
    assert "Paraxial f=+50 mm has no aperture in the file" in notes
    assert "RayCrafter blocks rays outside the size the file draws it (2 mm across)" in notes

    # The baffle is now an aperture of the file's size, which blocks the rays Zemax blocks.
    assert baffle.diameter_mm == pytest.approx(10.0)
    assert 'Surface 4 ("baffle") has a 10 mm round aperture in air; it was imported as' in notes
    assert "it blocks some of the file's rays, as in Zemax" in notes


def test_a_rectangle_on_a_paraxial_lens_becomes_the_circle_inside_it(tmp_path):
    """A paraxial lens has no rectangle (#416): the circle inside the file's, with a note."""
    zmx_path = write_scanner_zmx(
        tmp_path,
        ["  TYPE PARAXIAL\n  CURV 0.0\n  PARM 1 50\n  PARM 2 1\n  DISZ 50\n  SQAP 3 5 0"],
    )
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    paraxial = loaded.state.elements[-1]
    assert paraxial.is_paraxial and paraxial.semi_aperture == pytest.approx(3.0)
    assert any("6 x 10 mm rectangular aperture" in note for note in loaded.notes)
    assert any("6 mm circle inside it" in note for note in loaded.notes)


def test_a_surface_of_another_shape_is_refused(mixed_bench, tmp_path):
    """An odd asphere (a toroid with a flat section is read as a cylinder now, #403)."""
    zmx_path = tmp_path / "odd_asphere.zmx"
    mixed_bench.save_zmx(str(zmx_path))
    text = zmx_path.read_text().replace("TYPE STANDARD", "TYPE ODDASPHE")
    zmx_path.write_text(text)
    with pytest.raises(ZmxImportError, match="odd_asphere"):
        load_zmx(str(zmx_path), mixed_bench.catalog)


def test_new_design_empties_the_bench(mixed_bench):
    mixed_bench.new_design()
    assert mixed_bench.state.elements == [] and len(mixed_bench.state.fields) == 1


def test_a_value_that_is_not_a_number_is_an_import_error(tmp_path):
    """A bad number in a line RayCrafter reads (SQAP) once escaped as ValueError and closed the
    GUI (found in review). From Optiland 0.7.0 its reader reads SQAP too, and fails first."""
    zmx_path = Path(write_scanner_zmx(tmp_path))
    text = zmx_path.read_text(encoding="utf-8").replace("  DISZ 5\n", "  DISZ 5\n  SQAP 5 x\n", 1)
    zmx_path.write_text(text, encoding="utf-8")
    with pytest.raises(ZmxImportError, match="not a number|could not convert"):
        load_zmx(str(zmx_path), OpticalModel().catalog)


FOLD_45_ABOUT_X = [
    "  TYPE COORDBRK\n  CURV 0.0\n  PARM 1 0\n  PARM 2 0\n  PARM 3 45\n  PARM 4 0\n  PARM 5 0\n  DISZ 0",
    "  TYPE STANDARD\n  CURV 0.0\n  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0\n  DISZ 0\n  SQAP 20 30 0",
    "  TYPE COORDBRK\n  CURV 0.0\n  PARM 1 0\n  PARM 2 0\n  PARM 3 45\n  PARM 4 0\n  PARM 5 0\n  DISZ -10",
]


def test_comments_and_apertures_after_a_fold_are_read_by_the_files_surface_numbers(tmp_path):
    """Optiland absorbs the fold's three surfaces; the text read for comments and apertures
    must have gone through the same unfolding, or its surfaces would not line up (#152)."""
    zmx_path = write_scanner_zmx(
        tmp_path,
        [
            *FOLD_45_ABOUT_X,
            # After one mirror the file counts distance backwards.
            "  COMM baffle\n  TYPE STANDARD\n  CURV 0.0\n  DISZ -10\n  CLAP 0 5 0",
            "  TYPE STANDARD\n  CURV 0.0\n  DISZ -10\n  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0\n"
            "  SQAP 6 8 0",
            "  TYPE STANDARD\n  CURV 0.0\n  DISZ -10\n  SQAP 6 8 0",
        ],
    )
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    singlet, mirror, baffle, cube = loaded.state.elements
    notes = "\n".join(loaded.notes)

    assert mirror.shape.value == "rectangle" and (mirror.width_mm, mirror.length_mm) == (40, 60)
    assert cube.rectangle_mm == pytest.approx((12.0, 16.0))  # x and y as before the fold
    assert 'Surface 7 ("baffle") has a 10 mm round aperture in air' in notes
    assert baffle.diameter_mm == pytest.approx(10.0)  # behind the mirror, in front of the cube
    # The fold sits 30 mm behind the lens, and the cube 10 mm further on.
    assert mirror.z == pytest.approx(singlet.back_z + 30.0)
    assert cube.z == pytest.approx(mirror.z + 10.0 + 10.0)


def test_a_file_whose_image_is_beyond_a_fold_has_the_same_image_distance(tmp_path):
    zmx_path = write_scanner_zmx(tmp_path, FOLD_45_ABOUT_X)
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    singlet = loaded.state.elements[0]
    # 30 mm to the fold and 10 mm on to the image, whichever way the file counts.
    assert loaded.state.image_z == pytest.approx(singlet.back_z + 30.0 + 10.0)


# The scanner file with its stop moved onto the lens (#106): STOP_SURFACE is 2 (the front) or
# 3 (the back); a floating stop (FLOA) sets the beam's size, otherwise the entrance pupil does.
def write_stop_on_lens_zmx(tmp_path, stop_surface: int, floating: bool, raim: str = "real") -> str:
    """The scanner file with the stop on a lens surface, floating or with an entrance pupil;
    ``raim`` is the file's ray aiming ("real", "paraxial", "off", or "" for no RAIM line)."""
    text = SCANNER_ZMX.replace("SURFACES_AFTER_LENS\n", "").replace("IMAGE_NUMBER", "4")
    text = text.replace("  STOP\n", "")
    stop_lines = '  STOP\n  DIAM 3 1 0 0 1 ""\n' if floating else "  STOP\n"  # semi-diameter 3 mm
    text = text.replace(f"SURF {stop_surface}\n", f"SURF {stop_surface}\n{stop_lines}", 1)
    text = text.replace("ENPD 4\n", "FLOA\n" if floating else "ENPD 4\n")
    if raim:
        text = text.replace("GCAT SCHOTT\n", f"GCAT SCHOTT\n{RAIM_LINES[raim]}\n")
    zmx_path = tmp_path / "stop_on_lens.zmx"
    zmx_path.write_text(text, encoding="utf-8")
    return str(zmx_path)


@pytest.mark.parametrize("raim", ["off", "paraxial"])
def test_a_stop_on_the_front_of_a_lens_is_marked_and_not_filled_by_an_entrance_pupil(
    tmp_path, raim
):
    # With real aiming a curved front is filled (#572, ``test_zmx_front_stop_aiming``).
    zmx_path = write_stop_on_lens_zmx(tmp_path, stop_surface=2, floating=False, raim=raim)
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    lens = loaded.state.elements[0]
    assert lens.is_stop
    assert not any(surface.is_own_stop for surface in lens.surfaces)  # the front is the default
    assert not loaded.state.fields_fill_stop  # the beam is the pupil, not the stop


def test_a_floating_stop_on_the_back_of_a_lens_is_marked_and_filled_by_real_aiming(tmp_path):
    zmx_path = write_stop_on_lens_zmx(tmp_path, stop_surface=3, floating=True)
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    lens = loaded.state.elements[0]
    assert lens.is_stop
    assert [surface.is_own_stop for surface in lens.surfaces] == [False, True]
    assert loaded.state.fields_fill_stop
    # Zemax's floating stop is the stop surface's semi-diameter, 3 mm, not the 12.7 mm FLAP
    # (#557): the fields fill that part of the lens's rim, and a note says so.
    assert loaded.state.stop_fill_fraction == pytest.approx(3.0 / 12.7)
    stop_notes = [note for note in loaded.notes if "stop" in note and "ray aiming" not in note]
    assert len(stop_notes) == 1 and "the stop's semi-diameter in the file" in stop_notes[0]


def test_a_stop_in_front_of_the_first_lens_is_not_made_an_element(tmp_path):
    loaded = load_zmx(write_scanner_zmx(tmp_path), OpticalModel().catalog)
    assert not any(element.is_stop for element in loaded.state.elements)
    assert not loaded.state.fields_fill_stop


def test_an_image_inside_glass_is_an_image_in_a_medium(tmp_path):
    # A glass block from behind the lens right up to the image, as for a sample chamber.
    block = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 12\n  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0"
    zmx_path = write_scanner_zmx(tmp_path, [block])
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    wall = loaded.state.elements[1]
    assert wall.medium_after == loaded.state.image_medium() == "N-BK7"  # (#200)
    assert loaded.state.image_z - wall.z == pytest.approx(12.0)
    assert any("Surface 4 is a flat face with N-BK7 behind it" in note for note in loaded.notes)

    # The rays meet the image where they do in the file's own system.
    model = OpticalModel()
    model.state = loaded.state
    spot = model.trace_fast().spots[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(zmx_path)
    optic.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55)  # the top of the pupil
    marginal_y = float(np.asarray(optic.surfaces.y)[-1][0])
    assert np.max(spot.y) == pytest.approx(marginal_y, abs=1e-9)


@pytest.mark.parametrize("field_type", [2, 3], ids=["paraxial image height", "real image height"])
def test_fields_given_as_image_heights_become_beam_angles(tmp_path, field_type):
    zmx_path = Path(write_scanner_zmx(tmp_path))
    text = zmx_path.read_text().replace("FTYP 0 0 3 1", f"FTYP {field_type} 0 3 1")
    text = text.replace("YFLN 0 4 8", "YFLN 0 1.5 3")
    zmx_path.write_text(text)
    loaded = load_zmx(str(zmx_path), OpticalModel().catalog)
    angles = [field.angle_deg for field in loaded.state.fields]
    assert angles[0] == pytest.approx(0.0, abs=1e-9) and 0.0 < angles[1] < angles[2]
    assert any("1.5 mm is" in note for note in loaded.notes)
    assert loaded.state.colour_rule == ColourRule.ANGLE

    # The chief ray at each angle lands at the image height the file asked for.
    model = OpticalModel()
    model.state = loaded.state
    heights = [spot.position_y[0] for spot in model.trace_fast().spots]
    if field_type == 3:  # real: exactly there
        assert heights == pytest.approx([0.0, 1.5, 3.0], abs=1e-6)
    else:  # paraxial: where a lens without aberrations would put it
        assert heights == pytest.approx([0.0, 1.5, 3.0], rel=0.05, abs=1e-9)


# A stop in air 20 mm behind SCANNER_ZMX's lens, then 10 mm to the image.
STOP_BEHIND_LENS = "  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  DIAM 1.9 0 0 0 1"


def write_rear_stop_zmx(
    tmp_path, angles: str = "0", stop: str = STOP_BEHIND_LENS, raim: str = "real"
) -> Path:
    """SCANNER_ZMX with its stop moved from the front to a surface behind the lens, and the
    file's ray aiming ("real", "paraxial", "off", or "" for no RAIM line)."""
    zmx_path = Path(write_scanner_zmx(tmp_path, [stop]))
    text = zmx_path.read_text().replace("  STOP\n", "", 1) if stop else zmx_path.read_text()
    if raim:
        text = text.replace("GCAT SCHOTT\n", f"GCAT SCHOTT\n{RAIM_LINES[raim]}\n")
    count = len(angles.split())
    text = text.replace("FTYP 0 0 3 1", f"FTYP 0 0 {count} 1").replace(
        "YFLN 0 4 8", f"YFLN {angles}"
    )
    zmx_path.write_text(text)
    return zmx_path


def test_a_stop_in_air_behind_the_lens_becomes_the_aperture_the_fields_fill(tmp_path):
    zmx_path = write_rear_stop_zmx(tmp_path)
    loaded = load_zmx(str(zmx_path), OpticalModel().catalog)
    lens, stop = loaded.state.elements
    assert stop.is_stop and loaded.state.fields_fill_stop
    assert stop.z - lens.z == pytest.approx(5.0 + 30.0)
    # The file draws it 3.8 mm across (DIAM 1.9), but the pupil there, for its ENPD 4, is twice
    # the height of the on-axis marginal ray (Optiland, tracing the file): that is its size.
    pupil_mm = 2.0 * marginal_ray_height_at_stop_mm(zmx_path)
    assert pupil_mm < 3.8
    assert stop.diameter_mm == pytest.approx(pupil_mm)
    assert any("imported as an aperture" in note for note in loaded.notes)
    # The on-axis beam fills it: nothing is blocked.
    model = OpticalModel()
    model.state = loaded.state
    assert transmitted_share(model.state, model.state.fields[0]) == 1.0


def marginal_ray_height_at_stop_mm(zmx_path) -> float:
    """Optiland's own trace of the file: the on-axis marginal ray's height at the stop."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(zmx_path))
    optic.trace_generic(0.0, 0.0, 0.0, 1.0, float(optic.wavelengths.primary_wavelength.value))
    return abs(float(np.asarray(optic.surfaces.y)[int(optic.surfaces.stop_index)][0]))


def transmitted_share(state, field) -> float:
    """The share of a 217-ray hexapolar pattern of the field that reaches the image."""
    from raycrafter.core.field_launch import (
        pupil_points,
        transmitted,
    )
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
        trace_rays,
    )

    pupil_x, pupil_y = pupil_points("hexapolar", 8)
    optic = build_optic(state)
    rays = trace_rays(optic, launch_rays(state, field, optic, pupil_x, pupil_y))
    return float(transmitted(rays).mean())


def test_a_stop_in_air_behind_the_lens_is_kept_for_a_tilted_beam_which_is_aimed_through_it(
    tmp_path,
):
    # Formerly the stop was left out, as the tilted beam (2 degrees), centred on the lens, missed
    # it. The fields now fill it: the chief ray goes through its centre, and the beam passes.
    loaded = load_zmx(str(write_rear_stop_zmx(tmp_path, angles="0 2")), OpticalModel().catalog)
    assert len(loaded.state.elements) == 2 and loaded.state.fields_fill_stop
    assert not any("not made an aperture" in note for note in loaded.notes)
    assert transmitted_share(loaded.state, loaded.state.fields[1]) == 1.0


def test_a_floating_stop_in_air_is_filled(tmp_path):
    zmx_path = write_rear_stop_zmx(tmp_path)
    zmx_path.write_text(zmx_path.read_text().replace("ENPD 4\n", "FLOA\n"))
    loaded = load_zmx(str(zmx_path), OpticalModel().catalog)
    stop = loaded.state.elements[1]
    assert stop.diameter_mm == pytest.approx(3.8)
    assert loaded.state.fields_fill_stop


def test_a_stop_at_the_image_moves_the_image_behind_it(tmp_path):
    stop = "  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n  DIAM 1.9 0 0 0 1"
    loaded = load_zmx(str(write_rear_stop_zmx(tmp_path, stop=stop)), OpticalModel().catalog)
    aperture = loaded.state.elements[1]
    assert loaded.state.image_z - aperture.z == pytest.approx(1.0)
    assert any("image plane was moved back 1 mm" in note for note in loaded.notes)


def test_surfaces_zemax_is_set_to_ignore_are_left_out(tmp_path):
    # A thick, strongly curved block behind the lens, both its surfaces ignored: neither they
    # nor their thicknesses are part of the system.
    ignored = "  HIDE 0 0 0 0 0 1 0 0 0 0\n  TYPE STANDARD\n  CURV 0.1\n  DISZ 7"
    zmx_path = write_scanner_zmx(tmp_path, [ignored + "\n  GLAS N-BK7 0 0 1.5 40", ignored])
    model = OpticalModel()
    loaded = load_zmx(zmx_path, model.catalog)
    plain = load_zmx(write_scanner_zmx(tmp_path), model.catalog)
    assert len(loaded.state.elements) == 1
    assert loaded.state.image_z == pytest.approx(plain.state.image_z)
    assert "Left out the surfaces Zemax is set to ignore: 4, 5." in loaded.notes


RAIM_LINES = {
    "real": "RAIM 0 2 1 1 0 1 0 0 0",
    "paraxial": "RAIM 1.0E-8 1 1 1 0 0",
    "off": "RAIM 0 0 1 1 0 0 0 0 0 1",
}


def interior_stop_text(raim: str, floating: bool = False) -> str:
    """A BK7 singlet and a 6 mm wide stop in air behind it, with the file's RAIM line."""
    from tests.test_unit.test_zmx_unfold import BK7, plain, zmx_text

    blocks = [
        plain("INFINITY"),
        plain(4, 0.02, BK7),
        plain(20, -0.01),
        plain(30, 0.0, "STOP", 'DIAM 3 1 0 0 1 ""'),
        plain(0),
    ]
    text = zmx_text(blocks).replace("GCAT SCHOTT\n", f"GCAT SCHOTT\n{RAIM_LINES[raim]}\n")
    return text.replace("ENPD 4\n", "FLOA\n") if floating else text


@pytest.mark.parametrize("floating", [False, True], ids=["pupil diameter", "float by stop"])
def test_an_interior_stop_is_filled_by_real_aiming_and_the_note_says_so(tmp_path, floating):
    from tests.test_unit.test_zmx_unfold import load

    loaded = load(tmp_path, interior_stop_text("real", floating))
    assert loaded.state.fields_fill_stop
    (note,) = [note for note in loaded.notes if "ray aiming" in note]
    assert "real ray aiming is reproduced" in note and "#204" not in note


@pytest.mark.parametrize("floating", [False, True], ids=["pupil diameter", "float by stop"])
@pytest.mark.parametrize("raim", ["paraxial", "off", None])
def test_an_interior_stop_with_aiming_off_or_paraxial_is_aimed_at_the_paraxial_pupil(
    tmp_path, raim, floating
):
    from tests.test_unit.test_zmx_unfold import load

    text = interior_stop_text("real", floating)
    text = text.replace(RAIM_LINES["real"] + "\n", RAIM_LINES[raim] + "\n" if raim else "")
    loaded = load(tmp_path, text)
    state = loaded.state
    assert not state.fields_fill_stop
    notes = [note for note in loaded.notes if "ray aiming" in note]
    assert "paraxial entrance pupil" in notes[0] and "#204" in notes[0]
    assert ("approximated" in " ".join(loaded.notes)) == (raim == "paraxial")
    # The beam is the file's pupil (ENPD 4 mm; for a floating stop, Optiland's paraxial pupil).
    first = state.fields[0]
    assert first.diameter_mm == pytest.approx(4.0 if not floating else first.diameter_mm)
    assert not first.round_across_beam
    # Each beam's centre passes through the paraxial entrance pupil (Optiland's EPL).
    pupil_z_mm = 100.0 + paraxial_entrance_pupil_distance_mm(text, tmp_path)
    lens_z_mm = state.elements[0].z
    for field in state.fields:
        expected = -(pupil_z_mm - state.source_z) * math.tan(math.radians(field.angle_deg))
        assert field.offset_mm == pytest.approx(expected, abs=1e-6)
    assert state.source_z == pytest.approx(lens_z_mm)


def test_a_file_whose_only_edit_is_an_ignored_surface_is_still_aimed_at_the_pupil(tmp_path):
    # #212: relay_custom_spha has aiming off and four surfaces Zemax ignores; they used to make
    # the import fill the stop, as for a folded file, so that the stop's pupil mapping (not the
    # entrance pupil's) set the rays.
    from tests.test_unit.test_zmx_unfold import BK7, load, plain, zmx_text

    ignored = plain(0, 0.0, "HIDE 0 0 0 0 0 1 0 0 0 0")
    blocks = [
        plain("INFINITY"),
        ignored,
        plain(4, 0.02, BK7),
        plain(20, -0.01),
        plain(30, 0.0, "STOP", 'DIAM 3 1 0 0 1 ""'),
        plain(0),
    ]
    text = zmx_text(blocks).replace("GCAT SCHOTT\n", f"GCAT SCHOTT\n{RAIM_LINES['off']}\n")
    loaded = load(tmp_path, text)
    assert any("Left out the surfaces Zemax is set to ignore" in note for note in loaded.notes)
    assert not loaded.state.fields_fill_stop
    assert any("paraxial entrance pupil" in note for note in loaded.notes)


def paraxial_entrance_pupil_distance_mm(text: str, tmp_path) -> float:
    """Optiland's entrance pupil location of the file, from its first surface."""
    from tests.test_unit.test_zmx_unfold import write

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(write(tmp_path, text, name="pupil_reference.zmx")))
    return float(np.ravel(optic.paraxial.EPL())[0])


def test_a_stop_at_the_front_keeps_the_files_pupil_and_says_aiming_made_no_difference(tmp_path):
    from tests.test_unit.test_zmx_unfold import BK7, load, plain, zmx_text

    # A flat front: the vertex plane is the stop, so the aiming does make no difference. A
    # curved front is filled (#572, ``test_zmx_front_stop_aiming``).
    stop = plain(4, 0.0, "STOP", 'DIAM 3 1 0 0 1 ""', BK7)
    text = zmx_text([plain("INFINITY"), stop, plain(100, -0.02), plain(0)])
    loaded = load(tmp_path, text.replace("GCAT SCHOTT\n", f"GCAT SCHOTT\n{RAIM_LINES['real']}\n"))
    assert not loaded.state.fields_fill_stop
    assert loaded.state.fields[0].diameter_mm == 4.0  # the file's ENPD
    (note,) = [note for note in loaded.notes if "ray aiming" in note]
    assert "makes no difference" in note and "#204" not in note
    plain_file = load(tmp_path, text)  # no RAIM line: nothing said
    assert not [note for note in plain_file.notes if "ray aiming" in note]


def test_a_stop_rim_wider_than_the_pupil_zemax_fills_gets_a_fill_fraction(tmp_path):
    from tests.test_unit.test_zmx_unfold import BK7, load, plain, write, zmx_text

    # The stop is the second lens's front, a rim of 4 mm radius (DIAM 4); the file's 4 mm
    # entrance pupil gives the marginal ray there a height of about 1.4 mm (Optiland, tracing
    # the file), so the fields fill 1.4 / 4 of the stop.
    blocks = [
        plain("INFINITY"),
        plain(4, 0.02, BK7),
        plain(20, -0.01),
        plain(4, 0.0, "STOP", 'DIAM 4 1 0 0 1 ""', BK7),
        plain(30, 0.0),
        plain(0),
    ]
    text = zmx_text(blocks).replace("GCAT SCHOTT\n", f"GCAT SCHOTT\n{RAIM_LINES['real']}\n")
    loaded = load(tmp_path, text)
    assert loaded.state.fields_fill_stop
    pupil_mm = marginal_ray_height_at_stop_mm(write(tmp_path, text, name="reference.zmx"))
    assert 1.3 < pupil_mm < 1.5
    assert loaded.state.stop_fill_fraction == pytest.approx(pupil_mm / 4.0)
    (note,) = [note for note in loaded.notes if "stop's rim" in note]
    assert f"{pupil_mm:.4g} mm" in note and "fields fill" in note and "#204" in note
    # RayCrafter's pupil then is the pupil Optiland's real aiming fills (RMS about the centroid).
    from raycrafter.core.field_launch import (
        pupil_points,
    )
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
        trace_rays,
    )

    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference_optic = load_zemax_file(write(tmp_path, text, name="reference.zmx"))
    reference_optic.ray_tracer.set_aiming("robust")
    ours = build_optic(loaded.state)
    wavelength_um = float(reference_optic.wavelengths.primary_wavelength.value)
    reference = reference_optic.trace_generic(
        np.zeros(len(pupil_x)), np.full(len(pupil_x), 1.0), pupil_x, pupil_y, wavelength_um
    )
    field = loaded.state.fields[-1]
    rays = trace_rays(ours, launch_rays(loaded.state, field, ours, pupil_x, pupil_y))

    def spot_rms_mm(result) -> float:
        x_mm, y_mm = np.asarray(result.x, dtype=float), np.asarray(result.y, dtype=float)
        return float(np.sqrt(np.mean((x_mm - x_mm.mean()) ** 2 + (y_mm - y_mm.mean()) ** 2)))

    assert float(np.asarray(rays.y, dtype=float)[0]) == pytest.approx(
        float(np.asarray(reference.y, dtype=float)[0]), abs=1e-3
    )
    assert spot_rms_mm(rays) == pytest.approx(spot_rms_mm(reference), rel=1e-3)


def test_a_patent_lens_with_real_ray_aiming_is_traced_as_optiland_aims_the_file(tmp_path):
    # US05917663-2 (UTF-16, as saved): F/2.9, stop in air, RAIM real, fields to 21 mm image
    # height. Reference: Optiland reading the file itself, with its real ray aiming, on a
    # hexapolar pattern over the inner half of the pupil (the lens rims, which Optiland does
    # not read, block nothing there). Before #204 RayCrafter lost the chief ray of the two
    # off-axis fields (a beam centred on the first lens misses the stop). The fields are given
    # as real image heights, and Optiland turns those into angles with its paraxial aiming; the
    # reference is therefore the file with the fields given as the angles RayCrafter solved
    # for its own (stop-centred) chief rays, which must land on the file's heights.
    from raycrafter.core.field_launch import (
        pupil_points,
        transmitted,
    )
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
        trace_rays,
    )

    original = Path(__file__).parent.parent / "data" / "zemax" / "US05917663-2_patent_lens.zmx"
    # The file's SK55 is Schott's (it lists SCHOTT first), which RayCrafter now uses, but
    # Optiland's reader takes Hikari's Q-SK55S for the name, and the numbers below were measured
    # with that glass. Naming it makes both programs read the same glass.
    text = original.read_bytes().decode("utf-16").replace("GLAS SK55", "GLAS Q-SK55S")
    path = tmp_path / "patent_lens.zmx"
    path.write_bytes(text.encode("utf-16"))
    loaded = load_zmx(str(path), OpticalModel().catalog)
    state = loaded.state
    assert state.fields_fill_stop
    assert any("real ray aiming is reproduced" in note for note in loaded.notes)
    assert any("aimed through the stop" in note for note in loaded.notes)

    # The file's angles, as RayCrafter has them, in place of its image heights.
    file_heights_mm = [0.0, 15.0, 21.0]  # the file's YFLN, real image heights
    angles_deg = [field.angle_deg for field in state.fields[:3]]
    angle_text = text.replace("FTYP 3 0 3 3", "FTYP 0 0 3 3").replace(
        "YFLN 0 1.5E+1 2.1E+1", f"YFLN 0 {angles_deg[1]!r} {angles_deg[2]!r}"
    )
    angle_path = tmp_path / "patent_lens_angles.zmx"
    angle_path.write_bytes(angle_text.encode("utf-16"))

    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    pupil_x, pupil_y = 0.5 * pupil_x, 0.5 * pupil_y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(angle_path))
    optic.ray_tracer.set_aiming("robust")
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    ray_count = len(pupil_x)
    ours = build_optic(state)
    for number, (field, height_mm) in enumerate(zip(state.fields[:3], file_heights_mm)):
        reference = optic.trace_generic(
            np.zeros(ray_count),
            np.full(ray_count, angles_deg[number] / angles_deg[2]),
            pupil_x,
            pupil_y,
            wavelength_um,
        )
        rays = trace_rays(ours, launch_rays(state, field, ours, pupil_x, pupil_y))
        assert transmitted(rays).all()
        # RayCrafter's chief ray lands on the height the file asked for, as Zemax's does.
        assert float(np.asarray(rays.y)[0]) == pytest.approx(height_mm, abs=1e-6)
        assert float(np.asarray(reference.y)[0]) == pytest.approx(height_mm, abs=1e-3)
        spot_rms_um = []
        for result in (reference, rays):
            y_mm, x_mm = np.asarray(result.y, dtype=float), np.asarray(result.x, dtype=float)
            spot_rms_um.append(
                1000.0 * np.sqrt(np.mean((x_mm - x_mm.mean()) ** 2 + (y_mm - y_mm.mean()) ** 2))
            )
        assert spot_rms_um[1] == pytest.approx(spot_rms_um[0], rel=1e-3)


def test_a_patent_lens_with_aiming_off_is_launched_at_the_paraxial_pupil_as_optiland_aims_it(
    tmp_path,
):
    # US08964096-2 (UTF-16, as saved): F/1.5, a stop in air, RAIM off, fields 0, 16 and 23 degrees.
    # Reference: Optiland reading the file with its default, paraxial aiming (no rays are aimed
    # at the stop), on a hexapolar pattern of 8 rings over the whole pupil, with RayCrafter's
    # glasses (``_read_optic``: Optiland 0.7.0 makes LASFN8 a model glass of n_d 1.5, as its
    # database lacks it) and without the lens rims. RayCrafter's chief rays must land where
    # Optiland's do. Its spots are not compared: its lens rims, sized in the file by Zemax's own
    # vignetting factors (VCY, VDY, ...), block rays (RayCrafter passes 1.00, 0.70 and 0.41 of the
    # rays).
    from raycrafter.core.field_launch import (
        pupil_points,
        transmitted,
    )
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
        trace_rays,
    )

    path = Path(__file__).parent.parent / "data" / "zemax" / "US08964096-2_patent_lens.zmx"
    loaded = load_zmx(str(path), OpticalModel().catalog)
    state = loaded.state
    assert not state.fields_fill_stop
    assert any("paraxial entrance pupil" in note for note in loaded.notes)
    assert len(state.elements) == 6  # the stop in air blocks nothing, so it is not an element

    pupil_x, pupil_y = pupil_points("hexapolar", 8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = _read_optic(read_zmx_text(path))
    for surface in optic.surfaces.surfaces:
        surface.aperture = None
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    ray_count = len(pupil_x)
    # Measured on this file (Optiland 0.7.0, trace_generic): chief ray y, and RMS radius about
    # the centroid of the spot of the whole pupil, compressed by the file's vignetting factors
    # (Optiland 0.6.3 compressed it twice, evaluation#92, and gave 6.00, 6.86 and 10.01 um).
    expected = [(0.0, 5.95), (14.5329, 36.93), (21.2776, 107.92)]
    ours = build_optic(state)
    assert [field.angle_deg for field in state.fields[:3]] == [0.0, 16.0, 23.0]
    assert state.fields[0].diameter_mm == pytest.approx(34.2380, abs=1e-3)  # Optiland's EPD
    for field, (chief_mm, rms_um) in zip(state.fields[:3], expected):
        reference = optic.trace_generic(
            np.zeros(ray_count),
            np.full(ray_count, field.angle_deg / 23.0),
            pupil_x,
            pupil_y,
            wavelength_um,
        )
        y_mm, x_mm = np.asarray(reference.y, dtype=float), np.asarray(reference.x, dtype=float)
        assert y_mm[0] == pytest.approx(chief_mm, abs=1e-3)
        spot_rms_um = 1000.0 * np.sqrt(
            np.mean((x_mm - x_mm.mean()) ** 2 + (y_mm - y_mm.mean()) ** 2)
        )
        assert spot_rms_um == pytest.approx(rms_um, abs=0.01)
        # The file's vignetting factors (#222) move the pupil's centre, so Optiland's centred
        # chief ray is the one of the beam without them.
        centred = replace(field, vignetting=VignettingFactors())
        rays = trace_rays(ours, launch_rays(state, centred, ours, pupil_x, pupil_y))
        assert transmitted(rays)[0]
        assert float(np.asarray(rays.y, dtype=float)[0]) == pytest.approx(chief_mm, abs=1e-3)
    # The file's factors (VDYN, VCXN, VCYN of its three fields) are the beams' own (#222), and
    # each beam pivots about the paraxial entrance pupil (#224).
    assert state.fields[0].vignetting.is_default
    assert state.fields[1].vignetting == VignettingFactors(
        decenter_y=-0.136107092675, compress_x=0.25, compress_y=0.21198389616
    )
    assert state.fields[2].vignetting.compress_x == pytest.approx(0.4)
    assert len({light.pivot_z_mm for light in state.fields[:3]}) == 1
    assert state.fields[0].pivot_z_mm == pytest.approx(129.591, abs=1e-3)


def test_vignetting_factors_in_the_file_are_applied_and_noted(tmp_path):
    from tests.test_unit.test_zmx_unfold import load

    text = interior_stop_text("real")
    assert not [note for note in load(tmp_path, text).notes if "vignetting" in note]
    with_factors = text.replace("GCAT SCHOTT\n", "GCAT SCHOTT\nVCYN 0 0.2 0.4 0 0 0 0 0 0 0 0 0\n")
    (note,) = [note for note in load(tmp_path, with_factors).notes if "vignetting" in note]
    assert "VCY" in note
    assert "same window of the pupil as Zemax takes" in note


def test_a_galvo_file_keeps_its_fields_unfilled_and_says_nothing_about_ray_aiming():
    path = Path(__file__).parent.parent / "data" / "zemax" / "twinkle_scan_lens.zmx"
    loaded = load_zmx(str(path), OpticalModel().catalog)
    assert not loaded.state.fields_fill_stop
    assert not [note for note in loaded.notes if "ray aiming" in note]


# --- Zemax's pupil apodization (#199) ---


def saved_with_apodization(model: OpticalModel, gfac: str | None, tmp_path) -> str:
    """The design saved as a ZMX file whose GFAC line is ``gfac`` (None: no such line)."""
    path = tmp_path / "apodized.zmx"
    model.set_beam_profile("uniform")
    model.save_zmx(str(path))
    lines = [line for line in path.read_text().split("\n") if not line.startswith("GFAC ")]
    if gfac is not None:
        first_surface = next(n for n, line in enumerate(lines) if line.startswith("SURF "))
        lines.insert(first_surface, f"GFAC {gfac}")
    path.write_text("\n".join(lines))
    return str(path)


def singlet_bench() -> OpticalModel:
    model = OpticalModel()
    model.add_lens("AC254-100-A")
    return model


def apodization_notes(notes: list[str]) -> list[str]:
    return [note for note in notes if "apodization" in note]


@pytest.mark.parametrize("gfac, fill_factor", [("1 1", 1.0), ("0.25 1", 2.0), ("4 1", 0.5)])
def test_gaussian_apodization_makes_the_beams_gaussian(gfac, fill_factor, tmp_path):
    model = singlet_bench()
    loaded = load_zmx(saved_with_apodization(model, gfac, tmp_path), model.catalog)

    assert loaded.state.beam_profile == "gaussian"
    assert loaded.state.gaussian_fill_factor == pytest.approx(fill_factor)
    assert len(apodization_notes(loaded.notes)) == 1


@pytest.mark.parametrize("gfac", [None, "0 0", "1 0", "0 1"])
def test_a_file_without_apodization_has_uniform_beams_and_no_note(gfac, tmp_path):
    model = singlet_bench()
    loaded = load_zmx(saved_with_apodization(model, gfac, tmp_path), model.catalog)

    assert loaded.state.beam_profile == "uniform"
    assert apodization_notes(loaded.notes) == []


@pytest.mark.parametrize(
    "gfac, why", [("1 2", "not Gaussian"), ("400 1", "outside"), ("-1 1", "outside")]
)
def test_apodization_that_cannot_be_held_is_left_out_with_a_note(gfac, why, tmp_path):
    model = singlet_bench()
    loaded = load_zmx(saved_with_apodization(model, gfac, tmp_path), model.catalog)

    assert loaded.state.beam_profile == "uniform"
    (note,) = apodization_notes(loaded.notes)
    assert why in note


def test_a_gaussian_wider_than_the_stop_keeps_its_own_width(tmp_path):
    """The file's Gaussian is over its pupil. A stop with a rim of 0.6 times that pupil cuts the
    beam and does not narrow it: at the same height in the stop the light is as bright."""
    zmx_path = write_rear_stop_zmx(tmp_path)
    pupil_mm = marginal_ray_height_at_stop_mm(zmx_path)
    text = zmx_path.read_text().replace("GCAT SCHOTT\n", "GCAT SCHOTT\nGFAC 1 1\n")
    zmx_path.write_text(text)
    whole = load_zmx(str(zmx_path), OpticalModel().catalog)
    assert whole.state.gaussian_fill_factor == pytest.approx(1.0)

    rim = f"  CLAP 0 {0.6 * pupil_mm!r} 0\n  DIAM 1.9"
    zmx_path.write_text(text.replace("  DIAM 1.9", rim))
    cut = load_zmx(str(zmx_path), OpticalModel().catalog)
    assert cut.state.elements[1].diameter_mm == pytest.approx(1.2 * pupil_mm)
    # exp(-2 r^2 / (F R)^2), with F R the Gaussian's 1/e^2 radius in the stop
    assert cut.state.gaussian_fill_factor == pytest.approx(1.0 / 0.6)
    assert any("narrower than the pupil" in note for note in cut.notes)


def test_apodization_of_a_finite_object_is_left_out_with_a_note(tmp_path):
    model = OpticalModel()
    model.state = basic_microscope()
    loaded = load_zmx(saved_with_apodization(model, "1 1", tmp_path), model.catalog)

    assert loaded.state.beam_profile == "uniform"
    (note,) = apodization_notes(loaded.notes)
    assert "object points" in note


@pytest.mark.parametrize("fill", [True, False])
def test_the_ray_aiming_a_design_is_saved_with_is_read_back(tmp_path, fill):
    model = singlet_bench()
    model.add_aperture(diameter_mm=6.0)
    model.set_stop(len(model.state.elements) - 1)
    model.set_fields_fill_stop(fill)
    path = tmp_path / "aiming.zmx"
    model.save_zmx(str(path))
    lines = path.read_text().split("\n")
    (raim,) = [line for line in lines if line.startswith("RAIM ")]
    assert raim == ("RAIM 0 2 1 1 0 1 0 0 0" if fill else "RAIM 0 0 1 1 0 0 0 0 0")
    assert (
        lines.index(raim) == next(n for n, text in enumerate(lines) if text.startswith("GCAT ")) + 1
    )
    loaded = load_zmx(str(path), model.catalog)
    assert loaded.state.fields_fill_stop == fill
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        load_zemax_file(str(path))  # Optiland still reads it


def test_a_gaussian_beam_filling_a_stop_in_front_of_the_lens_loads_back_gaussian(tmp_path):
    """A stop in front of the first lens is exported as Zemax's stop with a floating aperture,
    and imported as the source plane with beams of the file's entrance pupil: their edge is the
    pupil's, so the file's Gaussian apodization is theirs (evaluation's
    apodization_gaussian_filled_stop)."""
    model = OpticalModel(empty=True)
    model.add_aperture(diameter_mm=6.0)
    model.add_lens("AC254-100-A")
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    model.set_beam_profile("gaussian")
    model.set_gaussian_fill_factor(2.0)
    path = str(tmp_path / "gaussian_front_stop.zmx")
    model.save_zmx(path)

    loaded = load_zmx(path, model.catalog)

    assert loaded.state.fields[0].diameter_mm == pytest.approx(6.0, rel=1e-6)
    assert loaded.state.beam_profile == "gaussian"
    assert loaded.state.gaussian_fill_factor == pytest.approx(2.0)


def test_a_file_with_a_field_of_90_degrees_or_more_is_refused(tmp_path):
    # A fisheye's 93 degree field would be launched forward at -87 degrees (#209).
    from tests.test_unit.test_zmx_unfold import BK7, plain, refusal, zmx_text

    text = zmx_text([plain("INFINITY"), plain(4, 0.02, "STOP", BK7), plain(100, 0.0), plain(0)])
    text = text.replace("YFLN 0 4 8\n", "YFLN 0 4 93\n")
    assert "93 degrees is not possible" in refusal(tmp_path, text)


def chief_ray_heights_mm(state) -> list[float]:
    """Where each field's chief ray (the middle of its pupil) lands on the image plane."""
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
        trace_rays,
    )

    optic = build_optic(state)
    heights = []
    for field in state.fields:
        rays = trace_rays(optic, launch_rays(state, field, optic, np.zeros(1), np.zeros(1)))
        heights.append(float(np.asarray(rays.y)[0]))
    return heights


@pytest.mark.parametrize("raim", ["real", "off"])
def test_real_image_heights_are_met_by_the_chief_ray_as_the_file_aims_it(tmp_path, raim):
    # With real aiming the chief ray goes through the stop's centre, not through the paraxial
    # pupil's, so Optiland's angle for a height (found through the paraxial pupil) puts it
    # elsewhere: the import solves for the angle again (#204). With aiming off the beams do go
    # through the paraxial pupil, and Optiland's angle already puts the chief ray on the height.
    from tests.test_unit.test_zmx_unfold import load

    text = interior_stop_text(raim).replace("FTYP 0 0 3 1", "FTYP 3 0 3 1")
    text = text.replace("YFLN 0 4 8", "YFLN 0 3 6")
    loaded = load(tmp_path, text)
    assert loaded.state.fields_fill_stop == (raim == "real")
    assert any("1.5 mm" in note or "3 mm is" in note for note in loaded.notes)
    assert chief_ray_heights_mm(loaded.state) == pytest.approx([0.0, 3.0, 6.0], abs=1e-6)
    moved = [note for note in loaded.notes if "aimed through the stop" in note]
    assert bool(moved) == (raim == "real")
