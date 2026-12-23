"""Zemax files with fold mirrors: unfolding the text and importing the folds (#152).

The files are built here from small texts. How a tilt becomes a fold is checked against the
positions Optiland gives the surfaces of the folded text (it follows Zemax's coordinate
breaks), never against the code under test.
"""

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel, analysis, fold_path
from raycrafter.core.analysis import trace_spot
from raycrafter.core.state import MirrorShape, PlacedLens, PlacedMirror
from raycrafter.core.zmx_import import ZmxImportError, load_zmx
from raycrafter.core.zmx_import_surfaces import FIRST_SURFACE_Z
from raycrafter.core.zmx_unfold import needs_unfolding, unfold_zmx_text

HEADER = """VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
ENPD 4
GCAT SCHOTT
FTYP 0 0 3 1 0 0 0
XFLN 0 0 0
YFLN 0 4 8
WAVM 1 0.55 1
PWAV 1
"""
BK7 = "GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0"
CATALOG = OpticalModel().catalog


def zmx_text(blocks: list[str], header_extra: str = "") -> str:
    """A file from surface blocks (the text after "SURF n"), numbered from 0."""
    surfaces = "".join(
        f"SURF {number}\n{block.strip(chr(10))}\n" for number, block in enumerate(blocks)
    )
    return HEADER + header_extra + surfaces


def plain(disz, curv=0.0, *extra: str, kind="STANDARD") -> str:
    """A surface block; ``extra`` are more lines (GLAS, apertures, COMM, STOP, ...)."""
    lines = [f"  TYPE {kind}", f"  CURV {curv!r}", *[f"  {line}" for line in extra]]
    return "\n".join([*lines, f"  DISZ {disz}"])


def coordbrk(tilt_x=0.0, tilt_y=0.0, disz=0.0, *extra: str, decentre_x=0.0, tilt_z=0.0) -> str:
    """A coordinate break (PARM 1 and 2 decentre, 3 to 5 tilt about x, y and z)."""
    values = [decentre_x, 0.0, tilt_x, tilt_y, tilt_z, 0.0]
    lines = ["  TYPE COORDBRK", "  CURV 0.0 0 0.0 0.0 0"]
    lines += [f"  PARM {number} {value!r}" for number, value in enumerate(values, start=1)]
    lines += [f"  {line}" for line in extra]
    return "\n".join([*lines, f"  DISZ {disz}"])


def mirror(*extra: str, disz=0.0, curv=0.0) -> str:
    """A mirror surface (glass MIRROR)."""
    return plain(disz, curv, "GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0", *extra)


def fold(tilt_x=0.0, tilt_y=0.0, after=0.0, *mirror_lines: str) -> list[str]:
    """The three blocks of a fold; ``after`` is the thickness of the second break in the file."""
    return [coordbrk(tilt_x, tilt_y), mirror(*mirror_lines), coordbrk(tilt_x, tilt_y, after)]


def write(tmp_path: Path, text: str, encoding="utf-8", name="design.zmx") -> str:
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return str(path)


def load(tmp_path: Path, text: str, **kwargs):
    return load_zmx(write(tmp_path, text, **kwargs), CATALOG)


def refusal(tmp_path: Path, text: str) -> str:
    """The message of the ZmxImportError a file gives."""
    with pytest.raises(ZmxImportError) as caught:
        load(tmp_path, text)
    return str(caught.value)


def only_mirror(loaded) -> PlacedMirror:
    (found,) = [element for element in loaded.state.elements if isinstance(element, PlacedMirror)]
    return found


# --------------------------------------------------- the same design, straight and folded

SQUARE_PLENTY = "SQAP 50 50 0"


def two_lens_blocks(folded: bool, tilt_x=0.0, tilt_y=0.0, asphere=True) -> list[str]:
    """A scanner, two N-BK7 singlets and a fold between them (or not, with the gap whole).

    After a mirror the file reverses thickness and curvature; the lens after the fold is
    written that way. The fold is 30 mm after the first lens, the second lens 40 mm after it.
    """
    sign = -1.0 if folded else 1.0
    second_front = [f"PARM 2 {sign * 2.5e-5!r}", "CONI -0.5"] if asphere else []
    second_kind = "EVENASPH" if asphere else "STANDARD"
    blocks = [
        plain("INFINITY"),
        plain(40, 0.0, "COMM scan mirror", "STOP"),
        plain(5, 0.02, BK7, "FLAP 0 12.7 0"),
        plain(70 if not folded else 30, -0.02, "FLAP 0 12.7 0"),
    ]
    if folded:
        blocks += fold(tilt_x, tilt_y, -40.0, SQUARE_PLENTY)
    blocks += [
        plain(sign * 4, sign * 0.015, BK7, "FLAP 0 12.7 0", *second_front, kind=second_kind),
        plain(sign * 55, sign * -0.012, "FLAP 0 12.7 0"),
        plain(0),
    ]
    return blocks


def elements_without_mirrors(state):
    return [element for element in state.elements if not isinstance(element, PlacedMirror)]


@pytest.mark.parametrize("tilt", [(45.0, 0.0), (-45.0, 0.0), (0.0, 45.0), (0.0, -30.0)])
def test_a_folded_file_gives_the_same_lenses_fields_and_rays_as_the_straight_one(tmp_path, tilt):
    straight = load(tmp_path, zmx_text(two_lens_blocks(False)), name="straight.zmx")
    folded = load(tmp_path, zmx_text(two_lens_blocks(True, *tilt)), name="folded.zmx")

    assert elements_without_mirrors(folded.state) == straight.state.elements
    assert folded.state.image_z == pytest.approx(straight.state.image_z, abs=1e-9)
    assert folded.state.source_z == straight.state.source_z
    assert folded.state.fields == straight.state.fields
    straight_spots = analysis.trace_fast(straight.state).spots
    folded_spots = analysis.trace_fast(folded.state).spots
    assert len(straight_spots) == 3
    for straight_spot, folded_spot in zip(straight_spots, folded_spots):
        assert len(straight_spot.position_x) == len(folded_spot.position_x) > 0
        np.testing.assert_allclose(folded_spot.position_x, straight_spot.position_x, atol=1e-9)
        np.testing.assert_allclose(folded_spot.position_y, straight_spot.position_y, atol=1e-9)


def test_the_fold_sits_between_the_lenses_at_its_distance(tmp_path):
    folded = load(tmp_path, zmx_text(two_lens_blocks(True, 45.0)))
    first, mirror_element, second = folded.state.elements
    assert isinstance(mirror_element, PlacedMirror)
    # The scanner is surface 1 (z 100); the first lens is 40 mm on, 5 mm thick, and the fold
    # is 30 mm after its back.
    assert first.z == pytest.approx(140.0)
    assert mirror_element.z == pytest.approx(140.0 + 5.0 + 30.0)
    assert second.z == pytest.approx(mirror_element.z + 40.0)
    assert (mirror_element.shape, mirror_element.width_mm, mirror_element.length_mm) == (
        MirrorShape.RECTANGLE,
        100.0,
        100.0,
    )


def test_the_import_keeps_the_original_files_bytes(tmp_path):
    text = zmx_text(two_lens_blocks(True, 45.0))
    loaded = load(tmp_path, text)
    assert loaded.state.imported_from.content() == text.encode("utf-8")


def test_a_utf16_file_with_folds_loads_like_a_utf8_one(tmp_path):
    text = zmx_text(two_lens_blocks(True, 45.0)).replace("\n", "\r\n")
    utf8 = load(tmp_path, text, name="utf8.zmx")
    utf16 = load(tmp_path, text, encoding="utf-16", name="utf16.zmx")
    assert [type(e) for e in utf16.state.elements] == [PlacedLens, PlacedMirror, PlacedLens]
    assert utf16.state.elements == utf8.state.elements
    assert utf16.state.imported_from.content() == text.encode("utf-16")


def test_a_file_with_nothing_to_unfold_is_left_alone(tmp_path):
    text = zmx_text(two_lens_blocks(False))
    assert not needs_unfolding(text)
    loaded = load(tmp_path, text)
    assert [type(e) for e in loaded.state.elements] == [PlacedLens, PlacedLens]
    assert loaded.notes == ['2 lens(es) are not in the catalogue and were named "Imported lens N".']


def test_the_temporary_file_is_always_deleted(tmp_path, monkeypatch):
    from raycrafter.core import zmx_import

    made = []
    real_mkstemp = zmx_import.tempfile.mkstemp

    def recording_mkstemp(*args, **kwargs):
        handle, path = real_mkstemp(*args, **kwargs)
        made.append(path)
        return handle, path

    monkeypatch.setattr(zmx_import.tempfile, "mkstemp", recording_mkstemp)
    load(tmp_path, zmx_text(two_lens_blocks(True, 45.0)))
    # A file Optiland cannot make sense of: no stop, aperture or surfaces to speak of.
    text = zmx_text(two_lens_blocks(True, 45.0)).replace("ENPD 4", "ENPD x")
    with pytest.raises((ZmxImportError, ValueError)):
        load(tmp_path, text)
    assert len(made) == 2 and not any(Path(path).exists() for path in made)


# ------------------------------------------------- tilts, checked against Optiland's positions


def optiland_positions(path: str) -> np.ndarray:
    """Where Optiland puts each surface's vertex, from the folded file itself (n x 3)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(path)
    return np.array(
        [
            np.asarray(surface.geometry.cs.position_in_gcs, dtype=float).ravel()
            for surface in optic.surfaces.surfaces[1:]
        ]
    )


def tilts_of(axis: str, angle: float) -> tuple[float, float]:
    return (angle, 0.0) if axis == "x" else (0.0, angle)


@pytest.mark.parametrize("second_sign", [1.0, -1.0])
@pytest.mark.parametrize("first_sign", [1.0, -1.0])
@pytest.mark.parametrize("second_axis", ["x", "y"])
@pytest.mark.parametrize("first_axis", ["x", "y"])
def test_two_folds_put_the_surfaces_where_optiland_puts_them(
    tmp_path, first_axis, second_axis, first_sign, second_sign
):
    """The path RayCrafter draws for the imported folds passes through the points Optiland's
    reading of the folded file puts the surfaces, for every axis and sign of both tilts."""
    first, second = (
        tilts_of(first_axis, first_sign * 40.0),
        tilts_of(second_axis, second_sign * 30.0),
    )
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(*first, -50.0),  # after one mirror the file counts distance backwards
        plain(-40),  # a marker 50 mm after the first fold; the second fold 40 mm on
        *fold(*second, 30.0),  # and after the second the file counts forwards again
        plain(25),  # a marker 30 mm after the second fold
        plain(0),
    ]
    path = write(tmp_path, zmx_text(blocks))
    expected_in_file = optiland_positions(path)
    surface_one, marker_one, marker_two = (
        expected_in_file[0],
        expected_in_file[2],
        expected_in_file[4],
    )

    state = load_zmx(path, CATALOG).state
    first_mirror, second_mirror = state.elements
    assert (first_mirror.z, second_mirror.z) == pytest.approx((120.0, 210.0))
    legs = fold_path.legs(state)
    for marker, z in ((marker_one, 170.0), (marker_two, 240.0)):
        drawn = np.array(fold_path.to_space(legs, 0.0, 0.0, z))
        from_optiland = marker - surface_one + np.array([0.0, 0.0, FIRST_SURFACE_Z])
        np.testing.assert_allclose(drawn, from_optiland, atol=1e-9)


@pytest.mark.parametrize(
    ("tilt", "incidence_deg", "turn_deg"),
    [
        # Worked out from the mirror's normal n = sin(i) t - cos(i) z, with the local z axis
        # turned to (0, -sin a, cos a) by a tilt of a about x, and to (sin a, 0, cos a) about y.
        ((45.0, 0.0), 45.0, 90.0),
        ((-45.0, 0.0), 45.0, 270.0),
        ((0.0, 45.0), 45.0, 180.0),
        ((0.0, -45.0), 45.0, 0.0),
        ((30.0, 0.0), 30.0, 90.0),
        ((0.0, -60.0), 60.0, 0.0),
        ((120.0, 0.0), 60.0, 270.0),  # more than 90 degrees: the face the other way round
    ],
)
def test_the_first_mirror_turns_the_light_the_way_the_tilt_says(
    tmp_path, tilt, incidence_deg, turn_deg
):
    blocks = [plain("INFINITY"), plain(20, 0.0, "STOP"), *fold(*tilt, -50.0), plain(0)]
    imported = only_mirror(load(tmp_path, zmx_text(blocks)))
    assert imported.incidence_deg == pytest.approx(incidence_deg, abs=1e-6)
    assert imported.turn_deg == pytest.approx(turn_deg, abs=1e-6)


@pytest.mark.parametrize(
    ("first", "second", "turn_deg"),
    [
        # The file's local z points back after a mirror, so a tilt that turned the light to +y
        # now turns it to -y, and one that turned it to -x turns it to +x.
        ((45.0, 0.0), (45.0, 0.0), 270.0),
        ((45.0, 0.0), (-45.0, 0.0), 90.0),
        ((45.0, 0.0), (0.0, 45.0), 0.0),
        ((45.0, 0.0), (0.0, -45.0), 180.0),
        ((0.0, 45.0), (45.0, 0.0), 270.0),
        ((0.0, 45.0), (0.0, -45.0), 180.0),
    ],
)
def test_the_second_mirror_turns_the_light_the_way_the_tilt_says_after_a_fold(
    tmp_path, first, second, turn_deg
):
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(*first, -50.0),
        plain(-40),
        *fold(*second, 30.0),
        plain(0),
    ]
    mirrors = [e for e in load(tmp_path, zmx_text(blocks)).state.elements]
    assert mirrors[1].incidence_deg == pytest.approx(45.0, abs=1e-6)
    assert mirrors[1].turn_deg == pytest.approx(turn_deg, abs=1e-6)


# ------------------------------------------------------------------------------ the outlines


def outlined(tmp_path, *mirror_lines: str, tilt=(45.0, 0.0)):
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(*tilt, -50.0, *mirror_lines),
        plain(0),
    ]
    loaded = load(tmp_path, zmx_text(blocks))
    return only_mirror(loaded), loaded.notes


def test_a_square_aperture_gives_a_rectangle_along_and_across_the_tilt(tmp_path):
    about_x, _ = outlined(tmp_path, "SQAP 17.5 24 0", tilt=(45.0, 0.0))
    assert (about_x.shape, about_x.width_mm, about_x.length_mm) == (
        MirrorShape.RECTANGLE,
        35.0,
        48.0,
    )
    about_y, _ = outlined(tmp_path, "SQAP 17.5 24 0", tilt=(0.0, 45.0))
    assert (about_y.shape, about_y.width_mm, about_y.length_mm) == (
        MirrorShape.RECTANGLE,
        48.0,
        35.0,
    )


def test_an_elliptical_aperture_longer_by_the_square_root_of_two_gives_an_ellipse(tmp_path):
    about_x, notes = outlined(
        tmp_path, f"ELAP 10 {10 * math.sqrt(2) * 1.005!r} 0", tilt=(45.0, 0.0)
    )
    assert about_x.shape == MirrorShape.ELLIPSE and about_x.diameter_mm == pytest.approx(20.0)
    about_y, _ = outlined(tmp_path, f"ELAP {10 * math.sqrt(2)!r} 10 0", tilt=(0.0, 45.0))
    assert about_y.shape == MirrorShape.ELLIPSE and about_y.diameter_mm == pytest.approx(20.0)
    assert not any("elliptical" in note for note in notes)


def test_an_ellipse_of_another_ratio_becomes_the_largest_outline_inside_it_with_a_note(tmp_path):
    # Semi-axes 10 x 10: a circle (area pi 10^2) beats our ellipse (7.07 x 10) and a rectangle.
    round_one, notes = outlined(tmp_path, "ELAP 10 10 0")
    assert round_one.shape == MirrorShape.ROUND and round_one.diameter_mm == pytest.approx(20.0)
    assert any("20 x 20 mm" in note and "largest circle" in note for note in notes)
    # 10 x 13: the ellipse of ratio sqrt(2) with semi-axes 9.19 x 13 fits and is largest.
    near, notes = outlined(tmp_path, "ELAP 10 13 0")
    assert near.shape == MirrorShape.ELLIPSE and near.diameter_mm == pytest.approx(
        2 * 13 / math.sqrt(2)
    )
    assert any("largest ellipse" in note for note in notes)
    # 4 x 40: a rectangle (semi-axes 4/sqrt(2) x 40/sqrt(2), area 2 x 4 x 40) is largest.
    long_one, notes = outlined(tmp_path, "ELAP 4 40 0")
    assert long_one.shape == MirrorShape.RECTANGLE
    assert (long_one.width_mm, long_one.length_mm) == pytest.approx(
        (8 / math.sqrt(2), 80 / math.sqrt(2))
    )
    assert any("largest rectangle" in note for note in notes)


@pytest.mark.parametrize("aperture", ["CLAP 0 19 0", "FLAP 0 19 0"])
def test_a_clear_or_floating_aperture_gives_a_round_mirror_of_its_outer_radius(tmp_path, aperture):
    round_one, notes = outlined(tmp_path, aperture, 'DIAM 30 0 0 0 1 ""')
    assert round_one.shape == MirrorShape.ROUND and round_one.diameter_mm == pytest.approx(38.0)
    assert [note for note in notes if "mirror" in note and "defined at" not in note] == []


def test_the_outline_prefers_the_square_then_the_ellipse_then_the_round_aperture(tmp_path):
    chosen, _ = outlined(tmp_path, "CLAP 0 19 0", "ELAP 10 14.14 0", "SQAP 6 7 0")
    assert chosen.shape == MirrorShape.RECTANGLE
    chosen, _ = outlined(tmp_path, "CLAP 0 19 0", "ELAP 10 14.14 0")
    assert chosen.shape == MirrorShape.ELLIPSE


def test_a_semi_diameter_alone_gives_a_round_mirror_at_least_as_big_as_the_rays_need(tmp_path):
    big, notes = outlined(tmp_path, 'DIAM 22.5 0 0 0 1 ""')
    assert big.shape == MirrorShape.ROUND and big.diameter_mm == pytest.approx(45.0)
    assert any("at which Zemax does not block rays" in note and "fit in" in note for note in notes)
    # The 4 mm beam, on the 45 degree face, needs 5.66 mm: a DIAM of 1 mm is enlarged.
    small, notes = outlined(tmp_path, 'DIAM 0.5 0 0 0 1 ""')
    assert small.diameter_mm >= 4.0 * math.sqrt(2.0)
    assert any(
        "enlarged" in note and "none of the file's own rays is blocked" in note for note in notes
    )


def test_a_mirror_with_no_size_is_round_and_clears_the_files_rays_with_a_note(tmp_path):
    # The 4 mm beam is 4 sqrt(2) = 5.66 mm wide along the tilt of the mirror at 45 degrees: a
    # round face has to be at least that across.
    blocks = [plain("INFINITY"), plain(20, 0.0, "STOP"), *fold(45.0, 0.0, -50.0), plain(0)]
    one_field = zmx_text(blocks).replace("FTYP 0 0 3", "FTYP 0 0 1").replace("YFLN 0 4 8", "YFLN 0")
    loaded = load(tmp_path, one_field.replace("XFLN 0 0 0", "XFLN 0"))
    bare = only_mirror(loaded)
    assert bare.shape == MirrorShape.ROUND
    assert 4.0 * math.sqrt(2.0) <= bare.diameter_mm <= 4.0 * math.sqrt(2.0) * 1.1 + 0.1
    assert any("no aperture or usable size" in note for note in loaded.notes)


def test_an_off_centre_aperture_shrinks_a_round_or_square_outline_and_refuses_an_ellipse(tmp_path):
    shrunk, notes = outlined(tmp_path, "CLAP 0 19 0", "OBDC 3 4 0")
    assert shrunk.shape == MirrorShape.ROUND and shrunk.diameter_mm == pytest.approx(28.0)
    assert any("3, 4 mm off the axis" in note for note in notes)
    square, _ = outlined(tmp_path, "SQAP 10 20 0", "OBDC 2 5 0")
    assert (square.width_mm, square.length_mm) == (pytest.approx(16.0), pytest.approx(30.0))
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(45.0, 0.0, -50.0, "ELAP 10 14.14 0", "OBDC 1 0 0"),
    ]
    assert "off-centre elliptical aperture" in refusal(tmp_path, zmx_text([*blocks, plain(0)]))


def test_the_mirrors_comment_is_its_label(tmp_path):
    labelled, _ = outlined(tmp_path, "COMM beam splitter side", "CLAP 0 19 0")
    assert labelled.label == "beam splitter side"


# ------------------------------------------------------------------------ what is refused


def folded_with(
    first: str | None = None,
    mirror_block: str | None = None,
    second: str | None = None,
    between: list[str] = (),
    after_mirror: list[str] = (),
    tail: list[str] = (),
):
    """A file with a fold whose parts can be replaced, so each fault can be tried."""
    return zmx_text(
        [
            plain("INFINITY"),
            plain(20, 0.0, "STOP"),
            first if first is not None else coordbrk(tilt_x=45.0),
            *between,
            mirror_block if mirror_block is not None else mirror(),
            *after_mirror,
            second if second is not None else coordbrk(tilt_x=45.0, disz=-50.0),
            *tail,
            plain(0),
        ]
    )


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (folded_with(first=coordbrk(tilt_x=45.0, tilt_y=10.0)), "surface 2.*both x.*and y"),
        (folded_with(first=coordbrk(tilt_x=45.0, decentre_x=1.0)), "surface 2.*decentre"),
        (folded_with(first=coordbrk(tilt_z=45.0)), "surface 2.*about z"),
        (folded_with(first=coordbrk(tilt_x=45.0, disz=3.0)), "surface 2.*thickness of 3 mm"),
        (folded_with(second=coordbrk(tilt_x=40.0, disz=-50.0)), "not equal.*surface 2.*surface 4"),
        (folded_with(second=coordbrk(tilt_y=45.0, disz=-50.0)), "not equal"),
        (
            folded_with(second=coordbrk(tilt_x=45.0, decentre_x=2.0, disz=-50.0)),
            "surface 4.*decentre",
        ),
        (folded_with(second=plain(-50)), "surface 3.*not followed by a coordinate break"),
        (folded_with(mirror_block=mirror(curv=0.01)), "surface 3.*curved"),
        (folded_with(mirror_block=mirror("CONI -1")), "surface 3.*curved"),
        (folded_with(mirror_block=mirror(disz=2.0)), "surface 3.*thickness of 2 mm"),
        (folded_with(mirror_block=mirror("SCBD 1 0 0 0 0 5 0 0")), "surface 3.*SCBD"),
        (folded_with(mirror_block=mirror("STOP")), "stop is on a fold mirror \\(surface 3\\)"),
        (folded_with(mirror_block=plain(0)), "surface 2 is a tilted coordinate break.*surface 3"),
        (  # a galvo (#168, test_zmx_galvo) whose mirror's tilt is not undone after it
            folded_with(between=[coordbrk(tilt_y=7.0)]),
            "scanning mirror at surface 4 is not followed by a coordinate break that undoes",
        ),
        (folded_with(between=[coordbrk(disz=1.0)]), "surface 3.*thickness of 1 mm"),
        (folded_with(after_mirror=[coordbrk(disz=1.0)]), "surface 4.*thickness of 1 mm"),
        (folded_with(tail=[plain(5, 0.0, "SCBD 1 0 0 0 -0.37 45 0 0")]), "surface 5.*SCBD"),
        (
            folded_with(tail=[mirror("SCBD 1 0 0 0 -0.37 45 0 0")]),
            "flat mirror at surface 5 is tilted or decentred",
        ),
        (folded_with(tail=[coordbrk(tilt_x=3.0)]), "ends in the middle of a fold"),
        (
            folded_with(first=coordbrk(tilt_x=90.0), second=coordbrk(tilt_x=90.0, disz=-50.0)),
            "90 degrees",
        ),
        (
            folded_with(first=coordbrk(tilt_x=2.0), second=coordbrk(tilt_x=2.0, disz=-50.0)),
            "angle of incidence of 2 ",
        ),
        (folded_with(second=coordbrk(tilt_x=45.0, disz=50.0)), "thickness of 50 mm after 1 mirror"),
        (
            folded_with(tail=[plain(30, 0.0, kind="BICONICX")]),
            "surface 5 is of type BICONICX after a fold",
        ),
    ],
)
def test_a_break_or_mirror_that_is_not_a_simple_fold_is_refused_naming_the_surface(
    tmp_path, text, reason
):
    assert re.search(reason, refusal(tmp_path, text), re.IGNORECASE), refusal(tmp_path, text)


def test_a_mirror_in_glass_is_refused(tmp_path):
    blocks = [plain("INFINITY"), plain(20, 0.01, BK7), *fold(45.0, 0.0, -5.0), plain(-5), plain(0)]
    assert "inside glass (N-BK7)" in refusal(tmp_path, zmx_text(blocks))


def test_a_prism_with_a_mirror_inside_is_refused(tmp_path):
    """A right-angle prism: its two flat faces are one piece of glass, not a medium (#201)."""
    prism = [plain(10, 0.0, BK7), *fold(45.0, 0.0, -10.0), plain(-50)]
    lens = [plain(3, 0.01, BK7), plain(20)]
    for blocks in ([*lens, *prism], prism):
        text = zmx_text([plain("INFINITY"), *blocks, plain(0)])
        assert "inside glass (N-BK7)" in refusal(tmp_path, text)


def test_a_stop_on_a_break_is_refused(tmp_path):
    text = folded_with(first=coordbrk(45.0, 0.0, 0.0, "STOP"))
    assert "stop is on a coordinate break (surface 2)" in refusal(tmp_path, text)


def test_a_thickness_that_goes_backwards_before_any_fold_is_refused(tmp_path):
    blocks = [plain("INFINITY"), plain(-20), *fold(45.0, 0.0, -50.0), plain(0)]
    assert "Surface 1 has a thickness of -20 mm" in refusal(tmp_path, zmx_text(blocks))


# ------------------------------------------------------------------- other things in a file


def test_zero_tilt_breaks_between_the_parts_of_a_fold_are_dropped_and_others_merged(tmp_path):
    folded = zmx_text(
        [
            plain("INFINITY"),
            plain(20, 0.0, "STOP"),
            coordbrk(tilt_x=45.0),
            coordbrk(),  # "element tilt": nothing
            mirror(),
            coordbrk(),  # and its return
            coordbrk(tilt_x=45.0, disz=-50.0),
            coordbrk(disz=-10.0),  # a spacer: 10 mm more, backwards as the file counts here
            plain(0),
        ]
    )
    unfolded = unfold_zmx_text(folded)
    assert not needs_unfolding(unfolded.text)
    assert unfolded.file_surface_numbers == [0, 1, 8]
    (the_fold,) = unfolded.folds
    assert (the_fold.file_surface_number, the_fold.mirror_surface_number) == (2, 4)
    assert (the_fold.previous_surface, the_fold.next_surface) == (1, 2)
    assert the_fold.distance_to_next_mm == pytest.approx(60.0)
    surface_one_thickness = [
        line for line in unfolded.text.splitlines() if line.startswith("  DISZ")
    ]
    assert surface_one_thickness[1].split()[1] == "80.0"  # 20 to the fold and 60 on from it


def test_a_zero_tilt_break_outside_a_fold_hands_its_thickness_to_the_surface_before_it(tmp_path):
    text = zmx_text([plain("INFINITY"), plain(20, 0.0, "STOP"), coordbrk(disz=5.0), plain(0)])
    assert needs_unfolding(text)
    loaded = load(tmp_path, text)
    assert loaded.state.image_z == pytest.approx(FIRST_SURFACE_Z + 25.0)


def test_several_configurations_are_noted(tmp_path):
    text = zmx_text(two_lens_blocks(True, 45.0), header_extra="MNUM 6 1\n")
    assert any(
        "6 configurations. Only configuration 1" in note for note in load(tmp_path, text).notes
    )


def test_surfaces_in_notes_and_errors_are_the_files_numbers(tmp_path):
    # The aperture in air is surface 7 in the file, but surface 4 once the fold's three
    # surfaces are out: the user is told 7.
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(45.0, 0.0, -50.0),
        plain(-10, 0.0, "COMM baffle", "CLAP 0 0.5 0"),
        plain(0),
    ]
    notes = "\n".join(load(tmp_path, zmx_text(blocks)).notes)
    assert 'Surface 5 ("baffle") has a 1 mm round aperture in air' in notes
    assert "it blocks some of the file's rays" in notes

    model_glass = plain(-5, 0.0, "GLAS MYGLASS 0 0 1.6 40 0 0 0 0 0 0")
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(45.0, 0.0, -50.0),
        model_glass,
        plain(0),
    ]
    with pytest.raises(ZmxImportError, match="Surface 5: .*MYGLASS.*no data for it"):
        load(tmp_path, zmx_text(blocks))


def rays_passed_and_launched(state, field_index: int) -> tuple[int, int]:
    """How many of a field's rays reach the image plane, and how many were launched."""
    from raycrafter.core.field_launch import (
        pupil_points,
    )
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
        trace_rays,
    )

    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 8)
    rays = trace_rays(optic, launch_rays(state, state.fields[field_index], optic, pupil_x, pupil_y))
    return int(np.sum(np.asarray(rays.i) > 0)), len(pupil_x)


def two_field_text(blocks: list[str]) -> str:
    """The file with fields at 0 and 3 degrees."""
    text = zmx_text(blocks)
    return (
        text.replace("FTYP 0 0 3", "FTYP 0 0 2")
        .replace("YFLN 0 4 8", "YFLN 0 3")
        .replace("XFLN 0 0 0", "XFLN 0 0")
    )


def lens_blocks(sign: float, stop: bool, gap: float) -> list[str]:
    """A singlet and the image; ``sign`` is -1 where the file counts backwards."""
    return [
        plain(sign * 5, sign * 0.015, BK7, "FLAP 0 12.7 0", *(["STOP"] if stop else [])),
        plain(sign * gap, sign * -0.015, "FLAP 0 12.7 0"),
        plain(0),
    ]


def chief_ray_height_at_first_lens_in_raycrafter(state) -> float:
    """Where the 3 degree beam's chief ray crosses the first lens, in the imported design (mm)."""
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
        trace_rays,
    )

    optic = build_optic(state)
    rays = trace_rays(optic, launch_rays(state, state.fields[1], optic, np.zeros(1), np.zeros(1)))
    assert rays is not None
    return float(np.asarray(optic.surfaces.y)[optic.surfaces.stop_index][0])


def chief_ray_height_at_first_lens_in_optiland(path: str, lens_surface: int) -> float:
    """The same for the straight file, from Optiland's own reading and trace of it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(path)
        optic.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
        return float(np.asarray(optic.surfaces.y)[lens_surface][0])


@pytest.mark.parametrize("stop_behind_the_mirror", [False, True])
def test_a_fold_in_front_of_the_first_lens_leaves_the_beams_and_source_plane_alone(
    tmp_path, stop_behind_the_mirror
):
    """The stop is the first lens, or a dummy surface behind the mirror: either way the beams
    are those of the straight file and the chief ray crosses the stop's centre."""
    if stop_behind_the_mirror:
        straight_blocks = [
            plain("INFINITY"),
            plain(50),
            plain(20, 0.0, "STOP"),
            *lens_blocks(1.0, False, 60),
        ]
        folded_blocks = [
            plain("INFINITY"),
            plain(20),
            *fold(45.0, 0.0, -30.0),
            plain(-20, 0.0, "STOP"),
            *lens_blocks(-1.0, False, 60),
        ]
    else:
        straight_blocks = [plain("INFINITY"), plain(70), *lens_blocks(1.0, True, 60)]
        folded_blocks = [
            plain("INFINITY"),
            plain(20),
            *fold(45.0, 0.0, -50.0),
            *lens_blocks(-1.0, True, 60),
        ]
    straight_path = write(tmp_path, two_field_text(straight_blocks), name="straight.zmx")
    folded_path = write(tmp_path, two_field_text(folded_blocks), name="folded.zmx")
    straight, folded = load_zmx(straight_path, CATALOG), load_zmx(folded_path, CATALOG)

    mirror_element = only_mirror(folded)
    assert mirror_element.z == pytest.approx(120.0)
    assert folded.state.elements[0] is mirror_element  # in front of everything else
    assert folded.state.source_z == straight.state.source_z
    assert folded.state.source_z > mirror_element.z
    assert folded.state.fields == straight.state.fields
    assert not any("source" in note or "first fold mirror" in note for note in folded.notes)

    # The chief ray crosses the stop's centre; the first lens is 20 mm behind a dummy stop, so
    # it is there 20 tan(3 degrees) off axis (and 0 when the lens is the stop).
    lens_surface = 3 if stop_behind_the_mirror else 2
    expected = chief_ray_height_at_first_lens_in_optiland(straight_path, lens_surface)
    assert abs(expected) == pytest.approx(
        20.0 * math.tan(math.radians(3.0)) * stop_behind_the_mirror, rel=1e-3, abs=1e-9
    )
    found = chief_ray_height_at_first_lens_in_raycrafter(folded.state)
    assert found == pytest.approx(expected, abs=1e-6)


def test_a_mirror_with_only_a_too_small_semi_diameter_blocks_none_of_the_files_rays(tmp_path):
    blocks = [
        plain("INFINITY"),
        plain(20),
        *fold(0.0, 45.0, -50.0, 'DIAM 0.5 0 0 0 1 ""'),
        *lens_blocks(-1.0, True, 60),
    ]
    loaded = load(tmp_path, two_field_text(blocks))
    state = loaded.state
    assert only_mirror(loaded).diameter_mm > 1.0
    for index in range(len(state.fields)):
        passed, launched = rays_passed_and_launched(state, index)
        assert passed == launched > 0


@pytest.mark.parametrize(
    "scbd", ["SCBD 1 0 0 0 0 45 0 0", "SCBD 1 0 0 0 -0.37 0 0 0", "SCBD 2 0 0 0 0 0 -45 0"]
)
def test_a_surface_tilted_by_scbd_in_a_straight_file_is_refused(tmp_path, scbd):
    text = zmx_text([plain("INFINITY"), plain(4, 0.0, "STOP"), plain(40, 0.0, scbd), plain(0)])
    assert not needs_unfolding(text)

    assert re.search("Surface 2 is tilted or decentred \\(SCBD\\)", refusal(tmp_path, text))


def test_an_scbd_line_that_tilts_nothing_is_no_reason_to_refuse(tmp_path):
    blocks = [plain("INFINITY"), plain(4, 0.0, "STOP", "SCBD 1 0 0 0 0 0 0 0"), plain(0)]

    load(tmp_path, zmx_text(blocks))


@pytest.mark.parametrize("radius_mm", [113.0, -50.0, math.inf])
def test_the_image_surface_is_imported_with_its_curvature(tmp_path, radius_mm):
    blocks = [plain("INFINITY"), plain(40, 0.0, "STOP"), plain(0, 1.0 / radius_mm)]

    result = load(tmp_path, zmx_text(blocks))

    assert result.state.image_tangential_radius_mm == pytest.approx(radius_mm)
    assert not any("image surface" in note for note in result.notes)


def test_a_conic_image_surface_is_imported_and_a_conic_toroid_made_flat_with_a_note(tmp_path):
    conic = [plain("INFINITY"), plain(40, 0.0, "STOP"), plain(0, 0.01, "CONI -1")]
    result = load(tmp_path, zmx_text(conic))
    assert result.state.image_tangential_radius_mm == pytest.approx(100.0)
    assert result.state.image_conic == -1.0
    assert not any("image surface" in note for note in result.notes)

    toroid = zmx_text(conic).replace("CONI -1", "CONI -1\n  PARM 1 50")
    before, image = toroid.rsplit("TYPE STANDARD", 1)
    result = load(tmp_path, before + "TYPE TOROIDAL" + image)
    assert math.isinf(result.state.image_tangential_radius_mm)
    assert any("made flat, as it is neither a conic" in note for note in result.notes)


# ------------------------------------------------- a stop on a fold mirror that moves no ray (#205)


def on_axis_text(blocks: list[str]) -> str:
    """The file with one field, on axis."""
    return (
        zmx_text(blocks)
        .replace("FTYP 0 0 3", "FTYP 0 0 1")
        .replace("YFLN 0 4 8", "YFLN 0")
        .replace("XFLN 0 0 0", "XFLN 0")
    )


def stop_on_mirror_blocks(stop_on_mirror: bool) -> list[str]:
    """A fold in front of a singlet, with the stop on the mirror or on the singlet."""
    return [
        plain("INFINITY"),
        plain(20),
        *fold(45.0, 0.0, -50.0, *(["STOP"] if stop_on_mirror else [])),
        *lens_blocks(-1.0, not stop_on_mirror, 60),
    ]


def test_a_stop_on_a_fold_mirror_is_left_out_when_it_moves_no_ray(tmp_path):
    """The beam is the same as with the stop on the lens: an entrance pupil diameter of 4 mm."""
    on_mirror = load(tmp_path, on_axis_text(stop_on_mirror_blocks(True)))
    on_lens = load(tmp_path, on_axis_text(stop_on_mirror_blocks(False)))

    assert any("stop is on this fold mirror (surface 3)" in note for note in on_mirror.notes)
    assert not any("stop is on this fold" in note for note in on_lens.notes)
    assert on_mirror.state.fields == on_lens.state.fields
    assert on_mirror.state.fields[0].diameter_mm == pytest.approx(4.0)
    assert trace_spot(on_mirror.state).rms_radius == pytest.approx(
        trace_spot(on_lens.state).rms_radius, rel=1e-6
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda text: text.replace("YFLN 0", "YFLN 3"), "stop is on a fold mirror"),  # off axis
        (lambda text: text.replace("XFLN 0", "XFLN 2"), "stop is on a fold mirror"),
        (lambda text: text.replace("ENPD 4", "FLOA"), "stop is on a fold mirror"),  # not an EPD
        (lambda text: text.replace("ENPD 4", "ENPD 4\nRAIM 0 1 0 0"), "stop is on a fold mirror"),
        (lambda text: text.replace("ENPD 4", "ENPD 4\nRAIM 0 2 0 0"), "stop is on a fold mirror"),
    ],
)
def test_a_stop_on_a_fold_mirror_is_refused_where_its_place_matters(tmp_path, change, reason):
    text = change(on_axis_text(stop_on_mirror_blocks(True)))
    assert re.search(reason, refusal(tmp_path, text))


def test_a_stop_on_a_fold_mirror_is_refused_for_an_object_at_a_finite_distance(tmp_path):
    blocks = stop_on_mirror_blocks(True)
    blocks[0] = plain(100)
    assert "stop is on a fold mirror" in refusal(tmp_path, on_axis_text(blocks))
