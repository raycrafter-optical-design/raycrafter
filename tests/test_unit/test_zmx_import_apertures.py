"""Tests of how a ZMX file's apertures in air are imported (``zmx_import_apertures``, #22).

The files are SCANNER_ZMX of ``test_zmx_import``: a stop 40 mm in front of a biconvex lens
(front vertex at z = 140 mm, back vertex at 145 mm), then the blocks given here, then the image.
Surface 4 is therefore at z = 175 mm.
"""

import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import trace_spot
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_rays
from raycrafter.core.state import (
    PlacedAperture,
    PlacedLens,
    PlacedObstruction,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.zmx_import import load_zmx
from tests.test_unit.test_zmx_import import write_scanner_zmx

BAFFLE = "  COMM baffle\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  CLAP 0 {radius} 0"
DUMMY = "  TYPE STANDARD\n  CURV 0.0\n  DISZ {thickness}"


def load(tmp_path, blocks: list[str]):
    """Import SCANNER_ZMX with these surface blocks behind its lens."""
    zmx_path = write_scanner_zmx(tmp_path, blocks)
    return load_zmx(zmx_path, OpticalModel().catalog), zmx_path


def apertures_of(loaded) -> list[PlacedAperture]:
    return [element for element in loaded.state.elements if isinstance(element, PlacedAperture)]


def raycrafter_fraction_through(state, field_index: int = 0) -> float:
    """The share of the beam's rays that reach the image."""
    open_state = replace(
        state, elements=[e for e in state.elements if not isinstance(e, PlacedAperture)]
    )
    light = state.fields[field_index]
    return (
        trace_spot(state, light).pattern_rays_through
        / trace_spot(open_state, light).pattern_rays_through
    )


def optiland_fraction_through(zmx_path: str) -> float:
    """The share of the file's on-axis rays that reach the image, traced by Optiland."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(zmx_path)
    optic.trace(0.0, 0.0, 0.55, 20, "hexapolar")
    intensity = np.asarray(optic.surfaces.intensity)[-1]
    return float((intensity > 0).mean())


def test_a_baffle_that_clips_the_beam_becomes_an_aperture_that_clips_it_as_zemax_does(tmp_path):
    # The 4 mm beam is about 1.6 mm across at the baffle, so a 0.5 mm radius baffle clips it.
    loaded, zmx_path = load(tmp_path, [BAFFLE.format(radius=0.5)])
    lens, baffle = loaded.state.elements
    assert isinstance(lens, PlacedLens) and isinstance(baffle, PlacedAperture)
    assert baffle.diameter_mm == pytest.approx(1.0)
    assert baffle.z == pytest.approx(175.0)
    assert not baffle.is_stop
    note = next(note for note in loaded.notes if "baffle" in note)
    assert note == (
        'Surface 4 ("baffle") has a 1 mm round aperture in air; it was imported as an aperture '
        "1 mm across, and it blocks some of the file's rays, as in Zemax."
    )

    # Physics check: the share of rays reaching the image is the one Optiland gets from the
    # file. Without the aperture RayCrafter would let every ray through.
    expected = optiland_fraction_through(zmx_path)
    assert 0.2 < expected < 0.8
    assert raycrafter_fraction_through(loaded.state) == pytest.approx(expected, abs=0.08)


def test_an_aperture_that_blocks_nothing_is_imported_all_the_same(tmp_path):
    loaded, _ = load(tmp_path, [BAFFLE.format(radius=20)])
    (baffle,) = apertures_of(loaded)
    assert baffle.diameter_mm == pytest.approx(40.0)
    assert (
        'Surface 4 ("baffle") has a 40 mm round aperture in air; it was imported as an aperture '
        "40 mm across, and none of the file's rays reach its edge."
    ) in loaded.notes
    assert raycrafter_fraction_through(loaded.state) == 1.0


def test_a_rectangular_aperture_in_air_stays_a_rectangle(tmp_path):
    """#23: it was the circle inside it."""
    block = "  COMM slit\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  SQAP 20 15 0"
    loaded, _ = load(tmp_path, [block])
    (slit,) = apertures_of(loaded)
    assert slit.rectangle_mm == pytest.approx((40.0, 30.0)) and slit.diameter_mm is None
    assert (
        'Surface 4 ("slit") has a 40 x 30 mm rectangular aperture in air; it was imported as a '
        "40 x 30 mm rectangular aperture, and none of the file's rays reach its edge."
    ) in loaded.notes


def test_the_note_on_a_rectangle_says_if_it_blocks_the_files_rays(tmp_path):
    """The beam is about 1.6 mm across there: a slit 0.6 mm high cuts it, however wide."""
    block = "  COMM slit\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  SQAP 5 0.3 0"
    loaded, _ = load(tmp_path, [block])
    (note,) = [note for note in loaded.notes if "slit" in note]
    assert note.endswith("and it blocks some of the file's rays, as in Zemax.")
    assert 0.2 < raycrafter_fraction_through(loaded.state) < 0.8


def test_a_rectangular_stop_in_air_is_still_the_circle_inside_it(tmp_path):
    """A stop is round (#23), so the file's rectangle is simplified, and the user told."""
    text = Path(write_scanner_zmx(tmp_path, [DUMMY.format(thickness=10)])).read_text()
    text = text.replace("  STOP\n", "")
    head, tail = text.split("SURF 4\n")
    zmx_path = tmp_path / "stop.zmx"
    zmx_path.write_text(f"{head}SURF 4\n  STOP\n  SQAP 0.5 0.3 0\n{tail}")
    loaded = load_zmx(str(zmx_path), OpticalModel().catalog)
    (stop,) = apertures_of(loaded)
    assert stop.is_stop and stop.rectangle_mm is None
    assert stop.diameter_mm == pytest.approx(0.6)
    assert any("the circle inside a 1 x 0.6 mm rectangular aperture" in n for n in loaded.notes)


def test_an_annular_aperture_becomes_its_outer_circle_with_a_note(tmp_path):
    block = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  CLAP 1 4 0"
    loaded, _ = load(tmp_path, [block])
    (ring,) = apertures_of(loaded)
    assert ring.diameter_mm == pytest.approx(8.0)
    assert any("the file blocks the middle 2 mm" in note for note in loaded.notes)


def test_an_obscuration_is_never_made_an_open_aperture_but_an_obstruction(tmp_path):
    block = "  COMM spider\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  OBSC 0 1 0"
    loaded, _ = load(tmp_path, [block])
    assert apertures_of(loaded) == []
    (obstruction,) = [e for e in loaded.state.elements if isinstance(e, PlacedObstruction)]
    assert (obstruction.diameter_mm, obstruction.vane_count) == (2.0, 0)
    assert obstruction.z == pytest.approx(175.0) and obstruction.label == "spider"
    assert any(
        'Surface 4 ("spider") has an obscuration: it was imported as an obstruction' in note
        for note in loaded.notes
    )


@pytest.mark.parametrize("aperture_line", ["CLAP 0 4 0", "SQAP 4 4 0"])
def test_an_aperture_off_the_axis_is_left_out(tmp_path, aperture_line):
    """A rectangle's decentre was once dropped, centring it silently (#416)."""
    block = f"  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  {aperture_line}\n  OBDC 2 0"
    loaded, _ = load(tmp_path, [block])
    assert apertures_of(loaded) == []
    assert any("centred off the axis" in note for note in loaded.notes)


def edit_file(zmx_path: str, old: str, new: str) -> None:
    """Replace text in a ZMX file."""
    path = Path(zmx_path)
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))


def test_an_aperture_in_front_of_the_source_plane_is_kept_in_front_of_it(tmp_path):
    """#552: an aperture 10 mm in front of the stop, where the source plane goes, was left out.
    The bench clips the beams' rays, carried back, at an aperture in front of the source plane,
    as Zemax clips them coming from the object."""
    zmx_path = write_scanner_zmx(tmp_path)
    edit_file(
        zmx_path,
        "SURF 1\n  COMM scan mirror\n  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 40\n",
        "SURF 1\n  COMM early\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  CLAP 0 3 0\n"
        "SURF 2\n  COMM scan mirror\n  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 30\n",
    )
    # Renumber the surfaces after the new one (Optiland does not mind, the file's numbers do).
    text = Path(zmx_path).read_text()
    for number in range(5, 1, -1):
        text = text.replace(f"SURF {number}\n  TYPE", f"SURF {number + 1}\n  TYPE")
    Path(zmx_path).write_text(text)
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    (early,) = apertures_of(loaded)
    assert loaded.state.source_z == pytest.approx(110.0)
    assert early.z == pytest.approx(100.0) and early.diameter_mm == pytest.approx(6.0)
    assert loaded.state.is_in_front_of_source(early)
    assert any(
        'Surface 1 ("early") has a 6 mm round aperture in air; it was imported' in note
        for note in loaded.notes
    )


def test_an_aperture_on_the_stop_in_front_of_the_lens_is_kept_on_the_source_plane(tmp_path):
    """#552: the stop's own aperture, on the source plane, was left out; it clips the beams."""
    zmx_path = write_scanner_zmx(tmp_path)
    edit_file(zmx_path, "  STOP\n", "  STOP\n  CLAP 0 3 0\n")
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    (stop,) = apertures_of(loaded)
    assert stop.z == pytest.approx(loaded.state.source_z)
    assert stop.diameter_mm == pytest.approx(6.0)
    assert not any("at or in front of the source plane" in note for note in loaded.notes)


def test_a_dummy_surface_with_an_aperture_next_to_the_lens_is_placed_and_round_trips(tmp_path):
    # No air behind the lens: the aperture is flush with its back vertex (z = 145).
    lens_back = "  COMM flush\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 20\n  CLAP 0 5 0"
    zmx_path = write_scanner_zmx(tmp_path, [lens_back])
    edit_file(zmx_path, "DISZ 30\n  FLAP 0 12.7 0", "DISZ 0\n  FLAP 0 12.7 0")
    flush = load_zmx(zmx_path, OpticalModel().catalog)
    lens, aperture = flush.state.elements
    assert aperture.z == pytest.approx(lens.back_z)
    again = state_from_dict(state_to_dict(flush.state))
    assert [type(element) for element in again.elements] == [PlacedLens, PlacedAperture]
    model = OpticalModel()
    model.state = flush.state
    assert model.trace_fast().spots  # traces


def test_two_apertures_at_one_place_keep_only_the_narrower(tmp_path):
    wide = "  COMM wide\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n  CLAP 0 5 0"
    narrow = "  COMM narrow\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  CLAP 0 2 0"
    loaded, _ = load(tmp_path, [wide, narrow])
    (kept,) = apertures_of(loaded)
    assert kept.diameter_mm == pytest.approx(4.0)
    assert any(
        'Surface 4 ("wide")' in note and "narrower one on surface 5" in note
        for note in loaded.notes
    )


@pytest.mark.parametrize(
    ("first", "second", "kept_is_second", "says_it_differs"),
    [
        ("SQAP 5 5 0", "CLAP 0 4 0", True, False),  # the circle is inside the square
        ("CLAP 0 5 0", "SQAP 3 4 0", True, False),  # the rectangle's corners touch the circle
        ("SQAP 1 5 0", "SQAP 6 2 0", False, True),  # crossed slits: neither holds the other
        ("CLAP 0 5 0", "SQAP 6 1 0", True, True),  # a slit wider than the circle
    ],
)
def test_two_openings_at_one_place_keep_the_smaller_and_say_if_it_is_not_inside_the_other(
    tmp_path, first, second, kept_is_second, says_it_differs
):
    blocks = [
        f"  TYPE STANDARD\n  CURV 0.0\n  DISZ {thickness}\n  {opening}"
        for thickness, opening in ((0, first), (10, second))
    ]
    loaded, _ = load(tmp_path, blocks)
    (kept,) = apertures_of(loaded)
    words = (second if kept_is_second else first).split()
    if words[0] == "SQAP":
        assert kept.rectangle_mm == pytest.approx((2 * float(words[1]), 2 * float(words[2])))
    else:
        assert kept.diameter_mm == pytest.approx(2 * float(words[2]))
    (note,) = [note for note in loaded.notes if "at the same place" in note]
    assert ("lets through rays that Zemax blocks" in note) == says_it_differs


def test_a_last_aperture_moves_the_image_plane_behind_it(tmp_path):
    block = "  COMM end baffle\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n  CLAP 0 6 0"
    loaded, _ = load(tmp_path, [block])
    (baffle,) = apertures_of(loaded)
    assert loaded.state.image_z - baffle.z == pytest.approx(1.0)
    assert "The image plane was moved back 1 mm, to be 1 mm behind the last aperture." in (
        loaded.notes
    )


def test_apertures_are_put_among_the_lenses_in_the_files_order(tmp_path):
    glass = (
        "  TYPE STANDARD\n  CURV 0.02\n  DISZ 4\n  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0\n"
        "  FLAP 0 12.7 0"
    )
    back = "  TYPE STANDARD\n  CURV -0.02\n  DISZ 10\n  FLAP 0 12.7 0"
    loaded, _ = load(tmp_path, [BAFFLE.format(radius=8), glass, back, BAFFLE.format(radius=9)])
    kinds = [type(element) for element in loaded.state.elements]
    assert kinds == [PlacedLens, PlacedAperture, PlacedLens, PlacedAperture]
    z_values = [element.z for element in loaded.state.elements]
    assert z_values == sorted(z_values)


def test_an_aperture_inside_a_concave_back_face_is_left_out(tmp_path):
    # A meniscus whose back face is concave: its rim stands behind its vertex, so a flat
    # aperture at the vertex would be inside the glass.
    zmx_path = write_scanner_zmx(tmp_path, ["  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  CLAP 0 9 0"])
    edit_file(zmx_path, "CURV -0.02\n  DISZ 30", "CURV 0.02\n  DISZ 0")
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    assert apertures_of(loaded) == []
    assert any("does not fit beside" in note for note in loaded.notes)


# ------------------------------------------- an aperture in front of the beam narrows it (#207)


def early_aperture_file(tmp_path, aperture_line: str, on_axis: bool, enpd: str = "4") -> str:
    """SCANNER_ZMX with a surface 1 in front of its stop, 10 mm before it, with this aperture.

    ``on_axis`` leaves one field on the axis; otherwise the file keeps its fields at 0, 4 and
    8 degrees.
    """
    zmx_path = write_scanner_zmx(tmp_path)
    text = Path(zmx_path).read_text()
    for number in range(3, 0, -1):
        text = text.replace(f"SURF {number}\n", f"SURF {number + 1}\n")
    text = text.replace(
        "SURF 2\n  COMM scan mirror",
        f"SURF 1\n  COMM early\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  {aperture_line}\n"
        "SURF 2\n  COMM scan mirror",
    )
    text = text.replace("ENPD 4", f"ENPD {enpd}")
    if on_axis:
        text = text.replace("FTYP 0 0 3", "FTYP 0 0 1").replace("XFLN 0 0 0", "XFLN 0")
        text = text.replace("YFLN 0 4 8", "YFLN 0")
    Path(zmx_path).write_text(text)
    return zmx_path


def spot_radius_mm(state) -> float:
    """The RMS spot radius (mm) of the first field, all rays counted alike."""
    model = OpticalModel()
    model.state = state
    spot = model.trace_fast().spots[0]
    return float(np.sqrt(spot.x.var() + spot.y.var()))


def test_a_round_aperture_narrower_than_an_on_axis_collimated_beam_narrows_the_beam(tmp_path):
    narrowed = load_zmx(
        early_aperture_file(tmp_path, "CLAP 0 1 0", on_axis=True), OpticalModel().catalog
    )
    assert [light.diameter_mm for light in narrowed.state.fields] == [2.0]
    assert apertures_of(narrowed) == []
    assert any(
        'Surface 1 ("early") has a 2 mm round aperture' in note
        and "beams were made 2 mm wide" in note
        for note in narrowed.notes
    )
    assert not any("so it was left out" in note for note in narrowed.notes)

    # The same rays as a 2 mm entrance pupil with nothing in front, as Optiland traces them.
    (tmp_path / "plain").mkdir()
    plain_path = early_aperture_file(tmp_path / "plain", "CLAP 0 9 0", on_axis=True, enpd="2")
    plain = load_zmx(plain_path, OpticalModel().catalog)
    assert spot_radius_mm(narrowed.state) == pytest.approx(spot_radius_mm(plain.state))
    assert spot_radius_mm(narrowed.state) > 0.0


@pytest.mark.parametrize(
    "aperture_line", ["CLAP 0 3 0", "SQAP 1 1 0 0", "CLAP 1 1 0", "CLAP 0 1 0\n  OBDC 0.5 0"]
)
def test_an_aperture_that_is_not_a_narrower_round_one_does_not_narrow_the_beam(
    tmp_path, aperture_line
):
    """Wider than the 4 mm beam, a square one, an annular one (blocking the middle), or one
    that is off centre: the beam keeps its width, and the aperture is imported in front of the
    source plane as one behind it would be (#552), or left out with its note (off centre)."""
    loaded = load_zmx(
        early_aperture_file(tmp_path, aperture_line, on_axis=True), OpticalModel().catalog
    )
    assert [light.diameter_mm for light in loaded.state.fields] == [4.0]
    assert not any("so the beams were made" in note for note in loaded.notes)
    early_notes = [note for note in loaded.notes if 'Surface 1 ("early")' in note]
    if "OBDC" in aperture_line:
        assert apertures_of(loaded) == [] and "left out" in early_notes[0]
    else:
        (early,) = apertures_of(loaded)
        assert loaded.state.is_in_front_of_source(early) and "imported" in early_notes[0]


@pytest.mark.parametrize(
    ("aperture_line", "rectangle_mm"), [("CLAP 0 1 0", None), ("SQAP 0.5 1 0", (1.0, 2.0))]
)
def test_an_aperture_in_front_of_tilted_beams_clips_them_as_zemax_does(
    tmp_path, aperture_line, rectangle_mm
):
    """#552: the 2 mm aperture 10 mm in front of the source plane clips the 4 mm beams there,
    more of the tilted ones. It was left out, and every ray reached the image. A rectangle
    2 mm high does the same (#23)."""
    zmx_path = early_aperture_file(tmp_path, aperture_line, on_axis=False)
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    state = loaded.state
    assert {light.diameter_mm for light in state.fields} == {4.0}
    (early,) = apertures_of(loaded)
    assert state.is_in_front_of_source(early) and early.rectangle_mm == rectangle_mm

    # Physics check: ray by ray, the bench stops the rays Optiland stops tracing the file, and
    # the others land where Optiland's do (fields at 0, 4 and 8 degrees: 0, 0.5 and 1).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(zmx_path)
    pupil_y = np.linspace(-1.0, 1.0, 21)
    bench_optic = build_optic(state)
    for light, field_y in zip(state.fields, [0.0, 0.5, 1.0], strict=True):
        launched, unaimable = launch_fields_reporting(
            state, [light], bench_optic, np.zeros_like(pupil_y), pupil_y
        )
        assert not unaimable
        rays = trace_rays(bench_optic, join_rays(launched))
        bench_through = np.asarray(rays.i) > 0.0
        optic.trace_generic(0.0, field_y, np.zeros_like(pupil_y), pupil_y, 0.55)
        file_through = np.asarray(optic.surfaces.intensity)[-1] > 0.0
        assert 0 < bench_through.sum() < len(pupil_y)
        assert list(bench_through) == list(file_through)
        file_y_mm = np.asarray(optic.surfaces.y)[-1]
        assert np.asarray(rays.y)[bench_through] == pytest.approx(
            file_y_mm[bench_through], abs=1e-6
        )


def test_an_aperture_beyond_a_medium_left_out_in_front_of_the_source_plane_is_left_out(
    tmp_path,
):
    """#552 review: an aperture in air, then 30 mm of water that the bench cannot hold in front of
    the source plane, then the stop. Kept, the aperture would clip the rays carried back through
    air, not water: 18 of 41 rays through at 4 degrees, not Zemax's 23."""
    zmx_path = write_scanner_zmx(tmp_path)
    text = Path(zmx_path).read_text()
    for number in range(3, 0, -1):
        text = text.replace(f"SURF {number}\n", f"SURF {number + 3}\n")
    text = text.replace(
        "SURF 4\n  COMM scan mirror",
        "SURF 1\n  COMM early\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 5\n  CLAP 0 2.5 0\n"
        "SURF 2\n  COMM RayCrafter medium\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 30\n"
        "  GLAS WATER 0 0 1.333 55 0 0 0 0 0 0\n"
        "SURF 3\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 5\n  CLAP 0 20 0\n"
        "SURF 4\n  COMM scan mirror",
    )
    Path(zmx_path).write_text(text)
    loaded = load_zmx(zmx_path, OpticalModel().catalog)

    assert not any(element.z < loaded.state.source_z - 6.0 for element in apertures_of(loaded))
    assert any(
        'Surface 1 ("early")' in note and "at or in front of the source plane" in note
        for note in loaded.notes
    )


def load_with_image_aperture(tmp_path, aperture_line: str):
    """Import SCANNER_ZMX with this line (e.g. 'CLAP 0 0.3 0') added to its image surface."""
    zmx_path = Path(write_scanner_zmx(tmp_path))
    text = zmx_path.read_text(encoding="utf-8").rstrip("\n")
    zmx_path.write_text(f"{text}\n  {aperture_line}\n", encoding="utf-8")
    return load_zmx(str(zmx_path), OpticalModel().catalog)


def image_aperture_note(loaded) -> str:
    return next(note for note in loaded.notes if "the image surface" in note)


def test_a_round_aperture_on_the_image_surface_becomes_the_images_clear_aperture(tmp_path):
    # An aperture on the image surface is the design's own (#225): no element is made, the
    # focus plane stays where it is, and the note says it was imported.
    loaded = load_with_image_aperture(tmp_path, "CLAP 0 0.3 0")
    assert apertures_of(loaded) == []
    assert loaded.state.image_semi_aperture_mm == pytest.approx(0.3)
    assert loaded.state.image_z == pytest.approx(175.0)  # the focus plane stays where it is
    note = image_aperture_note(loaded)
    assert note.startswith("Surface 4, the image surface, has a 0.6 mm round aperture.")
    assert "imported as the image's clear aperture" in note


def test_a_round_aperture_that_stops_nothing_is_imported_too(tmp_path):
    loaded = load_with_image_aperture(tmp_path, "CLAP 0 20 0")
    assert loaded.state.image_semi_aperture_mm == pytest.approx(20.0)


def test_an_aperture_on_the_image_surface_that_cannot_be_imported_is_left_out_with_a_note(tmp_path):
    # A ring, or an aperture off the axis, is not a round opening about the axis: it is left
    # out, and the note says whether any of the file's rays are outside it.
    loaded = load_with_image_aperture(tmp_path, "CLAP 0 0.3 0\n  OBDC 0.1 0")
    assert loaded.state.image_semi_aperture_mm is None
    note = image_aperture_note(loaded)
    assert "can have only a round opening centred on the axis" in note and "left out" in note
    loaded = load_with_image_aperture(tmp_path, "SQAP 0.3 0.2 0 0")
    assert loaded.state.image_semi_aperture_mm is None
    assert "rectangular aperture" in image_aperture_note(loaded)


def test_no_note_without_an_aperture_on_the_image_surface(tmp_path):
    loaded, _ = load(tmp_path, [])
    assert not any("the image surface" in note for note in loaded.notes)
