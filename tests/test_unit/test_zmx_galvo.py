"""A scanning mirror (galvo) in collimated light imported from Zemax as fields (#168).

Expected values are worked out by hand (the beam's direction from the issue's formula) or are
Zemax's own (the TWINKLE scan lens, ``tests/data/zemax/twinkle_scan_lens.zmx``; its numbers
are from ``evaluation/designs/from_zemax/twinkle_scan_lens/Zemax_reference_output``).
"""

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import trace_spot
from raycrafter.core.state import BeamField, ColourRule, PlacedMirror
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.zmx_galvo import beam_direction
from raycrafter.core.zmx_import import ZmxImportError, load_zmx
from raycrafter.core.zmx_unfold import ZmxGalvo, unfold_zmx_text
from tests.test_unit.test_zmx_unfold import (
    BK7,
    coordbrk,
    fold,
    load,
    mirror,
    plain,
    refusal,
    zmx_text,
)

TWINKLE_SCAN_LENS = Path(__file__).parents[1] / "data" / "zemax" / "twinkle_scan_lens.zmx"
PICK_UP_TILT_X = "PPAR 3 3 -1.0 0.0 0"  # the return break picks PARM 3 up from surface 3, x -1


def galvo_blocks(tilt_deg=7.0, about="x", fold_about="y", returning: str | None = None) -> list:
    """Object at infinity, 20 mm of air, a 45 degree fold whose mirror a galvo tilts, 60 mm to
    the image. The galvo's break is surface 3 and its return surface 5."""
    fold_tilt = {"tilt_x" if fold_about == "x" else "tilt_y": 45.0}
    galvo_tilt = {"tilt_x" if about == "x" else "tilt_y": tilt_deg}
    back_tilt = {"tilt_x" if about == "x" else "tilt_y": -tilt_deg}
    return [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        coordbrk(**fold_tilt),
        coordbrk(**galvo_tilt),
        mirror(),
        returning if returning is not None else coordbrk(**back_tilt),
        coordbrk(**fold_tilt, disz=-60.0),
        plain(0),
    ]


def galvo_text(blocks: list[str], after: str = "") -> str:
    """A file of these blocks with one field, on axis (the shared header has three angles)."""
    one_field = "FTYP 0 0 1 1 0 0 0\nXFLN 0\nYFLN 0\n"
    text = zmx_text(blocks).replace("FTYP 0 0 3 1 0 0 0\nXFLN 0 0 0\nYFLN 0 4 8\n", one_field)
    assert one_field in text
    return text + after


def configurations(*tilts_deg: float, surface=3, parameter=3) -> str:
    """Zemax's multi-configuration editor: one PRAM row per configuration."""
    rows = [
        f'PRAM {surface} {number} {tilt!r} 0 {parameter} 0 1 1 1.0 0.0 0 "" 0'
        for number, tilt in enumerate(tilts_deg, start=1)
    ]
    return "\n".join([f"MNUM {len(tilts_deg)} 1", *rows]) + "\n"


def beams(loaded) -> list[BeamField]:
    return [light for light in loaded.state.fields if isinstance(light, BeamField)]


def angle_to_axis_deg(tilt_deg: float) -> float:
    """The issue's angle of the beam to the axis, for a galvo across a 45 degree fold."""
    return math.degrees(math.acos(math.cos(math.radians(tilt_deg)) ** 2))


def beam_angles_deg(tilt_deg: float) -> tuple[float, float]:
    """The (y, x) angles of the beam of a galvo across a 45 degree fold: the issue's direction
    (-sin^2 t, sqrt(2) sin t cos t, cos^2 t) has slopes -tan^2 t in x and sqrt(2) tan t in y."""
    t = math.radians(tilt_deg)
    return (
        math.degrees(math.atan(math.sqrt(2.0) * math.tan(t))),
        math.degrees(math.atan(-(math.tan(t) ** 2))),
    )


# ----------------------------------------------------------------------------- the direction


@pytest.mark.parametrize("tilt_deg", [-8.0, -1.0, 0.0, 3.0, 8.0])
def test_a_galvo_across_the_fold_sends_the_beam_as_the_issue_works_out(tilt_deg):
    galvo = ZmxGalvo(3, 5, "x", tilt_deg, 0.0, 45.0, 0)
    t = math.radians(tilt_deg)
    expected = [-(math.sin(t) ** 2), math.sqrt(2.0) * math.sin(t) * math.cos(t), math.cos(t) ** 2]
    np.testing.assert_allclose(beam_direction(galvo, "x", tilt_deg), expected, atol=1e-12)


def test_a_galvo_about_the_folds_own_axis_turns_the_beam_by_twice_its_tilt_in_the_fold():
    galvo = ZmxGalvo(3, 5, "y", 5.0, 0.0, 45.0, 0)
    direction = beam_direction(galvo, "y", 5.0)
    assert direction[1] == pytest.approx(0.0, abs=1e-12)
    assert math.degrees(math.acos(direction[2])) == pytest.approx(10.0)


# ------------------------------------------------------------------------------ the import


def test_a_galvo_file_loads_with_the_mirror_at_rest_and_a_beam_pivoting_on_it(tmp_path):
    loaded = load(tmp_path, galvo_text(galvo_blocks(7.0)))
    (folded,) = [element for element in loaded.state.elements if isinstance(element, PlacedMirror)]
    assert (folded.incidence_deg, folded.turn_deg) == (45.0, 180.0)  # the fold alone

    (beam,) = beams(loaded)
    # The beam keeps its true direction: a tilt in y and one in x (#210).
    assert (beam.angle_deg, beam.angle_x_deg) == pytest.approx(beam_angles_deg(7.0))
    assert beam.angle_to_axis_deg == pytest.approx(angle_to_axis_deg(7.0))
    # The beam's centre crosses the axis at the middle of the mirror, 20 mm on, in x and y.
    source_z = loaded.state.source_z
    assert folded.z - source_z == pytest.approx(20.0)
    distance_mm = folded.z - source_z
    crossing_y = beam.offset_mm + distance_mm * math.tan(math.radians(beam.angle_deg))
    crossing_x = beam.offset_x_mm + distance_mm * math.tan(math.radians(beam.angle_x_deg))
    assert (crossing_x, crossing_y) == pytest.approx((0.0, 0.0), abs=1e-12)
    assert beam.offset_x_mm != 0.0
    assert not loaded.state.source_gap_locked
    assert not any("turned into y" in note for note in loaded.notes)
    assert any("clips the beams at rest" in note for note in loaded.notes)


def test_a_galvo_in_a_medium_is_not_read_as_beams(tmp_path):
    """The beams would have to pivot on it in the medium (#201): it is a scanner of the bench
    where its turn is one, else refused."""
    glass = "GLAS WATER 0 0 1.333 55 0 0 0 0 0 0"
    for number in (0, 1):  # the object, or the surface in front of the breaks, holds the glass
        blocks = galvo_blocks(7.0)
        blocks[number] = "\n".join([blocks[number], f"  {glass}"])
        with pytest.raises(ZmxImportError, match="turns a mirror part way along the path"):
            load(tmp_path, galvo_text(blocks))


def test_a_galvo_about_the_folds_own_axis_scans_in_x_and_is_not_turned_into_y(tmp_path):
    loaded = load(tmp_path, galvo_text(galvo_blocks(5.0, about="y")))
    (beam,) = beams(loaded)
    assert beam.angle_deg == pytest.approx(0.0, abs=1e-9)
    assert abs(beam.angle_x_deg) == pytest.approx(10.0)
    assert not any("turned into y" in note for note in loaded.notes)


def test_every_configured_angle_becomes_a_field_and_the_saved_one_is_selected(tmp_path):
    blocks = galvo_blocks(4.0, returning=coordbrk(-4.0, 0.0, 0.0, PICK_UP_TILT_X))
    text = galvo_text(blocks, configurations(4.0, -4.0, 0.0, 4.0, 8.0))
    loaded = load(tmp_path, text)
    expected = [beam_angles_deg(tilt) for tilt in (-4, 0, 4, 8)]  # from the lowest tilt
    angles = [(beam.angle_deg, beam.angle_x_deg) for beam in beams(loaded)]
    np.testing.assert_allclose(angles, expected, atol=1e-8)
    assert loaded.state.selected_field_index == 2  # +4 degrees, configuration 1
    assert loaded.state.colour_rule == ColourRule.ANGLE
    assert any("5 configurations turn the scanning mirror" in note for note in loaded.notes)
    assert not any("Only configuration" in note for note in loaded.notes)


def test_a_galvo_saved_at_rest_still_scans_through_its_configurations(tmp_path):
    # The TWINKLE tube lens: both inner breaks untilted in configuration 1.
    blocks = galvo_blocks(0.0, returning=coordbrk(0.0, 0.0, 0.0, PICK_UP_TILT_X))
    loaded = load(tmp_path, galvo_text(blocks, configurations(0.0, -2.0, 2.0)))
    assert len(beams(loaded)) == 3
    assert loaded.state.fields[loaded.state.selected_field_index].angle_deg == 0.0


def test_an_untilted_pair_with_no_configurations_is_an_ordinary_fold_as_before(tmp_path):
    loaded = load(tmp_path, galvo_text(galvo_blocks(0.0)))
    assert [beam.angle_deg for beam in beams(loaded)] == [0.0]
    assert not any("scanning mirror" in note for note in loaded.notes)


def test_configurations_that_change_more_than_the_galvo_keep_only_the_saved_angle(tmp_path):
    blocks = galvo_blocks(4.0, returning=coordbrk(-4.0, 0.0, 0.0, PICK_UP_TILT_X))
    rows = configurations(4.0, 8.0) + "THIC 6 1 -60 0 0 0 1 1 1 0 0\n"
    text = galvo_text(blocks, rows)
    loaded = load(tmp_path, text)
    assert [beam.angle_to_axis_deg for beam in beams(loaded)] == [
        pytest.approx(angle_to_axis_deg(4.0))
    ]
    assert any("also change other things" in note for note in loaded.notes)


def test_configurations_that_do_not_turn_a_tilted_galvo_say_only_its_angle_was_used(tmp_path):
    rows = "MNUM 2 1\nTHIC 6 1 -60 0 0 0 1 1 1 0 0\nTHIC 6 2 -50 0 0 0 1 1 1 0 0\n"
    loaded = load(tmp_path, galvo_text(galvo_blocks(4.0), rows))
    assert len(beams(loaded)) == 1
    assert any("do not turn the scanning mirror" in note for note in loaded.notes)


def test_configurations_that_change_a_glass_are_not_taken_for_a_scan(tmp_path):
    # A row whose value is not a number still counts as something the configurations change.
    blocks = galvo_blocks(4.0, returning=coordbrk(-4.0, 0.0, 0.0, PICK_UP_TILT_X))
    rows = configurations(4.0, 8.0) + 'GLSS 1 1 N-BK7 0 0 0 0 0 0 0 "" 0\n'
    loaded = load(tmp_path, galvo_text(blocks, rows))
    assert len(beams(loaded)) == 1
    assert any("also change other things" in note for note in loaded.notes)


def test_the_configurations_end_where_their_rows_do(tmp_path):
    # Lines after the editor that look like rows (CONF, OPDC) are not read as part of it.
    blocks = galvo_blocks(4.0, returning=coordbrk(-4.0, 0.0, 0.0, PICK_UP_TILT_X))
    rows = configurations(4.0, 8.0) + "TOL TOFF 0 0 0 0 0 0 0 0\nCONF 10 0 0 0 0 0 0 0 0 0\n"
    assert len(beams(load(tmp_path, galvo_text(blocks, rows)))) == 2


def test_a_galvo_whose_beam_is_not_an_entrance_pupil_diameter_is_refused(tmp_path):
    # "Float by stop size": the beams would be aimed through the stop, not pivot on the mirror.
    blocks = galvo_blocks(4.0)
    text = galvo_text(blocks).replace("ENPD 4\n", "FLOA\n")
    text = text.replace("  STOP\n", '  STOP\n  DIAM 2 0 0 0 1 ""\n')  # the stop's size
    assert "not given by an entrance pupil diameter" in refusal(tmp_path, text)


def test_configurations_whose_return_break_does_not_follow_keep_only_the_saved_angle(tmp_path):
    loaded = load(tmp_path, galvo_text(galvo_blocks(4.0), configurations(4.0, 8.0)))
    assert len(beams(loaded)) == 1
    assert any("does not follow it" in note for note in loaded.notes)


# Anywhere but first in collimated light, a mirror turned by breaks of its own is a scanning
# mirror part way along the path (#387, ``zmx_scanner``), which turns in its plane of incidence:
# these galvos turn across it (about x, in a fold about y).
OUT_OF_PLANE = "out of its plane of incidence"


@pytest.mark.parametrize(
    ("blocks", "reason"),
    [
        (
            [plain("INFINITY"), plain(20, 0.01, BK7), *galvo_blocks()[2:]],
            OUT_OF_PLANE,
        ),
        (
            [plain(100), *galvo_blocks()[1:]],
            OUT_OF_PLANE,
        ),
        (
            [*galvo_blocks()[:2], *fold(45.0, 0.0, 0.0), *galvo_blocks()[2:]],
            OUT_OF_PLANE,
        ),
        (
            [*galvo_blocks()[:-1], *galvo_blocks()[2:]],
            OUT_OF_PLANE,
        ),
        (
            galvo_blocks(returning=coordbrk(tilt_x=-6.0)),
            "not followed by a coordinate break that undoes the tilt of surface 3",
        ),
    ],
    ids=["optic in front", "finite object", "after a fold", "two galvos", "no return"],
)
def test_a_galvo_that_is_not_a_single_one_first_in_collimated_light_is_refused(
    tmp_path, blocks, reason
):
    assert reason in refusal(tmp_path, galvo_text(blocks))


def test_a_galvo_with_fields_off_the_axis_is_refused(tmp_path):
    message = refusal(tmp_path, zmx_text(galvo_blocks()))  # the shared header: 0, 4, 8 degrees
    assert "only with one field on the axis" in message


def test_the_unfolded_text_has_no_trace_of_the_galvo(tmp_path):
    unfolded = unfold_zmx_text(galvo_text(galvo_blocks(7.0)))
    assert "COORDBRK" not in unfolded.text and "MIRROR" not in unfolded.text
    assert unfolded.galvo is not None
    assert (unfolded.galvo.axis, unfolded.galvo.tilt_deg) == ("x", 7.0)


# ------------------------------------------------------------------ against Zemax: TWINKLE

# From Zemax (configurations.csv): galvo tilt -> chief ray's x and y on the image surface (mm),
# RMS spot radius about the centroid (um) and RMS wavefront about the centroid (waves).
ZEMAX_SCAN_LENS = {
    -8.0: ((-1.9179033, -19.2991943), 8.616978, 0.0566940),
    0.0: ((0.0, 0.0), 14.990238, 0.0723022),
    4.0: ((-0.4829272, 9.7668147), 10.412548, 0.0509121),
    7.0: ((-1.4716069, 16.9497400), 5.184746, 0.0363710),
    8.0: ((-1.9179033, 19.2991943), 8.616978, 0.0566940),
}


@pytest.fixture(scope="module")
def scan_lens():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_zmx(str(TWINKLE_SCAN_LENS), OpticalModel().catalog)


def field_of_tilt(loaded, tilt_deg: float) -> BeamField:
    angle_y, angle_x = beam_angles_deg(tilt_deg)
    return min(
        beams(loaded),
        key=lambda beam: abs(beam.angle_deg - angle_y) + abs(beam.angle_x_deg - angle_x),
    )


def test_the_twinkle_scan_lens_has_a_field_for_each_of_its_17_galvo_angles(scan_lens):
    assert len(beams(scan_lens)) == 17  # 18 configurations; 7 degrees twice
    assert all(beam.round_across_beam for beam in beams(scan_lens))  # a mirror keeps it round
    assert not any("narrower across itself" in note for note in scan_lens.notes)
    selected = scan_lens.state.fields[scan_lens.state.selected_field_index]
    assert selected.angle_to_axis_deg == pytest.approx(angle_to_axis_deg(7.0))  # configuration 1


@pytest.mark.parametrize("tilt_deg", sorted(ZEMAX_SCAN_LENS))
def test_the_twinkle_scan_lens_spot_lands_where_zemax_puts_the_chief_ray(scan_lens, tilt_deg):
    spot = trace_spot(scan_lens.state, field_of_tilt(scan_lens, tilt_deg))
    weight = spot.weight / spot.weight.sum()
    centroid_x, centroid_y = np.sum(weight * spot.position_x), np.sum(weight * spot.position_y)
    zemax_x, zemax_y = ZEMAX_SCAN_LENS[tilt_deg][0]
    # The beams keep their x direction, so the scan line has Zemax's bow (#210): x and y, not
    # only the distance from the axis. The centroid, not the chief ray: they differ by coma
    # (0.14 um at most here).
    assert (centroid_x, centroid_y) == pytest.approx((zemax_x, zemax_y), abs=0.5e-3)


@pytest.mark.parametrize("tilt_deg", sorted(ZEMAX_SCAN_LENS))
def test_the_twinkle_scan_lens_spot_and_wavefront_match_zemax(scan_lens, tilt_deg):
    light = field_of_tilt(scan_lens, tilt_deg)
    _, zemax_rms_um, zemax_waves = ZEMAX_SCAN_LENS[tilt_deg]
    # The beams are round across themselves (``BeamField.round_across_beam``), as the mirror's
    # beam is, so the spot is Zemax's to 0.1% (#208). Before, a beam
    # tilted 8 degrees was 1.8% low in spot and 5% low in wavefront.
    spot_um = 1000.0 * trace_spot(scan_lens.state, light).rms_radius
    assert spot_um == pytest.approx(zemax_rms_um, rel=0.001)
    (wave,) = trace_wavefronts(scan_lens.state, [light], 64)
    # 64 samples across the pupil under-read the wavefront by up to 2% here (0.4% on axis,
    # where it reads high); at 128 the 8 degree beam is 1% low. The coarse grid is the limit.
    assert wave.rms_waves == pytest.approx(zemax_waves, rel=0.02)


# ------------------------------------------------------------- lens rims against the galvo (#214)


def galvo_blocks_with_plate(plate_aperture: str) -> list[str]:
    """``galvo_blocks`` with a 2 mm BK7 plate, 40 mm after the mirror, whose faces have this
    aperture line ("DIAM 8 ..." only draws them, "CLAP 0 8 0" blocks rays beyond 8 mm)."""
    blocks = galvo_blocks(0.0, returning=coordbrk(0.0, 0.0, 0.0, PICK_UP_TILT_X))
    blocks[-2] = coordbrk(tilt_y=45.0, disz=-40.0)  # the second fold's break: 40 mm to the plate
    return [
        *blocks[:-1],
        plain(-2, 0.0, BK7, plate_aperture),
        plain(-18, 0.0, plate_aperture),
        blocks[-1],
    ]


def rim_notes(tmp_path, plate_aperture: str) -> list[str]:
    text = galvo_text(galvo_blocks_with_plate(plate_aperture), configurations(0.0, -8.0, 8.0))
    return [note for note in load(tmp_path, text).notes if "no aperture in the file" in note]


def test_a_lens_rim_that_clips_the_galvos_beams_is_noted_with_their_angles(tmp_path):
    # The 4 mm beam at rest fits a plate with a drawn semi-diameter of 3 mm; the galvo's beams at
    # +-8 degrees (11.3 degrees to the axis) reach 40 mm x tan(11.3) = 8 mm from the axis at the
    # plate, which Zemax does not block (the rim is only drawn).
    (note,) = rim_notes(tmp_path, 'DIAM 3 0 0 0 1 ""')
    assert "scanning mirror tilts of -8, 8 degrees" in note
    assert "RayCrafter blocks rays that Zemax lets through" in note


def test_no_rim_note_where_the_file_clips_the_galvos_beams_itself(tmp_path):
    assert rim_notes(tmp_path, "CLAP 0 3 0") == []  # a clear aperture: Zemax blocks there too


def test_no_rim_note_where_the_galvos_beams_fit(tmp_path):
    assert rim_notes(tmp_path, 'DIAM 12 0 0 0 1 ""') == []
