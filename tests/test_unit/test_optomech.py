"""The packaged optomechanical parts (#450): cage cubes made from vendor STEP files."""

import numpy as np
import pytest

from raycrafter.optomech import EMPTY, FACES, OPTIC, load_part, part_numbers, transverse_axes

PACKAGED = ["C4W", "DFM05R1", "DFM1/M", "DFM1L/M", "DFM2", "DFM32R1/M"]


def test_every_part_is_packaged_and_loads():
    assert set(PACKAGED) <= set(part_numbers())
    for part_number in PACKAGED:
        part = load_part(part_number)
        assert part.part_number == part_number
        assert part.channels


def test_an_unknown_part_is_refused():
    with pytest.raises(KeyError):
        load_part("NOT-A-PART")


@pytest.mark.parametrize("face", list(FACES))
def test_the_axes_across_a_path_are_right_handed(face):
    direction = -np.array(FACES[face], dtype=float)
    first, second = transverse_axes(direction)
    assert np.allclose(np.cross(first, second), direction)


@pytest.mark.parametrize(("part_number", "width_mm"), [("DFM1/M", 50.8), ("DFM2", 88.9)])
def test_the_cube_is_as_wide_as_its_drawing_says(part_number, width_mm):
    # Thorlabs gives 2.00" for the 30 mm cage DFM1 and 3.50" for the 60 mm cage DFM2.
    extent = load_part(part_number).extent_mm
    for axis in (0, 2):
        assert extent[axis, 1] - extent[axis, 0] == pytest.approx(width_mm, abs=0.05)


def test_the_c4w_bore_clips_at_its_own_diameter():
    # The STEP file's bores along x and z are cylinders 26.3 mm across; the rays cast for the
    # channel must find the same edge.
    part = load_part("C4W")
    straight = [c for c in part.channels if c.holder == EMPTY and c.entry_face == "-x"]
    assert len(straight) == 1
    assert straight[0].narrowest_radius_mm() == pytest.approx(26.3 / 2, abs=0.05)


def test_the_c4w_holds_an_optic_only_when_asked():
    part = load_part("C4W")
    assert part.clip is not None
    assert {c.holder for c in part.channels} == {EMPTY, OPTIC}
    # The clip's hole, at 45 degrees, is narrower than the bore across the tilt.
    through_clip = [c for c in part.channels if c.holder == OPTIC and not c.turned]
    assert all(c.narrowest_radius_mm() < 13.0 for c in through_clip)


def _turns(part_number):
    """The (entry face, exit face) of each turned channel."""
    return {(c.entry_face, c.exit_face) for c in load_part(part_number).channels if c.turned}


def test_the_left_turning_cube_is_the_right_turning_one_mirrored():
    # Both files have the same axes (bores along x and z, knob up +y); the DFM1L turns the
    # light the other way, so its turns are the DFM1's mirrored across x = 0.
    def mirrored(face):
        return {"+x": "-x", "-x": "+x"}.get(face, face)

    assert _turns("DFM1/M") == {("-x", "-z"), ("-z", "-x")}
    assert _turns("DFM1L/M") == {(mirrored(a), mirrored(b)) for a, b in _turns("DFM1/M")}


def test_light_is_turned_only_from_the_holders_side():
    # The light meets the optic's coated face through the holder; from the other side it
    # would meet the optic's back, so those channels are not offered.
    for part_number in PACKAGED:
        part = load_part(part_number)
        for channel in part.channels:
            if channel.turned:
                entry_point = np.array(FACES[channel.entry_face], dtype=float)
                assert part.holder_normal @ entry_point < 0


@pytest.mark.parametrize("part_number", PACKAGED)
def test_each_channel_is_measured_from_end_to_end(part_number):
    for channel in load_part(part_number).channels:
        runs = channel.runs
        assert runs[0].from_mm < 0.1
        assert runs[-1].to_mm > channel.length_mm - 0.1
        for before, after in zip(runs, runs[1:]):
            assert after.from_mm > before.to_mm
            assert after.from_mm - before.to_mm < 0.25


@pytest.mark.parametrize("part_number", PACKAGED)
def test_the_drawings_are_whole(part_number):
    part = load_part(part_number)
    assert part.body.triangles.max() < len(part.body.vertices_mm)
    for axis in "xyz":
        assert part.body.cuts[axis]
        assert all(len(ring) > 3 for ring in part.body.cuts[axis])
