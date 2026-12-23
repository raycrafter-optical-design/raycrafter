"""Saving a design with fold mirrors as a ZMX file (#153).

Expected values come from outside the code under test: the file is read back by RayCrafter's
importer (a round trip, which proves little alone, as reader and writer could share a mistake),
and by Optiland, which follows Zemax's coordinate breaks and reflects real rays. Optiland's
surface positions and ray hits in the folded file are compared with the straight system's, put
in space by ``fold_path`` (checked against Optiland's positions for the importer in
``test_zmx_unfold``).
"""

import itertools
import re
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel, fold_mirrors, fold_path
from raycrafter.core.examples import galilean_telescope
from raycrafter.core.field_launch import pupil_points
from raycrafter.core.media import set_gap_medium
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.state import (
    AXIS_START_Z,
    BeamField,
    MirrorShape,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
)
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_fold_export import ascii_comment, insert_folds, without_fold_mirrors
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_unfold import unfold_zmx_text

MODEL = OpticalModel(empty=True)
CATALOG = MODEL.catalog
TURNS = (0.0, 90.0, 180.0, 270.0)


# ------------------------------------------------------------------------------- the benches


def lens(part_number: str, z: float, flipped: bool = False) -> PlacedLens:
    placed = MODEL.make_lens(part_number)
    placed.z = z
    return placed


def mirror(z: float, **settings) -> PlacedMirror:
    settings.setdefault("diameter_mm", 100.0)
    return fold_mirrors.make_mirror(z, **settings)


def bench(elements, image_after_mm: float = 120.0, source_z=None, fields=None) -> OpticalState:
    """The elements in the order given, an image plane after the last, one beam by default.

    The source plane is the first lens's front (no stop at the source plane in the file) unless
    ``source_z`` says otherwise.
    """
    last = max(element.back_z for element in elements)
    first_lens = next(element for element in elements if isinstance(element, PlacedLens))
    return OpticalState(
        elements=list(elements),
        image_z=last + image_after_mm,
        source_z=first_lens.z if source_z is None else source_z,
        fields=fields or [BeamField(diameter_mm=10.0, angle_deg=2.0)],
    )


def two_lenses_between(first_mirror: PlacedMirror | None, second_mirror=None) -> OpticalState:
    """AC254-100-A, up to two mirrors, AC254-150-A (the mirrors are given at their z)."""
    first = lens("AC254-100-A", 100.0)
    second = lens("AC254-150-A", first.back_z + 120.0)
    mirrors = [m for m in (first_mirror, second_mirror) if m is not None]
    return bench([first, *mirrors, second], image_after_mm=140.0)


def two_mirrors(turns, incidences) -> OpticalState:
    """Two lenses with two mirrors between them, turning as asked."""
    back = lens("AC254-100-A", 100.0).back_z
    return two_lenses_between(
        mirror(back + 30.0, incidence_deg=incidences[0], turn_deg=turns[0]),
        mirror(back + 80.0, incidence_deg=incidences[1], turn_deg=turns[1]),
    )


def exported(state: OpticalState, tmp_path: Path, name: str = "folded.zmx") -> Path:
    path = tmp_path / name
    save_zmx(state, str(path))
    return path


def blocks_of(path: Path) -> list[list[str]]:
    """The file's surfaces, each as its stripped lines (the SURF line first)."""
    text = path.read_text(encoding="ascii")
    return [
        [line.strip() for line in block.split("\n") if line.strip()]
        for block in re.split(r"(?m)^(?=SURF )", text)[1:]
    ]


def value_of(block: list[str], key: str) -> list[str]:
    found = [line.split()[1:] for line in block if line.split()[:1] == [key]]
    assert len(found) == 1, f"{key} in {block}"
    return found[0]


def parm(block: list[str], number: int) -> str:
    """The value of a surface's ``PARM number`` line."""
    found = [line.split()[2] for line in block if line.split()[:2] == ["PARM", str(number)]]
    assert len(found) == 1
    return found[0]


def kind_of(block: list[str]) -> str:
    return value_of(block, "TYPE")[0]


def read_in_optiland(path: Path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_zemax_file(str(path))


# ------------------------------------------------------------- designs without mirrors


def test_inserting_no_folds_returns_the_text_itself():
    lines = ["VERS 1", "SURF 0", "  DISZ INFINITY", "SURF 1", "  DISZ 0", ""]

    assert insert_folds(lines, galilean_telescope()) is lines


# ------------------------------------------------------------------- the lines of a fold


def test_a_fold_is_a_break_a_mirror_and_a_break_between_the_surfaces(tmp_path):
    state = two_lenses_between(mirror(0.0))
    state.elements[1].z = state.elements[0].back_z + 30.0
    path = exported(state, tmp_path)

    blocks = blocks_of(path)

    assert [block[0] for block in blocks] == [f"SURF {n}" for n in range(len(blocks))]
    kinds = [kind_of(block) for block in blocks]
    start = kinds.index("COORDBRK")
    assert kinds[start : start + 3] == ["COORDBRK", "STANDARD", "COORDBRK"]
    first_break, mirror_block, second_break = blocks[start : start + 3]
    for one_break in (first_break, second_break):
        assert [parm(one_break, n) for n in range(1, 7)] == [
            "0",
            "0",
            "45.0",
            "0",
            "0",
            "0",
        ]
    assert value_of(first_break, "DISZ") == ["0"] and value_of(mirror_block, "DISZ") == ["0"]
    assert value_of(mirror_block, "GLAS") == "MIRROR 0 0 1.5 40 0 0 0 0 0 0".split()
    # The lens in front of it has the first part of the gap; the break has the rest, reversed.
    gap_mm = state.elements[2].z - state.elements[0].back_z
    assert float(value_of(blocks[start - 1], "DISZ")[0]) == pytest.approx(30.0)
    assert float(value_of(second_break, "DISZ")[0]) == pytest.approx(-(gap_mm - 30.0))


@pytest.mark.parametrize(
    ("turn_deg", "incidence_deg", "tilt", "value"),
    [
        # After 0 mirrors Zemax's axes are the path's; the signs follow zmx_unfold's docstring.
        (90.0, 40.0, 3, "40.0"),
        (270.0, 40.0, 3, "-40.0"),
        (0.0, 40.0, 4, "-40.0"),
        (180.0, 40.0, 4, "40.0"),
    ],
)
def test_the_first_mirrors_tilt_is_about_x_or_y_with_the_sign_of_its_direction(
    tmp_path, turn_deg, incidence_deg, tilt, value
):
    state = two_lenses_between(mirror(0.0, turn_deg=turn_deg, incidence_deg=incidence_deg))
    state.elements[1].z = state.elements[0].back_z + 30.0

    blocks = blocks_of(exported(state, tmp_path))

    one_break = next(block for block in blocks if kind_of(block) == "COORDBRK")
    other = 7 - tilt  # PARM 3 and 4 are the two tilts
    assert parm(one_break, tilt) == value
    assert parm(one_break, other) == "0"


ELLIPSE_ALONG = 10.0 * 2**0.5  # half the diameter times the square root of 2


@pytest.mark.parametrize(
    ("shape", "turn_deg", "keyword", "x_half", "y_half", "covering_radius"),
    [
        # Half-widths in the mirror's own axes: x runs across a tilt about x, along one about y.
        (MirrorShape.RECTANGLE, 90.0, "SQAP", 10.0, 15.0, np.hypot(10.0, 15.0)),
        (MirrorShape.RECTANGLE, 0.0, "SQAP", 15.0, 10.0, np.hypot(10.0, 15.0)),
        (MirrorShape.ELLIPSE, 90.0, "ELAP", 10.0, ELLIPSE_ALONG, ELLIPSE_ALONG),
        (MirrorShape.ELLIPSE, 180.0, "ELAP", ELLIPSE_ALONG, 10.0, ELLIPSE_ALONG),
    ],
)
def test_the_outline_is_the_mirrors_aperture_in_its_own_axes(
    tmp_path, shape, turn_deg, keyword, x_half, y_half, covering_radius
):
    state = two_lenses_between(
        mirror(
            150.0, shape=shape, turn_deg=turn_deg, diameter_mm=20.0, width_mm=20.0, length_mm=30.0
        )
    )
    state.elements[1].z = state.elements[0].back_z + 30.0

    blocks = blocks_of(exported(state, tmp_path))

    mirror_block = next(
        block for block in blocks if "GLAS" in " ".join(block) and "MIRROR" in " ".join(block)
    )
    assert [float(word) for word in value_of(mirror_block, keyword)] == pytest.approx(
        [x_half, y_half, 0.0]
    )
    # The semi-diameter covers the face, and is fixed as on the lenses.
    assert float(value_of(mirror_block, "DIAM")[0]) == pytest.approx(covering_radius)
    assert value_of(mirror_block, "DIAM")[1:] == ["1", "0", "0", "1", '""']
    assert value_of(mirror_block, "MEMA")[1:] == ["0", "0", "0", "1", '""']


def test_a_round_mirror_is_a_clear_aperture_of_its_radius(tmp_path):
    state = two_lenses_between(mirror(150.0, shape=MirrorShape.ROUND, diameter_mm=20.0))
    state.elements[1].z = state.elements[0].back_z + 30.0

    blocks = blocks_of(exported(state, tmp_path))

    mirror_block = next(
        block for block in blocks if "GLAS" in " ".join(block) and "MIRROR" in " ".join(block)
    )
    assert value_of(mirror_block, "CLAP") == ["0", "10.0", "0"]
    assert float(value_of(mirror_block, "DIAM")[0]) == 10.0


def test_the_label_is_an_ascii_comment(tmp_path):
    state = two_lenses_between(mirror(150.0, label="Flip é mirror\t#2 →"))
    state.elements[1].z = state.elements[0].back_z + 30.0

    path = exported(state, tmp_path)

    path.read_text(encoding="ascii")  # no other character is in the file
    mirror_block = next(block for block in blocks_of(path) if "GLAS MIRROR" in " ".join(block))
    assert value_of(mirror_block, "COMM") == ["Flip", "e", "mirror", "#2"]
    assert ascii_comment("→") == ""
    # No comment line when there is nothing to say.
    unnamed = exported(two_lenses_between(mirror(150.0)), tmp_path, "unnamed.zmx")
    mirror_block = next(b for b in blocks_of(unnamed) if "GLAS MIRROR" in " ".join(b))
    assert not any(line.startswith("COMM") for line in mirror_block)


# ------------------------------------------------------------------------- what is refused


def test_a_direction_that_is_not_up_down_towards_or_away_is_refused_and_nothing_is_written(
    tmp_path,
):
    state = two_lenses_between(mirror(150.0, turn_deg=90.0), mirror(160.0, label="side"))
    state.elements[1].z, state.elements[2].z = (state.elements[0].back_z + z for z in (30.0, 60.0))
    state.elements[2].turn_deg = 45.0
    path = tmp_path / "refused.zmx"

    with pytest.raises(ValueError, match="mirror 2 .side.*up, down, towards and away"):
        save_zmx(state, str(path))

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_a_refusal_leaves_a_file_that_was_there_alone(tmp_path):
    state = two_lenses_between(mirror(150.0, turn_deg=10.0))
    state.elements[1].z = state.elements[0].back_z + 30.0
    path = tmp_path / "old.zmx"
    path.write_text("old")

    with pytest.raises(ValueError, match="up, down, towards and away"):
        save_zmx(state, str(path))

    assert path.read_text() == "old"


def test_a_mirror_in_front_of_a_finite_object_is_refused_and_nothing_is_written(tmp_path):
    state = finite_object_bench(mirror_z=10.0)
    path = tmp_path / "refused.zmx"

    with pytest.raises(ValueError, match="in front of the object"):
        save_zmx(state, str(path))

    assert list(tmp_path.iterdir()) == []


def test_a_mirror_behind_the_image_plane_is_refused(tmp_path):
    state = two_lenses_between(None)
    state.elements.append(mirror(state.image_z + 10.0))

    with pytest.raises(ValueError, match="behind the surface"):
        save_zmx(state, str(tmp_path / "refused.zmx"))

    assert list(tmp_path.iterdir()) == []


def test_a_mirror_inside_a_lens_is_refused(tmp_path):
    state = two_lenses_between(None)
    first = state.elements[0]
    state.elements.insert(1, mirror(first.z + 0.5 * first.thickness))

    with pytest.raises(ValueError):
        save_zmx(state, str(tmp_path / "refused.zmx"))

    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------- the round trip


def finite_object_bench(mirror_z: float = 40.0) -> OpticalState:
    """An object point at z = 20, a mirror, and an AC254-100-A at z = 60."""
    return bench(
        [mirror(mirror_z), lens("AC254-100-A", 60.0)],
        source_z=20.0,
        fields=[ObjectPoint(height_y_mm=1.0, numerical_aperture=0.05)],
    )


def lens_elements(state: OpticalState) -> list[PlacedLens]:
    return [element for element in state.elements if isinstance(element, PlacedLens)]


def assert_same_folds(original: OpticalState, loaded: OpticalState) -> None:
    """Same elements in the same order and distances from the first lens, same mirrors."""
    assert [type(element) for element in original.elements] == [
        type(element) for element in loaded.elements
    ]
    reference = lens_elements(original)[0].z
    imported_reference = lens_elements(loaded)[0].z
    for before, after in zip(original.elements, loaded.elements):
        assert after.z - imported_reference == pytest.approx(before.z - reference, abs=1e-6)
        if isinstance(before, PlacedLens):
            assert after.part_number == before.part_number
        if isinstance(before, PlacedMirror):
            assert after.incidence_deg == pytest.approx(before.incidence_deg, abs=1e-6)
            assert after.turn_deg == pytest.approx(before.turn_deg, abs=1e-6)
            assert after.shape == before.shape
            assert after.label == before.label
            assert after.half_width_mm == pytest.approx(before.half_width_mm)
            assert after.half_length_mm == pytest.approx(before.half_length_mm)


def round_trip(state: OpticalState, tmp_path: Path) -> OpticalState:
    loaded = load_zmx(str(exported(state, tmp_path)), CATALOG)
    return loaded.state


@pytest.mark.parametrize("turn_deg", TURNS)
# A polygon is refused and a free ellipse comes back as the largest 45 degree ellipse inside it
# (the importer is unchanged, #451): both are tested in test_mirror_polygon.
@pytest.mark.parametrize("shape", [MirrorShape.ROUND, MirrorShape.RECTANGLE, MirrorShape.ELLIPSE])
def test_a_mirror_of_each_shape_and_direction_comes_back(tmp_path, shape, turn_deg):
    state = two_lenses_between(
        mirror(
            140.0,
            shape=shape,
            turn_deg=turn_deg,
            incidence_deg=35.0,
            diameter_mm=40.0,
            width_mm=30.0,
            length_mm=44.0,
            label="steer",
        )
    )
    state.elements[1].z = state.elements[0].back_z + 25.0

    assert_same_folds(state, round_trip(state, tmp_path))


@pytest.mark.parametrize("second_turn", TURNS)
@pytest.mark.parametrize("first_turn", TURNS)
def test_two_mirrors_come_back_each_with_its_direction(tmp_path, first_turn, second_turn):
    state = two_mirrors((first_turn, second_turn), (40.0, 55.0))
    state.elements[1].label, state.elements[2].label = "first", "second"
    state.elements[2].shape = MirrorShape.RECTANGLE

    assert_same_folds(state, round_trip(state, tmp_path))


def test_a_mirror_in_front_of_the_first_lens_gets_a_flat_surface_before_it(tmp_path):
    first = lens("AC254-100-A", 100.0)
    state = bench([mirror(60.0, turn_deg=90.0), first], image_after_mm=120.0)
    path = exported(state, tmp_path)

    blocks = blocks_of(path)

    assert [kind_of(block) for block in blocks[:5]] == [
        "STANDARD",
        "STANDARD",
        "COORDBRK",
        "STANDARD",
        "COORDBRK",
    ]
    assert value_of(blocks[0], "DISZ") == ["INFINITY"]
    dummy = blocks[1]
    assert value_of(dummy, "CURV") == ["0.0"] and "GLAS" not in " ".join(dummy)
    # At the start of the axis, 60 - AXIS_START_Z in front of the mirror.
    assert float(value_of(dummy, "DISZ")[0]) == pytest.approx(60.0 - AXIS_START_Z)
    assert float(value_of(blocks[4], "DISZ")[0]) == pytest.approx(-40.0)
    assert_same_folds(state, round_trip(state, tmp_path))


def test_a_mirror_in_front_of_the_stop_at_the_source_plane_gets_its_surface_too(tmp_path):
    first = lens("AC254-100-A", 150.0)
    state = bench([mirror(80.0), first], source_z=120.0)  # the scanner is behind the mirror

    blocks = blocks_of(exported(state, tmp_path))

    stops = [number for number, block in enumerate(blocks) if "STOP" in block]
    kinds = [kind_of(block) for block in blocks]
    assert kinds[:6] == ["STANDARD", "STANDARD", "COORDBRK", "STANDARD", "COORDBRK", "STANDARD"]
    assert stops == [5]  # the stop at the source plane, after the fold, as the beam is there
    assert float(value_of(blocks[4], "DISZ")[0]) == pytest.approx(-40.0)
    assert float(value_of(blocks[5], "DISZ")[0]) == pytest.approx(-30.0)


def test_a_mirror_between_the_source_plane_and_the_first_lens_splits_that_gap(tmp_path):
    first = lens("AC254-100-A", 150.0)
    state = bench([mirror(130.0, turn_deg=270.0), first], source_z=100.0)

    blocks = blocks_of(exported(state, tmp_path))

    assert [kind_of(block) for block in blocks[:5]] == [
        "STANDARD",
        "STANDARD",
        "COORDBRK",
        "STANDARD",
        "COORDBRK",
    ]
    assert "STOP" in blocks[1]
    assert float(value_of(blocks[1], "DISZ")[0]) == pytest.approx(30.0)
    assert float(value_of(blocks[4], "DISZ")[0]) == pytest.approx(-20.0)
    assert_same_folds(state, round_trip(state, tmp_path))


def test_a_mirror_behind_the_last_lens_splits_the_distance_to_the_image(tmp_path):
    state = two_lenses_between(None)
    state.elements.append(mirror(state.elements[-1].back_z + 50.0, turn_deg=180.0))
    state.image_z = state.elements[-1].z + 130.0
    blocks = blocks_of(exported(state, tmp_path))

    image = blocks[-1]
    after_mirror = blocks[-2]
    assert kind_of(after_mirror) == "COORDBRK"
    assert float(value_of(after_mirror, "DISZ")[0]) == pytest.approx(
        -(state.image_z - state.elements[-1].z)
    )
    assert float(value_of(image, "DISZ")[0]) == 0.0
    assert_same_folds(state, round_trip(state, tmp_path))


def test_a_finite_object_distance_is_split_by_the_mirror(tmp_path):
    state = finite_object_bench()

    blocks = blocks_of(exported(state, tmp_path))

    assert float(value_of(blocks[0], "DISZ")[0]) == pytest.approx(20.0)  # 20 to 40
    assert [kind_of(block) for block in blocks[:4]] == [
        "STANDARD",
        "COORDBRK",
        "STANDARD",
        "COORDBRK",
    ]
    assert float(value_of(blocks[3], "DISZ")[0]) == pytest.approx(-20.0)  # 40 to 60, reversed
    assert_same_folds(state, round_trip(state, tmp_path))


def test_a_beam_from_a_point_source_is_split_the_same_way(tmp_path):
    first = lens("AC254-100-A", 100.0)
    beam = BeamField(diameter_mm=10.0, vergence_dioptres=-5.0)  # a point 200 mm in front
    state = bench([mirror(60.0), first], fields=[beam])

    blocks = blocks_of(exported(state, tmp_path))

    assert float(value_of(blocks[0], "DISZ")[0]) == pytest.approx(200.0 - 40.0)
    assert float(value_of(blocks[3], "DISZ")[0]) == pytest.approx(-40.0)


def test_two_mirrors_at_one_z_keep_the_order_of_the_bench(tmp_path):
    first = lens("AC254-100-A", 100.0)
    at = first.back_z + 40.0
    state = bench(
        [first, mirror(at, turn_deg=90.0), mirror(at, turn_deg=0.0, incidence_deg=30.0)]
        + [lens("AC254-150-A", at + 60.0)]
    )

    blocks = blocks_of(exported(state, tmp_path))
    breaks = [block for block in blocks if kind_of(block) == "COORDBRK"]

    assert len(breaks) == 4
    assert parm(breaks[0], 3) == "45.0"
    # The second mirror, after one, has z reversed: the light turning to +x needs a tilt of +30.
    assert parm(breaks[2], 4) == "30.0"
    assert float(value_of(breaks[1], "DISZ")[0]) == 0.0  # no distance between the folds
    assert_same_folds(state, round_trip(state, tmp_path))


def test_a_mirror_at_an_aperture_goes_by_the_order_on_the_bench(tmp_path):
    first = lens("AC254-100-A", 100.0)
    at = first.back_z + 40.0
    for aperture_first in (True, False):
        iris = PlacedAperture(z=at, diameter_mm=8.0)
        pair = [iris, mirror(at)] if aperture_first else [mirror(at), iris]
        state = bench([first, *pair, lens("AC254-150-A", at + 60.0)])

        blocks = blocks_of(exported(state, tmp_path, f"{aperture_first}.zmx"))

        kinds = [
            "IRIS"
            if "CLAP" in " ".join(block) and float(value_of(block, "CLAP")[1]) == 4.0
            else kind_of(block)
            for block in blocks
        ]
        start = next(n for n, kind in enumerate(kinds) if kind in ("IRIS", "COORDBRK"))
        expected = ["IRIS", "COORDBRK", "STANDARD", "COORDBRK"]
        if not aperture_first:
            expected = ["COORDBRK", "STANDARD", "COORDBRK", "IRIS"]
        assert kinds[start : start + 4] == expected


def test_an_open_aperture_and_a_mirror_exactly_at_a_lens_front_or_back(tmp_path):
    first = lens("AC254-100-A", 100.0)
    second = lens("AC254-150-A", first.back_z + 50.0)
    state = bench(
        [
            first,
            mirror(first.back_z, turn_deg=90.0),  # touching the back of the first lens
            PlacedAperture(z=first.back_z + 10.0, diameter_mm=None),
            mirror(second.z, turn_deg=90.0),  # touching the front of the second
            second,
        ]
    )

    written = round_trip(state, tmp_path)

    mirrors = [e for e in written.elements if isinstance(e, PlacedMirror)]
    reference = lens_elements(written)[0]
    assert [m.z - reference.z for m in mirrors] == pytest.approx(
        [first.back_z - 100.0, second.z - 100.0]
    )


# ----------------------------------------- the lenses after a fold, as the file writes them


def lens_blocks(path: Path) -> list[list[str]]:
    """The file's surfaces that are not breaks or mirrors, without the object and image."""
    return [
        block
        for block in blocks_of(path)[1:-1]
        if kind_of(block) != "COORDBRK" and "GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0" not in block
    ]


ASPHERE = "AL2550G-A"  # an even asphere with a conic
CONIC = "ACL2520U-A"  # a conic condenser


def numbers_on(block: list[str], key: str) -> dict[str, list[float]]:
    """Each ``key`` line of a surface as numbers, by its first number for PARM (else ``""``)."""
    found = {}
    for line in block:
        words = line.split()
        if words[:1] == [key]:
            found[words[1] if key == "PARM" else ""] = [
                float(word) for word in words[2 if key == "PARM" else 1 :] if word != '""'
            ]
    return found


@pytest.mark.parametrize("part_number", [ASPHERE, CONIC, "ACT508-200-A"])
@pytest.mark.parametrize("mirror_count", [0, 1, 2])
def test_surfaces_behind_an_odd_number_of_mirrors_are_written_reversed(
    tmp_path, part_number, mirror_count
):
    """Compared with the file the same bench gives with no mirror: curvature, coefficients and
    thickness change sign after one mirror and are as they were after two; the conic stays."""
    glass = lens("AC254-100-A", 100.0)
    back = glass.back_z
    target = lens(part_number, back + 200.0)
    mirrors = [mirror(back + 40.0 + 40.0 * n, turn_deg=90.0 * (n + 1)) for n in range(mirror_count)]
    state = bench([glass, *mirrors, target])
    straight = blocks_of(exported(without_fold_mirrors(state), tmp_path, "straight.zmx"))
    folded = lens_blocks(exported(state, tmp_path, "folded.zmx"))
    sign = -1.0 if mirror_count % 2 == 1 else 1.0

    for before, after in zip(
        straight[-target.surface_count - 1 : -1], folded[-target.surface_count :]
    ):
        assert numbers_on(after, "CURV")[""][0] == pytest.approx(
            sign * numbers_on(before, "CURV")[""][0]
        )
        assert numbers_on(after, "DISZ")[""][0] == pytest.approx(
            sign * numbers_on(before, "DISZ")[""][0]
        )
        assert numbers_on(after, "CONI") == numbers_on(before, "CONI")  # as it is
        parms_before, parms_after = numbers_on(before, "PARM"), numbers_on(after, "PARM")
        assert parms_after.keys() == parms_before.keys()
        for number, (value,) in parms_before.items():
            assert parms_after[number][0] == pytest.approx(sign * value)
    if part_number == ASPHERE:  # it has coefficients and a conic to check
        assert any(numbers_on(block, "PARM") for block in folded[-target.surface_count :])
        assert any(numbers_on(block, "CONI") for block in folded[-target.surface_count :])


def test_a_paraxial_lens_after_a_fold_keeps_its_focal_length(tmp_path):
    model = OpticalModel(empty=True)
    first = model.make_paraxial_lens(100.0, z=100.0)
    second = model.make_paraxial_lens(60.0, z=250.0)
    state = bench([first, mirror(170.0), second], image_after_mm=60.0)

    blocks = blocks_of(exported(state, tmp_path))

    paraxial = [block for block in blocks if kind_of(block) == "PARAXIAL"]
    assert [float(parm(block, 1)) for block in paraxial] == [100.0, 60.0]
    assert float(value_of(paraxial[0], "DISZ")[0]) == pytest.approx(70.0)
    assert float(value_of(blocks[-2], "DISZ")[0]) == pytest.approx(-60.0)  # second lens to image
    assert_same_folds(state, round_trip(state, tmp_path))


@pytest.mark.parametrize("mirror_count", [1, 2])
def test_cemented_achromats_after_folds_come_back(tmp_path, mirror_count):
    first = lens("ACT508-200-A", 100.0)
    back = first.back_z
    mirrors = [
        mirror(back + 50.0 + 60.0 * n, turn_deg=90.0 if n == 0 else 0.0)
        for n in range(mirror_count)
    ]
    second = lens("ACT508-250-A", back + 50.0 + 60.0 * mirror_count + 40.0)
    state = bench([first, *mirrors, second, lens("AC254-100-A", second.back_z + 20.0)])

    assert_same_folds(state, round_trip(state, tmp_path))


def test_the_text_unfolds_to_the_straight_systems_text(tmp_path):
    """Taking the folds out with the importer's unfolder gives the straight file again."""
    state = two_mirrors((90.0, 0.0), (40.0, 55.0))
    state.elements[0] = lens(ASPHERE, 100.0)
    state.elements[3].z = state.elements[0].back_z + 120.0
    state.image_z = state.elements[3].back_z + 140.0
    folded = exported(state, tmp_path, "folded.zmx").read_text()
    straight = exported(without_fold_mirrors(state), tmp_path, "straight.zmx")
    unfolded_path = tmp_path / "unfolded.zmx"
    unfolded_path.write_text(unfold_zmx_text(folded).text)

    got_blocks, want_blocks = blocks_of(unfolded_path), blocks_of(straight)

    assert len(got_blocks) == len(want_blocks)
    for got, want in zip(got_blocks, want_blocks):
        for key in ("TYPE", "CURV", "DISZ", "CONI", "STOP", "GLAS", "CLAP", "DIAM"):
            ours = [line.split()[1:] for line in got if line.split()[:1] == [key]]
            theirs = [line.split()[1:] for line in want if line.split()[:1] == [key]]
            assert len(ours) == len(theirs)
            for ours_words, theirs_words in zip(ours, theirs):
                assert len(ours_words) == len(theirs_words)
                for ours_word, theirs_word in zip(ours_words, theirs_words):
                    if re.fullmatch(r"-?[0-9.]+(E[+-]?[0-9]+)?", theirs_word, re.IGNORECASE):
                        assert float(ours_word) == pytest.approx(float(theirs_word), abs=1e-9)
                    else:
                        assert ours_word == theirs_word


# -------------------------------------------------- Optiland follows the folds as we expect


def space_positions(state: OpticalState) -> np.ndarray:
    """Where the straight system's surfaces and the mirrors are in space, in path order, from
    Optiland's straight z and ``fold_path``."""
    straight = build_optic(without_fold_mirrors(state))
    start = without_fold_mirrors(state).first_surface_z()
    path_z = [
        float(np.ravel(surface.geometry.cs.position_in_gcs[2])[0]) + start
        for surface in straight.surfaces.surfaces[1:]
    ]
    mirror_z = [element.z for element in state.elements if isinstance(element, PlacedMirror)]
    z_values = sorted(path_z + mirror_z, key=lambda z: (z, z in mirror_z and z in path_z))
    legs = fold_path.legs(state)
    return np.array(fold_path.to_space(legs, 0.0, 0.0, np.array(z_values))).T


def optiland_positions(path: Path) -> np.ndarray:
    optic = read_in_optiland(path)
    return np.array(
        [
            np.asarray(surface.geometry.cs.position_in_gcs, dtype=float).ravel()
            for surface in optic.surfaces.surfaces[1:]
        ]
    )


@pytest.mark.parametrize("second_turn", TURNS)
@pytest.mark.parametrize("first_turn", TURNS)
def test_two_mirrors_put_every_surface_where_the_fold_path_says(tmp_path, first_turn, second_turn):
    state = two_mirrors((first_turn, second_turn), (40.0, 55.0))
    expected = space_positions(state)

    found = optiland_positions(exported(state, tmp_path))

    # The file's first surface is the stop, at the first lens; the file's image plane is last.
    assert len(found) == len(expected)
    np.testing.assert_allclose(found - found[0], expected - expected[0], atol=1e-9)


def hits_in_path_axes(optic, state: OpticalState) -> np.ndarray:
    """Where Optiland's last trace hit the image plane, in the path's axes: (x, y)."""
    legs = fold_path.legs(state)
    image = np.asarray(optic.surfaces.surfaces[-1].geometry.cs.position_in_gcs, float).ravel()
    hit = np.array([optic.surfaces.x[-1][0], optic.surfaces.y[-1][0], optic.surfaces.z[-1][0]])
    at_image = np.array(fold_path.to_space(legs, 0.0, 0.0, state.image_z))
    x, y, _ = fold_path.to_path(legs, *(at_image + hit - image), leg=len(legs) - 1)
    return np.array([x, y])


def ray_differences(state: OpticalState, tmp_path: Path) -> float:
    """The largest difference (mm) in the image plane between Optiland's real-ray trace of
    the folded file and of the straight file, the folded hits in the last mirror's axes."""
    folded = read_in_optiland(exported(state, tmp_path, "folded.zmx"))
    straight = read_in_optiland(exported(without_fold_mirrors(state), tmp_path, "straight.zmx"))
    worst = 0.0
    heights = [0.0, 1.0] if len(straight.fields.get_field_coords()) > 1 else [0.0]
    for field_y, pupil_x, pupil_y in itertools.product(heights, (-0.8, 0.0, 0.6), (-0.9, 0.0, 0.7)):
        straight.trace_generic(
            0.0, field_y, pupil_x, pupil_y, straight.wavelengths.primary_wavelength.value
        )
        folded.trace_generic(
            0.0, field_y, pupil_x, pupil_y, folded.wavelengths.primary_wavelength.value
        )
        want = np.array([straight.surfaces.x[-1][0], straight.surfaces.y[-1][0]])
        assert np.all(np.isfinite(want)) and np.all(np.isfinite(hits_in_path_axes(folded, state)))
        worst = max(worst, float(np.max(np.abs(hits_in_path_axes(folded, state) - want))))
    return worst


@pytest.mark.parametrize("second_turn", TURNS)
@pytest.mark.parametrize("first_turn", TURNS)
def test_two_mirrors_trace_real_rays_as_the_straight_system_does(tmp_path, first_turn, second_turn):
    state = two_mirrors((first_turn, second_turn), (40.0, 55.0))

    assert ray_differences(state, tmp_path) < 1e-9


def aspheric_after_two_folds() -> OpticalState:
    first = lens("AC254-100-A", 100.0)
    back = first.back_z
    return bench(
        [
            first,
            mirror(back + 30.0, turn_deg=270.0, incidence_deg=30.0),
            mirror(back + 70.0, turn_deg=0.0, incidence_deg=60.0),
            lens(ASPHERE, back + 120.0),
            lens(CONIC, back + 180.0, flipped=True),
        ],
        image_after_mm=100.0,
    )


@pytest.mark.parametrize(
    "make_state",
    [
        pytest.param(lambda: two_lenses_between(mirror(150.0, turn_deg=90.0)), id="one fold"),
        pytest.param(aspheric_after_two_folds, id="aspheric and conic after two folds"),
        pytest.param(
            lambda: bench(
                [
                    lens("AC254-100-A", 100.0),
                    mirror(150.0, turn_deg=270.0),
                    lens(ASPHERE, 220.0),
                    lens(CONIC, 280.0),
                ],
                image_after_mm=100.0,
            ),
            id="aspheric and conic after one fold",
        ),
        pytest.param(
            lambda: bench(
                [mirror(60.0, turn_deg=0.0), lens("AC254-100-A", 100.0)], image_after_mm=100.0
            ),
            id="in front of the first lens",
        ),
        pytest.param(
            lambda: bench(
                [lens("AC254-100-A", 150.0), mirror(260.0, turn_deg=180.0)],
                image_after_mm=100.0,
                source_z=40.0,
            ),
            id="behind the last lens, stop at the source plane",
        ),
        pytest.param(
            lambda: bench([mirror(120.0), lens("AC254-100-A", 150.0)], source_z=100.0),
            id="between the source plane and the first lens",
        ),
        pytest.param(
            lambda: bench(
                [mirror(60.0, turn_deg=270.0), lens("AC254-100-A", 150.0)], source_z=120.0
            ),
            id="in front of the stop at the source plane",
        ),
        pytest.param(finite_object_bench, id="finite object"),
        pytest.param(
            lambda: bench(
                [mirror(60.0, turn_deg=90.0), lens("ACT508-200-A", 100.0)],
                fields=[BeamField(diameter_mm=10.0, vergence_dioptres=-4.0)],
            ),
            id="point source",
        ),
        pytest.param(
            lambda: bench(
                [
                    lens("ACT508-200-A", 100.0),
                    mirror(140.0, turn_deg=0.0),
                    lens("ACT508-250-A", 200.0),
                    mirror(290.0, turn_deg=270.0),
                    lens("AC254-100-A", 320.0),
                ]
            ),
            id="achromats after one and two folds",
        ),
    ],
)
def test_real_rays_through_the_folded_file_are_those_of_the_straight_system(tmp_path, make_state):
    state = make_state()
    state.elements = sorted(state.elements, key=lambda element: element.z)
    # The straight system's z are not changed by the folds, so these are the ones to compare.

    assert ray_differences(state, tmp_path) < 1e-9


# ------------------------------------------------------------- mirrors in a medium (#201)


def in_medium(state: OpticalState, medium: str, gap_index: int) -> OpticalState:
    """``state`` with a medium in one gap (-1: in front of the first element), which the gaps
    joined to it by mirrors take too."""
    set_gap_medium(state, gap_index, medium)
    return state


def rays_at_image(state: OpticalState) -> np.ndarray:
    """x, y (mm), intensity and optical path (mm, from the chief ray's) of the rays of every
    field at the image plane; a blocked ray has no intensity."""
    pupil_x, pupil_y = pupil_points("hexapolar", 4)
    fields = []
    for light in state.fields:
        optic = build_optic(state)
        rays = trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
        path_mm = np.asarray(rays.opd, float)
        fields.append([rays.x, rays.y, rays.i, path_mm - path_mm[0]])
    return np.array(fields, dtype=float)


def lens_mirror_lens_aperture() -> OpticalState:
    """An open aperture behind the mirror: the medium goes on through both."""
    state = two_lenses_between(mirror(150.0))
    state.elements.insert(2, PlacedAperture(z=170.0, diameter_mm=12.0))
    return state


MIRRORS_IN_A_MEDIUM = [
    pytest.param(lambda: two_lenses_between(mirror(150.0, label="steer")), 0, id="one fold"),
    pytest.param(lambda: two_mirrors((90.0, 0.0), (40.0, 55.0)), 0, id="two folds in a row"),
    pytest.param(lambda: two_lenses_between(mirror(150.0, diameter_mm=8.0)), 0, id="clipping"),
    pytest.param(
        lambda: bench([mirror(60.0, turn_deg=0.0), lens("AC254-100-A", 100.0)]),
        -1,
        id="in front of the first lens",
    ),
    pytest.param(
        lambda: bench([mirror(60.0), lens("AC254-100-A", 150.0)], source_z=120.0),
        -1,
        id="in front of the source plane",
    ),
    pytest.param(
        lambda: bench([mirror(120.0), lens("AC254-100-A", 150.0)], source_z=100.0),
        -1,
        id="behind the source plane",
    ),
    pytest.param(
        lambda: bench([lens("AC254-100-A", 150.0), mirror(200.0, turn_deg=180.0)]),
        0,
        id="behind the last lens",
    ),
    pytest.param(finite_object_bench, -1, id="finite object"),
    pytest.param(lens_mirror_lens_aperture, 0, id="an aperture behind the mirror"),
]


@pytest.mark.parametrize("medium", ["WATER", "N-BK7"])
@pytest.mark.parametrize(("make_state", "gap_index"), MIRRORS_IN_A_MEDIUM)
def test_a_mirror_in_a_medium_comes_back(tmp_path, make_state, gap_index, medium):
    state = in_medium(make_state(), medium, gap_index)
    assert any(
        element.medium_after == medium
        for element in state.elements
        if isinstance(element, PlacedMirror)
    )

    loaded = load_zmx(str(exported(state, tmp_path)), CATALOG)

    assert_same_folds(state, loaded.state)
    assert loaded.state.source_medium == state.source_medium
    assert [element.medium_after for element in loaded.state.elements] == [
        element.medium_after for element in state.elements
    ]
    assert not any("the medium behind it is lost" in note for note in loaded.notes)
    # The rays land where they did, the same ones blocked, by the same optical paths. (N-BK7
    # absorbs a little, and in front of the first lens the beams may start elsewhere.)
    ours, theirs = rays_at_image(state), rays_at_image(loaded.state)
    np.testing.assert_allclose(theirs[:, [0, 1, 3]], ours[:, [0, 1, 3]], atol=1e-7)
    np.testing.assert_array_equal(theirs[:, 2] > 0, ours[:, 2] > 0)


@pytest.mark.parametrize(("make_state", "gap_index"), MIRRORS_IN_A_MEDIUM)
def test_rays_through_mirrors_in_a_medium_are_those_of_the_straight_system(
    tmp_path, make_state, gap_index
):
    """Optiland's own reading of the file, which takes the glass behind a mirror from the
    surface in front, as Zemax does."""
    state = in_medium(make_state(), "WATER", gap_index)
    for element in state.elements:
        if isinstance(element, PlacedMirror):
            element.diameter_mm = 100.0  # the clipping one would block some of the rays compared

    assert ray_differences(state, tmp_path) < 1e-9


def test_the_medium_is_on_the_surface_in_front_of_the_mirrors_only(tmp_path):
    """A coordinate break has no glass of its own in a file Zemax saves, and stays in that of
    the surface in front of it; the mirror's glass is MIRROR."""
    state = in_medium(two_mirrors((90.0, 0.0), (40.0, 55.0)), "WATER", 0)
    blocks = blocks_of(exported(state, tmp_path))
    glasses = [[line.split()[1] for line in block if line.startswith("GLAS")] for block in blocks]
    kinds = [kind_of(block) for block in blocks]

    first_break = kinds.index("COORDBRK")
    assert glasses[first_break - 1] == ["___BLANK"]
    assert glasses[first_break : first_break + 6] == [[], ["MIRROR"], [], [], ["MIRROR"], []]
    assert "RayCrafter medium" in " ".join(blocks[first_break - 1])


def test_an_unmarked_medium_round_a_mirror_is_read(tmp_path):
    """A file made in Zemax has none of RayCrafter's marks: its own water is a medium."""
    state = in_medium(two_lenses_between(mirror(150.0)), "WATER", 0)
    path = exported(state, tmp_path)
    text = re.sub(r"(?m)^  COMM RayCrafter.*\n", "", path.read_text(encoding="ascii"))
    text = re.sub(r"GLAS ___BLANK 1 0", "GLAS WATER 0 0", text).replace("GCAT ", "GCAT MISC ")
    path.write_text(text, encoding="ascii")

    loaded = load_zmx(str(path), CATALOG).state

    (fold,) = [element for element in loaded.elements if isinstance(element, PlacedMirror)]
    assert fold.medium_after == loaded.elements[0].medium_after == "WATER"
    np.testing.assert_allclose(rays_at_image(loaded), rays_at_image(state), atol=1e-6)


def test_a_mirror_between_two_media_is_refused(tmp_path):
    state = in_medium(two_lenses_between(mirror(150.0)), "WATER", 0)
    state.elements[1].medium_after = "air"  # by hand: the bench keeps them the same
    with pytest.raises(ValueError, match="Mirror 1 stands between two media"):
        exported(state, tmp_path)
    assert not (tmp_path / "folded.zmx").exists()


def test_converging_light_that_meets_a_fold_mirror_first_is_read_back(tmp_path):
    """The object's distance is then negative in the file, which is no step backwards: opening the
    file failed (review of #471)."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = replace(model.state.fields[0], diameter_mm=10.0, vergence_dioptres=5.0)
    model.insert_element(model.make_mirror(20.0, turn_deg=0.0, diameter_mm=30.0))
    model.add_lens("AC508-100-A")
    model.autofocus()
    path = tmp_path / "converging.zmx"
    model.save_zmx(str(path))

    read_back = OpticalModel()
    read_back.load_zmx(str(path))

    assert read_back.state.fields[0].vergence_dioptres == pytest.approx(5.0)
    mirror, lens = read_back.state.elements
    assert lens.z - mirror.z == pytest.approx(model.state.elements[1].z - model.state.elements[0].z)
    assert read_back.trace_fast().spots[0].rms_radius == pytest.approx(
        model.trace_fast().spots[0].rms_radius, rel=1e-6
    )
