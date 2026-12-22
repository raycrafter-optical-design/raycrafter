"""A flat plate tilted and tilted back (by SCBD or by coordinate breaks), imported tilted
(#206, #151, #425).

The files are built from small texts (the helpers of ``test_zmx_unfold``). The physics is
checked against Optiland tracing the same plate tilted by coordinate breaks, never against
the code under test, and the TWINKLE excitation numbers against Zemax's own output.
"""

import math
import warnings

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel
from raycrafter.core.media import medium_index
from raycrafter.core.zmx_plate import (
    ZmxTiltedPlate,
    astigmatism_waves,
    plate_shift_mm,
    shift_left_over_mm,
)
from tests.test_unit.test_zmx_unfold import (
    BK7,
    coordbrk,
    fold,
    load,
    plain,
    refusal,
    write,
    zmx_text,
)

FRONT_TILT = "SCBD 1 0 0 0 -0.37 45 0 0"  # as the TWINKLE excitation file's dichroic
BACK_TILT = "SCBD 2 0 0 0 0 -45 0 0"
PARAXIAL_LENS = "  PARM 1 40.0\n  PARM 2 1"


def ideal_lens(distance_mm: float) -> str:
    """A paraxial lens of 40 mm focal length with ``distance_mm`` behind it."""
    return f"  TYPE PARAXIAL\n  CURV 0.0\n{PARAXIAL_LENS}\n  DISZ {distance_mm}"


def plate_blocks(front=FRONT_TILT, back=BACK_TILT, curvature=0.0) -> list[str]:
    return [
        plain(1.1, curvature, BK7, front, 'COMM "dichroic"'.replace('"', "")),
        plain(30, 0.0, back),
    ]


def collimated_file(**kwargs) -> str:
    """A plate in collimated light, in front of an ideal lens."""
    blocks = [plain("INFINITY"), plain(10, 0.0, "STOP"), *plate_blocks(**kwargs)]
    return zmx_text([*blocks, ideal_lens(40.0), plain(0)])


def converging_file() -> str:
    """The same plate, behind a lens that makes the beam converge (f = 40 mm, 4 mm wide)."""
    blocks = [plain("INFINITY"), plain(10, 0.0, "STOP"), ideal_lens(15.0), *plate_blocks()]
    return zmx_text([*blocks, plain(0)])


def optiland_spot_widths_mm(text: str, tmp_path, name: str) -> tuple[float, float]:
    """The x and y standard deviations (mm) of the on-axis spot of a file with a tilted plate
    made of coordinate breaks (which Optiland reads), all rays counted alike."""
    path = write(tmp_path, text, name=name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(path)
    optic.trace(0.0, 0.0, 0.55, 6, "hexapolar")
    x, y = np.asarray(optic.surfaces.x)[-1], np.asarray(optic.surfaces.y)[-1]
    return float(x.std()), float(y.std())


def coordinate_break_version(converging: bool) -> str:
    plate = [
        coordbrk(tilt_x=45.0),
        plain(1.1, 0.0, BK7),
        plain(0.0),
        coordbrk(tilt_x=-45.0, disz=30.0),
    ]
    if converging:
        blocks = [plain("INFINITY"), plain(10, 0.0, "STOP"), ideal_lens(15.0), *plate, plain(0)]
    else:
        blocks = [plain("INFINITY"), plain(10, 0.0, "STOP"), *plate, ideal_lens(40.0), plain(0)]
    return zmx_text(blocks)


def spot_widths_mm(state) -> tuple[float, float]:
    """The x and y standard deviations (mm) of the bench's on-axis spot."""
    model = OpticalModel()
    model.state = state
    spot = model.trace_fast().spots[0]
    return float(spot.x.std()), float(spot.y.std())


def spot_radius_mm(state) -> float:
    return float(np.hypot(*spot_widths_mm(state)))


def plate_offset_mm(thickness_mm: float = 1.1, tilt_deg: float = 45.0) -> float:
    """How far the imported plate's front vertex is moved back, so that its faces, turned about
    its centre, lie in the file's planes (turned about its front vertex)."""
    return thickness_mm * (1.0 / math.cos(math.radians(tilt_deg)) - 1.0) / 2.0


def test_a_tilted_plate_in_collimated_light_is_imported_tilted_with_a_note(tmp_path):
    loaded = load(tmp_path, collimated_file())
    (note,) = [note for note in loaded.notes if "SCBD" in note]
    assert 'Surfaces 2 and 3 ("dichroic")' in note
    assert "flat plate 1.1 mm thick, tilted 45 degrees about x by SCBD" in note
    assert "is tilted on the bench too" in note and "each beam sideways by 0.369 mm" in note
    assert "0.78 mm off the file's axis" in note and "decentre of -0.37 mm is left out" in note
    lenses = [e for e in loaded.state.elements if type(e).__name__ == "PlacedLens"]
    assert len(lenses) == 2
    assert (lenses[0].tilt_x_deg, lenses[0].tilt_y_deg) == (45.0, 0.0)
    # As Optiland traces the tilted plate, it adds nothing to this beam, nor does the import.
    tilted = optiland_spot_widths_mm(coordinate_break_version(False), tmp_path, "tilted.zmx")
    assert max(tilted) < 1e-6
    assert spot_radius_mm(loaded.state) < 1e-6


def test_the_plate_in_converging_light_gives_the_spot_optiland_traces_from_the_file(tmp_path):
    """The astigmatism a tilted plate adds is all there: the imported bench's spot is the one
    Optiland traces through the file's own coordinate breaks."""
    text = coordinate_break_version(True)
    loaded = load(tmp_path, text)
    tilted = optiland_spot_widths_mm(text, tmp_path, "tilted.zmx")
    assert tilted[0] > 0.1  # a spot of a tenth of a millimetre: the plate spoils this beam
    assert spot_widths_mm(loaded.state) == pytest.approx(tilted, rel=1e-6)
    # The same plate as the SCBD form is read the same way.
    scbd = load(
        tmp_path, converging_file().replace(FRONT_TILT, "SCBD 1 0 0 0 0 45 0 0"), name="s.zmx"
    )
    assert spot_widths_mm(scbd.state) == pytest.approx(tilted, rel=1e-6)


def test_a_plate_after_a_fold_mirror_is_imported_too(tmp_path):
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(45.0, 0.0, -50.0),
        plain(-1.1, 0.0, BK7, FRONT_TILT),
        plain(-30, 0.0, BACK_TILT),
        ideal_lens(-40.0),
        plain(0),
    ]
    loaded = load(tmp_path, zmx_text(blocks))
    assert any("is tilted on the bench too" in note for note in loaded.notes)
    plate = [e for e in loaded.state.elements if type(e).__name__ == "PlacedLens"][0]
    assert abs(plate.tilt_x_deg) == 45.0
    # One mirror passed: the file's decentre is not checked against the plate's own shift.
    assert not any("off the axis behind the plate" in note for note in loaded.notes)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"back": "SCBD 2 0 0 0 0 -40 0 0"}, "Surface 2 is tilted or decentred"),  # not back
        ({"back": "SCBD 2 0 0 0 0.1 -45 0 0"}, "Surface 2 is tilted or decentred"),  # decentre
        ({"back": "SCBD 1 0 0 0 0 -45 0 0"}, "Surface 2 is tilted or decentred"),  # before
        ({"front": "SCBD 2 0 0 0 -0.37 45 0 0"}, "Surface 2 is tilted or decentred"),
        ({"front": "SCBD 1 0 0 0.2 -0.37 45 0 0"}, "Surface 2 is tilted or decentred"),  # sideways
        ({"front": "SCBD 1 0 0 0 -0.37 45 5 0"}, "Surface 2 is tilted or decentred"),  # two axes
        ({"front": "SCBD 1 0 0 0 -0.37 45 0 5"}, "Surface 2 is tilted or decentred"),  # about z
        ({"front": "SCBD 1 1 0 0 -0.37 45 0 0"}, "Surface 2 is tilted or decentred"),  # order
        ({"curvature": 0.01}, "Surface 2 is tilted or decentred"),  # a lens, not a plate
    ],
)
def test_anything_but_the_exact_plate_pattern_is_refused_as_before(tmp_path, kwargs, reason):
    assert reason in refusal(tmp_path, collimated_file(**kwargs))


def test_a_plate_with_no_tilt_back_is_refused(tmp_path):
    text = collimated_file(back="COMM plain")
    assert "Surface 2 is tilted or decentred (SCBD)" in refusal(tmp_path, text)


def test_the_astigmatism_formula_matches_an_optiland_trace_of_a_tilted_plate(tmp_path):
    """The separation of the tangential and sagittal foci of a converging beam, from rays."""
    text = (
        zmx_text(
            [
                plain("INFINITY"),
                plain(5, 0.0, "STOP"),
                ideal_lens(0.0)
                .replace("PARM 1 40.0", "PARM 1 20.0")
                .replace("DISZ 0.0", "DISZ 20"),
                coordbrk(tilt_x=45.0),
                plain(1.1, 0.0, BK7),
                plain(0.0),
                coordbrk(tilt_x=-45.0),
                plain(0),
            ]
        )
        .replace("ENPD 4", "ENPD 0.2")
        .replace("WAVM 1 0.55 1", "WAVM 1 0.92 1")
    )
    path = write(tmp_path, text, name="plate.zmx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(path)
    index = max(
        float(np.ravel(surface.material_post.n(0.92))[0]) for surface in optic.surfaces.surfaces
    )
    assert 1.4 < index < 1.6

    def focus_along_z(px: float, py: float, along: str) -> float:
        crossings = []
        for sign in (1.0, -1.0):
            optic.trace_generic(0.0, 0.0, sign * px, sign * py, 0.92)
            surfaces = optic.surfaces
            position = float(np.asarray(getattr(surfaces, along))[-1][0])
            slope = float(np.asarray(surfaces.L if along == "x" else surfaces.M)[-1][0])
            crossings.append(-position / (slope / float(np.asarray(surfaces.N)[-1][0])))
        return float(np.mean(crossings))

    separation_mm = focus_along_z(0.0, 1.0, "y") - focus_along_z(1.0, 0.0, "x")
    plate = ZmxTiltedPlate(2, 3, "x", 45.0, 0.0, 1.1)
    # astigmatism_waves with a marginal angle of 1 rad and 1 nm per... gives A / (4 sqrt 6 lambda)
    wavelength_nm = 920.0
    formula_mm = astigmatism_waves(plate, index, 45.0, 1.0, wavelength_nm) * (
        wavelength_nm * 1e-6 * 4.0 * math.sqrt(6.0)
    )
    assert formula_mm == pytest.approx(separation_mm, rel=0.01)


def test_the_shift_of_a_tilted_plate_matches_optiland_and_zemax_for_the_excitation_dichroic():
    # Optiland's own ray through the same plate leaves it 0.36512 mm to the side (N-BK7, 0.92 um).
    assert plate_shift_mm(1.1, 45.0, 1.5072) == pytest.approx(0.36512, abs=1e-3)
    # In Zemax's output for excitation_twinkle.ZMX the chief ray after the plate reaches its
    # ideal objective (f = 7.2 mm) with slope M/N = 0.10807/0.99414, so it is 0.7827 mm off the
    # axis there; the file's decentre leaves 0.78 mm.
    plate = ZmxTiltedPlate(34, 35, "x", 45.0, -0.37, 1.1, "dichroic", mirrors_passed=4)
    assert shift_left_over_mm(plate, 1.5072) == pytest.approx(7.2 * 0.10807 / 0.99414, abs=0.01)


# --------------------------------------------------- a plate tilted by coordinate breaks


def break_plate(tilt=45.0, about="x", back_tilt=None, back_disz=0.0, after=30.0) -> list[str]:
    """A plate tilted by a coordinate break in front and one behind tilting back."""
    back_tilt = -tilt if back_tilt is None else back_tilt
    key, back_key = ("tilt_x", "tilt_x") if about == "x" else ("tilt_y", "tilt_y")
    return [
        coordbrk(**{key: tilt}),
        plain(1.1, 0.0, BK7, "COMM dichroic"),
        plain(back_disz),
        coordbrk(**{back_key: back_tilt}, disz=after),
    ]


def break_plate_file(**kwargs) -> str:
    """A plate tilted by coordinate breaks in collimated light, in front of an ideal lens."""
    blocks = [plain("INFINITY"), plain(10, 0.0, "STOP"), *break_plate(**kwargs)]
    return zmx_text([*blocks, ideal_lens(40.0), plain(0)])


@pytest.mark.parametrize("about", ["x", "y"])
def test_a_plate_tilted_by_coordinate_breaks_is_imported_tilted_like_an_scbd_plate(tmp_path, about):
    loaded = load(tmp_path, break_plate_file(about=about))
    (note,) = [note for note in loaded.notes if "by coordinate breaks" in note]
    assert 'Surfaces 3 and 4 ("dichroic")' in note
    assert f"flat plate 1.1 mm thick, tilted 45 degrees about {about}" in note
    assert "is tilted on the bench too" in note and "each beam sideways by 0.369 mm" in note
    lenses = [
        element for element in loaded.state.elements if type(element).__name__ == "PlacedLens"
    ]
    assert len(lenses) == 2
    # The ideal lens is 30 mm behind the plate's back vertex, along the axis, as in the file.
    plate, ideal = lenses
    assert (plate.tilt_x_deg, plate.tilt_y_deg) == ((45.0, 0.0) if about == "x" else (0.0, 45.0))
    front_z = plate.z - plate_offset_mm()
    assert ideal.z - front_z == pytest.approx(1.1 * math.cos(math.radians(45.0)) + 30.0)
    assert spot_radius_mm(loaded.state) < 1e-6
    # The same plate as the SCBD form gives the same bench.
    scbd = load(tmp_path, collimated_file(front="SCBD 1 0 0 0 0 45 0 0"), name="scbd.zmx")
    scbd_lenses = [e for e in scbd.state.elements if type(e).__name__ == "PlacedLens"]
    assert [lens.z for lens in scbd_lenses] == pytest.approx([lens.z for lens in lenses])


def test_a_plate_tilted_by_coordinate_breaks_after_a_fold_mirror_is_imported(tmp_path):
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(45.0, 0.0, -50.0),
        coordbrk(tilt_y=-45.0),
        plain(-1.1, 0.0, BK7),
        plain(0.0),
        coordbrk(tilt_y=45.0, disz=-30.0),
        ideal_lens(-40.0),
        plain(0),
    ]
    loaded = load(tmp_path, zmx_text(blocks))
    assert any("by coordinate breaks" in note and "tilted on" in note for note in loaded.notes)
    lenses = [
        element for element in loaded.state.elements if type(element).__name__ == "PlacedLens"
    ]
    assert abs(lenses[0].tilt_y_deg) == 45.0
    front_z = lenses[0].z - plate_offset_mm()
    assert lenses[1].z - front_z == pytest.approx(1.1 * math.cos(math.radians(45.0)) + 30.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"back_tilt": -40.0},  # does not tilt back
        {"back_disz": 0.5},  # the back face is followed by a distance along the tilted axis
    ],
)
def test_breaks_that_do_not_make_the_exact_plate_pattern_are_refused_as_before(tmp_path, kwargs):
    message = refusal(tmp_path, break_plate_file(**kwargs))
    assert "Surface 2 is a tilted coordinate break" in message


# ------------------------------------------------------- media beside the plate (#525)

WATER = "GLAS WATER 0 0 1.333 55.8 0 0 0 0 0 0"
SF2 = "GLAS SF2 0 0 1.64769 33.85 0 0 0 0 0 0"


def lens_then_plate(in_front: str, behind: str, by_scbd: bool, last_curvature=0.0) -> str:
    """A lens, 10 mm of a glass, a plate tilted by 20 degrees, 10 mm of another, a lens."""
    if by_scbd:
        plate = [
            plain(1.1, 0.0, BK7, "SCBD 1 0 0 0 0 20 0 0"),
            plain(10, 0.0, behind, "SCBD 2 0 0 0 0 -20 0 0"),
        ]
    else:
        plate = [
            coordbrk(tilt_x=20.0),
            plain(1.1, 0.0, BK7),
            plain(0.0, 0.0, behind),
            coordbrk(tilt_x=-20.0, disz=10.0),
        ]
    lens = [plain(4, 0.02, BK7), plain(10, -0.02, in_front)]
    last = [plain(4, last_curvature, BK7), plain(20)]
    return zmx_text([plain("INFINITY"), plain(5, 0.0, "STOP"), *lens, *plate, *last, plain(0)])


@pytest.mark.parametrize("by_scbd", [False, True])
def test_a_file_with_water_beside_a_tilted_plate_needs_no_marker(tmp_path, by_scbd):
    """#525: Zemax's own water, without the comments RayCrafter writes, is a medium."""
    loaded = load(tmp_path, lens_then_plate(WATER, WATER, by_scbd))
    first, plate, last = loaded.state.elements
    assert [each.medium_after for each in (first, plate, last)] == ["WATER", "WATER", "air"]
    assert (plate.tilt_x_deg, plate.thickness) == pytest.approx((20.0, 1.1))
    # A plate in water shifts light less than in air: its glass over the water's index.
    index = medium_index("N-BK7", 550.0) / medium_index("WATER", 550.0)
    (note,) = [note for note in loaded.notes if "flat plate" in note]
    assert f"sideways by {plate_shift_mm(1.1, 20.0, index):.3f} mm" in note


@pytest.mark.parametrize("by_scbd", [False, True])
@pytest.mark.parametrize(("in_front", "behind"), [(SF2, "COMM air"), ("COMM air", SF2), (SF2, SF2)])
def test_a_tilted_plate_cemented_to_a_glass_is_refused(tmp_path, by_scbd, in_front, behind):
    """A glass beside the plate that nothing says is a medium may be a lens cemented to it."""
    text = lens_then_plate(in_front, behind, by_scbd)
    message = refusal(tmp_path, text)
    assert "part of a lens" in message or "Only a flat plate" in message


def test_a_tilted_layer_of_water_between_two_blocks_is_refused(tmp_path):
    """The faces that tilt are the blocks', not a plate's."""
    blocks = [
        plain("INFINITY"),
        plain(5, 0.0, "STOP"),
        plain(10, 0.0, BK7),
        coordbrk(tilt_x=20.0),
        plain(1.1, 0.0, WATER),
        plain(0.0, 0.0, BK7),
        coordbrk(tilt_x=-20.0, disz=10.0),
        plain(20),
        plain(0),
    ]
    assert "part of a lens" in refusal(tmp_path, zmx_text(blocks))
