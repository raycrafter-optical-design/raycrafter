"""Curved mirrors in ZMX files: export and import (#380).

The written file is checked against something outside the code under test: Optiland's own
Zemax reader, which follows the file's mirror and negative thicknesses and reflects real rays
(as Zemax does), must put every ray on the image plane where RayCrafter's unfolded trace does.
The round trip through the importer then checks that the file reads back as the same bench.
"""

import itertools
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel, fold_mirrors, fold_path
from raycrafter.core.media import set_gap_medium
from raycrafter.core.optic_builder import build_optic_for_beam
from raycrafter.core.state import BeamField, OpticalState, PlacedMirror
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_fold_export import without_fold_mirrors
from raycrafter.core.zmx_import import ZmxImportError, load_zmx

RADIUS_MM = 2000.0  # concave, f = 1000 mm
FOCAL_LENGTH_MM = RADIUS_MM / 2
DIAMETER_MM = 200.0  # f/5
FIELD_ANGLES_DEG = (0.0, 0.25, 0.5)
MIRROR_Z = 100.0
CATALOG = OpticalModel(empty=True).catalog


# ------------------------------------------------------------------------------ the benches


def telescope(conic: float, fold_after_mm: float | None = None) -> OpticalState:
    """A curved mirror alone as a telescope's primary, the stop, filled by the fields; with
    ``fold_after_mm``, a 45 degree flat fold that far behind it (a Newtonian)."""
    model = OpticalModel(empty=True)
    primary = fold_mirrors.make_mirror(
        MIRROR_Z, radius_mm=RADIUS_MM, conic=conic, diameter_mm=DIAMETER_MM, label="Primary"
    )
    elements = [primary]
    if fold_after_mm is not None:
        elements.append(fold_mirrors.make_mirror(MIRROR_Z + fold_after_mm, diameter_mm=60.0))
    model.insert_elements(elements)
    state = model.state
    state.source_gap_locked = False
    state.source_z = MIRROR_Z
    state.image_z = MIRROR_Z + FOCAL_LENGTH_MM
    state.fields = [
        BeamField(diameter_mm=DIAMETER_MM, angle_deg=angle, wavelength_nm=550.0)
        for angle in FIELD_ANGLES_DEG
    ]
    model.set_stop(0)
    state.fields_fill_stop = True
    return state


def cassegrain() -> OpticalState:
    """A concave paraboloid and a convex hyperboloid behind it, the focus behind the primary:
    the second mirror's curvature is written after one mirror, so reversed."""
    state = telescope(-1.0)
    secondary = fold_mirrors.make_mirror(
        MIRROR_Z + 750.0, radius_mm=-600.0, conic=-2.5, diameter_mm=60.0
    )
    state.elements.append(secondary)
    state.image_z = secondary.z + 900.0
    return state


def exported(state: OpticalState, tmp_path: Path, name: str = "mirror.zmx") -> Path:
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


def number_on(block: list[str], key: str) -> float:
    (words,) = [line.split()[1:] for line in block if line.split()[:1] == [key]]
    return float(words[0])


def read_in_optiland(path: Path):
    """The file as Optiland's own reader makes it, its rays aimed paraxially.

    The file asks for real ray aiming (the fields fill the stop on the mirror), which Optiland
    reads from 0.7.0: its chief rays then meet the stop on the curved face, not in its vertex
    plane, and land up to 0.11 um (the f/5 mirrors at 0.5 deg) and 2.2 um (the Cassegrain)
    from RayCrafter's. These tests compare the geometry of the file with the bench's.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    optic.ray_tracer.set_aiming("paraxial")
    return optic


def unfolded_optic(state: OpticalState):
    """RayCrafter's own trace: the bench unfolded, as ``optic_builder`` builds it, with the
    fields the file has."""
    straight = without_fold_mirrors(state)
    return build_optic_for_beam(straight, straight.fields[0], field_angles=list(FIELD_ANGLES_DEG))


def hits_in_path_axes(optic, state: OpticalState) -> np.ndarray:
    """Where Optiland's last trace of the folded file met the image plane, in the axes of the
    path's last leg: (x, y)."""
    legs = fold_path.legs(state)
    image = np.asarray(optic.surfaces.surfaces[-1].geometry.cs.position_in_gcs, float).ravel()
    hit = np.array([optic.surfaces.x[-1][0], optic.surfaces.y[-1][0], optic.surfaces.z[-1][0]])
    at_image = np.array(fold_path.to_space(legs, 0.0, 0.0, state.image_z))
    x, y, _ = fold_path.to_path(legs, *(at_image + hit - image), leg=len(legs) - 1)
    return np.array([x, y])


def largest_difference_mm(state: OpticalState, tmp_path: Path, angles_deg) -> float:
    """The largest distance in the image plane between a ray of Optiland's native trace of the
    written (folded) file and the same ray of RayCrafter's unfolded trace."""
    folded = read_in_optiland(exported(state, tmp_path))
    ours = unfolded_optic(state)
    worst = 0.0
    pupil = (-1.0, -0.6, 0.0, 0.5, 1.0)
    for angle_deg, pupil_x, pupil_y in itertools.product(angles_deg, pupil, pupil):
        if math.hypot(pupil_x, pupil_y) > 1.0:
            continue
        field_y = angle_deg / FIELD_ANGLES_DEG[-1]
        ours.trace_generic(0.0, field_y, pupil_x, pupil_y, 0.55)
        folded.trace_generic(0.0, field_y, pupil_x, pupil_y, 0.55)
        want = np.array([ours.surfaces.x[-1][0], ours.surfaces.y[-1][0]])
        got = hits_in_path_axes(folded, state)
        assert np.all(np.isfinite(want)) and np.all(np.isfinite(got))
        worst = max(worst, float(np.max(np.abs(got - want))))
    return worst


# ------------------------------------------------------------------------------- export


def test_the_mirror_is_a_zemax_mirror_with_the_surfaces_behind_it_folded_back(tmp_path):
    blocks = blocks_of(exported(telescope(-1.0), tmp_path))

    mirror = blocks[1]
    assert "GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0" in mirror
    assert "STOP" in mirror and "COMM Primary" in mirror
    # Zemax's concave mirror, met by light along +z, has a negative radius.
    assert number_on(mirror, "CURV") == pytest.approx(-1.0 / RADIUS_MM)
    assert number_on(mirror, "CONI") == -1.0
    assert number_on(mirror, "DISZ") == pytest.approx(-FOCAL_LENGTH_MM)  # to the focus, back


def test_a_second_curved_mirror_is_written_reversed(tmp_path):
    """After one mirror Zemax's z points against the light: the convex secondary, which as the
    light meets it curves away from it, has a negative radius, and the distance to the image
    after the second mirror is positive again."""
    state = cassegrain()
    blocks = blocks_of(exported(state, tmp_path))

    secondary = blocks[2]
    assert number_on(secondary, "CURV") == pytest.approx(-1.0 / 600.0)
    assert number_on(secondary, "CONI") == -2.5
    assert number_on(blocks[1], "DISZ") == pytest.approx(-750.0)
    assert number_on(secondary, "DISZ") == pytest.approx(900.0)


@pytest.mark.parametrize("angle_deg", [0.0, 0.5])
@pytest.mark.parametrize("conic", [-1.0, 0.0])  # paraboloid and sphere, f/5
def test_optilands_reader_traces_the_file_as_raycrafter_traces_the_bench(
    tmp_path, conic, angle_deg
):
    assert largest_difference_mm(telescope(conic), tmp_path, [angle_deg]) < 1e-9


@pytest.mark.parametrize(
    "state",
    [telescope(-1.0, fold_after_mm=800.0), cassegrain()],
    ids=["newtonian", "cassegrain"],
)
def test_optilands_reader_traces_folded_layouts_as_raycrafter_does(tmp_path, state):
    assert largest_difference_mm(state, tmp_path, [0.0, 0.5]) < 1e-9


def test_a_curved_mirror_between_a_lens_and_a_fold_is_written(tmp_path):
    """A lens in front, then the mirror (not the stop), a fold behind it: the fold's tilt and
    every distance follow the mirror."""
    state = telescope(-1.0, fold_after_mm=800.0)
    lens = OpticalModel(empty=True).make_paraxial_lens(-4000.0, z=MIRROR_Z - 60.0)
    state.elements.insert(0, lens)
    state.source_z = lens.z
    for element in state.elements:
        element.is_stop = False
    state.fields_fill_stop = False
    state.fields = [
        BeamField(diameter_mm=150.0, angle_deg=angle, wavelength_nm=550.0)
        for angle in FIELD_ANGLES_DEG
    ]
    state.image_z = MIRROR_Z + 1040.0

    assert largest_difference_mm(state, tmp_path, [0.0, 0.5]) < 1e-9


def in_water(state: OpticalState) -> OpticalState:
    """The bench in water from the source on; its mirrors keep it up to the image."""
    set_gap_medium(state, -1, "WATER")
    return state


def lens_behind_a_mirror_in_water() -> OpticalState:
    """A lens, a curved mirror and a lens, with water between the lenses."""
    model = OpticalModel(empty=True)
    first, second = model.make_lens("AC254-100-A"), model.make_lens("AC254-150-A")
    first.z, second.z = MIRROR_Z, MIRROR_Z + 120.0
    state = telescope(0.0)
    state.elements[0].z = MIRROR_Z + 50.0
    state.elements[0].is_stop = state.fields_fill_stop = False
    state.elements = [first, state.elements[0], second]
    state.fields = [BeamField(diameter_mm=10.0, wavelength_nm=550.0)]
    state.image_z = MIRROR_Z + 200.0
    set_gap_medium(state, 0, "WATER")
    return state


@pytest.mark.parametrize(
    "make_state",
    [lambda: telescope(-1.0), lambda: telescope(-1.0, fold_after_mm=800.0), cassegrain],
    ids=["one mirror", "Newtonian", "Cassegrain"],
)
def test_optiland_traces_a_curved_mirror_in_water_as_raycrafter_does(tmp_path, make_state):
    """#201: the glass in front of the mirrors is water, and they send the light back into it."""
    assert largest_difference_mm(in_water(make_state()), tmp_path, [0.0, 0.5]) < 1e-9


@pytest.mark.parametrize(
    "make_state",
    [
        lambda: in_water(telescope(-1.0)),
        lambda: in_water(telescope(-1.0, fold_after_mm=800.0)),
        lambda: in_water(cassegrain()),
        lens_behind_a_mirror_in_water,
    ],
    ids=["one mirror", "Newtonian", "Cassegrain", "between two lenses"],
)
def test_a_curved_mirror_in_water_comes_back(tmp_path, make_state):
    state = make_state()
    loaded = round_trip(state, tmp_path)

    assert [type(element) for element in loaded.elements] == [type(e) for e in state.elements]
    assert loaded.source_medium == state.source_medium
    assert [e.medium_after for e in loaded.elements] == [e.medium_after for e in state.elements]
    for before, after in zip(state.elements, loaded.elements):
        assert after.label == before.label
        assert after.z - loaded.elements[0].z == pytest.approx(before.z - state.elements[0].z)
        if isinstance(before, PlacedMirror):
            assert (after.radius_mm, after.conic) == (before.radius_mm, before.conic)

    ours, theirs = unfolded_optic(state), unfolded_optic(loaded)
    for pupil_x, pupil_y in [(0.0, 0.0), (0.0, 1.0), (-0.6, 0.5)]:
        for optic in (ours, theirs):
            optic.trace_generic(0.0, 0.0, pupil_x, pupil_y, 0.55)
        assert theirs.surfaces.y[-1][0] == pytest.approx(ours.surfaces.y[-1][0], abs=1e-6)
        assert theirs.surfaces.x[-1][0] == pytest.approx(ours.surfaces.x[-1][0], abs=1e-6)


def test_a_curved_mirror_between_two_media_is_refused(tmp_path):
    state = telescope(-1.0)
    state.elements[0].medium_after = "WATER"
    with pytest.raises(ValueError, match='Mirror 1 "Primary" stands between two media'):
        save_zmx(state, str(tmp_path / "mirror.zmx"))
    assert not (tmp_path / "mirror.zmx").exists()


# ------------------------------------------------------------------------------- import


def round_trip(state: OpticalState, tmp_path: Path) -> OpticalState:
    return load_zmx(str(exported(state, tmp_path)), CATALOG).state


@pytest.mark.parametrize("conic", [-1.0, 0.0, -2.5])
def test_a_curved_mirror_comes_back(tmp_path, conic):
    state = telescope(conic)
    loaded = round_trip(state, tmp_path)

    (mirror,) = loaded.elements
    assert isinstance(mirror, PlacedMirror)
    assert mirror.radius_mm == pytest.approx(RADIUS_MM, rel=1e-12)
    assert mirror.conic == conic
    assert (mirror.incidence_deg, mirror.diameter_mm, mirror.label) == (0.0, DIAMETER_MM, "Primary")
    assert mirror.is_stop
    assert loaded.image_z - mirror.z == pytest.approx(FOCAL_LENGTH_MM, abs=1e-9)
    assert sorted({field.angle_deg for field in loaded.fields}) == list(FIELD_ANGLES_DEG)


def test_a_newtonian_comes_back(tmp_path):
    state = telescope(-1.0, fold_after_mm=800.0)
    loaded = round_trip(state, tmp_path)

    primary, flat = loaded.elements
    assert isinstance(primary, PlacedMirror) and isinstance(flat, PlacedMirror)
    assert (primary.radius_mm, primary.conic, primary.is_stop) == (
        pytest.approx(RADIUS_MM),
        -1.0,
        True,
    )
    assert flat.radius_mm is None
    assert flat.z - primary.z == pytest.approx(800.0, abs=1e-9)
    assert (flat.incidence_deg, flat.turn_deg) == (45.0, 90.0)
    assert loaded.image_z - primary.z == pytest.approx(FOCAL_LENGTH_MM, abs=1e-9)
    # In space, the image is where the folded bench has it.
    np.testing.assert_allclose(
        fold_path.to_space(fold_path.legs(loaded), 0.0, 0.0, loaded.image_z),
        np.array(fold_path.to_space(fold_path.legs(state), 0.0, 0.0, state.image_z))
        - np.array([0.0, 0.0, state.elements[0].z - primary.z]),
        atol=1e-9,
    )


def test_a_cassegrain_comes_back(tmp_path):
    loaded = round_trip(cassegrain(), tmp_path)

    primary, secondary = loaded.elements
    assert (primary.radius_mm, secondary.radius_mm) == (
        pytest.approx(RADIUS_MM),
        pytest.approx(-600.0),
    )
    assert (primary.conic, secondary.conic) == (-1.0, -2.5)
    assert secondary.z - primary.z == pytest.approx(750.0, abs=1e-9)
    assert loaded.image_z - secondary.z == pytest.approx(900.0, abs=1e-9)


# ------------------------------------------------------- files written by hand, and refusals

HEADER = """VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
ENPD 100
GCAT SCHOTT
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.55 1
PWAV 1
"""
MIRROR_GLASS = "GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0"


def zmx_text(blocks: list[str]) -> str:
    """A file from surface blocks (the text after "SURF n"), numbered from 0."""
    surfaces = "".join(f"SURF {number}\n{block}\n" for number, block in enumerate(blocks))
    return HEADER + surfaces


def surface(disz, curv=0.0, *extra: str, kind="STANDARD") -> str:
    lines = [f"  TYPE {kind}", f"  CURV {curv!r}", *[f"  {line}" for line in extra]]
    return "\n".join([*lines, f"  DISZ {disz}"])


def load_text(tmp_path: Path, text: str):
    path = tmp_path / "design.zmx"
    path.write_text(text, encoding="utf-8")
    return load_zmx(str(path), CATALOG)


def test_a_mirror_with_only_a_semi_diameter_is_sized_to_the_rays(tmp_path):
    text = zmx_text(
        [
            surface("INFINITY"),
            surface(-500, -0.001, MIRROR_GLASS, "STOP", 'DIAM 30 0 0 0 1 ""'),
            surface(0),
        ]
    )
    loaded = load_text(tmp_path, text)

    (mirror,) = loaded.state.elements
    assert mirror.radius_mm == pytest.approx(1000.0)
    assert mirror.diameter_mm == pytest.approx(105.0, abs=0.11)  # the 100 mm beam, 5 % room
    assert any("curved mirror at surface 1 has no aperture" in note for note in loaded.notes)


@pytest.mark.parametrize(("fixed", "diameter_mm"), [(1, 10.0), (0, 105.0)])
def test_a_mirrors_fixed_semi_diameter_clips_as_in_zemax(tmp_path, fixed, diameter_mm):
    """#272: Zemax holds a floating aperture at a mirror's fixed DIAM (DIAM x 1) and stops the
    same rays as with a CLAP (evaluation ``mirror_fixed_diam_no_aperture``). An automatic DIAM
    (DIAM x 0) blocks nothing, so the mirror is sized to the rays."""
    text = zmx_text(
        [
            surface("INFINITY"),
            surface(10, 0.0, "STOP"),
            surface(-500, -0.001, MIRROR_GLASS, f'DIAM 5 {fixed} 0 0 1 ""'),
            surface(0),
        ]
    )
    loaded = load_text(tmp_path, text)

    mirror = next(element for element in loaded.state.elements if isinstance(element, PlacedMirror))
    assert mirror.diameter_mm == pytest.approx(diameter_mm, abs=0.11)
    blocked = any("curved mirror at surface 2 has no aperture" in note for note in loaded.notes)
    assert blocked == (not fixed)


@pytest.mark.parametrize(
    ("blocks", "reason"),
    [
        (
            [surface(-500, -0.001, MIRROR_GLASS, kind="EVENASPH")],
            "mirror at surface 1 is of type EVENASPH",
        ),
        (  # a flat one at normal incidence is allowed (#421), but not tilted
            [surface(-500, 0.0, MIRROR_GLASS, "SCBD 1 0 0 0 0 5 0 0")],
            "flat mirror at surface 1 is tilted or decentred",
        ),
        (
            [surface(-500, -0.001, MIRROR_GLASS, "SCBD 1 0 0 0 0 5 0 0")],
            "curved mirror at surface 1 is tilted or decentred",
        ),
        (
            [surface(500, -0.001, MIRROR_GLASS)],
            "Surface 1 has a thickness of 500 mm after 1 mirror",
        ),
        (
            [surface(10, 0.0, "GLAS N-BK7"), surface(-500, -0.001, MIRROR_GLASS)],
            "mirror at surface 2 is inside glass",
        ),
    ],
)
def test_what_cannot_be_a_curved_mirror_is_refused(tmp_path, blocks, reason):
    text = zmx_text([surface("INFINITY"), *blocks, surface(0)])
    with pytest.raises(ZmxImportError, match=reason):
        load_text(tmp_path, text)


def test_a_tilted_curved_mirror_is_refused(tmp_path):
    def coordinate_break(disz=0) -> str:
        values = "\n".join(f"  PARM {n} {v}" for n, v in enumerate([0, 0, 10, 0, 0, 0], 1))
        return f"  TYPE COORDBRK\n{values}\n  DISZ {disz}"

    text = zmx_text(
        [
            surface("INFINITY"),
            surface(20, 0.0, "STOP"),
            coordinate_break(),
            surface(0, -0.001, MIRROR_GLASS),
            coordinate_break(-500),
            surface(0),
        ]
    )
    with pytest.raises(ZmxImportError, match="surface 3 is curved and tilted"):
        load_text(tmp_path, text)
