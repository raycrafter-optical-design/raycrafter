"""Media and windows in Zemax files, both ways (#189, #181).

The physics checks: the image of the excitation-chamber file (a model glass from a flat face
to the image) is where Zemax puts it, and a hand calculation of the paraxial image distance
inside the glass agrees; the analyses that need a focus behind the last element then work, and
agree with the numbers in Zemax's own analysis of that file.
"""

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core import OpticalModel, focusing, mtf
from raycrafter.core.examples import basic_microscope
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.materials import (
    AIR,
    CARGILLE_FF,
    CARGILLE_LDF,
    DIAMOND,
    GLYCEROL,
    ISO_OIL,
    WATER,
)
from raycrafter.core.media import medium_index, set_gap_medium
from raycrafter.core.model_glass import fit_model_glass, model_glass_index
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.prescription import model_glass_name
from raycrafter.core.ray_launch import launch_fields_reporting, trace_rays
from raycrafter.core.state import BeamField, OpticalState, PlacedAperture, PlacedMirror
from raycrafter.core.windows import make_window
from raycrafter.core.zmx_errors import ZmxImportError, read_zmx_text
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import _read_optic, load_zmx
from raycrafter.core.zmx_import_surfaces import MediumFace
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.core.zmx_media import (
    C_LINE_NM,
    D_LINE_NM,
    F_LINE_NM,
    FIT_WEIGHT,
    aperture_for_face,
    d_line_numbers,
    medium_for_glass,
    model_glass_for,
)
from raycrafter.lenscatalog.catalog import UNCOATED
from tests.act508 import act508_model

CHAMBER_FILE = Path(__file__).parent.parent / "data" / "zemax" / "excitation_chamber.zmx"
CHAMBER_GLASS = model_glass_name(1.56, 64.167336, partial_offset=-9e-4)  # the block's model glass

HEADER = """VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
ENPD 4
GCAT SCHOTT MISC INFRARED
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.55 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ INFINITY
"""
IMAGE = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n"
LENS_FRONT = "  STOP\n  TYPE STANDARD\n  CURV 0.02\n  DISZ 5\n  GLAS N-BK7 0 0 1.5 64 0 0 0 0 0 0\n  FLAP 0 12.7 0\n"
LENS_BACK_AIR = "  TYPE STANDARD\n  CURV -0.02\n  DISZ 20\n  FLAP 0 12.7 0\n"
LENS_BACK_WATER = LENS_BACK_AIR.replace("DISZ 20\n", "DISZ 20\n  GLAS WATER 0 0 1.33 55\n")
WINDOW_FRONT = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 3\n  GLAS SILICA 0 0 1.46 67\n  FLAP 0 12.7 0\n"
WINDOW_BACK = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 40\n  FLAP 0 12.7 0\n"
MODEL_BLOCK_FRONT = (
    "  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 30\n  GLAS ___BLANK 1 0 1.56 64.17 0 0 0 0 0 0\n"
)


def write_zmx(tmp_path: Path, *surfaces: str) -> str:
    """A file of the surfaces given (the text after each "SURF n"), numbered from 1, then the
    image."""
    blocks = [*surfaces, IMAGE]
    text = HEADER + "".join(f"SURF {number}\n{block}" for number, block in enumerate(blocks, 1))
    path = tmp_path / "media.zmx"
    path.write_text(text, encoding="utf-8")
    return str(path)


def load(path: str):
    return load_zmx(path, OpticalModel().catalog)


# ----------------------------------------------------------- the excitation chamber (#181)


@pytest.fixture(scope="module")
def chamber():
    """The model with the evaluation's light-sheet chamber file imported."""
    model = OpticalModel()
    loaded = load_zmx(str(CHAMBER_FILE), model.catalog)
    model.state = loaded.state
    return model, loaded


def test_the_chambers_block_is_a_medium_held_by_an_aperture_at_its_wall(chamber):
    model, loaded = chamber
    state = model.state
    lens, wall = state.elements
    assert wall.diameter_mm == pytest.approx(60.0)  # the file's own aperture (FLAP 30)
    assert wall.z - lens.z == pytest.approx(30.85390356155)
    assert wall.medium_after == CHAMBER_GLASS == state.image_medium()
    assert state.image_z - wall.z == pytest.approx(30.0)
    assert lens.medium_after == "air" and state.source_medium == "air"
    assert not any("flat back face" in note for note in loaded.notes)
    assert any("Surface 3 is a flat face with" in note for note in loaded.notes)


def test_the_focus_in_the_block_is_found_so_the_analyses_that_need_one_work(chamber):
    model, _ = chamber
    state = model.state
    spot = model.trace_fast().spots[0]
    # Zemax's best focus is on the file's image plane, to 0.00002 mm.
    assert focusing.real_focus_z(state, spot) == pytest.approx(state.image_z, abs=2e-3)
    assert model.autofocus() == pytest.approx(state.image_z, abs=2e-3)
    for index in range(len(state.fields)):
        assert mtf.compute_mtf(state, index).unavailable_reason == ""
        assert model.compute_polychromatic_mtf(index).unavailable_reason == ""
        state.selected_field_index = index
        assert model.compute_psf().unavailable_reason == ""
    state.selected_field_index = 0
    assert model.compute_wavefront_vs_field().unavailable_reason == ""


def test_the_chambers_numbers_agree_with_zemaxs_own_analysis(chamber):
    """Zemax (OpticStudio 2024, 2026-12-02, evaluation ``paraxial_excitation_chamber``): RMS
    wavefront 0.1462 waves (wavefront map), Huygens PSF Strehl 0.448 and FFT MTF 0.3837 at
    100 and 0.14575 at 150 cycles/mm, on the file's image plane (not at the best focus).
    The small differences come from the model glass: Zemax's dispersion formula differs from
    RayCrafter's estimate."""
    model, _ = chamber
    model.state.selected_field_index = 0
    psf = model.compute_psf()
    assert psf.rms_wavefront_waves == pytest.approx(0.1462, abs=0.001)
    assert psf.strehl == pytest.approx(0.448, abs=0.01)
    result = mtf.compute_mtf(model.state, 0)
    for frequency, zemax in ((50, 0.7310), (100, 0.3837), (150, 0.14575), (200, 0.0645)):
        assert np.interp(frequency, result.frequency, result.tangential) == pytest.approx(
            zemax, abs=0.005
        )


def test_the_paraxial_image_inside_the_block_is_where_the_hand_calculation_puts_it():
    # An ideal lens focuses a narrow beam f = 50 mm behind it in air. The block's face is 30.854
    # mm behind the lens, so the rest of that distance, 19.146 mm, is n times longer inside.
    model = OpticalModel()
    state = load(str(CHAMBER_FILE)).state
    lens, wall = state.elements
    beam = state.fields[0]
    state.fields = [BeamField(diameter_mm=0.1, wavelength_nm=beam.wavelength_nm)]
    model.state = state
    n = medium_index(wall.medium_after, beam.wavelength_nm)
    expected_z = wall.z + n * (lens.z + 50.0 - wall.z)

    spot = model.trace_fast().spots[0]
    assert focusing.real_focus_z(state, spot) == pytest.approx(expected_z, abs=0.005)


# ---------------------------------------------------------- media between elements and windows


def test_a_glass_behind_a_lens_that_is_water_becomes_the_lens_medium_and_a_window_follows(tmp_path):
    loaded = load(write_zmx(tmp_path, LENS_FRONT, LENS_BACK_WATER, WINDOW_FRONT, WINDOW_BACK))
    lens, window = loaded.state.elements

    assert lens.medium_after == WATER and window.medium_after == "air"
    assert [surface.material_after for surface in lens.surfaces] == ["N-BK7", "air"]
    assert window.window is not None
    assert (window.window.material, window.window.thickness_mm) == ("SILICA", 3.0)
    assert window.window.coating == UNCOATED
    assert window.semi_aperture == pytest.approx(12.7)
    assert window.z - lens.back_z == pytest.approx(20.0)  # the water gap is the file's
    assert loaded.state.image_medium() == "air"
    assert any("the glass after surface 2 is water" in note for note in loaded.notes)


def test_rays_through_a_water_gap_agree_with_optilands_trace_of_the_file(tmp_path):
    # Optiland reads "WATER" as its own water, so compare with RayCrafter's with a model glass.
    # Optiland's model glass formula is not Zemax's, which RayCrafter uses, and its database
    # lacks Zemax's SILICA: the file's trace is made with RayCrafter's glasses in place of
    # Optiland's (``_read_optic``).
    back = LENS_BACK_AIR.replace("DISZ 20\n", "DISZ 20\n  GLAS ___BLANK 1 0 1.4 60 0 0 0 0 0 0\n")
    back = "  COMM RayCrafter medium\n" + back  # a model glass is a medium where the file says so
    path = write_zmx(tmp_path, LENS_FRONT, back, WINDOW_FRONT, WINDOW_BACK)
    state = load(path).state
    model = OpticalModel()
    model.state = state
    assert state.elements[0].medium_after == model_glass_name(1.4, 60.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = _read_optic(read_zmx_text(path))
    optic.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55)  # the top of the pupil
    expected_mm = float(np.asarray(optic.surfaces.y)[-1][0])
    assert np.max(model.trace_fast().spots[0].y) == pytest.approx(expected_mm, abs=1e-9)


def test_a_wall_into_a_medium_before_a_window_is_an_aperture_that_holds_it(tmp_path):
    wall = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  GLAS WATER 0 0 1.33 55\n  DIAM 15 1 0 0 1\n"
    loaded = load(write_zmx(tmp_path, LENS_FRONT, LENS_BACK_AIR, wall, WINDOW_FRONT, WINDOW_BACK))
    lens, aperture, window = loaded.state.elements

    assert isinstance(aperture, PlacedAperture) and aperture.medium_after == WATER
    assert aperture.z - lens.back_z == pytest.approx(20.0)
    assert window.z - aperture.z == pytest.approx(10.0)
    # The file sets no aperture there: the drawn semi-diameter (15 mm, rounded up) is the size,
    # as the rays (6 mm) are narrower.
    assert aperture.diameter_mm == pytest.approx(30.02)
    assert loaded.state.medium_behind(1) == WATER and loaded.state.medium_behind(0) == "air"


def test_a_rectangular_wall_into_a_medium_is_a_rectangular_aperture_there_and_back(tmp_path):
    """#23: a tank's rectangular face; it was the circle inside it. Saved and loaded again it is
    the same rectangle, still holding the medium."""
    wall = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  GLAS WATER 0 0 1.33 55\n  SQAP 10 4 0\n"
    loaded = load(write_zmx(tmp_path, LENS_FRONT, LENS_BACK_AIR, wall, WINDOW_FRONT, WINDOW_BACK))
    _lens, aperture, _window = loaded.state.elements
    assert isinstance(aperture, PlacedAperture) and aperture.medium_after == WATER
    assert aperture.rectangle_mm == pytest.approx((20.0, 8.0)) and aperture.diameter_mm is None
    assert any(
        "imported as a 20 x 8 mm rectangular aperture (the file's aperture there) that holds"
        in note
        for note in loaded.notes
    )

    path = tmp_path / "again.zmx"
    save_zmx(loaded.state, str(path))
    again = load(str(path)).state.elements[1]
    assert isinstance(again, PlacedAperture) and again.medium_after == WATER
    assert again.rectangle_mm == pytest.approx((20.0, 8.0))


def test_the_stop_on_a_wall_is_the_aperture_that_holds_the_medium(tmp_path):
    wall = (
        "  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n  GLAS WATER 0 0 1.33 55\n  CLAP 0 5 0\n"
    )
    lens_front = LENS_FRONT.replace("  STOP\n", "")
    loaded = load(write_zmx(tmp_path, lens_front, LENS_BACK_AIR, wall, WINDOW_FRONT, WINDOW_BACK))
    apertures = [e for e in loaded.state.elements if isinstance(e, PlacedAperture)]

    assert len(apertures) == 1  # one aperture, not a stop and a wall
    assert apertures[0].is_stop and apertures[0].medium_after == WATER
    assert apertures[0].diameter_mm == pytest.approx(10.0)


def test_a_wall_in_front_of_the_source_plane_is_left_out_and_the_user_is_told(tmp_path):
    wall = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 5\n  GLAS WATER 0 0 1.33 55\n"
    loaded = load(write_zmx(tmp_path, wall, LENS_FRONT, LENS_BACK_AIR))

    assert len(loaded.state.elements) == 1
    assert any(
        "Surface 1 is a flat face with water behind it but is at or in front of the source plane"
        in note
        for note in loaded.notes
    )


GLASS_BLOCK_FRONT = MODEL_BLOCK_FRONT.replace("___BLANK 1 0 1.56 64.17", "N-BK7 0 0 1.5 64")


def _marginal_height_mm(state: OpticalState) -> float:
    """How high the ray at the top of the first field's beam meets the image plane."""
    optic = build_optic(state)
    launch, _ = launch_fields_reporting(
        state, state.fields[:1], optic, np.array([0.0]), np.array([1.0])
    )
    return float(np.asarray(trace_rays(optic, launch[0]).y)[0])


def _file_marginal_height_mm(path: str) -> float:
    """The same in the file's own system, as Optiland traces it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = _read_optic(read_zmx_text(path))
    optic.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55)
    return float(np.asarray(optic.surfaces.y)[-1][0])


def _check_focus_in_glass(state: OpticalState) -> None:
    """The analyses that need a focus behind the last element work."""
    model = OpticalModel()
    model.state = state
    focus_z = model.autofocus()
    assert focus_z > state.last_back_z()
    assert mtf.compute_mtf(state, 0).unavailable_reason == ""
    assert model.compute_psf().unavailable_reason == ""
    assert model.compute_wavefront_vs_field().unavailable_reason == ""


@pytest.mark.parametrize("glass", ["___BLANK 1 0 1.56 64.17", "N-BK7 0 0 1.5 64"])
@pytest.mark.parametrize("curvature", [0.02, 0.05])
def test_glass_with_a_curved_front_up_to_the_image_is_a_medium_behind_a_thin_lens(
    glass, curvature, tmp_path
):
    """#200: the curve is held by a lens of the glass, and the rest of the way is a medium."""
    front = GLASS_BLOCK_FRONT.replace("N-BK7 0 0 1.5 64", glass)
    front = front.replace("CURV 0.0", f"CURV {curvature}").replace("DISZ 30", "DISZ 70")
    path = write_zmx(tmp_path, front + "  DIAM 5 0 0 0 1\n")
    loaded = load(path)
    state = loaded.state
    (lens,) = state.elements

    assert lens.medium_after == state.image_medium() == lens.surfaces[0].material_after != AIR
    assert lens.surfaces[1].is_flat
    assert 1.0 < lens.back_z - lens.z < 3.0  # the sag at the rim, and a millimetre
    assert state.image_z - lens.z == pytest.approx(70.0)
    assert any("Surface 1 is curved" in note for note in loaded.notes)
    assert _marginal_height_mm(state) == pytest.approx(_file_marginal_height_mm(path), abs=1e-6)

    _check_focus_in_glass(state)
    # One surface of radius R into index n focuses n R / (n - 1) behind its vertex; spherical
    # aberration brings the best focus of this slow beam a little nearer.
    index = medium_index(lens.medium_after, 550.0)
    paraxial_mm = index / (index - 1.0) / curvature
    assert state.image_z - lens.z == pytest.approx(paraxial_mm, rel=5e-3)


def test_a_catalogue_glass_block_up_to_the_image_is_a_medium(tmp_path):
    """#200: no flat back face at the image, so the analyses that need a focus work."""
    path = write_zmx(tmp_path, LENS_FRONT, LENS_BACK_AIR, GLASS_BLOCK_FRONT.replace("  STOP\n", ""))
    loaded = load(path)
    state = loaded.state

    assert state.image_medium() == "N-BK7"
    assert isinstance(state.elements[-1], PlacedAperture)  # the block's flat face
    assert any("a flat face with N-BK7 behind it" in note for note in loaded.notes)
    assert _marginal_height_mm(state) == pytest.approx(_file_marginal_height_mm(path), abs=1e-9)
    _check_focus_in_glass(state)


def test_a_catalogue_glass_behind_a_lens_layer_up_to_the_image_is_a_medium(tmp_path):
    """The last cemented face is the lens's back, and the glass behind it the image's medium."""
    back = LENS_BACK_AIR.replace("DISZ 20\n", "DISZ 60\n  GLAS N-SF6 0 0 1.5 40\n")
    path = write_zmx(tmp_path, LENS_FRONT, back)
    state = load(path).state
    (lens,) = state.elements

    assert [surface.material_after for surface in lens.surfaces] == ["N-BK7", AIR]
    assert lens.medium_after == state.image_medium() == "N-SF6"
    assert _marginal_height_mm(state) == pytest.approx(_file_marginal_height_mm(path), abs=1e-9)


def test_a_catalogue_glass_between_two_faces_in_air_is_still_a_lens(tmp_path):
    state = load(write_zmx(tmp_path, LENS_FRONT, LENS_BACK_AIR)).state
    assert [element.medium_after for element in state.elements] == [AIR]


@pytest.mark.parametrize("medium", ["N-BK7", "LASFN8", "SILICA", DIAMOND])
def test_a_glass_in_the_gaps_survives_save_and_load(medium, tmp_path):
    """#200: written by its name, with its catalogue listed (LASFN8 is one of Schott's old
    glasses, SILICA is in MISC), or as a model glass that names it (diamond)."""
    state = bench_with_media(medium, "B270")
    path = tmp_path / "glass.zmx"
    save_zmx(state, str(path))
    text = path.read_text()
    if medium != DIAMOND:
        assert f"  GLAS {medium} " in text and "___BLANK" not in text
        assert "GCAT SCHOTT" in text

    loaded = load(str(path)).state
    assert [element.medium_after for element in loaded.elements] == [medium, medium]
    assert _marginal_height_mm(loaded) == pytest.approx(_marginal_height_mm(state), abs=1e-6)


# ------------------------------------------------------------------------------ plates


def test_a_flat_plate_of_a_window_material_is_a_window(tmp_path):
    plate = "  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 3\n  GLAS N-BK7 0 0 1.5 64 0 0 0 0 0 0\n  FLAP 0 10 0\n"
    back = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 50\n  FLAP 0 10 0\n"
    loaded = load(write_zmx(tmp_path, plate, back))
    (window,) = loaded.state.elements

    assert window.window is not None and window.window.material == "N-BK7"
    assert window.semi_aperture == pytest.approx(10.0)
    assert not any("Imported lens" in note for note in loaded.notes)


def test_a_plate_whose_faces_have_different_apertures_stays_an_imported_lens(tmp_path):
    plate = "  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 3\n  GLAS N-BK7 0 0 1.5 64 0 0 0 0 0 0\n  FLAP 0 10 0\n"
    back = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 50\n  FLAP 0 8 0\n"
    loaded = load(write_zmx(tmp_path, plate, back))
    (lens,) = loaded.state.elements

    assert lens.window is None and lens.part_number == "Imported lens 1"


RECTANGULAR_PLATE = (
    "  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 3\n"
    "  GLAS {glass} 0 0 1.5 64 0 0 0 0 0 0\n  SQAP 18 12.5 0\n"
)
PLATE_BACK = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 50\n  {aperture}\n"


def test_a_rectangular_plate_of_a_window_material_is_a_rectangular_window(tmp_path):
    """#23: it was an imported lens, as a window could only be round."""
    front = RECTANGULAR_PLATE.format(glass="N-BK7")
    loaded = load(write_zmx(tmp_path, front, PLATE_BACK.format(aperture="SQAP 18 12.5 0")))
    (window,) = loaded.state.elements
    assert window.window is not None and window.window.material == "N-BK7"
    assert window.window.thickness_mm == pytest.approx(3.0)
    assert window.rectangle_mm == pytest.approx((36.0, 25.0))
    assert not any("Imported lens" in note for note in loaded.notes)


@pytest.mark.parametrize(
    ("glass", "back_aperture"),
    [
        ("N-SF1", "SQAP 18 12.5 0"),  # not a window's glass (the SMOD4.5 cube's)
        ("N-BK7", "SQAP 18 10 0"),
        ("N-BK7", "CLAP 0 12.5 0"),
        ("N-BK7", "SQAP 18 12.5 0\n  OBDC 0 2"),
        ("N-BK7", "COMM no aperture"),
    ],
)
def test_a_rectangular_plate_a_window_cannot_hold_stays_a_rectangular_lens(
    tmp_path, glass, back_aperture
):
    front = RECTANGULAR_PLATE.format(glass=glass)
    loaded = load(write_zmx(tmp_path, front, PLATE_BACK.format(aperture=back_aperture)))
    (lens,) = loaded.state.elements
    assert lens.window is None and lens.part_number == "Imported lens 1"
    assert lens.rectangle_mm is not None


@pytest.mark.parametrize("tilt_y_deg", [0.0, 45.0])
def test_a_rectangular_window_survives_save_and_load_with_its_tilt(tmp_path, tilt_y_deg):
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    window_z = model.state.elements[0].back_z + 40.0
    window = make_window(thickness_mm=3.0, width_mm=36.0, height_mm=25.0, z=window_z)
    model.state.elements.append(window)
    model.set_image_z(model.state.elements[-1].back_z + 60.0)
    if tilt_y_deg:
        model.set_plate_tilt(1, 0.0, tilt_y_deg)
    path = tmp_path / "window.zmx"
    save_zmx(model.state, str(path))
    lens, window = load(str(path)).state.elements
    assert window.window is not None and window.window.material == "N-BK7"
    assert window.rectangle_mm == pytest.approx((36.0, 25.0))
    assert window.tilt_y_deg == pytest.approx(tilt_y_deg) and window.tilt_x_deg == 0.0
    before = model.state.elements
    assert window.z - lens.z == pytest.approx(before[1].z - before[0].z)


# --------------------------------------------------------------------- what is a medium


def test_which_glasses_are_media():
    assert medium_for_glass("air") == "air"
    assert medium_for_glass("WATER") == medium_for_glass("water") == WATER
    assert medium_for_glass("N-BK7") == medium_for_glass("n-bk7") == "N-BK7"  # (#200)
    assert medium_for_glass("NO-SUCH-GLASS") is None
    custom = model_glass_name(1.45, 50.0)
    assert medium_for_glass(custom) == custom


@pytest.mark.parametrize("medium", [WATER, GLYCEROL, CARGILLE_LDF, CARGILLE_FF])
def test_a_model_glass_with_a_built_in_media_numbers_is_that_medium(medium):
    index, abbe = d_line_numbers(medium)
    assert medium_for_glass(model_glass_name(index, abbe)) == medium


def test_a_medium_face_is_as_wide_as_its_aperture_or_else_the_rays_need():
    face = MediumFace(3, 3, "", WATER, semi_diameter_mm=15.0)

    def diameter_mm(face: MediumFace, ray_reach_mm: float | None) -> float | None:
        return aperture_for_face(face, 40.0, ray_reach_mm)[0].diameter_mm

    assert diameter_mm(MediumFace(3, 3, "", WATER), None) == 2 * 12.7
    assert diameter_mm(face, None) == 2 * 15.01  # rounded up
    assert diameter_mm(face, 20.001) == 2 * 20.01  # up, so that no ray is blocked
    # ``ClearAperture`` radius, when the file has one
    from raycrafter.core.zmx_import_surfaces import ClearAperture

    sized = MediumFace(3, 3, "", WATER, aperture=ClearAperture(7.5), semi_diameter_mm=15.0)
    assert diameter_mm(sized, 20.0) == 15.0
    # A rectangle stays one (#23); one that is decentred goes on the axis, and says so (#416).
    rectangle = ClearAperture(3.0, (3.0, 5.0), is_off_centre=True)
    aperture, source = aperture_for_face(
        MediumFace(3, 3, "", WATER, aperture=rectangle), 40.0, None
    )
    assert aperture.rectangle_mm == (6.0, 10.0) and aperture.diameter_mm is None
    assert (aperture.z, aperture.medium_after) == (40.0, WATER)
    assert source == (
        "the file's aperture there, centred on the axis, as RayCrafter's apertures are"
    )


# --------------------------------------------------------------------------------- export


def written_lines(state: OpticalState, tmp_path: Path) -> list[str]:
    path = tmp_path / "out.zmx"
    save_zmx(state, str(path))
    return path.read_text(encoding="utf-8").splitlines()


def glass_lines(lines: list[str]) -> list[list[str]]:
    return [line.split() for line in lines if line.startswith("  GLAS ")]


def bench_with_media(medium: str, window_material: str = "N-BK7") -> OpticalState:
    """An ideal lens, then a window, with ``medium`` behind both."""
    model = OpticalModel()
    lens = model.make_paraxial_lens(100.0, z=10.0)
    window = make_window(25.4, 2.0, window_material, z=60.0)
    lens.medium_after = window.medium_after = medium
    return OpticalState(
        elements=[lens, window],
        fields=[BeamField(diameter_mm=4.0)],
        image_z=200.0,
    )


def zemax_index(words: list[str], wavelength_um: float) -> float:
    """The index Zemax finds for a written ``GLAS ___BLANK 1 0 nd Vd dPgF`` line."""
    return float(model_glass_index(*(float(word) for word in words[4:7]), wavelength_um))


def bench_with_wavelengths(medium: str, wavelengths_nm: list[float], material="N-BK7"):
    state = bench_with_media(medium, material)
    state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=nm) for nm in wavelengths_nm]
    return state


@pytest.mark.parametrize("medium", [WATER, GLYCEROL, CARGILLE_LDF, CARGILLE_FF])
@pytest.mark.parametrize("wavelengths_nm", [[550.0], [486.1, 550.0, 587.6], [550.0, 920.0]])
def test_zemaxs_index_of_a_written_medium_is_ours_at_the_design_wavelengths(
    medium, wavelengths_nm, tmp_path
):
    """#241: the model glass is fitted, so Zemax's index agrees where the design works."""
    state = bench_with_wavelengths(medium, wavelengths_nm)
    media = [w for w in glass_lines(written_lines(state, tmp_path)) if w[1] == "___BLANK"]
    assert len(media) == 2
    for words in media:
        for nm in wavelengths_nm:
            assert zemax_index(words, nm / 1000.0) == pytest.approx(
                medium_index(medium, nm), abs=1e-6
            )
        for nm in (F_LINE_NM, D_LINE_NM, C_LINE_NM):  # and across F to C
            assert zemax_index(words, nm / 1000.0) == pytest.approx(
                medium_index(medium, nm), abs=5e-4
            )


@pytest.mark.parametrize("material", [DIAMOND, "BOROFLOAT33"])
def test_zemaxs_index_of_a_written_window_material_is_ours_in_the_infrared_too(material, tmp_path):
    state = bench_with_wavelengths("air", [550.0, 920.0], material)
    words = glass_lines(written_lines(state, tmp_path))[0]
    assert words[1] == "___BLANK"
    for nm in (550.0, 920.0):
        assert zemax_index(words, nm / 1000.0) == pytest.approx(
            medium_index(material, nm), abs=1e-6
        )


@pytest.mark.parametrize("wavelengths_nm", [[550.0], [550.0, 920.0], [450.0, 550.0, 650.0, 920.0]])
def test_what_is_written_for_water_and_diamond_comes_back_as_them(wavelengths_nm, tmp_path):
    state = bench_with_wavelengths(WATER, wavelengths_nm, DIAMOND)
    path = tmp_path / "back.zmx"
    save_zmx(state, str(path))
    loaded = load(str(path)).state
    window = next(e for e in loaded.elements if getattr(e, "window", None) is not None)
    assert window.window.material == DIAMOND
    assert window.medium_after == WATER


def test_a_far_infrared_design_falls_back_to_the_d_line_numbers_if_the_fit_is_no_glass(tmp_path):
    with pytest.warns(UserWarning, match="misses its index"):
        numbers = model_glass_for(DIAMOND, [8.0, 10.0, 12.0])
    assert numbers[0] > 1.0 and numbers[1] > 0.0


def first_fit(material, wavelengths_um):
    """What ``model_glass_for`` gave before #569: the weighted fit, as floats."""
    numbers = fit_model_glass(
        lambda wavelength: glass(material).n(wavelength),
        wavelengths_um,
        (F_LINE_NM / 1000.0, C_LINE_NM / 1000.0),
        FIT_WEIGHT,
    )
    return tuple(float(x) for x in numbers)


def miss_at(material, numbers, wavelengths_um):
    return [
        float(model_glass_index(*numbers, um)) - float(np.ravel(glass(material).n(um))[0])
        for um in wavelengths_um
    ]


COUSA_UM = [0.91, 0.92, 0.93]  # evaluation's Cousa and Cousa_wide_field: water behind a coverslip


def test_cousas_water_is_within_the_promised_1e6_at_each_of_its_wavelengths():
    """#569: the first fit missed by -6.90e-6, -8.1e-7 and +7.19e-6 (evaluation #272)."""
    numbers = model_glass_for(WATER, COUSA_UM)
    assert max(abs(x) for x in miss_at(WATER, numbers, COUSA_UM)) <= 1e-6
    assert numbers[0] > 1.0 and numbers[1] > 0.0  # a model glass, not Vd = -103


@pytest.mark.parametrize("material", [WATER, GLYCEROL, CARGILLE_LDF, DIAMOND])
@pytest.mark.parametrize("wavelengths_um", [[0.55], [0.486, 0.5876, 0.656], [0.55, 0.92]])
def test_a_fit_that_already_keeps_the_promise_is_returned_unchanged(material, wavelengths_um):
    before = first_fit(material, wavelengths_um)
    assert max(abs(x) for x in miss_at(material, before, wavelengths_um)) <= 1e-6
    assert model_glass_for(material, wavelengths_um) == before  # bit for bit


@pytest.mark.parametrize(
    "material", [WATER, GLYCEROL, CARGILLE_LDF, CARGILLE_FF, DIAMOND, "BOROFLOAT33"]
)
@pytest.mark.parametrize(
    "wavelengths_um",
    [[0.55], [0.633], COUSA_UM, [0.488, 0.532, 0.633], [0.4, 0.8, 1.03]],
)
def test_model_glass_for_keeps_its_promise_of_1e6_at_up_to_three_wavelengths(
    material, wavelengths_um
):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning: the promise is kept
        numbers = model_glass_for(material, wavelengths_um)
    assert max(abs(x) for x in miss_at(material, numbers, wavelengths_um)) <= 1e-6
    assert numbers[0] > 1.0 and numbers[1] > 0.0
    for nm in (F_LINE_NM, D_LINE_NM, C_LINE_NM):  # still the material across F to C
        um = nm / 1000.0
        assert abs(miss_at(material, numbers, [um])[0]) < 2e-3


def test_a_miss_that_no_model_glass_can_avoid_is_warned_of_and_the_first_fit_stands():
    """Borofloat's data near 0.8 um is not one an exact Zemax model glass follows."""
    wavelengths_um = [0.78, 0.8, 0.82]
    with pytest.warns(UserWarning, match="misses its index by 6.7e-06"):
        numbers = model_glass_for("BOROFLOAT33", wavelengths_um)
    assert numbers == first_fit("BOROFLOAT33", wavelengths_um)


def test_more_than_three_wavelengths_keep_the_first_fit_and_do_not_warn():
    wavelengths_um = [0.45, 0.55, 0.65, 0.92]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model_glass_for(WATER, wavelengths_um) == first_fit(WATER, wavelengths_um)


def test_a_refit_that_would_be_no_use_across_f_to_c_is_not_taken():
    """A far infrared design: an exact fit at 8 to 12 um is a glass of nd 2.9 for diamond, so the
    first fit stands, and the miss is said."""
    with pytest.warns(UserWarning, match="misses its index"):
        numbers = model_glass_for(DIAMOND, [8.0, 10.0, 12.0])
    assert numbers == first_fit(DIAMOND, [8.0, 10.0, 12.0])


def test_a_custom_medium_keeps_its_own_numbers(tmp_path):
    custom = model_glass_name(1.45, 50.0)
    glass = glass_lines(written_lines(bench_with_media(custom), tmp_path))
    words = next(words for words in glass if words[1] == "___BLANK")
    assert (float(words[4]), float(words[5])) == pytest.approx((1.45, 50.0))


def test_the_image_surface_has_no_glass_line(tmp_path):
    lines = written_lines(bench_with_media(WATER), tmp_path)
    last_block = lines[max(n for n, line in enumerate(lines) if line.startswith("SURF ")) :]
    assert not any(line.startswith("  GLAS ") for line in last_block)


def test_an_object_in_a_medium_is_the_glass_of_surface_zero(tmp_path):
    state = basic_microscope()
    set_gap_medium(state, SOURCE_GAP_INDEX, WATER)
    lines = written_lines(state, tmp_path)
    object_block = lines[lines.index("SURF 0") : lines.index("SURF 1")]
    assert any(line.startswith("  GLAS ___BLANK") for line in object_block)


@pytest.mark.parametrize(
    ("material", "model_glass"),
    [("N-BK7", False), ("SILICA", False), ("CAF2", False), (DIAMOND, True), ("BOROFLOAT33", True)],
)
def test_a_window_material_is_named_where_the_vendors_files_name_it_else_a_model_glass(
    material, model_glass, tmp_path
):
    state = bench_with_media("air", material)
    lines = written_lines(state, tmp_path)
    window_glass = glass_lines(lines)[0]

    assert (window_glass[1] == "___BLANK") == model_glass
    if not model_glass:
        assert window_glass[1] == material
        catalogues = next(line for line in lines if line.startswith("GCAT ")).split()[1:]
        assert "SCHOTT" in catalogues
        if material in ("SILICA", "CAF2"):
            assert "INFRARED" in catalogues


@pytest.mark.parametrize("material", [WATER, DIAMOND])
def test_a_medium_written_as_a_model_glass_names_no_catalogue(material, tmp_path):
    """Zemax has a WATER of its own, in MISC, which the file does not use."""
    state = bench_with_media(material, "N-BK7")
    lines = written_lines(state, tmp_path)
    assert next(line for line in lines if line.startswith("GCAT ")) == "GCAT SCHOTT"


def test_a_fold_mirror_between_two_media_is_refused_before_anything_is_written(tmp_path):
    model = OpticalModel()
    lens = model.make_paraxial_lens(100.0, z=10.0)
    mirror = PlacedMirror(z=60.0)
    mirror.medium_after = WATER
    state = OpticalState(
        elements=[lens, mirror], fields=[BeamField(diameter_mm=4.0)], image_z=200.0
    )
    path = tmp_path / "mirror.zmx"

    with pytest.raises(ValueError, match="stands between two media"):
        save_zmx(state, str(path))
    assert not path.exists()


def test_the_file_says_what_it_does_not_keep_of_media_and_windows(tmp_path):
    plain = left_out_of_zmx(bench_with_media("air"))
    assert plain == []

    left_out = left_out_of_zmx(bench_with_media(WATER))
    assert any("exact dispersion" in item for item in left_out)

    state = bench_with_media("air")
    state.elements[1] = make_window(25.4, 2.0, "N-BK7", "Thorlabs A", z=60.0)
    assert left_out_of_zmx(state) == ["the coatings of windows"]


# --------------------------------------------------------------------- the round trip


@pytest.mark.parametrize("medium", [WATER, GLYCEROL, CARGILLE_LDF, CARGILLE_FF])
def test_media_and_a_window_survive_save_and_load(medium, tmp_path):
    original = bench_with_media(medium, "SILICA")
    path = tmp_path / "round.zmx"
    save_zmx(original, str(path))

    state = load(str(path)).state
    lens, window = state.elements

    assert lens.medium_after == window.medium_after == medium == state.image_medium()
    assert window.window is not None and window.window.material == "SILICA"
    assert window.window.thickness_mm == 2.0 and window.semi_aperture == pytest.approx(12.7)
    assert window.z - lens.z == pytest.approx(50.0)


def test_a_custom_medium_and_an_oil_survive_save_and_load_with_the_same_index(tmp_path):
    for medium in (model_glass_name(1.45, 50.0), ISO_OIL):
        path = tmp_path / "round.zmx"
        save_zmx(bench_with_media(medium), str(path))

        loaded_medium = load(str(path)).state.elements[0].medium_after

        for wavelength_nm in (480.0, 546.0, 644.0):
            assert medium_index(loaded_medium, wavelength_nm) == pytest.approx(
                medium_index(medium, wavelength_nm), abs=2e-5
            )


def test_an_image_in_a_medium_after_a_lens_is_a_medium_again_and_focuses_where_it_did(tmp_path):
    # An ideal lens focusing into glycerol: the image is where the bench had it.
    model = OpticalModel()
    lens = model.make_paraxial_lens(100.0, z=10.0)
    lens.medium_after = GLYCEROL
    original = OpticalState(elements=[lens], fields=[BeamField(diameter_mm=6.0)], image_z=300.0)
    model.state = original
    focus_z = model.autofocus()
    path = tmp_path / "round.zmx"
    save_zmx(model.state, str(path))

    reloaded = OpticalModel()
    reloaded.state = load(str(path)).state

    assert reloaded.state.image_medium() == GLYCEROL
    # (an imported file puts its first surface at z = 100 mm, so compare the distances)
    reloaded_lens = reloaded.state.elements[0]
    assert reloaded.autofocus() - reloaded_lens.z == pytest.approx(focus_z - lens.z, abs=1e-3)


def test_a_microscope_in_water_keeps_its_object_medium_and_na(tmp_path):
    original = basic_microscope()
    set_gap_medium(original, SOURCE_GAP_INDEX, WATER)
    path = tmp_path / "microscope.zmx"
    save_zmx(original, str(path))

    state = load(str(path)).state

    assert state.source_medium == WATER
    assert state.fields[0].numerical_aperture == pytest.approx(
        original.fields[0].numerical_aperture, rel=1e-4
    )


def _chief_ray_image_y_mm(state: OpticalState, beam: BeamField) -> float:
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import launch_rays, trace_rays

    system = build_optic(state)
    rays = launch_rays(state, beam, system, np.zeros(1), np.zeros(1))
    trace_rays(system, rays)
    return float(system.surfaces.y[-1][0])


@pytest.mark.parametrize("medium", [WATER, GLYCEROL])
@pytest.mark.parametrize("source_gap_mm", [0.0, 40.0])
def test_collimated_beams_that_start_in_a_medium_survive_save_and_load(
    medium, source_gap_mm, tmp_path
):
    """#489: the beams' angles are angles in the source medium, as Zemax's field angles are in
    object space; read back in air, the 2 degree chief ray reached the image 2.6 mm lower."""
    original = act508_model().state
    original.source_z = original.first_surface_z() - source_gap_mm
    set_gap_medium(original, SOURCE_GAP_INDEX, medium)
    original.fields = [
        BeamField(diameter_mm=10.0, angle_deg=angle, wavelength_nm=587.6) for angle in (0, 2, 4)
    ]
    path = tmp_path / "in_medium.zmx"
    save_zmx(original, str(path))

    imported = load(str(path))
    state = imported.state

    assert state.source_medium == medium
    assert not any("put it in air" in note for note in imported.notes)
    for beam, read in zip(original.fields, state.fields):
        assert _chief_ray_image_y_mm(state, read) == pytest.approx(
            _chief_ray_image_y_mm(original, beam), abs=1e-6
        )


def test_an_object_at_infinity_in_a_catalogue_glass_gives_beams_that_start_in_it(tmp_path):
    """#200, #489: as in any other medium, the beams' angles are angles in the glass."""
    original = act508_model().state
    path = tmp_path / "plain.zmx"
    save_zmx(original, str(path))
    lines = path.read_text().split("\n")
    object_end = lines.index("SURF 1")
    lines.insert(object_end, "  GLAS N-BK7 0 0 0 0 0 0 0 0 0 0")
    path.write_text("\n".join(lines))

    imported = load(str(path))

    assert imported.state.source_medium == "N-BK7"
    assert not any("put it in air" in note for note in imported.notes)


def _object_in(tmp_path: Path, object_glass: str, *surfaces: str) -> str:
    """A file whose object, at infinity, is in ``object_glass`` (a GLAS line's words)."""
    path = write_zmx(tmp_path, *surfaces)
    text = Path(path).read_text().replace("SURF 1\n", f"  GLAS {object_glass}\nSURF 1\n", 1)
    Path(path).write_text(text)
    return path


def test_an_object_in_a_medium_that_ends_at_a_flat_face_is_not_in_it_as_far_as_the_lens(tmp_path):
    """Physics check: a point in water 80 mm behind a flat face, and a lens of no power 30 mm
    further on. Snell's law at the face gives where the marginal ray lands."""
    no_power = (
        "  STOP\n  TYPE PARAXIAL\n  CURV 0.0\n  DISZ 10\n  DIAM 12.7 1 0 0 1\n"
        "  PARM 1 1e12\n  PARM 2 1\n"
    )
    path = _object_in(
        tmp_path, "___BLANK 1 0 1.4 60 0 0 0 0 0 0",
        "  TYPE STANDARD\n  CURV 0.0\n  DISZ 30\n", no_power,
    )  # fmt: skip
    text = Path(path).read_text().replace("DISZ INFINITY", "DISZ 80").replace("FTYP 0", "FTYP 1")
    Path(path).write_text(text)

    loaded = load(path)

    state = loaded.state
    face = state.elements[0]
    assert isinstance(face, PlacedAperture) and face.medium_after == AIR
    assert any("Surface 1 is a flat face with air behind it" in note for note in loaded.notes)
    (point,) = state.fields
    index = medium_index(state.source_medium, point.wavelength_nm)
    in_water = math.asin(point.numerical_aperture / index)
    in_air = math.asin(point.numerical_aperture)
    optic = build_optic(state)
    launched, _ = launch_fields_reporting(state, [point], optic, np.array([0.0]), np.array([1.0]))
    ray = trace_rays(optic, launched[0])
    expected_mm = 80.0 * math.tan(in_water) + 40.0 * math.tan(in_air)
    assert float(np.hypot(ray.x, ray.y)[0]) == pytest.approx(expected_mm, rel=1e-6)


@pytest.mark.parametrize("behind_a_lens", [True, False])
def test_a_medium_that_ends_at_a_curved_face_with_no_lens_is_refused(tmp_path, behind_a_lens):
    """The face bends the light, and there is no element for it: it was ignored, as "curved but
    with air on both sides"."""
    way_out = "  TYPE STANDARD\n  CURV 0.03\n  DISZ 10\n"
    if behind_a_lens:
        water = LENS_BACK_WATER.replace("  TYPE", "  COMM RayCrafter medium\n  TYPE")
        path = write_zmx(tmp_path, LENS_FRONT, water, way_out)
    else:
        path = _object_in(
            tmp_path, "___BLANK 1 0 1.4 60 0 0 0 0 0 0", way_out, LENS_FRONT, LENS_BACK_AIR
        )
    with pytest.raises(ZmxImportError, match="is a curved face from .* into air with no lens"):
        load(path)


def test_beams_from_infinity_in_a_medium_that_ends_before_the_lens_start_in_air(tmp_path):
    """A flat face out of the medium in front of the first lens is left out, so the beams
    cannot start in the medium: they start in air, with a note, as before #489 (its review)."""
    wall_out = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n"
    loaded = load(
        _object_in(tmp_path, "___BLANK 1 0 1.4 60 0 0 0 0 0 0", wall_out, LENS_FRONT, LENS_BACK_AIR)
    )

    assert loaded.state.source_medium == AIR
    assert any("which ends at surface 1, in front of the first element" in n for n in loaded.notes)
    # The angles are not refracted into the air, and the note says what that means.
    assert any(
        "may be wrong off the axis" in n and "is 14.1 degrees in air" in n for n in loaded.notes
    )


@pytest.mark.parametrize("has_aperture", [True, False])
def test_beams_from_infinity_keep_a_medium_that_ends_at_an_element_behind_the_source_plane(
    tmp_path, has_aperture
):
    """#545: with the stop (the source plane) in the medium, the medium may end at a flat face
    behind it if the face becomes an element, an aperture in air; with no aperture the face would
    be left out and the medium run on to the lens, so the beams start in air, with a note."""
    stop_in_medium = (  # marked as a medium, as RayCrafter writes it (else a window of the glass)
        "  COMM RayCrafter medium\n  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n"
        "  GLAS ___BLANK 1 0 1.4 60\n"
    )
    wall_out = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 10\n" + ("  FLAP 0 12 0\n" * has_aperture)
    lens_front = LENS_FRONT.replace("  STOP\n", "")
    path = _object_in(
        tmp_path, "___BLANK 1 0 1.4 60 0 0 0 0 0 0", stop_in_medium, wall_out, lens_front,
        LENS_BACK_AIR,
    )  # fmt: skip

    loaded = load(path)

    if has_aperture:
        assert loaded.state.source_medium != AIR
        assert isinstance(loaded.state.elements[0], PlacedAperture)
        assert loaded.state.elements[0].medium_after == AIR
        assert not any("put it in air" in note for note in loaded.notes)
    else:
        assert loaded.state.source_medium == AIR
        assert any("has no element to end it" in note for note in loaded.notes)
        assert not any("the object is in" in note for note in loaded.notes)


@pytest.mark.parametrize(
    "object_glass", ["S-BSL7 0 0 1.5 64 0 0 0 0 0 0", "___BLANK 1 0 1.4 0 0 0 0 0 0 0"]
)
def test_beams_from_infinity_in_a_glass_raycrafter_cannot_read_still_load_in_air(
    object_glass, tmp_path
):
    """A glass on surface 0 that the file's catalogues lack, or a model glass with no Abbe
    number, loads in air with a note, as before #489 (its review)."""
    path = _object_in(tmp_path, object_glass, LENS_FRONT, LENS_BACK_AIR)
    text = Path(path).read_text().replace("GCAT SCHOTT MISC INFRARED", "GCAT SCHOTT")
    Path(path).write_text(text)

    loaded = load(path)

    assert loaded.state.source_medium == AIR
    assert any("put it in air" in note for note in loaded.notes)


# ------------------------------------------------- medium or layer of a lens: the marker (#189)

CUSTOM = model_glass_name(1.45, 60.0)
FLAT_MODEL_FRONT = (
    "  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 4\n  GLAS ___BLANK 1 0 1.7 30 0 0 0 0 0 0\n"
)


def comment_lines(path: str) -> list[str]:
    return [line for line in Path(path).read_text().splitlines() if line.startswith("  COMM ")]


def two_lenses_with(medium: str) -> OpticalState:
    """Two catalogue lenses with ``medium`` between them."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens("AC254-100-A", 20.0))
    model.insert_element(model.make_lens("AC254-100-A", 150.0))
    model.set_gap_medium(0, medium)
    model.state.image_z = 300.0
    return model.state


def test_the_surface_where_a_medium_starts_carries_the_marker(tmp_path):
    state = two_lenses_with(CUSTOM)
    path = str(tmp_path / "marked.zmx")
    save_zmx(state, path)

    # One marker, on the back surface of the first lens (surface 3 of its doublet).
    lines = Path(path).read_text().splitlines()
    marked = [n for n, line in enumerate(lines) if line == "  COMM RayCrafter medium"]
    assert len(marked) == 1
    assert lines[marked[0] - 1] == "SURF 3"
    assert load(path).state.elements[0].medium_after == CUSTOM


def test_a_marker_is_appended_to_a_comment_that_is_there():
    from raycrafter.core.zmx_export import mark_media
    from raycrafter.core.zmx_import_surfaces import read_surface_extras

    lines = ["VERS 1", "SURF 0", "  TYPE STANDARD", "SURF 1", "  COMM baffle", "  TYPE STANDARD"]
    marked = mark_media(lines, [0, 1])
    extras = read_surface_extras("\n".join(marked), 2)

    assert [e.marks_medium for e in extras] == [True, True]
    assert extras[1].comment == "baffle"  # the marker is not part of what the user sees


def test_a_diamond_window_in_a_custom_medium_and_the_rest_come_back_exactly(tmp_path):
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens("AC254-100-A", 20.0))
    model.insert_element(make_window(25.4, 3.0, "DIAMOND", UNCOATED, z=50.0))
    model.set_gap_medium(1, CUSTOM)
    model.state.image_z = 150.0
    path = str(tmp_path / "round.zmx")
    save_zmx(model.state, path)

    loaded = load(path)
    lens, window = loaded.state.elements
    assert lens.part_number == "AC254-100-A" and lens.medium_after == "air"
    assert window.window is not None and window.window.material == "DIAMOND"
    assert window.window.thickness_mm == 3.0
    assert window.medium_after == CUSTOM
    assert any("Custom (nd 1.45, Vd 60)" in note for note in loaded.notes)


def test_a_custom_medium_between_two_lenses_comes_back_without_a_window_or_aperture(tmp_path):
    path = str(tmp_path / "round.zmx")
    save_zmx(two_lenses_with(CUSTOM), path)

    first, second = load(path).state.elements
    assert (first.part_number, second.part_number) == ("AC254-100-A", "AC254-100-A")
    assert first.medium_after == CUSTOM and second.medium_after == "air"


def test_a_custom_medium_image_gap_and_object_come_back_exactly(tmp_path):
    model = OpticalModel()
    set_gap_medium(model.state, len(model.state.elements) - 1, CUSTOM)
    path = str(tmp_path / "image.zmx")
    save_zmx(model.state, path)
    assert load(path).state.image_medium() == CUSTOM

    microscope = basic_microscope()
    set_gap_medium(microscope, SOURCE_GAP_INDEX, CUSTOM)
    path = str(tmp_path / "object.zmx")
    save_zmx(microscope, path)
    assert load(path).state.source_medium == CUSTOM
    assert "  COMM RayCrafter medium" in comment_lines(path)


def test_a_cemented_triplet_of_model_glasses_with_no_marker_is_one_lens(tmp_path):
    def surface(curvature: float, thickness: float, glass: str) -> str:
        return f"  TYPE STANDARD\n  CURV {curvature}\n  DISZ {thickness}\n{glass}"

    names = [
        f"  GLAS ___BLANK 1 0 {n} {v} 0 0 0 0 0 0\n" for n, v in ((1.5, 60), (1.7, 30), (1.6, 40))
    ]
    loaded = load(
        write_zmx(
            tmp_path,
            "  STOP\n" + surface(0.03, 4, names[0]),
            surface(-0.02, 2, names[1]),
            surface(0.01, 3, names[2]),
            surface(-0.03, 30, ""),
        )
    )

    (lens,) = loaded.state.elements
    assert len(lens.surfaces) == 4 and lens.medium_after == "air"
    assert not any("medium" in note.lower() for note in loaded.notes)


def test_a_flat_fronted_model_glass_doublet_followed_by_air_is_one_lens(tmp_path):
    second = "  TYPE STANDARD\n  CURV -0.02\n  DISZ 3\n  GLAS ___BLANK 1 0 1.5 60 0 0 0 0 0 0\n"
    back = "  TYPE STANDARD\n  CURV 0.0\n  DISZ 40\n"
    loaded = load(write_zmx(tmp_path, FLAT_MODEL_FRONT, second, back))

    (lens,) = loaded.state.elements
    assert not isinstance(lens, PlacedAperture) and len(lens.surfaces) == 3
    assert loaded.state.image_medium() == "air"


def test_beams_in_a_medium_keep_it_on_the_stop_surface_at_the_source_plane(tmp_path):
    # With the stop moved to a new surface at the source plane, the gap behind it is still in
    # the source medium, which the file names as the glass of that surface (not of air).
    model = OpticalModel()
    lens = model.make_paraxial_lens(100.0, z=40.0)
    state = OpticalState(
        elements=[lens], fields=[BeamField(diameter_mm=4.0)], image_z=300.0, source_z=10.0
    )
    set_gap_medium(state, SOURCE_GAP_INDEX, WATER)
    path = tmp_path / "beam.zmx"
    save_zmx(state, str(path))
    lines = path.read_text().splitlines()
    stop_block = lines[lines.index("SURF 1") : lines.index("SURF 2")]

    assert any(line.startswith("  GLAS ___BLANK") for line in stop_block)


def test_a_source_medium_in_front_of_a_paraxial_lens_reads_back_after_the_stop_is_moved(tmp_path):
    # The stop moved to a new surface at the beams' pivot carried the source medium's glass but
    # not its markers, so the import took it for glass around the paraxial lens and refused it.
    path = Path(__file__).parents[1] / "data" / "before_487" / "scanner_with_phantom.raycrafter"
    model = OpticalModel(empty=True)
    model.load_project(path)
    medium = model.state.medium_at_source()
    assert medium != "air"
    zmx_path = tmp_path / "phantom.zmx"
    model.save_zmx(zmx_path)
    reopened = OpticalModel(empty=True)
    reopened.load_zmx(zmx_path)
    assert reopened.state.medium_at_source() == medium


@pytest.mark.parametrize("source_gap_mm", [1.0, 0.0])
def test_a_source_medium_in_front_of_a_thin_lens_on_the_source_plane_is_kept(
    source_gap_mm, tmp_path
):
    """#521: with the source plane right on the lens, the beams start in the gap in front of it:
    traced so (a thin lens in a medium of index n sends a beam at 2 degrees n f tan(2 deg) off
    the axis, whatever the gap) and written so."""
    lens = OpticalModel().make_paraxial_lens(100.0, z=40.0)
    state = OpticalState(
        elements=[lens],
        fields=[BeamField(diameter_mm=4.0, angle_deg=2.0)],
        image_z=140.0,
        source_z=40.0 - source_gap_mm,
    )
    set_gap_medium(state, SOURCE_GAP_INDEX, WATER)
    assert state.medium_at_source() == WATER

    optic = build_optic(state)
    centre = np.zeros(1)
    ((rays,), _) = launch_fields_reporting(state, list(state.fields), optic, centre, centre)
    trace_rays(optic, rays)
    index = medium_index(WATER, state.selected_field.wavelength_nm)
    expected_mm = index * 100.0 * math.tan(math.radians(2.0))  # 4.66; 3.49 in air
    assert float(np.ravel(rays.y)[0]) == pytest.approx(expected_mm, abs=1e-3)

    path = tmp_path / "on_the_lens.zmx"
    save_zmx(state, str(path))
    back = load(path).state
    assert back.source_medium == back.medium_at_source() == WATER
    assert back.lenses[0].medium_after == AIR
