"""A glass used at a wavelength Zemax refuses it at is written to a ZMX file as its index.

OpticStudio 24.1.3 refused the Twinkle instrument: "Wavelength 0.92000000 is not within valid range
of dispersion formula for glass E-FKH1!" (its formula is for 0.4 to 0.7 um).
"""

import math
import re

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.glass_catalogues import find_glass, material_of
from raycrafter.core.materials import WATER
from raycrafter.core.model_glass import model_glass_index
from raycrafter.core.optic_builder import glass
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import BeamField, OpticalState, PlacedLens
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_glass_range import refused_wavelengths_um, zemax_range_um
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_left_out import left_out_of_zmx

E_FKH1 = "E-FKH1"
_MODEL_GLASS = re.compile(r"GLAS ___BLANK 1 0 (\S+) (\S+) (\S+)")


def doublet(wavelengths_nm, first=E_FKH1, medium_after="air") -> OpticalState:
    """A cemented lens of ``first`` and N-BK7, with a beam of each wavelength."""
    lens = PlacedLens(
        part_number="doublet",
        surfaces=[
            LensSurface(60.0, 6.0, first),
            LensSurface(-45.0, 2.0, "N-BK7"),
            LensSurface(-200.0, 0.0, "air"),
        ],
        semi_aperture=12.0,
        z=10.0,
    )
    lens.medium_after = medium_after
    return OpticalState(
        elements=[lens],
        fields=[BeamField(diameter_mm=8.0, wavelength_nm=value) for value in wavelengths_nm],
        image_z=110.0,
    )


def told_of_glasses(state) -> list[str]:
    return [item for item in left_out_of_zmx(state) if "glass" in item]


def written(state, tmp_path) -> str:
    path = tmp_path / "design.zmx"
    save_zmx(state, str(path))
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("wavelengths_nm", [[920.0], [800.0, 920.0], [780.0, 920.0, 1040.0]])
def test_zemaxs_index_of_a_glass_beyond_its_formula_is_ours(wavelengths_nm, tmp_path):
    text = written(doublet(wavelengths_nm), tmp_path)

    assert f"GLAS {E_FKH1}" not in text
    assert f"COMM RayCrafter material {E_FKH1}" in text  # nobody takes it for another glass
    assert "GLAS N-BK7 0 0" in text  # within its own formula
    ((index_d, abbe_d, offset),) = _MODEL_GLASS.findall(text)
    wavelengths_um = np.array(wavelengths_nm) / 1000.0
    zemax = model_glass_index(float(index_d), float(abbe_d), float(offset), wavelengths_um)
    np.testing.assert_allclose(zemax, np.ravel(glass(E_FKH1).n(wavelengths_um)), atol=1.05e-6)


def test_a_glass_within_its_formula_is_written_by_name(tmp_path):
    state = doublet([400.0, 550.0, 700.0])  # the formula's limits belong to it

    text = written(state, tmp_path)

    assert f"GLAS {E_FKH1} 0 0" in text
    assert "___BLANK" not in text and "COMM" not in text
    assert told_of_glasses(state) == []
    assert compute_design_summary(state).warnings == []


def test_the_user_is_told_which_glass_is_written_as_an_index_and_why():
    (told,) = told_of_glasses(doublet([920.0]))
    assert told == (
        "the glass E-FKH1 by name: Zemax refuses it at 920 nm (its formula is for 400 to 700 nm), so "
        "it is written as a model glass with RayCrafter's index at the design's wavelengths"
    )

    # Three numbers cannot follow a glass at five wavelengths: by how much it misses is said.
    (told,) = told_of_glasses(doublet([486.1, 587.6, 656.3, 850.0, 1050.0]))
    assert "at 850, 1050 nm" in told and told.endswith("wavelengths (to 5e-05)")


def test_the_bench_says_that_an_index_is_extrapolated():
    (warning,) = compute_design_summary(doublet([920.0])).warnings
    assert warning == (
        "920 nm: outside the dispersion formula of E-FKH1 (400 to 700 nm), so its index is extrapolated"
    )


@pytest.mark.parametrize("medium_after", ["air", WATER, E_FKH1])
def test_the_file_reads_back_as_the_same_glass(medium_after, tmp_path):
    state = doublet([920.0], medium_after=medium_after)
    path = tmp_path / "design.zmx"
    save_zmx(state, str(path))

    imported = load_zmx(str(path), {})

    (lens,) = imported.state.lenses
    assert [surface.material_after for surface in lens.surfaces_in_use()] == [
        E_FKH1,
        "N-BK7",
        "air",
    ]
    assert lens.medium_after == medium_after
    assert not any("model glass" in note for note in imported.notes)


def test_the_limits_are_those_of_zemaxs_own_catalogues():
    # Optiland has 0.28 to 2.4 um for S-FPL51 and 0.334 to 0.7 um for LF7.
    assert zemax_range_um("S-FPL51") == (0.365015, 2.32542)
    assert refused_wavelengths_um("S-FPL51", [0.355, 0.5]) == [0.355]
    assert refused_wavelengths_um("LF7", [0.92]) == []
    assert zemax_range_um("air") is None


def test_an_infrared_glass_with_no_index_in_the_visible_is_fitted_too(tmp_path):
    state = doublet([1900.0], first="GERMANIUM")  # its formula is for 2 um on
    with np.errstate(invalid="ignore"):
        assert math.isnan(float(np.ravel(glass("GERMANIUM").n(0.6))[0]))

    ((index_d, abbe_d, offset),) = _MODEL_GLASS.findall(written(state, tmp_path))

    zemax = model_glass_index(float(index_d), float(abbe_d), float(offset), 1.9)
    assert zemax == pytest.approx(float(np.ravel(glass("GERMANIUM").n(1.9))[0]), abs=1e-6)


def test_e_fkh1_carried_on_to_the_infrared_is_like_its_successor():
    # J-FKH1 is Hikari's later version of the glass, measured to 2.06 um.
    wavelengths_um = np.array([0.45, 0.55, 0.65, 0.92, 1.1])
    ours, successor = (
        np.ravel(material_of(find_glass(name)).n(wavelengths_um)) for name in (E_FKH1, "J-FKH1")
    )
    np.testing.assert_allclose(ours, successor, atol=1e-5)


def test_twinkle_names_no_glass_that_zemax_refuses(tmp_path):
    model = OpticalModel()
    model.new_design()
    model.add_instrument("twinkle")

    text = written(model.state, tmp_path)

    named = set(re.findall(r"GLAS (\S+) 0 0", text)) - {"MIRROR"}
    assert len(named) > 10
    assert not [name for name in named if refused_wavelengths_um(name, [0.92])]
    assert text.count(f"COMM RayCrafter material {E_FKH1}") == 2
