"""The glasses RayCrafter loads, where Optiland's choice by name is wrong."""

import warnings

import numpy as np
import pandas as pd
import pytest
from optiland.materials import Material

from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import OLD_SCHOTT_GLASSES, _load_glass, glass

# Schott's index of each old glass at the helium d line (587.6 nm).
D_LINE_UM = 0.5875618
SCHOTT_ND = {"SF5": 1.67270, "SF10": 1.72825, "SF11": 1.78472}


def index(material, wavelength_um: float) -> float:
    return float(np.ravel(material.n(wavelength_um))[0])


@pytest.mark.parametrize("name", OLD_SCHOTT_GLASSES)
def test_an_old_schott_glass_has_its_own_index(name):
    assert index(glass(name), D_LINE_UM) == pytest.approx(SCHOTT_ND[name], abs=5e-6)


def test_sf5_matches_the_index_zemax_uses():
    # The value that makes the traced rays agree with Zemax's (tests/data/zemax).
    assert index(glass("SF5"), 0.6328) == pytest.approx(1.6684568, abs=1e-7)


@pytest.mark.parametrize("name", OLD_SCHOTT_GLASSES)
def test_optiland_still_needs_the_old_glass_workaround(name):
    """Fails once Optiland loads the right data by name: then remove the workaround."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the name is in several catalogues
        by_name = Material(name)
    assert index(by_name, 1.064) != pytest.approx(index(glass(name), 1.064), abs=5e-5)


# F2 is both Schott's and CDGM's; Schott's is listed first in Optiland's database.
SCHOTT_F2_ND = 1.62004


@pytest.fixture
def ties_sorted_the_other_way(monkeypatch):
    """Make pandas put equally scored rows in reverse order, as Optiland's unstable sort may
    on another machine (it did on Linux, #144)."""
    original = pd.DataFrame.sort_values

    def reversed_ties(frame, by, *args, **kwargs):
        kwargs["kind"] = "stable"
        return original(frame.iloc[::-1], by, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "sort_values", reversed_ties)


def test_a_name_in_several_catalogues_gets_the_first_listed():
    assert index(glass("F2"), D_LINE_UM) == pytest.approx(SCHOTT_F2_ND, abs=5e-5)


def test_the_order_of_equal_matches_does_not_change_the_glass(ties_sorted_the_other_way):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the name is in several catalogues
        by_name = Material("F2")
    assert index(by_name, D_LINE_UM) != pytest.approx(SCHOTT_F2_ND, abs=5e-5)  # the fault

    loaded_afresh = _load_glass.__wrapped__("F2")  # not the cached glass
    assert index(loaded_afresh, D_LINE_UM) == pytest.approx(SCHOTT_F2_ND, abs=5e-5)


def test_a_glass_chosen_among_equal_matches_is_saved_to_zmx_by_name(tmp_path):
    # Optiland's ZMX writer names only a ``Material``; a bare file would be a model glass.
    zmx_path = tmp_path / "design.zmx"
    OpticalModel().save_zmx(str(zmx_path))  # the start-up bench: one catalogue doublet
    glass_lines = [line.split() for line in zmx_path.read_text().splitlines() if "GLAS" in line]
    assert len(glass_lines) == 2 and not any(words[1] == "MODEL" for words in glass_lines)
