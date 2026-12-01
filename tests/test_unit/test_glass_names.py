"""The glasses RayCrafter loads, where Optiland's choice by name is wrong."""

import warnings

import numpy as np
import pytest
from optiland.materials import Material

from raycrafter.core.optic_builder import OLD_SCHOTT_GLASSES, glass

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
