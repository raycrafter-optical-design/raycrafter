"""A surrogate fitted in separate bands of wavelength (format version 2, #299): Cousa's visible
and infrared runs. Each band is interpolated on its own with its own powers, a wavelength in the
gap between them is refused, never interpolated across, and the GDD follows the band's fit."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core.black_box import (
    FORMAT_VERSION,
    FORMAT_VERSION_BANDS,
    SPEED_OF_LIGHT_UM_PER_FS,
    check_black_box_wavelengths,
    surrogate_from_dict,
)
from raycrafter.lenscatalog import whitebox

SYNTHETIC = Path(__file__).parents[1] / "data" / "black_box" / "synthetic_thin_lens.json"
AXIS = (0.0, 0.0, 0.0, 0.0)
LOW_BAND_UM = np.linspace(0.40, 0.70, 14)
HIGH_BAND_UM = np.linspace(0.80, 1.10, 14)
LOW_POWERS, HIGH_POWERS = [-2, 0, 2], [-4, -2, 0, 2]


def path_low_mm(um):
    """The path of the low band: a constant and a term in um**-2 (powers it holds)."""
    return 10.0 + 0.5 * um**-2


def path_high_mm(um):
    """The path of the high band: a different law, that the low band's cannot continue."""
    return 10.2 + 0.2 * um**-2 + 0.1 * um**2


def banded_content(version: int = FORMAT_VERSION_BANDS) -> dict:
    """The synthetic thin lens, with a path that depends only on wavelength (one constant
    term, the same for every ray) in two bands with a gap from 0.70 to 0.80 um."""
    content = json.loads(SYNTHETIC.read_text(encoding="utf-8"))
    template = content["wavelengths"][0]
    entries = []
    for um, path in [(um, path_low_mm(um)) for um in LOW_BAND_UM] + [
        (um, path_high_mm(um)) for um in HIGH_BAND_UM
    ]:
        entry = copy.deepcopy(template)
        entry["um"] = float(um)
        entry["transfer"]["path"] = [path] + [0.0] * (len(template["transfer"]["path"]) - 1)
        entries.append(entry)
    content["wavelengths"] = entries
    content["version"] = version
    content["interpolation"] = {
        "bands": [
            {"um": [LOW_BAND_UM[0], LOW_BAND_UM[-1]], "powers": LOW_POWERS},
            {"um": [HIGH_BAND_UM[0], HIGH_BAND_UM[-1]], "powers": HIGH_POWERS},
        ]
    }
    return content


def path_at(surrogate, um: float) -> float:
    """The path (mm) the surrogate gives an axial ray at ``um``."""
    return float(surrogate.at(um).transfer(np.array([AXIS]))[1][0])


def test_each_band_is_interpolated_on_its_own_with_its_own_powers():
    surrogate = surrogate_from_dict(banded_content())

    assert path_at(surrogate, 0.55) == pytest.approx(path_low_mm(0.55), abs=1e-9)
    assert path_at(surrogate, 0.95) == pytest.approx(path_high_mm(0.95), abs=1e-9)
    # The ends of a band are the file's own wavelengths
    assert path_at(surrogate, 0.80) == pytest.approx(path_high_mm(0.80), abs=1e-12)


def test_a_wavelength_in_the_gap_or_outside_the_bands_is_refused_not_interpolated():
    surrogate = surrogate_from_dict(banded_content())

    for um in (0.75, 0.7001, 0.7999, 0.39, 1.2):
        with pytest.raises(
            ValueError, match="no data at .* nm \\(it covers from 400 to 700 nm and"
        ):
            surrogate.at(um)
    assert list(surrogate.covers([0.55, 0.75, 0.9, 1.2])) == [True, False, True, False]
    assert surrogate.wavelength_range_um == (pytest.approx(0.40), pytest.approx(1.10))
    assert surrogate.range_text() == "from 400 to 700 nm and from 800 to 1100 nm"


def test_the_gdd_is_that_of_the_band_that_holds_the_wavelength_and_nan_in_the_gap():
    surrogate = surrogate_from_dict(banded_content())
    wavelengths = np.array([0.5, 0.65, 0.75, 0.9, 1.05])

    gdd = surrogate.group_delay_dispersion_fs2(AXIS, wavelengths)

    def expected(um, second_derivative_mm_per_um2):
        return (
            um**3
            / (2.0 * math.pi * SPEED_OF_LIGHT_UM_PER_FS**2)
            * 1e3
            * second_derivative_mm_per_um2
        )

    low = [expected(um, 6 * 0.5 * um**-4) for um in wavelengths[:2]]
    high = [expected(um, 6 * 0.2 * um**-4 + 2 * 0.1) for um in wavelengths[3:]]
    assert gdd[:2] == pytest.approx(low, rel=1e-6)
    assert np.isnan(gdd[2])
    assert gdd[3:] == pytest.approx(high, rel=1e-6)


def test_the_file_is_version_2_with_bands_and_version_1_without():
    banded = surrogate_from_dict(banded_content())
    assert [(band.low_um, band.high_um) for band in banded.fitted_bands] == [
        (pytest.approx(0.40), pytest.approx(0.70)),
        (pytest.approx(0.80), pytest.approx(1.10)),
    ]
    assert banded.fitted_bands[1].powers == (-4, -2, 0, 2)

    plain = surrogate_from_dict(json.loads(SYNTHETIC.read_text(encoding="utf-8")))
    assert plain.bands is None and len(plain.fitted_bands) == 1
    assert plain.fitted_bands[0].powers == (-8, -6, -4, -2, 0, 2, 4, 6)
    assert FORMAT_VERSION == 1


def test_a_version_2_file_without_bands_or_with_overlapping_bands_is_refused():
    content = banded_content()
    del content["interpolation"]
    with pytest.raises(ValueError, match="needs interpolation bands"):
        surrogate_from_dict(content)

    content = banded_content()
    content["interpolation"]["bands"][1]["um"][0] = 0.6
    with pytest.raises(ValueError, match="overlap"):
        surrogate_from_dict(content)

    content = banded_content(version=3)
    with pytest.raises(ValueError, match="version 1 or 2"):
        surrogate_from_dict(content)


# ------------------------------------------------------------------ the packaged Cousa


def test_the_packaged_cousa_is_known_from_405_to_780_and_800_to_1300_nm():
    surrogate = whitebox.surrogate("Pacific Optica Cousa")

    assert surrogate.range_text() == "from 405 to 780 nm and from 800 to 1300 nm"
    assert surrogate.source["transfer_order"]["order"] == 11
    assert "405-780 and 800-1300 nm" in whitebox.load_lenses()["Pacific Optica Cousa"].description
    for visible_nm in (450, 510, 555, 650):  # Rob's wavelengths of #299
        surrogate.at(visible_nm / 1000.0)
    assert surrogate.at(0.5).transfer.order == 11


def test_cousa_refuses_the_gap_between_its_bands_with_a_clear_message():
    box = type("Box", (), {"black_box": "Pacific Optica Cousa", "name": "Cousa"})()

    check_black_box_wavelengths([box], [405.0, 555.0, 780.0, 800.0, 920.0, 1300.0])  # all known
    with pytest.raises(ValueError) as refused:
        check_black_box_wavelengths([box], [790.0])
    message = str(refused.value)
    assert "known only from 405 to 780 nm and from 800 to 1300 nm" in message
    assert "a beam is at 790 nm (in the gap between its bands)" in message
    with pytest.raises(ValueError, match="a beam is at 400 nm$"):
        check_black_box_wavelengths([box], [400.0])


def test_cousas_focal_length_is_smooth_in_each_band_and_continuous_across_the_gap():
    """The EFL falls through the visible to a minimum near 0.8 um and rises through the infrared
    (Zemax's, at the file's own wavelengths: 20.464 mm at 450 nm, 20.0041 at 800, 20.0097 at 920)."""
    surrogate = whitebox.surrogate("Pacific Optica Cousa")

    def focal(um):
        return np.array([surrogate.paraxial(each)["effective_focal_length_mm"] for each in um])

    assert focal([0.45])[0] == pytest.approx(20.464, abs=1e-3)
    assert focal([0.8])[0] == pytest.approx(20.0041, abs=1e-3)
    assert focal([0.92])[0] == pytest.approx(20.0097, abs=1e-3)
    # Smooth, with no kink where a band's fit meets the file's own wavelengths (the EFL is
    # convex in wavelength throughout each band)
    for um in (np.arange(0.405, 0.7801, 0.005), np.arange(0.8, 1.3001, 0.01)):
        values = focal(um)
        assert np.all(np.diff(values, 2) > 0)
    # The visible band ends where the infrared begins (0.78 and 0.80 um, 20 nm apart)
    assert abs(focal([0.78])[0] - focal([0.8])[0]) < 0.005
    assert np.all(np.diff(focal([0.45, 0.51, 0.555, 0.65, 0.78])) < 0)
    assert np.all(np.diff(focal([0.8, 0.92, 1.1, 1.3])) > 0)


def test_cousa_forward_focuses_beams_of_450_510_555_and_650_nm_with_a_smooth_focus_shift():
    """#299: before, the box was refused below 800 nm. Autofocus on the spot RMS gives a focus
    that moves smoothly with wavelength (longer light focuses nearer: f falls to 0.8 um), a
    spot of a few micrometres (the objective is made for the infrared) with every ray traced."""
    from raycrafter.api import Bench

    focus_mm, spot_um = [], []
    for wavelength_nm in (450.0, 510.0, 555.0, 650.0):
        bench = Bench(empty=True)
        bench.set_field(0, wavelength_nm=wavelength_nm, diameter_mm=20.0)
        bench.add_lens("Pacific Optica Cousa")
        focus_mm.append(bench.autofocus("spot"))
        spot = bench.spots()[0]
        spot_um.append(1000.0 * float(spot.rms_radius))
        assert bench.summary().warnings == []  # no ray left outside the fitted beam

    assert np.all(np.diff(focus_mm) < 0)
    assert np.diff(focus_mm)[0] == pytest.approx(-0.4546, abs=0.05)  # from 450 to 510 nm
    assert all(0.1 < each < 10.0 for each in spot_um)


def test_the_lens_browser_does_not_offer_the_cousa_for_a_beam_in_its_gap():
    """Review of 0.0.11: the catalogue's filter by the beams' wavelengths offered the Cousa for
    a 790 nm beam (its range 405 to 1300 nm), which the bench then refused. It knows the gap."""
    from raycrafter.lenscatalog import vendors
    from raycrafter.lenscatalog.selection import LensFilter

    entry = vendors.load_catalog()["Pacific Optica Cousa"]
    assert entry.gaps_nm == ((780.0, 800.0),)
    assert entry.suits_wavelengths([555.0, 920.0]) and entry.suits_wavelengths([780.0, 800.0])
    assert not entry.suits_wavelengths([920.0, 790.0])
    assert not LensFilter(wavelengths_nm=(790.0,)).matches(entry)
    assert vendors.load_catalog()["Thorlabs LSM54-850"].gaps_nm == ()
