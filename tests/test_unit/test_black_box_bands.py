"""A surrogate fitted in separate bands of wavelength (format version 2, #299): Cousa's visible
and infrared runs, which meet at 0.78 um. Each band is interpolated on its own with its own
powers and the GDD follows the band's fit. Bands that leave a gap (tested on a synthetic file; the
Cousa has none) refuse a wavelength in it, never interpolating across."""

from __future__ import annotations

import copy
import dataclasses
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


def test_the_packaged_cousa_is_known_from_405_to_1300_nm_with_no_gap():
    surrogate = whitebox.surrogate("Pacific Optica Cousa")
    entry = whitebox.load_lenses()["Pacific Optica Cousa"]

    assert surrogate.range_text() == "from 405 to 1300 nm"  # two bands that meet at 780 nm
    assert [(band.low_um, band.high_um) for band in surrogate.fitted_bands] == [
        (pytest.approx(0.405), pytest.approx(0.78)),
        (pytest.approx(0.78), pytest.approx(1.3)),
    ]
    assert surrogate.wavelength_bands_um == ((pytest.approx(0.405), pytest.approx(1.3)),)
    assert surrogate.source["transfer_order"]["order"] == 11
    assert "405-1300 nm" in entry.description
    assert entry.gaps_nm == ()
    for visible_nm in (450, 510, 555, 650):  # Rob's wavelengths of #299
        surrogate.at(visible_nm / 1000.0)
    assert surrogate.at(0.5).transfer.order == 11


def test_the_cousa_traces_every_wavelength_from_780_to_800_nm_in_one_band_or_the_other():
    """#299: 780 to 800 nm was a gap between the visible and the infrared fit. The infrared band
    now starts at the visible run's 0.78 um, so every wavelength is interpolated."""
    surrogate = whitebox.surrogate("Pacific Optica Cousa")
    box = type("Box", (), {"black_box": "Pacific Optica Cousa", "name": "Cousa"})()
    wavelengths_nm = [780.0, 785.0, 790.0, 795.0, 800.0]

    check_black_box_wavelengths([box], wavelengths_nm)
    assert list(surrogate.covers([0.78, 0.785, 0.79, 0.795, 0.8])) == [True] * 5
    low, high = surrogate.fitted_bands
    assert surrogate.band_holding(0.7799) is low
    assert surrogate.band_holding(0.78) is low  # the shared wavelength: the lower band, one choice
    assert surrogate.band_holding(0.7801) is high
    rays = np.array([[0.0, 0.0, 0.0, 0.0], [5.0, -3.0, 0.02, 0.01], [-9.0, 4.0, 0.05, -0.03]])
    for nm in wavelengths_nm:
        out, path_mm = surrogate.at(nm / 1000.0).transfer(rays)
        assert np.all(np.isfinite(out)) and np.all(np.isfinite(path_mm))
    # No jump through 780 nm: the path and ray directions change from one nanometre to the next by
    # an amount that itself changes slowly (a step at the join would be a second difference as
    # large as the step; the two bands' own fits are 1e-6 waves apart at 0.78 um)
    sweep_um = np.arange(0.770, 0.7901, 0.001)
    traced = [surrogate.at(um).transfer(rays) for um in sweep_um]
    for quantity in (np.stack([out for out, _ in traced]), np.stack([path for _, path in traced])):
        first = np.diff(quantity, axis=0)
        second = np.diff(quantity, 2, axis=0)
        assert np.abs(second).max() < 0.02 * np.abs(first).max()
    # The GDD (the second derivative of each band's own fit) has no step either: it changes by
    # 12 fs^2 per nm of 6300 and its curvature is off by under 1 fs^2 at the join
    gdd = surrogate.group_delay_dispersion_fs2(AXIS, sweep_um)
    assert np.all(np.isfinite(gdd)) and np.all(np.diff(gdd) < -11.0)
    assert np.abs(np.diff(gdd, 3)).max() < 1.0


def test_a_surrogate_with_a_gap_between_its_bands_refuses_it_with_a_clear_message(monkeypatch):
    """The generic path (the Cousa no longer has a gap): the synthetic file of the two bands that
    leave 0.70 to 0.80 um."""
    gapped = surrogate_from_dict(banded_content())
    monkeypatch.setattr(whitebox, "surrogate", lambda part_number: gapped)
    box = type("Box", (), {"black_box": "gapped", "name": "Gapped"})()

    check_black_box_wavelengths([box], [450.0, 700.0, 800.0, 1000.0])  # all known
    with pytest.raises(ValueError) as refused:
        check_black_box_wavelengths([box], [750.0])
    message = str(refused.value)
    assert "known only from 400 to 700 nm and from 800 to 1100 nm" in message
    assert "a beam is at 750 nm (in the gap between its bands)" in message
    with pytest.raises(ValueError, match="a beam is at 390 nm$"):
        check_black_box_wavelengths([box], [390.0])


def test_bands_that_meet_are_read_as_one_range_and_hold_the_shared_wavelength_once():
    content = banded_content()
    content["interpolation"]["bands"][1]["um"][0] = LOW_BAND_UM[-1]  # meet at 0.70 um
    content["wavelengths"] = [e for e in content["wavelengths"] if e["um"] != HIGH_BAND_UM[0]]
    shared = copy.deepcopy(content["wavelengths"][len(LOW_BAND_UM) - 1])
    assert shared["um"] == pytest.approx(0.70)

    surrogate = surrogate_from_dict(content)

    assert surrogate.range_text() == "from 400 to 1100 nm"
    assert list(surrogate.covers([0.55, 0.7, 0.75, 1.1, 1.2])) == [True, True, True, True, False]
    lower, upper = surrogate.fitted_bands
    assert surrogate.band_holding(0.70) is lower and surrogate.band_holding(0.7001) is upper
    # the GDD at the shared wavelength is the lower band's, not both
    gdd = surrogate.group_delay_dispersion_fs2(AXIS, np.array([0.70]))
    assert gdd[0] == pytest.approx(
        0.70**3 / (2 * math.pi * SPEED_OF_LIGHT_UM_PER_FS**2) * 1e3 * 6 * 0.5 * 0.70**-4, rel=1e-6
    )
    content["interpolation"]["bands"][1]["um"][0] = 0.69  # overlapping by more than a point
    with pytest.raises(ValueError, match="overlap"):
        surrogate_from_dict(content)


def test_cousas_focal_length_is_smooth_in_each_band_and_continuous_across_0_78_um():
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
    for um in (np.arange(0.405, 0.7801, 0.005), np.arange(0.78, 1.3001, 0.01)):
        values = focal(um)
        assert np.all(np.diff(values, 2) > 0)
    # Across the shared wavelength, a sweep in 1 nm steps is as smooth as either side
    across = focal(np.arange(0.770, 0.7901, 0.001))
    # the curvature (2e-6 mm per nm^2) moves smoothly: its change per nm, 1.5e-8 mm, is 4e-8 at
    # the join, 2e-9 of the focal length
    assert np.abs(np.diff(across, 3)).max() < 1e-7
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


def test_the_lens_browser_leaves_out_a_box_for_a_beam_in_the_gap_between_its_bands():
    """Review of 0.0.11: the catalogue's filter by the beams' wavelengths offered a box for a
    beam between its bands, which the bench then refused. The Cousa has no gap now, so the
    entry is given one (``gaps_nm`` is set from the file's bands by ``whitebox``)."""
    from raycrafter.lenscatalog import vendors
    from raycrafter.lenscatalog.selection import LensFilter

    catalog = vendors.load_catalog()
    cousa = catalog["Pacific Optica Cousa"]
    assert cousa.gaps_nm == ()
    assert cousa.suits_wavelengths([555.0, 790.0, 920.0])
    assert LensFilter(wavelengths_nm=(790.0,)).matches(cousa)
    assert catalog["Thorlabs LSM54-850"].gaps_nm == ()

    gapped = dataclasses.replace(cousa, gaps_nm=((780.0, 800.0),))
    assert gapped.suits_wavelengths([555.0, 920.0]) and gapped.suits_wavelengths([780.0, 800.0])
    assert not gapped.suits_wavelengths([920.0, 790.0])
    assert not LensFilter(wavelengths_nm=(790.0,)).matches(gapped)


def test_the_gaps_of_a_packaged_record_are_those_between_bands_that_do_not_meet():
    record = {"surrogate": banded_content()}  # 0.40 to 0.70 and 0.80 to 1.10 um
    assert whitebox._gaps_nm(record) == ((pytest.approx(700.0), pytest.approx(800.0)),)

    record["surrogate"]["interpolation"]["bands"][1]["um"][0] = 0.70  # the bands meet
    assert whitebox._gaps_nm(record) == ()
    assert whitebox._gaps_nm({"surrogate": {}}) == ()  # one band


def test_a_box_known_at_a_few_wavelengths_suits_those_only():
    """The FTH100-1064 was offered at 1063 nm, which the bench then refused."""
    entry = whitebox.load_lenses()["Thorlabs FTH100-1064"]
    for wavelength_nm in (1062.0, 1064.0, 1066.0):
        assert entry.suits_wavelengths([wavelength_nm])
        whitebox.surrogate(entry.part_number).at(wavelength_nm / 1000.0)
    for wavelength_nm in (1060.0, 1063.0, 1065.0):
        assert not entry.suits_wavelengths([wavelength_nm])
    assert whitebox.wavelengths_text(entry) == "1062, 1064, 1066 nm"
    assert whitebox.wavelengths_text(whitebox.load_lenses()["Thorlabs SL50-2P2"]) == "680-1600 nm"
