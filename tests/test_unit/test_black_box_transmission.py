"""A black box's transmission: the measured whole-objective value, where there is one (#289).

A surrogate carries no loss data, so ``whitebox.BOX_TRANSMISSION`` holds the few measured
values (the Cousa's 86 %, Yu et al. 2024). A box without one still says it is not available.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_lens
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.transmission import compute_transmission, compute_transmission_spectrum
from raycrafter.lenscatalog import vendors, whitebox
from tests.test_unit.test_black_box_part import PART, bench

COUSA = "Pacific Optica Cousa"


def cousa_bench(wavelength_nm: float = 910.0) -> OpticalState:
    """The Cousa with its input plane at z = 0 and a 2 mm beam on the axis."""
    surrogate = whitebox.surrogate(COUSA)
    box = make_lens(vendors.load_catalog()[COUSA], surrogate.lens_front_z_mm)
    beam = BeamField(diameter_mm=2.0, angle_deg=0.0, wavelength_nm=wavelength_nm)
    return OpticalState(elements=[box], image_z=surrogate.image_z_mm, fields=[beam])


def test_the_cousa_passes_86_percent_with_its_source_and_flat_over_its_range():
    spec = whitebox.transmission(COUSA)
    assert spec.range_nm == (800.0, 1300.0) and spec.is_flat
    assert "910 nm" in spec.source and "10.1038/s41592-023-02098-1" in spec.source
    assert whitebox.transmission(PART) is None

    result = compute_transmission(cousa_bench())
    assert not result.unavailable_reason
    assert result.total == pytest.approx(0.86)
    (box,) = result.black_boxes
    assert box.lens_name == COUSA and box.transmission == pytest.approx(0.86)
    assert any(
        "Cousa: 86 %" in note and "flat" in note and "910 nm" in note for note in result.notes
    )


def test_a_cousa_design_passes_0_86_times_the_rest():
    model = OpticalModel()  # one glass lens, then the box
    model.set_field_value(0, "wavelength_nm", 910.0)
    glass_only = model.compute_transmission().total
    surrogate = whitebox.surrogate(COUSA)
    box = make_lens(vendors.load_catalog()[COUSA], 150.0 + surrogate.lens_front_z_mm)
    state = model.state
    state.elements.append(box)
    state.image_z = 150.0 + surrogate.image_z_mm
    result = compute_transmission(state)
    assert not result.unavailable_reason
    assert result.total == pytest.approx(0.86 * glass_only, rel=1e-6)


def test_the_spectrum_is_flat_within_the_range_and_cut_or_nan_outside_it():
    state = cousa_bench()
    spectrum = compute_transmission_spectrum(state)
    assert spectrum.wavelengths_nm[0] == pytest.approx(800.0)
    assert spectrum.wavelengths_nm[-1] == pytest.approx(1300.0)
    assert spectrum.total == pytest.approx(0.86)
    assert spectrum.black_box == pytest.approx(0.86) and spectrum.has_black_box
    assert any("Cousa: 86 %" in note for note in spectrum.notes)

    own = compute_transmission_spectrum(state, wavelengths_nm=np.array([700.0, 910.0, 1400.0]))
    assert np.isnan(own.total[[0, 2]]).all() and own.total[1] == pytest.approx(0.86)


def test_a_box_without_a_measured_value_still_says_not_available():
    state = bench(0.0)
    result = compute_transmission(state)
    assert math.isnan(result.total) and not result.black_boxes
    assert PART in result.unavailable_reason and "no transmission data" in result.unavailable_reason
    assert compute_transmission_spectrum(state).total.size == 0


def test_the_tools_and_the_report_show_the_cousa_with_its_source():
    from raycrafter.control.tools import DesignTools
    from raycrafter.report.glass_report import glass_cards

    model = OpticalModel()
    model.state.elements[:] = cousa_bench().elements
    model.state.image_z = cousa_bench().image_z
    model.state.fields[:] = cousa_bench().fields
    transmission = DesignTools(model).get_transmission()
    assert transmission["total"] == pytest.approx(0.86)
    (box,) = transmission["black_boxes"]
    assert box["lens_name"] == COUSA and "Yu et al. 2024" in box["source"]
    transmission_card, _dispersion_card = glass_cards(model)
    assert "86" in transmission_card["subtitle_html"]
    assert "Yu et al. 2024" in transmission_card["body"]
