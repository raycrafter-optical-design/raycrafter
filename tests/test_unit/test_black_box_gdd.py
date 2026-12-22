"""The GDD of a black box, from its surrogate's optical path against wavelength (#289).

A box has no glass list, but the path ``E`` Zemax gave is the phase path ``P`` of a ray, and
GDD = wavelength^3 / (2 pi c^2) d2P/dwavelength^2 holds for any ``P``. Transmission has no data
for a box, so it says so; nothing else in the design is hidden by the box.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from raycrafter.core.black_box import SPEED_OF_LIGHT_UM_PER_FS
from raycrafter.core.dispersion import compute_dispersion, compute_dispersion_spectrum
from raycrafter.core.glass_path import central_ray_path
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_fields,
    trace_rays,
)
from raycrafter.core.transmission import compute_transmission, compute_transmission_spectrum
from raycrafter.lenscatalog import whitebox
from tests.act508 import act508_model
from tests.test_unit.test_black_box_part import PART, bench

AXIS = (0.0, 0.0, 0.0, 0.0)


def path_gdd_by_finite_difference(path_um, wavelength_um: float, step_um: float) -> float:
    """lambda^3 / (2 pi c^2) d2P/dlambda^2 (fs^2) of ``path_um(wavelength_um)`` (um)."""
    below, at, above = (path_um(wavelength_um + k * step_um) for k in (-1, 0, 1))
    second = (below - 2.0 * at + above) / step_um**2
    return wavelength_um**3 / (2.0 * math.pi * SPEED_OF_LIGHT_UM_PER_FS**2) * second


def test_a_boxs_gdd_is_that_of_its_fitted_path_against_wavelength():
    surrogate = whitebox.surrogate(PART)
    ray = np.array([AXIS])

    def path_um(wavelength_um: float) -> float:  # not a wavelength of the file: interpolated
        return 1e3 * float(surrogate.at(wavelength_um).transfer(ray)[1][0])

    for wavelength_um in (0.89, 0.9, 0.9 + 0.1):
        expected = path_gdd_by_finite_difference(path_um, wavelength_um, 0.005)
        got = float(surrogate.group_delay_dispersion_fs2(AXIS, wavelength_um)[0])
        assert got == pytest.approx(expected, rel=2e-3)
    assert 2000.0 < got < 4000.0  # a scan lens: a few thousand fs^2, falling with wavelength
    gdd = surrogate.group_delay_dispersion_fs2(AXIS, np.array([0.8, 0.9, 1.0]))
    assert np.all(np.diff(gdd) < 0)


def test_the_formula_gives_the_glass_sum_for_a_lens_of_known_glass():
    """The identity the box's GDD rests on, checked where both sides are known: the path of the
    central ray to a fixed plane through two catalogue lenses against their glass GDD."""
    model = act508_model()
    model.add_lens("AC254-050-B")
    model.add_lens("AC254-100-B")
    state = model.state
    wavelength_nm = state.fields[0].wavelength_nm

    def path_um(wavelength_um: float) -> float:
        field = dataclasses.replace(state.fields[0], wavelength_nm=wavelength_um * 1e3)
        moved = dataclasses.replace(state, fields=[field])
        optic, centre = build_optic(moved), np.zeros(1)
        (rays,) = launch_fields(moved, [field], optic, centre, centre)
        trace_rays(optic, rays)
        return 1e3 * float(np.asarray(rays.opd)[0])

    expected = compute_dispersion(state).gdd_fs2
    got = path_gdd_by_finite_difference(path_um, wavelength_nm * 1e-3, 0.02)
    assert got == pytest.approx(expected, rel=0.01)


def test_there_is_no_gdd_outside_the_file_or_with_too_few_wavelengths_or_beyond_the_beam():
    surrogate = whitebox.surrogate(PART)
    low, high = surrogate.wavelength_range_um
    outside = surrogate.group_delay_dispersion_fs2(
        AXIS, np.array([low - 0.01, low, high, high + 0.01])
    )
    assert np.isnan(outside[[0, 3]]).all() and np.isfinite(outside[[1, 2]]).all()

    few = dataclasses.replace(surrogate, wavelengths=surrogate.wavelengths[:5], _path_fit={})
    assert not few.has_group_delay
    assert np.isnan(few.group_delay_dispersion_fs2(AXIS, 0.8)).all()

    wide = (surrogate.domain.radius_mm * 2.0, 0.0, 0.0, 0.0)
    assert np.isnan(surrogate.group_delay_dispersion_fs2(wide, 0.85)).all()


def test_a_box_is_on_the_central_ray_path_with_the_ray_it_took():
    state = bench(0.0, 3.0)
    for field_index in (0, 1):
        path = central_ray_path(state, field_index)
        assert not path.unavailable_reason
        (box,) = path.black_boxes
        assert box.lens_name == PART and box.wavelength_um == pytest.approx(0.85)
        assert np.isfinite(box.ray).all()
    assert central_ray_path(state, 0).black_boxes[0].ray == pytest.approx(AXIS, abs=1e-9)
    off_axis = central_ray_path(state, 1).black_boxes[0].ray
    assert off_axis[3] == pytest.approx(math.sin(math.radians(3.0)), rel=0.01)


def test_the_gdd_of_a_design_with_a_box_is_the_box_and_the_glass_together():
    model = act508_model()  # one glass lens
    model.set_field_value(0, "wavelength_nm", 850.0)
    glass_only = model.compute_dispersion().gdd_fs2
    model.add_lens(PART)
    result = compute_dispersion(model.state)

    assert not result.unavailable_reason
    (box,) = result.black_boxes
    expected = whitebox.surrogate(PART).group_delay_dispersion_fs2(
        central_ray_path(model.state).black_boxes[0].ray, 0.85
    )[0]
    assert box.gdd_fs2 == pytest.approx(expected)
    assert result.gdd_fs2 == pytest.approx(glass_only + expected, rel=1e-6)
    assert [lens.lens_name for lens in result.lenses][-1] == PART
    assert any("surrogate" in note and "750 to 1070 nm" in note for note in result.notes)


def test_a_design_with_a_box_has_no_transmission_and_says_why_but_keeps_its_gdd():
    state = bench(0.0)
    result = compute_transmission(state)
    assert math.isnan(result.total) and not result.black_boxes
    assert PART in result.unavailable_reason and "no transmission data" in result.unavailable_reason
    assert compute_transmission_spectrum(state).total.size == 0
    assert not compute_dispersion(state).unavailable_reason


def test_the_gdd_spectrum_covers_only_the_boxs_wavelengths_and_says_so():
    state = bench(0.0)
    spectrum = compute_dispersion_spectrum(state)
    low, high = whitebox.surrogate(PART).wavelength_range_um
    assert spectrum.wavelengths_nm[0] == pytest.approx(low * 1e3)
    assert spectrum.wavelengths_nm[-1] == pytest.approx(high * 1e3)
    assert np.isfinite(spectrum.gdd_fs2).all()
    assert any("750 to 1070 nm" in note for note in spectrum.notes)
    at_field = spectrum.gdd_fs2[np.argmin(abs(spectrum.wavelengths_nm - 850.0))]
    assert at_field == pytest.approx(compute_dispersion(state).gdd_fs2)

    own = compute_dispersion_spectrum(state, wavelengths_nm=np.array([700.0, 850.0]))
    assert np.isnan(own.gdd_fs2[0]) and np.isfinite(own.gdd_fs2[1])


def test_the_agent_tools_and_the_report_give_the_gdd_and_say_why_there_is_no_transmission():
    from raycrafter.control.tools import DesignTools
    from raycrafter.report.glass_report import glass_cards, glass_chips

    model = act508_model()
    model.set_field_value(0, "wavelength_nm", 850.0)
    model.add_lens(PART)

    dispersion = DesignTools(model).get_dispersion(input_pulse_fs=100.0)
    assert dispersion["gdd_fs2"] > 0 and dispersion["output_pulse_fs"] > 100.0
    assert [box["lens_name"] for box in dispersion["black_boxes"]] == [PART]
    transmission = DesignTools(model).get_transmission()
    assert transmission["total"] is None and "no transmission data" in transmission["note"]

    # The report leaves out what was not calculated (Rob 261206): the GDD only.
    labels = dict(glass_chips(model.compute_transmission(), model.compute_dispersion()))
    assert list(labels) == ["Glass GDD"] and "fs²" in labels["Glass GDD"]
    (dispersion_card,) = glass_cards(model)
    assert dispersion_card["key"] == "dispersion"
    assert "fs²" in dispersion_card["subtitle_html"] and "surrogate" in dispersion_card["body"]
