"""The custom electrically tunable lens: its power against the lens-maker's formula
and traced rays, its fixed length, its limits, and its life as a part."""

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import assemblies, instruments, media, tunable_lens
from raycrafter.core.model import OpticalModel
from raycrafter.core.parts_list import parts_list
from raycrafter.core.replacement import focal_length_mm
from raycrafter.core.user_parts import UserPartError

POWERS_DPT = (-2.0, -0.5, 0.7, 3.0)
FACINGS = (tunable_lens.MEMBRANE_FIRST, tunable_lens.MEMBRANE_LAST)


def inputs_with(**settings) -> dict:
    return tunable_lens.KIND.checked_inputs(settings)


def liquid_lens(elements):
    return next(each for each in elements if each.part_number == tunable_lens.LIQUID_NAME)


@pytest.mark.parametrize("facing", FACINGS)
@pytest.mark.parametrize("power_dpt", POWERS_DPT)
def test_its_focal_length_is_that_of_its_power(power_dpt, facing):
    inputs = inputs_with(power_dpt=power_dpt, facing=facing, wavelength_nm=920.0)
    lens = liquid_lens(tunable_lens.build(inputs))
    assert focal_length_mm(lens, 920.0) == pytest.approx(1000.0 / power_dpt, rel=1e-6)
    assert lens.is_negative == (power_dpt < 0.0)


def test_the_membrane_has_the_radius_of_a_single_refracting_surface():
    """R = (n - 1) f, worked by hand at the d line: 0.3 x 500 mm."""
    lens = liquid_lens(tunable_lens.build(inputs_with(power_dpt=2.0, wavelength_nm=587.5618)))
    assert lens.surfaces[0].radius == pytest.approx(150.0, rel=2e-5)


def test_the_power_depends_on_the_wavelength_as_the_liquid_does():
    """The membrane's shape is set, not the power: with V = 25 the power at the F line is above
    that at the C line by 1 / V of the power at the d line."""
    lens = liquid_lens(
        tunable_lens.build(inputs_with(power_dpt=2.0, wavelength_nm=587.5618, liquid_abbe=25.0))
    )
    blue, red = (1000.0 / focal_length_mm(lens, nm) for nm in (486.1327, 656.2725))
    assert blue - red == pytest.approx(2.0 / 25.0, rel=1e-3)


@pytest.mark.parametrize("facing", FACINGS)
def test_the_windows_and_the_rim_of_the_membrane_stay_where_they_are(facing):
    outsides, rims = [], []
    for power_dpt in (*POWERS_DPT, 0.0):
        inputs = inputs_with(power_dpt=power_dpt, facing=facing)
        elements = tunable_lens.build(inputs)
        outsides.append((elements[0].z, elements[-1].back_z))
        lens = liquid_lens(elements)
        membrane_first = facing == tunable_lens.MEMBRANE_FIRST
        radius_mm = lens.surfaces[0 if membrane_first else -1].radius
        vertex_z = lens.z if membrane_first else lens.back_z
        sag_mm = (
            0.0
            if math.isinf(radius_mm)
            else math.copysign(abs(radius_mm) - math.sqrt(radius_mm**2 - 64.0), radius_mm)
        )
        rims.append(vertex_z + sag_mm)
    assert np.ptp(outsides, axis=0) == pytest.approx([0.0, 0.0], abs=1e-9)
    assert outsides[0] == pytest.approx((0.0, tunable_lens.length_mm(inputs)))
    assert np.ptp(rims) == pytest.approx(0.0, abs=1e-9)


def test_a_parallel_beam_comes_to_a_focus_at_the_focal_length():
    """Traced on the bench: with the membrane last there is only the thin cover behind it."""
    bench = Bench(empty=True)
    wavelength_nm = bench.fields[0].wavelength_nm
    bench.add_instrument(
        "tunable_lens",
        front_z_mm=20.0,
        power_dpt=2.5,
        facing="membrane_last",
        wavelength_nm=wavelength_nm,
        window_mm=0.05,
    )
    membrane_z = bench._tools.model.state.elements[0].back_z
    bench.autofocus()
    window_shift_mm = 0.05 * (1.0 - 1.0 / 1.519)
    # The outer rays focus a little short: a sphere's aberration
    assert bench.image_z_mm - membrane_z == pytest.approx(400.0 + window_shift_mm, rel=2e-3)


@pytest.mark.parametrize(
    "settings, reason",
    [
        ({"power_dpt": 3.1}, "from -2 to 3 dpt"),
        ({"min_power_dpt": 3.0}, "above the smallest"),
        ({"max_power_dpt": 60.0}, "too steep"),
        ({"max_power_dpt": 20.0, "air_mm": 1.0}, "touch the cover window at 20 dpt"),
        ({"min_power_dpt": -20.0, "liquid_mm": 1.0}, "touch the back window at -20 dpt"),
    ],
)
def test_a_lens_that_cannot_be_made_is_refused_whatever_its_power_now(settings, reason):
    with pytest.raises(ValueError, match=reason):
        tunable_lens.build(inputs_with(**settings))


def test_a_focal_length_is_taken_as_a_power():
    inputs = inputs_with()
    assert tunable_lens.power_for_focal_length(500.0, inputs) == 2.0
    assert tunable_lens.power_for_focal_length(-500.0, inputs) == -2.0
    assert tunable_lens.power_for_focal_length(math.inf, inputs) == 0.0
    assert tunable_lens.power_for_focal_length(0.0, inputs) == 0.0
    assert tunable_lens.power_for_focal_length(333.0, inputs) == 3.0  # the limit, rounded
    assert tunable_lens.power_for_focal_length(300.0, inputs) > 3.0  # refused by ``build``


def test_tuning_it_moves_nothing_and_a_power_outside_its_range_changes_nothing():
    model = OpticalModel(empty=True)
    model.add_instrument("tunable_lens", {"power_dpt": 1.0})
    model.append_element(model.make_paraxial_lens(100.0, z=model.state.elements[-1].back_z + 30.0))
    behind_z, image_z = model.state.elements[-1].z, model.state.image_z
    model.set_instrument_inputs(0, {"power_dpt": -2.0})
    assert model.state.elements[-1].z == pytest.approx(behind_z, abs=1e-9)
    assert model.state.image_z == pytest.approx(image_z, abs=1e-9)
    with pytest.raises(ValueError, match="from -2 to 3 dpt"):
        model.set_instrument_inputs(0, {"power_dpt": 5.0})
    assert instruments.instrument_of(model.state, 0).inputs["power_dpt"] == -2.0


def test_it_is_saved_as_a_part_at_rest_and_tuned_on_the_bench(tmp_path):
    bench = Bench(empty=True)
    bench._tools.model.parts_folder = tmp_path
    assert bench.make_tunable_lens_part(5.0, 10.0, 8.0, air_mm=3.0) == "ETL Ø8 5 to 10 dpt"
    with pytest.raises(UserPartError, match="already"):
        bench.make_tunable_lens_part(5.0, 10.0, 8.0)
    bench.make_tunable_lens_part(-2.0, 3.0, 16.0, name="My ETL")

    bench.insert_user_part("ETL Ø8 5 to 10 dpt", 20.0)
    (instrument,) = bench._tools.model.state.instruments.values()
    assert instrument.inputs["power_dpt"] == 5.0  # the nearest to none
    assert instrument.inputs["wavelength_nm"] == bench.fields[0].wavelength_nm
    bench.set_instrument_inputs(0, power_dpt=8.0)
    assert instruments.instrument_results(bench._tools.model.state, 0)[0].value == 125.0


def test_no_power_gives_no_focal_length_and_the_analyses_still_run():
    bench = Bench(empty=True)
    bench.add_instrument("tunable_lens")
    state = bench._tools.model.state
    names = [result.name for result in instruments.instrument_results(state, 0)]
    assert "focal_length_mm" not in names
    assert "no power" in instruments.describe_part(state, 0)
    assert bench._tools.get_summary()
    assert np.isfinite(bench._tools.model.trace_fast().spots[0].rms_radius)


def test_it_survives_a_project_file_and_a_zmx_file_keeps_its_lenses(tmp_path):
    model = OpticalModel(empty=True)
    model.add_instrument("tunable_lens", {"power_dpt": 2.0})
    model.save_project(tmp_path / "etl.raycrafter")
    opened = OpticalModel(empty=True)
    opened.load_project(tmp_path / "etl.raycrafter")
    assert opened.state.instruments == model.state.instruments
    opened.set_instrument_inputs(0, {"power_dpt": 1.0})
    before = model.trace_fast().spots[0].rms_radius

    model.save_zmx(tmp_path / "etl.zmx")
    imported = OpticalModel(empty=True)
    imported.load_zmx(tmp_path / "etl.zmx")
    assert imported.trace_fast().spots[0].rms_radius == pytest.approx(before, rel=1e-6)


def test_the_parts_list_counts_it_once():
    model = OpticalModel(empty=True)
    model.add_instrument("tunable_lens", {"power_dpt": 2.0})
    model.add_instrument("tunable_lens", {"power_dpt": -1.0})
    parts = parts_list(model.state, model.catalog)
    assert parts.to_order == ()
    (row,) = parts.not_to_order
    assert (row.quantity, row.elements) == (2, (0, 1, 2, 3))
    assert row.description == "Tunable lens, -2 to 3 dpt"


def _behind_a_16x_objective(power_dpt: float) -> OpticalModel:
    """The ETL in front of Nikon's 16x/0.8 W (a patent's lenses), 920 nm, filling NA 0.6."""
    model = OpticalModel(empty=True)
    model.set_field_value(0, "wavelength_nm", 920.0)
    settings = {"power_dpt": power_dpt, "diameter_mm": 22.0, "air_mm": 3.0, "wavelength_nm": 920.0}
    model.add_instrument("tunable_lens", settings, 20.0)
    objective = model.make_lens("NIKON-CFI75-LWD16XW-JP2005189732-EX1", vendor="Other")
    objective.z = 40.0
    model.append_element(objective)
    last = len(model.state.elements) - 1
    assemblies.flip_lens(model.state, last)  # the sample behind it
    media.set_gap_medium(model.state, last, "WATER")
    model.state.elements[last].is_stop = False
    model.state.fields_fill_stop = False
    model.set_field_value(0, "diameter_mm", 15.0)
    return model


def test_refocusing_a_16x_objective_by_200_um_adds_noticeable_spherical_aberration():
    """As at the microscope (Rob): an objective is corrected for parallel light. Theory for an
    aplanat refocused by dz: W040 = n dz sin^4 / 8, and the RMS is W040 / (6 sqrt 5)."""
    focus_mm, rms_waves, spherical_waves = [], [], []
    for power_dpt in (0.0, 1.0):
        model = _behind_a_16x_objective(power_dpt)
        model.autofocus(criterion="wavefront")
        state = model.state
        focus_mm.append(state.image_z - state.elements[-1].back_z)
        result = model.compute_zernike()
        rms_waves.append(result.rms_waves)
        spherical_waves.append(abs(result.coefficients_waves[10]))
    shift_mm = focus_mm[0] - focus_mm[1]
    assert shift_mm == pytest.approx(0.21, abs=0.01)
    index, sine = 1.3275, 0.6 / 1.3275
    theory_waves = index * shift_mm * sine**4 / 8.0 / 0.92e-3 / (6.0 * math.sqrt(5.0))
    assert rms_waves[0] < 0.02  # sharp with no power: a Strehl ratio above 0.98
    assert rms_waves[1] == pytest.approx(theory_waves, rel=0.2)
    assert rms_waves[1] > 0.0745  # the Marechal limit, a Strehl ratio of 0.8
    assert spherical_waves[1] > 0.95 * rms_waves[1]  # and it is spherical aberration


def test_turning_it_round_keeps_the_coating_and_the_stop_on_their_own_lens():
    model = OpticalModel(empty=True)
    model.add_instrument("tunable_lens", {"power_dpt": 2.0}, 20.0)
    cover, liquid = model.state.elements
    cover.coating, liquid.is_stop = "Thorlabs A", True
    ids = {each.part_number: each.element_id for each in (cover, liquid)}
    model.set_instrument_inputs(0, {"facing": tunable_lens.MEMBRANE_LAST})
    liquid, cover = model.state.elements
    assert (liquid.part_number, cover.part_number) == ("ETL liquid lens", "ETL cover window")
    assert cover.coating == "Thorlabs A" and not cover.is_stop
    assert liquid.coating != "Thorlabs A" and liquid.is_stop
    assert {each.part_number: each.element_id for each in (cover, liquid)} == ids


def test_the_limits_of_a_new_part_are_ones_the_window_can_show():
    inputs = tunable_lens.new_part_inputs(
        {"min_power_dpt": 1000.0 / 350.0, "max_power_dpt": 1000.0 / 195.0, "diameter_mm": 10.0}
    )
    assert (inputs["min_power_dpt"], inputs["max_power_dpt"]) == (2.86, 5.13)
    assert inputs["power_dpt"] == 2.86
    assert tunable_lens.part_name(inputs) == "ETL Ø10 2.86 to 5.13 dpt"


def test_a_refusal_gives_the_limits_as_focal_lengths_too():
    with pytest.raises(ValueError, match=r"-500 mm through no power to f = 333.3 mm.*not 3.0004"):
        tunable_lens.build(inputs_with(power_dpt=3.0004))


def test_a_power_at_a_limit_stays_at_it_when_the_limit_is_rounded():
    inputs = tunable_lens.new_part_inputs({"max_power_dpt": 5.004, "power_dpt": 5.004})
    assert inputs["power_dpt"] == inputs["max_power_dpt"] == 5.0


def test_the_ends_of_the_range_shown_on_the_bar_are_allowed():
    inputs = inputs_with(min_power_dpt=-1.23456, max_power_dpt=2.34551)
    limits = tunable_lens.input_limits(inputs)["power_dpt"]
    assert limits == (-1.234, 2.345)
    for power_dpt in limits:
        tunable_lens.build({**inputs, "power_dpt": power_dpt})
    assert tunable_lens.input_limits(inputs_with())["power_dpt"] == (-2.0, 3.0)
