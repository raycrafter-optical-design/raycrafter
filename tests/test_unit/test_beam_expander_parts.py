"""The GBE02-B beam expander (#628): two fitted groups placed as one instrument with a focus."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter.core import beam_expander_parts, instruments, parts_list
from raycrafter.core.box_shells import box_shell
from raycrafter.core.element_drawing import black_box_stamp
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.state import BeamField
from raycrafter.lenscatalog import vendors, whitebox

PART = "GBE02-B"
# OpticStudio 24.1.3 through Thorlabs' whole file (evaluation repository, designs/blackbox/GBE02-B,
# own_fields_afocal_configurations): wavelength, focus setting (the file's second configuration), and
# for rays at these shares of a 4.25 mm beam radius the height 7.875 mm behind the output group, and
# the slope there.
SHARES = (0.2, 0.4, 0.6, 0.8, 1.0)
ZEMAX = [
    (
        780.0,
        0.0,
        (
            1.676798978682574,
            3.355455378866069,
            5.037879303297951,
            6.726091094792499,
            8.422289584597,
        ),
        (2.259245875e-06, 3.000418982e-06, 1.157633185e-06, -3.303832452e-06, -8.507594949e-06),
    ),
    (
        980.0,
        0.1123716108343,
        (1.674312703737514, 3.350465818037076, 5.030351263547161, 6.715968699110, 8.409492081061),
        (2.728017921e-06, 3.690415322e-06, 1.546653599e-06, -4.072638052e-06, -1.173234984e-05),
    ),
]


def bench(wavelength_nm: float = 780.0, focus_mm: float = 0.0) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.state.fields = [BeamField(diameter_mm=8.5, wavelength_nm=wavelength_nm)]
    model.add_instrument("beam_expander", {"part": PART, "focus_mm": focus_mm})
    return model


@pytest.mark.parametrize("wavelength_nm, focus_mm, heights_mm, slopes", ZEMAX)
def test_it_sends_rays_where_zemax_does_at_both_of_the_makers_settings(
    wavelength_nm, focus_mm, heights_mm, slopes
):
    state = bench(wavelength_nm, focus_mm).state
    state.image_z = state.elements[-1].back_z + 7.875
    optic = build_optic(state)
    pupil_y = np.array(SHARES)
    trace_rays(optic, launch_rays(state, state.fields[0], optic, 0.0 * pupil_y, pupil_y))

    assert np.asarray(optic.surfaces.y[-1], dtype=float) == pytest.approx(heights_mm, abs=1e-6)
    assert np.asarray(optic.surfaces.M[-1], dtype=float) == pytest.approx(slopes, abs=1e-9)


def test_the_focus_changes_only_the_gap_and_what_is_behind_keeps_its_distance():
    model = bench()
    model.insert_element(model.make_paraxial_lens(80.0, z=model.state.elements[1].back_z + 40.0))
    front, back, behind = model.state.elements
    before = (front.z, back.z, behind.z - back.back_z)

    model.set_instrument_inputs(0, {"focus_mm": 0.1})
    front, back, behind = model.state.elements
    assert (front.z, back.z - 0.1, behind.z - back.back_z) == pytest.approx(before)

    with pytest.raises(ValueError, match=PART):
        model.set_gap(0, 30.0)  # the gap inside it is its own
    with pytest.raises(ValueError, match="Focus must be from"):
        model.set_instrument_inputs(0, {"focus_mm": 2.0})


def test_the_focus_that_makes_light_parallel_agrees_with_the_makers():
    for wavelength_nm, focus_mm, *_ in ZEMAX:
        found_mm = beam_expander_parts.collimating_focus_mm(PART, wavelength_nm)
        assert found_mm == pytest.approx(focus_mm, abs=0.0015)
    for wavelength_nm in (621.0, 1069.0):  # the whole range is within the control's limits
        assert abs(beam_expander_parts.collimating_focus_mm(PART, wavelength_nm)) < 0.2

    found = {each.name: each.value for each in instruments.instrument_results(bench().state, 0)}
    assert found["magnification"] == pytest.approx(1.977, abs=1e-3)
    assert found["collimated_wavelength_nm"] == pytest.approx(780.0, abs=2.0)
    names = {each.name for each in beam_expander_parts.results({"part": PART, "focus_mm": 0.4})}
    assert names == {"magnification"}  # so far out, no wavelength of the fit leaves parallel


def test_a_beam_outside_the_fit_is_refused_by_the_name_on_the_box():
    with pytest.raises(ValueError, match=rf"Thorlabs {PART} is known only from 620 to 1070 nm"):
        bench(wavelength_nm=555.0)


def test_it_is_refused_in_water():
    model = OpticalModel(empty=True)
    model.state.fields = [BeamField(diameter_mm=8.5, wavelength_nm=780.0)]
    model.insert_element(model.make_paraxial_lens(100.0, z=30.0))
    model.insert_element(model.make_paraxial_lens(100.0, z=300.0))
    model.set_gap_medium(0, "WATER")
    with pytest.raises(ValueError, match="air"):
        model.add_instrument("beam_expander", {"part": PART}, front_z=100.0)
    assert len(model.state.elements) == 2


def test_its_groups_are_not_offered_as_lenses():
    names = whitebox.expander_groups(f"Thorlabs {PART}")
    listed = {entry.part_number for entry in vendors.load_catalog().values()}
    assert not listed & set(names)
    assert whitebox.expander_of("Thorlabs LSM54-850") is None


@pytest.mark.parametrize("focus_mm", [-0.5, 0.0, 0.5])
def test_its_housing_is_the_size_of_the_makers_step_file(focus_mm):
    """52.0 mm long and 30.5 mm across, in two drawn parts that never come apart."""
    front, back = (box_shell(lens) for lens in bench(focus_mm=focus_mm).state.elements)
    assert back.back_z - front.front_z == pytest.approx(52.02 + focus_mm, abs=0.02)
    assert front.radius_mm == back.radius_mm == 15.25
    assert front.back_z > back.front_z  # the first runs on under the second


def test_its_name_is_on_it_once():
    stamps = [black_box_stamp(lens) for lens in bench().state.elements]
    assert stamps[0] is None
    assert stamps[1].text == PART


def test_it_is_one_part_to_buy():
    model = bench()
    model.add_instrument("beam_expander", {"part": PART})
    bought = parts_list.parts_list(model.state, model.catalog)
    (row,) = bought.to_order
    assert (row.supplier, row.part_number, row.quantity) == ("Thorlabs", PART, 2)
    assert row.elements == (0, 1, 2, 3)
    assert not bought.not_to_order


def test_it_opens_from_a_file_as_it_was_saved(tmp_path):
    model = bench(980.0, 0.1124)
    path = tmp_path / "expander.raycrafter"
    model.save_project(path)
    opened = OpticalModel(empty=True)
    opened.load_project(path)
    assert [lens.black_box for lens in opened.state.elements] == list(
        whitebox.expander_groups(f"Thorlabs {PART}")
    )
    assert instruments.instrument_of(opened.state, 0).inputs == {"part": PART, "focus_mm": 0.1124}
