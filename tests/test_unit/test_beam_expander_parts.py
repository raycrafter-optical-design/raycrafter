"""Bought beam expanders (#628), Thorlabs' GBE series: two fitted groups placed as one instrument with a focus."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import beam_expander_parts, instruments, part_focus, parts_list, return_pass
from raycrafter.core.box_shells import box_shell
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.element_drawing import black_box_stamp
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.state import BeamField
from raycrafter.lenscatalog import vendors, whitebox
from tests.beam_expander_rays import SHARES, ZEMAX_RAYS

PART = "GBE02-B"
SETTINGS = [
    pytest.param(part, *setting, id=f"{part}-{setting[0]:.0f}nm")
    for part, settings in ZEMAX_RAYS.items()
    for setting in settings
]
# Length and diameter (mm) of each housing, from Thorlabs' STEP files
SIZES_MM = {
    "GBE02": (52.0, 30.5),
    "GBE03": (85.5, 45.0),
    "GBE05": (85.5, 45.0),
    "GBE10": (135.0, 45.0),
    "GBE15": (202.0, 55.88),
    "GBE20": (267.0, 55.88),
}


def bench(
    wavelength_nm: float | None = None, focus_mm: float = 0.0, part: str = PART
) -> OpticalModel:
    """The part alone, with the maker's beam (at its design wavelength if none is given)."""
    model = OpticalModel(empty=True)
    diameter_mm = beam_expander_parts.BEAM_MM[part[:5]]
    wavelength_nm = wavelength_nm or beam_expander_parts.PARTS[part].design_nm
    model.state.fields = [BeamField(diameter_mm=diameter_mm, wavelength_nm=wavelength_nm)]
    model.add_instrument("beam_expander", {"part": part, "focus_mm": focus_mm})
    return model


def test_every_expander_of_the_series_is_there_with_its_rays():
    assert tuple(beam_expander_parts.PARTS) == whitebox.EXPANDER_NAMES == tuple(ZEMAX_RAYS)


@pytest.mark.parametrize("part, wavelength_nm, focus_mm, heights_mm, slopes", SETTINGS)
def test_it_sends_rays_where_zemax_does_at_each_of_the_makers_settings(
    part, wavelength_nm, focus_mm, heights_mm, slopes
):
    state = bench(wavelength_nm, focus_mm, part).state
    state.image_z = state.elements[-1].back_z
    optic = build_optic(state)
    pupil_y = np.array(SHARES)
    trace_rays(optic, launch_rays(state, state.fields[0], optic, 0.0 * pupil_y, pupil_y))

    assert np.asarray(optic.surfaces.y[-1], dtype=float) == pytest.approx(heights_mm, abs=2e-6)
    assert np.asarray(optic.surfaces.M[-1], dtype=float) == pytest.approx(slopes, abs=1e-8)


@pytest.mark.parametrize("part", beam_expander_parts.PARTS)
def test_its_range_is_that_of_both_its_groups(part):
    low_nm, high_nm = beam_expander_parts.RANGES_NM[part[-1]]
    for name in whitebox.expander_groups(f"Thorlabs {part}"):
        assert whitebox.group_entry(name).coating_range_nm == pytest.approx((low_nm, high_nm))
    assert f"{low_nm:.0f}\u2013{high_nm:.0f} nm" in beam_expander_parts.part_label(part)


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
        model.set_instrument_inputs(0, {"focus_mm": 6.0})


@pytest.mark.parametrize("part, wavelength_nm, focus_mm, heights_mm, slopes", SETTINGS)
def test_the_focus_that_makes_light_parallel_is_near_the_makers(
    part, wavelength_nm, focus_mm, heights_mm, slopes
):
    """Within what turns the edge of the beam by 0.05 mrad: how the maker judged it is not known."""
    output_group = whitebox.group_entry(whitebox.expander_groups(f"Thorlabs {part}")[1])
    slope_per_mm = heights_mm[-1] / output_group.focal_length**2
    found_mm = beam_expander_parts.collimating_focus_mm(part, wavelength_nm)
    assert found_mm == pytest.approx(focus_mm, abs=5e-5 / slope_per_mm)


@pytest.mark.parametrize("part", beam_expander_parts.PARTS)
def test_its_focus_limits_make_the_whole_range_parallel(part):
    low_mm, high_mm = beam_expander_parts.PARTS[part].focus_limits_mm
    for wavelength_nm in np.linspace(*beam_expander_parts.RANGES_NM[part[-1]], 5):
        focus_mm = beam_expander_parts.collimating_focus_mm(part, wavelength_nm)
        assert low_mm + 0.2 < focus_mm < high_mm - 0.2
    with pytest.raises(ValueError, match=rf"Focus must be from .* for the {part}"):
        beam_expander_parts.build({"part": part, "focus_mm": high_mm + 0.01})


@pytest.mark.parametrize("part", beam_expander_parts.PARTS)
def test_it_can_be_focused_for_any_wavelength_of_its_range(part):
    for wavelength_nm in beam_expander_parts.RANGES_NM[part[-1]]:
        inputs, problem = beam_expander_parts.collimated_inputs(
            {"part": part, "focus_mm": 0.0}, wavelength_nm
        )
        assert inputs["part"] == part and not problem
        beam_expander_parts.build(inputs)  # within its limits
        collimated_mm = beam_expander_parts.collimating_focus_mm(part, wavelength_nm)
        assert inputs["focus_mm"] == pytest.approx(collimated_mm, abs=0.0006)


def behind_a_lens(part: str, focal_length_mm: float) -> OpticalModel:
    """The part 10 mm behind a paraxial lens, not yet focused for its light."""
    model = OpticalModel(empty=True)
    model.state.fields = [
        BeamField(
            diameter_mm=beam_expander_parts.BEAM_MM[part[:5]],
            wavelength_nm=beam_expander_parts.PARTS[part].design_nm,
        )
    ]
    model.insert_element(model.make_paraxial_lens(focal_length_mm, z=100.0))
    model.add_instrument("beam_expander", {"part": part}, front_z=110.0)
    return model


@pytest.mark.parametrize("part", beam_expander_parts.PARTS)
@pytest.mark.parametrize("to_focus_mm", [250.0, -250.0])
def test_it_copes_with_light_of_4_dioptres(part, to_focus_mm):
    """A lens in front makes the beam converge or diverge; focused for it, the light leaves parallel."""
    model = behind_a_lens(part, to_focus_mm + 10.0)
    front_z = model.state.elements[1].z
    found = part_focus.arriving_convergence_per_mm(model.state, 1)
    assert found == pytest.approx(1.0 / (to_focus_mm + 110.0 - front_z), rel=2e-3)

    before_urad = compute_collimation(model.state).divergence_urad
    inputs, problem = part_focus.collimated_inputs(model.state, 1)
    model.set_instrument_inputs(1, inputs)
    assert not problem
    assert to_focus_mm * inputs["focus_mm"] < 0.0  # nearer together for a beam that converges
    # What is left is the lenses' own aberration, as for parallel light (0.04 to 0.4 mrad at the edge)
    after_urad = compute_collimation(model.state).divergence_urad
    assert after_urad < 0.2 * before_urad and after_urad < 200.0


@pytest.mark.parametrize("part", beam_expander_parts.PARTS)
def test_its_limits_cope_with_4_dioptres_over_its_whole_range(part):
    low_mm, high_mm = beam_expander_parts.PARTS[part].focus_limits_mm
    dioptres = beam_expander_parts.LARGEST_DIOPTRES
    for wavelength_nm in np.linspace(*beam_expander_parts.RANGES_NM[part[-1]], 5):
        for convergence_per_mm in (dioptres / 1000.0, -dioptres / 1000.0):
            focus_mm = beam_expander_parts.collimating_focus_mm(
                part, wavelength_nm, convergence_per_mm
            )
            assert low_mm < focus_mm < high_mm


def test_parallel_light_needs_no_other_focus_wherever_the_part_is():
    model = bench(980.0)
    assert part_focus.arriving_convergence_per_mm(model.state, 0) == 0.0
    assert part_focus.collimated_inputs(model.state, 0)[0]["focus_mm"] == pytest.approx(0.112)


def test_a_beam_beyond_its_limits_leaves_it_at_the_limit_and_says_so():
    model = behind_a_lens(PART, 110.0)  # 10 dioptres
    inputs, problem = part_focus.collimated_inputs(model.state, 1)
    smallest_mm = beam_expander_parts.PARTS[PART].focus_limits_mm[0]
    assert inputs["focus_mm"] == smallest_mm
    assert "would need a focus of -" in problem and f"smallest, {smallest_mm:g} mm" in problem


def test_it_says_what_leaves_parallel():
    found = {each.name: each.value for each in instruments.instrument_results(bench().state, 0)}
    assert found["magnification"] == pytest.approx(1.977, abs=1e-3)
    assert found["collimated_wavelength_nm"] == pytest.approx(780.0, abs=2.0)
    names = {each.name for each in beam_expander_parts.results({"part": PART, "focus_mm": 0.4})}
    assert names == {"magnification"}  # so far out, no wavelength of the fit leaves parallel


def test_an_expander_that_brings_two_colours_together_names_both():
    low_nm, high_nm = beam_expander_parts.parallel_wavelengths_nm("GBE02-A", 0.02)
    assert low_nm < beam_expander_parts.PARTS["GBE02-A"].design_nm < high_nm


def test_the_parts_for_a_beam_are_those_fitted_at_its_wavelength():
    assert {part[-1] for part in beam_expander_parts.parts_for([780.0])} == {"B"}
    assert {part[-1] for part in beam_expander_parts.parts_for([640.0])} == {"A", "B"}
    assert beam_expander_parts.parts_for([500.0, 1300.0]) == []


def test_a_beam_outside_the_fit_is_refused_by_the_name_on_the_box():
    with pytest.raises(ValueError, match=rf"Thorlabs {PART} is known only from 620 to 1070 nm"):
        bench(wavelength_nm=555.0)


@pytest.mark.parametrize("part", ["GBE02-A", "GBE05-B", "GBE20-C"])
def test_it_passes_98_percent_by_the_makers_limit_for_its_coating(part):
    result = bench(part=part).compute_transmission()
    assert result.total == pytest.approx(0.995**4)  # one lens and one cemented achromat
    assert any("Thorlabs' limit" in note and "absorbs is not" in note for note in result.notes)


def test_its_transmission_is_not_known_outside_the_coatings_range():
    result = bench(1064.0).compute_transmission()  # fitted there, but coated for 650 to 1050 nm
    assert "outside its range (650 to 1050 nm)" in result.unavailable_reason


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


@pytest.mark.parametrize("part", beam_expander_parts.PARTS)
def test_its_housing_is_the_size_of_the_makers_step_file(part):
    """Its two drawn parts never come apart, at any focus."""
    length_mm, diameter_mm = SIZES_MM[part[:5]]
    for focus_mm in (0.0, *beam_expander_parts.PARTS[part].focus_limits_mm):
        front, back = (box_shell(lens) for lens in bench(None, focus_mm, part).state.elements)
        assert back.back_z - front.front_z == pytest.approx(length_mm + focus_mm, abs=0.03)
        assert 2 * max(front.radius_mm, back.radius_mm) == pytest.approx(diameter_mm)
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


def test_refusals_do_not_ask_to_take_apart_what_cannot_be():
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=780.0)
    bench.add_instrument("beam_expander", 30.0, part="GBE05-B")
    state = bench.state()
    assert "only once" in return_pass.element_problem(state, state.elements[0])
    assert "detach" not in return_pass.element_problem(state, state.elements[0])
