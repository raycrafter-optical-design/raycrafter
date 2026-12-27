"""Turning a microscope objective's correction collar (``core.correction_collar``): what moves, what is
refused, and the ways to do it (undo, scripts, the saved file)."""

import pytest

from raycrafter import Bench
from raycrafter.core import correction_collar, examples
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState
from raycrafter.lenscatalog import cousa
from tests.return_pass_benches import tools_for_empty_bench

OBJECTIVE = 5  # in the example, behind its two galvo mirrors


@pytest.fixture
def state() -> OpticalState:
    return examples.two_photon_cousa()


def places(state: OpticalState) -> list[float]:
    return [element.z for element in state.elements] + [state.image_z]


def test_the_front_half_moves_and_the_sample_stays(state):
    before, lens = places(state), state.elements[OBJECTIVE]
    working_distance_mm = state.elements[OBJECTIVE + 1].z - lens.back_z
    correction_collar.set_cover_glass(state, OBJECTIVE, 1.0)
    grown_mm = cousa.gap_for_cover_glass_mm(1.0) - cousa.gap_for_cover_glass_mm(0.17)
    assert places(state) == pytest.approx(before)
    assert state.elements[OBJECTIVE + 1].z - lens.back_z == pytest.approx(
        working_distance_mm - grown_mm
    )
    assert correction_collar.cover_glass_mm(lens) == 1.0
    assert correction_collar.setting_text(lens) == "collar at 1.00 mm of cover glass (gap 5.993 mm)"


def test_a_locked_gap_carries_the_sample_along(state):
    before = places(state)
    state.elements[OBJECTIVE].locked_to_next = True
    correction_collar.set_gap(state, OBJECTIVE, 6.0)
    grown_mm = 6.0 - cousa.gap_for_cover_glass_mm(0.17)
    after = places(state)
    assert after[: OBJECTIVE + 1] == pytest.approx(before[: OBJECTIVE + 1])
    assert after[OBJECTIVE + 1 :] == pytest.approx([z + grown_mm for z in before[OBJECTIVE + 1 :]])


def test_turned_round_the_back_half_still_stays():
    model = OpticalModel()
    model.state = OpticalState()
    model.add_lens(cousa.PART_NUMBER)
    lens = model.state.elements[0]
    lens.flipped = True
    model.state.source_gap_locked = False
    model.state.image_z = 200.0
    back_z = lens.back_z
    correction_collar.set_gap(model.state, 0, 6.0)
    assert model.state.elements[0].back_z == pytest.approx(back_z)
    with pytest.raises(ValueError, match="turned round"):
        correction_collar.best_setting(model.state, 0)


def test_refusals_change_nothing(state):
    before = places(state)
    for wrong_gap_mm in (5.3, 6.1):
        with pytest.raises(ValueError, match="5.4 to 6.0"):
            correction_collar.set_gap(state, OBJECTIVE, wrong_gap_mm)
    with pytest.raises(ValueError, match="marked for 0 to 1 mm"):
        correction_collar.set_cover_glass(state, OBJECTIVE, 1.2)
    with pytest.raises(ValueError, match="no correction collar"):
        correction_collar.set_gap(state, 0, 5.6)
    glass = state.elements[OBJECTIVE + 1]
    glass.z = state.elements[OBJECTIVE].back_z + 0.1
    with pytest.raises(ValueError, match="touch what is behind"):
        correction_collar.set_gap(state, OBJECTIVE, 6.0)
    glass.z = before[OBJECTIVE + 1]
    assert places(state) == before
    assert correction_collar.cover_glass_mm(state.elements[OBJECTIVE]) == 0.17


def test_the_best_setting_needs_light_that_focuses(state):
    state.elements = state.elements[:OBJECTIVE] + state.elements[OBJECTIVE + 1 :]
    with pytest.raises(ValueError, match="no correction collar"):
        correction_collar.best_setting(state, OBJECTIVE)


def test_a_collar_at_its_best_stays(state):
    gap_mm = correction_collar.collar_gap_mm(state.elements[OBJECTIVE])
    setting = correction_collar.set_for_bench(state, OBJECTIVE)
    assert setting.is_as_it_was
    assert correction_collar.collar_gap_mm(state.elements[OBJECTIVE]) == gap_mm


@pytest.mark.xfail(strict=True, reason="#599: the galvo example finds another collar setting")
def test_set_for_bench_keeps_the_depth_in_the_water(state):
    state.elements[OBJECTIVE + 1] = OpticalModel.make_window(
        12.0, 0.5, "N-BK7", "Uncoated", state.elements[OBJECTIVE + 1].z
    )
    state.elements[OBJECTIVE + 1].medium_after = "SEAWATER"
    state.image_z = state.elements[OBJECTIVE + 1].back_z + 0.35
    setting = correction_collar.set_for_bench(state, OBJECTIVE)
    assert setting.gap_mm == pytest.approx(5.77, abs=0.01)
    assert setting.rms_waves < setting.rms_before_waves
    assert state.image_z - state.elements[OBJECTIVE + 1].back_z == pytest.approx(0.35)
    # Looked for again from there, nothing is left to do
    again = correction_collar.best_setting(state, OBJECTIVE)
    assert again.is_as_it_was
    assert again.refocus_mm == pytest.approx(0.0, abs=1e-4)


def test_undo_and_the_saved_file(tmp_path):
    model = OpticalModel()
    model.state = examples.two_photon_cousa()
    model.record_undo_step()
    model.set_collar(OBJECTIVE, cover_glass_mm=0.5)
    model.record_undo_step()
    model.save_project(tmp_path / "collar.raycrafter")
    model.undo()
    assert correction_collar.cover_glass_mm(model.state.elements[OBJECTIVE]) == 0.17
    other = OpticalModel()
    other.load_project(tmp_path / "collar.raycrafter")
    assert correction_collar.cover_glass_mm(other.state.elements[OBJECTIVE]) == 0.5


def test_a_lens_met_twice_is_turned_once():
    tools = tools_for_empty_bench()
    tools.add_lens(cousa.PART_NUMBER)
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, 40.0)
    tools.send_light_back(1)
    tools.set_correction_collar(0, gap_mm=5.9)
    gaps_mm = [
        correction_collar.collar_gap_mm(element)
        for element in tools.model.state.elements
        if correction_collar.has_collar(element)
    ]
    assert gaps_mm == [5.9, 5.9]
    with pytest.raises(ValueError, match="sent back"):
        tools.set_correction_collar(0, for_bench=True)


def test_from_a_script():
    bench = Bench(empty=True)
    bench.add_lens(cousa.PART_NUMBER)
    bench.set_correction_collar(0, gap_mm=5.8)
    assert bench.elements[0].correction_collar["gap_mm"] == 5.8
    assert bench.elements[0].correction_collar["cover_glass_mm"] == pytest.approx(0.57, abs=0.01)
    with pytest.raises(ValueError, match="Give one of"):
        bench.set_correction_collar(0, gap_mm=5.8, for_bench=True)
