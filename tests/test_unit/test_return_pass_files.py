"""A design with a return pass (#588) kept, copied and handed on: project files, the JSON form for
other processes, undo, named designs, and ZMX; and the ``Bench`` side."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import project_file, return_pass
from raycrafter.core.analysis import trace_fast
from raycrafter.core.element_drawing import mirror_tag_text
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import ProjectFileError
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.report.ray_diagram_figures import draw_ray_diagram
from tests.return_pass_benches import (
    check_exact,
    double_pass_bench,
    positions,
    snapshot,
    tools_for_empty_bench,
)

FIRST, MIRROR, FIRST_AGAIN = 1, 3, 5  # in ``double_pass_bench``


def spot_um(state) -> float:
    model = OpticalModel(empty=True)
    model.state = copy.deepcopy(state)
    return 1e3 * model.trace_fast().spot.rms_radius


@pytest.fixture
def saved(tmp_path):
    """A design with a return pass, its project file, and that file's contents."""
    tools = double_pass_bench()
    tools.set_back_aperture(FIRST_AGAIN)
    path = tmp_path / "double_pass.raycrafter"
    tools.model.save_project(str(path))
    return tools, path, json.loads(path.read_text(encoding="utf-8"))


def write(path, data) -> str:
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_a_project_file_keeps_the_return_pass(saved):
    tools, path, data = saved
    assert data["return_passes"] == [{"mirror": MIRROR, "element_count": 2}]
    opened = OpticalModel(empty=True)
    assert opened.load_project(str(path)) == []
    check_exact(opened.state)
    assert positions(opened.state) == positions(tools.model.state)
    assert opened.state.elements[FIRST_AGAIN].is_back_aperture
    before = positions(opened.state)
    opened.set_gap(FIRST, 50.0)  # it still follows
    assert positions(opened.state)[FIRST_AGAIN] != before[FIRST_AGAIN]
    check_exact(opened.state)


@pytest.mark.parametrize("tilt_deg", [0.0, 20.0])
def test_a_window_met_twice_does_not_release_the_return_pass_on_opening(tmp_path, tilt_deg):
    """A file keeps no way round for a window, so the way back must not either."""
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.add_window()
    tools.set_plate_tilt(1, tilt_deg)
    tools.add_mirror(incidence_deg=0.0)
    tools.send_light_back(2)
    path = str(tmp_path / "window.raycrafter")
    tools.model.save_project(path)
    opened = OpticalModel(empty=True)
    assert opened.load_project(path) == []
    assert [each.element_count for each in opened.state.return_passes] == [2]
    check_exact(opened.state)


def test_other_designs_are_written_as_before(saved, tmp_path):
    """An older RayCrafter refuses a key it does not know, so only a design that needs it has it."""
    tools, _path, _data = saved
    tools.release_return_pass()
    path = tmp_path / "released.raycrafter"
    tools.model.save_project(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "return_passes" not in data
    opened = OpticalModel(empty=True)
    opened.load_project(str(path))
    assert opened.state.return_passes == []


def test_an_older_raycrafter_says_to_update(saved, monkeypatch):
    _tools, path, _data = saved
    keys = [key for key in project_file.TOP_LEVEL_KEYS if key != "return_passes"]
    monkeypatch.setattr(project_file, "TOP_LEVEL_KEYS", keys)
    monkeypatch.delitem(project_file.ADDED_DESIGN_KEYS, "return_passes")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["written_by"] = "RayCrafter 99.0.0"
    with pytest.raises(ProjectFileError, match="(?s)return_passes.*update RayCrafter"):
        OpticalModel(empty=True).load_project(write(path, data))


def test_a_file_changed_by_hand_opens_with_ordinary_elements_and_says_so(saved):
    _tools, path, data = saved
    data["elements"][FIRST_AGAIN]["flipped"] = not data["elements"][FIRST_AGAIN]["flipped"]
    opened = OpticalModel(empty=True)
    notes = opened.load_project(write(path, data))
    assert len(notes) == 1 and "return pass was released" in notes[0]
    assert opened.state.return_passes == [] and len(opened.state.elements) == 7


@pytest.mark.parametrize(
    "entry",
    [
        {},
        [1],
        [{"mirror": 3}],
        [{"mirror": "3", "element_count": 2}],
        [{"mirror": 30, "element_count": 2}],
        [{"mirror": 3, "element_count": 2}] * 2,
    ],
)
def test_a_return_pass_that_makes_no_sense_is_refused(saved, entry):
    _tools, path, data = saved
    data["return_passes"] = entry
    with pytest.raises(ProjectFileError, match="return_passes"):
        OpticalModel(empty=True).load_project(write(path, data))


@pytest.mark.parametrize("count", [0, -1, 3, 4, 90])
def test_a_wrong_count_releases_it(saved, count):
    _tools, path, data = saved
    data["return_passes"][0]["element_count"] = count
    opened = OpticalModel(empty=True)
    notes = opened.load_project(write(path, data))
    assert "return pass was released" in notes[0]
    assert opened.state.return_passes == []


def test_the_json_form_for_other_processes():
    state = double_pass_bench().model.state
    again = state_from_dict(json.loads(json.dumps(state_to_dict(state))))
    assert again == state
    check_exact(again)


def test_undo_and_redo_take_the_rule_with_them():
    tools = double_pass_bench()
    model = tools.model
    model.record_undo_step()
    before = snapshot(copy.deepcopy(model.state))
    tools.release_return_pass()
    model.record_undo_step()
    model.undo()
    assert snapshot(model.state) == before
    check_exact(model.state)
    model.redo()
    assert model.state.return_passes == []


def test_named_designs_keep_their_own():
    tools = double_pass_bench()
    tools.save_design("Double pass")
    tools.release_return_pass()
    tools.save_design("Released")
    tools.choose_design("Double pass")
    check_exact(tools.model.state)
    assert len(tools.model.state.return_passes) == 1
    tools.choose_design("Released")
    assert tools.model.state.return_passes == []


def test_a_zmx_file_has_the_light_go_back_and_says_what_it_lost(tmp_path):
    tools = double_pass_bench()
    path = str(tmp_path / "double_pass.zmx")
    left_out = tools.save_zmx(path)["left_out"]
    assert any(each.startswith("the link between the two passes") for each in left_out)
    opened = OpticalModel(empty=True)
    opened.load_zmx(path)
    assert opened.state.return_passes == []
    assert [each.name for each in opened.state.lenses] == [
        each.name for each in tools.model.state.lenses
    ]
    # (an iris in front of every lens comes back as where the beams start)
    np.testing.assert_allclose(
        np.diff(positions(opened.state)[-6:]), np.diff(positions(tools.model.state)[-6:]), atol=1e-6
    )
    assert spot_um(opened.state) == pytest.approx(spot_um(tools.model.state), rel=1e-4)
    # The rule can be given again: they are the mirror images of the first pass
    opened.state.return_passes = [return_pass.ReturnPass(opened.state.elements[-4].element_id, 2)]
    assert return_pass.difference(opened.state) is None


def test_a_step_file_holds_each_part_once(tmp_path):
    pytest.importorskip("OCP")
    tools = double_pass_bench()
    tools.insert_mirror(positions(tools.model.state)[2] - 15.0, turn_deg=90.0)
    export = tools.save_step(str(tmp_path / "double_pass.step"))
    # Three lenses, two of them met twice (a doublet is two solids); a fold met twice, the mirror
    doublets_and_singlets = [lens.surface_count - 1 for lens in tools.model.state.lenses]
    met_once = sum(doublets_and_singlets[:2]) + doublets_and_singlets[-1]
    assert (export["solid_count"], export["mirror_count"]) == (met_once, 2)


def test_the_bench_of_a_script():
    bench = Bench(empty=True)
    lens = bench.add_lens("AC254-100-A")
    mirror = bench.add_mirror(incidence_deg=0.0)
    made = bench.send_light_back(mirror.id, lens.id)
    assert (made.mirror_index, made.first_pass_indices, made.return_indices) == (1, [0], [2])
    assert bench.return_passes == [made]
    again = bench.elements[2]
    assert again.return_of == lens.id and bench.elements[0].return_of is None
    # An id names one meeting: the edit is of the part, and the ids stay
    bench.move_element_to(again.id, again.front_z_mm + 4.0)
    assert bench.elements[0].front_z_mm == pytest.approx(lens.front_z_mm - 4.0)
    assert [each.id for each in bench.elements] == [lens.id, mirror.id, again.id]
    bench.release_return_pass()
    assert bench.return_passes == []


def test_the_report_drawing_calls_the_mirror_that_sends_the_light_back_so():
    state = double_pass_bench().model.state
    figure = draw_ray_diagram(state, trace_fast(state))
    texts = [text.get_text() for text in figure.axes[0].texts]
    assert "return mirror" in texts
    assert not any(text.startswith("fold, to") for text in texts)


def test_a_flat_mirror_at_incidence_zero_is_not_tagged_as_a_fold():
    mirror = OpticalModel().make_mirror(50.0, incidence_deg=0.0)
    assert mirror_tag_text(mirror) == "mirror, light back"
