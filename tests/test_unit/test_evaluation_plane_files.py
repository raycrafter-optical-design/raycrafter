"""The evaluation plane in project files, undo, Bench and the agent tools (#245)."""

import json

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import EDITING_TOOL_NAMES, DesignTools
from raycrafter.core import examples
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import (
    FORMAT_VERSION,
    ProjectFileError,
    load_project,
    project_to_dict,
    save_project,
)
from raycrafter.core.state import state_from_dict, state_to_dict


def separated(model: OpticalModel, z_mm: float) -> OpticalModel:
    model.set_evaluation_plane(z_mm)
    return model


def focused_model() -> OpticalModel:
    model = OpticalModel()
    model.autofocus()
    return model


# ----------------------------------------------------------------------------- files


def test_a_project_keeps_the_plane_separate_and_its_z(tmp_path):
    model = separated(focused_model(), 250.0)
    path = tmp_path / "plane.raycrafter"
    save_project(model.state, path)
    loaded = load_project(path)
    assert loaded.evaluation_plane_separate and loaded.evaluation_z == 250.0
    model.couple_evaluation_plane()  # coupled, the z is kept for next time
    save_project(model.state, path)
    loaded = load_project(path)
    assert not loaded.evaluation_plane_separate and loaded.evaluation_z == 250.0


def test_an_older_file_evaluates_at_the_image_plane(tmp_path):
    data = project_to_dict(focused_model().state)
    assert data["format_version"] == FORMAT_VERSION >= 26
    data["format_version"] = 25
    del data["evaluation_plane_separate"], data["evaluation_z_mm"], data["tolerances"]
    path = tmp_path / "old.raycrafter"
    path.write_text(json.dumps(data))
    loaded = load_project(path)
    assert not loaded.evaluation_plane_separate and loaded.evaluation_z is None


def test_a_separate_plane_without_a_z_is_refused(tmp_path):
    data = project_to_dict(focused_model().state)
    data["evaluation_plane_separate"] = True
    path = tmp_path / "bad.raycrafter"
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match="evaluation_z_mm is null"):
        load_project(path)


def test_the_state_crosses_to_another_process():
    model = separated(focused_model(), 250.0)
    again = state_from_dict(json.loads(json.dumps(state_to_dict(model.state))))
    assert again == model.state and again.evaluation_z == 250.0


def test_undo_takes_the_plane_back():
    model = focused_model()
    model.record_undo_step()
    model.set_evaluation_plane(250.0)
    model.record_undo_step()
    model.couple_evaluation_plane()
    model.record_undo_step()
    model.undo()
    assert model.evaluation_z() == 250.0
    model.undo()
    assert model.evaluation_z() is None


# ----------------------------------------------------------------------------- scripting


def test_bench_reads_the_plane_from_a_project_and_evaluates_at_both_planes(tmp_path):
    """What the Zemax comparison of the evaluation repo does (#245, stage 5)."""
    model = OpticalModel(add_default_lens=False)
    model.state = examples.scan_relay()
    intermediate_z = model.move_evaluation_plane_to_nearest_focus()
    path = tmp_path / "relay.raycrafter"
    save_project(model.state, path)

    bench = Bench.from_project(path)
    assert bench.evaluation_plane == pytest.approx(intermediate_z)
    at_plane = [spot.rms_radius for spot in bench.spots()]
    chief_at_plane = bench.summary().chief_ray_image_mm  # the summary follows the plane (#282)
    bench.evaluation_plane = None
    at_image = [spot.rms_radius for spot in bench.spots()]
    assert bench.summary().chief_ray_image_mm != chief_at_plane
    assert not np.allclose(at_plane, at_image)
    bench.evaluation_plane = intermediate_z
    assert [spot.rms_radius for spot in bench.spots()] == at_plane
    # The analyses there say what the light is doing at the intermediate image.
    assert bench.field_curvature().unavailable_reason == ""
    assert bench.mtf().unavailable_reason == ""


def test_bench_refuses_a_plane_inside_a_lens():
    bench = Bench()
    lens = bench.elements[0]
    with pytest.raises(ValueError, match="inside"):
        bench.evaluation_plane = 0.5 * (lens.front_z_mm + lens.back_z_mm)
    assert bench.evaluation_plane is None


def test_bench_separates_again_where_it_was():
    bench = Bench()
    bench.autofocus()
    bench.evaluation_plane = 250.0
    bench.evaluation_plane = None
    assert bench.separate_evaluation_plane() == 250.0


def test_the_agent_tools_show_and_set_the_plane():
    tools = DesignTools(focused_model())
    assert {"set_evaluation_plane", "couple_evaluation_plane"} <= set(EDITING_TOOL_NAMES)
    plane = tools.get_design()["evaluation_plane"]
    assert plane == {"separate": False, "z_mm": None, "chosen_z_mm": None}
    plane = tools.set_evaluation_plane(250.0)["evaluation_plane"]
    assert plane == {"separate": True, "z_mm": 250.0, "chosen_z_mm": 250.0}
    mtf_there = tools.get_mtf()
    plane = tools.couple_evaluation_plane()["evaluation_plane"]
    assert plane["separate"] is False and plane["chosen_z_mm"] == 250.0
    assert tools.get_mtf() != mtf_there


def test_a_zmx_file_leaves_the_plane_out_and_says_so():
    from raycrafter.core.zmx_left_out import left_out_of_zmx

    model = focused_model()
    assert not any("evaluation plane" in part for part in left_out_of_zmx(model.state))
    model.set_evaluation_plane(250.0)
    assert any("evaluation plane" in part for part in left_out_of_zmx(model.state))
