"""Tolerancing for scripts and agents: the tools, ``Bench`` and the link (#252)."""

import json

import pytest

from raycrafter import Bench
from raycrafter.control.link import LinkServer
from raycrafter.control.tool_names import (
    BACKGROUND_TOOL_NAMES,
    EDITING_TOOL_NAMES,
    LINK_ONLY_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
    TOOL_NAMES,
)
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.tolerance_set import ToleranceSet


def pair_model() -> OpticalModel:
    """Two AC254-100-A back to back, beams at 0 and 2 deg (``test_tolerance_analyses``)."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A")
    bench.add_lens("AC254-100-A", front_z_mm=140.0)
    bench.flip_lens(1)
    bench.set_field(0, diameter_mm=8.0, wavelength_nm=633.0)
    bench.add_field(angle_deg=2.0)
    bench.select_field(0)
    bench.autofocus()
    model = OpticalModel(empty=True)
    model.state = bench.state()
    return model


def test_the_tools_are_offered_where_they_belong():
    assert {"set_tolerances", "set_element_tolerances"} <= set(EDITING_TOOL_NAMES)
    slow = {"run_tolerance_analysis", "evaluate_errors", "write_tolerance_report"}
    assert slow <= set(READ_ONLY_TOOL_NAMES) and slow <= set(BACKGROUND_TOOL_NAMES)
    assert "get_tolerances" in READ_ONLY_TOOL_NAMES


def test_an_agent_reads_and_changes_the_saved_tolerance_set():
    tools = DesignTools(pair_model())
    first = tools.get_tolerances()
    assert first["decentre_mm"] == 0.15 and "Thorlabs" in first["vendors"]
    assert "decentre_y_mm" in first["error_kinds"]
    changed = tools.set_tolerances(tilt_deg=0.1, compensator_gaps=[0])
    assert changed["tilt_deg"] == 0.1 and changed["compensator_gaps"] == [0]
    lens_id = tools.model.state.elements[1].element_id
    own = tools.set_element_tolerances(lens_id, wedge_deg=0.2)
    assert own["lenses"][1]["wedge_deg"] == 0.2
    with pytest.raises(ValueError, match="at least 0"):
        tools.set_element_tolerances(0, decentre_mm=-1)


def test_an_agent_picks_a_mount_for_the_design_or_for_one_run():
    tools = DesignTools(pair_model())
    first = tools.get_tolerances()
    assert first["mount"] == "thorlabs_parts"
    kinds = {
        text.split(":")[0] for each in first["mounts"].values() for text in each["basis"].values()
    }
    assert kinds == {"stated", "derived", "judged"}
    edmund = first["vendors"]["Edmund Optics"]["singlet"]
    assert "beam_deviation_deg" in edmund and "wedge_deg" not in edmund
    data = tools.run_tolerance_analysis(
        monte_carlo=False, included_tolerances=["gap_mm"], mount="custom_machined"
    )
    assert data["tolerance_set"]["mount"] == "custom_machined"
    assert tools.get_tolerances()["mount"] == "thorlabs_parts"  # the saved set is as it was
    assert tools.set_tolerances(mount="custom_machined")["gap_mm"] == 0.05


def test_a_run_may_change_its_inputs_without_changing_the_saved_set():
    tools = DesignTools(pair_model())
    saved = tools.model.state.tolerances
    data = tools.run_tolerance_analysis(
        monte_carlo=False,
        included_tolerances=["tilt_deg"],
        element_tolerances={"1": {"tilt_deg": 0.5}},
    )
    json.dumps(data)
    assert tools.model.state.tolerances is saved and saved == ToleranceSet()
    assert data["tolerance_set"]["included_tolerances"] == ["tilt_deg"]
    assert data["tolerance_set"]["lenses"][1]["tilt_deg"] == 0.5
    assert {row["error"] for row in data["sensitivity"]} == {"tilt_x_deg", "tilt_y_deg"}
    assert data["monte_carlo"] is None and data["advice"]["from_monte_carlo"] is False


def test_the_builds_of_a_monte_carlo_are_left_out_unless_asked_for():
    tools = DesignTools(pair_model())
    short = tools.run_tolerance_analysis(included_tolerances=["decentre_mm"], monte_carlo_builds=3)
    assert "per_build" not in short["monte_carlo"] and short["monte_carlo"]["builds"] == 3
    full = tools.run_tolerance_analysis(
        included_tolerances=["decentre_mm"], monte_carlo_builds=3, include_builds=True
    )
    assert len(full["monte_carlo"]["per_build"]["worst_strehl"]) == 3


def test_what_if_takes_elements_as_text_keys():
    tools = DesignTools(pair_model())
    answer = tools.evaluate_errors({"0": {"decentre_y_mm": 0.08, "tilt_x_deg": 1.0}}, [])
    assert answer["worst_strehl_change"] < 0.0 and answer["compensator_gaps"] == []
    with pytest.raises(ValueError, match="Unknown build errors"):
        tools.evaluate_errors({"0": {"spin_deg": 1.0}})


def test_the_report_is_written_where_asked(tmp_path):
    tools = DesignTools(pair_model())
    with pytest.raises(ValueError, match=".html"):
        tools.write_tolerance_report(str(tmp_path / "report.pdf"))
    tools.set_tolerances(included_tolerances=["tilt_deg"])
    written = tools.write_tolerance_report(str(tmp_path / "report.html"), "Pair", False)
    assert (tmp_path / "report.html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert written["advice"]["quality"] in ("excellent", "good", "fair", "poor")


def test_a_bench_runs_the_analysis_and_what_if(tmp_path):
    bench = Bench(empty=True)
    bench._tools.model.state = pair_model().state  # the pair, headless
    bench.set_element_tolerances(0, tilt_deg=0.3)
    assert bench.tolerances()["lenses"][0]["tilt_deg"] == 0.3
    assert bench.set_tolerances(mount="custom_machined")["mount"] == "custom_machined"
    result = bench.tolerance_analysis(monte_carlo=False, included_tolerances=["tilt_deg"])
    assert result.ranked()[0].term.element_index in (0, 1)
    assert bench.tolerance_advice(result).from_monte_carlo is False
    assert bench.what_if({1: {"decentre_x_mm": 0.1}})["build"]["worst_strehl"] > 0.0
    path = bench.write_tolerance_report(tmp_path / "pair.html", result, "Pair")
    assert "Pair" in path.read_text(encoding="utf-8")


def test_a_connected_bench_changes_the_windows_tolerance_set(tmp_path):
    tools = DesignTools(pair_model())

    def handler(tool_name, arguments):
        assert tool_name in TOOL_NAMES + LINK_ONLY_TOOL_NAMES
        return getattr(tools, tool_name)(**arguments)

    server = LinkServer(handler, tmp_path / "agent_link.json")
    server.start()
    try:
        bench = Bench.connect(tmp_path / "agent_link.json")
        bench.set_tolerances(decentre_mm=0.02, seed=9)
        assert tools.model.state.tolerances.decentre_mm == 0.02
        assert bench.tolerances()["seed"] == 9
        answer = bench.what_if({0: {"tilt_y_deg": 0.5}}, [])
        assert answer["worst_strehl_change"] < 0.0
    finally:
        server.stop()
