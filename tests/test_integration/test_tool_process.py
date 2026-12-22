"""The worker process that runs an agent's slow analyses on a copy of the window's design."""

import pytest

from raycrafter.control.tool_names import BACKGROUND_TOOL_NAMES, READ_ONLY_TOOL_NAMES
from raycrafter.control.tool_process import ToolProcess, design_snapshot
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel

TIMEOUT_S = 60.0


@pytest.fixture(scope="module")
def tools():
    model = OpticalModel()
    model.autofocus()
    model.add_named_design("as bought", "")
    return DesignTools(model)


@pytest.fixture(scope="module")
def tool_process():
    process = ToolProcess()
    yield process
    process.close()


def test_every_background_tool_only_reads():
    assert set(BACKGROUND_TOOL_NAMES) <= set(READ_ONLY_TOOL_NAMES)


@pytest.mark.parametrize(
    "tool_name, arguments",
    [("get_mtf", {}), ("get_footprint", {"points": 5}), ("compare_designs", {})],
)
def test_the_worker_gives_the_answer_the_window_would(tools, tool_process, tool_name, arguments):
    here = getattr(tools, tool_name)(**arguments)
    there = tool_process.call(tool_name, arguments, design_snapshot(tools.model), TIMEOUT_S)
    assert there == here


def test_an_element_id_means_the_same_in_the_worker(tools, tool_process):
    element = tools.model.state.elements[0].element_id
    result = tool_process.call(
        "get_back_aperture", {"element": element}, design_snapshot(tools.model), TIMEOUT_S
    )
    assert result == tools.get_back_aperture(element=element)


def test_problems_come_back_and_the_worker_carries_on(tools, tool_process):
    design = design_snapshot(tools.model)
    with pytest.raises(ValueError, match="Unknown plot"):
        tool_process.call("get_plot", {"kind": "nonsense"}, design, TIMEOUT_S)
    with pytest.raises(RuntimeError, match="TypeError"):
        tool_process.call("get_mtf", {"nonsense": 1}, design, TIMEOUT_S)
    with pytest.raises(RuntimeError, match="not run in the background"):
        tool_process.call("new_design", {}, design, TIMEOUT_S)
    assert tool_process.call("get_plot", {"kind": "spot_diagram"}, design, TIMEOUT_S)[:4] == (
        b"\x89PNG"
    )


def test_an_analysis_that_takes_too_long_is_given_up(tools, tool_process):
    design = design_snapshot(tools.model)
    with pytest.raises(ValueError, match="did not finish"):
        tool_process.call("get_image_simulation", {"pixels": 1200}, design, 0.5)
    assert tool_process.call("get_mtf", {}, design, TIMEOUT_S) == tools.get_mtf()


def test_a_closed_process_starts_no_more_work(tools):
    process = ToolProcess()
    process.close()
    with pytest.raises(RuntimeError, match="closing"):
        process.call("get_mtf", {}, design_snapshot(tools.model), TIMEOUT_S)
