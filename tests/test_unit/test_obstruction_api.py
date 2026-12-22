"""Obstructions from Python and for agents (#374): ``Bench``, ``DesignTools`` and the MCP tools."""

import json

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.api import Bench
from raycrafter.control.link import LinkServer
from raycrafter.control.tool_names import EDITING_TOOL_NAMES, LINK_ONLY_TOOL_NAMES, TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.mcp_server.server import build_server

SETTING_NAMES = {
    "shape",
    "diameter_mm",
    "width_mm",
    "height_mm",
    "centre_x_mm",
    "centre_y_mm",
    "vane_count",
    "vane_width_mm",
    "vane_angle_deg",
    "label",
}


@pytest.fixture(params=["headless", "connected"])
def bench(request, tmp_path):
    """A Bench on its own, or one driving a stand-in window (a link serving DesignTools)."""
    if request.param == "headless":
        yield Bench(empty=True)
        return
    tools = DesignTools(OpticalModel(empty=True))

    def handler(tool_name, arguments):
        assert tool_name in TOOL_NAMES + LINK_ONLY_TOOL_NAMES
        return getattr(tools, tool_name)(**arguments)

    endpoint_path = tmp_path / "agent_link.json"
    server = LinkServer(handler, endpoint_path)
    server.start()
    yield Bench.connect(endpoint_path)
    server.stop()


def test_an_obstruction_has_the_agreed_defaults(bench):
    bench.add_paraxial_lens(100.0, front_z_mm=50.0)
    shadow = bench.insert_obstruction(20.0)
    assert (shadow.kind, shadow.index, shadow.front_z_mm) == ("obstruction", 0, 20.0)
    assert (shadow.vane_count, shadow.vane_width_mm, shadow.vane_angle_deg) == (4, 1.0, 45.0)
    assert (shadow.shape, shadow.diameter_mm, shadow.centre_x_mm) == ("round", 3.0, 0.0)
    assert shadow.clear_diameter_mm is None and shadow.surface_range == (1, 1)
    lens = bench.elements[1]
    assert lens.vane_count is None and lens.height_mm is None


def test_set_obstruction_changes_what_is_given_and_leaves_the_rest(bench):
    index = bench.add_obstruction(vane_count=0).index
    changed = bench.set_obstruction(
        index, shape="ellipse", width_mm=6.0, height_mm=4.0, centre_y_mm=1.0, label="O"
    )
    assert (changed.shape, changed.width_mm, changed.height_mm) == ("ellipse", 6.0, 4.0)
    assert (changed.centre_y_mm, changed.vane_count, changed.label) == (1.0, 0, "O")
    with pytest.raises(ValueError, match="vanes"):
        bench.set_obstruction(index, vane_count=20)


def test_the_tools_list_it_and_refuse_what_the_core_refuses():
    for name in ("add_obstruction", "insert_obstruction", "set_obstruction"):
        assert name in EDITING_TOOL_NAMES
    tools = DesignTools(OpticalModel(empty=True))
    design = tools.add_obstruction(vane_count=2)
    element = design["elements"][design["new_element_index"]]
    assert element["type"] == "obstruction" and element["vane_count"] == 2
    tools.add_paraxial_lens(100.0, front_z_mm=300.0)
    with pytest.raises(ValueError, match="not an obstruction"):
        tools.set_obstruction(1, vane_count=1)
    with pytest.raises(ValueError, match="stop"):
        tools.set_stop(0)


def test_the_mcp_server_publishes_the_obstruction_tools():
    server = build_server()
    listed = {tool.name: tool for tool in anyio.run(server.list_tools)}
    for name in ("add_obstruction", "insert_obstruction", "set_obstruction"):
        assert name in listed
        assert SETTING_NAMES <= set(listed[name].input_schema["properties"])
    result = anyio.run(server.call_tool, "insert_obstruction", {"z_mm": 50.0, "vane_count": 3})
    design = json.loads(result.content[0].text)
    assert design["elements"][design["new_element_index"]]["vane_count"] == 3
    with pytest.raises(ToolError, match="shape"):
        anyio.run(server.call_tool, "add_obstruction", {"shape": "star"})
