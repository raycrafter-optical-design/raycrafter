"""The MCP server publishes the agent tools and reports errors as tool errors."""

import functools
import json
import threading
from pathlib import Path

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.control.link import LinkClient
from raycrafter.control.tools import DesignTools
from raycrafter.mcp_server.beam_expander_tools import BEAM_EXPANDER_TOOL_NAMES
from raycrafter.mcp_server.collection_search_tools import COLLECTION_SEARCH_TOOL_NAMES
from raycrafter.mcp_server.collimator_tools import COLLIMATOR_TOOL_NAMES
from raycrafter.mcp_server.imaging_lens_tools import IMAGING_LENS_TOOL_NAMES
from raycrafter.mcp_server.lens_swap_tools import LENS_SWAP_TOOL_NAMES
from raycrafter.mcp_server.scan_lens_tools import SCAN_LENS_TOOL_NAMES
from raycrafter.mcp_server.scan_relay_tools import SCAN_RELAY_TOOL_NAMES
from raycrafter.mcp_server.server import (
    GAP_SEARCH_TOOL_NAMES,
    TOLERANCE_JOB_TOOL_NAMES,
    TOOL_NAMES,
    build_server,
)
from raycrafter.mcp_server.tube_lens_tools import TUBE_LENS_TOOL_NAMES


def test_the_tests_cannot_reach_an_open_window():
    """A server made as these tests make one must not find the user's own window."""
    users_endpoint_path = Path.home() / ".raycrafter" / "agent_link.json"
    assert LinkClient().endpoint_path != users_endpoint_path


def test_every_tool_is_listed_with_a_description():
    tools = anyio.run(build_server().list_tools)
    assert [tool.name for tool in tools] == (
        TOOL_NAMES
        + TOLERANCE_JOB_TOOL_NAMES
        + GAP_SEARCH_TOOL_NAMES
        + LENS_SWAP_TOOL_NAMES
        + COLLECTION_SEARCH_TOOL_NAMES
        + TUBE_LENS_TOOL_NAMES
        + SCAN_LENS_TOOL_NAMES
        + SCAN_RELAY_TOOL_NAMES
        + BEAM_EXPANDER_TOOL_NAMES
        + COLLIMATOR_TOOL_NAMES
        + IMAGING_LENS_TOOL_NAMES
    )
    assert all(tool.description for tool in tools)


def test_calling_a_tool_changes_the_servers_model():
    async def add_lens_then_read_design():
        server = build_server()
        await server.call_tool("add_lens", {"part_number": "AC254-050-A"})
        return await server.call_tool("get_design", {})

    result = anyio.run(add_lens_then_read_design)
    design = json.loads(result.content[0].text)
    assert len(design["elements"]) == 2


def test_a_bad_request_comes_back_as_a_tool_error_with_the_reason():
    async def ask_for_a_missing_field():
        return await build_server().call_tool("select_field", {"field_index": 7})

    with pytest.raises(ToolError, match="There is no field 7"):
        anyio.run(ask_for_a_missing_field)


def test_get_plot_returns_an_image():
    result = anyio.run(build_server().call_tool, "get_plot", {"kind": "spot_diagram"})
    assert result.content[0].type == "image" and result.content[0].mime_type == "image/png"


def test_the_image_simulation_tool_takes_its_settings_and_returns_an_image():
    server = build_server()
    tools = {tool.name: tool for tool in anyio.run(server.list_tools)}
    assert {"picture_path", "width", "pixels"} <= set(
        tools["get_image_simulation"].input_schema["properties"]
    )

    result = anyio.run(server.call_tool, "get_image_simulation", {"pixels": 100})

    assert result.content[0].type == "image" and result.content[0].mime_type == "image/png"
    numbers = json.loads(result.content[1].text)
    assert numbers["pixel_um"] > 0.0
    assert numbers["spots_smaller_than_pixel"] in (True, False)
    assert numbers["connected_to"] in ("window", "headless")
    description = tools["get_image_simulation"].description
    assert "pixel_um" in description and "spots_smaller_than_pixel" in description


def test_the_image_simulation_of_an_older_open_window_is_still_shown():
    """A window of 0.1.8, open while the server is newer, answers with the picture alone."""

    class OldWindow(LinkClient):
        def call(self, tool_name, arguments):
            return b"a png"

    server = build_server(link_client=OldWindow())
    result = anyio.run(server.call_tool, "get_image_simulation", {})
    assert [content.type for content in result.content] == ["image"]


def test_the_eyepiece_view_tool_returns_an_image_of_the_telescopes_view():
    async def view():
        server = build_server()
        await server.call_tool("new_design", {"discard_unsaved": True})
        await server.call_tool(
            "add_instrument",
            {
                "kind": "newtonian",
                "inputs": {"eyepiece": "plossl", "eyepiece_focal_length_mm": 10.0},
            },
        )
        tools = {tool.name: tool for tool in await server.list_tools()}
        properties = set(tools["get_eyepiece_view"].input_schema["properties"])
        return properties, await server.call_tool(
            "get_eyepiece_view", {"target": "jupiter", "pickering": 6}
        )

    properties, result = anyio.run(view)
    assert {"target", "pickering", "zoom"} <= properties
    assert result.content[0].type == "image"


def test_a_phantom_set_over_mcp_is_followed_through_the_design():
    async def set_then_follow():
        server = build_server()
        await server.call_tool("new_design", {"discard_unsaved": True})
        await server.call_tool("add_paraxial_lens", {"focal_length_mm": 20.0, "front_z_mm": 20.0})
        await server.call_tool("set_finite_object", {})
        await server.call_tool("set_source_medium", {"medium": "water"})
        await server.call_tool("set_field_wavelengths", {"wavelengths_nm": [520.0]})
        set_result = await server.call_tool("set_tissue_phantom", {"preset": "ZINTER_2011_LS100"})
        followed = await server.call_tool(
            "get_scattered_collection", {"depths_um": [0.0, 100.0], "photons": 4000}
        )
        return json.loads(set_result.content[0].text), json.loads(followed.content[0].text)

    design, result = anyio.run(set_then_follow)
    assert design["tissue_phantom"]["name"] == "Zinter 2011 l_s 100" and design["warnings"] == []
    assert [each["depth_um"] for each in result["depths"]] == [0.0, 100.0]


# ------------------------------------------------ calls at the same time, no window (#519)


class Held:
    """Stands in for a method: it says when it has begun, and ends when told to."""

    def __init__(self, result):
        self.result = result
        self.begun, self.may_end = threading.Event(), threading.Event()

    def __call__(self, *_args, **_kwargs):
        self.begun.set()
        assert self.may_end.wait(30.0)
        return self.result


def start_tool(server, name, arguments=None):
    """Call a tool from a thread of its own; its text is put in the list returned."""
    answers = []

    def call():
        result = anyio.run(server.call_tool, name, arguments or {})
        answers.append(json.loads(result.content[0].text))

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    return thread, answers


def test_one_tool_at_a_time_uses_the_headless_design(monkeypatch):
    held = Held({"elements": []})
    monkeypatch.setattr(DesignTools, "get_key_planes", lambda _self: held())
    server = build_server()
    first, _answers = start_tool(server, "get_key_planes")
    assert held.begun.wait(30.0)
    second, answers = start_tool(server, "add_lens", {"part_number": "AC254-050-A"})
    second.join(0.5)
    assert second.is_alive()  # it waits for the first
    held.may_end.set()
    first.join(30.0)
    second.join(30.0)
    assert len(answers[0]["elements"]) == 2


def test_a_long_analysis_holds_up_neither_the_design_nor_the_jobs(monkeypatch):
    held = Held({"finished": True})
    seen = []

    def analysis(self, *_args, **_kwargs):
        answer = held()
        seen.append(len(self.model.state.elements))
        return answer

    monkeypatch.setattr(
        DesignTools,
        "run_tolerance_analysis",
        functools.wraps(DesignTools.run_tolerance_analysis)(analysis),
    )
    server = build_server()
    running, answers = start_tool(server, "run_tolerance_analysis")
    assert held.begun.wait(30.0)
    editing, _edited = start_tool(server, "add_lens", {"part_number": "AC254-050-A"})
    editing.join(30.0)
    assert not editing.is_alive()
    with pytest.raises(ToolError, match="no tolerance analysis job"):
        anyio.run(server.call_tool, "tolerance_status", {"job_id": "none"})
    held.may_end.set()
    running.join(30.0)
    assert answers == [{"connected_to": "headless", "finished": True}]
    assert seen == [1]  # the design as it was when the analysis was asked for


def test_job_calls_do_not_wait_for_a_tool_that_uses_the_design(monkeypatch):
    held = Held({"elements": []})
    monkeypatch.setattr(DesignTools, "get_key_planes", lambda _self: held())
    server = build_server()
    using, _answers = start_tool(server, "get_key_planes")
    assert held.begun.wait(30.0)
    for name in ("tolerance_status", "tolerance_result", "cancel_tolerance_analysis"):
        with pytest.raises(ToolError, match="no tolerance analysis job"):
            anyio.run(server.call_tool, name, {"job_id": "none"})
    held.may_end.set()
    using.join(30.0)
