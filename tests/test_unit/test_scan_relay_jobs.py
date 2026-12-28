"""The search for a scan lens and a tube lens together (#593) as agents use it: a background job
over MCP. The jobs themselves are the tube lens search's (``test_tube_lens_jobs``)."""

import json
from dataclasses import asdict

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.control import scan_relay_worker
from raycrafter.control.tube_lens_worker import answer_search, request_from_plain
from raycrafter.core.model import OpticalModel
from raycrafter.core.relay_request import RelayRequest, checked_relay
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.mcp_server.scan_relay_tools import SCAN_RELAY_TOOL_NAMES
from raycrafter.mcp_server.server import build_server
from tests.small_relay_table import small_relay_catalog

ASKED = {"back_aperture_mm": 20.0, "scan_focal_mm": [48.0, 50.0], "as_built": False}


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


@pytest.fixture
def server():
    built = build_server(OpticalModel(empty=True))
    yield built
    built.scan_relay_jobs.close()
    built.scan_lens_jobs.close()
    built.tube_lens_jobs.close()
    built.gap_search_jobs.close()
    built.tolerance_jobs.close()


def test_the_tools_are_there_and_say_what_to_ask(server):
    tools = {tool.name: tool for tool in anyio.run(server.list_tools)}
    assert set(SCAN_RELAY_TOOL_NAMES) <= set(tools)
    start = tools["start_scan_relay_search"]
    for word in ("back_aperture_mm", "scanner", "least_mirror_room_mm", "load_project", "job_id"):
        assert word in start.description


def test_a_request_goes_to_the_worker_and_back_unchanged():
    asked = RelayRequest(back_aperture_mm=20.0, scan_focal_mm=(40.0, 50.0))
    for request in (asked, checked_relay(asked)):
        plain = json.loads(json.dumps(asdict(request)))
        assert request_from_plain(plain, RelayRequest) == request


def test_what_cannot_be_done_is_refused_at_once(server):
    with pytest.raises(ToolError, match="back aperture"):
        call(server, "start_scan_relay_search", {})
    with pytest.raises(ToolError, match="from 3 to 6"):
        call(server, "start_scan_relay_search", {**ASKED, "most_lenses": 7})
    with pytest.raises(ToolError, match="no scan relay search job .nothing."):
        call(server, "scan_relay_search_status", {"job_id": "nothing"})


def test_a_job_can_be_ended_early_or_cancelled(server):
    started = call(server, "start_scan_relay_search", ASKED)
    named = {"job_id": started["job_id"]}
    assert call(server, "finish_scan_relay_search", named)["state"] == "running"
    assert call(server, "cancel_scan_relay_search", named)["state"] == "cancelled"


def test_the_worker_saves_a_design_with_its_scanner(tmp_path, server):
    """As the worker answers, in this process and with few lenses."""

    def find(request, **told):
        return find_scan_relays(request, small_relay_catalog(), **told)

    asked = RelayRequest(
        back_aperture_mm=20.0, scan_focal_mm=48.0, most_lenses=4, designs=1, as_built=False
    )
    replies = open(tmp_path / "replies", "w")  # noqa: SIM115
    answer = answer_search(
        {
            "request": json.loads(json.dumps(asdict(asked))),
            "stop_file": str(tmp_path / "stop"),
            "save_folder": str(tmp_path / "found"),
            "is_temporary": False,
        },
        replies,
        RelayRequest,
        find,
    )
    replies.close()
    (design,) = answer["result"]["designs"]
    assert design["lenses"] == 4 and design["scan_lens_count"] == 2
    assert design["light"].startswith("At the back aperture")
    opened = call(server, "load_project", {"file_path": design["project_file"]})
    # The scanner first: at one wavelength, five angles; the fixed beams beside it
    assert len(opened["elements"]) == 6 and len(opened["fields"]) == 5
    assert opened["elements"][-1]["sine_condition"]
    named = json.dumps(call(server, "list_designs", {}))
    assert all(name in named for name in design["bench_designs"])
    assert design["bench_designs"][0].startswith("CRS 8 kHz")
    assert design["bench_objective"]["focal_length_mm"] == 15.0
    fixed = call(server, "choose_design", {"name": design["bench_designs"][1]})
    assert len(fixed["elements"]) == 5 and len(fixed["fields"]) == 9
    assert callable(scan_relay_worker.serve)
