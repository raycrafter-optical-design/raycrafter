"""The search for a scan lens (#593) as agents use it: a background job over MCP. The jobs
themselves are the tube lens search's (``test_tube_lens_jobs``)."""

import json
import time
from dataclasses import asdict

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.control.tube_lens_worker import request_from_plain
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_lens_request import ScanLensRequest, checked_scan
from raycrafter.mcp_server.scan_lens_tools import SCAN_LENS_TOOL_NAMES
from raycrafter.mcp_server.server import build_server

ASKED = {"focal_length_mm": 50.0, "most_lenses": 2, "designs": 1, "as_built": False}


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


@pytest.fixture
def server():
    built = build_server(OpticalModel(empty=True))
    yield built
    built.scan_lens_jobs.close()
    built.tube_lens_jobs.close()
    built.gap_search_jobs.close()
    built.tolerance_jobs.close()


def test_only_the_focal_length_is_needed_and_the_description_says_what_to_ask(server):
    tools = {tool.name: tool for tool in anyio.run(server.list_tools)}
    assert set(SCAN_LENS_TOOL_NAMES) <= set(tools)
    start = tools["start_scan_lens_search"]
    assert start.input_schema["required"] == ["focal_length_mm"]
    for word in ("scanner", "field_deg", "least_mirror_room_mm", "load_project", "job_id"):
        assert word in start.description


def test_a_request_goes_to_the_worker_and_back_unchanged():
    for request in (ScanLensRequest(50.0), checked_scan(ScanLensRequest(50.0))):
        plain = json.loads(json.dumps(asdict(request)))
        assert request_from_plain(plain, ScanLensRequest) == request


def test_a_job_finds_a_design_that_load_project_opens(server, tmp_path):
    started = call(server, "start_scan_lens_search", {**ASKED, "save_folder": str(tmp_path)})
    deadline = time.monotonic() + 240
    status = started
    while status["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.5)
        status = call(server, "scan_lens_search_status", {"job_id": started["job_id"]})
    assert status["state"] == "done", status
    result = call(server, "scan_lens_search_result", {"job_id": started["job_id"]})
    design, *_for_together = result["designs"]
    assert design["lenses"] == 2 and design["field"].startswith("The field is")
    assert result["achromat_pair"]["scan"]["evenness"] < 0.9
    opened = call(server, "load_project", {"file_path": design["project_file"]})
    assert len(opened["elements"]) == 3  # the scan mirror too
    fixed = call(server, "choose_design", {"name": design["bench_designs"][1]})
    assert len(fixed["elements"]) == 2


def test_what_cannot_be_done_is_refused_at_once(server):
    with pytest.raises(ToolError, match="from 2 to 5"):
        call(server, "start_scan_lens_search", {**ASKED, "most_lenses": 6})
    with pytest.raises(ToolError, match="No scanner"):
        call(server, "start_scan_lens_search", {**ASKED, "scanner": "none such"})
    with pytest.raises(ToolError, match="no scan lens search job .nothing."):
        call(server, "scan_lens_search_status", {"job_id": "nothing"})


def test_a_job_can_be_cancelled(server):
    started = call(server, "start_scan_lens_search", ASKED)
    assert (
        call(server, "finish_scan_lens_search", {"job_id": started["job_id"]})["state"] == "running"
    )
    cancelled = call(server, "cancel_scan_lens_search", {"job_id": started["job_id"]})
    assert cancelled["state"] == "cancelled"
