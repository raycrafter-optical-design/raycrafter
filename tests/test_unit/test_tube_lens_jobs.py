"""The search for a tube lens (#593) as agents use it: a background job over MCP, whose designs
``load_project`` opens."""

import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.control.tube_lens_jobs import TubeLensJobs
from raycrafter.control.tube_lens_worker import request_from_plain
from raycrafter.core.model import OpticalModel
from raycrafter.core.tube_lens_request import TubeLensRequest, checked
from raycrafter.mcp_server.server import build_server
from raycrafter.mcp_server.tube_lens_tools import TUBE_LENS_TOOL_NAMES

ASKED = {
    "focal_length_mm": 200.0,
    "beam_diameter_mm": 20.0,
    "field_deg": 3.0,
    "wavelengths_nm": [920.0, 980.0, 1040.0],
    "most_lenses": 1,
    "suppliers": ["Thorlabs"],
    "designs": 1,
    "as_built": False,
}


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


@pytest.fixture
def server():
    built = build_server(OpticalModel(empty=True))
    yield built
    built.tube_lens_jobs.close()
    built.gap_search_jobs.close()
    built.tolerance_jobs.close()


def wait_until_not_running(server, job_id: str) -> dict:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        status = call(server, "tube_lens_search_status", {"job_id": job_id})
        if status["state"] != "running":
            return status
        time.sleep(0.3)
    raise AssertionError("the job did not finish")


def test_the_tools_are_published_with_descriptions_that_stand_alone(server):
    tools = {tool.name: tool for tool in anyio.run(server.list_tools)}
    assert set(TUBE_LENS_TOOL_NAMES) <= set(tools)
    start = tools["start_tube_lens_search"]
    for word in ("focal_length_mm", "beam_diameter_mm", "field_deg", "load_project", "job_id"):
        assert word in start.description
    needed = start.input_schema["required"]
    assert sorted(needed) == ["beam_diameter_mm", "field_deg", "focal_length_mm", "wavelengths_nm"]


def test_a_request_goes_to_the_worker_and_back_unchanged():
    request = checked(TubeLensRequest(200.0, 20.0, 3.0, (920.0, 980.0), leave_out=("47319",)))
    assert request_from_plain(json.loads(json.dumps(asdict(request)))) == request


def test_a_job_finds_designs_that_load_project_opens(server, tmp_path):
    started = call(server, "start_tube_lens_search", {**ASKED, "save_folder": str(tmp_path)})
    assert started["state"] == "running"
    status = wait_until_not_running(server, started["job_id"])
    assert status["state"] == "done", status
    result = call(server, "tube_lens_search_result", {"job_id": started["job_id"]})
    (design,) = result["designs"]
    assert design["name"] == "ACT508-200-B (turned round)"
    assert result["single_achromat"]["name"] == design["name"]
    assert result["bought_lens"]["name"] == "Thorlabs TL200-2P2"
    assert any("One lens" in sentence for sentence in result["covered"])
    assert design["project_file"].startswith(str(tmp_path))
    opened = call(server, "load_project", {"file_path": design["project_file"]})
    assert [element["part_number"] for element in opened["elements"]] == ["ACT508-200-B"]


def test_the_temporary_folder_goes_with_the_server_but_not_a_design_saved_again(
    monkeypatch, tmp_path
):
    """A window's Save writes to the file it opened: that work must outlast the server."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    server = build_server(OpticalModel(empty=True))
    assert not list(tmp_path.glob("raycrafter_tube_lens_*"))  # made for the first search only
    started = call(server, "start_tube_lens_search", ASKED)
    status = wait_until_not_running(server, started["job_id"])
    assert status["state"] == "done", status
    result = call(server, "tube_lens_search_result", {"job_id": started["job_id"]})
    assert "removed when this server ends" in result["save_note"]
    (design,), bought = result["designs"], result["bought_lens"]
    opened = OpticalModel(empty=True)
    opened.load_project(design["project_file"])
    opened.save_project()
    server.tube_lens_jobs.close()
    left = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert left == [Path(design["project_file"])] and not Path(bought["project_file"]).exists()
    opened.load_project(design["project_file"])


def test_a_search_under_way_when_the_server_ends_leaves_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    jobs = TubeLensJobs()
    job_id = jobs.start(TubeLensRequest(200.0, 20.0, 3.0, (980.0,)))
    while jobs.status(job_id)["doing"] == "Starting":
        time.sleep(0.2)
    process = jobs._jobs[job_id].worker._process
    jobs.close()
    assert process.poll() is not None  # the worker is gone
    assert jobs.status(job_id)["state"] == "cancelled" and list(tmp_path.iterdir()) == []


def test_a_worker_that_dies_is_a_failed_search(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    jobs = TubeLensJobs()
    job_id = jobs.start(TubeLensRequest(200.0, 20.0, 3.0, (980.0,)))
    while jobs.status(job_id)["doing"] == "Starting":
        time.sleep(0.2)
    jobs._jobs[job_id].worker._process.kill()
    deadline = time.monotonic() + 20
    while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.1)
    status = jobs.status(job_id)
    assert status["state"] == "failed"
    assert status["error"] == "The tube lens search process stopped"
    jobs.close()


def test_what_cannot_be_done_is_refused_at_once_or_fails_with_the_reason(server, tmp_path):
    with pytest.raises(ToolError, match="numbers of lenses must be from 1 to 3"):
        call(server, "start_tube_lens_search", {**ASKED, "most_lenses": 5})
    a_file = tmp_path / "notes.txt"
    a_file.touch()
    with pytest.raises(ToolError, match="cannot be saved in"):  # not after the search
        call(server, "start_tube_lens_search", {**ASKED, "save_folder": str(a_file)})
    started = call(server, "start_tube_lens_search", {**ASKED, "beam_diameter_mm": 300.0})
    status = wait_until_not_running(server, started["job_id"])
    assert status["state"] == "failed" and "No lens of" in status["error"]


def test_a_job_can_be_cancelled_and_an_unknown_one_is_an_error(server):
    started = call(server, "start_tube_lens_search", ASKED)
    finishing = call(server, "finish_tube_lens_search", {"job_id": started["job_id"]})
    assert finishing["state"] == "running"
    cancelled = call(server, "cancel_tube_lens_search", {"job_id": started["job_id"]})
    assert cancelled["state"] == "cancelled"
    with pytest.raises(ToolError, match="no tube lens search job .nothing."):
        call(server, "tube_lens_search_status", {"job_id": "nothing"})
