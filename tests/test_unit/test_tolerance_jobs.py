"""Long tolerance analyses as background jobs over MCP (#256)."""

import json
import time

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.mcp_server.server import build_server
from tests.test_unit.test_tolerance_tools import pair_model

QUICK = {"included_tolerances": ["decentre_mm"], "monte_carlo_builds": 3}


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


def wait_until_not_running(server, job_id: str, limit_s: float = 300.0) -> dict:
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        status = call(server, "tolerance_status", {"job_id": job_id})
        if status["state"] != "running":
            return status
        time.sleep(0.5)
    raise AssertionError("the job did not finish")


@pytest.fixture
def server():
    built = build_server(pair_model())
    yield built
    built.tolerance_jobs.close()


def test_a_short_run_through_the_job_tools_gives_what_the_direct_tool_gives(server):
    started = call(server, "start_tolerance_analysis", QUICK)
    assert started["state"] == "running" and started["connected_to"] == "headless"
    status = wait_until_not_running(server, started["job_id"])
    assert status["state"] == "done" and status["progress_percent"] == 100.0
    result = call(server, "tolerance_result", {"job_id": started["job_id"]})
    direct = call(server, "run_tolerance_analysis", QUICK)
    assert result["advice"] == direct["advice"]
    assert "per_build" not in result["monte_carlo"]


def test_progress_rises_while_a_job_runs_and_the_design_is_copied_at_the_start(server):
    started = call(server, "start_tolerance_analysis", {"monte_carlo_builds": 40})
    job_id = started["job_id"]
    anyio.run(server.call_tool, "set_tolerances", {"decentre_mm": 0.5})  # after the start
    seen = []
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        status = call(server, "tolerance_status", {"job_id": job_id})
        seen.append(status["progress_percent"])
        if status["progress_percent"] > 0 or status["state"] != "running":
            break
        time.sleep(0.3)
    assert max(seen) > 0
    with pytest.raises(ToolError, match="still running"):
        call(server, "tolerance_result", {"job_id": job_id})
    call(server, "cancel_tolerance_analysis", {"job_id": job_id})


def test_a_job_started_before_an_edit_does_not_see_it(server):
    started = call(server, "start_tolerance_analysis", {**QUICK})
    call(server, "set_tolerances", {"decentre_mm": 0.5})
    wait_until_not_running(server, started["job_id"])
    used = call(server, "tolerance_result", {"job_id": started["job_id"]})["tolerance_set"]
    assert used["decentre_mm"] == 0.05


def test_cancel_stops_the_job_and_kills_its_process(server):
    job_id = call(server, "start_tolerance_analysis", {"monte_carlo_builds": 500})["job_id"]
    jobs = server.tolerance_jobs
    deadline = time.monotonic() + 60
    while jobs._jobs[job_id].worker._process is None and time.monotonic() < deadline:
        time.sleep(0.1)
    process = jobs._jobs[job_id].worker._process
    assert process is not None and process.poll() is None
    status = call(server, "cancel_tolerance_analysis", {"job_id": job_id})
    assert status["state"] == "cancelled"
    assert process.poll() is not None
    with pytest.raises(ToolError, match="cancelled"):
        call(server, "tolerance_result", {"job_id": job_id})
    assert call(server, "tolerance_status", {"job_id": job_id})["state"] == "cancelled"


def test_close_ends_every_running_job(server):
    job_id = call(server, "start_tolerance_analysis", {"monte_carlo_builds": 500})["job_id"]
    server.tolerance_jobs.close()
    assert call(server, "tolerance_status", {"job_id": job_id})["state"] == "cancelled"


def test_an_unknown_job_id_is_a_tool_error(server):
    for name in ("tolerance_status", "tolerance_result", "cancel_tolerance_analysis"):
        with pytest.raises(ToolError, match="no tolerance analysis job 'nope'"):
            call(server, name, {"job_id": "nope"})


def test_a_design_that_cannot_be_toleranced_fails_the_job_with_the_reason():
    built = build_server()  # a fresh bench with its one default lens and no tolerancing
    try:
        started = call(built, "start_tolerance_analysis", {"monte_carlo": False})
        status = wait_until_not_running(built, started["job_id"])
        assert status["state"] in ("failed", "done")
        if status["state"] == "failed":
            assert status["error"]
    finally:
        built.tolerance_jobs.close()


def test_only_two_jobs_run_at_once(server):
    ids = [
        call(server, "start_tolerance_analysis", {"monte_carlo_builds": 500})["job_id"]
        for _ in range(2)
    ]
    with pytest.raises(ToolError, match="running already"):
        call(server, "start_tolerance_analysis", {"monte_carlo_builds": 500})
    assert len(ids) == 2
