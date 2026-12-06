"""Long tolerance analyses as background jobs over MCP (#256)."""

import json
import time

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.control.tolerance_jobs import ToleranceJobs
from raycrafter.control.tolerance_report_view import NO_REPORT_MESSAGE
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import state_to_dict
from raycrafter.mcp_server.server import build_server
from raycrafter.worker_process import WorkerProcess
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


def test_a_job_cancelled_before_its_process_started_does_not_run_on():
    # Cancelled at once, its process may not have been started yet, so ``cancel`` finds none
    # to kill: the job's own thread must not then run the analysis to the end.
    jobs = ToleranceJobs()
    try:
        job_id = jobs.start(state_to_dict(pair_model().state), monte_carlo=True)
        jobs.cancel(job_id)
        worker = jobs._jobs[job_id].worker
        deadline = time.monotonic() + 60
        while worker._process is not None and time.monotonic() < deadline:
            time.sleep(0.1)  # a process started meanwhile is stopped at its first news
        assert worker._process is None
        assert jobs.status(job_id)["state"] == "cancelled"
    finally:
        jobs.close()


def test_a_reply_that_makes_no_sense_fails_the_job(monkeypatch):
    def broken_exchange(self, request, timeout_s=None, on_progress=None):
        raise json.JSONDecodeError("Expecting value", "garbage", 0)

    monkeypatch.setattr(WorkerProcess, "exchange", broken_exchange)
    jobs = ToleranceJobs()
    job_id = jobs.start({}, monte_carlo=False)
    deadline = time.monotonic() + 10
    while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    status = jobs.status(job_id)
    assert status["state"] == "failed" and "Expecting value" in status["error"]


def test_an_unknown_job_id_is_a_tool_error(server):
    for name in ("tolerance_status", "tolerance_result", "cancel_tolerance_analysis"):
        with pytest.raises(ToolError, match="no tolerance analysis job 'nope'"):
            call(server, name, {"job_id": "nope"})


def test_a_design_that_cannot_be_toleranced_fails_the_job_with_the_reason():
    built = build_server(OpticalModel(add_default_lens=False))  # no lens: nothing to tolerance
    try:
        started = call(built, "start_tolerance_analysis", {"monte_carlo": False})
        status = wait_until_not_running(built, started["job_id"])
        assert status["state"] == "failed"
        assert "lens" in status["error"]
        with pytest.raises(ToolError, match="failed"):
            call(built, "tolerance_result", {"job_id": started["job_id"]})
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


class _WindowLink:
    """A stand-in for the link to an open window: it answers ``get_state`` alone."""

    def __init__(self, state_data: dict) -> None:
        self.state_data = state_data

    def call(self, tool_name: str, arguments: dict) -> dict:
        assert tool_name == "get_state"
        return self.state_data


def test_with_a_window_open_the_job_analyses_the_window_design():
    window_model = pair_model()
    DesignTools(window_model).set_tolerances(decentre_mm=0.07)
    built = build_server(pair_model(), link_client=_WindowLink(state_to_dict(window_model.state)))
    try:
        started = call(built, "start_tolerance_analysis", QUICK)
        assert started["connected_to"] == "window"
        wait_until_not_running(built, started["job_id"])
        used = call(built, "tolerance_result", {"job_id": started["job_id"]})["tolerance_set"]
        assert used["decentre_mm"] == 0.07  # the window's, not the server's own bench's 0.05
        assert used["included_tolerances"] == ["decentre_mm"]  # the run's own arguments apply
    finally:
        built.tolerance_jobs.close()


def test_without_a_window_the_open_report_is_the_latest_finished_job(server):
    """#295: get_open_tolerance_report answers from the jobs, and flags a changed design."""
    assert call(server, "get_open_tolerance_report", {}) == {
        "connected_to": "headless",
        "report_open": False,
        "message": NO_REPORT_MESSAGE,
    }
    started = call(server, "start_tolerance_analysis", {**QUICK, "include_builds": True})
    wait_until_not_running(server, started["job_id"])
    job_result = call(server, "tolerance_result", {"job_id": started["job_id"]})

    answer = call(server, "get_open_tolerance_report", {})
    assert answer["report_open"] is True and answer["stale"] is False
    assert answer["source"] == f"background job {started['job_id']}"
    assert answer["result"]["advice"] == job_result["advice"]
    assert "per_build" not in answer["result"]["monte_carlo"]  # not asked for
    kept = call(server, "get_open_tolerance_report", {"include_builds": True})
    assert kept["result"]["monte_carlo"]["per_build"] == job_result["monte_carlo"]["per_build"]

    anyio.run(server.call_tool, "set_gap", {"element": 0, "gap_mm": 150.0})
    changed = call(server, "get_open_tolerance_report", {})
    assert changed["stale"] is True and "lenses" in changed["stale_reason"]
