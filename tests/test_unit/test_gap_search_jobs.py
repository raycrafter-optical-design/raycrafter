"""The search for the best gaps (#593) as agents and scripts use it: a background job over MCP, the
tool that sets what it found, and ``Bench.optimise_gaps``."""

import json
import time

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter import Bench
from raycrafter.control.gap_search_jobs import GapSearchJobs
from raycrafter.core.design_request import DesignRequest
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import state_to_dict
from raycrafter.mcp_server.server import build_server


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


def expander_model() -> OpticalModel:
    """Ideal lenses of f = 50 and 150 mm, 180 mm apart: a 3x expander at 200 mm."""
    model = OpticalModel(empty=True)
    for focal_length_mm, z in ((50.0, 100.0), (150.0, 280.0)):
        model.insert_element(model.make_paraxial_lens(focal_length_mm, z))
    return model


@pytest.fixture
def server():
    built = build_server(expander_model())
    yield built
    built.gap_search_jobs.close()
    built.tolerance_jobs.close()


def wait_until_not_running(server, job_id: str) -> dict:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        status = call(server, "gap_search_status", {"job_id": job_id})
        if status["state"] != "running":
            return status
        time.sleep(0.2)
    raise AssertionError("the job did not finish")


def test_a_job_finds_the_gap_and_another_tool_sets_it(server):
    asked = {"task": "expand", "gaps": [0], "magnification": 3.0}
    started = call(server, "start_gap_search", asked)
    assert started["state"] == "running" and started["connected_to"] == "headless"
    assert wait_until_not_running(server, started["job_id"])["state"] == "done"
    result = call(server, "gap_search_result", {"job_id": started["job_id"]})
    assert result["improved"] and result["notes"] == []
    assert result["gaps"][0]["after_mm"] == pytest.approx(200.0, abs=1e-3)
    assert all(target["met"] for target in result["after"]["targets"])
    assert call(server, "get_design", {})["elements"][0]["gap_after_mm"] == pytest.approx(180.0)

    to_set = {name: result[name] for name in ("task", "gaps", "design")}
    design = call(server, "apply_optimised_gaps", to_set)
    assert design["elements"][0]["gap_after_mm"] == pytest.approx(200.0, abs=1e-3)
    with pytest.raises(ToolError, match="has changed since"):
        call(server, "apply_optimised_gaps", to_set)
    assert call(server, "get_design", {}) == design  # nothing was changed by the refusal
    with pytest.raises(ToolError, match="A gap needs after_mm"):
        call(
            server,
            "apply_optimised_gaps",
            {"task": "expand", "gaps": [{"element": 0, "before_mm": 1.0}], "design": ""},
        )


def test_what_cannot_be_done_is_refused_at_once(server):
    call(server, "lock_gap", {"element": 0})
    with pytest.raises(ToolError, match="This gap is locked"):
        call(server, "start_gap_search", {"task": "expand", "gaps": [0]})


def test_cancel_stops_the_job_and_kills_its_process(server):
    job_id = call(server, "start_gap_search", {"task": "expand", "gaps": [0]})["job_id"]
    jobs = server.gap_search_jobs
    deadline = time.monotonic() + 60
    while jobs._jobs[job_id].worker._process is None and time.monotonic() < deadline:
        time.sleep(0.05)
    process = jobs._jobs[job_id].worker._process
    assert process is not None
    assert call(server, "cancel_gap_search", {"job_id": job_id})["state"] == "cancelled"
    assert process.poll() is not None
    with pytest.raises(ToolError, match="cancelled"):
        call(server, "gap_search_result", {"job_id": job_id})


def test_a_job_whose_process_is_killed_has_failed(server):
    job_id = call(server, "start_gap_search", {"task": "expand", "gaps": [0]})["job_id"]
    worker = server.gap_search_jobs._jobs[job_id].worker
    deadline = time.monotonic() + 60
    while worker._process is None and time.monotonic() < deadline:
        time.sleep(0.05)
    worker._process.kill()
    status = wait_until_not_running(server, job_id)
    assert status["state"] == "failed" and "gap search process stopped" in status["error"]


def test_an_unknown_job_id_is_a_tool_error(server):
    with pytest.raises(ToolError, match="no gap search job 'nope'"):
        call(server, "gap_search_status", {"job_id": "nope"})


def test_bench_can_ask_without_applying_and_stop():
    bench = Bench(empty=True)
    for focal_length_mm in (50.0, 150.0):
        bench.add_paraxial_lens(focal_length_mm)
    first_gap_mm = bench.elements[0].gap_after_mm
    result = bench.optimise_gaps("expand", [bench.elements[0].id], 3.0, apply=False)
    assert result.changes[0].after_mm == pytest.approx(200.0, abs=1e-3)
    assert bench.elements[0].gap_after_mm == first_gap_mm
    stopped = bench.optimise_gaps("expand", [0], 3.0, stop=lambda: True)
    assert stopped.stopped and not stopped.improved
    assert bench.elements[0].gap_after_mm == first_gap_mm


def test_a_worker_stands_by_between_jobs_until_it_is_let_go():
    """A window keeps one ready while it is open; agents' jobs each start their own."""
    state = Bench(empty=True)
    for focal_length_mm in (50.0, 150.0):
        state.add_paraxial_lens(focal_length_mm)
    data, request = state_to_dict(state._state()), DesignRequest("expand", (0,), 3.0)
    jobs = GapSearchJobs()

    def run() -> dict:
        job_id = jobs.start(data, request)
        while jobs.status(job_id)["state"] == "running":
            time.sleep(0.05)
        return jobs.result(job_id)

    first = run()
    assert jobs._ready is None  # none was asked for
    jobs.keep_ready()
    process = jobs._ready._process
    jobs.keep_ready()  # one is enough
    assert jobs._ready._process is process
    assert run() == first and jobs._ready._process is process
    process.kill()  # if it is lost, a job starts one of its own
    process.wait(10.0)
    assert run() == first
    process = jobs._ready._process
    assert process.poll() is None
    jobs.let_go()
    assert process.poll() is not None and jobs._ready is None
    jobs.keep_ready()
    process = jobs._ready._process
    jobs.close()
    assert process.poll() is not None


def test_a_worker_that_stands_by_ends_if_raycrafter_is_killed():
    """Which closes the pipe to it, perhaps while it is still loading the optics."""
    jobs = GapSearchJobs()
    jobs.keep_ready()
    process = jobs._ready._process
    process.stdin.close()
    process.wait(60.0)
    jobs.close()
