"""The search for a better lens (#593) as agents and scripts use it: a background job over MCP, the
tool that puts a lens on the bench, and ``Bench``."""

import json
import math
import tempfile
import time
from pathlib import Path

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter import Bench
from raycrafter.control.lens_swap_tools import best_so_far_to_plain
from raycrafter.core.design_request import EXPAND
from raycrafter.core.lens_swap_result import BestSoFar
from raycrafter.core.model import OpticalModel
from raycrafter.mcp_server.server import build_server

# Few lenses, so that a whole search takes seconds.
FEW = {"suppliers": ["Thorlabs"], "focal_lengths_mm": [145.0, 155.0]}


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


def expander_bench(bench: Bench) -> Bench:
    bench.add_lens("AC254-050-A")
    bench.add_lens("AC508-150-A")
    bench.set_gap(0, 183.0)
    return bench


@pytest.fixture
def server():
    model = OpticalModel(empty=True)
    for part, z in (("AC254-050-A", 100.0), ("AC508-150-A", 280.0)):
        model.insert_element(model.make_lens(part, z))
    built = build_server(model)
    yield built
    built.lens_swap_jobs.close()
    built.gap_search_jobs.close()
    built.tolerance_jobs.close()


def wait_for(server, job_id: str, until) -> dict:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        status = call(server, "lens_swap_search_status", {"job_id": job_id})
        if until(status):
            return status
        time.sleep(0.2)
    raise AssertionError(f"the job is still {status}")


def test_a_job_finds_lenses_and_another_tool_puts_one_on_the_bench(server):
    before = call(server, "get_design", {})
    asked = {"element": 1, "task": EXPAND, "magnification": 3.0, **FEW}
    started = call(server, "start_lens_swap_search", asked)
    assert started["state"] == "running" and started["connected_to"] == "headless"
    assert (started["task"], started["magnification"]) == (EXPAND, 3.0)
    done = wait_for(server, started["job_id"], lambda status: status["state"] != "running")
    assert done["state"] == "done"
    result = call(server, "lens_swap_search_result", {"job_id": started["job_id"]})
    assert call(server, "get_design", {}) == before
    best = result["designs"][0]
    assert best["part_number"] != "AC508-150-A" and not best["is_present_lens"]
    assert result["better_than_present"] >= 1 and best["rank"] == 1
    assert sum(each["is_present_lens"] and not each["turned_round"]
               for each in result["designs"]) == 1  # fmt: skip
    assert "supplier" in " ".join(result["notes"])  # it says what was left out

    chosen = {
        "element": before["elements"][1]["id"],
        "found_design": best,
        "task": result["task"],
        "design": result["design"],
    }
    with pytest.raises(ToolError, match="found for another element"):
        call(server, "apply_lens_swap", {**chosen, "element": 0})
    assert best["in_words"] and best["gdd_fs2"] > 0.0 and best["discontinued"] is False
    design = call(server, "apply_lens_swap", chosen)
    assert design["elements"][1]["part_number"] == best["part_number"]
    assert design["elements"][0]["gap_after_mm"] == pytest.approx(best["gaps"][0]["after_mm"])
    with pytest.raises(ToolError, match="has changed since"):
        call(server, "apply_lens_swap", chosen)
    with pytest.raises(ToolError, match="The found_design needs flipped"):
        call(server, "apply_lens_swap", {**chosen, "found_design": {
            name: value for name, value in best.items() if name != "flipped"}})  # fmt: skip


def test_finished_early_it_gives_the_best_so_far_and_cancelled_it_leaves_no_process(server):
    asked = {"element": 1, "task": EXPAND, "magnification": 3.0}
    job_id = call(server, "start_lens_swap_search", asked)["job_id"]
    wait_for(server, job_id, lambda status: status["progress_percent"] > 10.0)
    best = call(server, "lens_swap_search_status", {"job_id": job_id})["best_so_far"]
    assert best["name"] and best["supplier"] and best["quality"] > 0.0
    assert best["quality_unit"] == "µrad"
    call(server, "finish_lens_swap_search", {"job_id": job_id})
    assert wait_for(server, job_id, lambda each: each["state"] != "running")["state"] == "done"
    result = call(server, "lens_swap_search_result", {"job_id": job_id})
    assert result["stopped"] and "best so far" in result["notes"][0]
    assert len(result["designs"]) >= 1

    job_id = call(server, "start_lens_swap_search", asked)["job_id"]
    wait_for(server, job_id, lambda status: status["progress_percent"] > 0.0)
    process = server.lens_swap_jobs._jobs[job_id].worker._process
    assert call(server, "cancel_lens_swap_search", {"job_id": job_id})["state"] == "cancelled"
    assert process.poll() is not None
    with pytest.raises(ToolError, match="cancelled"):
        call(server, "lens_swap_search_result", {"job_id": job_id})


def test_the_best_so_far_is_data_from_the_start(server):
    asked = {"element": 1, "task": EXPAND, "magnification": 3.0}
    started = call(server, "start_lens_swap_search", asked)
    assert started["best_so_far"] is None
    call(server, "cancel_lens_swap_search", {"job_id": started["job_id"]})
    nothing = BestSoFar("A", "A", "", False, True, math.nan, "µm", math.inf, 10.0, False, ())
    plain = best_so_far_to_plain(nothing)
    assert (plain["quality"], plain["magnification"], plain["length_mm"]) == (None, None, 10.0)


def test_a_worker_that_dies_or_a_program_that_closes_leaves_nothing(server):
    left_before = set(Path(tempfile.gettempdir()).glob("raycrafter_lens_swap_*"))
    asked = {"element": 1, "task": EXPAND, "magnification": 3.0}
    processes = []
    for _number in range(2):
        job_id = call(server, "start_lens_swap_search", asked)["job_id"]
        worker = server.lens_swap_jobs._jobs[job_id].worker
        deadline = time.monotonic() + 60
        while worker._process is None and time.monotonic() < deadline:
            time.sleep(0.05)
        processes.append(worker._process)
        if len(processes) == 1:
            worker._process.kill()
            status = wait_for(server, job_id, lambda each: each["state"] != "running")
            assert status["state"] == "failed"
            assert "lens swap search process stopped" in status["error"]
    left = Path(tempfile.gettempdir())
    assert set(left.glob("raycrafter_lens_swap_*")) <= left_before  # also if it is killed now
    server.lens_swap_jobs.finish_early(job_id)
    server.lens_swap_jobs.close()
    assert set(left.glob("raycrafter_lens_swap_*")) <= left_before
    assert all(process.poll() is not None for process in processes)


def test_what_cannot_be_done_is_refused_at_once(server):
    with pytest.raises(ToolError, match="Only object points can be relayed"):
        call(server, "start_lens_swap_search", {"element": 1, "task": "relay"})
    call(server, "make_assembly", {"first_element": 0, "last_element": 1})
    with pytest.raises(ToolError, match="part of an assembly"):
        call(server, "start_lens_swap_search", {"element": 1})
    with pytest.raises(ToolError, match="no lens swap search job 'nope'"):
        call(server, "lens_swap_search_status", {"job_id": "nope"})


def test_bench_finds_lenses_and_puts_one_in():
    bench = expander_bench(Bench(empty=True))
    asked = {"magnification": 3.0, "task": EXPAND, "same_kind": True, "suppliers": ["Thorlabs"]}
    found = bench.find_better_lenses(1, focal_lengths_mm=(145.0, 155.0), **asked)
    assert bench.elements[1].part_number == "AC508-150-A"
    best = found.designs[0]
    bench.apply_lens_swap(found, best)
    with pytest.raises(ValueError, match="has changed since"):
        bench.apply_lens_swap(found, best)
    assert bench.elements[1].part_number == best.part_number
    again = bench.optimise_gaps(EXPAND, [0], 3.0, apply=False)
    assert again.before.quality == pytest.approx(best.check.quality)
