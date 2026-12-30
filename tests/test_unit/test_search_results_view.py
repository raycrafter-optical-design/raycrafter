"""``get_open_search_results`` (#608): the answer made of what a front end holds, the searches on the
disk, and an MCP server with no window."""

import json
import math
import time
from dataclasses import replace

import anyio
import pytest

from raycrafter import Bench
from raycrafter.control import search_results_view as view
from raycrafter.control.background_jobs import BackgroundJobs
from raycrafter.control.search_results_view import (
    FailedSearch,
    FinishedSearch,
    RunningNow,
    SearchSnapshot,
    describe_open_searches,
    in_order,
    is_another_bench,
)
from raycrafter.control.tolerance_jobs import ToleranceJobs
from raycrafter.control.tool_names import (
    BACKGROUND_TOOL_NAMES,
    EDITING_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
)
from raycrafter.control.tools import DesignTools
from raycrafter.core import search_forms as forms
from raycrafter.core.model import OpticalModel
from raycrafter.core.saved_searches import CANNOT_BE_READ
from raycrafter.core.search_report import SearchProgress
from raycrafter.core.state import state_to_dict
from raycrafter.mcp_server.server import build_server
from tests.test_integration.gui.search_examples import NOTHING, example_report
from tests.test_unit.test_lens_swap import expander
from tests.test_unit.test_past_searches import Program, better, found, tube_values  # noqa: F401

NOW = expander()


def finished(key=forms.TUBE_LENS, at="2026-12-29T10:00:00", report=None, **more) -> FinishedSearch:
    report = report or example_report(forms.TUBE_LENS)
    values = {"focal_mm": 200.0}
    count = len(report.designs)
    return FinishedSearch(
        key, "Tube lens", report.asked, values, at, view.WINDOW, report, count, False, **more
    )


def described(*held, **asked) -> dict:
    """The answer, checked to be valid JSON (no NaN, no infinity)."""
    answer = describe_open_searches(SearchSnapshot(tuple(held)), NOW, **asked)
    return json.loads(json.dumps(answer, allow_nan=False))


def test_the_tool_is_read_only_and_not_run_in_the_background():
    name = "get_open_search_results"
    assert name in READ_ONLY_TOOL_NAMES
    assert name not in BACKGROUND_TOOL_NAMES and name not in EDITING_TOOL_NAMES


def test_with_no_search_it_says_so_and_what_to_do():
    answer = described()
    assert answer["results_open"] is False and answer["message"] == view.NOTHING_YET
    assert (answer["running"], answer["failed"], answer["available"]) == ([], [], [])
    assert "report" not in answer
    assert DesignTools(OpticalModel()).get_open_search_results()["results_open"] is False
    assert Bench(empty=True).open_search_results()["message"] == view.NOTHING_YET


def test_a_report_is_whole_but_for_the_drawings():
    held = finished()
    answer = described(held, designs=["all"])
    report, given = held.report, answer["report"]
    assert answer["results_open"] and answer["values"] == {"focal_mm": 200.0}
    assert [each["key"] for each in given["designs"]] == [each.key for each in report.designs]
    assert [each["title"] for each in given["beside"]] == [each.title for each in report.beside]
    assert given["beside"] and given["summary"] == report.summary
    best, design = given["designs"][0], report.designs[0]
    assert best["name"] == design.name and best["value"] == pytest.approx(design.value, rel=1e-5)
    assert best["parts"][0]["part_number"] == design.parts[0].part_number
    assert best["places"][0] == {"where": design.places[0][0], "value": design.places[0][1]}
    assert {"low", "high", "tie_group", "facts", "adjustments", "advice", "notes", "doubt"} <= set(
        best
    )
    written = json.dumps(answer)
    assert "drawing" not in written and '"curve"' not in written and '"lengths"' not in written
    assert len(described(held, include_curves=True)["report"]["designs"][0]["curve"]["points"]) > 1


def many_designs(count: int):
    """A report of ``count`` designs, with the texts that a real one repeats."""
    report = example_report(forms.TUBE_LENS)
    shared = tuple(f"What holds for every design, number {number}. " * 3 for number in range(4))
    designs = tuple(
        replace(
            report.designs[0],
            key=f"found {number}",
            notes=(*shared, f"Only of {number}. " * 5),
            parts=report.designs[0].parts * 3,
        )
        for number in range(1, count + 1)
    )
    return replace(report, designs=designs, searched=("What was searched. " * 40,) * 4)


def test_the_answer_is_short_and_says_what_it_leaves_out():
    report = many_designs(10)
    held = finished(report=report, selected_design="found 4")
    answer = described(held)
    assert len(json.dumps(answer)) < 20_000
    given = answer["report"]
    in_full = [each["key"] for each in given["designs"] if "parts" in each]
    assert in_full == ["found 1", "found 4"]  # the best, and the one that the user looks at
    assert [each["key"] for each in given["designs"]] == [each.key for each in report.designs]
    brief = given["designs"][1]
    assert brief["value"] == pytest.approx(report.designs[1].value, rel=1e-5)
    assert brief["facts"] and "low" in brief and "notes" not in brief
    assert len(given["notes_of_every_design"]) == 4
    assert given["designs"][0]["notes"] == ["Only of 1. " * 5]
    said = given["not_in_this_answer"]
    assert "found 2" in said and "found 1," not in said and "searched" in said
    assert "searched" not in given

    asked = described(held, designs=["found 7"])["report"]
    assert [each["key"] for each in asked["designs"] if "parts" in each] == ["found 7"]
    whole = described(held, designs=[view.ALL])["report"]
    assert all("parts" in each for each in (*whole["designs"], *whole["beside"]))
    assert whole["searched"] == list(report.searched)
    assert whole["not_in_this_answer"] == view.CURVES_LEFT_OUT
    with pytest.raises(ValueError, match="no design 'found 77'"):
        described(held, designs=["found 77"])


def test_in_brief_what_sets_a_design_found_apart_is_said_without_its_notes():
    report = example_report(forms.TUBE_LENS)
    first, second, *others = report.designs
    marked = replace(second, title="Symmetric, 1 kind of lens", notes=("Check this.",))
    report = replace(report, designs=(first, marked, *others))
    brief = described(finished(report=report))["report"]["designs"][1]
    assert brief["title"] == marked.title and "notes" not in brief


def test_in_brief_the_lens_that_was_exchanged_is_named():
    report = example_report(forms.BETTER_LENS)
    (_, brief, *_) = described(finished(forms.BETTER_LENS, report=report))["report"]["designs"]
    assert brief["new_lens"] == report.designs[1].swapped.part_number


def test_a_long_result_of_a_background_job_is_given_in_brief():
    design = {
        "name": "A + B",
        "rank": 1,
        "strehl": [0.9, 0.8, 0.7],
        "as_built": {"median_strehl": 0.6123456789, "by_place": [{"at": 0.0}]},
        "parts": [{"part_number": "A"}] * 6,
        "notes": ["Check this. " * 20],
        "project_file": None,
    }
    result = {"designs": [design] * 40, "best_pair": design, "covered": ["Long. " * 100]}
    answer = described(replace(finished(), report=result))
    given = answer["report"]
    assert len(json.dumps(answer)) < len(json.dumps(result)) / 3
    brief = {"name": "A + B", "rank": 1, "strehl": [0.9, 0.8, 0.7]}
    brief["as_built"] = {"median_strehl": 0.612346}
    assert given["designs"] == [brief] * 40 and given["best_pair"] == brief
    for name in ("parts", "notes", "covered", "by_place"):
        assert name in given["not_in_this_answer"]
    whole = described(replace(finished(), report=result), designs=["all"])["report"]
    assert whole["covered"] == result["covered"] and len(whole["designs"][0]["parts"]) == 6
    short = {"designs": [design]}
    assert "not_in_this_answer" not in described(replace(finished(), report=short))["report"]


def test_what_is_no_number_is_null():
    report = example_report(forms.TUBE_LENS)
    odd = replace(report.designs[0], value=math.nan, high=math.inf)
    answer = described(finished(report=replace(report, designs=(odd, *report.designs[1:]))))
    best = answer["report"]["designs"][0]
    assert best["value"] is None and best["high"] is None


def test_the_one_on_screen_comes_first_and_another_can_be_asked_for():
    old = finished(at="2026-12-29T09:00:00", on_screen=True, selected_design="2")
    new = finished(forms.SCAN_LENS, at="2026-12-29T11:00:00")
    held = in_order([new, old])
    first = described(*held)
    assert first["search"] == forms.TUBE_LENS and first["selected_design"] == "2"
    assert [each["search"] for each in first["available"]] == [forms.TUBE_LENS, forms.SCAN_LENS]
    assert described(*held, search=forms.SCAN_LENS)["finished_at"].endswith("11:00:00")
    none = described(*held, search="no such")
    assert not none["results_open"] and "no such" in none["message"]
    assert len(none["available"]) == 2


def test_nothing_found_says_why_and_what_would_help():
    answer = described(finished(report=example_report(NOTHING)))
    assert answer["results_open"] and answer["design_count"] == 0
    assert answer["report"]["why_nothing"] and answer["report"]["try_instead"][0]["advice"]


def test_a_search_under_way_and_one_that_failed():
    report = example_report(forms.TUBE_LENS)
    best = report.designs[0]
    progress = SearchProgress(0.4, ("a", "b"), 1, "Design 5", 60.0, best, report.measure)
    running = RunningNow(forms.TUBE_LENS, "Tube lens", "asked", {"focal_mm": 1.0}, progress)
    snapshot = SearchSnapshot(running=(running,))
    answer = describe_open_searches(snapshot, NOW)
    json.dumps(answer, allow_nan=False)
    assert not answer["results_open"] and answer["message"] == view.NOT_FINISHED
    (told,) = answer["running"]
    assert (told["fraction"], told["doing"], told["seconds_left"]) == (0.4, "Design 5", 60.0)
    assert told["best"]["name"] == best.name and "drawing" not in told["best"]
    failure = FailedSearch(forms.TUBE_LENS, "Tube lens", "asked", {}, "t", "it stopped")
    failed = describe_open_searches(SearchSnapshot(failed=(failure,)), NOW)
    assert failed["message"] == view.FAILED and failed["failed"][0]["message"] == "it stopped"


def test_a_bench_that_the_search_did_not_begin_with_nor_found_is_another():
    then, design, other = expander(), expander(), expander()
    design.elements[0].z += 1.0
    other.elements[0].z += 2.0
    designs = {"benches": {"1": state_to_dict(design)}, "versions": {}}
    begun = state_to_dict(then)
    assert is_another_bench(None, designs, other) is None
    assert is_another_bench(begun, designs, then) is False
    assert is_another_bench(begun, designs, design) is False
    assert is_another_bench(begun, designs, other) is True


# ---------------------------------------------------------------- on the disk


def test_past_searches_are_listed_and_read_only_if_asked_for(found):  # noqa: F811
    program = Program(found)
    program.run(*tube_values(program))
    search = better(program)
    program.run(search, search.form.starting_values())
    assert described()["available"] == []
    listed = described(include_past=True)
    assert not listed["results_open"]
    newest, older = listed["available"]
    assert newest["search"] == forms.BETTER_LENS and older["search"] == forms.TUBE_LENS
    assert newest["source"] == view.PAST and newest["marks"] == []
    answer = described(search=newest["id"])
    assert answer["results_open"] and answer["report"]["designs"]
    assert answer["values"]["lens"] == 1 and answer["stale"] is False
    program.bench.elements[0].z += 5.0
    changed = describe_open_searches(SearchSnapshot(), program.bench, newest["id"])
    assert changed["stale"] is True and changed["stale_reason"] == view.STALE_REASON
    assert described(search=older["id"])["stale"] is None  # it did not begin with the bench
    program.past.listed[0].file.write_bytes(b"damaged")
    with pytest.raises(ValueError, match=CANNOT_BE_READ):
        # still listed by the time it is read
        view._read(program.past.listed[0], NOW)


# ---------------------------------------------------------------- an MCP server with no window


def call(server, name, **arguments):
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


def test_a_server_without_a_window_gives_its_own_latest_searches():
    server = build_server(OpticalModel(empty=True))
    try:
        nothing = call(server, "get_open_search_results")
        assert nothing["results_open"] is False and nothing["connected_to"] == "headless"
        for focal_mm, z in ((50.0, 100.0), (150.0, 280.0)):
            call(server, "add_paraxial_lens", focal_length_mm=focal_mm, front_z_mm=z)
        started = call(server, "start_gap_search", task="expand", gaps=[0], magnification=3.0)
        running = call(server, "get_open_search_results")
        assert running["running"][0]["search"] == "gap search" or running["results_open"]
        deadline = time.monotonic() + 120.0
        while call(server, "gap_search_status", job_id=started["job_id"])["state"] == "running":
            assert time.monotonic() < deadline
            time.sleep(0.1)
        answer = call(server, "get_open_search_results")
        assert answer["results_open"] and answer["id"] == started["job_id"]
        assert answer["source"] == f"background job {started['job_id']}"
        assert answer["values"]["task"] == "expand" and "state" not in answer["values"]
        assert answer["report"]["gaps"] and answer["stale"] is False
        call(server, "set_gap", element=0, gap_mm=150.0)
        assert call(server, "get_open_search_results")["stale"] is True
    finally:
        server.gap_search_jobs.close()


def test_every_kind_of_search_job_of_the_server_is_told_of(monkeypatch):
    """A new kind is found among the server's jobs, so nobody need remember it."""
    told = []
    monkeypatch.setattr(
        "raycrafter.mcp_server.server.of_jobs",
        lambda kinds, _now: told.extend(kinds) or SearchSnapshot(),
    )
    server = build_server(OpticalModel(empty=True))
    call(server, "get_open_search_results")
    jobs = [each for each in vars(server).values() if isinstance(each, BackgroundJobs)]
    assert set(told) == {each for each in jobs if not isinstance(each, ToleranceJobs)}
    assert len(told) >= 7
