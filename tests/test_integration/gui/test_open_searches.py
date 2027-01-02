"""What an agent reads of the user's searches (``get_open_search_results``, #608), through the
window's link: the search window with example searches, and with the real ones on workers that end at
once; and "Optimise several gaps"."""

import json
import threading
import time
from dataclasses import replace

import anyio
import pytest
from PyQt6.QtCore import QEvent
from PyQt6.QtTest import QTest

from raycrafter.control import lens_search_jobs
from raycrafter.control import search_results_view as view
from raycrafter.control.link import LinkClient
from raycrafter.core import search_forms as forms
from raycrafter.core.model import OpticalModel
from raycrafter.gui.agent_link import AgentLink
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.open_searches import SEVERAL_GAPS
from raycrafter.mcp_server.server import build_server
from tests.test_unit.test_lens_swap import expander
from tests.test_unit.test_past_searches import Jobs, found  # noqa: F401

from .search_examples import NOTHING, example_report, example_searches
from .test_gaps_window import expander as ideal_expander
from .test_gaps_window import search as search_gaps
from .test_search_actions import FakeJobs


class EndedJobs(Jobs):
    """Workers that have their result at once."""

    def keep_ready(self) -> None:
        """Nothing stands by."""

    let_go = close = keep_ready


@pytest.fixture
def program(application, monkeypatch):
    """Makes the main window, and what an agent reads through its link."""
    made = []

    def make(model=None, searches=None, jobs=FakeJobs):
        monkeypatch.setattr(lens_search_jobs, "LensSearchJobs", jobs)
        if searches is not None:
            monkeypatch.setattr(lens_search_jobs, "joined_searches", lambda _jobs, _now: searches)
        window = MainWindow(model or OpticalModel(empty=True), focus_on_start=False)
        window.show()
        made.append(window)
        link = AgentLink(window)

        def read(**arguments) -> dict:
            answer = link.tools.get_open_search_results(**arguments)
            return json.loads(json.dumps(answer, allow_nan=False))

        return window, read

    yield make
    for window in made:
        window.close()
        window.deleteLater()
    application.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def examples(program, application):
    """The main window, its search window with the example searches, those, and the reader."""
    searches = example_searches()
    window, read = program(searches=searches)
    assert read()["message"] == view.NOTHING_YET  # the search window was never opened
    window.find_lenses_action.trigger()
    application.processEvents()
    by_key = {search.form.key: search for search in searches}
    return window.lens_searches.search_window, by_key, read


def test_while_it_runs_and_once_it_has_ended(examples):
    window, searches, read = examples
    assert read()["results_open"] is False
    window.choose(forms.TUBE_LENS)
    window.start()
    started_with = dict(searches[forms.TUBE_LENS].values)
    searches[forms.TUBE_LENS].run.fraction = 0.5
    answer = read()
    assert answer["message"] == view.NOT_FINISHED
    (running,) = answer["running"]
    assert running["values"] == started_with and running["fraction"] == 0.5
    assert running["best"]["parts"] and running["asked"]
    window.finish_now()
    answer = read()
    assert answer["running"] == [] and answer["results_open"] and answer["on_screen"]
    assert answer["selected_design"] == answer["report"]["designs"][0]["key"]
    assert answer["values"] == started_with and answer["source"] == view.WINDOW
    window.compare_page.designs.choose(answer["report"]["beside"][0]["key"])
    assert read()["selected_design"] == answer["report"]["beside"][0]["key"]


def test_two_kinds_are_kept_each_with_what_it_was_started_with(examples):
    window, searches, read = examples
    window.choose(forms.TUBE_LENS)
    window.start()
    window.finish_now()
    first = dict(searches[forms.TUBE_LENS].values)
    window.choose(forms.EXPANDER)
    window.start()
    window.finish_now()
    window.choose(forms.TUBE_LENS)  # and its form is edited
    page = window.values_page
    page.fill({**page.values(), "focal_mm": 123.0})
    assert page.values()["focal_mm"] == 123.0 != first["focal_mm"]
    answer = read(search=forms.TUBE_LENS)
    assert answer["values"] == first and not answer["on_screen"]
    assert read(search=forms.EXPANDER)["values"] == searches[forms.EXPANDER].values
    assert {each["search"] for each in answer["available"]} == {forms.TUBE_LENS, forms.EXPANDER}


def test_it_is_read_with_the_window_closed_before_and_after_the_end(examples, application):
    window, searches, read = examples
    window.choose(forms.TUBE_LENS)
    window.start()
    window.close()
    assert not window.isVisible() and read()["running"]
    searches[forms.TUBE_LENS].run.fraction = 1.0  # it has ended, and nobody has asked it yet
    answer = read()
    assert answer["running"] == [] and answer["results_open"] and not answer["on_screen"]
    window.start()
    searches[forms.TUBE_LENS].run.fraction = 1.0
    QTest.qWait(500)  # the timer goes on in a closed window
    assert window.running is None and read()["results_open"]


def test_one_that_was_ended_early_and_one_that_found_nothing(examples):
    window, searches, read = examples
    tube = searches[forms.TUBE_LENS]
    tube.report = replace(tube.report, stopped=True)
    window.choose(forms.TUBE_LENS)
    window.start()
    window.finish_now()
    assert read()["stopped"] and read()["report"]["stopped"]
    tube.report = example_report(NOTHING)
    window.start()
    window.finish_now()
    answer = read()
    assert answer["on_screen"] and answer["design_count"] == 0 and answer["report"]["why_nothing"]
    assert answer["report"]["try_instead"] and answer["selected_design"] is None


def test_one_that_failed_is_told_until_another_starts(examples):
    window, searches, read = examples
    window.choose(forms.TUBE_LENS)
    window.start()
    searches[forms.TUBE_LENS].run.problem = "the process stopped"
    answer = read()
    assert answer["results_open"] is False and answer["message"] == view.FAILED
    (failed,) = answer["failed"]
    assert "the process stopped" in failed["message"] and failed["values"]
    assert read()["failed"] == [failed]  # also once the user has seen it
    window.start()
    assert read()["failed"] == [] and read()["running"]
    window.cancel()
    assert read()["running"] == [] and not read()["results_open"]


def test_every_search_of_the_window_is_told_of(program, found, application):  # noqa: F811
    """With the real searches: a new one among ``joined_searches`` is covered with no more ado."""
    model = OpticalModel(empty=True)
    model.state = expander()
    window, read = program(model, jobs=lambda: EndedJobs(found))
    window.find_lenses_action.trigger()
    search_window = window.lens_searches.search_window
    keys = list(search_window.past.searches)
    assert len(keys) >= 6
    lacking = [key for key in keys if search_window.searches[key].form.missing()]
    assert lacking == [
        forms.PHANTOM_PATH,
        forms.PHANTOM_INTO_GUIDE,
    ]  # there is no phantom on this bench
    for key in keys:
        if key in lacking:
            continue
        search_window.choose(key)
        assert search_window.values_page.is_ready, key
        search_window.start()
        answer = read()
        assert answer["search"] == key and answer["on_screen"] and answer["values"], key
        assert answer["report"]["designs"] and answer["stale"] is None
    window.lens_searches.show_better_lens(1)
    search_window.start()
    answer = read()
    assert answer["search"] == forms.BETTER_LENS and answer["stale"] is False
    assert {each["search"] for each in answer["available"]} == {
        *keys,
        forms.BETTER_LENS,
    } - {*lacking}

    # Its own design is no other bench; anything else is
    search_window.compare_page.pane.open_button.click()
    window.finish_pending_redraw()
    assert read(search=forms.BETTER_LENS)["stale"] is False
    model.state.elements[0].z -= 3.0
    window.request_update()
    window.finish_pending_redraw()
    answer = read(search=forms.BETTER_LENS)
    assert answer["stale"] and answer["stale_reason"] == view.STALE_REASON

    # Opened anew for the bench as it is: the old one is no open result any more, but a saved one
    window.lens_searches.show_better_lens(1)
    gone = read(search=forms.BETTER_LENS)
    assert not gone["results_open"] and "include_past" in gone["message"]
    past = read(include_past=True)["available"]
    (saved,) = [each for each in past if each["search"] == forms.BETTER_LENS]
    assert saved["source"] == view.PAST
    assert read(search=saved["id"])["stale"] is True

    # Brought back by the user, it is what is on the screen
    search_window.show_saved(
        next(each for each in search_window.past.listed if each.search == forms.BETTER_LENS)
    )
    answer = read()
    assert answer["on_screen"] and answer["source"] == view.PAST and answer["id"] == saved["id"]
    assert answer["finished_at"] == saved["finished_at"] and answer["stale"] is True
    assert answer["values"]["lens"] == 1 and answer["marks"] == []
    again = read(include_past=True)["available"]
    assert [each["id"] for each in again].count(saved["id"]) == 1


def test_several_gaps_are_kept_whatever_the_form_shows(program, application):
    window, read = program(ideal_expander())
    window.optimise_gaps_action.trigger()
    application.processEvents()
    dialog = window.gaps_window
    assert not read()["results_open"]
    dialog.optimise_button.click()
    (running,) = read()["running"]
    assert running["search"] == SEVERAL_GAPS and running["values"]["task"] == "expand"
    deadline = time.monotonic() + 120.0
    while dialog.is_running:
        assert time.monotonic() < deadline
        application.processEvents()
        time.sleep(0.01)
    answer = read()
    assert answer["on_screen"] and answer["stale"] is False and answer["report"]["improved"]
    assert answer["asked"].startswith("Expand a beam: ")
    assert answer["values"]["longest_mm"] is None
    dialog.longest_box.setValue(900.0)  # the form forgets its result
    assert dialog.result is None
    answer = read()
    assert not answer["on_screen"] and answer["values"]["longest_mm"] is None
    search_gaps(dialog)
    dialog.apply()
    assert read()["stale"] is False  # the bench is what was found
    dialog.close()
    window.model.state.elements[1].z += 7.0
    window.request_update()
    window.finish_pending_redraw()
    answer = read()
    assert answer["stale"] is True and answer["report"]["gaps"]


def test_through_the_link_as_an_agent_reads_it(examples, application, tmp_path):
    window, _searches, _read = examples
    window.choose(forms.TUBE_LENS)
    window.start()
    window.finish_now()
    main = next(  # the one with this search window: another test may have left its own
        each
        for each in application.topLevelWidgets()
        if isinstance(each, MainWindow) and each.lens_searches.search_window is window
    )
    link = AgentLink(main, tmp_path / "link.json")
    link.start()
    server = build_server(OpticalModel(empty=True), LinkClient(tmp_path / "link.json"))
    outcome = {}

    def ask() -> None:
        outcome["result"] = anyio.run(server.call_tool, "get_open_search_results", {})

    thread = threading.Thread(target=ask)
    try:
        thread.start()
        while thread.is_alive():
            application.processEvents()
            time.sleep(0.005)
        answer = json.loads(outcome["result"].content[0].text)
    finally:
        link.stop()
    assert answer["connected_to"] == "window" and answer["on_screen"]
    assert answer["report"]["beside"]
