"""Designs of the user's own in the search window (#609), with example data in place of the searches, and
one that a worker process judges for real."""

import copy
import dataclasses
import time
from pathlib import Path

import pytest
from PyQt6.QtCore import QEvent

from raycrafter.control.lens_search_jobs import LensSearchJobs, WorkerSearch
from raycrafter.control.past_searches import AskedSearch
from raycrafter.control.search_results_view import plain_report
from raycrafter.core import search_forms as forms
from raycrafter.core import tube_lens_adapter
from raycrafter.core.build_fingerprint import made_with_now
from raycrafter.core.model import OpticalModel
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.project_file import save_project
from raycrafter.core.saved_searches import OLDER_VERSION, SavedSearch
from raycrafter.core.search_report import OWN
from raycrafter.core.state import OpticalState
from raycrafter.gui.own_designs import AddedDesign, with_title
from raycrafter.gui.search_list import YOUR_DESIGNS, heading_of
from raycrafter.gui.search_window import SearchWindow

from .search_examples import example_searches


def bench_of(part: str = "ACT508-200-B") -> OpticalState:
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens(part, 150.0))
    return model.state


class Judge:
    """In place of a job: gives the first design of the report again, or a reason."""

    def __init__(self, design, problem="") -> None:
        self.design = dataclasses.replace(design, kind=OWN, tie_group=0, title="")
        self.problem, self.is_ready, self.is_cancelled = problem, False, False

    def fraction(self) -> float:
        return 0.4

    def cancel(self) -> None:
        self.is_cancelled = True

    def result(self):
        if self.problem:
            raise RuntimeError(self.problem)
        return self if self.is_ready else None


class Past:
    """In place of the past searches: notes what is saved."""

    listed: list = []

    def __init__(self) -> None:
        self.again = []

    def asked(self, _search, values):
        return AskedSearch(dict(values), "", (), "", None, "")

    def keep(self, *_what):
        return "the file"

    def keep_again(self, file, _asked, _search, report) -> None:
        self.again.append((file, [design.key for design in report.own]))

    def match(self, *_what):
        return None

    def refresh(self) -> None:
        pass

    def marks(self, _saved) -> list:
        return []

    def is_bench_changed(self, _search) -> bool:
        return False


@pytest.fixture
def opened(application):
    """The window, the tube lens search and the judges it was asked for."""
    searches, judges, own = example_searches(), [], []
    search = searches[0]

    def judge(bench, _values, _start, is_built):
        problem = "" if bench.elements else "There is no lens in it to judge"
        judges.append(Judge(search.report.designs[0], problem))
        return judges[-1]

    search.judge = judge
    search.add_own = lambda key, _judged, _bench: own.append(key)
    named = [NamedDesign("Achromats", "", bench_of("ACT508-250-B"))]
    window = SearchWindow(searches, {}, past=Past(), own_source=lambda: (bench_of(), named))
    window.show()
    application.processEvents()
    yield window, search, judges, own
    window.own.stop()
    window.close()
    window.deleteLater()
    application.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def found(window) -> None:
    window.choose(forms.TUBE_LENS)
    window.start()
    window.finish_now()


def choose(button, words: str) -> None:
    button.fill_menu()
    next(each for each in button.choices.actions() if each.text() == words).trigger()


def test_a_design_added_to_a_result_comes_last_and_changes_nothing_else(opened):
    window, _search, judges, own = opened
    found(window)
    page, before = window.compare_page, window.report
    page.designs.tick_boxes[before.designs[0].key].setChecked(True)
    page.designs.choose(before.designs[1].key)
    choose(page.own_button, "The design on your bench")
    assert page.judging_line.words.full_text == "Your design 1 is being judged: 40 %"
    assert page.judging_line.cross.isVisible() and window.report is before
    judges[0].is_ready = True
    window.own.look()

    report = window.report
    assert (report.designs, report.beside, report.summary) == (
        before.designs,
        before.beside,
        before.summary,
    )
    assert [each.key for each in report.everything][-1] == "Your design 1" == own[0]
    assert heading_of(report.own[0], report) == YOUR_DESIGNS
    assert page.designs.ticked_keys == [before.designs[0].key]
    assert page.designs.chosen_key == before.designs[1].key
    assert page.judging_line.words.full_text == "" and window.past.again == [
        ("the file", ["Your design 1"])
    ]
    page.designs.tick_boxes["Your design 1"].setChecked(True)
    assert page.compare_button.isEnabled()
    page.designs.choose("Your design 1")
    window.look_closer()
    assert window.page is window.close_page


def test_designs_added_while_it_searches_are_judged_once_it_has_ended(opened):
    window, _search, judges, own = opened
    window.choose(forms.TUBE_LENS)
    window.start()
    panel = window.running_page.own_designs
    for words in ("The design on your bench", "Achromats", "Achromats"):
        choose(panel.button, words)
    assert [each.title for each in window.own.waiting] == [
        "Your design 1",
        "Achromats",
        "Achromats (2)",
    ]
    panel.crosses[1].click()
    assert len(panel.crosses) == 2 and not judges
    window.finish_now()
    assert window.page is window.compare_page and len(judges) == 1 and not panel.crosses
    assert "then 1 more" in window.compare_page.judging_line.words.full_text
    for number in range(2):
        judges[number].is_ready = True
        window.own.look()  # takes it
        window.own.look()  # and starts on the next
    assert own == ["Your design 1", "Achromats (2)"]


def test_cancelling_the_search_forgets_what_was_added(opened):
    window, _search, judges, _own = opened
    window.choose(forms.TUBE_LENS)
    window.start()
    choose(window.running_page.own_designs.button, "Achromats")
    window.back_button.click()
    assert not window.own.waiting and not judges


def test_a_design_that_cannot_be_judged_says_why_and_judging_can_be_cancelled(opened):
    window, _search, judges, own = opened
    found(window)
    window.add_own(AddedDesign("Nothing", OpticalState()))
    window.own.look()
    line = window.compare_page.judging_line
    assert line.words.full_text == "Nothing was not added. There is no lens in it to judge."
    height = window.compare_page.designs.height()
    window.add_own(AddedDesign("Mine", bench_of()))
    assert line.cross.isVisible() and window.compare_page.designs.height() == height
    line.cross.click()
    assert judges[-1].is_cancelled and not window.own.queue and not own
    assert not line.words.full_text


def test_a_design_from_a_file_is_named_after_it(opened, tmp_path):
    window, *_others = opened
    found(window)
    added, refused = [], []
    button = window.compare_page.own_button
    button.added.connect(added.append)
    button.refused.connect(refused.append)
    path = tmp_path / "old scope.raycrafter"
    save_project(bench_of(), path)
    button.add_file(str(path))
    assert added[0].title == "old scope" and len(added[0].bench.elements) == 1
    path.write_text("no project")
    button.add_file(str(path))
    assert len(added) == len(refused) == 1 and window.message.text() == refused[0]


def test_the_bench_is_copied_when_it_is_added(opened):
    window, *_others = opened
    bench = bench_of()
    button = window.compare_page.own_button
    button.set_source(lambda: (bench, []))
    added = []
    button.added.connect(added.append)
    choose(button, "The design on your bench")
    bench.elements.clear()
    assert len(added[0].bench.elements) == 1


def test_titles_are_never_alike():
    assert with_title(AddedDesign("", OpticalState()), ["Your design 1"]).title == "Your design 2"


def test_agents_are_told_of_the_users_designs(opened):
    window, _search, judges, _own = opened
    found(window)
    window.add_own(AddedDesign("Mine", bench_of()))
    judges[0].is_ready = True
    window.own.look()
    plain = plain_report(window.report)
    assert [each["key"] for each in plain["own"]] == ["Mine"] and "Mine" in plain[
        "not_in_this_answer"
    ]
    assert plain_report(window.report, designs=["Mine"])["own"][0]["parts"]


def test_a_worker_judges_a_design():
    jobs = LensSearchJobs()
    try:
        search = copy.copy(WorkerSearch(tube_lens_adapter.joined_form(), jobs))
        values = {**search.form.starting_values(), "from_nm": 980.0, "to_nm": 980.0}

        def ended(bench):
            running = search.judge(bench, values, None, is_built=False)
            deadline = time.monotonic() + 100.0
            while time.monotonic() < deadline:
                judged = running.result()
                if judged is not None:
                    return judged
                time.sleep(0.05)
            raise AssertionError("it was not judged")

        judged = ended(bench_of())
        assert judged.design.kind == OWN and judged.design.parts[0].part_number == "ACT508-200-B"
        search.add_own("Mine", judged, None)
        assert search.design("Mine").elements[0].part_number == "ACT508-200-B"
        again = search.with_designs(search.designs_as_plain(), values, None)
        assert again.own_keys == ["Mine"] and again.design("Mine").elements
        with pytest.raises(RuntimeError, match="no lens"):
            ended(_ideal_bench())
    finally:
        jobs.close()


def _ideal_bench() -> OpticalState:
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, 50.0))
    return model.state


def test_a_result_opened_again_gets_the_design_that_was_being_judged(opened):
    window, _search, judges, _own = opened
    found(window)
    before = window.result
    before.file = saved = SavedSearch(
        search=window.search.form.key,
        name="",
        question="",
        values={},
        asked="",
        said=(),
        made_with=made_with_now(),
        is_stopped=False,
        designs=1,
        measure="",
        best="",
        saved_at=0.0,
        file=Path("its path"),
    )
    window.add_own(AddedDesign("First", bench_of()))
    window.past.why_not_change = lambda _saved: ""
    window.past.recall = lambda _saved: pytest.fail("it was brought back although it is at hand")
    window.show_saved(saved)
    assert window.result is before
    judges[0].is_ready = True
    window.own.look()
    assert [design.key for design in window.report.own] == ["First"]


def test_the_cross_takes_out_only_the_design_that_is_named(opened):
    window, _search, judges, _own = opened
    found(window)
    for title in "AB":
        window.add_own(AddedDesign(title, bench_of()))
    window.compare_page.judging_line.cross.click()
    assert judges[0].is_cancelled
    assert [added.title for _of, added in window.own.queue] == ["B"]


def test_a_new_search_goes_before_a_design_that_is_being_judged(opened):
    window, search, judges, _own = opened
    found(window)
    window.add_own(AddedDesign("First", bench_of()))
    start, refused = search.start, []

    def start_once_there_is_room(values):
        if not judges[0].is_cancelled:
            refused.append(True)
            raise ValueError("2 searches are running already")
        return start(values)

    search.start = start_once_there_is_room
    window.show_page(window.values_page)
    window.start()
    assert refused and window.running is not None
    assert [added.title for _of, added in window.own.queue] == ["First"]  # judged after all


def test_a_design_added_to_an_older_versions_search_says_so(opened):
    window, _search, judges, _own = opened
    found(window)
    window.past.marks = lambda _saved: [OLDER_VERSION]
    choose(window.compare_page.own_button, "The design on your bench")
    judges[0].is_ready = True
    window.own.look()
    assert "an older one" in window.report.own[0].notes[0]
