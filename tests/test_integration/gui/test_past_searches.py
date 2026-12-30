"""Past searches in the search window (#593): offered on the form, listed, and shown again. With
example data in place of the searches."""

import dataclasses
import time

import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QFont
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from raycrafter.control import past_searches
from raycrafter.control.past_searches import LENS_GONE, PastSearches
from raycrafter.core import search_forms as forms
from raycrafter.core.build_fingerprint import MadeWith, made_with_now
from raycrafter.core.design_fingerprint import plain_values
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import read_project
from raycrafter.core.saved_searches import (
    CATALOGUE_CHANGED,
    OLDER_VERSION,
    STOPPED_EARLY,
    saved_searches,
)
from raycrafter.core.search_report import report_to_plain
from raycrafter.gui import result_files, search_window, trash
from raycrafter.gui.search_window import (
    NONE_SAVED,
    SEARCH,
    SHOW_RESULTS,
    UNSCROLLED_SIZE,
    SearchWindow,
)

from . import search_examples
from .search_examples import example_window

TUBE, SCAN = forms.TUBE_LENS, forms.SCAN_LENS


@pytest.fixture
def make_window(application):
    """Makes windows, each as a new start of the program has it."""
    made: list[SearchWindow] = []

    def make(size=(1180, 720)):
        window, searches = example_window(with_past=True)
        window.setMinimumSize(1, 1)
        window.show()
        window.resize(*size)
        application.processEvents()
        made.append(window)
        return window, searches

    yield make
    for window in made:
        window.close()
        window.deleteLater()
    application.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def stopped_early(monkeypatch):
    """The examples end whole; with this they end as those do that the user stops."""
    whole_report = search_examples.ExampleRun.report

    def report(run):
        made = whole_report(run)
        return None if made is None else dataclasses.replace(made, stopped=True)

    monkeypatch.setattr(search_examples.ExampleRun, "report", report)


def run(window, key, **values):
    window.choose(key)
    window.values_page.set_values(values)
    window.start()
    window.finish_now()


def places(window) -> list:
    """Where all that must not jump about is."""
    page = window.values_page
    widgets = [window.main_button, window.close_button, window.back_button, window.pages, page]
    return [(w.mapTo(window, w.rect().topLeft()), w.size()) for w in widgets]


# ------------------------------------------------------------------- on the form


def test_the_same_values_offer_the_saved_result(make_window, application):
    first, _searches = make_window()
    run(first, TUBE, focal_mm=180.0)
    assert first.page is first.compare_page and not first.saved_words.isVisible()
    first.close()

    window, searches = make_window()
    window.choose(TUBE)
    application.processEvents()
    before = places(window)
    assert window.main_button.text() == SEARCH and window.again_button.isHidden()
    assert window.message.text() == ""
    window.values_page.set_values({"focal_mm": 180.0})
    application.processEvents()
    assert window.main_button.text() == SHOW_RESULTS and window.again_button.isVisible()
    assert window.message.text().startswith("You ran this on ")
    assert "It found 10 designs. The best: Strehl ratio 0.93" in window.message.text()
    assert places(window) == before
    window.values_page.set_values({"focal_mm": 181.0})
    application.processEvents()
    assert window.main_button.text() == SEARCH and window.again_button.isHidden()
    assert window.message.text() == "" and places(window) == before

    window.values_page.set_values({"focal_mm": 180.0})
    window.main_button.click()
    assert window.page is window.compare_page and window.running is None
    assert window.saved_words.isVisible()
    assert window.saved_words.full_text.startswith("Saved result from ")
    assert report_to_plain(window.report) == report_to_plain(first.report)
    assert searches[TUBE] is window.search


def test_search_again_runs_it_and_replaces_the_saved_one(make_window):
    window, _searches = make_window()
    run(window, TUBE)
    (before,) = window.past.listed
    window.change_value()
    assert window.main_button.text() == SHOW_RESULTS
    window.again_button.click()
    assert window.page is window.running_page and window.running is not None
    window.finish_now()
    assert window.page is window.compare_page and not window.saved_words.isVisible()
    (after,) = window.past.listed
    assert after.saved_at > before.saved_at and after.file != before.file


@pytest.mark.usefixtures("stopped_early")
def test_a_search_that_was_stopped_early_is_not_offered(make_window):
    window, _searches = make_window()
    run(window, TUBE)
    assert window.report.stopped and len(window.past.listed) == 1
    window.change_value()
    assert window.main_button.text() == SEARCH and window.message.text() == ""


def test_a_bench_that_changed_after_the_offer_is_seen_at_the_click(make_window):
    """An agent may change the bench with the window in front."""
    window, searches = make_window()
    run(window, TUBE)
    window.change_value()
    assert window.matched is not None
    window.past.match = lambda _search, _values: None
    window.main_button.click()
    assert window.page is window.values_page and window.main_button.text() == SEARCH
    assert window.running is None


def test_the_saved_result_can_be_seen_while_another_search_runs(make_window):
    window, _searches = make_window()
    run(window, TUBE)
    window.choose(SCAN)
    window.start()
    window.choose(TUBE)
    assert window.main_button.isEnabled() and not window.again_button.isEnabled()
    window.main_button.click()
    assert window.page is window.compare_page and window.running is not None
    shown = window.result
    window.running_bar.button.click()
    window.finish_now()
    assert window.results[TUBE] is shown and window.search.form.key == SCAN


# ------------------------------------------------------------------- the list


def test_without_any_the_button_says_why(make_window):
    window, _searches = make_window()
    assert window.past_button.toolTip() == NONE_SAVED
    window.past_button.click()  # results in a file can be opened there all the same
    assert window.page is window.past_page and window.past_page.open_button.isEnabled()
    run(window, TUBE)
    window.show_page(window.choose_page)
    assert window.past_button.isEnabled() and window.past_button.toolTip() == ""


def test_the_list_has_the_newest_first_and_what_differs_in_bold(make_window):
    window, _searches = make_window()
    run(window, TUBE)
    run(window, SCAN)
    run(window, TUBE, focal_mm=150.0, most_lenses=2)
    window.show_page(window.choose_page)
    window.past_button.click()
    rows = window.past_page.rows
    assert window.page is window.past_page and rows[0].hasFocus()
    assert [row.saved.search for row in rows] == [TUBE, SCAN, TUBE]
    assert "<b>f = 150 mm</b>" in rows[0].values.text()
    assert "<b>Lenses, at most: 2</b>" in rows[0].values.text()
    assert "<b>" not in rows[1].values.text() + rows[2].values.text()
    assert "0.93" in rows[0].best.text() and rows[0].measure.text() == "Strehl ratio"
    assert rows[0].when.text().startswith("today ")


def test_the_figure_is_what_that_search_ranks_by(make_window):
    window, _searches = make_window()
    run(window, forms.ONTO_DETECTOR)
    window.show_past()
    (row,) = window.past_page.rows
    assert row.measure.text() == window.results[forms.ONTO_DETECTOR].report.measure.name
    assert "Strehl" not in row.measure.text() and "%" in row.best.text()


@pytest.mark.usefixtures("stopped_early")
def test_the_list_says_that_one_was_stopped_early(make_window):
    window, _searches = make_window()
    run(window, TUBE)
    window.show_past()
    assert STOPPED_EARLY in window.past_page.rows[0].kind.text()
    window.past_page.rows[0].opened.emit()
    assert window.page is window.compare_page and STOPPED_EARLY in window.saved_words.full_text


def test_the_marks_say_why_a_search_is_not_offered(make_window, monkeypatch):
    window, _searches = make_window()
    run(window, TUBE, focal_mm=150.0)
    now = made_with_now()
    for other, words in (
        (MadeWith(now.version, "x", now.catalogue), OLDER_VERSION),
        (MadeWith(now.version, now.code, "x"), CATALOGUE_CHANGED),
    ):
        monkeypatch.setattr(past_searches, "made_with_now", lambda other=other: other)
        window.show_past()
        assert words in window.past_page.rows[0].kind.text()
        window.past_page.rows[0].opened.emit()
        assert window.page is window.compare_page and words in window.saved_words.full_text
        window.change_value()
        assert window.main_button.text() == SEARCH


@pytest.mark.parametrize("how", ["click", "enter"])
def test_a_row_shows_its_result_with_everything_working(make_window, how):
    window, _searches = make_window()
    run(window, SCAN, focal_mm=60.0)
    run(window, TUBE)
    window.show_past()
    row = window.past_page.rows[1]
    if how == "click":
        QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.values.geometry().center())
    else:
        QTest.keyClick(window.past_page.rows[0], Qt.Key.Key_Down)
        assert row.hasFocus()
        QTest.keyClick(row, Qt.Key.Key_Return)
    assert window.page is window.compare_page and window.title.text() == "Scan lens"
    window.look_closer()
    assert window.page is window.close_page
    opened = []
    window.design_opened.connect(lambda design, versions: opened.append(design))
    window.open_design()
    assert len(opened) == 1
    window.go_back()
    window.go_back()  # to the values that it was found with
    assert window.page is window.values_page and window.values_page.values()["focal_mm"] == 60.0


def test_change_values_fills_the_form_in(make_window):
    window, searches = make_window()
    for key, found in searches.items():
        if key == forms.BETTER_LENS:
            continue
        form = found.form
        values = form.starting_values()
        for row in form.every_row:  # each choice and switch the other way, where that is allowed
            if row.switch is not None:
                values[row.key] = not values[row.key]
            for box in row.boxes:
                if box.choices:
                    trial = {**values, box.key: box.choices[-1][0]}
                    values = values if form.problem(trial)[0] else trial
        window.choose(key)
        window.values_page.fill(values)
        settled = window.values_page.values()
        if not window.values_page.is_ready:
            continue
        window.start()
        window.finish_now()
        window.show_past()
        window._choose_afresh(key)
        assert window.values_page.values() != settled
        window.show_past()
        window.past_page.rows[0].change_button.click()
        assert window.page is window.values_page and window.search.form.key == key
        assert plain_values(window.values_page.values()) == plain_values(settled), key
        assert window.main_button.text() == SHOW_RESULTS, key
    assert len(window.past.listed) >= 4


def test_a_better_lens_without_its_lens_opens_but_cannot_be_changed(make_window, monkeypatch):
    window, searches = make_window()
    better = searches[forms.BETTER_LENS]
    values = better.form.starting_values()
    asked = window.past.asked(better, values)
    window.past.keep(asked, better.start(values), better.report)
    monkeypatch.setattr(PastSearches, "why_not_change", lambda _past, _saved: LENS_GONE)
    window.show_past()
    (row,) = window.past_page.rows
    assert not row.change_button.isEnabled() and row.change_button.toolTip() == LENS_GONE
    row.opened.emit()
    assert window.page is window.compare_page


def test_a_removed_search_is_in_the_trash_and_can_be_put_back(
    make_window, private_trash, private_saved_searches
):
    window, _searches = make_window()
    for focal_mm in (100.0, 150.0):
        run(window, TUBE, focal_mm=focal_mm)
    window.show_past()
    name = window.past_page.rows[0].saved.name
    window.past_page.rows[0].cross.click()
    assert "Moved to the" in window.message.text()
    (removed,) = private_trash.iterdir()
    assert name in removed.name  # it can be told from the others there
    removed.rename(private_saved_searches / removed.name)
    assert [each.values["focal_mm"] for each in saved_searches()] == [150.0, 100.0]


def test_where_there_is_no_trash_removing_one_asks_first(make_window, monkeypatch):
    monkeypatch.setattr(trash, "THERE_IS_ONE", False)
    window, _searches = make_window()
    run(window, TUBE)
    window.show_past()
    for button, left in ((QMessageBox.StandardButton.No, 1), (QMessageBox.StandardButton.Yes, 0)):
        monkeypatch.setattr(QMessageBox, "question", lambda *_words, button=button: button)
        window.past_page.rows[0].cross.click()
        assert len(window.past_page.rows) == len(saved_searches()) == left


def test_one_that_cannot_go_to_the_trash_stays_under_its_own_name(make_window, monkeypatch):
    monkeypatch.setattr(trash, "move_to_trash", lambda _path: False)
    window, _searches = make_window()
    run(window, TUBE)
    window.show_past()
    before = window.past_page.rows[0].saved.file
    for button, left in (
        (QMessageBox.StandardButton.No, [before]),
        (QMessageBox.StandardButton.Yes, []),  # deleted instead
    ):
        monkeypatch.setattr(QMessageBox, "question", lambda *_words, button=button: button)
        window.past_page.rows[0].cross.click()
        assert [each.file for each in saved_searches()] == left


def test_a_name_with_a_dot_gets_its_ending_and_replaces_nothing_unasked(monkeypatch, tmp_path):
    typed = tmp_path / "f 4.5 mm"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_words: (str(typed), ""))
    whole = tmp_path / "f 4.5 mm.raysearch"
    assert result_files.ask_where_to_save(None, "Relay", 0.0) == whole
    whole.write_text("mine")
    monkeypatch.setattr(QMessageBox, "question", lambda *_words: QMessageBox.StandardButton.No)
    assert result_files.ask_where_to_save(None, "Relay", 0.0) is None


def test_the_cross_removes_a_row_and_clear_all_asks_once(make_window, monkeypatch):
    window, _searches = make_window()
    for focal_mm in (100.0, 150.0, 200.0):
        run(window, TUBE, focal_mm=focal_mm)
    window.show_past()
    window.past_page.rows[1].cross.click()
    assert [row.saved.values["focal_mm"] for row in window.past_page.rows] == [200.0, 100.0]
    assert len(saved_searches()) == 2 and window.page is window.past_page
    asked = []

    def answer(button):
        def question(*_words):
            asked.append(button)
            return button

        monkeypatch.setattr(QMessageBox, "question", question)
        window.past_page.clear_button.click()

    answer(QMessageBox.StandardButton.No)
    assert len(window.past_page.rows) == 2
    answer(QMessageBox.StandardButton.Yes)
    assert len(asked) == 2 and not window.past_page.rows and not saved_searches()
    assert window.past_page.none_left.isVisible() and not window.past_page.clear_button.isEnabled()
    window.go_back()
    assert window.page is window.choose_page


def test_one_that_went_away_meanwhile_is_said_not_to_be_readable(make_window):
    window, _searches = make_window()
    run(window, TUBE)
    window.show_past()
    window.past.listed[0].file.unlink()  # another window removed it
    window.past_page.rows[0].opened.emit()
    assert window.page is window.past_page and "cannot be read" in window.message.text()


@pytest.mark.parametrize("size", [(1180, 720), (720, 400)])
@pytest.mark.parametrize("larger", [1.0, 1.25])
def test_the_list_fits_without_scrolling_across(make_window, application, size, larger):
    before = application.font()
    font = QFont(before)
    font.setPointSizeF(before.pointSizeF() * larger)
    application.setFont(font)
    try:
        window, _searches = make_window()
        run(window, TUBE)
        run(window, forms.ONTO_DETECTOR)
        window.show_past()
        window.resize(*size)
        application.processEvents()
        assert window.size().width() == size[0] < UNSCROLLED_SIZE.width() + 200
        for row in window.past_page.rows:
            for button in (row.change_button, row.cross):
                right = button.mapTo(window, button.rect().topRight()).x()
                assert right < window.width() - 10
                assert button.width() >= button.minimumSizeHint().width() or button is row.cross
        foot = window.past_page.clear_button
        assert not foot.visibleRegion().isEmpty()
    finally:
        application.setFont(before)


def test_a_full_list_opens_fast(make_window):
    window, _searches = make_window()
    for number in range(50):
        run(window, TUBE, focal_mm=100.0 + number)
    started = time.perf_counter()
    window.show_past()
    assert len(window.past_page.rows) == 50
    assert time.perf_counter() - started < 1.5  # about 0.1 s on a laptop


# ------------------------------------------------------------------- files of the user's (#620)


def test_results_are_saved_to_a_file_and_opened_again(make_window, monkeypatch, tmp_path):
    target = tmp_path / "mine.raysearch"
    monkeypatch.setattr(search_window, "ask_where_to_save", lambda *_args: target)
    monkeypatch.setattr(search_window, "ask_what_to_open", lambda _parent: target)
    window, _searches = make_window()
    run(window, TUBE)
    before = report_to_plain(window.report)
    window.compare_page.save_button.whole.trigger()
    assert window.message.text() == "Saved as mine.raysearch"
    window.past.clear()

    window.show_past()
    window.past_page.open_button.click()
    assert window.page is window.compare_page and window.search.form.key == TUBE
    assert report_to_plain(window.report) == before
    assert [each.search for each in window.past.listed] == [TUBE]

    target.write_text("something else")
    window.show_past()
    window.past_page.open_button.click()
    assert window.page is window.past_page
    assert window.message.text().startswith("This is not a file of search results")


def test_the_benches_go_to_a_new_folder(make_window, monkeypatch, tmp_path):
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    monkeypatch.setattr(search_window, "ask_for_folder", lambda _parent: chosen)
    window, _searches = make_window()
    run(window, TUBE)
    bench = OpticalModel(empty=True).state
    window.result.search.design = lambda _key: bench
    window.compare_page.save_button.every.trigger()
    window.compare_page.save_button.every.trigger()  # nothing is written over
    folders = sorted(chosen.iterdir())
    count = len(window.report.everything)
    assert len(folders) == 2 and all(len(list(each.iterdir())) == count for each in folders)
    first = sorted(folders[0].iterdir())[0]
    assert first.name.startswith("01 ") and read_project(first).state is not None
    assert f"Saved {count} benches" in window.message.text()

    page = window.compare_page
    assert page.save_button.ticked.isEnabled() == bool(page.designs.ticked_keys)
