"""The window that searches for lenses (#593), with example data in place of the searches."""

import dataclasses
from functools import partial

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QEnterEvent, QFont, QFontMetrics
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractButton, QPushButton

from raycrafter import palette
from raycrafter.core import collection_adapter, tube_lens_adapter
from raycrafter.core import search_forms as forms
from raycrafter.core.collection_scene import ANY_CUBE
from raycrafter.core.scan_relay_form import scan_and_tube_form
from raycrafter.core.search_forms import USUAL_CUBE
from raycrafter.core.search_limits import BEFORE, BEHIND, BETWEEN
from raycrafter.core.search_report import (
    OWN,
    FirstSize,
    SearchProgress,
    UseFigures,
    design_figures,
    practice_words,
)
from raycrafter.core.state import OpticalState
from raycrafter.gui.design_drawing import RAY_COLOURS
from raycrafter.gui.search_curve import FAILED
from raycrafter.gui.search_list import (
    DOT,
    MOST_COMPARED,
    CountStrip,
    bold_font,
    compared_names,
    fitted,
    small_font,
    two_lines,
)
from raycrafter.gui.search_pages import ChoosePage, first_page_drawings, time_left_text
from raycrafter.gui.search_sketch_view import SketchView
from raycrafter.gui.search_uses import ONE, TWO
from raycrafter.gui.search_values import ValuesPage
from raycrafter.gui.search_window import FINISHING, OPENED, UNSCROLLED_SIZE, SearchWindow

from .search_examples import NOTHING, example_report, example_searches, example_window


@pytest.fixture
def opened(application):
    window, searches = example_window()
    window.show()
    application.processEvents()
    yield window, searches
    window.close()
    window.deleteLater()
    application.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def search_to_the_end(window, key):
    window.choose(key)
    window.start()
    window.finish_now()


def cut_off(window) -> list[str]:
    """The buttons that are not wholly in the window, or narrower than their own text."""
    found = []
    for button in window.findChildren(QAbstractButton):
        if not button.isVisible() or not button.text():
            continue
        corner = button.mapTo(window, button.rect().topRight())
        if not 0 <= corner.x() <= window.width():
            found.append(f"outside: {button.text()}")
        if button.width() < QFontMetrics(button.font()).horizontalAdvance(button.text()):
            found.append(f"cut: {button.text()}")
    return found


def test_a_search_goes_from_choice_to_bench(opened):
    window, searches = opened
    taken = []
    window.design_opened.connect(taken.append)
    window.choose_page.cards[0].click()
    assert window.page is window.values_page
    window.values_page.set_values({"focal_mm": 180.0})
    window.main_button.click()
    search = searches[forms.TUBE_LENS]
    assert search.values["focal_mm"] == 180.0
    assert window.page is window.running_page and not window.main_button.isEnabled()

    search.run.fraction = 0.6
    window.poll()
    assert window.main_button.isEnabled()
    search.run.fraction = 1.0
    window.poll()
    assert window.page is window.compare_page
    window.compare_page.pane.open_button.click()
    assert taken == [search.report.designs[0].key]


def test_a_search_can_be_finished_early_or_cancelled(opened):
    window, searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    assert searches[forms.TUBE_LENS].run.ended == "finished early"
    window.go_to_step(1)
    window.start()
    window.back_button.click()
    assert searches[forms.TUBE_LENS].run.ended == "cancelled"
    assert window.page is window.values_page and window.running is None


def test_a_search_goes_on_when_the_window_is_closed(opened):
    window, searches = opened
    window.choose(forms.TUBE_LENS)
    window.start()
    window.close()
    assert searches[forms.TUBE_LENS].run.ended == ""
    searches[forms.TUBE_LENS].run.fraction = 1.0
    window.poll()
    window.show()
    assert window.page is window.compare_page


def test_a_search_that_fails_says_so_at_the_values(opened):
    window, searches = opened
    window.choose(forms.TUBE_LENS)
    window.start()
    searches[forms.TUBE_LENS].run.problem = "the catalogue cannot be read"
    window.poll()
    assert window.page is window.values_page
    assert "the catalogue cannot be read" in window.message.text()


def test_values_that_cannot_be_searched_with_stop_the_search_button(opened):
    window, _searches = opened
    window.choose(forms.TUBE_LENS)
    window.values_page.set_values({"from_nm": 1000.0, "to_nm": 900.0})
    assert not window.main_button.isEnabled()
    window.values_page.set_values({"to_nm": 1000.0})
    assert window.main_button.isEnabled()


def test_what_is_wrong_in_a_row_folded_away_is_said(opened):
    window, _searches = opened
    window.choose(forms.TUBE_LENS)
    window.values_page.set_values({"longest": 60.0, "room_mm": 70.0})
    wrong, why = window.search.form.problem(window.values_page.values())
    assert wrong in {row.key for row in window.search.form.more}
    assert window.values_page.more_words.isVisible()
    assert window.values_page.more_words.text().endswith(f": {why}")


def test_a_list_of_a_search_ended_early_says_so(opened):
    window, searches = opened
    search = searches[forms.TUBE_LENS]
    search.report = dataclasses.replace(search.report, stopped=True)
    search_to_the_end(window, forms.TUBE_LENS)
    assert "ended the search early" in window.compare_page.order_words.text()


def test_only_one_card_is_lit_whether_by_the_keys_or_by_the_pointer(opened, application):
    window, _searches = opened
    window.activateWindow()
    application.processEvents()
    cards = window.choose_page.cards

    def lit() -> list[int]:
        corner = [card.grab().toImage().pixelColor(40, 8).name() for card in cards]
        return [n for n, colour in enumerate(corner) if colour == palette.MEDALLION.lower()]

    assert lit() == [0]
    middle = QPointF(cards[1].rect().center())
    application.sendEvent(cards[1], QEnterEvent(middle, middle, middle))
    assert lit() == [1]
    QTest.keyClick(cards[1], Qt.Key.Key_Right)  # the pointer still lies on the one before
    assert lit() == [2]


def test_the_keyboard_alone_is_enough(opened, application):
    window, _searches = opened
    window.activateWindow()
    application.processEvents()
    cards = window.choose_page.cards
    assert cards[0].hasFocus()
    QTest.keyClick(cards[0], Qt.Key.Key_Down)
    assert cards[4].hasFocus()
    QTest.keyClick(cards[4], Qt.Key.Key_Up)
    QTest.keyClick(cards[0], Qt.Key.Key_Return)
    assert window.page is window.values_page
    window.main_button.setFocus()
    QTest.keyClick(window.main_button, Qt.Key.Key_Space)
    window.finish_now()
    designs = window.compare_page.designs
    first = designs.chosen_key
    QTest.keyClick(designs, Qt.Key.Key_Down)
    assert designs.chosen_key and designs.chosen_key != first
    window.look_closer()
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert window.page is window.compare_page
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert window.isVisible() and window.page is window.compare_page


def test_enter_in_a_number_does_not_start_the_search(opened, application):
    window, _searches = opened
    window.activateWindow()
    application.processEvents()
    window.choose(forms.TUBE_LENS)
    QTest.keyClick(window.focusWidget(), Qt.Key.Key_Return)
    assert window.page is window.values_page and window.running is None


@pytest.mark.parametrize("wide_text", [False, True])
def test_nothing_is_cut_off_or_scrolls_down_to_the_size_said(opened, application, wide_text):
    window, searches = opened
    if wide_text:  # as on Linux, about a fifth wider
        font = QFont(window.font())
        font.setStretch(120)
        window.setFont(font)
    window.resize(UNSCROLLED_SIZE)

    def check():
        application.processEvents()
        assert window.size() == UNSCROLLED_SIZE
        assert window.pages_scroller.verticalScrollBar().maximum() == 0
        assert window.pages_scroller.horizontalScrollBar().maximum() == 0
        assert cut_off(window) == []

    for key in searches:
        window.choose(key)
        window.values_page.show_more(True)
        check()
        window.start()
        check()
        window.finish_now()
        check()
        window.look_closer()
        check()


def test_the_list_keeps_ties_together_and_marks_what_stands_beside(opened):
    window, searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    designs = window.compare_page.designs
    texts = [designs.item(row).text() for row in range(designs.count())]
    headings = [text for text in texts if text]
    ties = sum(each.tie_group == 1 for each in searches[forms.TUBE_LENS].report.designs)
    assert headings[0] == f"The best {ties}: equally good"
    assert headings[-1] == "To compare with"


def test_a_tile_of_the_strip_chooses_its_design(opened):
    window, searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    single = searches[forms.TUBE_LENS].report.lens_counts[0].key
    window.compare_page.strip.tiles[single].click()
    assert window.compare_page.designs.chosen_key == single
    assert window.compare_page.strip.tiles[single].isChecked()


def test_the_sizes_of_the_first_lens_have_a_row_of_their_own(application):
    report = example_report(forms.ONTO_DETECTOR)
    best = next(each.key for each in report.lens_counts if each.key)
    other = next(each.key for each in report.designs if each.key != best)
    sizes = (FirstSize('up to 1"', other), FirstSize("30 mm"), FirstSize('2"', best))
    strip = CountStrip()
    strip.show_report(dataclasses.replace(report, first_sizes=sizes))
    strip.resize(1000, 200)
    strip.show()
    application.processEvents()
    assert set(strip.size_tiles) == {best, other}
    assert strip.size_row.count() == 3 and not strip.size_row.itemAt(1).widget().isEnabled()
    chosen = []
    strip.design_chosen.connect(chosen.append)
    strip.size_tiles[other].click()
    assert chosen == [other]
    strip.mark(best)  # it has a tile in each row
    assert strip.tiles[best].isChecked() and strip.size_tiles[best].isChecked()
    assert strip.size_tiles[best].y() > strip.tiles[best].y()
    strip.show_report(report)
    assert not strip.size_tiles and not strip.size_row.count()


def renamed(design, part_number):
    parts = tuple(dataclasses.replace(part, part_number=part_number) for part in design.parts)
    return dataclasses.replace(design, parts=parts)


def test_a_row_says_how_many_lenses_and_how_long_in_place_of_their_names(application):
    design = example_report(forms.TUBE_LENS).designs[0]
    length = next(fact.value for fact in design.facts if fact.name == "Length")
    assert two_lines(design) == (f"{design.lens_count} lenses", length)
    marked = dataclasses.replace(design, title="Symmetric, 2 different lenses")
    assert two_lines(marked) == (f"Symmetric{DOT}{length}", "2 different lenses")
    bought = dataclasses.replace(design, title="Two pre-built scan lenses")
    assert two_lines(bought) == ("Two pre-built scan lenses", length)
    metrics = QFontMetrics(application.font())
    width = metrics.horizontalAdvance("Two pre-built scan")
    assert two_lines(bought, width, metrics) == ("Two pre-built scan", f"lenses{DOT}{length}")
    alone = dataclasses.replace(design, parts=design.parts[:1])
    assert two_lines(alone)[0] == design.parts[0].part_number


def test_a_large_design_of_the_users_does_not_shrink_the_other_drawings(opened, application):
    window, _searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    designs, report = window.compare_page.designs, window.report
    before = designs.pixels_per_mm
    first = report.designs[0]
    tall = dataclasses.replace(
        first.drawing.elements[0], lines=((np.array([0.0, 0.0]), np.array([-900.0, 900.0])),)
    )
    drawing = dataclasses.replace(first.drawing, elements=(tall, *first.drawing.elements[1:]))
    own = dataclasses.replace(first, key="own 1", kind=OWN, tie_group=0, drawing=drawing)
    window.compare_page.update_report(dataclasses.replace(report, own=(own,)))
    assert designs.pixels_per_mm == pytest.approx(before, rel=0.15)


def test_a_very_long_name_does_not_widen_the_window(opened, application):
    window, searches = opened
    search = searches[forms.TUBE_LENS]
    first, *others = search.report.designs
    designs = (renamed(first, "W" * 60), *others)
    search.report = dataclasses.replace(search.report, designs=designs)
    window.resize(UNSCROLLED_SIZE)
    search_to_the_end(window, forms.TUBE_LENS)
    application.processEvents()
    assert window.size() == UNSCROLLED_SIZE
    window.look_closer()
    application.processEvents()
    assert window.size() == UNSCROLLED_SIZE


def test_when_nothing_is_found_each_advice_leads_to_its_value(opened):
    window, searches = opened
    report = example_report(NOTHING)
    searches[forms.TUBE_LENS].report = report
    search_to_the_end(window, forms.TUBE_LENS)
    assert window.page is window.nothing_page
    keys = [key for key, _words in report.try_instead]
    window.nothing_page.buttons[keys.index("coating")].click()  # one that is folded away
    assert window.page is window.values_page
    assert window.focusWidget() is not None and window.focusWidget().isVisible()


def test_when_nothing_is_found_what_there_is_to_compare_with_is_a_click_away(opened):
    window, searches = opened
    nothing, found = example_report(NOTHING), example_report(forms.TUBE_LENS)
    searches[forms.TUBE_LENS].report = dataclasses.replace(nothing, beside=found.beside)
    search_to_the_end(window, forms.TUBE_LENS)
    assert window.page is window.nothing_page
    window.nothing_page.beside_button.click()
    assert window.page is window.compare_page
    assert window.compare_page.designs.chosen_key == found.beside[0].key
    assert window.compare_page.summary.text() == nothing.why_nothing
    searches[forms.TUBE_LENS].report = nothing
    search_to_the_end(window, forms.TUBE_LENS)
    assert window.nothing_page.beside_button.isHidden()


def test_nothing_is_said_of_adjustments_that_were_not_worked_out(opened):
    window, searches = opened
    search = searches[forms.TUBE_LENS]
    first = search.report.designs[0]
    unknown = dataclasses.replace(first, adjustments=(), adjustments_known=False)
    search.report = dataclasses.replace(search.report, designs=(unknown,), lens_counts=())
    search_to_the_end(window, forms.TUBE_LENS)
    pane = window.compare_page.pane
    assert not pane.build.text() and not pane.build.isVisible()


def test_the_time_left_is_said_in_round_numbers():
    def words(seconds, stage=0):
        progress = SearchProgress(0.5, ("first", "last"), stage, seconds_left=seconds)
        return time_left_text(progress)

    assert words(None) == "Working out how long it takes"
    assert words(33.0) == "About 30 seconds left"
    assert words(62.0) == "About 1 minute left"
    assert words(431.0) == "About 7 minutes left"
    assert words(5.0, stage=1) == "Nearly done"
    assert words(5.0, stage=0) == "Less than a minute left"  # an early estimate, often too short


def test_the_design_comes_before_what_tolerancing_suggests_in_the_same_words_everywhere(opened):
    window, _searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    report = window.report
    best = report.designs[0]
    practice = f"{best.value:.2f} in practice"
    places = [f"{value:.2f} {where}" for where, value in best.places]
    assert [where for where, _value in best.places] == ["middle", "edge"]
    row = window.compare_page.designs.item(1)
    texts = [row.data(Qt.ItemDataRole.AccessibleTextRole)]
    texts.append(window.compare_page.pane.verdict.text())
    texts.append(window.compare_page.strip.tiles[best.key].accessibleName())
    window.look_closer()
    texts.append(window.close_page.verdict.text())
    for text in texts:
        assert text.index(places[0]) < text.index(places[1]) < text.index(practice)
    assert "In order of the Strehl ratio in practice" in window.compare_page.order_words.text()


def test_every_page_leads_back_to_all_searches_and_a_search_goes_on(opened):
    window, searches = opened
    assert not window.all_button.isVisible()  # it is the first page
    window.choose(forms.TUBE_LENS)
    window.all_button.click()
    assert window.page is window.choose_page
    window.choose(forms.TUBE_LENS)
    window.start()
    run = searches[forms.TUBE_LENS].run
    run.fraction = 0.5
    window.poll()
    window.all_button.click()
    assert window.page is window.choose_page and window.running is run and not run.ended
    assert "Tube lens: searching" in window.running_bar.words.text()
    window.choose(forms.EXPANDER)  # another form may be filled in meanwhile
    assert window.running_bar.isVisible() and not window.main_button.isEnabled()
    window.running_bar.button.click()
    assert window.page is window.running_page and not window.running_bar.isVisible()
    window.all_button.click()
    run.fraction = 1.0
    window.poll()  # it ends while the first page shows, which stays
    assert window.page is window.choose_page and "ended" in window.running_bar.words.text()
    window.running_bar.button.click()
    assert window.page is window.compare_page and not window.running_bar.isVisible()
    window.look_closer()
    for page in (window.close_page, window.compare_page):
        window.show_page(page)
        assert window.all_button.isVisible()
    window.all_button.click()
    window.choose(forms.TUBE_LENS)
    window.go_to_step(3)  # what it found is still there
    assert window.page is window.compare_page


def test_a_search_that_fails_while_another_page_shows_says_so_there(opened):
    window, searches = opened
    window.choose(forms.TUBE_LENS)
    window.start()
    window.all_button.click()
    searches[forms.TUBE_LENS].run.problem = "the catalogue cannot be read"
    window.poll()
    assert "cannot be read" in window.running_bar.words.text()
    window.running_bar.button.click()
    assert window.page is window.values_page and "cannot be read" in window.message.text()


def test_a_limit_follows_the_cubes_until_one_is_typed(application):
    page = ValuesPage(collection_adapter.joined_form())
    start = page.values()["longest"]
    page.set_values({"cubes": 2})
    follows = page.values()["longest"]
    assert follows > start
    page.rows["longest"].boxes[0].widget.setValue(260.0)
    page.set_values({"cubes": 1})
    assert page.values()["longest"] == 260.0
    page.deleteLater()


def wait_for(is_so, most_ms: int = 5000) -> None:
    for _ in range(most_ms // 50):
        if is_so():
            return
        QTest.qWait(50)
    raise AssertionError("it did not happen")


def table_of(view) -> list[list[str]]:
    """The words in the table under a curve, row by row."""
    table = view.table
    rows = []
    for row in range(table.rowCount()):
        items = [table.itemAtPosition(row, column) for column in range(table.columnCount())]
        rows.append([item.widget().text() for item in items if item is not None])
    return [row for row in rows if row]


def test_the_strehl_ratio_at_each_angle_is_in_view_and_gets_finer(opened):
    window, searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    view = window.compare_page.pane.curve
    assert view.isVisible() and len(table_of(view)) == 1 + 3 and view.state.text()
    wait_for(lambda: len(table_of(view)) == 1 + 5)
    head, *rows = table_of(view)
    assert head == ["Angle", "In the image", "Design", "In practice"]
    assert not view.state.text()
    assert "worst angle of each build" in view.worst.text() and view.worst.isVisible()
    best = searches[forms.TUBE_LENS].report.designs[0]
    assert rows[0][2] == f"{best.places[0][1]:.2f}" and rows[-1][2] == f"{best.places[-1][1]:.2f}"
    for row, colour in zip((rows[0], rows[2], rows[4]), RAY_COLOURS, strict=True):
        assert colour in row[0]  # of the rays in the drawing
    assert "color" not in rows[1][0] and rows[1][3] == "\u2013"
    assert "Strehl ratio of the design" not in [fact.name for fact in best.facts]

    window.look_closer()
    assert table_of(window.close_page.curve) == [head, *rows]
    asked = searches[forms.TUBE_LENS].curves_asked
    window.go_back()
    QTest.qWait(250)
    assert asked == [best.key]  # it is kept


def test_a_curve_that_cannot_be_finer_says_so_and_keeps_what_is_known(opened):
    window, searches = opened
    searches[forms.TUBE_LENS].curve_problem = "no light"
    search_to_the_end(window, forms.TUBE_LENS)
    view = window.compare_page.pane.curve
    wait_for(lambda: view.state.text() == FAILED)
    assert view.state.text() == FAILED and len(table_of(view)) == 1 + 3


def test_a_search_with_no_curve_shows_none(opened):
    window, _searches = opened
    search_to_the_end(window, forms.ONTO_DETECTOR)
    assert not window.compare_page.pane.curve.isVisible()


def test_finish_now_is_pressed_once_and_goes_on_saying_so(opened, monkeypatch):
    window, searches = opened
    window.choose(forms.TUBE_LENS)
    window.start()
    run = searches[forms.TUBE_LENS].run
    run.fraction = 0.6
    window.poll()
    monkeypatch.setattr(run, "finish_now", lambda: None)  # a real search takes a while to end
    window.main_button.click()
    for _look in range(2):
        window.poll()
        assert not window.main_button.isEnabled() and window.message.text() == FINISHING
        window.go_to_step(1)
        window.show_running()
    run.fraction = 1.0
    window.poll()
    window.go_to_step(1)
    window.start()
    run = searches[forms.TUBE_LENS].run
    run.fraction = 0.6
    window.poll()
    assert window.main_button.isEnabled() and not window.message.text()


def test_the_running_page_says_what_is_searched_not_what_was_typed_since(opened):
    window, _searches = opened
    window.choose(forms.TUBE_LENS)
    window.start()
    asked = window.asked.full_text
    window.go_to_step(1)
    window.values_page.set_values({"focal_mm": 150.0})
    window.show_running()
    assert window.asked.full_text == asked and "150" not in asked


def test_opened_on_the_bench_is_not_said_of_the_next_design(opened):
    window, _searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    window.open_design()
    assert window.message.text() == OPENED
    window.compare_page.designs.choose(window.report.designs[1].key)
    assert not window.message.text()


@pytest.mark.parametrize("wide_text", [False, True])
@pytest.mark.parametrize("key", [forms.TUBE_LENS, forms.ONTO_DETECTOR, forms.BETTER_LENS])
def test_no_figure_in_the_list_is_cut_off(opened, application, key, wide_text):
    window, _searches = opened
    if wide_text:
        font = QFont(window.font())
        font.setStretch(120)
        window.setFont(font)
    search_to_the_end(window, key)
    designs, measure = window.compare_page.designs, window.report.measure
    bold, small = QFontMetrics(bold_font(designs.font())), QFontMetrics(small_font(designs.font()))
    for width in (UNSCROLLED_SIZE.width(), 1280, 1440):
        window.resize(width, 772)
        application.processEvents()
        columns = designs.columns(QRectF(0, 0, designs.viewport().width(), designs.row_height))
        for design in window.report.everything:
            figures = design_figures(measure, design, brief=True)
            assert bold.horizontalAdvance(figures) <= columns.value.width()
            practice = practice_words(measure, design, brief=True)
            assert small.horizontalAdvance(practice) <= columns.value.width()
        assert columns.text.width() > 70.0


def test_the_table_of_angles_is_whole_at_the_smallest_size(opened, application):
    window, _searches = opened
    window.resize(UNSCROLLED_SIZE)
    search_to_the_end(window, forms.TUBE_LENS)
    application.processEvents()
    pane = window.compare_page.pane
    room = pane.scroller.viewport().width()
    assert room >= pane.curve.minimumSizeHint().width()
    assert window.size() == UNSCROLLED_SIZE


def test_the_second_line_loses_whole_words_and_never_part_of_a_number(application):
    metrics = QFontMetrics(application.font())
    words = DOT.join(("3 lenses", "207 mm", "Thorlabs"))
    room = metrics.horizontalAdvance(DOT.join(("3 lenses", "20")))
    assert fitted(words, room, metrics) == "3 lenses"
    assert fitted(words, 1000.0, metrics) == words


@pytest.mark.parametrize("wide_text", [False, True])
def test_the_words_beside_the_boxes_are_whole_or_in_the_tooltip(opened, application, wide_text):
    window, searches = opened
    if wide_text:
        font = QFont(window.font())
        font.setStretch(120)
        window.setFont(font)
    window.resize(UNSCROLLED_SIZE)
    for key in searches:
        window.choose(key)
        window.values_page.show_more(True)
        application.processEvents()
        for row in window.values_page.rows.values():
            hint = row.hint
            if not hint.isVisible():
                continue
            needed = hint.heightForWidth(hint.width())
            assert needed <= row.height(), hint.text()
            assert hint.text() == row.words or hint.toolTip() == row.words


def test_the_line_about_the_number_of_lenses_stands_under_it_and_follows_it(opened, application):
    window, searches = opened
    for key in searches:
        window.choose(key)
        application.processEvents()
        row = window.values_page.rows.get("lenses")
        if row is None:  # the search for a better lens keeps their number
            continue
        rows = window.search.form.rows
        (box,) = next(each for each in rows if each.key == "lenses").boxes
        before = row.hint.text()
        assert row.hint.y() > row.height() / 3
        other = next(count for count, _name in box.choices if count != box.start)
        window.values_page.set_values({"most_lenses": other})
        assert row.hint.text() != before


def test_what_is_wrong_is_said_whole_beside_the_button_that_does_nothing(opened):
    window, _searches = opened
    window.choose(forms.TUBE_LENS)
    window.values_page.set_values({"from_nm": 1000.0, "to_nm": 900.0})
    _row, why = window.search.form.problem(window.values_page.values())
    assert why in window.message.text() and window.message.text().startswith("Wavelengths")
    window.values_page.set_values({"to_nm": 1000.0})
    assert not window.message.text()


def test_a_range_that_is_the_wrong_way_round_is_only_refused(application):
    values = {"from_nm": 800.0, "to_nm": 700.0}
    page = ValuesPage(collection_adapter.joined_form())
    page.set_values(values)  # the longest design and the drawing need the cubes alone
    assert not page.is_ready and "longer" in page.problem_words
    page.deleteLater()


def test_the_first_page_has_four_searches_two_by_two(application):
    forms_shown = [search.form for search in example_window()[0].searches.values()][:4]
    page = ChoosePage(forms_shown, {})
    assert page.columns == 2
    page.deleteLater()


def go_to_relay(window, key) -> None:
    """Choose one of the two relays in the drop-down of the form, as the user does."""
    box = window.values_page.family_box
    index = box.findData(key)
    box.setCurrentIndex(index)
    box.activated.emit(index)


def test_the_two_relays_share_a_card_and_each_has_a_form_and_a_result_of_its_own(opened):
    window, searches = opened
    names = [card.text() for card in window.choose_page.cards]
    assert names[3:] == [
        "Optical relays",
        "Tissue phantom collection path",
        "Fibre collection system",
        "Collimate or image a source",
        "A better lens",
    ]
    card = window.choose_page.cards[3]
    assert card.drawing is not None

    card.click()
    assert window.values_page.form.key == forms.SCAN_AND_TUBE
    into_objective = window.values_page
    go_to_relay(window, forms.MIRROR_RELAY)
    assert window.values_page.form.key == forms.MIRROR_RELAY
    # Each drop-down stands on its own form, and has the keyboard after the change
    for page in (into_objective, window.values_page):
        assert page.family_box.currentData() == page.form.key
    assert window.focusWidget() is window.values_page.family_box
    window.values_page.set_values({"beam_mm": 3.0, "next_mm": 5.0})
    go_to_relay(window, forms.SCAN_AND_TUBE)
    assert window.values_page.values()["beam_mm"] == 4.0  # each form keeps values of its own
    assert "next_mm" not in window.values_page.values()
    go_to_relay(window, forms.MIRROR_RELAY)
    window.show_page(window.choose_page)
    card.click()  # on the one that was used last
    assert window.values_page.values()["next_mm"] == 5.0
    window.start()
    window.finish_now()
    assert window.page is window.compare_page
    assert window.title.text() == "Relay one scan mirror onto the next"
    window.back_button.click()  # "Change the values"
    assert window.page is window.values_page and window.values_page.form.key == forms.MIRROR_RELAY
    assert searches[forms.MIRROR_RELAY].values["beam_mm"] == 3.0


def test_values_kept_from_the_one_form_for_both_goals_fill_the_mirrors_form(opened):
    window, searches = opened
    both = {**scan_and_tube_form().starting_values(), "goes_to": "mirror", "next_mm": 6.0}
    window.choose(forms.MIRROR_RELAY)
    window.values_page.set_values(both)
    window.start()
    assert "goes_to" not in searches[forms.MIRROR_RELAY].values
    window.finish_now()
    assert window.title.text() == "Relay one scan mirror onto the next"
    assert "onto 6 mm on the next mirror" in window.running_asked


def test_the_phantoms_card_is_greyed_until_the_bench_has_what_it_needs(opened, application):
    window, searches = opened
    card = window.choose_page.cards[4]
    assert card.isEnabled() and card.sentence == card.form.family.sentence
    places = [each.geometry() for each in window.choose_page.cards]
    lacks = "Your bench needs a tissue phantom as its source, and an objective after it."
    card.form = dataclasses.replace(card.form, missing=lambda: lacks)
    window.show_page(window.choose_page)  # which looks again, as does coming back to the window
    assert not card.isEnabled() and card.sentence == lacks
    card.click()
    assert window.page is window.choose_page
    # Nothing moved, and the arrow keys pass it by
    assert [each.geometry() for each in window.choose_page.cards] == places
    window.activateWindow()
    application.processEvents()
    window.choose_page.cards[3].setFocus()
    QTest.keyClick(window.choose_page.cards[3], Qt.Key.Key_Right)
    assert window.choose_page.cards[5].hasFocus()


@pytest.mark.parametrize(("width", "height", "is_whole"), [(1280, 680, True), (911, 472, False)])
def test_the_first_page_fits_or_scrolls_to_its_last_card(application, width, height, is_whole):
    window = SearchWindow(example_searches()[:9], first_page_drawings())
    window.resize(width, height)
    window.show()
    application.processEvents()
    assert (window.width(), window.height()) == (width, height)
    bars = window.pages_scroller.verticalScrollBar(), window.pages_scroller.horizontalScrollBar()
    assert (max(bar.maximum() for bar in bars) == 0) == is_whole
    last = window.choose_page.cards[-1]
    window.pages_scroller.ensureWidgetVisible(last)
    corner = last.mapTo(window.pages_scroller.viewport(), last.rect().bottomRight())
    assert window.pages_scroller.viewport().rect().contains(corner)
    window.close()
    window.deleteLater()


@pytest.mark.parametrize("where", [BEFORE, BETWEEN, BEHIND])
def test_a_free_space_is_drawn_as_long_as_it_is_and_clear_of_the_lenses(application, where):
    form = forms.tube_lens_form()
    values = {**form.starting_values(), "free_space": True, "free_where": where, "free_mm": 50.0}
    sketch = form.sketch(values)
    space = next(span for span in sketch.spans if span.is_space)
    assert space.end - space.start == 50.0
    if where == BEFORE:  # clear of the objective and of a group of lenses: midway
        lens_z = min(lens.z for lens in sketch.lenses)
        assert space.start > 0.0 and lens_z - space.end == pytest.approx(space.start)


@pytest.mark.parametrize("width_px, on_two_lines", [(460, True), (1400, False)])
def test_a_planes_name_keeps_clear_of_the_lens_beside_it(application, width_px, on_two_lines):
    form = tube_lens_adapter.joined_form()
    view = SketchView()
    view.resize(width_px, 380)
    view.show_sketch(form.sketch(form.starting_values()))
    drawn = []
    words = view._words

    def seen(painter, x, y, text, *rest):
        drawn.append(text)
        return words(painter, x, y, text, *rest)

    view._words = seen
    view.grab()
    name = "objective rear\nfocal plane" if on_two_lines else "objective rear focal plane"
    assert name in drawn


@pytest.mark.parametrize(
    "make_form", [forms.scan_lens_form, scan_and_tube_form, partial(scan_and_tube_form, None, True)]
)
def test_the_scan_angle_box_shows_its_sign_and_takes_a_plain_number(application, make_form):
    page = ValuesPage(make_form())
    row = page.rows["angle"]
    assert row.name.text() == "Scan angle"
    box = row.boxes[-1].widget  # of the relay, behind the choice of how the angle is given
    assert box.text() == "\u00b1 13.0\u00b0"
    box.selectAll()
    QTest.keyClicks(box, "11")
    QTest.keyClick(box, Qt.Key.Key_Return)
    assert box.text() == "\u00b1 11.0\u00b0" and page.values()["angle_deg"] == 11.0
    page.deleteLater()


# ------------------------------------------------------------------ ticks and Compare (#593)


def compared_page(window, key=forms.TUBE_LENS):
    """The compare page after a search of that key, and its list."""
    search_to_the_end(window, key)
    return window.compare_page, window.compare_page.designs


def click(box) -> None:
    QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=box.rect().center())


def test_designs_are_ticked_without_being_selected_and_compare_needs_two(opened):
    window, _searches = opened
    page, designs = compared_page(window)
    keys = [design.key for design in designs.report.everything]
    assert set(designs.tick_boxes) == set(keys)  # bought ones and the others too
    assert not page.compare_button.isEnabled() and "two" in page.compare_button.toolTip()
    chosen = designs.chosen_key
    click(designs.tick_boxes[keys[2]])
    assert designs.ticked_keys == [keys[2]] and designs.chosen_key == chosen
    assert not page.compare_button.isEnabled()
    click(designs.tick_boxes[keys[1]])
    assert designs.ticked_keys == [keys[1], keys[2]]  # in the order of the list
    assert page.compare_button.isEnabled()
    designs.choose(keys[3])  # another row: the ticks stay
    assert designs.ticked_keys == [keys[1], keys[2]]
    box = designs.tick_boxes[keys[1]]
    assert box.accessibleName() == f"Compare {designs.report.find(keys[1]).name}"


def test_space_ticks_the_selected_design(opened):
    window, _searches = opened
    _page, designs = compared_page(window)
    first = designs.chosen_key
    QTest.keyClick(designs, Qt.Key.Key_Space)
    assert designs.ticked_keys == [first]
    QTest.keyClick(designs, Qt.Key.Key_Down)
    QTest.keyClick(designs, Qt.Key.Key_Space)
    assert len(designs.ticked_keys) == 2
    QTest.keyClick(designs, Qt.Key.Key_Space)
    assert designs.ticked_keys == [first]


def test_no_more_can_be_ticked_than_the_page_takes(opened):
    window, _searches = opened
    _page, designs = compared_page(window)
    keys = [design.key for design in designs.report.everything]
    for key in keys[:MOST_COMPARED]:
        click(designs.tick_boxes[key])
    other = designs.tick_boxes[keys[MOST_COMPARED]]
    assert not other.isEnabled() and str(MOST_COMPARED) in other.toolTip()
    chosen = designs.chosen_key
    click(other)  # greyed: nothing happens, and the row is not selected either
    assert len(designs.ticked_keys) == MOST_COMPARED and designs.chosen_key == chosen
    designs.choose(keys[MOST_COMPARED])
    QTest.keyClick(designs, Qt.Key.Key_Space)
    assert len(designs.ticked_keys) == MOST_COMPARED
    assert str(MOST_COMPARED) in window.message.text()
    click(designs.tick_boxes[keys[0]])
    assert other.isEnabled()


def test_ticks_go_when_a_new_search_starts(opened):
    window, _searches = opened
    _page, designs = compared_page(window)
    QTest.keyClick(designs, Qt.Key.Key_Space)
    window.show_page(window.choose_page)
    window.show_running()  # back to the same results
    assert len(designs.ticked_keys) == 1
    window.show_page(window.values_page)
    window.start()
    window.finish_now()
    assert designs.ticked_keys == []


def test_compare_hands_the_ticked_designs_to_the_comparison_page(opened, monkeypatch):
    window, _searches = opened
    page, designs = compared_page(window)
    keys = [design.key for design in designs.report.everything]
    benches = {key: OpticalState() for key in keys}
    judged = {key: OpticalState() for key in keys}
    window.search.design, window.search.judged = benches.__getitem__, judged.__getitem__
    asked = []
    monkeypatch.setattr(window.comparison, "open", lambda *given: asked.append(given))
    for key in (keys[-1], keys[0]):
        click(designs.tick_boxes[key])
    geometry = designs.geometry()
    page.compare_button.click()
    ((compared, searched_for, scene),) = asked
    assert searched_for == "Tube lens" and scene is None  # only a collection path has one
    assert compared[0].judged is judged[keys[0]]  # not the bench to open, which is another
    assert compared[0].state is benches[keys[0]] and compared[1].state is benches[keys[-1]]
    first = designs.report.find(keys[0])
    assert compared[0].figures.practice == first.value  # in practice, as the list has it
    assert compared[0].figures.low == first.low and compared[0].figures.length_mm > 0
    assert compared[0].name == designs.report.find(keys[0]).name
    assert compared[1].note == designs.report.find(keys[-1]).title
    window.comparison.stage.emit("Building the comparison of 2 designs\u2026", "Building\u2026")
    assert page.compare_button.text() == "Building\u2026" and not page.compare_button.isEnabled()
    assert "2 designs" in window.message.text() and designs.geometry() == geometry
    window.comparison.stage.emit("Shown", None)
    assert page.compare_button.text() == "Compare" and page.compare_button.isEnabled()


def test_designs_with_the_same_parts_have_names_of_their_own():
    report = example_report(forms.TUBE_LENS)
    first = report.designs[0]
    twin = dataclasses.replace(first, key="twin")
    report = dataclasses.replace(report, designs=(first, twin))
    (name, _note), (other, _other_note) = compared_names(report, [first.key, "twin"])
    assert name == first.name and other == f"{first.name} (2)"


def test_the_form_lowers_the_number_of_lenses_that_would_take_hours(opened):
    """Every pair of cubes: at most three lenses, and the user's own number again after that."""
    window, _searches = opened
    window.choose(forms.ONTO_DETECTOR)
    page = window.values_page
    lenses = page.rows["lenses"].boxes[0]
    four, five = lenses.widget.findChildren(QPushButton)[2:]
    assert page.values()["most_lenses"] == 4 and four.isEnabled()
    page.set_values({"cubes": 2, "cube": ANY_CUBE})
    assert page.values()["most_lenses"] == 3 and page.is_ready
    assert not four.isEnabled() and not five.isEnabled() and "takes hours" in four.toolTip()
    assert page.rows["lenses"].words.startswith("At most 3 with every pair of cubes")
    page.set_values({"cube": USUAL_CUBE})  # chosen again
    assert page.values()["most_lenses"] == 4 and four.isEnabled() and not four.toolTip()
    page.set_values({"cube": ANY_CUBE})
    lenses.widget.findChildren(QPushButton)[0].click()  # the user's own choice stays
    page.set_values({"cubes": 1})
    assert page.values()["most_lenses"] == 2


def with_uses(design, together):
    """The design with figures for 800 and 1040 nm, each alone and in one focus."""
    uses = tuple(
        UseFigures(use, value, value - 0.02, value + 0.02, builds=(value,) * 5)
        for use, value in (
            ((800.0,), design.value),
            ((1040.0,), design.value),
            ((800.0, 1040.0), together),
        )
    )
    return dataclasses.replace(design, uses=uses)


def test_the_use_of_the_wavelengths_is_chosen_after_the_search(opened, application):
    window, searches = opened
    search = searches[forms.TUBE_LENS]
    designs = search.report.designs
    figures = [0.5 + 0.03 * number for number in range(len(designs))]
    marked = tuple(map(with_uses, designs, figures))
    search.report = dataclasses.replace(search.report, designs=marked)
    search_to_the_end(window, forms.TUBE_LENS)
    page = window.compare_page
    application.processEvents()
    assert page.uses.isVisible() and page.uses.use is None
    first = page.designs.chosen_key
    page.designs.tick([first])
    beside = [page.uses.way.geometry(), page.designs.width()]

    page.uses.way.setCurrentText(TWO)
    application.processEvents()
    assert page.uses.use == (800.0, 1040.0)
    assert [page.uses.way.geometry(), page.designs.width()] == beside  # nothing moves
    assert window.report.designs[0].key == designs[-1].key  # the best for the two
    assert page.designs.chosen_key == first and page.designs.ticked_keys == [first]
    assert page.pane.uses.isVisible() and "800 + 1040 nm" in page.pane.uses.accessibleName()
    window.look_closer()
    assert not window.close_page.uses.isHidden()

    page.uses.way.setCurrentText(ONE)
    assert window.report is window.result.report


def test_a_search_judged_in_one_way_offers_no_choice(opened):
    window, _searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    assert window.compare_page.uses.isHidden() and window.compare_page.pane.uses.isHidden()


def test_a_design_with_simulated_builds_asks_for_a_tolerance_analysis(opened):
    window, searches = opened
    search_to_the_end(window, forms.TUBE_LENS)
    words = window.compare_page.pane.whole_bench
    assert words.isVisible() == searches[forms.TUBE_LENS].report.measure.in_practice
    assert words.isVisible() and "tolerance analysis" in words.text()


def test_the_tube_lens_search_starts_on_scanning_where_a_mirror_scans():
    """On the bench as it is when the form is first opened (#646)."""
    from raycrafter import Bench
    from raycrafter.control.lens_search_jobs import LensSearchJobs, TubeSearch
    from raycrafter.core.search_forms import FOR_CAMERA, FOR_SCANNING, USED_FOR

    bench = Bench(empty=True)
    search = TubeSearch(bench.state, LensSearchJobs())
    assert search.form_to_start().starting_values()[USED_FOR] == FOR_CAMERA
    bench.add_scanner("GVS001", 10.0)
    assert search.form_to_start().starting_values()[USED_FOR] == FOR_SCANNING
