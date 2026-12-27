"""GUI tests: View > Parts list… (#594): the table, the bench's selection, following the design."""

import csv

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QDesktopServices, QGuiApplication
from PyQt6.QtTest import QTest

from raycrafter.core.model import OpticalModel
from raycrafter.core.parts_list import COLUMNS, OTHER_HEADING
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.parts_list_window import MENU_ENTRY, PartsListWindow


def bench() -> OpticalModel:
    """Two equal catalogue lenses and an ideal one."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    model.add_lens("AC254-100-A")
    model.insert_element(model.make_paraxial_lens(100.0, 150.0))
    return model


def opened(model: OpticalModel) -> tuple[MainWindow, PartsListWindow]:
    window = MainWindow(model, focus_on_start=False)
    window.show()
    window.parts_list_action.trigger()
    assert window.parts_window is not None
    return window, window.parts_window


def texts(parts_window: PartsListWindow, column: int) -> list[str]:
    table = parts_window.table
    items = [table.item(row, column) for row in range(table.rowCount())]
    return ["" if item is None else item.text() for item in items]


def test_the_view_menu_opens_the_list(application):
    window, parts_window = opened(bench())

    assert window.parts_list_action.text() == MENU_ENTRY
    assert parts_window.isVisible()
    assert texts(parts_window, 0) == ["To order", "2", OTHER_HEADING, "1"]
    assert texts(parts_window, 2)[1] == "AC254-100-A"


def test_a_click_on_a_row_selects_its_elements_in_turn(application):
    window, parts_window = opened(bench())

    parts_window.table.cellClicked.emit(1, 3)
    assert window.side_view.selected_index == 0
    parts_window.table.cellClicked.emit(1, 3)
    assert window.side_view.selected_index == 1
    parts_window.table.cellClicked.emit(3, 3)
    assert window.side_view.selected_index == 2
    parts_window.table.cellClicked.emit(0, 0)  # a heading selects nothing
    assert window.side_view.selected_index == 2


def test_a_row_of_several_elements_says_to_click_again(application):
    window, parts_window = opened(bench())

    assert "Click again" in parts_window.table.item(1, 0).toolTip()
    assert parts_window.table.item(3, 0).toolTip() == ""


def test_a_click_in_the_page_column_opens_the_suppliers_page(application, monkeypatch):
    opened_pages = []
    monkeypatch.setattr(
        QDesktopServices, "openUrl", lambda url: opened_pages.append(url.toString())
    )
    window, parts_window = opened(bench())

    parts_window.table.cellClicked.emit(1, 5)

    assert opened_pages == ["https://www.thorlabs.com/thorproduct.cfm?partnumber=AC254-100-A"]


def test_the_list_follows_the_design_once_it_settles(application):
    window, parts_window = opened(bench())

    window.model.add_lens("LA1509-A")
    window.show_new_design()
    window.finish_pending_redraw()
    window.update_slow_plots()

    assert "LA1509-A" in texts(parts_window, 2)


def settle(window: MainWindow) -> None:
    window.finish_pending_redraw()
    window.update_slow_plots()


def test_the_list_follows_the_detector_undo_and_an_emptied_bench(application):
    window, parts_window = opened(bench())

    window.model.set_detector(part_number="PDA45")
    window.request_update()
    settle(window)
    assert "PDA45" in texts(parts_window, 2)
    window.undo()
    settle(window)
    assert "PDA45" not in texts(parts_window, 2)
    while window.model.state.elements:
        window.model.delete_element(0)
    window.show_new_design()
    settle(window)
    assert parts_window.pages.currentWidget() is parts_window.empty_label


def test_a_click_after_the_design_has_changed_finds_the_same_element(application):
    window, parts_window = opened(bench())

    window.model.delete_element(0)  # the list has not followed yet
    parts_window.table.cellClicked.emit(3, 3)
    assert window.side_view.selected_index == 1  # the ideal lens, where it is now
    while window.model.state.elements:
        window.model.delete_element(0)
    parts_window.table.cellClicked.emit(3, 3)  # nothing left to select


def test_the_table_works_with_the_keyboard(application):
    window, parts_window = opened(bench())
    table = parts_window.table

    table.setFocus()
    table.setCurrentCell(1, 3)
    QTest.keyClick(table, Qt.Key.Key_Return)
    assert window.side_view.selected_index == 0
    QTest.keyClick(table, Qt.Key.Key_Return)
    assert window.side_view.selected_index == 1
    QTest.keyClick(table, Qt.Key.Key_Down)
    QTest.keyClick(table, Qt.Key.Key_Down)
    QTest.keyClick(table, Qt.Key.Key_Enter)
    assert window.side_view.selected_index == 2
    QTest.keyClick(table, Qt.Key.Key_Escape)
    assert not parts_window.isVisible()


def test_a_closed_list_does_nothing(application, monkeypatch):
    window, parts_window = opened(bench())
    parts_window.close()
    listed = []
    monkeypatch.setattr(parts_window, "_list_bench", lambda: listed.append(True))

    window.model.add_lens("LA1509-A")
    window.show_new_design()
    window.finish_pending_redraw()
    window.update_slow_plots()

    assert not listed


def test_an_empty_bench_shows_one_sentence(application):
    window, parts_window = opened(OpticalModel(empty=True))

    assert parts_window.pages.currentWidget() is parts_window.empty_label
    assert not parts_window.copy_button.isEnabled() and not parts_window.save_button.isEnabled()


def test_copy_and_save_give_the_table(application, tmp_path):
    window, parts_window = opened(bench())

    parts_window.copy()
    lines = QGuiApplication.clipboard().text().splitlines()
    assert lines[0].split("\t") == list(COLUMNS)
    path = tmp_path / "parts.csv"
    parts_window.write_csv(path)

    assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # so that Excel reads the characters
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0] == list(COLUMNS) and rows[1][2] == "AC254-100-A"
    assert parts_window.table.editTriggers() == parts_window.table.EditTrigger.NoEditTriggers
    assert parts_window.windowModality() == Qt.WindowModality.NonModal
