"""GUI tests: the named designs' bar in the context bar (#81)."""

import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from raycrafter.gui import design_bar
from raycrafter.gui.main_window import MainWindow


@pytest.fixture
def window(application):
    window = MainWindow()
    window.show()
    yield window
    window.close()


def settle(window: MainWindow) -> None:
    window.recompute_and_redraw()
    window.slow_timer.stop()
    window.update_slow_plots()


def keep(window, monkeypatch, name: str, note: str = "") -> None:
    monkeypatch.setattr(window.design_bar, "ask_name_and_note", lambda *_: (name, note))
    window.design_bar.add_button.click()


def shown(window) -> list[str]:
    box = window.design_bar.design_box
    return [box.itemText(row) for row in range(box.count())]


def test_with_no_designs_only_keeping_one_is_offered(window):
    bar = window.design_bar
    assert not bar.add_button.isHidden() and bar.add_button.text() == "+ Keep design"
    assert bar.design_box.isHidden() and bar.compare_button.isHidden()


def test_keeping_choosing_and_the_edited_mark(window, monkeypatch):
    bar = window.design_bar
    keep(window, monkeypatch, "Straight")
    assert shown(window) == ["Straight"] and not bar.design_box.isHidden()
    assert window.model.has_unsaved_changes()

    window.model.state.fields[0].angle_deg = 2.0
    settle(window)
    assert shown(window) == ["Straight (edited)"] and bar.update_button.isEnabled()
    keep(window, monkeypatch, "Tilted")
    assert shown(window) == ["Straight", "Tilted"] and not bar.update_button.isEnabled()

    bar.choose("Straight")
    assert window.model.state.fields[0].angle_deg == 0.0
    assert bar.design_box.currentData() == "Straight"
    settle(window)
    window.undo()  # choosing is an undo step
    assert window.model.state.fields[0].angle_deg == 2.0


@pytest.mark.parametrize(
    "answer, kept_angle, bench_angle",
    [(design_bar.UPDATE, 3.0, 0.0), (design_bar.DISCARD, 0.0, 0.0), (design_bar.CANCEL, 0.0, 3.0)],
)
def test_changes_are_asked_about_before_another_design(
    window, monkeypatch, answer, kept_angle, bench_angle
):
    keep(window, monkeypatch, "A")
    keep(window, monkeypatch, "B")
    window.model.state.fields[0].angle_deg = 3.0
    monkeypatch.setattr(window.design_bar, "ask_before_leaving", lambda _current: answer)
    window.design_bar.choose("A")
    assert window.model.named_designs[1].state.fields[0].angle_deg == kept_angle
    assert window.model.state.fields[0].angle_deg == bench_angle


def test_renaming_and_forgetting(window, monkeypatch):
    bar = window.design_bar
    keep(window, monkeypatch, "Old")
    monkeypatch.setattr(bar, "ask_name_and_note", lambda *_: ("New", "a note"))
    bar.edit_action.trigger()
    assert shown(window) == ["New"]
    monkeypatch.setattr(bar, "confirm_removal", lambda _name: False)
    bar.remove_action.trigger()
    assert shown(window) == ["New"]
    monkeypatch.setattr(bar, "confirm_removal", lambda _name: True)
    bar.remove_action.trigger()
    assert window.model.named_designs == [] and bar.design_box.isHidden()


def test_a_name_in_use_is_refused_with_a_message(window, monkeypatch):
    keep(window, monkeypatch, "Same")
    keep(window, monkeypatch, "Same")
    assert len(window.model.named_designs) == 1
    assert "already" in window.statusBar().currentMessage()


def test_compare_builds_a_page_and_opens_it(window, monkeypatch, application):
    opened = []
    monkeypatch.setattr(design_bar.webbrowser, "open", opened.append)
    keep(window, monkeypatch, "One")
    window.model.state.fields[0].angle_deg = 1.0
    window.design_bar.compare()
    assert not window.design_bar.compare_button.isEnabled()  # while it builds
    for _ in range(600):
        application.processEvents()
        if opened:
            break
        time.sleep(0.1)
    assert opened and opened[0].endswith(".html")
    page = Path(unquote(urlsplit(opened[0]).path)).read_text(encoding="utf-8")
    assert "<h2>One</h2>" in page and "<h2>One (edited)</h2>" in page
    assert window.design_bar.compare_button.isEnabled()


def test_option_arrows_step_through_the_designs_not_the_tabs(window, monkeypatch, application):
    for name in ("A", "B", "C"):
        window.model.state.fields[0].angle_deg = {"A": 0.0, "B": 1.0, "C": 2.0}[name]
        keep(window, monkeypatch, name)
    tab_bar = window.spot_tabs.tabBar()
    tab_bar.setFocus()
    application.processEvents()
    tab_before = window.spot_tabs.currentIndex()
    QTest.keyClick(tab_bar, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)
    assert window.model.current_design() == "A"  # round from the last
    QTest.keyClick(tab_bar, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier)
    assert window.model.current_design() == "C"
    assert window.spot_tabs.currentIndex() == tab_before


def test_with_no_designs_the_shortcut_says_so(window):
    window.design_bar.choose_neighbour(1)
    assert "no designs" in window.statusBar().currentMessage()
