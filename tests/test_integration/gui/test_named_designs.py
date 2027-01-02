"""GUI tests: the named designs' bar in the context bar (#81)."""

import time
from urllib.request import Request, urlopen

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from raycrafter.core.state import BeamField
from raycrafter.gui import comparison_opener
from raycrafter.gui.main_window import MainWindow


@pytest.fixture
def window(application):
    window = MainWindow()
    window.resize(1600, 900)  # room for the designs beside the fields' controls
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


def test_a_design_keeps_its_changes_without_asking(window, monkeypatch):
    bar = window.design_bar
    keep(window, monkeypatch, "Straight")
    window.model.state.fields[0].angle_deg = 1.0
    settle(window)
    keep(window, monkeypatch, "Tilted")  # "Straight" stays as it was
    assert window.model.named_designs[0].state.fields[0].angle_deg == 0.0
    window.model.state.fields[0].angle_deg = 2.0
    settle(window)
    assert shown(window) == ["Straight", "Tilted"]

    bar.choose("Straight")
    assert window.model.state.fields[0].angle_deg == 0.0
    assert bar.design_box.currentData() == "Straight"
    settle(window)
    window.undo()  # choosing is an undo step
    assert window.model.state.fields[0].angle_deg == 2.0

    window.redo()
    bar.choose("Tilted")
    assert window.model.state.fields[0].angle_deg == 2.0


def test_renaming_and_deleting(window, monkeypatch):
    bar = window.design_bar
    keep(window, monkeypatch, "Old")
    monkeypatch.setattr(bar, "ask_name_and_note", lambda *_: ("New", "a note"))
    bar.edit_action.trigger()
    assert shown(window) == ["New"]
    monkeypatch.setattr(bar, "confirm_deletion", lambda _name: False)
    bar.delete_action.trigger()
    assert shown(window) == ["New"]
    window.model.add_lens("LA1708-A")
    settle(window)
    monkeypatch.setattr(bar, "confirm_deletion", lambda _name: True)
    bar.delete_action.trigger()
    assert window.model.named_designs == [] and bar.design_box.isHidden()
    assert window.model.state.elements == []  # the last design takes the bench with it


def test_deleting_shows_the_design_shown_before(window, monkeypatch):
    bar = window.design_bar
    for name, angle in (("A", 0.0), ("B", 1.0), ("C", 2.0)):
        window.model.state.fields[0].angle_deg = angle
        keep(window, monkeypatch, name)
    bar.choose("A")
    bar.choose("B")
    monkeypatch.setattr(bar, "confirm_deletion", lambda _name: True)

    bar.delete_action.trigger()

    assert shown(window) == ["A", "C"] and bar.design_box.currentData() == "A"
    assert window.model.state.fields[0].angle_deg == 0.0
    assert not window.model.design_is_edited()


def test_a_name_in_use_is_refused_with_a_message(window, monkeypatch):
    keep(window, monkeypatch, "Same")
    keep(window, monkeypatch, "Same")
    assert len(window.model.named_designs) == 1
    assert "already" in window.statusBar().currentMessage()


def test_compare_shows_its_progress_and_when_the_page_is_shown(window, monkeypatch, application):
    opened = []
    monkeypatch.setattr(comparison_opener.webbrowser, "open", opened.append)
    bar = window.design_bar
    keep(window, monkeypatch, "One")
    window.model.state.fields[0].angle_deg = 1.0
    bar.compare_button.click()
    # Pressed in and greyed out, saying what it is doing, until the page is shown.
    assert bar.compare_button.isChecked() and not bar.compare_button.isEnabled()
    assert bar.compare_button.text() == "Building…"
    for _ in range(600):
        application.processEvents()
        if opened:
            break
        time.sleep(0.1)
    assert opened and opened[0].startswith("http://127.0.0.1:")
    assert bar.compare_button.text() == "Opening…" and bar.compare_button.isChecked()

    # As the browser would: fetch the page, then say it is shown.
    page = urlopen(opened[0]).read().decode("utf-8")
    assert "<h2>One</h2>" in page and "(edited)" not in page  # shown as the bench has it
    urlopen(Request(opened[0] + "shown", method="POST")).read()
    for _ in range(50):
        application.processEvents()
        if bar.compare_button.isEnabled():
            break
        time.sleep(0.05)
    assert bar.compare_button.isEnabled() and not bar.compare_button.isChecked()
    assert bar.compare_button.text() == "Compare"
    assert "shown in your web browser" in window.statusBar().currentMessage()
    bar.stop()


def test_a_page_never_shown_frees_the_button(window, monkeypatch):
    bar = window.design_bar
    bar.comparison._tell("Sending…", "Opening…")
    assert not bar.compare_button.isEnabled()
    bar.comparison.not_shown()
    assert bar.compare_button.isEnabled() and bar.compare_button.text() == "Compare"


def test_option_arrows_step_through_the_designs_not_the_tabs(window, monkeypatch, application):
    for name in ("A", "B", "C"):
        window.model.state.fields[0].angle_deg = {"A": 0.0, "B": 1.0, "C": 2.0}[name]
        keep(window, monkeypatch, name)
    tabs = window.tabs_holding(window.spot_panel)
    tab_bar = tabs.tabBar()
    tab_bar.setFocus()
    application.processEvents()
    tab_before = tabs.currentIndex()
    QTest.keyClick(tab_bar, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)
    assert window.model.current_design() == "A"  # round from the last
    QTest.keyClick(tab_bar, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier)
    assert window.model.current_design() == "C"
    assert tabs.currentIndex() == tab_before


def test_with_no_designs_the_shortcut_says_so(window):
    window.design_bar.choose_neighbour(1)
    assert "no designs" in window.statusBar().currentMessage()


def focused_and_defocused(window) -> None:
    """Two kept designs, with "Focused" chosen and "Lock focus" on."""
    model = window.model
    model.autofocus()
    model.add_named_design("Focused")
    model.state.image_z += 30.0
    model.add_named_design("Defocused")
    window.design_bar.choose("Focused")
    window.lock_focus_button.setChecked(True)
    window.recompute_and_redraw()


def choose(window, name: str) -> None:
    window.design_bar.choose(name)
    window.recompute_and_redraw()


def test_lock_focus_comes_back_at_a_design_it_would_not_move(window):
    focused_and_defocused(window)

    for _round in range(2):
        choose(window, "Defocused")
        assert not window.lock_focus_button.isChecked()
        choose(window, "Focused")
        assert window.lock_focus_button.isChecked()
        assert "back on" in window.statusBar().currentMessage()
        assert not window.model.design_is_edited()


def test_lock_focus_stays_off_once_the_user_has_used_the_button(window):
    focused_and_defocused(window)
    choose(window, "Defocused")
    window.lock_focus_button.setChecked(True)  # the user turns it on ...
    window.lock_focus_button.setChecked(False)  # ... and off again
    window.model.undo()

    choose(window, "Focused")

    assert not window.lock_focus_button.isChecked()


def test_a_collapsed_design_bar_offers_the_designs_and_actions_in_a_menu(window, monkeypatch):
    """Issue #128: in a narrow window the controls are one button with a menu."""
    bar = window.design_bar
    keep(window, monkeypatch, "Straight")
    window.model.state.fields[0].angle_deg = 2.0
    settle(window)
    keep(window, monkeypatch, "R&D")
    bar.set_compact(True)
    assert bar.design_box.isHidden() and not bar.compact_button.isHidden()
    assert bar.compact_button.text().startswith("R&&D")  # shown as "R&D"

    def entries() -> dict:
        bar.fill_compact_menu()
        return {action.text(): action for action in bar.compact_menu.actions() if action.text()}

    assert list(entries())[:2] == ["R&&D", "Straight"]  # the current one first
    assert entries()["R&&D"].isChecked()
    entries()["Straight"].trigger()
    assert window.model.current_design() == "Straight"
    assert bar.compact_button.text().startswith("Straight")

    bar.set_compact(False)
    assert not bar.design_box.isHidden() and bar.compact_button.isHidden()


# ---------------------------------------------------------------- what survives a switch (#247)


def two_designs_with_fields(window, second_angles: list[float]) -> None:
    """ "First" has beams at 0, 2 and 5 degrees; "Second" is the same with these angles."""
    model = window.model
    model.state.fields = [BeamField(angle_deg=angle) for angle in (0.0, 2.0, 5.0)]
    model.state.selected_field_index = 0
    model.add_named_design("First")
    model.state.fields = [BeamField(angle_deg=angle) for angle in second_angles]
    model.state.selected_field_index = 0
    model.add_named_design("Second")
    window.design_bar.choose("First")
    window.recompute_and_redraw()


def test_the_focus_rays_field_stays_at_its_angle_across_a_switch(window):
    two_designs_with_fields(window, [5.0, 0.0, 2.0])  # the same angles in another order
    panel = window.focal_rays_panel
    window.show_tab(panel)
    window.select_field(1)  # +2 degrees
    settle(window)
    assert panel.entry_box.currentText() == "+2.0 deg"

    choose(window, "Second")
    settle(window)

    assert window.model.state.selected_field_index == 2
    assert panel.entry_box.currentText() == "+2.0 deg"
    assert window.tabs_holding(panel).currentWidget() is panel  # the chosen tab stays


def test_the_footprint_surface_and_tab_stay_across_a_switch(window):
    two_designs_with_fields(window, [0.0, 2.0, 5.0])
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    settle(window)
    image_plane = panel.surface_box.findText("Image plane")
    assert image_plane >= 0
    panel.surface_box.activated.emit(image_plane)
    settle(window)
    chosen = panel.chosen_key

    choose(window, "Second")
    settle(window)

    assert panel.chosen_key == chosen
    assert window.tabs_holding(panel).currentWidget() is panel
    assert panel.surface_box.currentText() == "Image plane"


def test_an_open_report_is_told_the_new_name_of_a_design(window, monkeypatch):
    """The report's title names the design where there are several; renaming changes no bench."""
    titles = []
    monkeypatch.setattr(
        window.reports, "design_settled", lambda: titles.append(window.reports.report_title())
    )
    model = window.model
    model.add_named_design("First")
    model.state.image_z += 1.0
    model.add_named_design("Second")
    monkeypatch.setattr(window.design_bar, "ask_name_and_note", lambda *_: ("Renamed", ""))
    window.design_bar.edit()
    assert titles[-1].endswith(": Renamed")


@pytest.mark.parametrize("lock_focus", [False, True])
def test_switching_saved_designs_does_not_say_edited(window, monkeypatch, tmp_path, lock_focus):
    window.lock_focus_button.setChecked(lock_focus)
    settle(window)
    keep(window, monkeypatch, "Straight")
    window.model.state.fields[0].angle_deg = 1.0
    settle(window)
    keep(window, monkeypatch, "Tilted")
    window.model.save_project(tmp_path / "two.raycrafter")
    for name in ("Straight", "Tilted", "Straight"):
        window.design_bar.choose(name)
        settle(window)
        window.files.update_title()
        assert "(edited)" not in window.side_view.document_name.full_name, name
        assert not window.isWindowModified(), name

    window.model.state.fields[0].angle_deg = 3.0
    settle(window)
    window.files.update_title()
    assert window.isWindowModified()
