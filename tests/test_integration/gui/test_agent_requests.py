"""GUI tests: when the window carries out what an agent asks, and what it answers."""

import threading
import time
from pathlib import Path

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QComboBox, QDialog, QFileDialog

from raycrafter.control.link import LinkClient
from raycrafter.gui import agent_link as agent_link_module
from raycrafter.gui import main_window, recent_files
from raycrafter.gui.agent_link import AgentLink
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model

from .helpers import click_gap_label

WAIT_S = 30.0


@pytest.fixture
def window_and_client(application, tmp_path):
    window = MainWindow(act508_model())
    window.model.add_lens("AC254-050-A")
    window.model.add_lens("AC254-100-A")
    window.show()
    window.show_new_design()
    window.finish_pending_redraw()
    link = AgentLink(window, tmp_path / "agent_link.json")
    link.start()
    yield window, LinkClient(tmp_path / "agent_link.json")
    link.stop()
    window.close()


def start_call(client, tool_name, **arguments):
    """Make an agent's call from a thread, as the MCP server does."""
    outcome = {}

    def call():
        try:
            outcome["result"] = client.call(tool_name, arguments)
        except Exception as error:  # handed back to the test
            outcome["error"] = error

    thread = threading.Thread(target=call)
    thread.start()
    return thread, outcome


def run_events_for(application, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        application.processEvents()
        time.sleep(0.005)


def finish(application, thread):
    deadline = time.monotonic() + WAIT_S
    while thread.is_alive():
        assert time.monotonic() < deadline, "timed out"
        application.processEvents()
        time.sleep(0.005)


def names(window):
    return [element.part_number for element in window.model.state.elements]


# ------------------------------------------------------------------ menus and dialogs (#516)


def test_an_edit_waits_for_an_open_menu_so_the_users_choice_hits_the_right_element(
    application, window_and_client
):
    window, client = window_and_client
    first, second, third = names(window)
    menu = window.build_element_menu(1)
    menu.popup(window.mapToGlobal(window.rect().center()))
    assert application.activePopupWidget() is menu

    thread, outcome = start_call(client, "delete_element", element=0)
    run_events_for(application, 0.3)
    assert names(window) == [first, second, third]  # held back

    delete = next(action for action in menu.actions() if action.text().startswith("Delete"))
    menu.close()
    delete.trigger()
    assert names(window) == [first, third]  # the element the menu was opened on
    finish(application, thread)
    assert names(window) == [third]
    assert len(outcome["result"]["elements"]) == 1


def test_a_reading_call_does_not_wait_but_keeps_its_place_behind_an_edit(
    application, window_and_client
):
    window, client = window_and_client
    dialog = QDialog(window)
    dialog.setModal(True)
    dialog.show()
    reading, read = start_call(client, "get_design")
    finish(application, reading)
    assert len(read["result"]["elements"]) == 3

    editing, _edited = start_call(client, "delete_element", element=0)
    run_events_for(application, 0.2)
    reading, read = start_call(client, "get_design")
    run_events_for(application, 0.2)
    assert editing.is_alive() and reading.is_alive()
    dialog.close()
    finish(application, editing)
    finish(application, reading)
    assert len(read["result"]["elements"]) == 2  # it sees the edit made before it


def test_an_edit_given_up_behind_a_drop_down_says_why_and_never_runs(
    application, window_and_client, monkeypatch
):
    window, client = window_and_client
    monkeypatch.setattr(agent_link_module, "REQUEST_TIMEOUT_S", 0.3)
    box = QComboBox(window)
    box.addItems(["a", "b"])
    box.show()
    box.showPopup()
    assert application.activePopupWidget() is not None
    thread, outcome = start_call(client, "delete_element", element=0)
    finish(application, thread)
    assert "menu or dialog is open" in str(outcome["error"])
    box.hidePopup()
    run_events_for(application, 0.3)
    assert len(window.model.state.elements) == 3


def test_a_request_that_opens_a_dialog_itself_finishes(
    application, window_and_client, tmp_path, monkeypatch
):
    """Opening from the browser asks about unsaved changes, inside the request: another agent's
    edit waits for the answer, and neither blocks the other for ever."""
    window, client = window_and_client
    saved = act508_model()
    saved.save_project(tmp_path / "saved.raycrafter")
    data = (tmp_path / "saved.raycrafter").read_bytes()
    monkeypatch.setattr(agent_link_module, "download_design", lambda _file: data)
    dialog = QDialog(window)

    def ask(_action_text):
        return dialog.exec() == QDialog.DialogCode.Accepted

    monkeypatch.setattr(window.files, "ready_to_replace", ask)
    answers = []
    opening = threading.Thread(
        target=lambda: answers.append(window.agent_link.open_from_browser("a.raycrafter"))
    )
    opening.start()

    calls = []

    def ask_for_an_edit_then_answer():
        calls.append(start_call(client, "add_lens", part_number="AC254-050-A"))
        agent_link_module.QTimer.singleShot(300, dialog.accept)

    agent_link_module.QTimer.singleShot(200, ask_for_an_edit_then_answer)
    finish(application, opening)
    assert "Opened a.raycrafter" in answers[0]
    thread, outcome = calls[0]
    finish(application, thread)
    assert len(outcome["result"]["elements"]) == 2  # added to the design just opened


# ------------------------------------------------------------------ Lock focus (#515)

SWITCHED_OFF = "Lock focus was on: switched off"


@pytest.fixture
def locked(window_and_client):
    """The window with "Lock focus" on, in focus, and nothing to undo or save."""
    window, client = window_and_client
    window.lock_focus_button.setChecked(True)
    window.finish_pending_redraw()
    window.model.mark_saved()
    window.model.clear_undo_history()
    return window, client


def ask(application, client, tool_name, **arguments):
    """An agent's call, answered; the window then does the redraw that is due."""
    thread, outcome = start_call(client, tool_name, **arguments)
    finish(application, thread)
    if "error" in outcome:
        raise outcome["error"]
    run_events_for(application, 0.05)
    return outcome["result"]


def undo_step_count(window):
    count = 0
    while window.model.undo():
        count += 1
    return count


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("set_image_z", {"image_z_mm": 200.0}),
        ("autofocus", {"criterion": "wavefront"}),
        ("set_gap", {"element": 2, "gap_mm": 20.0}),
        ("lock_gap", {"element": 2}),
    ],
)
def test_a_tool_that_places_the_image_plane_switches_lock_focus_off(
    application, locked, tool_name, arguments
):
    window, client = locked
    design = ask(application, client, tool_name, **arguments)
    assert not window.lock_focus_button.isChecked()
    assert design["notes"] == [SWITCHED_OFF]
    assert window.model.state.image_z == pytest.approx(design["image_z_mm"], abs=1e-3)
    if tool_name == "set_image_z":
        assert window.model.state.image_z == 200.0
    assert undo_step_count(window) == 1


def test_a_refused_tool_leaves_lock_focus_on(application, locked):
    window, client = locked
    with pytest.raises(ValueError):
        ask(application, client, "set_image_z", image_z_mm=-50.0)
    assert window.lock_focus_button.isChecked()


def test_after_another_edit_the_answer_has_the_refocused_image_plane(application, locked):
    window, client = locked
    before = window.model.state.image_z
    design = ask(application, client, "set_gap", element=1, gap_mm=12.0)
    assert window.lock_focus_button.isChecked()
    assert "notes" not in design
    image_z = window.model.state.image_z
    assert design["image_z_mm"] == pytest.approx(image_z, abs=1e-3)
    window.model.autofocus(move_source=False)  # it is in focus, and moved to be so
    assert window.model.state.image_z == pytest.approx(image_z, abs=1e-3)
    assert abs(image_z - before) > 0.1
    window.model.state.image_z = image_z
    assert undo_step_count(window) == 1


def test_each_edit_is_an_undo_step_even_when_they_come_at_once(application, locked):
    window, client = locked
    menu = window.build_element_menu(1)
    menu.popup(window.mapToGlobal(window.rect().center()))
    calls = []
    for gap_mm in (12.0, 14.0, 16.0):
        calls.append(start_call(client, "set_gap", element=1, gap_mm=gap_mm)[0])
        run_events_for(application, 0.1)
    menu.close()  # all three are carried out in one go
    for thread in calls:
        finish(application, thread)
    run_events_for(application, 0.05)
    assert undo_step_count(window) == 3


@pytest.mark.parametrize("tool_name", ["load_project", "load_zmx", "new_design"])
def test_a_design_an_agent_opens_counts_as_saved(application, locked, tmp_path, tool_name):
    """As File > Open: the refocus is part of opening it, not a change or an undo step."""
    window, client = locked
    other = act508_model()
    other.state.image_z += 15.0  # out of focus, so that "Lock focus" moves it
    out_of_focus_z = other.state.image_z
    arguments = {"example": "Cooke triplet (Optiland)"} if tool_name == "new_design" else {}
    if tool_name == "load_project":
        other.save_project(tmp_path / "other.raycrafter")
        arguments = {"file_path": str(tmp_path / "other.raycrafter")}
    elif tool_name == "load_zmx":
        other.save_zmx(str(tmp_path / "other.zmx"))
        arguments = {"file_path": str(tmp_path / "other.zmx")}
    window.lock_focus_released = True  # for a named design of the bench before
    design = ask(application, client, tool_name, **arguments)
    assert not design["has_unsaved_changes"]
    assert design["image_z_mm"] == pytest.approx(window.model.state.image_z, abs=1e-3)
    if tool_name != "new_design":
        assert abs(window.model.state.image_z - out_of_focus_z) > 10.0
    assert not window.model.has_unsaved_changes()
    assert not window.isWindowModified()
    assert not window.model.history.can_undo
    assert not window.lock_focus_released


def test_choosing_a_named_design_treats_lock_focus_as_the_design_bar_does(application, locked):
    window, client = locked
    model = window.model
    model.add_named_design("Focused")
    model.state.image_z += 30.0
    model.add_named_design("Defocused")
    model.choose_named_design("Focused")
    window.request_update()
    window.finish_pending_redraw()

    design = ask(application, client, "choose_design", name="Defocused")
    assert design["notes"] == [SWITCHED_OFF]
    assert not window.lock_focus_button.isChecked()
    assert design["current_design"] == "Defocused"
    assert not model.design_is_edited()

    design = ask(application, client, "choose_design", name="Focused")
    assert "Lock focus is back on" in design["notes"][0]
    assert window.lock_focus_button.isChecked()
    assert not model.design_is_edited()


# ------------------------------------------------------ drags, lessons, recent files (#531)


def test_a_native_dialog_counts_as_a_dialog_in_the_way(window_and_client):
    """For a native file dialog Qt shows the system's panel and keeps its own dialog modal but
    not drawn (WA_DontShowOnScreen). Off screen there is no system panel: this tests only that
    such a dialog is seen."""
    window, _client = window_and_client
    dialog = QFileDialog(window)
    dialog.setModal(True)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    assert not agent_link_module.menu_or_dialog_is_open()
    dialog.show()
    assert agent_link_module.menu_or_dialog_is_open()
    dialog.close()
    assert not agent_link_module.menu_or_dialog_is_open()


def test_an_edit_waits_for_the_end_of_a_drag_and_is_an_undo_step_of_its_own(
    application, window_and_client
):
    window, client = window_and_client
    window.model.clear_undo_history()
    line = window.side_view.image_line
    line.moving = True
    line.setValue(window.model.state.image_z + 5.0)
    editing, _edited = start_call(client, "delete_element", element=0)
    run_events_for(application, 0.3)
    assert editing.is_alive() and len(names(window)) == 3
    line.moving = False
    line.sigPositionChangeFinished.emit(line)
    finish(application, editing)
    run_events_for(application, 0.05)
    assert len(names(window)) == 2
    assert undo_step_count(window) == 2  # the drag, and the agent's edit


def test_a_reading_call_does_not_wait_for_a_drag(application, window_and_client):
    window, client = window_and_client
    window.side_view.image_line.moving = True
    reading, read = start_call(client, "get_design")
    finish(application, reading)
    window.side_view.image_line.moving = False
    assert len(read["result"]["elements"]) == 3


def test_an_edit_given_up_during_a_drag_says_so(application, window_and_client, monkeypatch):
    window, client = window_and_client
    monkeypatch.setattr(agent_link_module, "REQUEST_TIMEOUT_S", 0.3)
    window.side_view.image_line.moving = True
    thread, outcome = start_call(client, "delete_element", element=0)
    finish(application, thread)
    window.side_view.image_line.moving = False
    assert "dragging something" in str(outcome["error"])
    assert "menu" not in str(outcome["error"])
    run_events_for(application, 0.2)
    assert len(names(window)) == 3


def test_a_drag_whose_release_was_lost_does_not_hold_up_agents(
    application, window_and_client, monkeypatch, simulated_drags_are_held
):
    window, client = window_and_client
    monkeypatch.setattr(main_window, "mouse_button_is_down", simulated_drags_are_held)
    window.side_view.image_line.moving = True
    assert len(ask(application, client, "delete_element", element=0)["elements"]) == 2


LESSON_TOOLS = ["load_project", "load_zmx", "new_design"]


def start_a_lesson(window):
    window.model.mark_saved()
    window.lessons.step_requested.emit("camera_lenses", 2)
    window.finish_pending_redraw()
    assert window.lessons.session.active


def opening_arguments(tool_name, folder):
    """The arguments of a design-opening tool, with the file it needs made in ``folder``."""
    if tool_name == "load_project":
        act508_model().save_project(folder / "other.raycrafter")
        return {"file_path": str(folder / "other.raycrafter")}
    if tool_name == "load_zmx":
        act508_model().save_zmx(str(folder / "other.zmx"))
        return {"file_path": str(folder / "other.zmx")}
    return {}


@pytest.mark.parametrize("tool_name", LESSON_TOOLS)
def test_a_design_an_agent_opens_ends_the_lesson_and_asks_nothing(
    application, locked, tmp_path, tool_name, discard_unsaved_changes, modal_messages
):
    window, client = locked
    mode = window.panes.mode
    start_a_lesson(window)
    assert not window.lock_focus_button.isChecked()
    design = ask(application, client, tool_name, **opening_arguments(tool_name, tmp_path))
    assert agent_link_module.LESSON_ENDED_NOTE in design["notes"]
    assert not window.lessons.session.active and not window.lessons.bar.isVisible()
    # The design opened is on the bench, not the user's own three lenses or the lesson's
    assert len(names(window)) == len(design["elements"]) == (0 if tool_name == "new_design" else 1)
    assert window.panes.mode == mode and window.lock_focus_button.isChecked()  # as before it
    assert design["image_z_mm"] == pytest.approx(window.model.state.image_z, abs=1e-3)
    assert window.model.named_designs == []
    assert not window.model.has_unsaved_changes() and not window.model.history.can_undo
    assert discard_unsaved_changes == [] and modal_messages == []


def test_a_design_that_cannot_be_opened_leaves_the_lesson_and_open_recent_alone(
    application, window_and_client, tmp_path
):
    window, client = window_and_client
    start_a_lesson(window)
    on_bench = names(window)
    for tool_name in ("load_project", "load_zmx"):
        with pytest.raises(ValueError):
            ask(application, client, tool_name, file_path=str(tmp_path / "missing.zmx"))
    assert window.lessons.session.active and names(window) == on_bench
    assert recent_files.read_recent_files() == []


def test_unsaved_work_set_aside_for_a_lesson_is_not_thrown_away_unasked(
    application, window_and_client
):
    window, client = window_and_client
    start_a_lesson(window)
    window.lessons.end_lesson()
    window.model.state.image_z += 3.0  # the user's own design is changed, and not saved
    window.lessons.step_requested.emit("camera_lenses", 2)
    window.finish_pending_redraw()
    with pytest.raises(ValueError, match="set aside"):
        ask(application, client, "new_design")
    assert window.lessons.session.active
    ask(application, client, "new_design", discard_unsaved=True)
    assert not window.lessons.session.active and names(window) == []


@pytest.mark.parametrize("tool_name", ["load_project", "load_zmx"])
def test_a_file_an_agent_opens_is_listed_under_open_recent(
    application, window_and_client, tmp_path, tool_name
):
    window, client = window_and_client
    window.model.mark_saved()
    arguments = opening_arguments(tool_name, tmp_path)
    design = ask(application, client, tool_name, **arguments)
    assert agent_link_module.LESSON_ENDED_NOTE not in design.get("notes", [])
    assert [str(path) for path in recent_files.read_recent_files()] == [arguments["file_path"]]
    listed = [action.text() for action in window.files.recent_menu.actions()]
    assert listed == [Path(arguments["file_path"]).name]


# ------------------------------------------------ edits that change nothing on the bench (#519)

UNCHANGING_CALLS = [
    ("save_project", {"file_path": "saved.raycrafter"}),
    ("save_zmx", {"file_path": "saved.zmx"}),
    ("save_user_part", {"element": 0, "name": "Mine"}),
    ("save_design", {"name": "Kept"}),
    ("select_field", {"field_index": 1}),
]


def test_resizing_the_view_moves_the_gap_box_and_keeps_what_is_typed(
    application, window_and_client
):
    """Showing an agent's call in the window can resize the view a little (it did on Linux): that
    closed the box and lost the number being typed."""
    window, _client = window_and_client
    click_gap_label(window, 0)
    editor = window.side_view.gap_editor
    editor.selectAll()
    QTest.keyClicks(editor, "42")
    before = editor.geometry()
    window.resize(window.width() + 300, window.height() + 60)
    run_events_for(application, 0.1)
    assert window.side_view.gap_editor is editor and editor.text().startswith("42")
    label = window.side_view.gap_dimensions.label_scene_centre(0)
    centre = window.side_view.mapFromScene(label)
    assert editor.geometry() != before
    assert abs(editor.geometry().center().x() - centre.x()) <= 2
    window.side_view.close_gap_editor()


@pytest.mark.parametrize(("tool_name", "arguments"), UNCHANGING_CALLS)
def test_a_call_that_changes_nothing_on_the_bench_leaves_what_the_user_is_doing(
    application, window_and_client, tmp_path, tool_name, arguments
):
    window, client = window_and_client
    window.model.parts_folder = tmp_path
    window.model.add_field()
    window.model.select_field(0)
    window.show_new_design()
    window.finish_pending_redraw()
    if "file_path" in arguments:
        arguments = {"file_path": str(tmp_path / arguments["file_path"])}
    click_gap_label(window, 0)
    editor = window.side_view.gap_editor
    editor.selectAll()
    QTest.keyClicks(editor, "42")
    ask(application, client, tool_name, **arguments)
    assert window.side_view.gap_editor is editor and editor.text().startswith("42")
    window.side_view.close_gap_editor()

    window.start_element_placement([window.model.make_paraxial_lens(50.0)])
    ghost = window.side_view.placement
    if tool_name == "save_design":
        arguments = {"name": "Kept too"}
    elif tool_name == "save_user_part":
        arguments = {"element": 0, "name": "Mine too"}
    elif tool_name == "select_field":
        arguments = {"field_index": 0}
    ask(application, client, tool_name, **arguments)
    assert window.side_view.placement is ghost
    if tool_name == "select_field":
        assert window.field_editor.field_list.currentRow() == 0
    if tool_name == "save_design":
        box = window.design_bar.design_box
        assert [box.itemText(row) for row in range(box.count())] == ["Kept", "Kept too"]
    if tool_name == "save_project":
        assert not window.isWindowModified()
    window.side_view.cancel_placement()


def test_an_edit_that_changes_the_bench_still_ends_a_placement(application, window_and_client):
    window, client = window_and_client
    window.start_element_placement([window.model.make_paraxial_lens(50.0)])
    ask(application, client, "delete_element", element=0)
    assert window.side_view.placement is None
    assert len(window.side_view.element_graphics) == 2


def test_an_edit_that_fails_part_way_is_shown_as_far_as_it_went(
    application, window_and_client, monkeypatch
):
    window, client = window_and_client
    redraws = []
    monkeypatch.setattr(window, "show_new_design", redraw_counter(window, redraws))

    def half_an_edit(element):
        window.model.delete_element(element)
        raise RuntimeError("half way")

    monkeypatch.setattr(window.agent_link.tools, "delete_element", half_an_edit)
    with pytest.raises(ValueError, match="half way"):
        ask(application, client, "delete_element", element=0)
    assert len(window.side_view.element_graphics) == len(names(window)) == 2
    assert window.isWindowModified() and len(redraws) == 1

    with pytest.raises(ValueError):  # refused before it changed anything
        ask(application, client, "set_image_z", image_z_mm=-50.0)
    assert len(redraws) == 1


def redraw_counter(window, redraws):
    show_new_design = window.show_new_design

    def counted():
        redraws.append(1)
        show_new_design()

    return counted
