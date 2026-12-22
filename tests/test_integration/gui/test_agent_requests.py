"""GUI tests: when the window carries out what an agent asks, and what it answers."""

import threading
import time

import pytest
from PyQt6.QtWidgets import QComboBox, QDialog

from raycrafter.control.link import LinkClient
from raycrafter.gui import agent_link as agent_link_module
from raycrafter.gui.agent_link import AgentLink
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model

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
