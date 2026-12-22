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
    window.update_timer.stop()
    window.recompute_and_redraw()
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
