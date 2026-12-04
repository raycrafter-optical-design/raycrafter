"""GUI tests: a slow analysis asked for over the agent link leaves the window working (#127)."""

import threading
import time

import pytest

from raycrafter.control.link import LinkClient
from raycrafter.gui.agent_link import AgentLink
from raycrafter.gui.main_window import MainWindow

WAIT_S = 30.0


@pytest.fixture
def window_and_link(application, tmp_path):
    window = MainWindow()
    window.show()
    agent_link = AgentLink(window, tmp_path / "agent_link.json")
    agent_link.start()
    yield window, agent_link, LinkClient(tmp_path / "agent_link.json")
    agent_link.stop()
    window.close()


def start_call(client, tool_name, arguments):
    """Make an agent tool call from a thread, as the MCP server does."""
    outcome = {}

    def call():
        try:
            outcome["result"] = client.call(tool_name, arguments)
        except Exception as error:  # handed back to the test
            outcome["error"] = error

    thread = threading.Thread(target=call)
    thread.start()
    return thread, outcome


def run_events_until(application, condition):
    """Run Qt's events, as the idle window does, until ``condition()`` is true."""
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        application.processEvents()
        time.sleep(0.005)


def test_the_window_works_and_says_so_while_a_slow_analysis_runs(
    application, window_and_link, monkeypatch
):
    window, agent_link, client = window_and_link
    release = threading.Event()
    designs = []

    def slow_call(tool_name, arguments, design, timeout_s):
        designs.append(design)
        release.wait(WAIT_S)
        return {"done": tool_name}

    monkeypatch.setattr(agent_link.tool_process, "call", slow_call)
    assert not window.agent_activity.isVisible()
    analysis, outcome = start_call(client, "get_image_simulation", {"pixels": 1200})
    try:
        run_events_until(application, window.agent_activity.isVisible)
        assert "get_image_simulation" in window.agent_activity.label.text()

        # The window's thread is free: it does another call, which does not change the
        # copy that the analysis works on.
        edit, edit_outcome = start_call(client, "add_lens", {"part_number": "AC254-050-A"})
        run_events_until(application, lambda: not edit.is_alive())
        assert len(edit_outcome["result"]["elements"]) == 2
        assert len(designs[0]["state"]["elements"]) == 1
        assert analysis.is_alive()
    finally:
        release.set()
    run_events_until(application, lambda: not analysis.is_alive())
    assert outcome["result"] == {"done": "get_image_simulation"}
    run_events_until(application, lambda: not window.agent_activity.is_busy)
    assert not window.agent_activity.isVisible()


def test_an_analysis_of_the_open_window_comes_back_from_the_other_process(
    application, window_and_link
):
    window, agent_link, client = window_and_link
    call, outcome = start_call(client, "get_plot", {"kind": "spot_diagram"})
    run_events_until(application, lambda: not call.is_alive())
    assert outcome["result"].startswith(b"\x89PNG")
    assert agent_link.tool_process._worker._process is not None


def test_a_tolerance_analysis_keeps_no_other_analysis_waiting(
    application, window_and_link, monkeypatch
):
    """A tolerance analysis takes minutes, so it has a worker process of its own (#252)."""
    _window, agent_link, client = window_and_link
    release = threading.Event()

    def slow_call(tool_name, arguments, design, timeout_s):
        release.wait(WAIT_S)
        return {"done": tool_name}

    monkeypatch.setattr(agent_link.long_tool_process, "call", slow_call)
    monkeypatch.setattr(
        agent_link.tool_process, "call", lambda tool_name, *rest: {"done": tool_name}
    )
    assert agent_link.process_for("run_tolerance_analysis") is agent_link.long_tool_process
    assert agent_link.process_for("evaluate_errors") is agent_link.tool_process
    tolerancing, outcome = start_call(client, "run_tolerance_analysis", {"monte_carlo": False})
    try:
        plot, plot_outcome = start_call(client, "get_mtf", {})
        run_events_until(application, lambda: not plot.is_alive())
        assert plot_outcome["result"] == {"done": "get_mtf"}
        assert tolerancing.is_alive()
    finally:
        release.set()
    run_events_until(application, lambda: not tolerancing.is_alive())
    assert outcome["result"] == {"done": "run_tolerance_analysis"}
