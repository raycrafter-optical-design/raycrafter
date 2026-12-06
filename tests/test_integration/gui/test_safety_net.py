"""GUI tests: an untraceable bench is reported in the status bar, not a frozen window (#277)."""

import logging
import sys

import pytest

from raycrafter.gui import safety_net
from raycrafter.gui.main_window import MainWindow

pytestmark = pytest.mark.usefixtures("application")


def failing_trace(*_args, **_kwargs):
    raise RuntimeError("no ray reaches the image")


def quiet_window(monkeypatch) -> MainWindow:
    """A settled window whose net reports and carries on, as in the app."""
    monkeypatch.setattr(MainWindow, "reraise_errors", False)
    window = MainWindow()
    window.show()
    window.update_timer.stop()
    window.recompute_and_redraw()
    return window


def test_a_failing_trace_is_said_in_the_status_bar_and_logged(monkeypatch, caplog):
    window = quiet_window(monkeypatch)
    monkeypatch.setattr(window.model, "trace_fast", failing_trace)
    with caplog.at_level(logging.ERROR, logger="raycrafter.gui"):
        window.recompute_and_redraw()  # does not raise
    message = window.statusBar().currentMessage()
    assert "cannot be traced" in message
    assert "no ray reaches the image" in message
    assert "Undo" in message
    assert any(r.exc_info and "RuntimeError" in repr(r.exc_info) for r in caplog.records)


def test_the_window_stays_usable_after_a_failure(monkeypatch):
    window = quiet_window(monkeypatch)
    rays_before = len(window.side_view.ray_curves) if hasattr(window.side_view, "ray_curves") else 0
    original = window.model.trace_fast
    monkeypatch.setattr(window.model, "trace_fast", failing_trace)
    window.recompute_and_redraw()
    window.update_slow_plots()
    monkeypatch.setattr(window.model, "trace_fast", original)
    window.statusBar().clearMessage()
    window.request_update()
    window.update_timer.stop()
    window.recompute_and_redraw()  # the next change draws again
    assert "cannot be traced" not in window.statusBar().currentMessage()
    assert window.isVisible()
    assert rays_before == (
        len(window.side_view.ray_curves) if hasattr(window.side_view, "ray_curves") else 0
    )


def test_a_failing_slow_update_is_reported_too(monkeypatch):
    window = quiet_window(monkeypatch)
    monkeypatch.setattr(window.reports, "design_settled", failing_trace)
    window.update_slow_plots()
    assert "cannot be traced" in window.statusBar().currentMessage()


def test_the_tests_still_fail_on_an_error():
    window = MainWindow()  # the conftest has reraise_errors on
    window.model.trace_fast = failing_trace
    with pytest.raises(RuntimeError, match="no ray reaches"):
        window.recompute_and_redraw()
    assert "cannot be traced" in window.statusBar().currentMessage()


def test_the_excepthook_reports_an_error_from_any_slot(monkeypatch):
    window = quiet_window(monkeypatch)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # restored afterwards
    safety_net.install_excepthook(window)
    try:
        raise ValueError("bad slot")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    message = window.statusBar().currentMessage()
    assert "bad slot" in message
    assert "cannot be traced" not in message  # a menu action's bug says nothing of the design


def test_undo_after_a_failing_refocus_goes_back_one_step(monkeypatch):
    window = quiet_window(monkeypatch)
    window.lock_focus_button.setChecked(True)
    window.update_timer.stop()
    window.recompute_and_redraw()
    start_z = window.model.state.elements[0].z
    window.model.state.elements[0].z = start_z - 10.0  # an edit, then a refocus that fails
    monkeypatch.setattr(window.model, "autofocus", failing_trace)
    window.recompute_and_redraw()
    assert "cannot be traced" in window.statusBar().currentMessage()
    window.undo()
    assert window.model.state.elements[0].z == start_z
