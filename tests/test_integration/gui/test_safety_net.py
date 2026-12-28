"""GUI tests: an untraceable bench is reported in the status bar, not a frozen window (#277)."""

import logging
import sys

import pytest

from raycrafter.gui import safety_net
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.failure_cover import FailureCover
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
    message = window.statusBar().currentMessage()
    assert "no ray reaches the image" in message
    assert "cannot be traced" not in message  # the design was: only this part failed (#517)


def failing_mtf(*_args, **_kwargs):
    raise ValueError("no MTF for this beam\nmore detail")


def test_one_failing_plot_says_why_and_the_others_update(monkeypatch, caplog):
    """#517: the first pane to update fails, and the later ones must still run."""
    window = quiet_window(monkeypatch)
    window.update_slow_plots()
    updated = []
    shown = [pane.currentWidget() for pane in window.panes.panes]
    failing = next(panel for panel in shown if panel in window.plot_updates)
    others = [panel for panel in shown if panel in window.plot_updates and panel is not failing]
    assert others
    original = window.plot_updates[failing]
    for panel in others:
        monkeypatch.setitem(window.plot_updates, panel, lambda panel=panel: updated.append(panel))
    monkeypatch.setitem(window.plot_updates, failing, failing_mtf)
    window.set_slow_plots_faded(True)

    with caplog.at_level(logging.ERROR, logger="raycrafter.gui"):
        window.update_slow_plots()

    assert updated == others
    assert not any(fade.isEnabled() for fade in window.slow_plot_fades)
    message = window.statusBar().currentMessage()
    assert "no MTF for this beam" in message and "cannot be traced" not in message
    assert len(caplog.records) == 1
    covers = failing.findChildren(FailureCover)
    assert covers and all(cover.isVisibleTo(failing) for cover in covers)
    assert covers[0].text() == "No result: no MTF for this beam"
    assert not any(panel.findChildren(FailureCover) for panel in others)

    monkeypatch.setitem(window.plot_updates, failing, original)
    window.update_slow_plots()  # it works again: the plot is back
    assert not any(cover.isVisibleTo(failing) for cover in covers)


def test_a_failing_readout_does_not_hold_up_the_plots(monkeypatch):
    window = quiet_window(monkeypatch)
    updated = []
    monkeypatch.setattr(window.glass_readout, "refresh", failing_trace)
    monkeypatch.setattr(window, "update_pane", lambda pane: updated.append(pane))
    window.update_slow_plots()
    assert updated == window.panes.panes
    assert "Some results" in window.statusBar().currentMessage()


def test_an_untraceable_design_is_reported_once_by_the_slow_path(monkeypatch, caplog):
    """Every pane fails for the same reason: one log entry, and still the design's message."""
    window = quiet_window(monkeypatch)
    monkeypatch.setattr(window.model, "trace_fast", failing_trace)
    window.recompute_and_redraw()
    caplog.clear()
    for panel in window.plot_updates:
        monkeypatch.setitem(window.plot_updates, panel, failing_trace)
    monkeypatch.setattr(window.collection_readout, "refresh", failing_trace)
    shown = []
    monkeypatch.setattr(window.statusBar(), "showMessage", lambda text, *_: shown.append(text))
    with caplog.at_level(logging.ERROR, logger="raycrafter.gui"):
        window.update_slow_plots()
    assert len(caplog.records) == 1
    assert len(shown) == 1 and "This design cannot be traced" in shown[0]


def test_a_failing_live_plot_does_not_stop_the_redraw(monkeypatch):
    """The ray fan in view is drawn on the fast path too: the readouts after it must follow."""
    window = quiet_window(monkeypatch)
    window.set_analysis_mode(Mode.RAYS)
    window.show_tab(window.ray_fan_panel)
    assert window.is_in_front(window.ray_fan_panel)
    monkeypatch.setitem(window.plot_updates, window.ray_fan_panel, failing_mtf)
    readouts = []
    monkeypatch.setattr(window.status_label, "show_trace", lambda *_: readouts.append(True))
    window.slow_timer.stop()
    window.recompute_and_redraw()
    assert readouts == [True]
    assert window.slow_timer.isActive()
    assert "cannot be traced" not in window.statusBar().currentMessage()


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


def test_the_slow_path_in_turns_reports_its_failures_together(monkeypatch, caplog):
    window = quiet_window(monkeypatch)
    monkeypatch.setattr(window.glass_readout, "refresh", failing_trace)
    monkeypatch.setattr(window.collection_readout, "refresh", failing_trace)
    shown = []
    monkeypatch.setattr(window.statusBar(), "showMessage", lambda text, *_: shown.append(text))
    window.start_slow_path(0)
    with caplog.at_level(logging.ERROR, logger="raycrafter.gui"):
        while window.slow_timer.isActive():
            window.slow_timer.stop()
            window.slow_timer.timeout.emit()
    assert len(caplog.records) == len(shown) == 1
