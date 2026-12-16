"""A lightly cut spot is measured exactly once the bench has been still (``gui.exact_spots``)."""

from __future__ import annotations

import time

from PyQt6.QtWidgets import QApplication

from raycrafter.core.analysis import LIT_PUPIL, PATTERN
from raycrafter.gui import exact_spots
from raycrafter.gui.main_window import MainWindow
from tests.test_unit.test_light_cut_policy import lightly_cut_bench


def wait_for(condition, seconds: float = 30.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def load(window: MainWindow) -> None:
    bench = lightly_cut_bench()
    state = window.model.state
    state.elements[:] = bench.elements
    state.fields[:] = bench.fields
    state.image_z = bench.image_z
    state.selected_field_index = 0
    window.recompute_and_redraw()


def measured_by(window: MainWindow) -> str:
    assert window.drawn_traces is not None
    return window.drawn_traces[1].spots[0].measured_by


def test_the_quick_spot_is_replaced_by_the_exact_one(
    application, monkeypatch, discard_unsaved_changes
):
    monkeypatch.setattr(exact_spots, "STILL_MS", 10)
    window = MainWindow()
    load(window)
    assert measured_by(window) == PATTERN  # kept while the design is edited
    assert window.exact_spots.timer.isActive()
    assert wait_for(lambda: measured_by(window) == LIT_PUPIL)
    assert window.settled_trace is not None
    assert window.settled_trace[1].spots[0].measured_by == LIT_PUPIL
    window.close()


def test_a_change_drops_the_exact_pass(application, monkeypatch, discard_unsaved_changes):
    monkeypatch.setattr(exact_spots, "STILL_MS", 60_000)
    window = MainWindow()
    load(window)
    assert window.exact_spots.timer.isActive()
    generation = window.exact_spots.generation
    window.model.state.image_z += 0.5
    window.recompute_and_redraw()
    assert window.exact_spots.generation > generation  # a result still on its way is dropped
    assert window.exact_spots.timer.isActive()
    window.close()
    assert not window.exact_spots.timer.isActive()  # no pass after the window has gone
