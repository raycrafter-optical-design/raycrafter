"""The status bar's warning about light outside a lens's stated clear aperture (#145)."""

from __future__ import annotations

import sys

import pytest
from PyQt6.QtGui import QFont, QFontMetrics

from raycrafter.core.analysis import trace_fast
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.status_readouts import READOUT_SEPARATOR, StatusReadouts, fitted_readouts
from tests.test_unit.test_beam_splitter_cube import two_arms
from tests.test_unit.test_clear_aperture import bench_with


def shown(readouts: StatusReadouts, model, dragging: bool) -> str:
    readouts.show_trace(model, trace_fast(model.state), dragging)
    return readouts.text()


def test_the_status_bar_warns_and_a_drag_only_takes_the_warning_away(application):
    model = bench_with("AC508-100-A", 50.8)._tools.model
    readouts = StatusReadouts()
    short = "19 % outside AC508-100-A's clear aperture"
    assert shown(readouts, model, dragging=False).startswith(short)  # the end is cut off
    assert (
        "19 % of the light is outside AC508-100-A's clear aperture (45.7 mm); a mount"
        in readouts.toolTip()
    )
    assert short in shown(readouts, model, dragging=True)

    model.state.fields[0].diameter_mm = 20.0
    assert "clear aperture" not in shown(readouts, model, dragging=True)
    model.state.fields[0].diameter_mm = 50.8  # weighed only once the drag ends
    assert "clear aperture" not in shown(readouts, model, dragging=True)
    assert short in shown(readouts, model, dragging=False)


@pytest.mark.parametrize("overlap", [False, True])
def test_the_warning_is_shown_whole_at_1280_px_behind_any_overlap(application, overlap):
    if overlap:  # a cube small enough for its two arms' lenses to meet, and wider than 45.7 mm
        tools = two_arms("AC508-100-A", "AC508-075-A", 0.5, size_mm=36.0)
    else:
        tools = bench_with("AC508-100-A", 50.8)._tools
    tools.set_field(0, diameter_mm=50.8)
    window = MainWindow(tools.model)
    window.resize(1280, 840)
    window.show()
    window.recompute_and_redraw()
    window.update_slow_plots()
    application.processEvents()
    label = window.status_label
    bold = QFont(label.font())
    bold.setBold(True)
    # Text is up to 8 % wider on Linux than elsewhere, and so are the readouts on the right. On
    # Linux itself the widths are the real ones and need no allowance.
    wider = 0.0 if sys.platform.startswith("linux") else 0.08
    lost_px = wider * window.glass_readout.width()
    width_px = int((label.contentsRect().width() - lost_px) / (1 + wider))
    fitted = fitted_readouts(label.text(), width_px, label.fontMetrics(), QFontMetrics(bold)).split(
        READOUT_SEPARATOR
    )
    if overlap:
        assert "overlap" in fitted.pop(0)
    assert "outside AC508-100-A's clear aperture" in fitted[0]


def test_two_lenses_give_one_warning_and_the_tooltip_both(application):
    bench = bench_with("AC508-100-A", 50.8)
    bench.add_lens("ACT508-200-A", 80.0)
    readouts = StatusReadouts()
    assert "(and 1 more)" in shown(readouts, bench._tools.model, dragging=False)
    assert readouts.toolTip().count("clear aperture") == 2
