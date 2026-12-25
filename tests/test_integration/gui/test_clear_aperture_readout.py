"""The status bar's warning about light outside a lens's stated clear aperture (#145)."""

from __future__ import annotations

from raycrafter.core.analysis import trace_fast
from raycrafter.gui.status_readouts import StatusReadouts
from tests.test_unit.test_clear_aperture import bench_with


def shown(readouts: StatusReadouts, model, dragging: bool) -> str:
    readouts.show_trace(model, trace_fast(model.state), dragging)
    return readouts.text()


def test_the_status_bar_warns_and_a_drag_only_takes_the_warning_away(application):
    model = bench_with("AC508-100-A", 50.8)._tools.model
    readouts = StatusReadouts()
    sentence = "19 % of the light is outside AC508-100-A's clear aperture (45.7 mm)"
    assert sentence in shown(readouts, model, dragging=False)
    assert sentence in readouts.toolTip()
    assert sentence in shown(readouts, model, dragging=True)

    model.state.fields[0].diameter_mm = 20.0
    assert "clear aperture" not in shown(readouts, model, dragging=True)
    model.state.fields[0].diameter_mm = 50.8  # weighed only once the drag ends
    assert "clear aperture" not in shown(readouts, model, dragging=True)
    assert sentence in shown(readouts, model, dragging=False)


def test_two_lenses_give_one_warning_and_the_tooltip_both(application):
    bench = bench_with("AC508-100-A", 50.8)
    bench.add_lens("ACT508-200-A", 80.0)
    readouts = StatusReadouts()
    assert "(and 1 more)" in shown(readouts, bench._tools.model, dragging=False)
    assert readouts.toolTip().count("clear aperture") == 2
