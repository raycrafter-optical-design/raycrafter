"""The status line with a black box on the bench (#266): its warnings take a build and a trace
of every field, so they are worked out when a change is made, never during a drag."""

from __future__ import annotations

from raycrafter.gui import status_readouts
from raycrafter.gui.status_readouts import StatusReadouts
from tests.act508 import act508_model

PART = "Thorlabs LSM54-850"


def test_black_box_warnings_are_not_worked_out_during_a_drag(application, monkeypatch):
    model = act508_model()
    model.set_field_value(0, "wavelength_nm", 850.0)
    model.add_lens(PART)
    calls = []
    monkeypatch.setattr(
        status_readouts,
        "black_box_warnings",
        lambda state: calls.append(state) or ["the box's warning"],
    )
    readouts = StatusReadouts()

    readouts.show_trace(model, model.trace_fast(), dragging=False)
    assert len(calls) == 1
    assert "the box's warning" in readouts.text()

    for _ in range(5):
        readouts.show_trace(model, model.trace_fast(), dragging=True)
    assert len(calls) == 1  # none while dragging
    assert "the box's warning" in readouts.text()  # the last ones stay on show


def test_the_glass_readout_gives_the_gdd_of_a_black_box_and_says_why_there_is_no_transmission(
    application,
):
    """#289: with a box the button read "Transmission -   GDD -", with no word why."""
    from raycrafter.gui.main_window import MainWindow

    window = MainWindow(act508_model())
    window.show()
    window.model.set_field_value(0, "wavelength_nm", 850.0)
    window.model.add_lens(PART)
    window.update_slow_plots()
    readout = window.glass_readout
    assert readout.isVisible()
    assert "Glass/coatings - (black box)" in readout.text() and "fs²" in readout.text()
    assert "no transmission data" in readout.toolTip()

    readout.click()
    dialog = readout.dialog
    assert "no transmission data" in dialog.heading.text()
    names = [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())]
    assert PART in names and names[-1] == "All lenses"
    assert dialog.table.item(0, 1).text() == "-" and dialog.table.item(0, 2).text() != "-"
    assert dialog.output_label.text().endswith("fs²)")  # the output pulse is worked out
    window.close()
