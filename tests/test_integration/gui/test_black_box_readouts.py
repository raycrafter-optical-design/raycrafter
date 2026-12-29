"""The status line with a black box on the bench (#266): its warnings take a build and a trace
of every field, so they are worked out when a change is made, never during a drag."""

from __future__ import annotations

from raycrafter.core.black_box_notes import BoxNote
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
        "black_box_notes",
        lambda state: (
            calls.append(state) or [BoxNote("the box's warning", "the box's warning in full")]
        ),
    )
    readouts = StatusReadouts()

    readouts.show_trace(model, model.trace_fast(), dragging=False)
    assert len(calls) == 1
    assert "the box's warning" in readouts.text()

    for _ in range(5):
        readouts.show_trace(model, model.trace_fast(), dragging=True)
    assert len(calls) == 1  # none while dragging
    assert "the box's warning" in readouts.text()  # the last ones stay on show


def test_the_status_line_says_that_a_glass_is_used_beyond_its_formula(application):
    """The Nikon patent objective's E-FKH1 has a formula for 400 to 700 nm."""
    model = act508_model()
    model.add_lens("NIKON-CFI75-LWD16XW-JP2005189732-EX1")
    readouts = StatusReadouts()

    model.set_field_value(0, "wavelength_nm", 550.0)
    readouts.show_trace(model, model.trace_fast(), dragging=False)
    assert "extrapolated" not in readouts.text()

    model.set_field_value(0, "wavelength_nm", 920.0)
    readouts.show_trace(model, model.trace_fast(), dragging=False)
    assert "920 nm: outside the dispersion formula of E-FKH1" in readouts.text()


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


def test_the_glass_readout_leaves_the_objective_out_and_says_so(application):
    """#527: the footer counted the objective, which the design report leaves out."""
    from raycrafter.gui.main_window import MainWindow

    model = act508_model()
    model.insert_element(model.make_lens("AC254-100-A", model.state.elements[0].back_z + 50.0))
    window = MainWindow(model)
    window.show()
    readout = window.glass_readout
    window.update_slow_plots()
    assert "not counted" not in readout.text()  # nothing says which lens is the objective

    window.model.set_back_aperture(1)
    window.update_slow_plots()
    without_objective = 100.0 * window.model.compute_transmission({1}).total
    assert f"{without_objective:.1f}% (objective not counted)" in readout.text()

    readout.click()
    table = readout.dialog.table
    rows = [[table.item(row, column).text() for column in range(3)] for row in range(3)]
    assert rows[0][1] == rows[2][1] == f"{without_objective:.1f}%"
    assert rows[1][0] == "AC254-100-A" and rows[1][1] == "not counted"
    assert rows[1][2] not in ("", "0")  # its glass still stretches a pulse
    window.close()
