"""The status line with a black box on the bench (#266): its warnings take a build and a trace
of every field, so they are worked out when a change is made, never during a drag."""

from __future__ import annotations

from raycrafter.core.model import OpticalModel
from raycrafter.gui import status_readouts
from raycrafter.gui.status_readouts import StatusReadouts

PART = "Thorlabs LSM54-850"


def test_black_box_warnings_are_not_worked_out_during_a_drag(application, monkeypatch):
    model = OpticalModel()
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
