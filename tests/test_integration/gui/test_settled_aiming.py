"""Once edits have settled, the fields that fill a stop are aimed afresh (``gui.exact_spots``)."""

from __future__ import annotations

import threading

from pytest import approx

from raycrafter.core.aiming import AimingGivenUp
from raycrafter.core.analysis import trace_fast
from raycrafter.core.model import OpticalModel
from raycrafter.gui import exact_spots
from raycrafter.gui.main_window import MainWindow
from tests.test_integration.gui.test_exact_spots import wait_for
from tests.test_unit.test_fresh_aiming import edits, relay, reversed_objective


def window_on(model: OpticalModel) -> MainWindow:
    window = MainWindow()
    window.model.state = model.state
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    return window


def is_settled(window: MainWindow) -> bool:
    return not window.exact_spots.timer.isActive() and not window.exact_spots._is_running


def test_the_settled_numbers_are_those_of_the_design_opened_afresh(
    application, monkeypatch, discard_unsaved_changes
):
    monkeypatch.setattr(exact_spots, "SETTLED_MS", 60_000)  # the edits follow each other quickly
    window = window_on(reversed_objective())
    for _ in edits(window.model):
        window.recompute_and_redraw()
    steps = len(window.model.history._undo_states)
    afresh = trace_fast(window.model.state)
    redrawn = window.drawn_traces[1]
    assert redrawn.aimed_from_memory
    assert redrawn.spots[0].rms_radius != approx(afresh.spots[0].rms_radius, rel=1e-3)

    window.exact_spots.timer.start(1)
    assert wait_for(lambda: is_settled(window))
    for shown in (window.drawn_traces[0], window.drawn_traces[1], window.settled_trace[1]):
        for spot, expected in zip(shown.spots, afresh.spots, strict=True):
            assert spot.rms_radius == approx(expected.rms_radius, rel=1e-9)
    assert len(window.model.history._undo_states) == steps
    window.close()


def test_nothing_is_drawn_again_where_the_fresh_aim_agrees(
    application, monkeypatch, discard_unsaved_changes
):
    monkeypatch.setattr(exact_spots, "SETTLED_MS", 10)
    window = window_on(relay())
    window.model.state.elements[0].z += 0.5
    window.recompute_and_redraw()
    drawn, memory = window.drawn_traces, window.model.aim_memory
    assert drawn[1].aimed_from_memory
    monkeypatch.setattr(window, "_show_settled_traces", lambda *_args: 1 / 0)
    monkeypatch.setattr(window, "_draw_rays", lambda *_args: 1 / 0)
    assert wait_for(lambda: is_settled(window))
    assert window.drawn_traces is drawn
    assert window.model.aim_memory is not memory  # the next edit starts from the fresh aim
    window.close()


def test_with_an_evaluation_plane_both_traces_are_made_afresh(
    application, monkeypatch, discard_unsaved_changes
):
    monkeypatch.setattr(exact_spots, "SETTLED_MS", 10)
    window = window_on(relay())
    window.model.separate_evaluation_plane()
    window.model.set_evaluation_plane(window.model.state.image_z - 5.0)
    window.recompute_and_redraw()
    shown = []
    monkeypatch.setattr(
        window.exact_spots, "show_fresh", lambda evaluated, fresh: shown.append((evaluated, fresh))
    )
    assert wait_for(lambda: is_settled(window))
    [(evaluated, fresh)] = shown
    assert evaluated == window.model.evaluated_state() != window.model.state
    whole = trace_fast(window.model.state)
    assert fresh.drawn.spots[0].rms_radius == approx(whole.spots[0].rms_radius, rel=1e-6)
    at_plane = trace_fast(evaluated)
    assert fresh.evaluated.spots[0].rms_radius == approx(at_plane.spots[0].rms_radius, rel=1e-6)
    window.close()


def test_a_new_edit_stops_the_fresh_aim(application, monkeypatch, discard_unsaved_changes):
    monkeypatch.setattr(exact_spots, "SETTLED_MS", 10)
    started, given_up = threading.Event(), threading.Event()

    def trace_until_given_up(*args, **options):
        started.set()
        try:
            for _ in range(10_000):  # as a slow design: it ends only if it is stopped
                trace_fast(*args, **options)
        except AimingGivenUp:
            given_up.set()
            raise

    monkeypatch.setattr(exact_spots, "trace_fast", trace_until_given_up)
    window = window_on(relay())
    window.recompute_and_redraw()
    assert wait_for(started.is_set)
    monkeypatch.setattr(exact_spots, "SETTLED_MS", 60_000)
    drawn = window.drawn_traces
    window.model.state.elements[0].z += 0.5
    window.recompute_and_redraw()  # the edit
    assert given_up.wait(10.0)
    assert wait_for(lambda: not window.exact_spots._is_running)
    assert window.drawn_traces is not drawn and window.drawn_traces[1].aimed_from_memory
    assert window.exact_spots.timer.isActive()  # it settles in its turn
    window.close()


def test_an_ordinary_design_is_not_traced_again(application, discard_unsaved_changes):
    model = relay()
    model.set_fields_fill_stop(False)
    window = window_on(model)
    window.model.state.elements[0].z += 0.5
    window.recompute_and_redraw()
    assert is_settled(window)
    window.close()
