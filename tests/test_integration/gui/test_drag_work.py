"""GUI tests: what is worked out while something is dragged, and what waits (#519)."""

import threading
import time

import pytest

from raycrafter.core import availability, collimation
from raycrafter.gui import exact_spots, phantom_results
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.phantom_density import PhantomJob
from raycrafter.gui.phantom_editor import DEFAULT_PRESET
from tests.act508 import act508_model


@pytest.fixture
def window(application):
    window = MainWindow(act508_model())
    window.show()
    settle(window)
    yield window
    window.side_view.element_drag_active = False
    window.close()


def settle(window):
    window.recompute_and_redraw()
    window.slow_timer.stop()
    window.update_slow_plots()


def defocus(window, step_mm=2.0):
    """One tick of a drag that changes the spot and the through-focus."""
    window.model.state.image_z += step_mm
    window.recompute_and_redraw()


@pytest.fixture
def drawn(window, monkeypatch):
    """Counts how often the spot and the through-focus are drawn."""
    counts = {"spot": 0, "focus": 0}
    for name, panel in (("spot", window.spot_panel), ("focus", window.through_focus_panel)):

        def counted(*args, name=name, draw=panel.show_result):
            counts[name] += 1
            draw(*args)

        monkeypatch.setattr(panel, "show_result", counted)
    return counts


def spot_title(window):
    return window.spot_panel.getPlotItem().titleLabel.text


# ------------------------------------------------------------ plots that are not in view


def test_a_hidden_plot_is_not_drawn_during_a_drag_and_is_up_to_date_once_shown(window, drawn):
    window.show_tab(window.spot_panel)
    window.side_view.element_drag_active = True
    drawn.update(spot=0, focus=0)
    defocus(window)
    assert drawn == {"spot": 1, "focus": 0}  # both are in Summary's left pane
    before = spot_title(window)

    window.show_tab(window.through_focus_panel)  # a tab change, still dragging
    assert drawn == {"spot": 1, "focus": 1}
    defocus(window)
    assert drawn == {"spot": 1, "focus": 2}
    window.side_view.element_drag_active = False
    settle(window)
    drawn.update(spot=0, focus=0)
    window.show_tab(window.spot_panel)
    assert drawn["spot"] == 1
    late = spot_title(window)
    window.recompute_and_redraw()
    assert late == spot_title(window) != before
    drawn.update(spot=0, focus=0)
    window.show_tab(window.through_focus_panel)
    window.show_tab(window.spot_panel)
    assert drawn == {"spot": 0, "focus": 1}  # the spot is still the one just drawn


def test_a_mode_switch_brings_the_hidden_plots_up_to_date(window, drawn):
    window.set_analysis_mode(Mode.FIELD)  # neither is in it
    drawn.update(spot=0, focus=0)
    defocus(window)
    assert drawn == {"spot": 0, "focus": 0}
    window.set_analysis_mode(Mode.RAYS)  # both are in front
    assert drawn == {"spot": 1, "focus": 1}
    late = spot_title(window)
    window.recompute_and_redraw()
    assert late == spot_title(window)


def test_a_plot_covered_by_a_docked_view_or_an_editor_is_drawn_when_uncovered(window, drawn):
    window.set_analysis_mode(Mode.RAYS)
    for cover, uncover in (
        (
            lambda: window.docked.show_view(DockedView.BENCH),
            lambda: window.docked.show_view(DockedView.PLOTS),
        ),
        (
            lambda: window.show_in_bottom_right(window.field_editor),
            lambda: window.show_in_bottom_right(window.right_tabs),
        ),
    ):
        cover()
        drawn.update(spot=0, focus=0)
        defocus(window)
        assert drawn == {"spot": 1, "focus": 0}
        uncover()
        assert drawn == {"spot": 1, "focus": 1}


def test_a_plot_shown_before_a_due_redraw_waits_for_it(window, drawn):
    """The last trace is of a design with fewer fields: the redraw that is due draws the plot."""
    window.show_tab(window.through_focus_panel)
    defocus(window)
    drawn.update(spot=0, focus=0)
    window.model.add_field()
    window.request_update()
    window.show_tab(window.spot_panel)
    assert drawn["spot"] == 0
    window.finish_pending_redraw()
    assert drawn["spot"] == 1


def test_a_hidden_plot_is_left_alone_after_a_redraw_that_failed(window, drawn):
    """The last trace is then of the design before, which may have other fields."""
    window.show_tab(window.through_focus_panel)
    defocus(window)
    drawn.update(spot=0, focus=0)
    window.redraw_failed = True
    window.show_tab(window.spot_panel)
    assert drawn["spot"] == 0
    defocus(window)  # the next redraw succeeds
    assert drawn["spot"] == 1


def test_how_long_the_plots_take_is_that_of_the_ones_in_view(window, monkeypatch):
    for panel in window.plot_updates:
        monkeypatch.setitem(window.plot_updates, panel, lambda: None)
    monkeypatch.setitem(window.plot_updates, window.psf_panel, lambda: time.sleep(0.06))
    window.show_tab(window.mtf_panel)
    settle(window)
    assert window.shown_plots_ms < 60.0
    window.show_tab(window.psf_panel)  # by a tab change alone, with no redraw after it
    assert window.shown_plots_ms >= 60.0
    window.show_tab(window.mtf_panel)
    assert window.shown_plots_ms < 60.0


# ------------------------------------------------------------ work on other threads


def test_the_exact_spots_do_not_start_while_something_is_held(window, monkeypatch):
    monkeypatch.setattr(exact_spots, "STILL_MS", 60_000)
    started = []
    monkeypatch.setattr(exact_spots, "trace_fast", lambda *_args: started.append(1))
    monkeypatch.setattr(exact_spots.threading, "Thread", NowThread)
    window.side_view.element_drag_active = True
    window.exact_spots._start()
    assert not started and window.exact_spots.timer.isActive()  # tried again later
    window.side_view.element_drag_active = False
    window.exact_spots._start()
    assert started


class NowThread:
    """A stand-in for ``threading.Thread`` that runs its work at once."""

    def __init__(self, target, **_kwargs):
        self.target = target

    def start(self):
        self.target()


def test_the_scattered_light_starts_no_second_run_during_a_drag(window, monkeypatch):
    light = window.scattered_light
    asked = []
    monkeypatch.setattr(light, "_start", lambda _state, generation: asked.append(generation))
    monkeypatch.setattr(light, "_draw", lambda _paths: None)
    window.model.set_tissue_phantom(preset=DEFAULT_PRESET)
    light.refresh()
    assert len(asked) == 1
    light.running = True
    window.model.set_tissue_phantom(scattering_length_um=500.0)
    light.refresh()  # waits for the run under way
    window.side_view.element_drag_active = True
    light._on_computed(asked[0], "the first design's")
    assert len(asked) == 1  # held back
    window.side_view.element_drag_active = False
    light.refresh()  # as the slow path does after the drag, on the same design
    assert len(asked) == 2
    window.model.clear_tissue_phantom()


def test_the_phantoms_full_pass_waits_for_the_end_of_a_drag(window, application):
    results = window.phantom_results
    passes = []
    first_pass, goes_on = threading.Event(), threading.Event()

    def compute(state, photons):
        passes.append((state.image_z, photons))
        first_pass.set()
        goes_on.wait(10.0)
        return phantom_results.run_passes(state, 200)

    def wait_for_passes(count):
        end = time.monotonic() + 30.0
        while len(passes) < count and time.monotonic() < end:
            application.processEvents()
            time.sleep(0.01)
        assert len(passes) == count

    results.compute = compute
    window.model.set_finite_object(True)
    window.model.set_tissue_phantom(preset=DEFAULT_PRESET)
    z_mm = window.model.state.image_z
    quick, full = phantom_results.PHOTONS // phantom_results.QUICK_SHARE, phantom_results.PHOTONS
    results.refresh()
    assert first_pass.wait(10.0)
    window.side_view.element_drag_active = True
    window.recompute_and_redraw()  # a drag begins during the quick pass
    goes_on.set()
    time.sleep(0.3)
    assert passes == [(z_mm, quick)]  # the full pass has not begun

    window.side_view.element_drag_active = False
    results.refresh()  # dropped where it was picked up: the same design, so the job goes on
    wait_for_passes(2)
    assert passes[1] == (z_mm, full)

    window.model.state.image_z += 1.0
    results.refresh()
    wait_for_passes(4)
    assert passes[2:] == [(z_mm + 1.0, quick), (z_mm + 1.0, full)]


def test_a_phantom_job_drops_the_waiting_run_during_a_drag_and_can_be_asked_again(application):
    job = PhantomJob()
    shown = []
    job.finished.connect(shown.append)
    release = threading.Event()

    def finish():
        end = time.monotonic() + 10
        while job.busy and time.monotonic() < end:
            application.processEvents()
            time.sleep(0.01)

    job.request("A", lambda: "A")
    finish()
    job.request("B", lambda: release.wait(10) and "B")
    ran = []
    assert job.request("C", lambda: ran.append(1) or "C")
    job.is_paused = lambda: True  # a drag begins
    release.set()
    finish()
    assert not ran and shown == ["A"]
    job.is_paused = lambda: False
    assert not job.request("A", lambda: "A again")  # dragged back to what is shown
    assert shown == ["A", "A"]  # handed back, so that the caption is not left at "computing"
    assert job.request("C", lambda: "C")
    finish()
    assert shown == ["A", "A", "C"]


# ------------------------------------------------------- the slow path, a part at a time


def slow_parts(window, monkeypatch, count=4):
    """Give the slow path these parts, and return the list of those it has done."""
    done = []
    parts = [lambda number=number: done.append(number) for number in range(count)]
    monkeypatch.setattr(window, "_slow_path_parts", lambda: list(parts))
    return done


def take_a_turn(window):
    """What the event loop does when the slow path's timer runs out."""
    window.slow_timer.stop()
    window.slow_timer.timeout.emit()


def test_the_window_answers_between_the_parts_of_the_slow_path(window, monkeypatch):
    done = slow_parts(window, monkeypatch)
    window.start_slow_path(0)
    for number in range(4):
        assert window.slow_timer.isActive()  # until the last is done
        take_a_turn(window)
        assert done == list(range(number + 1))
    assert not window.slow_timer.isActive()
    assert not window.is_slow_path_under_way()


def test_a_redraw_starts_the_slow_path_again_from_its_first_part(window, monkeypatch):
    done = slow_parts(window, monkeypatch)
    window.start_slow_path(0)
    take_a_turn(window)
    take_a_turn(window)
    assert window.exact_spots.is_paused()  # it would compete with the parts still to do
    window.recompute_and_redraw()
    assert not window.is_slow_path_under_way()
    while window.slow_timer.isActive():
        take_a_turn(window)
    assert done == [0, 1, 0, 1, 2, 3]


def test_nothing_of_the_slow_path_runs_while_a_redraw_is_due(window, monkeypatch):
    """It would show the new design beside the rays of the old one."""
    done = slow_parts(window, monkeypatch)
    window.start_slow_path(0)
    take_a_turn(window)
    window.request_update()
    take_a_turn(window)
    assert done == [0]


def test_the_collimation_is_worked_out_once_for_the_readouts(window, monkeypatch):
    calls = []
    original = collimation.compute_collimation

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(collimation, "compute_collimation", counted)
    monkeypatch.setattr(availability, "compute_collimation", counted)
    window.status_label.show_settled(window.model)
    assert len(calls) == 1
