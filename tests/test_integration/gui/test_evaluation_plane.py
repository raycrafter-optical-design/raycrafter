"""GUI tests: the evaluation plane in the window (#245)."""

import time

import numpy as np
import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QLabel

from raycrafter.core import examples, key_planes
from raycrafter.gui import main_window
from raycrafter.gui.main_window import MainWindow


@pytest.fixture
def window(application):
    window = MainWindow()
    window.lock_focus_button.setChecked(False)
    window.show()
    application.processEvents()
    yield window
    window.close()


def redraw(window, application) -> None:
    """Run the fast path and the slow path, as after a change has settled."""
    window.recompute_and_redraw()
    window.update_slow_plots()
    application.processEvents()


def scan_relay(window, application) -> None:
    window.model.state = examples.scan_relay()
    window.show_new_design()
    redraw(window, application)


def test_ticking_the_box_separates_the_plane_and_the_plots_stay_clear(window, application):
    bar = window.evaluation_bar
    assert not bar.settings.isEnabled() and bar.settings.isVisible()
    assert not window.side_view.evaluation_plane.line.isVisible()

    bar.separate_box.setChecked(True)
    redraw(window, application)
    z_mm = window.model.evaluation_z()
    assert z_mm is not None
    assert bar.settings.isEnabled() and round(bar.z_box.value(), 1) == round(z_mm, 1)
    line = window.side_view.evaluation_plane.line
    assert line.isVisible() and line.value() == pytest.approx(z_mm)
    # No text laid over the plots, where it covered the axis labels (#297).
    assert window.findChildren(QLabel, "evaluationCaption") == []
    for panel in (window.spot_panel, window.mtf_panel, window.field_curvature_panel):
        assert not any("evaluation plane" in label.text() for label in panel.findChildren(QLabel))

    bar.separate_box.setChecked(False)
    redraw(window, application)
    assert window.model.evaluation_z() is None
    assert not line.isVisible()
    bar.separate_box.setChecked(True)  # back where it was
    redraw(window, application)
    assert window.model.evaluation_z() == pytest.approx(z_mm)


def test_the_spot_follows_the_plane(window, application, monkeypatch):
    shown = []
    show = window.spot_panel.show_result
    monkeypatch.setattr(
        window.spot_panel,
        "show_result",
        lambda trace, *args: (shown.append(trace), show(trace, *args)),
    )
    window.model.autofocus()
    redraw(window, application)
    in_focus = shown[-1].spots[0].rms_radius
    window.evaluation_bar.separate_box.setChecked(True)
    window.evaluation_bar.z_box.setValue(window.model.state.image_z - 20.0)
    redraw(window, application)
    assert window.model.evaluation_z() == pytest.approx(window.model.state.image_z - 20.0, abs=0.05)
    assert shown[-1].spots[0].rms_radius > 10.0 * in_focus


def test_a_typed_z_inside_a_lens_is_refused_with_its_reason(window, application):
    window.evaluation_bar.separate_box.setChecked(True)
    redraw(window, application)
    before = window.model.evaluation_z()
    lens = window.model.state.lenses[0]
    window.evaluation_bar.z_box.setValue(0.5 * (lens.z + lens.back_z))
    redraw(window, application)
    assert "inside" in window.statusBar().currentMessage()
    assert window.model.evaluation_z() == before
    assert round(window.evaluation_bar.z_box.value(), 1) == round(before, 1)


def test_nearest_focus_puts_the_plane_on_the_intermediate_image(window, application):
    scan_relay(window, application)
    state = window.model.state
    image_z = state.image_z
    window.evaluation_bar.separate_box.setChecked(True)
    window.evaluation_bar.z_box.setValue(state.elements[1].back_z + 120.0)
    redraw(window, application)
    window.evaluation_bar.nearest_button.click()
    redraw(window, application)
    z_mm = window.model.evaluation_z()
    assert state.elements[1].back_z < z_mm < state.elements[2].z
    assert window.model.state.image_z == image_z


def test_dragging_the_plane_snaps_to_a_focal_point_and_keeps_the_plots_live(
    window, application, monkeypatch
):
    # A plot fades only if it is slower than the budget; that is tested below. Here the plots
    # must stay live, whatever the speed of the machine (a slow CI runner missed the budget).
    monkeypatch.setattr(main_window, "LIVE_PLOTS_BUDGET_MS", 1e9)
    scan_relay(window, application)
    state = window.model.state
    window.evaluation_bar.separate_box.setChecked(True)
    redraw(window, application)
    rear = next(
        plane
        for plane in key_planes.evaluation_plane_targets(state)
        if plane.kind == key_planes.REAR_FOCAL
    )
    plane = window.side_view.evaluation_plane
    plane.line.moving = True  # as while the mouse holds it
    plane.line.setValue(rear.z_mm + 0.2)  # within the snapping distance
    assert window.is_dragging()
    window.recompute_and_redraw()
    application.processEvents()
    assert window.model.evaluation_z() == pytest.approx(rear.z_mm)
    assert not window.slow_plot_fades[0].isEnabled()  # the MTF in view is live, not faded
    plane.line.moving = False
    plane.on_released()
    redraw(window, application)
    assert not window.is_dragging()


def test_undo_takes_the_plane_back(window, application):
    window.evaluation_bar.separate_box.setChecked(True)
    redraw(window, application)
    window.evaluation_bar.separate_box.setChecked(False)
    redraw(window, application)
    window.model.undo()
    window.show_new_design()
    redraw(window, application)
    assert window.model.evaluation_z() is not None
    assert window.evaluation_bar.separate_box.isChecked()


def test_drag_timings(window, application, capsys):
    """Not a check: prints how long the fast path takes while the plane is dragged, with the
    plane separate and not, on the scan relay (for #245's handoff)."""
    scan_relay(window, application)
    plane = window.side_view.evaluation_plane

    def per_redraw_ms() -> float:
        start = time.perf_counter()
        for _ in range(10):
            window.recompute_and_redraw()
        return (time.perf_counter() - start) * 100.0

    coupled = per_redraw_ms()
    window.model.separate_evaluation_plane()
    redraw(window, application)
    separate = per_redraw_ms()
    plane.line.moving = True
    dragged = per_redraw_ms()
    plane.line.moving = False
    with capsys.disabled():
        print(
            f"\nfast path per redraw: coupled {coupled:.1f} ms, separate {separate:.1f} ms, "
            f"separate while the plane is dragged (MTF, focus tab, field curvature live) "
            f"{dragged:.1f} ms"
        )


def test_slow_plots_wait_for_the_release_of_a_dragged_plane(window, application, monkeypatch):
    """A plot in view that is slow to compute (the Strehl ratio against field takes up to a
    second) is faded while the plane is dragged and redrawn on release, so the drag does not
    stutter; quick ones stay live (the test above)."""
    scan_relay(window, application)
    window.show_in_bottom_right(window.field_tabs)
    window.field_tabs.setCurrentWidget(window.wavefront_panel)
    refreshes = []

    def slow_refresh(model):
        refreshes.append(model.evaluation_z())
        time.sleep(1.5 * main_window.LIVE_PLOTS_BUDGET_MS / 1000.0)

    monkeypatch.setattr(window.wavefront_panel, "refresh", slow_refresh)
    window.evaluation_bar.separate_box.setChecked(True)
    redraw(window, application)
    assert window.shown_plots_ms > main_window.LIVE_PLOTS_BUDGET_MS
    settled = len(refreshes)
    plane = window.side_view.evaluation_plane
    plane.line.moving = True
    plane.line.setValue(window.model.evaluation_z() + 7.0)
    window.recompute_and_redraw()
    assert len(refreshes) == settled  # not recomputed during the drag
    assert window.slow_plot_fades[0].isEnabled()  # faded: out of date
    plane.line.moving = False
    plane.on_released()
    redraw(window, application)
    assert refreshes[-1] == pytest.approx(window.model.evaluation_z())
    assert not window.slow_plot_fades[0].isEnabled()


def test_the_plane_is_dragged_beyond_the_image_and_the_edge_of_the_view(window, application):
    """The axis grows while the pointer is held at the right-hand edge, ghost rays reach the
    plane, and the view is fitted to it on release."""
    side_view = window.side_view
    window.evaluation_bar.separate_box.setChecked(True)
    redraw(window, application)
    plane = side_view.evaluation_plane
    first_edge = side_view.z_range[1]
    rectangle = side_view.getPlotItem().vb.sceneBoundingRect()
    plane.line.moving = True
    plane.grow_towards(QPointF(rectangle.center().x(), rectangle.center().y()))
    assert side_view.z_range[1] == first_edge  # only at the edge
    beyond = QPointF(rectangle.right() + 40.0, rectangle.center().y())
    for _ in range(200):
        plane.grow_towards(beyond)
        window.recompute_and_redraw()
        if window.model.evaluation_z() > first_edge + 200.0:
            break
    z_mm = window.model.evaluation_z()
    assert z_mm > first_edge + 200.0
    assert z_mm <= side_view.image_max_z() + 1e-6  # never out of sight
    ghost_z, _ghost_y = plane.ghost_curves[0].getData()
    assert np.nanmin(ghost_z) == pytest.approx(window.model.state.image_z, abs=1.0)
    assert np.nanmax(ghost_z) == pytest.approx(z_mm)
    plane.line.moving = False
    plane.on_released()
    redraw(window, application)
    assert window.model.evaluation_z() == pytest.approx(z_mm)
    assert side_view.z_range[1] > z_mm  # still in view

    window.evaluation_bar.separate_box.setChecked(False)
    redraw(window, application)
    assert side_view.z_range[1] == first_edge
    assert plane.ghost_curves[0].getData()[0] is None or not len(plane.ghost_curves[0].getData()[0])


def test_ticking_the_box_only_enables_the_controls_and_moves_nothing(window, application):
    bar = window.evaluation_bar
    widgets = [bar.separate_box, bar.settings, bar.z_box, bar.nearest_button]
    neighbours = [window.side_view, window.spot_panel, window.mtf_panel]
    before = [w.geometry() for w in widgets + neighbours]
    assert not bar.z_box.isEnabled() and not bar.nearest_button.isEnabled()
    assert bar.z_box.isVisible() and bar.nearest_button.isVisible()

    bar.separate_box.setChecked(True)
    application.processEvents()
    assert bar.z_box.isEnabled() and bar.nearest_button.isEnabled()
    assert [w.geometry() for w in widgets + neighbours] == before

    bar.separate_box.setChecked(False)
    application.processEvents()
    assert not bar.z_box.isEnabled() and not bar.nearest_button.isEnabled()
    assert [w.geometry() for w in widgets + neighbours] == before


def test_nearest_focus_button_is_an_icon_with_a_tooltip(window):
    button = window.evaluation_bar.nearest_button
    assert button.text() == "" and not button.icon().isNull()
    assert button.accessibleName() == "Nearest focus"
    assert "nearest focus" in button.toolTip()
    assert button.height() <= window.evaluation_bar.separate_box.height() + 4


def test_the_greyed_z_box_shows_the_image_plane(window, application):
    """While the box is unticked the evaluation is at the image plane, so the greyed z box says
    where that is (not 0, nor where the separate plane last was)."""
    bar = window.evaluation_bar
    redraw(window, application)
    assert round(bar.z_box.value(), 1) == round(window.model.state.image_z, 1)

    bar.separate_box.setChecked(True)
    redraw(window, application)
    separate_z_mm = window.model.evaluation_z()
    assert separate_z_mm is not None and round(bar.z_box.value(), 1) == round(separate_z_mm, 1)
    assert round(separate_z_mm, 1) != round(window.model.state.image_z, 1)

    bar.separate_box.setChecked(False)
    redraw(window, application)
    assert round(bar.z_box.value(), 1) == round(window.model.state.image_z, 1)
