"""GUI tests: the "Focus rays" tab (#82)."""

import numpy as np
import pyqtgraph as pg
import pytest
from PyQt6.QtCore import Qt

from raycrafter.core.state import BeamField
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model


@pytest.fixture
def window(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.state.fields += [BeamField(wavelength_nm=486.0), BeamField(angle_deg=2.0)]
    window.model.autofocus()
    settle(window)
    yield window
    window.close()


def settle(window: MainWindow) -> None:
    window.recompute_and_redraw()
    window.slow_timer.stop()
    window.update_slow_plots()


def curve_names(window: MainWindow) -> list[str]:
    items = window.focal_rays_panel.plot_widget.getPlotItem().listDataItems()
    return [item.name() for item in items]


def test_the_tab_draws_each_wavelength_only_while_it_shows(window):
    panel = window.focal_rays_panel
    assert curve_names(window) == []
    window.show_tab(panel)
    assert curve_names(window) == ["486 nm", "555 nm"]
    assert panel.entry_box.count() == 2  # the two on-axis fields share an entry


def test_the_drop_down_follows_and_changes_the_selected_field(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    window.select_field(2)
    settle(window)
    assert panel.entry_box.currentText() == "+2.0 deg"

    position = panel.entry_box.findData(0)
    panel.entry_box.activated.emit(position)
    assert window.model.state.selected_field_index == 0
    settle(window)
    assert panel.entry_box.currentText() == "+0.0 deg"


def test_the_plot_zooms_and_resets(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    view_box = panel.plot_widget.getPlotItem().vb
    assert view_box.state["mouseEnabled"] == [True, True]
    whole = view_box.viewRange()
    view_box.scaleBy((0.2, 0.2))
    assert view_box.viewRange() != whole
    panel.reset_button.click()
    assert view_box.viewRange()[0] == pytest.approx(whole[0])


def drag_image_line(panel, to_mm: float) -> None:
    """Move the image plane's line as the mouse would, to ``to_mm`` in the plot."""
    panel.image_line.moving = True
    panel.image_line.setValue(to_mm)


def release_image_line(panel) -> None:
    panel.image_line.moving = False
    panel.image_line.sigPositionChangeFinished.emit(panel.image_line)


def test_dragging_the_image_plane_moves_it_finely_in_a_still_frame(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    view_box = panel.plot_widget.getPlotItem().vb
    frame = view_box.viewRange()
    start_z = window.model.state.image_z
    undo_steps = len(window.model.history._undo_states)

    drag_image_line(panel, 0.05)
    window.recompute_and_redraw()
    drag_image_line(panel, 0.1)
    window.recompute_and_redraw()
    assert window.is_dragging()
    assert window.model.state.image_z == pytest.approx(start_z + 0.1)
    assert view_box.viewRange() == frame  # still, so the plane is seen to move
    assert panel.image_line.value() == pytest.approx(0.1)
    assert window.side_view.image_line.value() == pytest.approx(start_z + 0.1)

    release_image_line(panel)
    settle(window)
    assert panel.image_line.value() == 0.0  # redrawn about the plane's new place
    assert len(window.model.history._undo_states) == undo_steps + 1  # one step for the drag


def test_the_image_plane_cannot_be_dragged_into_the_last_lens(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    state = window.model.state
    drag_image_line(panel, -1000.0)
    window.recompute_and_redraw()
    release_image_line(panel)
    assert state.image_z > state.last_back_z()


def test_a_zoom_is_kept_across_updates_until_reset(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    view_box = panel.plot_widget.getPlotItem().vb
    view_box.scaleBy((0.2, 0.2))
    view_box.sigRangeChangedManually.emit(view_box.state["mouseEnabled"])  # as the wheel does
    zoomed = view_box.viewRange()
    window.model.state.image_z += 0.01
    settle(window)
    assert view_box.viewRange()[0] == pytest.approx(zoomed[0])
    panel.reset_button.click()
    assert view_box.viewRange()[0] != pytest.approx(zoomed[0])


def test_with_focus_locked_the_image_plane_cannot_be_dragged(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    window.lock_focus_button.setChecked(True)
    settle(window)
    assert not panel.image_line.movable


def test_the_zoom_buttons_zoom_about_the_image_plane_and_reset(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    view_box = panel.plot_widget.getPlotItem().vb
    (left, right), _heights = whole = view_box.viewRange()
    panel.zoom_in_button.click()
    (in_left, in_right), _heights = view_box.viewRange()
    assert in_left == pytest.approx(left / 2) and in_right == pytest.approx(right / 2)
    window.model.state.image_z += 0.001
    settle(window)  # a live update keeps the zoom
    assert view_box.viewRange()[0] == pytest.approx([in_left, in_right])
    panel.zoom_out_button.click()
    panel.zoom_out_button.click()
    assert view_box.viewRange()[0] == pytest.approx([2 * left, 2 * right], rel=0.05)
    panel.reset_button.click()
    assert view_box.viewRange()[0] == pytest.approx(whole[0], rel=0.05)


def test_zooming_out_draws_the_rays_across_the_wider_view(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    settle(window)

    def ends() -> tuple[float, float]:
        z = [item.xData for item in panel.plot_widget.getPlotItem().listDataItems()]
        return min(np.nanmin(each) for each in z), max(np.nanmax(each) for each in z)

    before = ends()
    panel.zoom(0.25)  # out
    left, right = panel.plot_widget.getViewBox().viewRange()[0]
    assert ends()[0] == pytest.approx(left) and ends()[1] == pytest.approx(right)
    assert ends()[1] > before[1]
    panel.zoom(1e-4)  # far enough to see past the lens: the rays start there, not before
    assert ends()[0] == pytest.approx(panel._result.rays_from_mm)
    panel.reset_view()
    assert ends()[0] <= before[0] + 1e-9 and ends()[1] >= before[1] - 1e-9


def test_the_best_foci_are_dashed_and_the_image_plane_solid(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    settle(window)
    lines = [
        item
        for item in panel.plot_widget.getPlotItem().items
        if isinstance(item, pg.InfiniteLine) and item is not panel.image_line
    ]
    assert lines and all(line.pen.style() == Qt.PenStyle.DashLine for line in lines)
    assert panel.image_line.pen.style() == Qt.PenStyle.SolidLine


def test_the_cursor_is_a_double_arrow_over_an_image_plane_that_can_be_dragged(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    settle(window)
    assert panel.image_line.cursor().shape() == Qt.CursorShape.SizeHorCursor

    panel.refresh(window.model, image_movable=False)  # as with "Lock focus" on
    assert not panel.image_line.hasCursor()


def test_one_focus_group_is_a_readout_even_with_multiple_wavelengths(window):
    panel = window.focal_rays_panel
    window.show_tab(panel)
    assert not panel.entry_box.isHidden()
    window.model.state.fields.pop()
    settle(window)
    assert panel.entry_box.isHidden()
    assert not panel.single_field.isHidden()
    assert panel.single_field.text() == "+0.0 deg"
