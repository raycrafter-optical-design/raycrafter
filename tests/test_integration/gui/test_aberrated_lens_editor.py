"""GUI tests: the aberrations panel of a paraxial lens, beside the side view (#323)."""

import copy

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QRect
from PyQt6.QtWidgets import QLabel, QPushButton, QSizePolicy, QWidget

from raycrafter.core.aberrated_lens import waves
from raycrafter.core.seidel import compute_seidel
from raycrafter.core.state import state_to_dict
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import WIDEST_MINIMUM_PX, FakeClick, element_menu_action, scene_point_on_axis

# The narrowest laptop screens in use (helpers.NARROW_SCREEN_PX), and common sizes.
WINDOW_SIZES = [(1150, 750), (1280, 700), (1150, 800), (1450, 900), (1920, 1080)]


def settle(window, application) -> None:
    """Run the fast and the slow path, as after a change has settled."""
    window.update_timer.stop()
    window.slow_timer.stop()
    window.recompute_and_redraw()
    window.update_slow_plots()
    application.processEvents()


def window_with_paraxial_lens(application, size=(1450, 900)):
    """A window with ACT508-200-A and a plain paraxial lens behind it, selected (Move)."""
    window = MainWindow(act508_model())
    window.resize(*size)
    window.show()
    application.processEvents()
    side_view = window.side_view
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 400.0)))
    settle(window, application)
    return window, side_view.selected_index


def bench_layout(window) -> dict:
    """Everything that ticking aberrations must leave alone: positions, stop, beams, the
    planes, and the side view's axes."""
    state = copy.deepcopy(state_to_dict(window.model.state))
    for element in state["elements"]:  # the lens's own terms and name are what changes
        element.pop("aberrations", None)
        element.pop("part_number", None)
    return {"design": state, "view": window.side_view.getPlotItem().vb.viewRange()}


def test_ticking_aberrations_changes_only_the_lens_terms(application):
    window, index = window_with_paraxial_lens(application)
    panel = window.aberrations.panel
    assert panel.isHidden()  # a plain lens: closed until asked for
    window.context_bar.aberrations_button.click()
    assert not panel.isHidden() and panel.toolTip() == "Paraxial f=+100 mm"
    settle(window, application)
    before = bench_layout(window)
    lens = window.model.state.elements[index]

    panel.enabled_box.setChecked(True)
    panel.sliders["W040"].box.setValue(1.0)
    settle(window, application)
    assert lens.aberrations is not None and not lens.is_stop
    assert bench_layout(window) == before

    # Unticking switches the terms off and keeps them in the panel; ticking gives them back.
    panel.enabled_box.setChecked(False)
    settle(window, application)
    assert lens.aberrations is None and bench_layout(window) == before
    assert panel.sliders["W040"].value() == 1.0 and not panel.sliders["W040"].isEnabled()
    panel.enabled_box.setChecked(True)
    settle(window, application)
    wavelength_nm = window.model.state.selected_field.wavelength_nm
    assert waves(lens.aberrations.w040_um, wavelength_nm) == pytest.approx(1.0)
    assert bench_layout(window) == before
    window.close()


def test_the_panel_sets_the_next_lens_and_the_selected_one(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, panel = window.side_view, window.aberrations.panel
    wavelength_nm = window.model.state.selected_field.wavelength_nm

    # The next lens: open the panel from the bar, tick the box and dial spherical aberration.
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    window.context_bar.aberrations_button.click()
    assert panel.toolTip() == "next lens" and not panel.fill_button.isEnabled()
    panel.enabled_box.setChecked(True)
    panel.sliders["W040"].box.setValue(1.5)
    ghost = side_view.placement.elements[0]
    assert ghost.part_number == "Aberrated f=+100 mm"
    assert waves(ghost.aberrations.w040_um, wavelength_nm) == pytest.approx(1.5)
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 400.0)))
    settle(window, application)
    index = side_view.selected_index
    lens = window.model.state.elements[index]
    assert lens.aberrations.w040_um > 0.0
    assert not lens.is_stop and not window.model.state.fields_fill_stop  # placing fills nothing

    # Selected, the panel edits it: W222 and W220 give the Petzval term.
    assert panel.toolTip() == lens.name and panel.fill_button.isEnabled()
    panel.sliders["W222"].box.setValue(2.0)
    panel.sliders["W220"].box.setValue(1.5)
    assert waves(lens.aberrations.w222_um, wavelength_nm) == pytest.approx(2.0)
    assert panel.petzval_label.text() == "0.50 λ"  # W220 - W222 / 2
    panel.full_field.setValue(10.0)
    assert lens.aberrations.full_field_deg == 10.0
    assert window.is_dragging() is False

    # Unticking makes it a plain paraxial lens again. The edits were one undo step.
    panel.enabled_box.setChecked(False)
    assert lens.aberrations is None and lens.part_number == "Paraxial f=+100 mm"
    window.recompute_and_redraw()
    window.undo()
    restored = window.model.state.elements[index].aberrations
    assert restored is not None and restored.w222_um == 0.0 and restored.w040_um > 0.0
    window.close()


def test_fill_this_lens_is_the_only_thing_that_fits_the_beams(application):
    window, index = window_with_paraxial_lens(application)
    model, panel = window.model, window.aberrations.panel
    window.aberrations.open()
    panel.enabled_box.setChecked(True)
    panel.sliders["W040"].box.setValue(1.0)
    settle(window, application)
    lens = model.state.elements[index]
    assert not lens.is_stop and not model.state.fields_fill_stop
    # The 10 mm beam does not fill the lens: one short line says so.
    assert panel.note_label.full_text.startswith("Beam fills")

    panel.fill_button.click()
    settle(window, application)
    assert lens.is_stop and model.state.fields_fill_stop and model.state.stop_fill_fraction == 1.0
    assert panel.full_field.value() == pytest.approx(lens.aberrations.full_field_deg, abs=0.05)
    result = compute_seidel(model.state)
    assert result.lens_notes == {} and panel.note_label.full_text == ""
    wavelength_nm = model.state.selected_field.wavelength_nm
    assert result.waves_by_surface[-1, 0] == pytest.approx(
        waves(lens.aberrations.w040_um, wavelength_nm), abs=1e-6
    )

    window.undo()  # its own undo step
    assert not model.state.fields_fill_stop
    window.close()


def test_the_panel_stays_open_until_closed(application):
    window, index = window_with_paraxial_lens(application)
    side_view, panel, bar = window.side_view, window.aberrations.panel, window.context_bar
    view_width = side_view.width()
    window.aberrations.open()
    panel.enabled_box.setChecked(True)
    settle(window, application)
    assert side_view.width() < view_width  # the side view makes room

    # The bar's sliders, a click on the empty bench and another lens leave it open, showing
    # the lens with aberrations.
    bar.diameter.box.setValue(40.0)
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 300.0)))
    side_view.set_selected_element(0)  # ACT508-200-A
    settle(window, application)
    assert not panel.isHidden()
    assert panel.toolTip() == window.model.state.elements[index].name

    # The close button closes it and gives the side view its room back.
    panel.close_button.click()
    settle(window, application)
    assert panel.isHidden() and side_view.width() == view_width

    # A click on the lens leaves it closed (it would narrow the view as a drag starts); the
    # bar's button opens it, and closes it too, and so does its right-click menu.
    side_view.set_selected_element(index)
    assert panel.isHidden() and not bar.aberrations_button.isChecked()
    bar.aberrations_button.click()
    assert not panel.isHidden() and bar.aberrations_button.isChecked()
    bar.aberrations_button.click()
    assert panel.isHidden()
    side_view.set_selected_element(None)
    element_menu_action(window, index, "Aberrations…").trigger()
    assert not panel.isHidden() and side_view.selected_index == index
    window.close()


def test_the_panel_shows_no_lens_after_its_lens_is_deleted_or_another_design_opened(
    application, tmp_path
):
    window, first = window_with_paraxial_lens(application)
    side_view, panel = window.side_view, window.aberrations.panel
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 450.0)))
    second = window.model.state.elements[side_view.selected_index]
    side_view.set_selected_element(first)
    window.aberrations.open()
    panel.enabled_box.setChecked(True)
    settle(window, application)
    assert panel.toolTip() == "Aberrated f=+100 mm"

    # Undo gives the bench new elements: the panel finds its lens again by its place.
    window.undo()
    settle(window, application)
    assert panel.toolTip() == "Paraxial f=+100 mm" and panel.enabled_box.isEnabled()

    # Deleted, it is not replaced by the lens that takes its place in the list.
    window.redo()
    settle(window, application)
    window.delete_element(first)
    settle(window, application)
    assert window.model.state.elements[first].name == second.name
    assert panel.toolTip() == "Select a paraxial lens"
    assert panel.note_label.full_text == "Select a paraxial lens"  # the line says what to do
    assert not panel.enabled_box.isEnabled()

    # Opening a project (even this one, the lens at the same place) forgets it too.
    window.undo()
    side_view.set_selected_element(first)
    settle(window, application)
    assert panel.toolTip() == "Aberrated f=+100 mm"
    project = tmp_path / "two lenses.raycrafter"
    window.model.save_project(project)
    window.files._load_project(str(project))
    settle(window, application)
    assert panel.toolTip() == "Select a paraxial lens"
    window.close()


def widgets_shown(panel) -> list[QWidget]:
    """The panel's own widgets that are shown (not the parts of a slider)."""
    return [
        widget
        for widget in panel.content.findChildren(QWidget)
        if widget.isVisible() and widget.parentWidget() is panel.content
    ]


@pytest.mark.parametrize("size", WINDOW_SIZES)
def test_the_panel_fits_the_window_with_nothing_cut_off(application, size):
    window, _index = window_with_paraxial_lens(application, size)
    panel = window.aberrations.panel
    window.aberrations.open()
    panel.enabled_box.setChecked(True)
    panel.sliders["W131"].box.setValue(-12.5)  # a wide value
    settle(window, application)
    assert (window.width(), window.height()) == size  # the panel forced nothing larger
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX

    # Inside the window, right of the side view, and not scrolling at these sizes.
    central = window.centralWidget()
    panel_rect = QRect(panel.mapTo(central, QPoint(0, 0)), panel.size())
    assert central.rect().contains(panel_rect)
    assert panel_rect.left() >= window.side_view.mapTo(central, QPoint(0, 0)).x() + (
        window.side_view.width()
    )
    assert not panel.scroll_area.verticalScrollBar().isVisible()

    # Every widget is inside the panel, and none is narrower than its text needs.
    shown = widgets_shown(panel)
    assert panel.fill_button in shown and panel.close_button in shown
    assert panel.colour_by_height_box in shown
    for widget in shown:
        rect = QRect(widget.mapTo(panel.content, QPoint(0, 0)), widget.size())
        assert panel.content.rect().contains(rect), widget
        elided = widget.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
        if isinstance(widget, (QLabel, QPushButton)) and not elided:
            assert widget.width() >= widget.sizeHint().width(), widget.text()
    assert panel.note_label.text() == panel.note_label.full_text  # the note is not shortened
    assert panel.wavelength_label.text() == panel.wavelength_label.full_text
    for box in [panel.full_field, *(slider.box for slider in panel.sliders.values())]:
        text_room = box.lineEdit().width()
        assert text_room >= box.fontMetrics().horizontalAdvance(box.text()), box.text()
    assert all(slider.slider.width() >= 60 for slider in panel.sliders.values())
    window.close()


def window_with_a_focus(application):
    """``window_with_paraxial_lens`` with the paraxial lens at f = 50 mm: the ACT508's beam,
    which the f = 100 mm lens would collimate again, then comes to a focus behind it."""
    window, index = window_with_paraxial_lens(application)
    window.model.set_paraxial_lens(index, 50.0, 50.8)
    settle(window, application)
    return window, index


def test_colour_rays_by_height_is_a_view_of_one_field_that_changes_nothing(application):
    window, _index = window_with_a_focus(application)
    panel, side_view, editor = window.aberrations.panel, window.side_view, window.field_editor
    window.aberrations.open()
    window.set_analysis_mode(Mode.WAVEFRONT)
    settle(window, application)
    design = state_to_dict(window.model.state)
    undo_steps = len(window.model.history._undo_states)
    design_rays = window.model.state.rays_per_field
    assert panel.colour_by_height_box.isEnabled() and design_rays != 7

    # Ticked: the Rays mode, with the spot and the ray fan in front; 7 rays, a curve per height.
    panel.colour_by_height_box.setChecked(True)
    settle(window, application)
    assert window.panes.mode == Mode.RAYS
    assert window.is_in_front(window.spot_panel) and window.is_in_front(window.ray_fan_panel)
    assert window.is_in_front(window.focal_rays_panel)
    focal_curves = window.focal_rays_panel.plot_widget.getPlotItem().listDataItems()
    assert len(focal_curves) == 4  # a line per height
    assert len(side_view.ray_curves) == 4
    assert sum(curve.yData.size > 0 for curve in side_view.ray_curves) == 4
    assert editor.rays_box.value() == 7 and not editor.rays_box.isEnabled()
    assert len(window.ray_fan_panel.height_dots.data) == 14  # per fan: chief, 3 pairs
    assert state_to_dict(window.model.state) == design
    assert len(window.model.history._undo_states) == undo_steps

    # A second field greys and unticks it; the design's own rays come back.
    window.model.add_field()
    window.field_editor.refresh()
    settle(window, application)
    assert not panel.colour_by_height_box.isEnabled()
    assert not panel.colour_by_height_box.isChecked()
    assert editor.rays_box.value() == design_rays and editor.rays_box.isEnabled()
    assert len(side_view.ray_curves) == 2
    assert len(window.ray_fan_panel.height_dots.data) == 0

    # Closing the panel unticks it too.
    window.model.remove_fields([1])
    window.field_editor.refresh()
    settle(window, application)
    panel.colour_by_height_box.setChecked(True)
    settle(window, application)
    assert editor.rays_box.value() == 7
    panel.close_button.click()
    settle(window, application)
    assert not panel.colour_by_height_box.isChecked()
    assert editor.rays_box.value() == design_rays and len(side_view.ray_curves) == 1
    window.close()


def focal_rays_drawn(window) -> np.ndarray:
    """The z of every point the focus rays panel draws."""
    items = window.focal_rays_panel.plot_widget.getPlotItem().listDataItems()
    return np.concatenate([item.yData for item in items])


def test_the_ray_fan_and_focus_rays_follow_a_drag_live(application):
    window, _index = window_with_a_focus(application)
    window.set_analysis_mode(Mode.RAYS)
    window.show_tab(window.ray_fan_panel)
    window.show_tab(window.focal_rays_panel)
    settle(window, application)
    before = window.ray_fan_panel.tangential_curve.yData.copy()
    focal_before = focal_rays_drawn(window).copy()
    window.model.state.image_z += 2.0
    window.side_view.image_line.moving = True  # as while the image plane is held
    try:
        window.recompute_and_redraw()  # the fast path only
    finally:
        window.side_view.image_line.moving = False
    after = window.ray_fan_panel.tangential_curve.yData
    assert not np.allclose(before, after, equal_nan=True)
    assert not window.ray_fan_panel.graphicsEffect().isEnabled()  # not faded as stale
    focal_after = focal_rays_drawn(window)
    assert focal_after.shape != focal_before.shape or not np.allclose(
        focal_before, focal_after, equal_nan=True
    )
    assert not window.focal_rays_panel.plot_widget.graphicsEffect().isEnabled()
    window.close()
