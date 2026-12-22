"""GUI tests: the obstruction tool (#374), its context bar page, menu, drawing and report."""

import pytest
from PyQt6.QtWidgets import QInputDialog

from raycrafter import palette
from raycrafter.core.obstructions import (
    CENTRE_RANGE_MM,
    MAX_VANE_COUNT,
    SIZE_RANGE_MM,
    VANE_WIDTH_RANGE_MM,
)
from raycrafter.core.state import ObstructionShape, PlacedObstruction
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.lens_shapes import ObstructionShapeOnPlot
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.report import build_report_html
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis


def window_with_a_placed_obstruction(application, z_mm: float = 60.0) -> MainWindow:
    """A window on whose bench (the default lens at z = 100 mm) an obstruction was placed in
    front of the lens with the tool, which selects it."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_OBSTRUCTION].trigger()
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()
    return window


def obstruction_of(window: MainWindow, index: int = 0) -> PlacedObstruction:
    element = window.model.state.elements[index]
    assert isinstance(element, PlacedObstruction)
    return element


def test_the_tool_places_one_obstruction_and_selects_it(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, bar = window.side_view, window.context_bar
    window.tool_palette.tool_actions[Tool.ADD_OBSTRUCTION].trigger()
    placement = side_view.placement
    assert placement is not None
    assert isinstance(placement.ghosts[0], ObstructionShapeOnPlot)
    assert bar.pages.currentWidget() is bar.obstruction_page.parentWidget()
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 60.0)))
    assert window.tool_palette.current_tool() == Tool.MOVE
    obstruction = obstruction_of(window)
    assert obstruction.z == pytest.approx(60.0, abs=1.0)
    assert (obstruction.vane_count, obstruction.vane_width_mm) == (4, 1.0)  # Rob's defaults
    assert side_view.selected_index == 0
    assert bar.pages.currentWidget() is bar.obstruction_page.parentWidget()
    assert side_view.element_colour(0) == palette.OBSTRUCTION
    side_view.set_selected_element(None)
    assert bar.pages.currentWidget() is bar.page_of_tool[Tool.MOVE]
    window.close()


def test_every_setting_is_edited_through_the_widgets(application):
    window = window_with_a_placed_obstruction(application)
    settings = window.context_bar.obstruction_settings
    obstruction = obstruction_of(window)

    settings.diameter_box.setValue(6.0)
    assert obstruction.diameter_mm == 6.0
    settings.shape_box.setCurrentIndex(settings.shape_box.findData(ObstructionShape.RECTANGLE))
    settings.shape_box.activated.emit(settings.shape_box.currentIndex())
    assert obstruction.shape == ObstructionShape.RECTANGLE
    assert settings.size_slot.currentIndex() == 1
    settings.width_box.setValue(8.0)
    settings.height_box.setValue(4.0)
    settings.centre_x_box.setValue(1.5)
    settings.centre_y_box.setValue(-2.0)
    settings.vane_count_box.setValue(3)
    settings.vane_width_box.setValue(0.5)
    settings.vane_angle_box.setValue(90.0)
    assert (obstruction.width_mm, obstruction.height_mm) == (8.0, 4.0)
    assert (obstruction.centre_x_mm, obstruction.centre_y_mm) == (1.5, -2.0)
    assert obstruction.vane_count == 3 and isinstance(obstruction.vane_count, int)
    assert (obstruction.vane_width_mm, obstruction.vane_angle_deg) == (0.5, 90.0)
    assert obstruction.diameter_mm == 6.0  # kept for changing back
    window.recompute_and_redraw()
    window.close()


def test_changing_the_shape_moves_no_other_control(application):
    window = window_with_a_placed_obstruction(application)
    settings = window.context_bar.obstruction_settings
    application.processEvents()
    before = settings.vane_count_box.mapTo(settings, settings.vane_count_box.rect().topLeft())
    window.tools.on_obstruction_changed({"shape": ObstructionShape.ELLIPSE})
    application.processEvents()
    after = settings.vane_count_box.mapTo(settings, settings.vane_count_box.rect().topLeft())
    assert settings.size_slot.currentIndex() == 1
    assert before == after
    window.close()


def test_the_bar_limits_are_the_cores(application):
    window = window_with_a_placed_obstruction(application)
    settings = window.context_bar.obstruction_settings
    for box in (settings.diameter_box, settings.width_box, settings.height_box):
        assert (box.minimum(), box.maximum()) == SIZE_RANGE_MM
    assert settings.centre_x_box.maximum() == CENTRE_RANGE_MM
    assert settings.vane_count_box.maximum() == MAX_VANE_COUNT
    assert (settings.vane_width_box.minimum(), settings.vane_width_box.maximum()) == (
        VANE_WIDTH_RANGE_MM
    )
    window.close()


def test_a_bad_value_is_shown_as_a_message_and_not_applied(application):
    window = window_with_a_placed_obstruction(application)
    window.model.clear_undo_history()
    window.recompute_and_redraw()
    for settings_asked in ({"diameter_mm": -1.0}, {"vane_count": 40}, {"shape": "star"}):
        window.statusBar().clearMessage()
        window.tools.on_obstruction_changed(settings_asked)
        assert window.statusBar().currentMessage()
    assert obstruction_of(window).diameter_mm == 3.0
    window.recompute_and_redraw()
    assert not window.model.history.can_undo
    window.close()


def test_the_menu_offers_neither_stop_nor_back_aperture_and_its_entries_run(
    application, monkeypatch
):
    window = window_with_a_placed_obstruction(application)
    texts = [action.text() for action in window.build_element_menu(0).actions()]
    assert {"Name…", "Delete\tDel"} <= set(texts)
    assert not any(text.startswith(("Aperture stop", "Back aperture")) for text in texts)
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **options: ("Secondary", True))
    for action in window.build_element_menu(0).actions():
        if action.isSeparator() or action.menu() is not None or action.text().startswith("Delete"):
            continue
        if action.isEnabled():
            action.trigger()
            window.recompute_and_redraw()
    assert obstruction_of(window).label == "Secondary"
    window.close()


def test_hover_names_it_and_the_bench_viewer_lists_it(application):
    window = window_with_a_placed_obstruction(application)
    side_view = window.side_view
    side_view.set_hovered_element(0)
    side_view.place_name_tag()
    assert side_view.name_tag.toPlainText() == "Obstruction · Ø3 mm, 4 vanes of 1 mm"
    window.docked.show_view(DockedView.BENCH)
    row = window.docked.bench_viewer.element_section.child(0)
    assert row.text(1) == "Obstruction"
    assert row.text(3) == "Ø3 mm, 4 vanes of 1 mm"
    window.close()


def test_the_report_svg_and_3d_view_draw_it(application, tmp_path):
    window = window_with_a_placed_obstruction(application)
    build_report_html(window.model)
    window.model.save_svg(tmp_path / "bench.svg")
    assert "Obstruction" in (tmp_path / "bench.svg").read_text()
    from raycrafter.core.scene import OBSTRUCTION, build_scene

    kinds = [item.kind for item in build_scene(window.model.state).objects]
    assert OBSTRUCTION in kinds
    window.close()
