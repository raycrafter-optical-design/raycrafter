"""GUI tests: the detector: the toolbar tool, the side view, its settings and its tab."""

import sys

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QObject, QPointF, Qt
from PyQt6.QtWidgets import QLabel, QToolButton

from raycrafter.core.detector import DETECTOR_RAYS, DRAG_DETECTOR_RAYS
from raycrafter.core.state import Detector, DetectorShape
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model


class Click:
    """A left click on the side view's scene, as its click handler reads one."""

    def __init__(self, window: MainWindow, z_mm: float, y_mm: float = 0.0) -> None:
        view_box = window.side_view.getPlotItem().vb
        self.position = view_box.mapViewToScene(QPointF(z_mm, y_mm))

    def button(self):
        return Qt.MouseButton.LeftButton

    def scenePos(self):
        return self.position


@pytest.fixture
def window(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    yield window
    window.close()


def choose_detector_tool(window: MainWindow) -> None:
    window.tool_palette.tool_actions[Tool.ADD_DETECTOR].trigger()


def place_detector(window: MainWindow, z_mm: float) -> None:
    choose_detector_tool(window)
    window.side_view.on_scene_clicked(Click(window, z_mm))
    window.recompute_and_redraw()


def title(window: MainWindow) -> str:
    return window.detector_panel.getPlotItem().titleLabel.text


def test_the_tool_places_the_image_plane_with_a_detector_and_selects_it(window):
    choose_detector_tool(window)
    side_view = window.side_view
    assert side_view.detector.placing and not side_view.image_line.movable

    side_view.on_hover(Click(window, 350.0).position)
    assert side_view.detector.ghost.isVisible()
    assert window.model.state.detector is None  # only shown, until the click

    side_view.on_scene_clicked(Click(window, 350.0))
    window.recompute_and_redraw()
    state = window.model.state
    assert state.detector == Detector()
    assert state.image_z == pytest.approx(350.0, abs=1.0)
    assert window.tool_palette.current_tool() == Tool.MOVE
    assert side_view.detector.selected and side_view.image_line.movable
    assert not side_view.detector.ghost.isVisible()
    bar_z, bar_y = side_view.detector.bar.getData()
    assert list(bar_z) == [state.image_z] * 2
    assert list(bar_y) == [-5.0, 5.0]
    assert window.context_bar.detector_settings.isVisible()
    assert window.tabs_holding(window.detector_panel).currentWidget() is window.detector_panel


@pytest.mark.parametrize(
    "row, shape, size_key, other_key",
    [
        (0, DetectorShape.ROUND, "diameter_mm", "width_mm"),
        (1, DetectorShape.RECTANGLE, "height_mm", "diameter_mm"),
    ],
)
def test_the_shape_and_size_are_chosen_before_placing(window, row, shape, size_key, other_key):
    choose_detector_tool(window)
    settings = window.context_bar.detector_settings
    assert settings.isVisible() and not settings.remove_button.isVisible()

    settings.shape_box.setCurrentIndex(row)
    settings.shape_box.activated.emit(row)
    assert settings.size_boxes[size_key].isVisible()
    assert not settings.size_boxes[other_key].isVisible()
    window.side_view.on_hover(Click(window, 350.0).position)
    settings.size_boxes[size_key].setValue(6.0)
    assert list(window.side_view.detector.ghost.getData()[1]) == [-3.0, 3.0]
    assert window.model.state.detector is None  # nothing on the bench yet

    window.side_view.on_scene_clicked(Click(window, 350.0))
    window.recompute_and_redraw()
    detector = window.model.state.detector
    assert detector.shape == shape and getattr(detector, size_key) == 6.0
    assert settings.isVisible() and settings.remove_button.isVisible()


def test_the_next_detector_starts_with_the_last_ones_settings(window):
    place_detector(window, 350.0)
    window.tools.on_detector_changed({"shape": "rectangle"})
    window.remove_detector()
    window.recompute_and_redraw()

    choose_detector_tool(window)
    assert window.side_view.detector.pending.shape == DetectorShape.RECTANGLE
    window.tools.escape()
    assert window.model.state.detector is None


def test_cancelling_leaves_the_detector_on_the_bench_unchanged(window):
    place_detector(window, 350.0)
    choose_detector_tool(window)
    window.tools.on_detector_changed({"diameter_mm": 3.0})
    choose_detector_tool(window)  # pressing D again starts afresh from the bench's
    assert window.side_view.detector.placing
    assert window.side_view.detector.pending == Detector()
    window.tools.escape()
    assert window.model.state.detector == Detector()


def test_escape_cancels_placing_a_detector(window):
    choose_detector_tool(window)
    window.tools.escape()
    assert not window.side_view.detector.placing
    assert window.model.state.detector is None
    assert window.tool_palette.current_tool() == Tool.MOVE
    assert window.side_view.image_line.movable


def test_with_lock_focus_the_detector_goes_where_the_image_plane_is(window):
    window.lock_focus_button.setChecked(True)
    window.recompute_and_redraw()
    image_z = window.model.state.image_z
    place_detector(window, 400.0)
    assert window.model.state.image_z == pytest.approx(image_z)
    assert window.model.state.detector is not None
    assert not window.side_view.image_line.movable


def test_the_settings_change_the_detector_and_undo_restores_it(window):
    place_detector(window, 350.0)
    settings = window.context_bar.detector_settings
    settings.shape_box.setCurrentIndex(1)
    settings.shape_box.activated.emit(1)
    window.recompute_and_redraw()
    assert window.model.state.detector.shape == DetectorShape.RECTANGLE
    assert settings.size_boxes["height_mm"].isVisible()
    assert not settings.size_boxes["diameter_mm"].isVisible()

    settings.size_boxes["height_mm"].setValue(4.0)
    window.recompute_and_redraw()
    assert list(window.side_view.detector.bar.getData()[1]) == [-2.0, 2.0]

    window.undo()
    window.recompute_and_redraw()
    assert window.model.state.detector.height_mm == 10.0
    assert settings.size_boxes["height_mm"].value() == 10.0


def test_the_half_angle_box_sets_the_detector_and_undo_restores_it(window):
    place_detector(window, 350.0)
    settings = window.context_bar.detector_settings
    assert settings.half_angle_box.value() == 0.0  # "any"
    settings.half_angle_box.setValue(22.0)
    window.recompute_and_redraw()
    assert window.model.state.detector.acceptance_half_angle_deg == 22.0

    window.undo()
    window.recompute_and_redraw()
    assert window.model.state.detector.acceptance_half_angle_deg is None
    assert settings.half_angle_box.value() == 0.0


def test_a_click_selects_and_deselects_the_detector(window):
    place_detector(window, 350.0)
    side_view = window.side_view
    image_z = window.model.state.image_z

    side_view.on_scene_clicked(Click(window, 200.0, 20.0))  # on nothing
    assert not side_view.detector.selected
    assert not window.context_bar.detector_settings.isVisible()

    side_view.on_scene_clicked(Click(window, image_z))
    assert side_view.detector.selected
    assert window.context_bar.detector_settings.isVisible()

    side_view.on_scene_clicked(Click(window, window.model.state.elements[0].z + 5.0))
    assert not side_view.detector.selected
    assert side_view.selected_index == 0


def test_hovering_names_the_detector_and_delete_removes_it(window):
    place_detector(window, 350.0)
    side_view = window.side_view
    side_view.on_hover(Click(window, window.model.state.image_z).position)
    assert side_view.detector.hovered
    assert side_view.name_tag.toPlainText() == "Detector ⌀ 10 mm"

    window.delete_under_pointer()
    window.recompute_and_redraw()
    assert window.model.state.detector is None
    assert len(window.model.state.elements) == 1  # no lens went with it
    assert not side_view.detector.bar.isVisible()
    assert not side_view.detector.selected
    assert not window.context_bar.detector_settings.isVisible()


def test_the_remove_button_and_menu_remove_the_detector(window):
    place_detector(window, 350.0)
    window.context_bar.detector_settings.remove_button.click()
    assert window.model.state.detector is None
    window.recompute_and_redraw()

    place_detector(window, 350.0)
    window.build_detector_menu().actions()[0].trigger()
    assert window.model.state.detector is None


def test_undoing_the_placement_takes_the_detector_off(window):
    image_z = window.model.state.image_z
    place_detector(window, 350.0)
    window.undo()
    window.recompute_and_redraw()
    assert window.model.state.detector is None
    assert window.model.state.image_z == pytest.approx(image_z)
    assert not window.side_view.detector.bar.isVisible()


def test_the_tab_shows_the_fraction_and_traces_only_while_shown(window, monkeypatch):
    assert window.tabs_holding(window.detector_panel) is None  # no detector: no tab
    place_detector(window, window.model.state.image_z)
    window.model.set_detector(diameter_mm=100.0)
    window.recompute_and_redraw()
    assert title(window) == "100% of rays on the detector"
    assert window.detector_panel.field_scatters[0].getData()[0].size > 500

    assert window.detector_ray_count() == DETECTOR_RAYS
    # Not monkeypatch.undo(), which would also undo conftest's answer to "Discard changes?".
    with monkeypatch.context() as patch:
        patch.setattr(window, "is_dragging", lambda: True)
        assert window.detector_ray_count() == DRAG_DETECTOR_RAYS
    window.show_tab(window.spot_panel)
    assert window.detector_ray_count() == 0


def test_the_tab_lists_every_field_and_catches_up_when_selected(window):
    window.model.set_detector(diameter_mm=100.0)
    window.model.add_field()
    window.recompute_and_redraw()  # the tab is hidden
    window.show_tab(window.detector_panel)
    panel = window.detector_panel
    assert len(panel.field_scatters) == 2
    assert "Field 1: 100%" in panel.legend.toPlainText()


def test_leaving_the_pointer_cancels_nothing_but_hides_the_ghost(window, application):
    choose_detector_tool(window)
    window.side_view.on_hover(Click(window, 350.0).position)
    window.side_view.eventFilter(window.side_view.viewport(), QEvent(QEvent.Type.Leave))
    assert window.side_view.detector.placing
    assert not window.side_view.detector.ghost.isVisible()


def test_the_bar_follows_a_curved_image(window):
    place_detector(window, 150.0)
    window.model.set_image_radius(-30.0)
    window.recompute_and_redraw()

    detector = window.side_view.detector
    z, y = detector.bar.getData()
    assert y.max() == pytest.approx(detector.half_height_mm)
    assert z[-1] < detector.z - 0.1  # the rim lies towards the lenses
    assert detector.is_at(QPointF(float(z[-1]), float(y[-1])))


# ---------------------------------------------------------------- detectors by name (#593)


def choose_part(window: MainWindow, name: str) -> None:
    box = window.context_bar.detector_settings.part_box
    row = box.findText(name)
    box.setCurrentIndex(row)
    box.activated.emit(row)
    window.recompute_and_redraw()


def test_a_named_detector_is_chosen_at_the_start_of_the_settings_and_fixes_the_size(window):
    place_detector(window, 350.0)
    settings = window.context_bar.detector_settings
    names = [settings.part_box.itemText(row) for row in range(settings.part_box.count())]
    assert names == ["Custom", "PMT5101/M", "PDA45"]
    assert settings.part_box.currentText() == "Custom" and settings.shape_box.isEnabled()
    housing = window.side_view.detector.housing
    assert housing.getData()[0] is None or len(housing.getData()[0]) == 0

    choose_part(window, "PDA45")
    detector = window.model.state.detector
    assert detector.part_number == "PDA45" and detector.width_mm == detector.height_mm == 3.0
    assert settings.size_boxes["width_mm"].isVisible()
    assert settings.size_boxes["width_mm"].value() == 3.0
    assert not settings.size_boxes["width_mm"].isEnabled() and not settings.shape_box.isEnabled()
    for box in (settings.shape_box, settings.size_boxes["width_mm"]):  # greyed, and says why
        assert box.toolTip() == "Fixed for the PDA45; choose Custom to set it"
    assert settings.na_box.isEnabled() and settings.half_angle_box.isEnabled()
    z, y = housing.getData()
    assert min(z[~(z != z)]) == pytest.approx(window.model.state.image_z - 3.36)

    choose_part(window, "Custom")
    detector = window.model.state.detector
    assert detector.part_number is None and detector.width_mm == 3.0
    assert settings.shape_box.isEnabled() and settings.size_boxes["width_mm"].isEnabled()
    assert settings.size_boxes["width_mm"].toolTip() == "Width of the active area, along x"
    assert len(housing.getData()[0]) == 0


def test_a_named_detector_can_be_chosen_before_placing_and_undone(window):
    choose_detector_tool(window)
    box = window.context_bar.detector_settings.part_box
    box.activated.emit(box.findText("PMT5101/M"))
    graphics = window.side_view.detector
    assert graphics.pending.part_number == "PMT5101/M"
    graphics.move_ghost(Click(window, 350.0).scenePos())
    z, _ = graphics.ghost_housing.getData()  # the ghost shows the room its housing takes
    assert graphics.ghost_housing.isVisible()
    assert np.nanmin(z) == pytest.approx(graphics.ghost_z - 8.64)
    window.side_view.on_scene_clicked(Click(window, 350.0))
    window.recompute_and_redraw()
    assert window.model.state.detector.part_number == "PMT5101/M"
    assert not graphics.ghost_housing.isVisible() and graphics.housing.isVisible()
    choose_part(window, "PDA45")
    window.undo()
    assert window.model.state.detector.part_number == "PMT5101/M"
    window.redo()
    assert window.model.state.detector.part_number == "PDA45"
    window.undo()
    window.side_view.detector.set_selected(True)
    window.recompute_and_redraw()
    assert box.currentText() == "PMT5101/M"
    # Its depth is not the maker's own figure: the window says so where it names the detector
    assert box.toolTip() == "Which detector (depth derived, not stated)"
    graphics.set_hovered(True)
    assert (
        "PMT5101/M, ⌀ 5 mm (depth derived, not stated)" in window.side_view.name_tag.toPlainText()
    )


def test_the_status_bar_warns_of_a_lens_inside_the_housing(window):
    place_detector(window, 350.0)
    choose_part(window, "PMT5101/M")
    assert "housing" not in window.status_label.text()
    window.model.state.image_z = window.model.state.elements[0].back_z + 3.0
    window.recompute_and_redraw()
    assert "Element 0 is inside the detector's housing" in window.status_label.text()
    assert "5.6 mm inside the housing of the PMT5101/M" in window.status_label.toolTip()


# Linux's font makes the labels and the Remove button of this page wider: the page was 985 px there
# and 932 on a Mac, of which 245 are text. On Linux itself the widths are the real ones.
WIDER_TEXT = 0.0 if sys.platform.startswith("linux") else 53 / 245


def test_the_widest_settings_leave_room_for_the_named_designs_button(window):
    """On a narrow screen (1150 px) with the window's buttons (84 px) and, on Linux, wider text."""
    place_detector(window, 350.0)
    choose_part(window, "PDA45")
    settings = window.context_bar.detector_settings
    texts = [label for label in settings.findChildren(QLabel) if label.isVisible()]
    assert len(texts) == 5
    text_px = sum(widget.sizeHint().width() for widget in (*texts, settings.remove_button))
    width_px = settings.sizeHint().width() + WIDER_TEXT * text_px
    assert width_px <= 940 - 15


def test_the_narrow_boxes_hold_their_longest_values(window):
    place_detector(window, 350.0)
    settings = window.context_bar.detector_settings
    for box, text in ((settings.na_box, "1.500"), (settings.half_angle_box, "90.0°")):
        text_px = box.fontMetrics().horizontalAdvance(text) * (1 + WIDER_TEXT)
        assert text_px + 6 <= box.lineEdit().width()  # Qt's own margins either side of the text


class PaintedWithOverflow(QObject):
    """Notes each painting of the watched bar while its overflow button (">>") is there."""

    def __init__(self, bar) -> None:
        super().__init__(bar)
        self.overflow_button = bar.findChild(QToolButton, "qt_toolbar_ext_button")
        self.paints: list[bool] = []
        bar.installEventFilter(self)

    def eventFilter(self, _watched, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Paint:
            self.paints.append(self.overflow_button.isVisible())
        return False


@pytest.mark.parametrize("width_px", [1150, 1280])
@pytest.mark.parametrize("designs", [[], ["First", "Second"]])
def test_choosing_a_detector_never_shows_the_bars_overflow_button(
    application, window, width_px, designs
):
    """Not for a moment either: the bar was painted once before the named designs had made room."""
    for name in designs:
        window.model.add_named_design(name)
    window.design_bar.refresh()
    window.resize(width_px, 800)
    place_detector(window, 350.0)
    application.processEvents()
    bar = window.context_bar
    painted = PaintedWithOverflow(bar)
    box = bar.detector_settings.part_box
    for part in ("PDA45", "PMT5101/M", "PDA45", "Custom", "PMT5101/M"):
        painted.paints.clear()
        box.activated.emit(box.findText(part))
        application.processEvents()
        assert painted.paints and not any(painted.paints), part
        assert not painted.overflow_button.isVisible() and bar.collapsible.isVisible()
        remove_button = bar.detector_settings.remove_button
        assert remove_button.width() == remove_button.sizeHint().width()
