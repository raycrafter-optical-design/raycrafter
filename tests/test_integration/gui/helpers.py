"""Helpers shared by the GUI tests."""

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QApplication

from raycrafter.gui.main_window import MainWindow


def element_menu_action(window: MainWindow, element_index: int, text: str):
    """The entry of a lens's context menu with this text."""
    for action in window.build_element_menu(element_index).actions():
        if action.text() == text:
            return action
    raise AssertionError(f"The lens menu has no {text!r}")


class FakeClick:
    """Stands in for pyqtgraph's mouse click event, which cannot be made directly."""

    def __init__(self, scene_position: QPointF) -> None:
        self.scene_position = scene_position

    def button(self):
        return Qt.MouseButton.LeftButton

    def scenePos(self):
        return self.scene_position


def scene_point_on_axis(side_view, z_mm: float) -> QPointF:
    """Scene coordinates of the point on the optical axis at ``z_mm``."""
    return side_view.getPlotItem().vb.mapViewToScene(QPointF(z_mm, 0.0))


def click_gap_label(window, element_index: int) -> None:
    centre = window.side_view.gap_dimensions.label_scene_centre(element_index)
    window.side_view.on_scene_clicked(FakeClick(centre))
    QApplication.processEvents()  # the gap box opens just after the click
