"""Helpers shared by the GUI tests."""

import sys

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from raycrafter.gui.main_window import MainWindow

# The narrowest laptop screens in use are about this wide, e.g. a 13" MacBook set to larger text.
NARROW_SCREEN_PX = 1150
# How wide a window's ``minimumSizeHint`` may be in the tests. Linux draws text wider (the same
# window needed 1108 px on macOS and 1156 px on Linux, 0.1.5), so macOS leaves room for it:
# otherwise only GitHub's tests notice.
LINUX_TEXT_ROOM_PX = 60
WIDEST_MINIMUM_PX = NARROW_SCREEN_PX - (LINUX_TEXT_ROOM_PX if sys.platform == "darwin" else 0)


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


def wait_until_laid_out(window: MainWindow, at_most: int = 50) -> None:
    """Wait until the bench's plot stays where it is over two rounds of events.

    Just after a window opens, the column of the plot's numbers can change its width once more
    (seen on Windows: 35 to 23 px), which moves the bench. A test of the real mouse that takes
    one place before that and one after it would miss by as much.
    """
    view_box = window.side_view.getPlotItem().vb
    left_px, unchanged = None, 0
    for _ in range(at_most):
        QTest.qWait(10)
        now_px = view_box.sceneBoundingRect().left()
        unchanged = unchanged + 1 if now_px == left_px else 0
        if unchanged == 2:
            return
        left_px = now_px
    raise AssertionError(f"the plot still moves after {at_most} rounds of events")


def scene_point_on_axis(side_view, z_mm: float) -> QPointF:
    """Scene coordinates of the point on the optical axis at ``z_mm``."""
    return side_view.getPlotItem().vb.mapViewToScene(QPointF(z_mm, 0.0))


def click_gap_label(window, element_index: int) -> None:
    centre = window.side_view.gap_dimensions.label_scene_centre(element_index)
    window.side_view.on_scene_clicked(FakeClick(centre))
    QApplication.processEvents()  # the gap box opens just after the click
