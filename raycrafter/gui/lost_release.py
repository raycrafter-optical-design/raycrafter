"""Ending a drag whose mouse release never came (#519).

What is held (a slider, a line, an element) says so until it gets the release of the mouse.
Qt does not deliver it if, say, a dialog or a menu opened while the button was down.
``MainWindow.is_dragging`` then finds a drag with no mouse button down, and calls ``end_drag``
of whatever still holds something. The functions here do that for pyqtgraph's items.
"""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication


def mouse_button_is_down() -> bool:
    """True while a mouse button is held, as far as Qt has heard."""
    return QApplication.mouseButtons() != Qt.MouseButton.NoButton


def release_line(line: pg.InfiniteLine) -> None:
    """Let go of a draggable line, if it is held, as a release of the mouse does."""
    if line.moving:
        line.moving = False
        forget_scene_drag(line.scene())
        line.sigPositionChangeFinished.emit(line)


def forget_scene_drag(scene: pg.GraphicsScene) -> None:
    """Make a plot's scene forget its drag, as its own ``mouseReleaseEvent`` does; it would
    otherwise send the next drag to the item of the one before."""
    scene.dragItem = None
    scene.dragButtons = []
    scene.clickEvents = []
    scene.lastDrag = None
