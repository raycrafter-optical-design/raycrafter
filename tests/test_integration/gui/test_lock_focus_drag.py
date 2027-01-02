"""GUI tests: with "Lock focus" on, a dragged lens stands under the mouse after one movement."""

import pyqtgraph as pg
import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest

from raycrafter.core.model import OpticalModel
from raycrafter.gui.main_window import MainWindow

from .helpers import wait_until_laid_out

LEFT = Qt.MouseButton.LeftButton
# The Nikon 16x: its focus is 1.9 mm behind it, so there was 0.9 mm of room for each movement
OBJECTIVE = "NIKON-CFI75-LWD16XW-JP2005189732-EX1"


@pytest.fixture
def window(application, monkeypatch):
    """The objective with its back aperture to a parallel beam, and "Lock focus" on."""
    # pyqtgraph drops a movement of the mouse that comes within 10 ms of the last, and here one
    # comes with the press and the next is the test's one movement: on a machine fast enough
    # there was no drag at all (#640). A hand is never that quick, so drop none.
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    window = MainWindow(OpticalModel(empty=True))
    window.resize(1440, 900)
    window.show()
    window.model.add_lens(OBJECTIVE)
    window.model.flip_lens(0)
    window.side_view.rebuild_element_graphics()
    window.lock_focus_button.setChecked(True)
    window.finish_pending_redraw()
    wait_until_laid_out(window)
    yield window
    window.close()


def place_in_window(window, z_mm: float, y_mm: float = 2.0):
    """Where a point of the bench is in the window (pixels)."""
    view = window.side_view
    scene = view.getPlotItem().vb.mapViewToScene(QPointF(z_mm, y_mm))
    return view.viewport().mapTo(window, view.mapFromScene(scene))


@pytest.mark.parametrize("by_mm", [50.0, -50.0])
def test_one_movement_of_the_mouse_takes_the_lens_there(application, window, by_mm):
    state = window.model.state
    lens = state.elements[0]
    start_z, gap_mm = lens.z, state.image_z - lens.back_z
    middle_z = 0.5 * (lens.z + lens.back_z)
    pixel_mm = window.side_view.getPlotItem().vb.viewPixelSize()[0]
    native = window.windowHandle()
    QTest.mousePress(native, LEFT, pos=place_in_window(window, middle_z))
    QTest.mouseMove(native, place_in_window(window, middle_z + by_mm))
    application.processEvents()
    window.finish_pending_redraw()
    assert window.is_dragging()
    assert lens.z - start_z == pytest.approx(by_mm, abs=2 * pixel_mm)
    assert state.image_z - lens.back_z == pytest.approx(gap_mm, abs=1e-3)  # and in focus
    QTest.mouseRelease(native, LEFT, pos=place_in_window(window, middle_z + by_mm))
    application.processEvents()
    window.finish_pending_redraw()
    window.undo()  # the whole drag is one step
    window.finish_pending_redraw()
    assert window.model.state.elements[0].z == pytest.approx(start_z)


def test_the_button_says_whether_the_image_plane_gives_way(window):
    assert window.model.focus_is_locked
    window.lock_focus_button.setChecked(False)
    assert not window.model.focus_is_locked
    window.lock_focus_button.setChecked(True)
    window.model.set_gap_locked(0, True)  # to the image plane, which switches it off
    window.recompute_and_redraw()
    assert not window.model.focus_is_locked


def test_move_to_is_not_refused_for_the_image_plane(window):
    window.move_element_to(0, 170.0)
    assert window.model.state.elements[0].z == pytest.approx(170.0)
