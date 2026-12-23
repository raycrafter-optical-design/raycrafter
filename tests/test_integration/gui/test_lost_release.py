"""GUI tests: a drag whose mouse release never reached what was held is ended (#519)."""

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialog, QStyle, QStyleOptionSlider

from raycrafter.gui import main_window
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture
def window(application, simulated_drags_are_held, monkeypatch):
    """A window that looks at the real mouse buttons, as the application does."""
    monkeypatch.setattr(main_window, "mouse_button_is_down", simulated_drags_are_held)
    window = MainWindow(act508_model())
    window.show()
    window.finish_pending_redraw()
    application.processEvents()
    yield window
    window.close()


def slider_in_view(window):
    """The first slider of the context bar's fields that can be pressed, and its handle's
    place in the window."""
    for scaled in window.context_bar.field_settings.sliders.values():
        slider = scaled.slider
        if slider.isVisible() and slider.isEnabled():
            option = QStyleOptionSlider()
            slider.initStyleOption(option)
            handle = slider.style().subControlRect(
                QStyle.ComplexControl.CC_Slider,
                option,
                QStyle.SubControl.SC_SliderHandle,
                slider,
            )
            return scaled, slider.mapTo(window, handle.center())
    raise AssertionError("no slider to press")


def test_a_drag_cut_short_by_a_dialog_ends_and_undo_works_again(application, window, monkeypatch):
    """The press and release are real events for the window, so Qt's own rules decide who gets
    them: a window behind a modal dialog does not get the release."""
    scaled, place = slider_in_view(window)
    changes = []
    scaled.value_changed.connect(changes.append)
    native = window.windowHandle()
    QTest.mousePress(native, LEFT, pos=place)
    assert scaled.is_dragging() and window.is_dragging()
    QTest.mouseMove(native, place + QPoint(12, 0))
    application.processEvents()
    assert changes and window.is_dragging()  # a real drag goes on while the button is down
    assert not window.model.history.can_undo  # nothing is recorded during it

    dialog = QDialog(window)
    dialog.setModal(True)
    dialog.show()
    with monkeypatch.context() as patch:
        # Not to end the drag while the release is dispatched, which also runs redraws
        patch.setattr(main_window, "mouse_button_is_down", lambda: True)
        QTest.mouseRelease(native, LEFT, pos=place + QPoint(12, 0))
        application.processEvents()
        dialog.close()
        assert window.is_dragging()  # the release never came
    assert not window.is_dragging()
    assert not scaled.is_dragging()
    window.finish_pending_redraw()  # the redraw a release asks for
    assert window.model.history.can_undo
    window.undo()
    assert not window.model.history.can_undo


@pytest.mark.parametrize("held", ["image", "source", "evaluation", "element", "focal", "strip"])
def test_whatever_is_held_is_let_go_once_with_no_button_down(application, window, held):
    window.evaluation_bar.separate_box.setChecked(True)
    window.finish_pending_redraw()
    side_view = window.side_view
    holder = {
        "image": side_view.image_line,
        "source": side_view.source_line,
        "evaluation": side_view.evaluation_plane.line,
        "element": side_view.element_graphics[0].region,
        "focal": window.focal_rays_panel.image_line,
        "strip": window.field_editor.hue_strip,
    }[held]
    if held == "strip":
        holder._dragging = True
    else:
        holder.moving = True
        holder.scene().dragItem = holder
        holder.scene().dragButtons = [LEFT]
    if held == "element":
        side_view.element_drag_active = True
    assert not window.is_dragging()
    assert window.update_timer.isActive()  # redrawn, as after a release
    if held == "strip":
        assert not holder.is_dragging()
    else:
        assert not holder.moving
        assert holder.scene().dragItem is None and holder.scene().dragButtons == []
    window.finish_pending_redraw()
    assert not window.is_dragging() and not window.update_timer.isActive()
