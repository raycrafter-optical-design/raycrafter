"""GUI tests: undo and redo."""

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model


def drag_lens(side_view, element_index: int, requested_front_z: float) -> None:
    """One movement of a drag: the lens is not let go.

    ``setRegion`` would also signal that the drag had finished, so its signals are blocked.
    """
    graphics = side_view.element_graphics[element_index]
    thickness = side_view.model.state.elements[element_index].thickness
    graphics.region.blockSignals(True)
    graphics.region.setRegion((requested_front_z, requested_front_z + thickness))
    graphics.region.blockSignals(False)
    side_view.on_element_dragged(graphics)


def test_a_whole_drag_is_one_undo_step(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    assert not window.undo_action.isEnabled()  # the start-up autofocus cannot be undone
    start_z = window.model.state.elements[0].z

    for front_z in (90.0, 80.0, 70.0):
        drag_lens(window.side_view, 0, front_z)
        application.processEvents()  # redraws happen during the drag
    window.undo()  # ignored while the lens is held
    assert window.model.state.elements[0].z == pytest.approx(70.0)
    window.side_view.on_element_drag_finished()
    application.processEvents()

    window.undo_action.trigger()
    application.processEvents()
    assert window.model.state.elements[0].z == start_z
    assert not window.undo_action.isEnabled()
    window.redo_action.trigger()
    application.processEvents()
    assert window.model.state.elements[0].z == pytest.approx(70.0)
    window.close()


def test_undo_brings_back_a_deleted_lens_and_new_clears_history(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.delete_element(0)
    window.undo()  # before the redraw has run
    application.processEvents()
    assert len(window.model.state.elements) == 1
    assert len(window.side_view.element_graphics) == 1

    window.files.new_design()
    application.processEvents()
    assert not window.undo_action.isEnabled()
    assert not window.redo_action.isEnabled()
    window.close()


def test_undo_with_lock_focus_does_not_get_stuck(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.model.state.image_z = 250.0  # well out of focus
    window.request_update()
    application.processEvents()
    window.lock_focus_button.setChecked(True)  # refocuses: a step
    application.processEvents()

    window.undo()  # back to 250 mm, which "Lock focus" at once refocuses
    application.processEvents()
    assert window.redo_action.isEnabled()
    window.undo()  # the earlier move of the image plane
    application.processEvents()
    assert window.model.state.image_z > 300.0
    assert window.redo_action.isEnabled()
    window.close()


def test_undo_keys_work_from_a_field_box_and_spun_values_undo_together(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    box = window.field_editor.value_boxes["angle_deg"]
    box.setFocus()
    for _ in range(3):
        box.stepUp()
        application.processEvents()
    assert window.model.state.selected_field.angle_deg == pytest.approx(0.3)

    QTest.keyClick(box, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    application.processEvents()
    assert window.model.state.selected_field.angle_deg == 0.0
    assert box.value() == 0.0

    QTest.keyClick(
        box,
        Qt.Key.Key_Z,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    application.processEvents()
    assert box.value() == pytest.approx(0.3)
    window.close()


def test_dragging_the_last_lens_pushes_the_image_plane(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.lock_focus_button.setChecked(False)
    start_z, start_image_z = window.model.state.elements[0].z, window.model.state.image_z

    for front_z in (start_image_z, start_image_z + 50.0):
        drag_lens(window.side_view, 0, front_z)
        application.processEvents()

    state = window.model.state
    assert state.elements[0].z == pytest.approx(start_image_z + 50.0)
    standoff_mm = state.image_z - state.elements[0].back_z
    assert standoff_mm == pytest.approx(20.0, abs=0.1)  # a tenth of f = 200 mm
    assert window.side_view.image_line.value() == pytest.approx(state.image_z)

    window.side_view.on_element_drag_finished()
    application.processEvents()
    window.undo_action.trigger()
    application.processEvents()
    assert window.model.state.elements[0].z == start_z
    assert window.model.state.image_z == start_image_z
    window.close()
