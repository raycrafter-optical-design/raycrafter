"""The field editor on a 13-inch laptop: no box may be cut off by the row that holds it.

This has gone wrong repeatedly, as each new control made the panel a little taller than the
pane it gets. A box keeps its own height when that happens, so the check is that every box
lies inside each of its parents, up to the editor.
"""

import pytest
from PyQt6.QtCore import QPoint, QRect
from PyQt6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox

from raycrafter.gui.field_editor import GUIDE_LIGHT
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool

# A 1440 x 900 screen less the menu bar, dock and title bar; and a smaller window
WINDOW_SIZES_PX = [(1440, 760), (1280, 700)]


def cut_off(editor) -> list[str]:
    """The boxes, drop-downs and checkboxes that stick out of a parent."""
    found = []
    for kind in (QAbstractSpinBox, QComboBox, QCheckBox):
        for control in editor.findChildren(kind):
            if not control.isVisibleTo(editor):
                continue
            parent = control.parentWidget()
            while parent is not None:
                inside = QRect(control.mapTo(parent, QPoint(0, 0)), control.size())
                if not parent.rect().contains(inside):
                    name = control.text() if hasattr(control, "text") else control.currentText()
                    found.append(f"{name!r} in {type(parent).__name__}")
                    break
                if parent is editor:
                    break
                parent = parent.parentWidget()
    return found


@pytest.mark.parametrize("width, height", WINDOW_SIZES_PX)
def test_nothing_in_the_field_editor_is_cut_off_on_a_small_laptop(application, width, height):
    window = MainWindow()
    window.resize(width, height)
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    light = editor.light_kind_box

    def settled(mode: str) -> None:
        for _ in range(3):
            application.processEvents()
        assert cut_off(editor) == [], mode

    settled("beams")
    window.model.set_scan_mirror(True)  # as a loaded file may have it
    editor.refresh()
    settled("scan mirror")
    window.model.set_scan_mirror(False)
    editor.refresh()
    for kind in (True, GUIDE_LIGHT, False):
        light.setCurrentIndex(light.findData(kind))
        settled(str(kind))
        sketch = editor.fibre_sketch
        assert sketch.isVisibleTo(editor) == (kind == GUIDE_LIGHT)
        if kind == GUIDE_LIGHT:
            # Under the core and NA it draws, above the other settings (#454).
            top = sketch.mapTo(editor, sketch.rect().topLeft()).y()
            bottom = sketch.mapTo(editor, sketch.rect().bottomLeft()).y()
            core = editor.value_sliders["guide_diameter_mm"]
            assert core.mapTo(editor, core.rect().bottomLeft()).y() < top
            assert (
                bottom
                < editor.settings_panel.mapTo(editor, editor.settings_panel.rect().topLeft()).y()
            )
            # The list's container must not leave an empty column beside the visible list.
            assert editor.list_stack.width() == editor.guide_wavelength_list.width()
        else:
            assert editor.list_panel.geometry().bottom() < editor.values_stack.geometry().top()
    window.close()


def test_field_rows_scroll_without_expanding_the_form(application):
    window = MainWindow()
    window.resize(1450, 900)
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    for _ in range(5):
        editor.add_button.click()
    application.processEvents()
    assert editor.field_list.count() > 4
    assert editor.field_list.verticalScrollBar().maximum() > 0
    assert editor.field_list.currentRow() == editor.field_list.count() - 1
    assert editor.values_stack.y() > editor.list_panel.y()
    window.close()
