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
    original_top = editor.bottom_part.y()
    editor.mirror_box.setChecked(True)
    settled("scan mirror")
    editor.mirror_box.setChecked(False)
    for kind in (True, GUIDE_LIGHT, False):
        light.setCurrentIndex(light.findData(kind))
        settled(str(kind))
        sketch = editor.fibre_sketch
        assert sketch.isVisibleTo(editor) == (kind == GUIDE_LIGHT)
        if kind == GUIDE_LIGHT:
            assert editor.bottom_part.y() < original_top
            assert sketch.y() > editor.rays_box.geometry().bottom()
            # The list's container must not leave an empty column beside the visible list.
            assert editor.list_stack.width() == editor.guide_wavelength_list.width()
            assert sketch.x() == editor.hue_strip.x() == editor.list_stack.width() + 12
            assert sketch.geometry().right() == editor.bottom_part.rect().right()
            assert editor.bottom_part.rect().contains(sketch.geometry())
        else:
            assert editor.bottom_part.y() == original_top
    window.close()
