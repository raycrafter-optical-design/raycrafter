"""The footer's light button: names the source in use and opens its editor."""

from __future__ import annotations

from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from raycrafter.gui.field_controls import GUIDE_LIGHT, PHANTOM_LIGHT
from raycrafter.gui.field_editor import FieldEditor

# The button's word for each kind of light (the "Light" switch's data).
SOURCE_NAMES = {False: "Field", True: "Object", GUIDE_LIGHT: "Fibre", PHANTOM_LIGHT: "Phantom"}
CORNER_GAP_PX = 10  # ends where the rounded corner of the window starts
BUTTON_PADDING_PX = 32


class SourceButton(QWidget):
    """A button at the right end of the footer, checked while the source editor is open.

    ``button.clicked(bool)`` says whether the editor is wanted. The source itself is changed
    by the "Light" switch at the editor's top.
    """

    def __init__(self, editor: FieldEditor) -> None:
        super().__init__()
        self.editor = editor
        self.button = QPushButton()
        self.button.setObjectName("sourceButton")
        self.button.setCheckable(True)
        self.button.setToolTip("Light source settings")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, CORNER_GAP_PX, 0)
        row.addWidget(self.button)
        # One width for every name, so that changing the source moves nothing else.
        metrics = QFontMetrics(self.button.font())
        widest = max(metrics.horizontalAdvance(name) for name in SOURCE_NAMES.values())
        self.button.setFixedSize(widest + BUTTON_PADDING_PX, 22)
        editor.light_shown.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Name the source actually in use, including after undo and refused changes."""
        self.button.setText(SOURCE_NAMES[self.editor.light_kind_box.currentData()])
