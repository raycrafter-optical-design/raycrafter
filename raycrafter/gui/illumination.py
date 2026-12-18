"""Retractable source choices at the right edge of Analysis."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, QTimer, QVariantAnimation, pyqtSignal
from PyQt6.QtWidgets import QPushButton, QWidget

from raycrafter.gui.field_editor import LIGHT_KINDS, FieldEditor

TAB_EDGE = 14  # logical pixels exposed when the labels are tucked away


class IlluminationTabs(QWidget):
    """Reveal horizontal labels on approach. Only deliberate activation changes light."""

    toggle_editor = pyqtSignal(bool)

    def __init__(self, workspace: QWidget, column: QWidget, editor: FieldEditor) -> None:
        super().__init__(workspace)
        self.workspace = workspace
        self.column = column
        self.editor = editor
        self.buttons = []
        self.slide = QVariantAnimation(self)
        self.slide.setDuration(150)
        self.slide.setStartValue(0.0)
        self.slide.setEndValue(1.0)
        self.slide.valueChanged.connect(self._place)
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self._animate)
        for label, (description, kind) in zip(
            ("Beams", "Object", "Light guide", "Tissue"), LIGHT_KINDS, strict=True
        ):
            button = QPushButton(label, self)
            button.setObjectName("sourceTab")
            button.setAccessibleName(description)
            button.setCheckable(True)
            button.clicked.connect(lambda checked, kind=kind: self._choose(kind))
            button.installEventFilter(self)
            self.buttons.append(button)
        self.tab_width = max(button.sizeHint().width() for button in self.buttons) + TAB_EDGE
        self.tab_height = max(button.sizeHint().height() for button in self.buttons) + 6
        workspace.installEventFilter(self)
        column.installEventFilter(self)
        editor.light_shown.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Mark the source actually in use, including after undo and refused changes."""
        for button, (_, kind) in zip(self.buttons, LIGHT_KINDS, strict=True):
            button.setChecked(kind == self.editor.light_kind_box.currentData())

    def _choose(self, kind: object) -> None:
        box = self.editor.light_kind_box
        if self.editor.isVisible() and box.currentData() == kind:
            self.toggle_editor.emit(False)
        else:
            if not self.editor.isVisible():
                self.toggle_editor.emit(True)
            # Use the normal conversion, validation and undo path. The combo reorders.
            box.setCurrentIndex(box.findData(kind))
        self.refresh()
        self.delay.stop()
        self.slide.stop()
        self.slide.setCurrentTime(0)
        self.column.setFocus()
        self._place()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Keep the tab ends in the gutter and reveal the labels for keyboard users."""
        if watched in (self.workspace, self.column):
            if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show):
                self._place()
        elif event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self.delay.start(0)
        return False

    def enterEvent(self, event) -> None:
        """Ignore brief crossings of the outer edge."""
        self.delay.start(100)

    def leaveEvent(self, event) -> None:
        """Allow time to move back onto a neighbouring label."""
        self.delay.start(240)

    def _animate(self) -> None:
        reveal = self.underMouse() or any(button.hasFocus() for button in self.buttons)
        direction = QVariantAnimation.Direction
        if (
            reveal == (self.width() == self.tab_width)
            and self.slide.state() == QVariantAnimation.State.Stopped
        ):
            return
        self.slide.setDirection(direction.Forward if reveal else direction.Backward)
        self.slide.start()

    def _place(self) -> None:
        width = TAB_EDGE + round((self.tab_width - TAB_EDGE) * self.slide.currentValue())
        height = min(self.tab_height, self.column.height() // len(self.buttons))
        self.setGeometry(
            self.workspace.width() - width, self.column.y(), width, height * len(self.buttons)
        )
        for index, button in enumerate(self.buttons):
            button.setGeometry(0, index * height, self.tab_width, height - 2)
