"""Preview pickers for scanner and optomechanical tools (#450, #451).

All choices are local examples. Nothing is loaded from a catalogue or placed on the bench.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.gui.bar_controls import drop_down
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.tool_icons import optomech_icon, scanner_icon

SCANNER = "Scanner"
OPTOMECH = "Optomechanical component"
PAIR = "Close-coupled pair"


class ComponentPreview(QDialog):
    """A sample component choice and orientation, opened without switching bench tools."""

    def __init__(self, parent: QWidget | None, kind: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{kind} — preview")
        self.kind = kind
        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.form.setVerticalSpacing(10)
        if kind == SCANNER:
            self.icon = scanner_icon()
            self.part = self._choice("Scanner", ("Galvanometer", "Resonant scanner", PAIR))
            self.axis = self._choice("Axis", ("Fast", "Slow"))
            self.order = self._choice("Order", ("Fast then slow", "Slow then fast"))
        else:
            self.icon = optomech_icon()
            self.part = self._choice("Component", ("Cage cube", "Filter cube", "Beamsplitter cube"))
            self.face = self._choice(
                "Entrance face", ("Front", "Back", "Top", "Bottom", "Left", "Right")
            )
        self.rotation = self._choice("Rotation", ("0°", "90°", "180°", "270°"))
        self.picture = QLabel()
        self.picture.setFixedSize(190, 148)
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setStyleSheet(
            f"background: {palette.PAPER}; border: 1px solid {palette.BORDER}; border-radius: 6px;"
        )
        self.caption = QLabel()
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setStyleSheet(f"color: {palette.ACCENT_DARK}; font-weight: bold;")
        columns = QHBoxLayout()
        columns.setSpacing(20)
        columns.addLayout(self.form)
        example = QVBoxLayout()
        example.addWidget(self.picture)
        example.addWidget(self.caption)
        columns.addLayout(example)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 14)
        layout.addLayout(columns)
        footer = QHBoxLayout()
        footer.addWidget(QLabel("Example choices only. Nothing will be placed on the bench."))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        layout.addLayout(footer)
        for box in self.findChildren(CurrentFirstComboBox):
            box.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def _choice(self, label: str, options: tuple[str, ...]) -> CurrentFirstComboBox:
        box = drop_down(196)
        for name in options:
            box.addItem(name, name)
        self.form.addRow(label, box)
        return box

    def refresh(self) -> None:
        """Turn the icon with the selected roll and show both mirrors for a pair."""
        pair = self.kind == SCANNER and self.part.currentData() == PAIR
        if self.kind == SCANNER:
            self.axis.setEnabled(not pair)
            self.order.setEnabled(pair)
            label = self.order.currentData() if pair else f"{self.axis.currentData()} axis"
        else:
            label = f"{self.face.currentData()} entrance"
        angle = self.rotation.currentData()
        self.caption.setText(f"{label} · {angle}")
        canvas = QPixmap(360, 268)
        canvas.fill(Qt.GlobalColor.transparent)
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.translate(180, 134)
        for index in range(2 if pair else 1):
            painter.save()
            if pair:
                painter.translate(-84 if index == 0 else 84, 0)
            painter.rotate(int(angle[:-1]) + 90 * index)
            size = 164 if pair else 236
            painter.drawPixmap(-size // 2, -size // 2, size, size, self.icon.pixmap(192, 192))
            painter.restore()
        painter.end()
        canvas.setDevicePixelRatio(2)
        self.picture.setPixmap(canvas)
