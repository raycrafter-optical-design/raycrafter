"""A detector's sizes and its housing: a section drawn to scale with its dimensions, and a box for
each of them (#593). A size that is changed makes it a detector of the user's own.

``HousingDialog`` is opened from the search window's form (``search_values``). What a housing is, and
which ones cannot be, is ``core.detector_parts``'s business.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.detector import MAX_DETECTOR_SIZE_MM
from raycrafter.core.detector_parts import (
    check_housing,
    housing_profile_mm,
    own_detector,
    part_of,
)
from raycrafter.core.state import Detector, DetectorHousing, DetectorShape, HousingOpening
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.scrolling_dialog import ScrollingDialog
from raycrafter.gui.style import section_label

BOX_WIDTH_PX = 92
SMALLEST_MM = 0.01
SIZES = {"diameter_mm": "Diameter", "width_mm": "Width", "height_mm": "Height"}
DECIMALS = 2
DRAWING_PX = (470, 400)
LANE_PX = 46  # between the dimension lines of two openings
ARROW_PX = 5.0
SIDE_PX, ABOVE_PX = 22, 26
WALL_PX = 1.6


class HousingDrawing(QWidget):
    """The section through the housing's axis: light comes from the left, onto the active area."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(*DRAWING_PX)
        self.detector: Detector | None = None
        self.labels: list[tuple[QRectF, Qt.AlignmentFlag, str]] = []

    def sizeHint(self) -> QSize:
        """The size it is drawn for."""
        return QSize(*DRAWING_PX)

    def show_detector(self, detector: Detector) -> None:
        """Draw this one, which has a housing that can be."""
        self.detector = detector
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """Draw the walls, the active area and the dimensions."""
        part = part_of(self.detector)
        if self.detector is None or part is None:
            return
        self.labels = []
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        depths, heights = housing_profile_mm(part)  # depths up to 0, at the active area
        depth_mm = max(part.active_depth_mm, 1.0)
        lanes_px = LANE_PX * len(part.openings)
        room = QRectF(self.rect()).adjusted(SIDE_PX + lanes_px, ABOVE_PX, -110, -ABOVE_PX - 26)
        scale = min(room.width() / depth_mm, room.height() / part.front_width_mm)
        active_x = room.left() + 0.5 * (room.width() + part.active_depth_mm * scale)
        middle = room.center().y()

        def at(depth: float, height: float) -> QPointF:
            return QPointF(active_x + depth * scale, middle - height * scale)

        front_x = at(-part.active_depth_mm, 0.0).x()
        painter.setPen(QPen(QColor(palette.FAINT), 1.0, Qt.PenStyle.DashDotLine))
        painter.drawLine(QPointF(4.0, middle), QPointF(active_x + 14.0, middle))
        for side in (1.0, -1.0):  # the walls, filled out to the edge of the front
            line = [at(x, side * y) for x, y in zip(depths, heights, strict=True)]
            outside = at(0.0, side * 0.5 * part.front_width_mm)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.HOUSING_FILL))
            painter.drawPolygon(QPolygonF([*line, outside]))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(palette.DETECTOR_HOUSING), WALL_PX))
            painter.drawPolyline(QPolygonF(line))
        half_mm = self.detector.half_height_mm
        pen = QPen(QColor(palette.DETECTOR), 5.0)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.drawLine(at(0.0, half_mm), at(0.0, -half_mm))

        for number, opening in enumerate(part.openings):
            x = front_x - 14.0 - LANE_PX * (len(part.openings) - 1 - number)
            top, bottom = at(0.0, 0.5 * opening.diameter_mm), at(0.0, -0.5 * opening.diameter_mm)
            edge_x = at(opening.from_mm - part.active_depth_mm, 0.0).x()
            self._upright(painter, x, top.y(), bottom.y(), edge_x, f"Ø{opening.diameter_mm:g}")
        top, bottom = at(0.0, half_mm), at(0.0, -half_mm)
        words = f"Ø{self.detector.diameter_mm:g}"
        if self.detector.shape != DetectorShape.ROUND:
            words = f"{self.detector.width_mm:g} \u00d7 {self.detector.height_mm:g}"
        self._upright(painter, active_x + 24.0, top.y(), bottom.y(), active_x, words, to_right=True)

        y = at(0.0, -0.5 * part.front_width_mm).y() + 16.0
        painter.setPen(QPen(QColor(palette.TEXT_MUTED), 1.0))
        for x in (front_x, active_x):
            painter.drawLine(QPointF(x, y - 12.0), QPointF(x, y + 5.0))
        painter.drawLine(QPointF(front_x, y), QPointF(active_x, y))
        painter.setPen(QColor(palette.TEXT))
        painter.drawText(
            QRectF(0.5 * (front_x + active_x) - 120.0, y + 3.0, 240.0, 20.0),
            Qt.AlignmentFlag.AlignCenter,
            f"{part.active_depth_mm:g} mm deep",
        )
        for box, place, words in self.labels:  # over the lines of the others
            taken = painter.boundingRect(box, int(place), words)
            painter.fillRect(taken, QColor(palette.PAPER))
            painter.drawText(box, place, words)
        painter.setPen(QColor(palette.TEXT_MUTED))
        painter.drawText(QPointF(6.0, 16.0), "light from here \u2192")
        painter.end()

    def _upright(
        self,
        painter: QPainter,
        x: float,
        top: float,
        bottom: float,
        from_x: float,
        words: str,
        to_right: bool = False,
    ) -> None:
        """An upright dimension line at ``x`` for something that ends at ``from_x``."""
        painter.setPen(QPen(QColor(palette.TEXT_MUTED), 0.8))
        for y in (top, bottom):
            painter.drawLine(QPointF(x, y), QPointF(from_x, y))
        painter.drawLine(QPointF(x, top), QPointF(x, bottom))
        painter.setBrush(QColor(palette.TEXT_MUTED))
        if bottom - top > 3.0 * ARROW_PX:
            for y, way in ((top, 1.0), (bottom, -1.0)):
                painter.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(x, y),
                            QPointF(x - 0.4 * ARROW_PX, y + way * ARROW_PX),
                            QPointF(x + 0.4 * ARROW_PX, y + way * ARROW_PX),
                        ]
                    )
                )
        side = Qt.AlignmentFlag.AlignLeft if to_right else Qt.AlignmentFlag.AlignHCenter
        box = QRectF(x + 6.0, 0.5 * (top + bottom) - 10.0, 100.0, 20.0)
        if not to_right:  # above the line, where nothing else is
            box = QRectF(x - 0.5 * LANE_PX, top - 19.0, LANE_PX, 18.0)
        self.labels.append((box, side | Qt.AlignmentFlag.AlignVCenter, words))


class HousingDialog(ScrollingDialog):
    """The drawing and the sizes of a detector with a housing.

    Parameters
    ----------
    detector : Detector
        One with a housing of its own (``detector_parts.own_detector``).
    name : str
        What it is called.
    parent : QWidget or None

    Attributes
    ----------
    detector : Detector
        As the boxes have it.
    is_changed : bool
        Whether that differs from what it was opened with.
    """

    def __init__(self, detector: Detector, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("The detector and its housing")
        self.first = self.detector = own_detector(detector)
        housing = self.first.housing
        assert housing is not None

        self.drawing = HousingDrawing()
        paper = QFrame()
        paper.setObjectName("searchPaper")
        inside = QVBoxLayout(paper)
        inside.addWidget(self.drawing)

        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(5)
        self.sizes: dict[str, QDoubleSpinBox] = {}
        self.names: dict[str, QLabel] = {}
        self._heading("Active area")
        self.shape_box = drop_down(BOX_WIDTH_PX)
        for shape, words in (
            (DetectorShape.ROUND, "Round"),
            (DetectorShape.RECTANGLE, "Rectangle"),
        ):
            self.shape_box.addItem(words, shape)
        self.shape_box.setCurrentIndex(self.shape_box.findData(self.first.shape))
        self.shape_box.currentIndexChanged.connect(self._typed)
        line = self.grid.rowCount()
        self.grid.addWidget(QLabel("Shape"), line, 0)
        self.grid.addWidget(self.shape_box, line, 1)
        for key, words in SIZES.items():
            self.sizes[key] = self._row(words, getattr(self.first, key))
            self.names[key] = self.last_name
        self.depth_box = self._row("Behind the front by", housing.active_depth_mm)
        self._heading("Housing")
        self.front_box = self._row("Width of the front", housing.front_width_mm)
        self._heading("Openings, from the front")
        line = self.grid.rowCount()
        for column, words in enumerate(("Diameter", "From", "To"), start=1):
            label = QLabel(words)
            label.setObjectName("hintLabel")
            self.grid.addWidget(label, line, column)
        self.openings: list[tuple[QDoubleSpinBox, ...]] = []
        for number, opening in enumerate(housing.openings, start=1):
            line = self.grid.rowCount()
            self.grid.addWidget(QLabel(f"Opening {number}"), line, 0)
            values = (opening.diameter_mm, opening.from_mm, opening.to_mm)
            boxes = tuple(self._box(value) for value in values)
            boxes[0].setSpecialValueText("none")
            boxes[0].setToolTip("0: this opening is not there")
            for column, box in enumerate(boxes, start=1):
                self.grid.addWidget(box, line, column)
            self.openings.append(boxes)
        self.words = QLabel()
        self.words.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        beside = QVBoxLayout()
        self.name, self.heading = name, section_label(name)
        beside.addWidget(self.heading)
        beside.addLayout(self.grid)
        beside.addSpacing(6)
        beside.addWidget(self.words)
        beside.addStretch(1)
        layout = QHBoxLayout()
        layout.setSpacing(16)
        layout.addWidget(paper, 1)
        layout.addLayout(beside)
        self.lay_out(layout, self.buttons)
        self._typed()

    def _heading(self, words: str) -> None:
        label = QLabel(f"<b>{words}</b>")
        line = self.grid.rowCount()
        self.grid.setRowMinimumHeight(line, 28)
        self.grid.addWidget(label, line, 0, 1, 4, Qt.AlignmentFlag.AlignBottom)

    def _row(self, words: str, value: float) -> QDoubleSpinBox:
        line = self.grid.rowCount()
        box = self._box(value)
        self.last_name = QLabel(words)
        self.grid.addWidget(self.last_name, line, 0)
        self.grid.addWidget(box, line, 1)
        return box

    def _box(self, value: float) -> QDoubleSpinBox:
        box = number_box(BOX_WIDTH_PX, (0.0, MAX_DETECTOR_SIZE_MM), DECIMALS, " mm")
        box.setSingleStep(0.1)
        box.setKeyboardTracking(True)  # the drawing follows the typing
        box.setValue(value)
        box.valueChanged.connect(self._typed)
        return box

    @property
    def is_changed(self) -> bool:
        """True if a size is no longer what it was."""
        return self.detector != self.first

    def _typed(self) -> None:
        """Bring the drawing and the words up to date with the boxes."""
        shape = self.shape_box.currentData()
        sizes: dict[str, Any] = {key: box.value() for key, box in self.sizes.items()}
        for key, box in self.sizes.items():
            is_its = (key == "diameter_mm") == (shape == DetectorShape.ROUND)
            box.setVisible(is_its)
            self.names[key].setVisible(is_its)
            if not is_its:
                sizes[key] = getattr(self.first, key)
        openings = tuple(
            HousingOpening(start.value(), end.value(), across.value())
            for across, start, end in self.openings
            if across.value() > 0.0
        )
        assert self.first.housing is not None
        depth_mm, window = self.depth_box.value(), self.first.housing.window
        has_room = window is None or window.from_mm + window.thickness_mm <= depth_mm
        housing = DetectorHousing(
            depth_mm, self.front_box.value(), openings, window if has_room else None
        )
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert ok is not None
        try:
            if min(sizes.values()) < SMALLEST_MM:
                raise ValueError("The active area needs a size")
            check_housing(housing)
        except ValueError as problem:
            ok.setEnabled(False)
            self.words.setText(str(problem))
            self.words.setStyleSheet(f"color: {palette.WARNING_TEXT};")
            return
        self.detector = replace(self.first, shape=shape, housing=housing, **sizes)
        ok.setEnabled(True)
        ok.setText("Use these sizes" if self.is_changed else "OK")
        self.heading.setText("Custom detector" if self.is_changed else self.name)
        self.words.setStyleSheet("")
        self.words.setText(
            "It becomes a detector of your own. On the bench you can give it a name."
            if self.is_changed
            else "Change a size to make it a detector of your own."
        )
        self.drawing.show_detector(self.detector)
