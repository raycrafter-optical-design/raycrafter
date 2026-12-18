"""Live Newtonian section and readouts for the instrument dialog.

The mirrors share a scale. The folded leg is extended for legibility. The tube, focuser and corrector
symbol are illustrative. Rays show the primary's on-axis cone before correction.
"""

from __future__ import annotations

from collections.abc import Mapping

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core import newtonian
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.style import serif_family

INK = QColor(palette.TOOL_INK)
BRASS = QColor(palette.TOOL_BRASS)
GLASS = QColor(palette.TOOL_GLASS)
RAY = QColor(palette.TOOL_RAY)


def section_label(text: str, size_px: int = 17) -> QLabel:
    """A printed section title for the input and results columns."""
    label = QLabel(text)
    label.setStyleSheet(f'font: bold {size_px}px "{serif_family()}"; color: {palette.TEXT};')
    return label


class NewtonianPreview(QWidget):
    """Show a scaled optical section and two columns of calculated values."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.heading = section_label("")
        self.heading.setWordWrap(True)
        self.heading.setFixedHeight(32)
        layout.addWidget(self.heading)
        self.section = _Section()
        layout.addWidget(self.section, 1)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        grid.setColumnMinimumWidth(2, 18)
        self.values: list[QLabel] = []
        for column, title, names in (
            (0, "Secondary mirror", ("Minor axis", "Obstruction", "Offset", "Distance to focus")),
            (
                3,
                "At the eyepiece",
                ("Fully lit field", "Plate scale", "Dawes’ limit", "Useful magnification"),
            ),
        ):
            grid.addWidget(section_label(title), 0, column, 1, 2)
            for row, name in enumerate(names, 1):
                grid.addWidget(QLabel(name), row, column)
                value = QLabel()
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                value.setStyleSheet(f"font-weight: 600; color: {palette.ACCENT_DARK};")
                grid.addWidget(value, row, column + 1)
                self.values.append(value)
        layout.addLayout(grid)
        self.note = QLabel()
        self.note.setFixedHeight(22)
        self.note.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        layout.addWidget(self.note)

    def refresh(self, inputs: Mapping[str, InstrumentInput]) -> bool:
        """Recompute the section and readouts together. Clear stale results on an invalid edit."""
        try:
            scope = newtonian.telescope_summary(inputs)
        except ValueError as error:
            self.section.scope = None
            self.section.update()
            self.heading.setText(str(error))
            self.heading.setStyleSheet(f"color: {palette.WARNING_TEXT}; font-weight: bold;")
            self.heading.setFixedHeight(32 + self.section.minimumHeight() + self.layout().spacing())
            self.section.hide()
            for label in self.values:
                label.setText("—")
            self.note.clear()
            return False
        self.heading.setFixedHeight(32)
        self.heading.setStyleSheet(f'font: bold 21px "{serif_family()}"; color: {palette.TEXT};')
        self.heading.setText(scope.heading)
        self.section.scope = scope
        self.section.field_stop_mm = newtonian.BARREL_FIELD_STOPS_MM[str(inputs["barrel"])]
        self.section.show()
        self.section.update()
        readings = (
            f"{scope.minor_mm:.1f} mm",
            f"{scope.obstruction_percent:.1f}%",
            f"{scope.offset_mm:.1f} mm" if inputs["offset"] == newtonian.ON else "Off",
            f"{scope.to_focus_mm:g} mm",
            f"{scope.field_arcmin:.1f} arcmin",
            f"{scope.plate_scale:.1f} arcsec/mm",
            f"{scope.resolution_arcsec:.2f} arcsec",
            scope.magnification,
        )
        for label, value in zip(self.values, readings, strict=True):
            label.setText(value)
        result = newtonian.corrector_result(inputs)
        self.note.setText(
            result.text().capitalize().replace("; mirror", " · mirror")
            if result
            else "On-axis rays at prime focus. Tube and focuser are schematic."
        )
        return True


class _Section(QWidget):
    """Fold the primary cone across the 45 degree secondary in side view."""

    def __init__(self) -> None:
        super().__init__()
        self.scope: newtonian.TelescopeSummary | None = None
        self.field_stop_mm = 0.0
        self.setMinimumHeight(215)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def paintEvent(self, event: QPaintEvent | None) -> None:  # noqa: N802
        scope = self.scope
        if scope is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(palette.BORDER), 1))
        painter.setBrush(QColor(palette.PAPER))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 7, 7)
        separation = scope.mirror_focal_mm - scope.to_focus_mm
        radius = scope.diameter_mm / 2
        # Reserve space above the tube for the barrel and an exposed focal plane.
        clearance = 44
        scale = min(
            (self.height() - 86 - clearance) / (2 * radius),
            (self.width() - 155) / separation,
            (self.height() - 86) / (radius + scope.to_focus_mm),
        )
        length = separation * scale
        half = radius * scale
        focus = max(half + clearance, scope.to_focus_mm * scale)
        left = (self.width() - length) / 2 + 29
        axis = (self.height() + focus - half) / 2 - 1
        painter.translate(left, axis)
        font = QFont(serif_family())
        font.setPixelSize(13)
        painter.setFont(font)
        barrel = max(10, self.field_stop_mm * scale / 2 + 4)
        wall = half + 6
        rim = focus - 11
        self._tube(painter, length, wall, rim, barrel)
        if scope.corrector:
            painter.setPen(QPen(INK, 1))
            painter.setBrush(GLASS)
            for offset in (-3, 3):
                painter.drawEllipse(QPointF(0, -(rim + wall) / 2 + offset), barrel - 2, 2.6)
        painter.setPen(QPen(QColor(palette.TEXT_MUTED), 0.8, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(-90, 0), QPointF(length, 0))
        painter.drawLine(QPointF(0, 0), QPointF(0, -focus))
        self._mirrors(painter, scope, scale, length, half)
        self._rays(painter, scope, scale, length, half, focus)
        self._labels(painter, length, wall, focus, scope, scale)
        painter.end()

    @staticmethod
    def _tube(painter: QPainter, length: float, wall: float, rim: float, barrel: float) -> None:
        """Cut away the tube wall at the focuser and shade the brass retaining rings."""
        painter.setPen(QPen(INK, 1))
        painter.setBrush(QColor(palette.TOOL_LIGHT))
        for y in (-wall - 4, wall):
            painter.drawRect(QRectF(-64, y, length + 82, 4))
        painter.setBrush(QColor(palette.PAPER))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(QRectF(-barrel, -wall - 5, 2 * barrel, 6))
        painter.setPen(QPen(INK, 1))
        painter.setBrush(BRASS)
        for y in (-wall - 7, wall - 1):
            for x in (-68, length - 9):
                painter.drawRect(QRectF(x, y, 13, 8))
                for index in range(2, 13, 3):
                    painter.drawLine(QPointF(x + index, y + 1), QPointF(x + index - 1, y + 7))
        painter.drawRect(QRectF(length + 13, -wall - 5, 7, 2 * wall + 10))
        for side in (-1, 1):
            x = side * barrel
            painter.drawRect(QRectF(x - 2, -rim, 4, rim - wall))
            painter.drawRect(QRectF(x - 4, -rim - 2, 8, 4))
            painter.drawRect(QRectF(x - 5, -wall - 6, 10, 6))

    @staticmethod
    def _mirrors(
        painter: QPainter,
        scope: newtonian.TelescopeSummary,
        scale: float,
        length: float,
        half: float,
    ) -> None:
        """The paraboloid's section and the actual extent and offset of the flat."""
        sag = half**2 / (4 * scope.mirror_focal_mm * scale)
        primary = QPainterPath()
        primary.moveTo(length - sag, -half)
        primary.quadTo(length + sag, 0, length - sag, half)
        primary.lineTo(length + 9, half)
        primary.lineTo(length + 9, -half)
        primary.closeSubpath()
        painter.setPen(QPen(INK, 1.4))
        painter.setBrush(GLASS)
        painter.drawPath(primary)
        painter.save()
        painter.setClipPath(primary)
        painter.setPen(QPen(QColor(palette.TOOL_HATCH), 0.75))
        for y in range(-int(half) - 12, int(half) + 12, 4):
            painter.drawLine(QPointF(length - 9, y + 10), QPointF(length + 10, y - 9))
        painter.restore()
        start = (scope.offset_mm - scope.minor_mm / 2) * scale
        end = (scope.offset_mm + scope.minor_mm / 2) * scale
        painter.setPen(QPen(INK, 1.2))
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(start, start),
                    QPointF(end, end),
                    QPointF(end - 3, end + 3),
                    QPointF(start - 3, start + 3),
                ]
            )
        )

    @staticmethod
    def _rays(
        painter: QPainter,
        scope: newtonian.TelescopeSummary,
        scale: float,
        length: float,
        half: float,
        focus: float,
    ) -> None:
        """Intersect the returning ray with x = y, then swap its axes at reflection."""
        optical_focus = scope.to_focus_mm * scale
        incoming = QColor(RAY)
        incoming.setAlpha(150)
        painter.setBrush(RAY)
        for fraction in (-0.96, -0.58, 0.58, 0.96):
            y = half * fraction
            if abs(y - scope.offset_mm * scale) < scope.minor_mm * scale / 2:
                continue
            primary_x = length - y * y / (4 * scope.mirror_focal_mm * scale)
            slope = y / (primary_x + optical_focus)
            hit = slope * optical_focus / (1 - slope)
            painter.setPen(QPen(incoming, 1))
            painter.drawLine(QPointF(-90, y), QPointF(primary_x, y))
            painter.setPen(QPen(RAY, 1.3))
            painter.drawPolyline(
                QPolygonF([QPointF(primary_x, y), QPointF(hit, hit), QPointF(0, -focus)])
            )
            if length > 145 and abs(fraction) > 0.9:
                x = length * 0.32
                height = (x + optical_focus) * slope
                painter.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(x, height),
                            QPointF(x + 6, height + 6 * slope - 2),
                            QPointF(x + 6, height + 6 * slope + 2),
                        ]
                    )
                )
            painter.drawPolygon(
                QPolygonF([QPointF(-74, y), QPointF(-80, y - 2), QPointF(-80, y + 2)])
            )

    @staticmethod
    def _labels(
        painter: QPainter,
        length: float,
        wall: float,
        focus: float,
        scope: newtonian.TelescopeSummary,
        scale: float,
    ) -> None:
        """Annotate the optical path without placing type across the rays."""
        separation = scope.mirror_focal_mm - scope.to_focus_mm
        field = scope.field_mm * scale
        painter.setPen(QPen(QColor(palette.ACCENT_DARK), 2.5))
        painter.drawLine(QPointF(-max(2, field / 2), -focus), QPointF(max(2, field / 2), -focus))
        painter.setPen(INK)
        centre = Qt.AlignmentFlag.AlignCenter
        focus_label = "Focus before correction" if scope.corrector else "Prime focus"
        painter.drawText(QRectF(-90, -focus - 24, 180, 18), centre, focus_label)
        if length > 190:
            painter.drawText(
                QRectF(length - 145, -wall - 31, 165, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"Primary Ø {scope.diameter_mm:g} mm",
            )
        if length < 110:
            painter.drawText(
                QRectF(-145, wall + 9, 290, 18), centre, f"Mirror separation {separation:g} mm"
            )
            return
        painter.drawText(QRectF(-49, wall + 9, 98, 18), centre, "Secondary")
        painter.drawText(QRectF(length - 46, wall + 9, 92, 18), centre, "Primary")
        if length > 215:
            y = wall + 18
            painter.setPen(QPen(QColor(palette.TOOL_AXIS), 0.9))
            for x, sign in ((51, 1), (length - 46, -1)):
                painter.drawLine(QPointF(x, y), QPointF(length / 2 - sign * 41, y))
                for step in (-2, 2):
                    painter.drawLine(QPointF(x, y), QPointF(x + sign * 5, y + step))
            painter.drawText(QRectF(length / 2 - 43, y - 9, 86, 18), centre, f"{separation:g} mm")
