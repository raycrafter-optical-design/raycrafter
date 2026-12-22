"""Schematic section of the objective, intervening layers and tissue phantom.

Dimensions come from the design. The brass housing and stippling are illustrative.
Depth is compressed to keep the emitter and its labels visible.
"""

from __future__ import annotations

import math
from random import Random

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.element_drawing import medium_colour
from raycrafter.core.materials import AIR
from raycrafter.core.phantom_layout import PhantomLayout
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom
from raycrafter.gui.style import serif_family

DEPTH_SCALE_UM = 200.0  # this depth uses half the available height


def _scatter_dots() -> list[tuple[float, float, float]]:
    """Generate fixed fractional positions so the flecks stay still during edits."""
    generator = Random(29)
    return [
        (generator.uniform(0.02, 0.98), generator.uniform(0.04, 0.96), generator.uniform(0.4, 1.1))
        for _ in range(245)
    ]


SCATTER_DOTS = _scatter_dots()
NOT_TO_SCALE = "not to scale"
OFF_TEXT = "Off: the fields are the source"


def length_text(value_um: float) -> str:
    """A length in um for a label: "97.9 µm", or "none" for an infinite one, as the form."""
    return "none" if math.isinf(value_um) else f"{value_um:.4g} µm"


def _emitter_size(emitter: Emitter) -> str:
    if emitter.shape == "pencil":
        return "Test source"
    if emitter.shape == "disc":
        size = f"Radius {emitter.radius_um:.4g} µm"
    else:
        size = f"{emitter.size_x_um:.4g} × {emitter.size_y_um:.4g} µm"
    return f"{size} · {emitter.thickness_um:.3g} µm thick"


class PhantomSketch(QWidget):
    """The drawing; ``show_phantom`` gives it what to draw and repaints it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(80, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.phantom: TissuePhantom | None = None
        self.emitter: Emitter | None = None
        self.layout_above: PhantomLayout | None = None
        self.in_use = False
        self.default_emitter = False
        self.emitter_colour = QColor()
        # Where the last painting put its labels, and its emitter and depth arrow: no dots on them
        self.label_boxes: list[QRectF] = []
        self.shape_boxes: list[QRectF] = []

    def show_phantom(
        self,
        phantom: TissuePhantom,
        emitter: Emitter,
        layout: PhantomLayout,
        in_use: bool,
        default_emitter: bool = False,
        ray_colour: str | None = None,
    ) -> None:
        """Draw this phantom and emitter under these layers; greyed out unless ``in_use``."""
        self.phantom, self.emitter, self.layout_above = phantom, emitter, layout
        self.in_use, self.default_emitter = in_use, default_emitter
        self.emitter_colour = QColor(ray_colour or palette.wavelength_colour(phantom.wavelength_nm))
        self.update()

    # ------------------------------------------------------------------ painting

    def paintEvent(self, _event: QPaintEvent | None) -> None:  # noqa: N802 (Qt's name)
        if self.phantom is None or self.emitter is None or self.layout_above is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(6, 4, -6, -4)
        self.label_boxes, self.shape_boxes = [], []
        font = QFont(serif_family())
        font.setPixelSize(12 if area.width() >= 190 and area.height() >= 260 else 11)
        painter.setFont(font)
        row = max(painter.fontMetrics().height(), min(18, int(area.height() / 17)))
        footer_top = area.bottom() - 3 * row
        layout = self.layout_above
        if not self.in_use:
            painter.setOpacity(0.35)

        # Reserve the emitter and labels first. The housing and gap give up space
        # when the panel is short or the design contains extra windows.
        layer_height = row + 2
        tissue_min = 2 * row + 20
        gap_min = row + 4 if layout.coverslip else 2 * row + 2
        room = footer_top - area.top() - tissue_min - gap_min - row - 6
        if layout.coverslip:
            room -= layer_height
        max_layers = max(1, int(room // layer_height))
        layers = [f"{layer.label} · {layer.thickness_mm:.3g} mm" for layer in layout.between]
        if len(layers) > max_layers:
            layers = [
                f"{len(layers)} intervening layers · {sum(layer.thickness_mm for layer in layout.between):.3g} mm"
            ]
        room -= len(layers) * layer_height
        housing = min(62, max(0, room), area.height() * 0.2) if layout.objective else 0
        if housing < 16:
            housing = 0
        top = self._objective(painter, area, row, housing)
        # The coverslip shares the space above the tissue with the gap.
        target = area.height() * 0.21 - (layer_height if layout.coverslip else 0)
        gap = gap_min + min(max(0, room - housing), max(0, target - gap_min))
        band = QRectF(area.left(), top, area.width(), gap)
        self._gap(painter, band, row)
        top = band.bottom()
        for layer, label in zip(layout.between, layers, strict=False):
            band = QRectF(area.left(), top, area.width(), layer_height)
            if len(layers) == len(layout.between):
                if layer.is_window:
                    self._glass(painter, band)
                elif layer.medium != AIR:
                    painter.fillRect(band, self._wash(medium_colour(layer.medium)))
            self._text(painter, band, label)
            top = band.bottom()
        if layout.coverslip:
            band = QRectF(area.left(), top, area.width(), layer_height)
            self._glass(painter, band)
            self._text(
                painter,
                band,
                f"Coverslip · {layout.coverslip_thickness_mm:.3g} mm  {layout.coverslip_material}".strip(),
            )
            top = band.bottom()
        tissue = QRectF(area.left(), top, area.width(), footer_top - top - 4)
        self._tissue(painter, tissue, row)
        self._properties(painter, QRectF(area.left(), footer_top, area.width(), 3 * row), row)
        if not self.in_use:
            painter.setOpacity(1)
            banner = QRectF(area.left(), tissue.center().y() - row / 2, area.width(), row)
            painter.fillRect(banner, QColor(palette.PAPER))
            self._text(painter, banner, OFF_TEXT)
        painter.end()

    @staticmethod
    def _wash(colour: str) -> QColor:
        wash = QColor(colour)
        wash.setAlpha(70)
        return wash

    def _text(
        self,
        painter: QPainter,
        box: QRectF,
        text: str,
        align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignHCenter,
        *,
        bold: bool = False,
        italic: bool = False,
        colour: str = palette.TOOL_INK,
    ) -> None:
        """Fit a single line and keep its ink clear of the stippling."""
        painter.save()
        font = painter.font()
        font.setBold(bold)
        font.setItalic(italic)
        painter.setFont(font)
        painter.setPen(QColor(colour))
        shown = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, max(0, int(box.width()))
        )
        flags = align | Qt.AlignmentFlag.AlignVCenter
        painter.drawText(box, flags, shown)
        self.label_boxes.append(painter.boundingRect(box, flags, shown).adjusted(-3, -1, 3, 1))
        painter.restore()

    def _objective(self, painter: QPainter, area: QRectF, row: int, height: float) -> float:
        """Draw a schematic section in local coordinates, independent of the lens prescription."""
        layout = self.layout_above
        assert layout is not None
        title = f"Objective · {layout.objective}" if layout.objective else "No objective"
        self._text(painter, QRectF(area.left(), area.top(), area.width(), row), title, bold=True)
        top = area.top() + row + 2
        if not height:
            return top
        painter.save()
        painter.translate(area.center().x(), top)
        painter.scale(min(1.0, area.width() / 130, height / 42), height / 60)
        outline = QPen(QColor(palette.TOOL_INK), 1.1)
        brass = QColor(palette.TOOL_BRASS)
        light = QColor(palette.TOOL_LIGHT)
        painter.setPen(outline)
        painter.setBrush(brass)
        painter.drawRect(QRectF(-58, 3, 116, 21))
        painter.setPen(QPen(QColor(palette.TOOL_AXIS), 0.65))
        for x in range(-56, 57, 3):
            painter.drawLine(x, 5, x, 23)

        # Clip the diagonal engraving to the collar and the front glass.
        collar = QPainterPath()
        collar.moveTo(-57, 26)
        collar.lineTo(57, 26)
        collar.lineTo(38, 46)
        collar.lineTo(-38, 46)
        collar.closeSubpath()
        glass = QPainterPath()
        glass.moveTo(-33, 50)
        glass.quadTo(0, 70, 33, 50)
        glass.closeSubpath()
        for path, fill in ((collar, brass), (glass, QColor(palette.TOOL_GLASS))):
            painter.fillPath(path, fill)
            painter.save()
            painter.setClipPath(path)
            painter.setPen(QPen(QColor(palette.TOOL_HATCH), 0.65))
            for x in range(-60, 81, 5):
                painter.drawLine(x, 26, x - 20, 61)
            painter.restore()
            painter.strokePath(path, outline)
        painter.setPen(outline)
        painter.setBrush(light)
        for y, half_width in ((0, 62), (21, 62), (44, 40)):
            painter.drawRect(QRectF(-half_width, y, 2 * half_width, 7))
        painter.setBrush(brass)
        for x in (-38, 32):
            painter.drawRect(QRectF(x, 44, 6, 8))
        painter.restore()
        return top + height

    def _dimension(self, painter: QPainter, x: float, top: float, bottom: float) -> None:
        """Dimension line with witness marks and inward-facing arrowheads."""
        painter.save()
        colour = QColor(palette.TOOL_AXIS)
        painter.setPen(QPen(colour, 0.85))
        painter.setBrush(colour)
        painter.drawLine(QPointF(x, top), QPointF(x, bottom))
        for y, step in ((top, 4), (bottom, -4)):
            painter.drawLine(QPointF(x - 5, y), QPointF(x + 5, y))
            painter.drawPolygon(
                QPolygonF([QPointF(x, y), QPointF(x - 1.6, y + step), QPointF(x + 1.6, y + step)])
            )
        self.shape_boxes.append(QRectF(x - 6, top, 12, bottom - top))
        painter.restore()

    def _gap(self, painter: QPainter, band: QRectF, row: int) -> None:
        """Keep the air or immersion label and the working distance either side of the axis."""
        layout = self.layout_above
        assert layout is not None
        if layout.above_medium != AIR:
            painter.fillRect(band, self._wash(medium_colour(layout.above_medium)))
        middle = band.center().x()
        y = band.center().y() - row / 2
        distance = f"{layout.gap_mm:.3g} mm"
        label_width = painter.fontMetrics().horizontalAdvance(distance) + 5
        dimensioned = bool(layout.objective) and band.width() >= label_width + 108
        medium = layout.above
        if dimensioned:
            painter.setPen(QPen(QColor(palette.TOOL_AXIS), 0.9, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(middle, band.top() + 2), QPointF(middle, band.bottom()))
            x = min(middle + 42, band.right() - label_width - 7)
            self._dimension(painter, x, band.top(), band.bottom())
            self._text(
                painter, QRectF(x + 7, y, label_width, row), distance, Qt.AlignmentFlag.AlignLeft
            )
        elif layout.objective:
            medium += f" · {distance}"
        width = band.width() / 2 if dimensioned else band.width()
        box = QRectF(band.left() + 4, y, width - 8, row)
        if not layout.coverslip:
            box.translate(0, -row / 2)
            self._text(
                painter,
                box.translated(0, row),
                "No coverslip",
                Qt.AlignmentFlag.AlignLeft,
                colour=palette.TOOL_AXIS,
            )
        self._text(painter, box, medium, Qt.AlignmentFlag.AlignLeft, italic=True)

    @staticmethod
    def _glass(painter: QPainter, band: QRectF) -> None:
        painter.setPen(QPen(QColor(palette.TOOL_AXIS), 0.9))
        painter.setBrush(QColor(palette.PHANTOM_GLASS))
        painter.drawRect(band)

    def _tissue(self, painter: QPainter, area: QRectF, row: int) -> None:
        """Place the emitter's top face at zero or at a compressed positive depth."""
        emitter = self.emitter
        assert emitter is not None
        painter.setPen(QPen(QColor(palette.PHANTOM_EDGE), 0.8))
        painter.setBrush(QColor(palette.PHANTOM_TISSUE))
        painter.drawRect(area)
        painter.setPen(QPen(QColor(palette.TOOL_INK), 1.2))
        painter.drawLine(area.topLeft(), area.topRight())
        if not self.in_use:
            self._stipple(painter, area)
            return
        pencil = emitter.shape == "pencil"
        thickness = 14 if pencil else 5 + 5 * emitter.thickness_um / (emitter.thickness_um + 20)
        available = max(0, area.height() - thickness - 2 * row - 4)
        depth = available * emitter.depth_um / (emitter.depth_um + DEPTH_SCALE_UM)
        top = area.top() + depth
        middle = area.center().x()
        width = min(46, area.width() * 0.32)
        source = QRectF(middle - width / 2, top, width, thickness)
        painter.setBrush(self.emitter_colour)
        if pencil:
            painter.setPen(QPen(self.emitter_colour, 1.6))
            painter.drawLine(QPointF(middle, top), QPointF(middle, source.bottom()))
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(middle + 2, top + 9),
                        QPointF(middle, top + 14),
                        QPointF(middle - 2, top + 9),
                    ]
                )
            )
        else:
            painter.setPen(QPen(QColor(palette.TOOL_INK), 1.0))
            radius = 1.8 if emitter.shape == "disc" else 0
            painter.drawRoundedRect(source, radius, radius)
            painter.setPen(QPen(QColor(palette.TOOL_LIGHT), 1.1))
            painter.drawLine(
                QPointF(source.left() + 2, top + 2), QPointF(source.right() - 2, top + 2)
            )
        self.shape_boxes.append(source.adjusted(-3, -2, 3, 2))

        name = "pencil beam" if pencil else emitter.shape
        title = f"Surface {name}"
        if emitter.depth_um:
            distance = f"{emitter.depth_um:.4g} µm"
            x = source.left() - 18
            if (
                depth >= row + 3
                and painter.fontMetrics().horizontalAdvance(distance) + 10 < x - area.left()
            ):
                self._dimension(painter, x, area.top(), top)
                box = QRectF(area.left(), area.top() + (depth - row) / 2, x - area.left() - 7, row)
                self._text(painter, box, distance, Qt.AlignmentFlag.AlignRight)
                title = f"Buried {name}"
            else:
                title = f"{name.capitalize()} at {distance}"
        if self.default_emitter:
            title += " (default)"
        label = QRectF(area.left() + 2, source.bottom() + 2, area.width() - 4, row)
        self._text(painter, label, title, bold=True)
        self._text(painter, label.translated(0, row), _emitter_size(emitter))
        self._stipple(painter, area)

    def _stipple(self, painter: QPainter, area: QRectF) -> None:
        """A stable pattern of flecks, clear of labels, dimensions and the emitter."""
        assert self.phantom is not None
        if math.isinf(self.phantom.scattering_length_um):
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.PHANTOM_DOT))
        reserved = self.label_boxes + self.shape_boxes
        for across, down, radius in SCATTER_DOTS:
            point = QPointF(area.left() + across * area.width(), area.top() + down * area.height())
            if not any(box.contains(point) for box in reserved):
                painter.drawEllipse(point, radius, radius)

    def _properties(self, painter: QPainter, area: QRectF, row: int) -> None:
        """Put the tissue parameters on the paper, outside the stippling."""
        phantom = self.phantom
        assert phantom is not None
        lines = [
            (phantom.name, NOT_TO_SCALE),
            (
                f"Scattering  {length_text(phantom.scattering_length_um)}",
                f"g  {phantom.anisotropy_g:.4g}",
            ),
            (
                f"Absorption  {length_text(phantom.absorption_length_um)}",
                f"n  {phantom.refractive_index:.4g}",
            ),
        ]
        for index, (left, right) in enumerate(lines):
            width = min(area.width() / 2, painter.fontMetrics().horizontalAdvance(right) + 6)
            y = area.top() + index * row
            self._text(
                painter,
                QRectF(area.left(), y, area.width() - width - 2, row),
                left,
                Qt.AlignmentFlag.AlignLeft,
                bold=index == 0,
            )
            self._text(
                painter,
                QRectF(area.right() - width, y, width, row),
                right,
                Qt.AlignmentFlag.AlignRight,
                italic=index == 0,
            )
