"""A small drawing of the tissue phantom under the objective, beside its settings.

``PhantomSketch`` draws, from the top down: the objective's front, the gap in front of it and
what fills it, the coverslip if there is one (else a dashed line where the tissue meets the
gap), the tissue slab and the emitter at its depth, each labelled with its values. It is not
to scale (a 0.17 mm coverslip under a 2 mm gap over a 10 mm slab would leave nothing to
see), and says so. The layers come from ``raycrafter.core.phantom_layout``.

Text and lines take the widget's own palette (its WindowText), and the layers are
translucent washes, so the drawing reads on a light or a dark background. Every label is
elided to the room it has, so nothing is clipped or overlaps in a narrow panel.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.materials import AIR
from raycrafter.core.phantom_layout import PhantomLayout
from raycrafter.core.plot_geometry import medium_colour
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom

MARGIN_PX = 6
LABEL_PAD_PX = 5  # between a layer's edge and its label
OBJECTIVE_SHARE = 0.12  # of the height, at least OBJECTIVE_MIN_PX
OBJECTIVE_MIN_PX = 24
GAP_SHARE = 0.16  # the gap in front of the objective, at least two lines of text
COVERSLIP_PX = 16
EMITTER_WIDTH_SHARE = 0.4  # of the width: the same for every size (not to scale)
DEPTH_SCALE_UM = 200.0  # an emitter this deep is drawn halfway down its room
WASH_ALPHA = 70  # of a layer's fill (0 to 255)
FONT_SCALE = 0.85  # of the widget's font, for the labels
# Where the dots that suggest scattering sit in the tissue, as shares of its width and height:
# fixed, so the drawing does not shimmer as values change.
SCATTER_DOTS = [
    (0.07, 0.12), (0.18, 0.55), (0.27, 0.28), (0.36, 0.83), (0.44, 0.08), (0.52, 0.62),
    (0.61, 0.35), (0.69, 0.9), (0.77, 0.18), (0.85, 0.7), (0.93, 0.42), (0.12, 0.92),
    (0.31, 0.05), (0.58, 0.95), (0.88, 0.05), (0.04, 0.38), (0.96, 0.85), (0.47, 0.4),
]  # fmt: skip
NOT_TO_SCALE = "not to scale"
OFF_TEXT = "Off: the fields are the source"


def length_text(value_um: float) -> str:
    """A length in um for a label: "97.9 µm", or "none" for an infinite one, as the form."""
    return "none" if math.isinf(value_um) else f"{value_um:.4g} µm"


def emitter_lines(emitter: Emitter) -> list[str]:
    """The emitter's shape and size in a few words, e.g. ["disc r 50 µm", "1 µm thick"]."""
    if emitter.shape == "disc":
        return [f"disc r {emitter.radius_um:.4g} µm", f"{emitter.thickness_um:.3g} µm thick"]
    if emitter.shape == "box":
        return [
            f"box {emitter.size_x_um:.4g} × {emitter.size_y_um:.4g} µm",
            f"{emitter.thickness_um:.3g} µm thick",
        ]
    return ["pencil beam (test)"]


class PhantomSketch(QWidget):
    """The drawing; ``show_phantom`` gives it what to draw and repaints it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(120, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.phantom: TissuePhantom | None = None
        self.emitter: Emitter | None = None
        self.layout_above: PhantomLayout | None = None
        self.in_use = False
        self.default_emitter = False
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
    ) -> None:
        """Draw this phantom and emitter under these layers; greyed out unless ``in_use``."""
        self.phantom, self.emitter, self.layout_above = phantom, emitter, layout
        self.in_use, self.default_emitter = in_use, default_emitter
        self.update()

    # ------------------------------------------------------------------ painting

    def paintEvent(self, _event: QPaintEvent | None) -> None:  # noqa: N802 (Qt's name)
        if self.phantom is None or self.emitter is None or self.layout_above is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPointSizeF(max(self.font().pointSizeF() * FONT_SCALE, 8.0))
        painter.setFont(font)
        line_px = painter.fontMetrics().height()
        ink = self.palette().color(self.foregroundRole())

        self.label_boxes, self.shape_boxes = [], []
        area = QRectF(self.rect()).adjusted(MARGIN_PX, MARGIN_PX, -MARGIN_PX, -MARGIN_PX)
        caption_top = area.bottom() - line_px
        if not self.in_use:
            painter.setOpacity(0.35)
        top = self._draw_objective(painter, area, ink, line_px)
        top = self._draw_gap(painter, area, top, ink, line_px)
        top = self._draw_between(painter, area, top, ink, line_px)
        top = self._draw_coverslip(painter, area, top, ink, line_px)
        tissue = QRectF(area.left(), top, area.width(), caption_top - 2 - top)
        self._draw_tissue(painter, tissue, ink, line_px)
        painter.setOpacity(1.0)

        caption_font = QFont(font)
        caption_font.setItalic(True)
        painter.setFont(caption_font)
        painter.setPen(self._muted(ink))
        caption = QRectF(area.left(), caption_top, area.width(), line_px)
        painter.drawText(caption, Qt.AlignmentFlag.AlignRight, NOT_TO_SCALE)
        if not self.in_use:  # across the middle of the greyed slab
            painter.setFont(font)
            painter.setPen(ink)
            middle = QRectF(tissue.left(), tissue.center().y() - line_px, tissue.width(), line_px)
            self._text(painter, middle, OFF_TEXT, Qt.AlignmentFlag.AlignHCenter)
        painter.end()

    @staticmethod
    def _muted(ink: QColor) -> QColor:
        muted = QColor(ink)
        muted.setAlpha(170)
        return muted

    @staticmethod
    def _wash(colour: str, alpha: int = WASH_ALPHA) -> QColor:
        wash = QColor(colour)
        wash.setAlpha(alpha)
        return wash

    def _text(self, painter: QPainter, box: QRectF, text: str, flags: Qt.AlignmentFlag) -> None:
        """Draw one line of text in ``box``, elided to its width; remember where it went, so
        that the dots in the tissue keep clear of it."""
        shown = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, max(int(box.width()), 0)
        )
        flags = flags | Qt.AlignmentFlag.AlignVCenter
        painter.drawText(box, flags, shown)
        self.label_boxes.append(painter.boundingRect(box, flags, shown).adjusted(-3, -1, 3, 1))

    def _draw_objective(self, painter: QPainter, area: QRectF, ink: QColor, line_px: int) -> float:
        """The objective's front, a trapezoid narrowing to its tip; returns its bottom."""
        layout = self.layout_above
        assert layout is not None
        height = max(OBJECTIVE_MIN_PX, OBJECTIVE_SHARE * area.height(), line_px + 6)
        middle = area.center().x()
        top_half, tip_half = 0.46 * area.width(), 0.3 * area.width()
        bottom = area.top() + height
        outline = QPolygonF(
            [
                QPointF(middle - top_half, area.top()),
                QPointF(middle + top_half, area.top()),
                QPointF(middle + tip_half, bottom),
                QPointF(middle - tip_half, bottom),
            ]
        )
        painter.setPen(QPen(ink, 1.0))
        painter.setBrush(self._wash(palette.LENS, 110))
        painter.drawPolygon(outline)
        painter.setPen(ink)
        lines = ["objective", layout.objective] if layout.objective else ["no objective"]
        if height < 2 * line_px + 2:
            lines = [" ".join(lines)]
        first_top = area.top() + (height - len(lines) * line_px) / 2
        for row, text in enumerate(lines):
            width = 2 * (top_half - (top_half - tip_half) * (row + 1) / len(lines)) - 6
            label = QRectF(middle - width / 2, first_top + row * line_px, width, line_px)
            self._text(painter, label, text, Qt.AlignmentFlag.AlignHCenter)
        return bottom

    def _draw_gap(
        self, painter: QPainter, area: QRectF, top: float, ink: QColor, line_px: int
    ) -> float:
        """The gap in front of the objective and what fills it; returns its bottom."""
        layout = self.layout_above
        assert layout is not None
        height = max(GAP_SHARE * area.height(), 2 * line_px + 6)
        band = QRectF(area.left(), top, area.width(), height)
        if layout.above_medium != AIR:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._wash(medium_colour(layout.above_medium)))
            painter.drawRect(band)
        painter.setPen(ink)
        text_box = band.adjusted(LABEL_PAD_PX, 3, -LABEL_PAD_PX, -3)
        first = QRectF(text_box.left(), text_box.top(), text_box.width(), line_px)
        second = QRectF(text_box.left(), text_box.top() + line_px, text_box.width(), line_px)
        gap = f", {layout.gap_mm:.3g} mm" if layout.objective else ""
        self._text(painter, first, f"{layout.above}{gap}", Qt.AlignmentFlag.AlignLeft)
        if not layout.coverslip:
            painter.setPen(self._muted(ink))
            self._text(painter, second, "no coverslip", Qt.AlignmentFlag.AlignLeft)
        return band.bottom()

    def _draw_between(
        self, painter: QPainter, area: QRectF, top: float, ink: QColor, line_px: int
    ) -> float:
        """Any other windows and gaps below the gap in front of the objective (a filter, say),
        one slim band each; returns the bottom of the last."""
        layout = self.layout_above
        assert layout is not None
        for layer in layout.between:
            band = QRectF(area.left(), top, area.width(), line_px + 2)
            if layer.is_window:
                painter.setPen(QPen(ink, 1.0))
                painter.setBrush(self._wash(palette.COVERSLIP, 90))
                painter.drawRect(band)
            elif layer.medium != AIR:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(self._wash(medium_colour(layer.medium)))
                painter.drawRect(band)
            painter.setPen(ink)
            text = f"{layer.label}, {layer.thickness_mm:.3g} mm"
            self._text(
                painter,
                band.adjusted(LABEL_PAD_PX, 0, -LABEL_PAD_PX, 0),
                text,
                Qt.AlignmentFlag.AlignLeft,
            )
            top = band.bottom()
        return top

    def _draw_coverslip(
        self, painter: QPainter, area: QRectF, top: float, ink: QColor, line_px: int
    ) -> float:
        """The coverslip, or a dashed line where the tissue meets the gap; returns the top of
        the tissue."""
        layout = self.layout_above
        assert layout is not None
        if not layout.coverslip:
            painter.setPen(QPen(ink, 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(area.left(), top), QPointF(area.right(), top))
            return top
        height = max(COVERSLIP_PX, line_px + 2)
        band = QRectF(area.left(), top, area.width(), height)
        painter.setPen(QPen(ink, 1.0))
        painter.setBrush(self._wash(palette.COVERSLIP, 90))
        painter.drawRect(band)
        painter.setPen(ink)
        glass = f" {layout.coverslip_material}" if layout.coverslip_material else ""
        text = f"coverslip, {layout.coverslip_thickness_mm:.3g} mm{glass}"
        self._text(
            painter,
            band.adjusted(LABEL_PAD_PX, 0, -LABEL_PAD_PX, 0),
            text,
            Qt.AlignmentFlag.AlignLeft,
        )
        return band.bottom()

    def _draw_tissue(self, painter: QPainter, tissue: QRectF, ink: QColor, line_px: int) -> None:
        """The tissue slab with its values, and the emitter at its depth."""
        phantom, emitter = self.phantom, self.emitter
        assert phantom is not None and emitter is not None
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._wash(palette.TISSUE))
        painter.drawRect(tissue)
        # The phantom's values at the bottom of the slab, the emitter in the room above them.
        lines = [
            phantom.name,
            f"l_s {length_text(phantom.scattering_length_um)}   g {phantom.anisotropy_g:.4g}",
            f"n {phantom.refractive_index:.4g}   l_a {length_text(phantom.absorption_length_um)}",
        ]
        block_top = tissue.bottom() - len(lines) * line_px - 3
        painter.setPen(ink)
        for row, text in enumerate(lines):
            box = QRectF(
                tissue.left() + LABEL_PAD_PX,
                block_top + row * line_px,
                tissue.width() - 2 * LABEL_PAD_PX,
                line_px,
            )
            self._text(painter, box, text, Qt.AlignmentFlag.AlignLeft)

        thickness_px = 3.0 + 6.0 * emitter.thickness_um / (emitter.thickness_um + 20.0)
        labels = emitter_lines(emitter)
        if self.default_emitter:
            labels[-1] += " (default)"
        room_top = tissue.top() + 4
        room_bottom = block_top - len(labels) * line_px - thickness_px - 2
        share = emitter.depth_um / (emitter.depth_um + DEPTH_SCALE_UM)
        emitter_top = room_top + share * max(room_bottom - room_top, 0.0)
        half_width = EMITTER_WIDTH_SHARE * tissue.width() / 2
        middle = tissue.center().x()
        painter.setBrush(self._wash(palette.EMITTER, 200))
        painter.setPen(QPen(QColor(palette.EMITTER), 1.0))
        if emitter.shape == "pencil":
            painter.drawLine(QPointF(middle, emitter_top), QPointF(middle, emitter_top + 14))
        elif emitter.shape == "disc":
            painter.drawEllipse(
                QRectF(middle - half_width, emitter_top, 2 * half_width, thickness_px)
            )
        else:
            painter.drawRect(QRectF(middle - half_width, emitter_top, 2 * half_width, thickness_px))

        self.shape_boxes.append(
            QRectF(middle - half_width, emitter_top, 2 * half_width, thickness_px).adjusted(
                -3, -3, 3, 3
            )
        )

        # The depth: an arrow from the tissue top down to the emitter's top, at the left, with
        # its length beside it; too short for that, the depth joins the emitter's labels.
        depth = f"{emitter.depth_um:.4g} µm deep"
        arrow_x = tissue.left() + 10
        painter.setPen(QPen(ink, 1.0))
        if emitter_top - tissue.top() >= line_px + 4:
            painter.drawLine(QPointF(arrow_x, tissue.top()), QPointF(arrow_x, emitter_top))
            self.shape_boxes.append(
                QRectF(arrow_x - 4, tissue.top(), 8, emitter_top - tissue.top())
            )
            for tip, step in ((tissue.top(), 3.0), (emitter_top, -3.0)):
                painter.drawLine(QPointF(arrow_x, tip), QPointF(arrow_x - 2.5, tip + step))
                painter.drawLine(QPointF(arrow_x, tip), QPointF(arrow_x + 2.5, tip + step))
            depth_box = QRectF(
                arrow_x + 5,
                (tissue.top() + emitter_top - line_px) / 2,
                tissue.right() - arrow_x - 5 - LABEL_PAD_PX,
                line_px,
            )
            self._text(painter, depth_box, depth, Qt.AlignmentFlag.AlignLeft)
        else:
            labels[0] += ", " + depth if emitter.depth_um else ", at the top"
        for row, text in enumerate(labels):
            box = QRectF(
                tissue.left() + LABEL_PAD_PX,
                emitter_top + thickness_px + 1 + row * line_px,
                tissue.width() - 2 * LABEL_PAD_PX,
                line_px,
            )
            self._text(painter, box, text, Qt.AlignmentFlag.AlignHCenter)

        # Dots that suggest scattering, drawn last, clear of every label;
        # none in a clear phantom.
        dot = self._muted(ink)
        dot.setAlpha(90)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot)
        if math.isinf(phantom.scattering_length_um):
            return
        for across, down in SCATTER_DOTS:
            centre = QPointF(
                tissue.left() + across * tissue.width(), tissue.top() + down * tissue.height()
            )
            if not any(box.contains(centre) for box in self.label_boxes + self.shape_boxes):
                painter.drawEllipse(centre, 1.3, 1.3)
