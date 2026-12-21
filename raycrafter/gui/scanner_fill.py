"""How a beam fills the scanner: a box for the fill and a picture of it (scanner page).

The fill is the beam's width over the face's width across the tilt, in per cent: 100 % is a beam
as wide as the face. A Gaussian beam's width is its 1/e^2 diameter, so at 100 % its edge is 14 %
(13.5) as bright as its centre, and the bar says how bright it is there. The picture shows the face as
the beam sees it at rest, with the beam on it: light that falls beyond the face is lost, and is
drawn faintly. The numbers are those of ``raycrafter.core.scanners.beam_fill``.

The group keeps its room while nothing is shown, so that nothing else on the bar moves.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QRadialGradient
from PyQt6.QtWidgets import QLabel, QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.scanners import BeamFill
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, group, number_box, page_row

FILL_BOX_WIDTH_PX = 54  # holds "120 %" (the bar's mirror and scanner pages have little room)
FILL_LIMITS_PERCENT = (5.0, 400.0)
PICTURE_SIZE_PX = 30
PICTURE_MARGIN_PX = 3
EDGE_LABEL_WIDTH_PX = 62  # holds "edge 14 %" in the bar's serif
SPILL_ALPHA = 0.28  # how strongly the light beyond the face is drawn
GRADIENT_STEPS = 8


def edge_text(fill: BeamFill | None) -> str:
    """ "edge 14 %": how bright a Gaussian beam is at the face's edge; empty for any other."""
    if fill is None or not fill.gaussian:
        return ""
    return f"edge {100.0 * fill.edge_brightness:.0f} %"


class FillPicture(QWidget):
    """The face as the beam sees it, with the beam on it, drawn small."""

    def __init__(self) -> None:
        super().__init__()
        self.fill: BeamFill | None = None
        self.setFixedSize(PICTURE_SIZE_PX, PICTURE_SIZE_PX)

    def show_fill(self, fill: BeamFill | None) -> None:
        """Draw this fill (None: nothing)."""
        self.fill = fill
        self.update()

    def paintEvent(self, _event) -> None:
        """Draw the beam (faint where the face loses it, strong on the face) and the face."""
        fill = self.fill
        if fill is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        centre = QPointF(self.width() / 2.0, self.height() / 2.0)
        beam_mm = fill.fraction * fill.across_mm
        # The scale puts the larger of the face and the beam's 1/e^2 circle just inside the picture.
        largest_mm = max(fill.across_mm, fill.along_mm, beam_mm)
        pixels_per_mm = (self.width() / 2.0 - PICTURE_MARGIN_PX) / (largest_mm / 2.0)
        face = QRectF(0.0, 0.0, fill.across_mm * pixels_per_mm, fill.along_mm * pixels_per_mm)
        face.moveCenter(centre)
        face_path = QPainterPath()
        if fill.rectangular:
            face_path.addRect(face)
        else:
            face_path.addEllipse(face)
        beam_radius = beam_mm * pixels_per_mm / 2.0
        self._draw_beam(painter, centre, beam_radius, fill.gaussian, face_path)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(palette.TEXT), 1.2))
        painter.drawPath(face_path)
        if fill.gaussian:  # the 1/e^2 circle: the width the box gives
            pen = QPen(QColor(palette.TEXT_SECONDARY), 0.8, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawEllipse(centre, beam_radius, beam_radius)

    @staticmethod
    def _draw_beam(
        painter: QPainter, centre: QPointF, radius: float, gaussian: bool, face: QPainterPath
    ) -> None:
        """The beam in the ray colour: faint everywhere, strong where the face is."""
        ray = QColor(palette.RAY)
        # A Gaussian beam is drawn out to 1.5 of its 1/e^2 radii (as the scanner's rays go).
        reach = radius * (1.5 if gaussian else 1.0)
        if gaussian:
            gradient = QRadialGradient(centre, reach)
            for step in range(GRADIENT_STEPS + 1):
                position = step / GRADIENT_STEPS
                brightness = math.exp(-2.0 * (position * 1.5) ** 2)
                colour = QColor(ray)
                colour.setAlphaF(brightness)
                gradient.setColorAt(position, colour)
            brush = QBrush(gradient)
        else:
            brush = QBrush(ray)
        beam = QPainterPath()
        beam.addEllipse(centre, reach, reach)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.save()
        painter.setOpacity(SPILL_ALPHA)  # all of it, faintly: what falls off the face
        painter.setBrush(brush)
        painter.drawPath(beam)
        painter.restore()
        painter.setClipPath(face)  # then on the face, as strong as it is
        painter.setBrush(brush)
        painter.drawPath(beam)
        painter.setClipping(False)


class ScannerFillControls(QWidget):
    """ "Fill [ 100 % ]", the picture of it and, for a Gaussian beam, its edge brightness.

    Signals
    -------
    fill_changed(float)
        The user typed another fill (a fraction: 1 is a beam as wide as the face).
    """

    fill_changed = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.fill_box = number_box(FILL_BOX_WIDTH_PX, FILL_LIMITS_PERCENT, 0, " %")
        self.fill_box.setToolTip("Beam width over scanner width")
        self.fill_box.valueChanged.connect(
            lambda percent: self.fill_changed.emit(float(percent) / 100.0)
        )
        self.picture = FillPicture()
        self.edge_label = QLabel()
        self.edge_label.setFixedSize(EDGE_LABEL_WIDTH_PX, BOX_HEIGHT_PX)
        self.edge_label.setToolTip("Brightness at the scanner's edge")
        self.edge_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        layout.addWidget(group("Fill", self.fill_box, self.picture, self.edge_label))
        # Its size is fixed, and kept while nothing is shown: nothing else on the bar moves.
        self.setFixedSize(self.layout().sizeHint())
        policy = self.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.setSizePolicy(policy)
        self.show_fill(None)

    def show_fill(self, fill: BeamFill | None) -> None:
        """Show how the beam fills the scanner (None: it does not, and the group is hidden),
        without emitting signals."""
        self.setVisible(fill is not None)
        if fill is None:
            return
        self.fill_box.blockSignals(True)
        self.fill_box.setValue(100.0 * fill.fraction)
        self.fill_box.blockSignals(False)
        self.edge_label.setText(edge_text(fill))
        self.picture.show_fill(fill)
