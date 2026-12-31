"""How a beam fills the scanner: a box for the fill and a picture of it (on the
scanner page, and on the mirror page for a plain mirror that scans, #633).

The fill is the beam's width over the face's width across the tilt, in per cent: 100 % is a beam
as wide as the face. A Gaussian beam's width is its 1/e^2 diameter, so at 100 % some of it still
falls beyond the face: the bar says how much of the beam's power falls on it ("power 93 %").
Two pictures follow
the box: the face as the beam sees it at rest, with the beam on it, and beside it the beam's
profile across the face. Light that falls beyond the face is lost, and is drawn faintly in both.
The numbers are those of ``raycrafter.core.scanners.beam_fill``.

The mirror page has less room: there the width in mm and the power are in the pictures' tooltip (``is_compact``), and
beside a rectangular mirror's two sizes the face's picture stands alone.

On the scanner page the group keeps its room while nothing is shown, so that nothing else on the bar
moves. On the mirror page it is last, so nothing moves either way: there it takes no room while hidden, and
is hidden in a window too narrow for it (``set_has_room``, called by ``ContextBar.fit_to_width``).
"""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.scanner_face import SeenOutline
from raycrafter.core.scanners import BeamFill
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, group, number_box, page_row

FILL_BOX_WIDTH_PX = 54  # holds "120 %" (the bar's mirror and scanner pages have little room)
FILL_LIMITS_PERCENT = (5.0, 400.0)
PICTURE_SIZE_PX = 28
PROFILE_WIDTH_PX = 44  # the profile beside it, wider (Rob 261221)
PROFILE_FACE_SHARE = 0.5  # of its width the face's bar takes: room for the tails each side
PICTURES_GAP_PX = 2  # the two pictures read as one
PICTURE_MARGIN_PX = 3
POWER_LABEL_WIDTH_PX = 80  # holds "power 100 %" in the bar's serif
WIDTH_LABEL_WIDTH_PX = 56  # holds "12.5 mm"
SPILL_ALPHA = 0.28  # how strongly the light beyond the face is drawn
PROFILE_REACH = 1.5  # a Gaussian's profile is drawn out to 1.5 of its 1/e^2 widths, at most
PROFILE_STEPS = 48  # points along the profile's curve
PROFILE_BASE_PX = 6  # the face's bar, above the picture's foot
PROFILE_TICK_PX = 2.5  # half the height of the ticks at the face's edges


def power_text(fill: BeamFill | None) -> str:
    """ "power 93 %": the share of the beam's power that falls on the face (Rob 261221: more
    use than the brightness at its edge). Rounded down, so that "100 %" means all of it."""
    if fill is None:
        return ""
    return f"power {fill.power_percent} %"


def width_text(fill: BeamFill) -> str:
    """ "4.0 mm": the beam's width, which the lens searches ask for (#635)."""
    return f"{fill.beam_mm:.1f} mm"


class FillPicture(QWidget):
    """The face as the beam sees it, with the beam on it, drawn small: the beam's brightness
    worked out at each pixel (a Gaussian's smooth fall from its centre, or a uniform disc),
    faint where it falls beyond the face. The picture is what the beam sees as it comes, with
    the side the mirror turns it to at the top."""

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
        # The face fills the picture whatever the fill, so that a wider beam is seen to spread
        # past it, flatter over the face (Rob 261221); the beam beyond the picture is not drawn.
        largest_mm = max(fill.across_mm, fill.along_mm)
        pixels_per_mm = (self.width() / 2.0 - PICTURE_MARGIN_PX) / (largest_mm / 2.0)
        face = QRectF(0.0, 0.0, fill.across_mm * pixels_per_mm, fill.along_mm * pixels_per_mm)
        face.moveCenter(centre)
        # A face with corners need not be centred on the beam.
        corners_px = [
            (across * pixels_per_mm, -along * pixels_per_mm) for across, along in fill.corners_mm
        ]
        painter.drawImage(
            QRectF(self.rect()),
            self._beam_image(fill, beam_mm * pixels_per_mm / 2.0, face, corners_px),
        )
        face_path = QPainterPath()
        if corners_px:
            face_path.addPolygon(QPolygonF([centre + QPointF(x, y) for x, y in corners_px]))
            face_path.closeSubpath()
        else:
            face_path.addEllipse(face)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(palette.TEXT), 1.2))
        painter.drawPath(face_path)

    def _beam_image(
        self,
        fill: BeamFill,
        radius_px: float,
        face: QRectF,
        corners_px: list[tuple[float, float]],
    ) -> QImage:
        """The beam in the ray colour, its opacity the beam's brightness at each pixel (at the
        screen's own resolution), times ``SPILL_ALPHA`` beyond the face: the polygon with
        ``corners_px`` (from the picture's middle), or with none the ellipse in ``face``."""
        ratio = self.devicePixelRatioF()
        size = round(self.width() * ratio)
        # Pixel centres, in the widget's own (logical) pixels.
        y_px, x_px = (np.mgrid[0:size, 0:size] + 0.5) / ratio
        centre = self.width() / 2.0
        radius_squared = (x_px - centre) ** 2 + (y_px - centre) ** 2
        if fill.gaussian:  # the 1/e^2 radius is the fill's width
            brightness = np.exp(-2.0 * radius_squared / max(radius_px, 1e-9) ** 2)
        else:  # a uniform disc, its edge softened over a pixel
            brightness = np.clip(radius_px - np.sqrt(radius_squared) + 0.5, 0.0, 1.0)
        if corners_px:
            outline = SeenOutline.from_corners(np.array(corners_px))
            on_face = outline.contains((x_px - centre).ravel(), (y_px - centre).ravel())
            on_face = on_face.reshape(x_px.shape)
        else:
            across = (x_px - face.center().x()) / (face.width() / 2.0)
            along = (y_px - face.center().y()) / (face.height() / 2.0)
            on_face = across**2 + along**2 <= 1.0
        return ray_image(brightness * np.where(on_face, 1.0, SPILL_ALPHA))


class ProfilePicture(QWidget):
    """The beam's brightness across the face, beside ``FillPicture``: its profile (a bell for a
    Gaussian beam, a step for a uniform one) standing on a bar as wide as the face, the part
    that falls beyond the face's edges drawn faintly. It shows how much of the beam is lost."""

    def __init__(self) -> None:
        super().__init__()
        self.fill: BeamFill | None = None
        self.setFixedSize(PROFILE_WIDTH_PX, PICTURE_SIZE_PX)

    def show_fill(self, fill: BeamFill | None) -> None:
        """Draw this fill (None: nothing)."""
        self.fill = fill
        self.update()

    def paintEvent(self, _event) -> None:
        """Draw the profile, faint everywhere and strong over the face, then the face's bar."""
        fill = self.fill
        if fill is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        beam_mm = fill.fraction * fill.across_mm
        # A Gaussian beam is drawn out to 1.5 of its 1/e^2 radii (as the scanner's rays go).
        reach_mm = beam_mm * (PROFILE_REACH if fill.gaussian else 1.0)
        # A fixed scale: the face is always the same bar, the beam narrower or wider over it.
        pixels_per_mm = PROFILE_FACE_SHARE * self.width() / fill.across_mm
        middle = self.width() / 2.0
        base = self.height() - PROFILE_BASE_PX
        height = base - PICTURE_MARGIN_PX
        radius_px = beam_mm * pixels_per_mm / 2.0
        # Where the face ends either side of the beam's middle.
        face_left, face_right = (middle + edge * pixels_per_mm for edge in fill.edges_across_mm)

        def brightness(x: float) -> float:
            if fill.gaussian:
                return math.exp(-2.0 * ((x - middle) / radius_px) ** 2)
            return 1.0 if abs(x - middle) <= radius_px else 0.0

        def profile(left: float, right: float) -> QPainterPath:
            path = QPainterPath(QPointF(left, base))
            for step in range(PROFILE_STEPS + 1):
                x = left + (right - left) * step / PROFILE_STEPS
                path.lineTo(x, base - height * brightness(x))
            path.lineTo(right, base)
            path.closeSubpath()
            return path

        reach_px = min(reach_mm * pixels_per_mm / 2.0, middle)  # no further than the picture
        ray = QColor(palette.RAY)
        painter.setPen(Qt.PenStyle.NoPen)
        faint = QColor(ray)
        faint.setAlphaF(SPILL_ALPHA)
        painter.setBrush(faint)
        painter.drawPath(profile(middle - reach_px, middle + reach_px))
        painter.setBrush(ray)
        painter.drawPath(
            profile(max(face_left, middle - reach_px), min(face_right, middle + reach_px))
        )
        painter.setPen(QPen(QColor(palette.TEXT), 1.2))
        painter.drawLine(QPointF(face_left, base), QPointF(face_right, base))
        for edge in (face_left, face_right):  # the face's edges
            painter.drawLine(
                QPointF(edge, base - PROFILE_TICK_PX), QPointF(edge, base + PROFILE_TICK_PX)
            )


def ray_image(opacity: np.ndarray) -> QImage:
    """A square image in the ray colour with this opacity (0 to 1) at each pixel."""
    size = opacity.shape[0]
    ray = QColor(palette.RAY)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = ray.red(), ray.green(), ray.blue()
    rgba[..., 3] = np.clip(255.0 * opacity, 0.0, 255.0).astype(np.uint8)
    # copy(): the image must own its pixels, not borrow the array's.
    return QImage(rgba.data, size, size, 4 * size, QImage.Format.Format_RGBA8888).copy()


class ScannerFillControls(QWidget):
    """ "Fill [ 100 % ]", the pictures of it and the share of the beam's power on the face.

    Signals
    -------
    fill_changed(float)
        The user typed another fill (a fraction: 1 is a beam as wide as the face).
    """

    fill_changed = pyqtSignal(float)

    def __init__(self, is_compact: bool = False) -> None:
        super().__init__()
        self.is_compact = is_compact
        layout = page_row(self)
        self.fill_box = number_box(FILL_BOX_WIDTH_PX, FILL_LIMITS_PERCENT, 0, " %")
        self.fill_box.setToolTip("Beam width over scanner width")
        self.fill_box.valueChanged.connect(
            lambda percent: self.fill_changed.emit(float(percent) / 100.0)
        )
        self.picture = FillPicture()
        self.profile = ProfilePicture()
        pictures = QWidget()  # side by side, close together
        pictures_row = QHBoxLayout(pictures)
        pictures_row.setContentsMargins(0, 0, 0, 0)
        pictures_row.setSpacing(PICTURES_GAP_PX)
        pictures_row.addWidget(self.picture)
        pictures_row.addWidget(self.profile)
        self.power_label = QLabel()
        self.power_label.setFixedSize(POWER_LABEL_WIDTH_PX, BOX_HEIGHT_PX)
        self.power_label.setToolTip("Beam power on the scanner")
        self.power_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.pictures = pictures
        self.fill_label = QLabel("Fill")
        self.width_label = QLabel()
        self.width_label.setFixedSize(WIDTH_LABEL_WIDTH_PX, BOX_HEIGHT_PX)
        self.width_label.setToolTip("Beam width (Gaussian: at 1/e\u00b2)")
        if is_compact:
            parts = [self.fill_label, self.fill_box, pictures]
            self.power_label.hide()
            self.width_label.hide()
        else:
            parts = [self.fill_label, self.fill_box, self.width_label, pictures, self.power_label]
        layout.addWidget(group(*parts))
        self.has_room = True
        self.fill: BeamFill | None = None
        # Its size is fixed, and kept while nothing is shown: nothing else on the bar moves.
        self.setFixedSize(self.layout().sizeHint())
        policy = self.sizePolicy()
        policy.setRetainSizeWhenHidden(not is_compact)
        self.setSizePolicy(policy)
        self.show_fill(None)

    def set_has_room(self, has_room: bool) -> None:
        """Say whether the bar has room for the group; without it, it is hidden."""
        self.has_room = has_room
        self.setVisible(has_room and self.fill is not None)

    def show_picture_alone(self, is_alone: bool) -> None:
        """Leave out all but the face's picture, where there is no room for more."""
        for each in (self.fill_label, self.fill_box, self.profile):
            each.setVisible(not is_alone)
        for layout in (
            self.pictures.layout(),
            self.pictures.parentWidget().layout(),
            self.layout(),
        ):
            layout.invalidate()
            layout.activate()
        self.setFixedSize(self.layout().sizeHint())

    def show_fill(self, fill: BeamFill | None) -> None:
        """Show how the beam fills the scanner (None: it does not, and the group is hidden),
        without emitting signals."""
        self.fill = fill
        self.setVisible(self.has_room and fill is not None)
        if fill is None:
            return
        self.fill_box.blockSignals(True)
        self.fill_box.setValue(100.0 * fill.fraction)
        self.fill_box.blockSignals(False)
        self.power_label.setText(power_text(fill))
        self.width_label.setText(width_text(fill))
        if self.is_compact:
            share = f"{width_text(fill)}, fill {fill.fill_percent} %, {power_text(fill)}"
            self.pictures.setToolTip(share)
        self.picture.show_fill(fill)
        self.profile.show_fill(fill)
