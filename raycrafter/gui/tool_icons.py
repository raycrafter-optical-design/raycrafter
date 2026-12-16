"""Icons for the tool palette and the context bar, drawn in code so no image files are shipped.

Each tool icon is a fine ink drawing in a round medallion, as in an old instrument maker's
catalogue, with one colour washed into it so the tools are easy to tell apart at a glance:
an arrow (Move), a paraxial lens, a biconvex lens, a window (a flat plate), an immersion
medium (a drop), a user part, an iris (aperture), a fold mirror, a detector chip, parallel
rays (fields) and a focus target (Autofocus). A corner triangle marks a button with a menu.
The chosen tool's medallion is filled blue-grey. The context bar's buttons are medallions too:
the sign of a focal length, show or hide positive and negative lenses, and the focus lock (an
italic f beside a padlock).
"""

from __future__ import annotations

import math
from collections.abc import Callable

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
)

from raycrafter import palette

ICON_CANVAS_PX = 48  # icons are drawn in these coordinates; Qt scales them down
# Tool icons have this many pixels per canvas unit, so their fine lines stay sharp on screen.
MEDALLION_OVERSAMPLING = 4
MEDALLION_RADIUS = 22.5  # of the outer ring, in canvas units
INK_WIDTH = 1.7  # the drawing inside a medallion
WASH_ALPHA = 120  # how strongly a tool's colour is washed into its drawing
ITALIC_F = "\U0001d453"  # MATHEMATICAL ITALIC SMALL F: the cursive f of optics formulas
RETICLE_PALENESS = 0.5  # the nearest-focus reticle is this far blended towards white
ITALIC_F_FONT_FAMILY = "Times New Roman"  # a serif italic gives the f its flowing tail

# One colour per tool, so the palette can be read by colour as well as shape.
MOVE_COLOUR = palette.AIRY  # warm grey
PARAXIAL_COLOUR = palette.ASSEMBLY  # plum
LENS_COLOUR = palette.LENS  # slate blue
USER_PART_COLOUR = palette.SAGITTAL  # orange
APERTURE_COLOUR = palette.APERTURE_OPEN_HOVER  # grey-brown: apertures are drawn in dark ink
FOLD_MIRROR_COLOUR = palette.FOLD_MIRROR  # cool steel, as a fold mirror is drawn
OBSTRUCTION_COLOUR = palette.OBSTRUCTION  # near black, as an obstruction is drawn
DETECTOR_COLOUR = palette.DETECTOR  # dark teal, as the detector is drawn
FIELD_COLOUR = palette.CHIEF_RAY  # rose
AUTOFOCUS_COLOUR = palette.IMAGE  # green, the colour of the image plane
FOCUS_LOCKED_COLOUR = palette.GHOST_BLOCKED  # red
FOCUS_UNLOCKED_COLOUR = palette.AIRY  # grey
POSITIVE_LENSES_COLOUR = palette.IMAGE  # green
NEGATIVE_LENSES_COLOUR = palette.GHOST_BLOCKED  # red
HIDDEN_LENSES_COLOUR = palette.FAINT  # faded grey: those lenses are hidden
DELETE_COLOUR = palette.GHOST_BLOCKED  # red: a cross that deletes
WINDOW_COLOUR = palette.LENS  # slate blue, as glass is drawn
IMMERSION_COLOUR = palette.MEDIUM_WATER  # pale blue, as water is drawn
MENU_MARK_COLOUR = palette.TEXT_MUTED  # dark beige: the options triangle is a hint, not ink


def italic_f_font(size_px: int) -> QFont:
    """A serif italic font of the given pixel size, for the italic f."""
    font = QFont(ITALIC_F_FONT_FAMILY)
    font.setItalic(True)
    font.setPixelSize(size_px)
    return font


def _pen(colour: str | QColor, width: float = INK_WIDTH) -> QPen:
    """A pen with round ends and corners."""
    return QPen(
        QColor(colour),
        width,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )


def _wash(colour: str, alpha: int = WASH_ALPHA) -> QColor:
    """A translucent fill of ``colour``."""
    wash = QColor(colour)
    wash.setAlpha(alpha)
    return wash


def _medallion_pixmap(
    draw: Callable[[QPainter], None],
    fill: str = palette.MEDALLION,
    ring: str = palette.MEDALLION_RING,
) -> QPixmap:
    """A medallion (a disc inside a double ring) with ``draw(painter)`` on it, in ink."""
    size_px = ICON_CANVAS_PX * MEDALLION_OVERSAMPLING
    pixmap = QPixmap(size_px, size_px)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(MEDALLION_OVERSAMPLING, MEDALLION_OVERSAMPLING)

    centre = QPointF(ICON_CANVAS_PX / 2, ICON_CANVAS_PX / 2)
    painter.setPen(_pen(ring, 1.1))
    painter.setBrush(QColor(fill))
    painter.drawEllipse(centre, MEDALLION_RADIUS, MEDALLION_RADIUS)
    # The faint inner ring, as engraved dials have.
    painter.setPen(_pen(_wash(ring, 110), 0.5))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(centre, MEDALLION_RADIUS - 2.2, MEDALLION_RADIUS - 2.2)

    painter.setPen(_pen(palette.TEXT))
    draw(painter)
    painter.end()
    return pixmap


def _tool_icon(draw: Callable[[QPainter], None]) -> QIcon:
    """A tool's medallion, filled blue-grey while its button is checked."""
    icon = QIcon()
    icon.addPixmap(_medallion_pixmap(draw), QIcon.Mode.Normal, QIcon.State.Off)
    chosen = _medallion_pixmap(draw, fill=palette.MEDALLION_CHOSEN)
    icon.addPixmap(chosen, QIcon.Mode.Normal, QIcon.State.On)
    return icon


def _draw_menu_mark(painter: QPainter) -> None:
    """The small triangle in the bottom right corner, as in other software, saying that the
    button has a menu (right-click). It is well clear of the medallion's ring."""
    painter.save()
    painter.setPen(_pen(MENU_MARK_COLOUR, 0.8))
    painter.setBrush(QColor(MENU_MARK_COLOUR))
    painter.drawPolygon(_points((46.5, 40), (46.5, 46.5), (40, 46.5)))
    painter.restore()


def _points(*coordinates: tuple[float, float]) -> QPolygonF:
    return QPolygonF([QPointF(x, y) for x, y in coordinates])


def _line(painter: QPainter, start: tuple[float, float], end: tuple[float, float]) -> None:
    painter.drawLine(QPointF(*start), QPointF(*end))


def _biconvex_path(centre_x: float, top: float, bottom: float, half_width: float) -> QPainterPath:
    """The outline of a biconvex lens: two arcs meeting in a point at the top and bottom."""
    middle_y = (top + bottom) / 2
    path = QPainterPath()
    path.moveTo(centre_x, top)
    # A quadratic curve reaches half way to its control point, hence twice the half width.
    path.quadTo(centre_x + 2 * half_width, middle_y, centre_x, bottom)
    path.quadTo(centre_x - 2 * half_width, middle_y, centre_x, top)
    return path


def _optical_axis(painter: QPainter, left: float = 9.0, right: float = 39.0) -> None:
    """A faint dash-dot optical axis across the middle of a medallion."""
    painter.save()
    pen = _pen(_wash(palette.TEXT, 120), 0.8)
    pen.setDashPattern([6, 3, 1, 3])
    painter.setPen(pen)
    _line(painter, (left, 24), (right, 24))
    painter.restore()


def move_icon() -> QIcon:
    """A pointer arrow."""

    def draw(painter: QPainter) -> None:
        painter.setBrush(_wash(MOVE_COLOUR, 170))
        painter.drawPolygon(
            _points(
                (17, 11), (17, 33.5), (22.3, 28.8), (26, 37), (30.2, 35.1), (26.6, 27.2), (33.5, 27)
            )
        )

    return _tool_icon(draw)


def paraxial_lens_icon() -> QIcon:
    """The side view's symbol for a paraxial lens: a line with an arrowhead at each end."""

    def draw(painter: QPainter) -> None:
        _optical_axis(painter)
        painter.setPen(_pen(PARAXIAL_COLOUR, 2.2))
        _line(painter, (24, 11), (24, 37))
        painter.setBrush(QColor(PARAXIAL_COLOUR))
        painter.drawPolygon(_points((24, 8.5), (20.2, 15), (27.8, 15)))
        painter.drawPolygon(_points((24, 39.5), (20.2, 33), (27.8, 33)))

    return _tool_icon(draw)


def catalogue_lens_icon(with_menu_mark: bool = False) -> QIcon:
    """A biconvex lens on its axis, with a second arc to suggest the curve of the glass.

    With ``with_menu_mark``, the corner triangle of the Lens button's menu (Lens, Window,
    Immersion), as all three icons have on that button.
    """

    def draw(painter: QPainter) -> None:
        _optical_axis(painter)
        painter.setBrush(_wash(LENS_COLOUR))
        painter.drawPath(_biconvex_path(24, 9, 39, 8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(_pen(palette.TEXT, 0.9))
        meridian = QPainterPath()
        meridian.moveTo(24, 9)
        meridian.quadTo(31, 24, 24, 39)
        painter.drawPath(meridian)
        if with_menu_mark:
            _draw_menu_mark(painter)

    return _tool_icon(draw)


def window_icon(with_menu_mark: bool = False) -> QIcon:
    """A window: a flat glass plate on the axis, seen edge on, with a ray passing through."""

    def draw(painter: QPainter) -> None:
        _optical_axis(painter)
        painter.setBrush(_wash(WINDOW_COLOUR))
        painter.drawRect(QRectF(20, 9, 8, 30))
        # A ray shifted sideways by the plate: refracted in, parallel out.
        painter.setPen(_pen(palette.RAY, 1.4))
        painter.drawPolyline(_points((9, 13), (20, 17), (28, 19.5), (39, 23.5)))
        if with_menu_mark:
            _draw_menu_mark(painter)

    return _tool_icon(draw)


def objective_icon(with_menu_mark: bool = False) -> QIcon:
    """A datasheet objective: a snout widening into a barrel on the axis, with a ray bent
    to run parallel behind it."""

    def draw(painter: QPainter) -> None:
        _optical_axis(painter)
        body = _points(
            (10, 21), (22, 14), (22, 10), (38, 10), (38, 38), (22, 38), (22, 34), (10, 27)
        )
        painter.setBrush(_wash(WINDOW_COLOUR))
        painter.drawPolygon(body)
        painter.setPen(_pen(palette.RAY, 1.4))
        painter.drawPolyline(_points((4, 19), (10, 21.5), (22, 18), (43, 18)))
        if with_menu_mark:
            _draw_menu_mark(painter)

    return _tool_icon(draw)


def immersion_icon(with_menu_mark: bool = False) -> QIcon:
    """Immersion: a drop of liquid over the optical axis."""

    def draw(painter: QPainter) -> None:
        _optical_axis(painter)
        drop = QPainterPath()
        drop.moveTo(24, 8.5)
        drop.cubicTo(29, 17, 34, 22, 34, 28)
        drop.cubicTo(34, 34, 29.5, 38.5, 24, 38.5)
        drop.cubicTo(18.5, 38.5, 14, 34, 14, 28)
        drop.cubicTo(14, 22, 19, 17, 24, 8.5)
        painter.setBrush(_wash(IMMERSION_COLOUR, 170))
        painter.drawPath(drop)
        # A highlight, as on a drop of water.
        painter.setPen(_pen(palette.PAPER, 1.6))
        highlight = QPainterPath()
        highlight.moveTo(19, 27)
        highlight.quadTo(19, 32, 23, 34)
        painter.drawPath(highlight)
        if with_menu_mark:
            _draw_menu_mark(painter)

    return _tool_icon(draw)


def user_part_icon() -> QIcon:
    """Two lenses held in a tube: several lenses kept together as one part."""

    def draw(painter: QPainter) -> None:
        _optical_axis(painter)
        painter.setBrush(_wash(USER_PART_COLOUR))
        painter.drawPath(_biconvex_path(18.5, 15, 33, 3.6))
        painter.drawPath(_biconvex_path(29.5, 15, 33, 3.6))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # The tube, drawn as a bracket above and below the lenses.
        painter.drawPolyline(_points((11.5, 16), (11.5, 12.5), (36.5, 12.5), (36.5, 16)))
        painter.drawPolyline(_points((11.5, 32), (11.5, 35.5), (36.5, 35.5), (36.5, 32)))

    return _tool_icon(draw)


def aperture_icon() -> QIcon:
    """An iris diaphragm: six blades round a hexagonal opening."""

    def draw(painter: QPainter) -> None:
        centre = QPointF(24, 24)
        outer_radius, opening_radius = 14.5, 6.0
        corners = []
        for blade in range(6):
            angle = math.radians(60 * blade)
            corners.append(centre + QPointF(math.cos(angle), math.sin(angle)) * opening_radius)

        disc = QPainterPath()
        disc.addEllipse(centre, outer_radius, outer_radius)
        opening = QPainterPath()
        opening.addPolygon(QPolygonF([*corners, corners[0]]))
        painter.setBrush(_wash(APERTURE_COLOUR))
        painter.drawPath(disc.subtracted(opening))

        # Each blade's edge carries one side of the opening on to the rim.
        painter.setPen(_pen(palette.TEXT, 1.1))
        for blade, corner in enumerate(corners):
            side = corner - corners[blade - 1]
            side /= math.hypot(side.x(), side.y())
            # How far along the side's direction the rim is, from the corner.
            outward = corner - centre
            along = outward.x() * side.x() + outward.y() * side.y()
            reach = math.sqrt(along**2 + outer_radius**2 - opening_radius**2) - along
            painter.drawLine(corner, corner + side * reach)

    return _tool_icon(draw)


def fold_mirror_icon() -> QIcon:
    """A flat mirror at 45 degrees, with its back hatched, turning a ray upwards."""

    def draw(painter: QPainter) -> None:
        painter.setPen(_pen(FOLD_MIRROR_COLOUR, 3.2))
        _line(painter, (14, 36), (34, 16))
        # The hatching on the back of the mirror.
        painter.setPen(_pen(FOLD_MIRROR_COLOUR, 1.1))
        for step in (-6, 0, 6):
            _line(painter, (24 + step + 1.5, 26 - step + 1.5), (24 + step + 5, 26 - step + 5))
        # The ray comes from the left and leaves upwards.
        painter.setPen(_pen(palette.RAY, 1.9))
        painter.setBrush(QColor(palette.RAY))
        _line(painter, (6, 26), (23, 26))
        _line(painter, (24, 26), (24, 12))
        painter.drawPolygon(_points((24, 8.5), (21.2, 14.5), (26.8, 14.5)))

    return _tool_icon(draw)


def obstruction_icon() -> QIcon:
    """A reflecting telescope seen from the front: a dark disc held in the middle of its tube
    by four spider vanes."""

    def draw(painter: QPainter) -> None:
        centre = QPointF(24, 24)
        tube_radius, disc_radius = 14.5, 5.5
        painter.drawEllipse(centre, tube_radius, tube_radius)
        painter.setPen(_pen(OBSTRUCTION_COLOUR, 1.4))
        for angle_deg in (45, 135, 225, 315):
            angle = math.radians(angle_deg)
            painter.drawLine(
                centre, centre + QPointF(math.cos(angle), math.sin(angle)) * tube_radius
            )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(OBSTRUCTION_COLOUR))
        painter.drawEllipse(centre, disc_radius, disc_radius)

    return _tool_icon(draw)


def detector_icon() -> QIcon:
    """A camera chip: a square sensor with pins above and below it."""

    def draw(painter: QPainter) -> None:
        painter.drawRoundedRect(QRectF(13, 15, 22, 18), 2, 2)
        painter.setBrush(_wash(DETECTOR_COLOUR, 180))
        painter.drawRect(QRectF(18, 19, 12, 10))
        for x in (17.5, 24, 30.5):
            _line(painter, (x, 10.5), (x, 15))
            _line(painter, (x, 33), (x, 37.5))

    return _tool_icon(draw)


def field_icon() -> QIcon:
    """Three parallel rays, with arrowheads: a beam."""

    def draw(painter: QPainter) -> None:
        painter.setPen(_pen(FIELD_COLOUR, 1.9))
        painter.setBrush(QColor(FIELD_COLOUR))
        for y in (15, 24, 33):
            _line(painter, (10, y), (35, y))
            painter.drawPolygon(_points((38.5, y), (32.5, y - 2.8), (32.5, y + 2.8)))

    return _tool_icon(draw)


FOCUS_CRITERION_LETTERS = {"spot": "S", "wavefront": "W"}  # what best focus means, on the icon
CORNER_MARK_FONT_PX = 12  # the letter's size, in canvas units


def autofocus_icon(criterion: str = "spot") -> QIcon:
    """A focus target: a circle with a dot and four ticks.

    A small letter in the bottom left says what best focus means (S spot, W wavefront), and the
    small triangle in the bottom right, as in other software, says the button has a menu of
    options (right-click). Both are in the corners, outside the medallion's circle.
    """

    def draw(painter: QPainter) -> None:
        painter.setBrush(_wash(AUTOFOCUS_COLOUR, 60))
        painter.drawEllipse(QPointF(24, 24), 10, 10)
        for start, end in (
            ((24, 9), (24, 18)),
            ((24, 30), (24, 39)),
            ((9, 24), (18, 24)),
            ((30, 24), (39, 24)),
        ):
            _line(painter, start, end)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(AUTOFOCUS_COLOUR))
        painter.drawEllipse(QPointF(24, 24), 2.8, 2.8)

        _draw_menu_mark(painter)
        font = QFont(ITALIC_F_FONT_FAMILY)
        font.setBold(True)
        font.setPixelSize(CORNER_MARK_FONT_PX)
        painter.setFont(font)
        painter.setPen(_pen(palette.TEXT))
        painter.drawText(
            QRectF(0.5, 33.5, 13, 14),
            Qt.AlignmentFlag.AlignCenter,
            FOCUS_CRITERION_LETTERS[criterion],
        )

    return _tool_icon(draw)


def focus_lock_icon(locked: bool) -> QIcon:
    """An italic f beside a padlock: red and closed when locked, grey and open when not."""
    colour = QColor(FOCUS_LOCKED_COLOUR if locked else FOCUS_UNLOCKED_COLOUR)

    def draw(painter: QPainter) -> None:
        painter.setFont(italic_f_font(28))
        painter.drawText(QRectF(7, 8, 18, 31), Qt.AlignmentFlag.AlignCenter, ITALIC_F)

        # The open shackle is lifted and shifted right, free on one side.
        body = QRectF(24, 23, 14, 11)
        shackle = QRectF(27, 15, 8, 12) if locked else QRectF(31, 11, 8, 12)
        painter.setPen(QPen(colour, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawArc(shackle, 0, 180 * 16)  # Qt angles are in 1/16 of a degree
        middle_y = shackle.center().y()
        _line(painter, (shackle.left(), middle_y), (shackle.left(), body.top()))
        if locked:
            _line(painter, (shackle.right(), middle_y), (shackle.right(), body.top()))
        painter.setPen(_pen(palette.TEXT, 0.9))
        painter.setBrush(colour)
        painter.drawRoundedRect(body, 2, 2)

    return QIcon(_medallion_pixmap(draw, fill=palette.LOCK_TINT if locked else palette.MEDALLION))


def _paler(colour: str, fraction: float) -> QColor:
    """The colour blended the given fraction of the way towards white."""
    base = QColor(colour)
    return QColor(
        *(round(c + (255 - c) * fraction) for c in (base.red(), base.green(), base.blue()))
    )


def _centred_glyph_path(text: str, font: QFont, middle: float, max_radius: float) -> QPainterPath:
    """The glyph outline, centred on its tight bounding box and scaled to fit inside a circle.

    Italic glyphs look off-centre when placed by font metrics, so the box of the ink is used.
    The circle of radius `max_radius` about (middle, middle) just contains the box's corners.
    """
    path = QPainterPath()
    path.addText(0, 0, font, text)
    box = path.boundingRect()
    half_diagonal = math.hypot(box.width(), box.height()) / 2
    scale = max_radius / half_diagonal
    transform = QTransform()
    transform.translate(middle, middle)
    transform.scale(scale, scale)
    transform.translate(-box.center().x(), -box.center().y())
    return transform.map(path)


def nearest_focus_icon(size_px: int = 18) -> QIcon:
    """A pale red riflescope reticle (a ring with a cross through it) with a dark italic f in it.

    Plain, not on a medallion: it fills a small square button. Grey while disabled, the
    reticle paler than the f there too, so the f still stands out from the cross-hairs.
    """
    icon = QIcon()
    for mode, reticle, letter in (
        (QIcon.Mode.Normal, _paler(FOCUS_LOCKED_COLOUR, RETICLE_PALENESS), QColor(palette.LENGTH)),
        (
            QIcon.Mode.Disabled,
            _paler(palette.TEXT_DISABLED, RETICLE_PALENESS),
            QColor(palette.TEXT_DISABLED),
        ),
    ):
        pixmap = QPixmap(size_px * MEDALLION_OVERSAMPLING, size_px * MEDALLION_OVERSAMPLING)
        pixmap.setDevicePixelRatio(MEDALLION_OVERSAMPLING)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle = size_px / 2
        radius = 0.36 * size_px
        ring_width = 0.075 * size_px
        painter.setPen(_pen(reticle, ring_width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(middle, middle), radius, radius)
        reach = 0.48 * size_px  # the cross-hairs run a little past the ring
        for sign in (-1, 1):
            _line(painter, (middle, middle), (middle + sign * reach, middle))
            _line(painter, (middle, middle), (middle, middle + sign * reach))
        # The f is as big as fits inside the ring, leaving a hair's gap.
        stroke = 0.055 * size_px  # a thin serif f is emboldened by outlining it
        fit = radius - ring_width / 2 - 0.03 * size_px - stroke / 2
        glyph = _centred_glyph_path(ITALIC_F, italic_f_font(100), middle, fit)
        painter.setPen(_pen(letter, stroke))
        painter.setBrush(letter)
        painter.drawPath(glyph)
        painter.end()
        icon.addPixmap(pixmap, mode)
    return icon


def focal_sign_icon() -> QIcon:
    """A plus over a minus: change the sign of a focal length."""

    def draw(painter: QPainter) -> None:
        painter.setPen(_pen(palette.TEXT, 2.6))
        _line(painter, (16, 18), (32, 18))
        _line(painter, (24, 10), (24, 26))
        _line(painter, (16, 34), (32, 34))

    return QIcon(_medallion_pixmap(draw))


def lens_sign_icon(positive: bool) -> QIcon:
    """A plus (green) or minus (red), drawn faded while the button is pressed (checked).

    Drawn rather than typed, so the sign is centred in its button whatever the font.
    """

    def sign(colour: str) -> Callable[[QPainter], None]:
        def draw(painter: QPainter) -> None:
            painter.setPen(_pen(colour, 4.0))
            _line(painter, (14, 24), (34, 24))
            if positive:
                _line(painter, (24, 14), (24, 34))

        return draw

    icon = QIcon()
    shown_colour = POSITIVE_LENSES_COLOUR if positive else NEGATIVE_LENSES_COLOUR
    shown = _medallion_pixmap(sign(shown_colour))
    hidden = _medallion_pixmap(sign(HIDDEN_LENSES_COLOUR), fill=palette.WINDOW, ring=palette.BORDER)
    icon.addPixmap(shown, QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(hidden, QIcon.Mode.Normal, QIcon.State.On)
    return icon


def delete_icon(size_px: int = 16) -> QIcon:
    """A small red cross, for a button that deletes what is selected (grey while disabled).

    Plain, not on a medallion: it sits in a corner of a list, as the list's own control.
    """
    return _cross_icon(DELETE_COLOUR, size_px)


def close_icon(size_px: int = 14) -> QIcon:
    """A small cross in the labels' ink, for a button that closes a panel."""
    return _cross_icon(palette.TEXT_SECONDARY, size_px)


def _cross_icon(colour: str, size_px: int) -> QIcon:
    """A plain cross of ``colour`` (grey while disabled)."""
    icon = QIcon()
    for mode, mode_colour in (
        (QIcon.Mode.Normal, colour),
        (QIcon.Mode.Disabled, palette.TEXT_DISABLED),
    ):
        pixmap = QPixmap(size_px * MEDALLION_OVERSAMPLING, size_px * MEDALLION_OVERSAMPLING)
        pixmap.setDevicePixelRatio(MEDALLION_OVERSAMPLING)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(_pen(mode_colour, 0.14 * size_px))
        inset = 0.25 * size_px
        _line(painter, (inset, inset), (size_px - inset, size_px - inset))
        _line(painter, (inset, size_px - inset), (size_px - inset, inset))
        painter.end()
        icon.addPixmap(pixmap, mode)
    return icon
