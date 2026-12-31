"""Unframed ink drawings for the tool palette and medallions for the context bar."""

from __future__ import annotations

import math
from collections.abc import Callable
from random import Random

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

ICON_CANVAS_PX = 48  # context-bar medallion coordinates before oversampling
# Tool icons have this many pixels per canvas unit, so their fine lines stay sharp on screen.
MEDALLION_OVERSAMPLING = 4
MEDALLION_RADIUS = 22.5  # of the outer ring, in canvas units
INK_WIDTH = 1.7  # the drawing inside a medallion
ITALIC_F = "\U0001d453"  # MATHEMATICAL ITALIC SMALL F: the cursive f of optics formulas
RETICLE_PALENESS = 0.5  # the nearest-focus reticle is this far blended towards white
ITALIC_F_FONT_FAMILY = "Times New Roman"  # a serif italic gives the f its flowing tail

FOCUS_LOCKED_COLOUR = palette.GHOST_BLOCKED  # red
DELETE_COLOUR = palette.GHOST_BLOCKED  # red: a cross that deletes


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


def _wash(colour: str, alpha: int) -> QColor:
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


_Point = tuple[float, float]


class _Drawing:
    """Ink strokes on a 100-unit square. Only the drawings carry texture."""

    def __init__(self, painter: QPainter):
        self.painter = painter
        # Repeatable pen variation keeps the menu and toolbar drawings identical.
        self.variation = Random(74)

    def stroke(self, *points: _Point, width: float = 3, colour: str = palette.TOOL_INK) -> None:
        """Vary the pen pressure slightly along a line, keeping its endpoints fixed."""
        for start, end in zip(points, points[1:], strict=False):
            steps = max(1, round(math.dist(start, end) / 4))
            previous = start
            for step in range(1, steps + 1):
                point = end
                if step < steps:
                    fraction = step / steps
                    point = (
                        start[0]
                        + fraction * (end[0] - start[0])
                        + self.variation.uniform(-0.24, 0.24),
                        start[1]
                        + fraction * (end[1] - start[1])
                        + self.variation.uniform(-0.24, 0.24),
                    )
                self.painter.setPen(_pen(colour, width * self.variation.uniform(0.85, 1.12)))
                _line(self.painter, previous, point)
                previous = point

    def shape(
        self,
        points: list[_Point],
        fill: str | None = None,
        *,
        hatch: bool = False,
        width: float = 3,
    ) -> None:
        """Fill and optionally hatch a part before outlining it."""
        path = QPainterPath()
        path.addPolygon(_points(*points))
        path.closeSubpath()
        if fill:
            self.painter.fillPath(path, QColor(fill))
        if hatch:
            self.painter.save()
            self.painter.setClipPath(path)
            self.painter.setPen(_pen(palette.TOOL_HATCH, 1.2))
            for y in range(0, 200, 5):
                _line(self.painter, (0, y), (100, y - 100 + self.variation.uniform(-3, 3)))
            self.painter.restore()
        self.stroke(*points, points[0], width=width)

    def circle(self, radius: float, fill: str | None = None, width: float = 3) -> None:
        """Draw a circular part centred on the axis."""
        self.shape([_radial_point(radius, angle) for angle in range(0, 360, 6)], fill, width=width)

    def box(
        self, left: int, top: int, right: int, bottom: int, fill: str, *, hatch: bool = False
    ) -> None:
        """Draw a rectangular part."""
        self.shape([(left, top), (right, top), (right, bottom), (left, bottom)], fill, hatch=hatch)

    def arrow(self, x: int, y: int, angle: int = 0, colour: str = palette.TOOL_RAY) -> None:
        """Put a tapered arrowhead on a ray, angled clockwise in degrees."""
        self.painter.save()
        self.painter.translate(x, y)
        self.painter.rotate(angle)
        self.painter.setPen(Qt.PenStyle.NoPen)
        self.painter.setBrush(QColor(colour))
        self.painter.drawPolygon(_points((0, 0), (-14, -6), (-10, 0), (-14, 6)))
        self.painter.restore()

    def double_arrow(self, centre: _Point, reach: int, clockwise_deg: int = 0) -> None:
        """The direction linearly polarised light swings in: upright, or turned clockwise."""
        angle = math.radians(clockwise_deg)
        across, up = math.sin(angle), math.cos(angle)
        x, y = centre
        shaft = 0.8 * reach  # ends inside the arrowheads
        self.stroke(
            (x - shaft * across, y + shaft * up),
            (x + shaft * across, y - shaft * up),
            width=4,
            colour=palette.TOOL_RAY,
        )
        self.arrow(round(x + reach * across), round(y - reach * up), clockwise_deg - 90)
        self.arrow(round(x - reach * across), round(y + reach * up), clockwise_deg + 90)

    def lens(self, centre: int, radius: int, half_width: int) -> None:
        """Draw two opposing arcs of hatched glass."""
        path = _biconvex_path(centre, 50 - radius, 50 + radius, half_width)
        self.shape(
            [(p.x(), p.y()) for p in path.toFillPolygon()],
            palette.TOOL_GLASS,
            hatch=True,
            width=2.8,
        )


def _radial_point(radius: float, degrees: float) -> _Point:
    angle = math.radians(degrees)
    return 50 + radius * math.cos(angle), 50 + radius * math.sin(angle)


def _tool_icon(
    draw: Callable[[_Drawing], None], *, axis: bool = False, menu: bool = False
) -> QIcon:
    """Render transparent artwork. The toolbar paints the selected button's background."""
    size = ICON_CANVAS_PX * MEDALLION_OVERSAMPLING
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 100, size / 100)
    drawing = _Drawing(painter)
    if axis:
        for x in range(7, 91, 12):
            drawing.stroke((x, 50), (x + 6, 50), width=1.9, colour=palette.TOOL_AXIS)
    draw(drawing)
    if menu:
        # The bottom-right corner opens the menu. Menu entries omit this mark.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.TOOL_INK))
        painter.drawPolygon(_points((84, 97), (97, 84), (97, 97)))
    painter.end()
    return QIcon(pixmap)


def unsaved_design_icon() -> QIcon:
    """A folded sheet with a lens sketch and a pencil for the unsaved-design prompt."""

    def draw(ink: _Drawing) -> None:
        ink.shape([(5, 6), (52, 6), (72, 26), (72, 94), (5, 94)], palette.PAPER)
        ink.shape([(52, 6), (52, 26), (72, 26)], palette.TOOL_WOOD, width=2)
        for x in range(11, 65, 9):
            ink.stroke((x, 50), (x + 4, 50), width=1.5, colour=palette.TOOL_AXIS)
        ink.lens(36, 23, 8)
        ink.stroke((11, 41), (36, 41), (63, 57), width=2.5, colour=palette.TOOL_RAY)
        ink.arrow(28, 41)
        ink.stroke((14, 83), (36, 83), width=2, colour=palette.TOOL_AXIS)

        # Pencil barrel, sharpened wood, graphite and eraser.
        ink.shape([(43, 88), (50, 68), (85, 33), (96, 44), (61, 79)], palette.TOOL_BRASS)
        ink.stroke((56, 74), (89, 41), width=2, colour=palette.TOOL_AXIS)
        ink.shape([(43, 88), (50, 68), (61, 79)], palette.TOOL_LIGHT, width=2)
        ink.shape([(43, 88), (46, 79), (52, 85)], palette.TOOL_INK, width=1)
        ink.shape([(78, 40), (85, 33), (96, 44), (89, 51)], palette.TOOL_RAY, width=2)

    return _tool_icon(draw)


def move_icon() -> QIcon:
    """A hatched mouse pointer."""

    def draw(ink: _Drawing) -> None:
        ink.shape(
            [(29, 20), (76, 53), (56, 55), (68, 76), (57, 81), (45, 59), (31, 73)],
            palette.TOOL_WOOD,
            hatch=True,
            width=3.6,
        )

    return _tool_icon(draw)


def paraxial_lens_icon() -> QIcon:
    """A thin lens bending two parallel rays towards a common focus."""

    def draw(ink: _Drawing) -> None:
        ink.stroke((50, 19), (50, 81), width=4)
        ink.stroke((40, 29), (50, 17), (60, 29), width=4)
        ink.stroke((40, 71), (50, 83), (60, 71), width=4)
        ink.stroke((11, 36), (50, 36), (90, 56), colour=palette.TOOL_RAY)
        ink.arrow(35, 36)
        ink.stroke((11, 64), (50, 64), (90, 44), width=2.8, colour=palette.TOOL_BLUE)

    return _tool_icon(draw, axis=True)


def catalogue_lens_icon(with_menu_mark: bool = False) -> QIcon:
    """The logo's biconvex lens and refracted ray."""

    def draw(ink: _Drawing) -> None:
        ink.lens(50, 34, 14)
        ink.stroke((9, 36), (50, 36), (91, 57), width=3.2, colour=palette.TOOL_RAY)
        ink.arrow(33, 36)
        ink.arrow(87, 55, 27)

    return _tool_icon(draw, axis=True, menu=with_menu_mark)


def window_icon() -> QIcon:
    """A glass plate displacing a ray parallel to itself."""

    def draw(ink: _Drawing) -> None:
        ink.box(41, 17, 59, 83, palette.TOOL_GLASS, hatch=True)
        ink.stroke((11, 67), (41, 49), (59, 43), (88, 25.6), width=3.4, colour=palette.TOOL_RAY)
        ink.arrow(83, 28, -31)

    return _tool_icon(draw, axis=True)


def _polarisation_plate(ink: _Drawing, left: int = 35) -> None:
    """A thin upright plate seen a little from the side: unlike the window, it has a face."""
    ink.shape([(left, 27), (left + 18, 12), (left + 18, 73), (left, 88)], palette.TOOL_GLASS)


def _wave_plate(ink: _Drawing) -> None:
    """The plate with its fast axis across it, and linear light coming in."""
    _polarisation_plate(ink)
    ink.stroke((39, 65), (49, 35), width=2.6)
    ink.double_arrow((16, 50), 27)


def quarter_wave_plate_icon(with_menu_mark: bool = False) -> QIcon:
    """A plate that makes linear light circular."""

    def draw(ink: _Drawing) -> None:
        _wave_plate(ink)
        turn = [
            (72 + 13 * math.cos(math.radians(angle)), 50 + 13 * math.sin(math.radians(angle)))
            for angle in range(-20, 251, 9)
        ]
        ink.stroke(*turn, width=4, colour=palette.TOOL_RAY)
        ink.arrow(76, 37, -2)

    return _tool_icon(draw, menu=with_menu_mark)


def half_wave_plate_icon(with_menu_mark: bool = False) -> QIcon:
    """A plate that turns linear light."""

    def draw(ink: _Drawing) -> None:
        _wave_plate(ink)
        ink.double_arrow((72, 50), 21, 45)

    return _tool_icon(draw, menu=with_menu_mark)


def polariser_icon(with_menu_mark: bool = False) -> QIcon:
    """A ruled plate that light of both directions meets and one leaves."""

    def draw(ink: _Drawing) -> None:
        _polarisation_plate(ink, left=41)
        for y in (34, 49, 64, 79):
            ink.stroke((45, y), (55, y - 8), width=2)
        ink.double_arrow((20, 50), 19, 90)
        ink.double_arrow((20, 50), 27)
        ink.double_arrow((76, 50), 27)

    return _tool_icon(draw, menu=with_menu_mark)


def objective_icon() -> QIcon:
    """A brass objective with a point at its front focus."""

    def draw(ink: _Drawing) -> None:
        ink.shape(
            [(22, 40), (37, 30), (43, 24), (76, 24), (76, 76), (43, 76), (37, 70), (22, 60)],
            palette.TOOL_BRASS,
            hatch=True,
        )
        ink.box(43, 23, 51, 77, palette.TOOL_LIGHT)
        ink.box(70, 22, 78, 78, palette.TOOL_GLASS)
        ink.lens(60, 21, 6)
        for height in (37, 63):
            ink.stroke((10, 50), (42, height), (89, height), width=2.8, colour=palette.TOOL_RAY)

    return _tool_icon(draw, axis=True)


def immersion_icon() -> QIcon:
    """A liquid drop with a reflected highlight."""

    def draw(ink: _Drawing) -> None:
        outline = []
        for degrees in range(0, 360, 4):
            angle = math.radians(degrees)
            half_width = 24 * (1 - 0.45 * math.cos(angle))
            outline.append((50 + half_width * math.sin(angle), 50 - 33 * math.cos(angle)))
        ink.shape(outline, palette.TOOL_WATER)
        for index in range(5):
            x, y = 31 + index * 4, 65 + index * 2
            ink.stroke((x, y), (x + 5, y - 5), width=1.6)
        ink.stroke((60, 44), (64, 53), (64, 59), width=4, colour=palette.TOOL_LIGHT)

    return _tool_icon(draw, axis=True)


def user_part_icon(with_menu_mark: bool = False) -> QIcon:
    """Two lenses held together in a brass tube: a custom lens."""

    def draw(ink: _Drawing) -> None:
        for x in (35, 65):
            ink.lens(x, 23, 8)
        for y in (19, 74):
            ink.box(24, y, 76, y + 7, palette.TOOL_BRASS, hatch=True)

    return _tool_icon(draw, axis=True, menu=with_menu_mark)


def saved_assembly_icon(with_menu_mark: bool = False) -> QIcon:
    """Three lenses held together in a brass tube: a saved assembly (#368)."""

    def draw(ink: _Drawing) -> None:
        for x in (24, 50, 76):
            ink.lens(x, 23, 6)
        for y in (19, 74):
            ink.box(14, y, 86, y + 7, palette.TOOL_BRASS, hatch=True)

    return _tool_icon(draw, axis=True, menu=with_menu_mark)


def tunable_lens_icon(with_menu_mark: bool = False) -> QIcon:
    """A liquid behind a membrane that bulges by more or less, in a brass ring: a custom ETL."""

    def draw(ink: _Drawing) -> None:
        def membrane(bulge: float) -> list[tuple[float, float]]:
            heights = range(-26, 27, 4)
            return [(46 - bulge * (1 - (height / 26) ** 2), 50 + height) for height in heights]

        ink.shape([*membrane(18), (66, 76), (66, 24)], palette.TOOL_WATER)
        ink.stroke(*membrane(-7), width=2)
        ink.box(66, 23, 73, 77, palette.TOOL_GLASS)
        for y in (15, 77):
            ink.box(30, y, 76, y + 8, palette.TOOL_BRASS, hatch=True)

    return _tool_icon(draw, axis=True, menu=with_menu_mark)


def beam_expander_icon(with_menu_mark: bool = False) -> QIcon:
    """A narrow beam spread by a small lens and made parallel by a large one, in a stepped brass
    housing: a bought beam expander (#628)."""

    def draw(ink: _Drawing) -> None:
        for side in (-1, 1):
            narrow, wide = 50 + 6 * side, 50 + 17 * side
            ink.stroke(
                (5, narrow), (28, narrow), (70, wide), (95, wide), width=3, colour=palette.TOOL_RAY
            )
        ink.lens(28, 14, 5)
        ink.lens(70, 25, 6)
        for top, bottom in ((28, 35), (65, 72)):
            ink.box(16, top, 48, bottom, palette.TOOL_BRASS, hatch=True)
        for top, bottom in ((17, 24), (76, 83)):
            ink.box(48, top, 84, bottom, palette.TOOL_BRASS, hatch=True)

    return _tool_icon(draw, axis=True, menu=with_menu_mark)


def aperture_icon(with_menu_mark: bool = False) -> QIcon:
    """Six iris blades around a hexagonal opening."""

    def draw(ink: _Drawing) -> None:
        ink.circle(34, palette.TOOL_WOOD)
        ink.circle(29, palette.TOOL_BLADE, width=2)
        for angle in range(0, 360, 60):
            inner = _radial_point(13, angle)
            outer = _radial_point(29, angle + 63)
            if angle % 120 == 0:
                ink.shape(
                    [inner, outer, _radial_point(29, angle + 93), _radial_point(13, angle + 60)],
                    palette.TOOL_BLADE_LIGHT,
                    width=1,
                )
            ink.stroke(inner, outer, width=2.8)
        ink.shape([_radial_point(13, angle) for angle in range(0, 360, 60)], palette.TOOL_LIGHT)

    return _tool_icon(draw, menu=with_menu_mark)


def obstruction_icon(with_menu_mark: bool = False) -> QIcon:
    """A secondary mirror on four diagonal vanes."""

    def draw(ink: _Drawing) -> None:
        ink.circle(33, palette.TOOL_LIGHT, width=4)
        for angle in range(45, 360, 90):
            ink.stroke((50, 50), _radial_point(32, angle), width=3.5)
        ink.circle(14, palette.TOOL_INK)
        ink.stroke((43, 44), (48, 41), (52, 41), width=2, colour=palette.TOOL_BRASS)

    return _tool_icon(draw, menu=with_menu_mark)


def fold_mirror_icon(with_menu_mark: bool = False) -> QIcon:
    """A back-hatched mirror turning a ray upwards."""

    def draw(ink: _Drawing) -> None:
        ink.shape([(26, 74), (74, 26), (80, 32), (32, 80)], palette.TOOL_GLASS)
        for x in range(26, 73, 8):
            ink.stroke((x + 6, 106 - x), (x + 7, 112 - x), width=2)
        ink.stroke((12, 50), (50, 50), (50, 12), width=3.7, colour=palette.TOOL_RAY)
        ink.arrow(50, 15, -90)
        ink.arrow(39, 50)

    return _tool_icon(draw, menu=with_menu_mark)


def beam_splitter_cube_icon(with_menu_mark: bool = False) -> QIcon:
    """A glass cube whose diagonal lets a ray straight on and turns another out of its side."""

    def draw(ink: _Drawing) -> None:
        ink.box(26, 26, 74, 74, palette.TOOL_GLASS)
        ink.stroke((26, 74), (74, 26), width=3.2)
        ink.stroke((10, 50), (90, 50), width=3.4, colour=palette.TOOL_RAY)
        ink.stroke((50, 50), (50, 10), width=3.4, colour=palette.TOOL_RAY)
        ink.arrow(90, 50)
        ink.arrow(50, 11, -90)

    return _tool_icon(draw, menu=with_menu_mark)


def custom_mirror_icon(with_menu_mark: bool = False) -> QIcon:
    """A back-hatched concave mirror bringing two rays to a focus: a custom mirror (#368)."""

    def front_x(y: float) -> float:  # the concave face, opening to the left
        return 66 + (y - 50) ** 2 / 90

    def draw(ink: _Drawing) -> None:
        heights = range(14, 87, 4)
        face = [(front_x(y), float(y)) for y in heights]
        back = [(front_x(y) + 9, float(y)) for y in reversed(heights)]
        ink.shape(face + back, palette.TOOL_GLASS, width=2.6)
        for y in range(18, 84, 9):
            ink.stroke((front_x(y) + 9, y), (front_x(y) + 15, y + 5), width=2)
        for height in (30, 70):
            hit = (front_x(height), height)
            ink.stroke((6, height), hit, (24, 50), width=3.4, colour=palette.TOOL_RAY)
        ink.arrow(30, 30)
        ink.arrow(30, 70)

    return _tool_icon(draw, menu=with_menu_mark)


def scanner_icon() -> QIcon:
    """A pivoting mirror sweeping a fan of rays above its drive."""

    def draw(ink: _Drawing) -> None:
        ink.box(44, 56, 56, 72, palette.TOOL_WOOD)
        ink.box(32, 68, 68, 85, palette.TOOL_BRASS, hatch=True)
        ink.shape([(24, 66), (69, 21), (76, 28), (31, 73)], palette.TOOL_GLASS)
        ink.stroke((6, 46), (44, 46), colour=palette.TOOL_RAY, width=3.5)
        ink.arrow(27, 46)
        for x in (24, 44, 64):
            ink.stroke((44, 46), (x, 9), colour=palette.TOOL_RAY, width=3)
        ink.painter.translate(0, 2)
        ink.circle(7, palette.TOOL_LIGHT)
        ink.circle(2, palette.TOOL_INK)

    return _tool_icon(draw)


def optomech_icon() -> QIcon:
    """An optical cage cube with a threaded bore and four mounting holes."""

    def draw(ink: _Drawing) -> None:
        ink.shape([(14, 27), (34, 12), (88, 12), (68, 27)], palette.TOOL_LIGHT)
        ink.shape([(68, 27), (88, 12), (88, 67), (68, 82)], palette.TOOL_WOOD, hatch=True)
        ink.box(14, 27, 68, 82, palette.TOOL_BRASS)
        ink.painter.translate(-9, 4.5)
        ink.circle(17, palette.TOOL_HATCH)
        ink.circle(13, palette.TOOL_LIGHT, width=2)
        for x in (-19, 19):
            for y in (-19, 19):
                ink.painter.save()
                ink.painter.translate(x, y)
                ink.circle(2, palette.TOOL_INK, width=2)
                ink.painter.restore()

    return _tool_icon(draw)


def detector_icon() -> QIcon:
    """A gridded sensor in a pinned package."""

    def draw(ink: _Drawing) -> None:
        for x in range(32, 73, 12):
            ink.stroke((x, 17), (x, 83), width=4)
        ink.box(21, 26, 79, 74, palette.TOOL_BRASS, hatch=True)
        ink.box(31, 34, 69, 66, palette.TOOL_SENSOR)
        for x in (42, 58):
            ink.stroke((x, 35), (x, 65), width=1.6)
        ink.stroke((32, 50), (68, 50), width=1.6)

    return _tool_icon(draw)


def field_icon() -> QIcon:
    """Three parallel rays in the splash artwork's colours."""

    def draw(ink: _Drawing) -> None:
        for y, colour in zip(
            (42, 58, 74), (palette.TOOL_RAY, palette.TOOL_GREEN, palette.TOOL_BLUE), strict=True
        ):
            ink.stroke((20, y), (80, y - 16), width=3.6, colour=colour)
            ink.arrow(81, y - 16, -15, colour)

    return _tool_icon(draw)


def autofocus_icon(*, with_menu_mark: bool = True) -> QIcon:
    """A reticle: focus. The criterion is written beside it, not drawn on it."""

    def draw(ink: _Drawing) -> None:
        ink.circle(23)
        for angle in range(0, 360, 90):
            ink.stroke(_radial_point(13, angle), _radial_point(34, angle), width=3.4)
        ink.circle(6, palette.TOOL_RAY, width=1.5)

    return _tool_icon(draw, menu=with_menu_mark)


def focus_lock_icon() -> QIcon:
    """A small brass lock with a ray pair meeting at the focus on its face."""

    def lock(ink: _Drawing, closed: bool) -> None:
        painter = ink.painter
        x = 32 if closed else 53
        shackle = QPainterPath(QPointF(x, 49))
        shackle.lineTo(x, 29)
        shackle.cubicTo(x, 2, x + 36, 2, x + 36, 29)
        shackle.lineTo(x + 36, 49 if closed else 34)
        for colour, width in ((palette.TOOL_INK, 13), (palette.TOOL_LIGHT, 4)):
            painter.setPen(_pen(colour, width))
            painter.drawPath(shackle)
        painter.setPen(_pen(palette.TOOL_INK, 6))
        painter.setBrush(QColor(palette.TOOL_BRASS if closed else palette.TOOL_GLASS))
        painter.drawRoundedRect(QRectF(14, 46, 72, 47), 7, 7)
        ink.stroke((29, 58), (59, 70), (29, 82), width=6)
        ink.stroke((61, 57), (61, 82), width=7, colour=palette.TOOL_RAY)

    icon = _tool_icon(lambda ink: lock(ink, False))
    closed = _tool_icon(lambda ink: lock(ink, True))
    icon.addPixmap(closed.pixmap(closed.availableSizes()[0]), QIcon.Mode.Normal, QIcon.State.On)
    return icon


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


def _turn_arrow(painter: QPainter, centre: QPointF, radii: tuple[float, float]) -> None:
    """Most of an ellipse about ``centre``, ending in an arrowhead: a turn about an axis."""
    rect = QRectF(centre.x() - radii[0], centre.y() - radii[1], 2 * radii[0], 2 * radii[1])
    painter.drawArc(rect, 200 * 16, 290 * 16)  # Qt counts arcs in sixteenths of a degree
    end = math.radians(200 + 290)
    tip = QPointF(centre.x() + radii[0] * math.cos(end), centre.y() - radii[1] * math.sin(end))
    along = QPointF(-radii[0] * math.sin(end), -radii[1] * math.cos(end))  # anticlockwise
    length = math.hypot(along.x(), along.y())
    unit = QPointF(along.x() / length, along.y() / length)
    side = QPointF(-unit.y(), unit.x())
    painter.setBrush(QColor(palette.TEXT))
    painter.drawPolygon(
        _points(
            (tip.x() + 3.2 * unit.x(), tip.y() + 3.2 * unit.y()),
            (tip.x() - 2.4 * unit.x() + 2.6 * side.x(), tip.y() - 2.4 * unit.y() + 2.6 * side.y()),
            (tip.x() - 2.4 * unit.x() - 2.6 * side.x(), tip.y() - 2.4 * unit.y() - 2.6 * side.y()),
        )
    )
    painter.setBrush(Qt.BrushStyle.NoBrush)


def turn_about_beam_icon() -> QIcon:
    """A beam (an arrow left to right) with a turn about it: turn a cube about the light."""

    def draw(painter: QPainter) -> None:
        painter.setPen(_pen(palette.TOOL_RAY, 1.8))
        _line(painter, (9, 24), (39, 24))
        painter.setBrush(QColor(palette.TOOL_RAY))
        painter.drawPolygon(_points((40, 24), (35, 21.5), (35, 26.5)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(_pen(palette.TEXT, 1.5))
        _turn_arrow(painter, QPointF(23, 24), (5.5, 11.5))

    return QIcon(_medallion_pixmap(draw))


def turn_about_vertical_icon() -> QIcon:
    """An upright axis with a turn about it: turn a cube to face the light with another side."""

    def draw(painter: QPainter) -> None:
        painter.setPen(_pen(palette.TEXT, 1.8))
        _line(painter, (24, 9), (24, 39))
        painter.setPen(_pen(palette.TEXT, 1.5))
        _turn_arrow(painter, QPointF(24, 24), (12.5, 5.0))

    return QIcon(_medallion_pixmap(draw))


def delete_icon(size_px: int = 16) -> QIcon:
    """A small red cross, for a button that deletes what is selected (grey while disabled).

    Plain, not on a medallion: it sits in a corner of a list, as the list's own control.
    """
    return _cross_icon(DELETE_COLOUR, size_px)


def close_icon(size_px: int = 14) -> QIcon:
    """A small cross in the labels' ink, for a button that closes a panel."""
    return _cross_icon(palette.TEXT_SECONDARY, size_px)


def detach_icon(size_px: int = 14) -> QIcon:
    """An arrow leaving a box: put a view in a window of its own."""
    return _window_arrow_icon(((7, 7), (12, 2)), ((8, 2), (12, 2), (12, 6)), size_px)


def attach_icon(size_px: int = 14) -> QIcon:
    """An arrow coming into a box: put a view back."""
    return _window_arrow_icon(((12, 2), (7, 7)), ((7, 3), (7, 7), (11, 7)), size_px)


def _window_arrow_icon(
    shaft: tuple[_Point, _Point], head: tuple[_Point, _Point, _Point], size_px: int
) -> QIcon:
    """A box open at its top right corner with an arrow there, in ink on a 14-unit square."""
    pixmap = QPixmap(size_px * MEDALLION_OVERSAMPLING, size_px * MEDALLION_OVERSAMPLING)
    pixmap.setDevicePixelRatio(MEDALLION_OVERSAMPLING)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size_px / 14, size_px / 14)
    painter.setPen(_pen(palette.TEXT, 1.4))
    painter.drawPolyline(_points((5.5, 4), (2, 4), (2, 12), (10, 12), (10, 8.5)))
    _line(painter, *shaft)
    painter.drawPolyline(_points(*head))
    painter.end()
    return QIcon(pixmap)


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
