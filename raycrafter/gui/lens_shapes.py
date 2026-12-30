"""How lenses, apertures, mirrors and obstructions are drawn on the side view: shape and drag
handle.

``LensShape`` draws a lens (a glass body, or for a paraxial lens a line with arrowheads),
``ApertureShape`` an aperture (a blade each side of its opening), ``MirrorShapeOnPlot`` a
fold mirror (its tilted face, at true angle and size, the path carrying straight on past it)
and ``ObstructionShapeOnPlot`` an obstruction (its body thick, its vanes thin); ``shape_for``
picks one.
``ElementGraphics`` adds the invisible region by which an element on the bench is dragged.
``Placement`` holds the dashed "ghost" of elements being placed, before they are on the
bench. They are kept apart from ``raycrafter.gui.side_view``, which arranges them, to keep
that file a manageable size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
)
from PyQt6.QtWidgets import QGraphicsPathItem

from raycrafter import palette
from raycrafter.core import obstructions
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.box_shells import BoxShell, box_shell
from raycrafter.core.cage_cube_drawing import cut_on_bench_mm, section_cut
from raycrafter.core.cage_cubes import NOTHING
from raycrafter.core.cylinders import side_section
from raycrafter.core.element_drawing import (
    ENGRAVING_ALPHA,
    OPENING_LINE_WIDTH_PX,
    STAMP_ALPHA,
    BoxStamp,
    aperture_blade_mm,
    aperture_radius_mm,
    element_stamp,
    engraved_trace,
    lens_outline,
    mirror_outline_mm,
    mirror_text,
    objective_shape,
    stamp_font_px,
)
from raycrafter.core.plot_geometry import NO_SIZE_PLANE_HALF_HEIGHT_MM
from raycrafter.core.section_view import Y_SECTION, drawn_element
from raycrafter.core.state import (
    AnyElement,
    Instrument,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.gui.ghost_shadow import GhostShadow
from raycrafter.gui.style import colour_with_alpha, join_with_gaps

LENS_FILL_ALPHA = 70  # fill opacity (0-255) of a lens on the bench
SHELL_FILL_ALPHA = 150  # of a black box's housing
CUT_OPEN_FILL_ALPHA = 90  # ... and of one whose lenses are drawn inside it
GLASS_IN_HOUSING_ALPHA = 70
GHOST_FILL_ALPHA = 35  # fill opacity of a lens being placed
METAL_FILL_ALPHA = (
    150  # fill opacity of a cage cube's cut metal (#450): brass, a little paper through
)
METAL_ENGRAVING_PITCH_PX = 4  # the line spacing of the wavy engraving across cut metal
FAINT_LINE_ALPHA = 110  # opacity (0-255) of what is behind the view's plane: a far plate rim
PARAXIAL_LINE_WIDTH_PX = 3  # a paraxial lens is drawn as a line this thick
APERTURE_LINE_WIDTH_PX = 5  # an aperture's blades are drawn this thick
MIRROR_LINE_WIDTH_PX = 3.5  # the outline of a fold mirror's face
OBSTRUCTION_LINE_WIDTH_PX = 5  # an obstruction's body, seen from the side
VANE_LINE_WIDTH_PX = 1.5  # its spider vanes, seen from the side
NO_SIZE_LINE_WIDTH_PX = 2.5  # the dashed plane of a back aperture with no size
PARAXIAL_ARROW_SIZE_PX = 11  # size of the arrowheads at each end of a paraxial lens
PARAXIAL_GRAB_HALF_WIDTH_PX = 5  # a paraxial lens can be hovered and dragged this far either side
SELECTION_GLOW_ALPHA = 45  # opacity (0-255) of the glow round the selected element
SELECTION_GLOW_EXTRA_WIDTH_PX = 5  # how much wider than the element's outline that glow is


class ElementShape:
    """The pyqtgraph items that draw one element (a lens or an aperture).

    On its own it is the ghost of an element being placed; ``ElementGraphics`` adds dragging
    for those on the bench. Subclasses set ``outline`` and ``items`` and give ``draw``.
    """

    outline: pg.PlotCurveItem
    items: list

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self.plot_item = plot_item

    def draw(self, element: AnyElement, colour: str, dashed: bool = False) -> None:
        """Draw the element where it is; dashed for the ghost of one being placed."""
        raise NotImplementedError

    def remove(self) -> None:
        """Take all of this element's items off the plot."""
        for item in self.items:
            self.plot_item.removeItem(item)

    def set_visible(self, visible: bool) -> None:
        """Show or hide the element."""
        for item in self.items:
            item.setVisible(visible)

    def is_visible(self) -> bool:
        """True if the element is drawn."""
        return self.outline.isVisible()

    def set_z_value(self, z_value: float) -> None:
        """Stacking order: items with a higher value are drawn on top."""
        for item in self.items:
            item.setZValue(z_value)


class StampLabel(pg.TextItem):
    """A black box's name, stamped across its middle in faint, big letters (``BoxStamp``).

    The text is in screen pixels, so it is scaled to the box's drawn size each time the box
    moves or the view zooms (``fit``), and hidden while the box is too small to read it.
    Under it goes the small ray trace that shows which side focuses (``engraved_trace``).
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        super().__init__("", anchor=(0.5, 0.5))
        self.plot_item = plot_item
        self.view_box = plot_item.vb
        self.stamp: BoxStamp | None = None
        self.allowed = True  # False while the lens is hidden
        self.colour = palette.TEXT
        self.setZValue(5)  # over the box's fill, under the tags
        plot_item.addItem(self, ignoreBounds=True)
        self.engraving = pg.PlotCurveItem(connect="finite")
        self.engraving.setZValue(5)
        plot_item.addItem(self.engraving, ignoreBounds=True)
        self.view_box.sigRangeChanged.connect(self.fit)
        self.view_box.sigResized.connect(self.fit)
        self.fit()

    def show_stamp(self, stamp: BoxStamp | None, colour: str) -> None:
        """Stamp this (None: nothing) in this colour, faint."""
        self.stamp = stamp
        self.colour = colour
        self.fit()

    def fit(self, *_args) -> None:
        """Place the text at the box's centre and size it to fit the box as drawn."""
        stamp = self.stamp
        if stamp is None or not self.allowed:
            self.setVisible(False)
            self.engraving.setVisible(False)
            return
        pixel_z, pixel_y = self.view_box.viewPixelSize()
        size = stamp_font_px(
            stamp.text,
            stamp.width_mm / pixel_z,
            stamp.height_mm / pixel_y,
            trace_below=stamp.focus_direction is not None,
        )
        self.setVisible(size is not None)
        if size is None:
            self.engraving.setVisible(False)
            return
        font = self.textItem.font()
        font.setPixelSize(max(1, round(size)))
        font.setBold(True)
        # The estimate of the text's width is rough: shrink to what is measured.
        measured = QFontMetricsF(font).horizontalAdvance(stamp.text)
        allowed = stamp.width_mm / pixel_z * 0.95
        if measured > allowed:
            font.setPixelSize(max(1, int(font.pixelSize() * allowed / measured)))
        self.setFont(font)
        self.setText(stamp.text, color=colour_with_alpha(self.colour, round(255 * STAMP_ALPHA)))
        self.setPos(stamp.z_mm, stamp.y_mm)
        trace = engraved_trace(stamp, font.pixelSize(), (pixel_z, pixel_y))
        self.engraving.setVisible(bool(trace))
        if trace:
            self.engraving.setData(*_joined(trace))
            ink = colour_with_alpha(self.colour, round(255 * ENGRAVING_ALPHA))
            self.engraving.setPen(pg.mkPen(ink, width=1.2))

    def remove(self) -> None:
        """Stop following the view, and take the label off the plot."""
        self.view_box.sigRangeChanged.disconnect(self.fit)
        self.view_box.sigResized.disconnect(self.fit)
        self.plot_item.removeItem(self.engraving)
        self.plot_item.removeItem(self)  # not only the view box's: the plot item lists it too


def hatch_pitch(gdd_fs2: float) -> int | None:
    """Pixel pitch for glass. The default doublet at 647 nm gives 9 and 6 px.

    A soft floor and ceiling keep weak glass visible and dense flint quiet.
    """
    if not math.isfinite(gdd_fs2):
        return None
    return round(5 + 8 / (1 + (min(abs(gdd_fs2), 2000) / 650) ** 4))


@lru_cache(maxsize=18)
def glass_hatch(pitch: int, reverse: bool) -> QBrush:
    """Mirror alternate pieces so adjacent hatching meets at right angles."""
    tile = QPixmap(pitch * 2, pitch * 2)
    tile.fill(Qt.GlobalColor.transparent)
    painter = QPainter(tile)
    painter.setPen(QPen(colour_with_alpha(palette.TOOL_HATCH, 94), 1.5))
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for offset in (-pitch, 0, pitch):
        painter.drawLine(-2, offset * 2 - 2, 2 * pitch + 2, 2 * (pitch + offset) + 2)
    painter.end()
    brush = QBrush(tile)
    brush.setTransform(QTransform.fromScale(-0.5 if reverse else 0.5, 0.5))
    return brush


class GlassFill(QGraphicsPathItem):
    """Keep hatch pitch in screen pixels and clip each pattern to its glass."""

    def __init__(self) -> None:
        super().__init__()
        self.bodies: list[QPainterPath] = []
        self.pitches: list[int | None] = []

    def paint(self, painter, option, widget=None) -> None:
        super().paint(painter, option, widget)
        if not self.pitches or len(self.pitches) != len(self.bodies):
            return
        transform = painter.worldTransform()
        painter.save()
        painter.setWorldTransform(QTransform())
        for index, (body, pitch) in enumerate(zip(self.bodies, self.pitches, strict=True)):
            if pitch is None:
                continue
            outline = transform.map(body)
            if outline.boundingRect().width() >= 4:
                painter.fillPath(outline, glass_hatch(pitch, reverse=bool(index % 2)))
        painter.restore()


class OpeningBlades(pg.PlotCurveItem):
    """The blades about the openings inside a lens (``LensOutline.blades``), such as an
    objective's back aperture, OPENING_LINE_WIDTH_PX wide on every screen.

    They are never dashed, on a ghost neither: they are short, and show which way round it is.
    A plot's pens count a screen's own pixels, which are half as wide on a high-density screen,
    so this one is widened by the screen's ratio as it is painted.
    """

    def __init__(self) -> None:
        super().__init__(connect="finite")

    def show_blades(self, blades: list[tuple[np.ndarray, np.ndarray]], colour) -> None:
        """Draw these (none: nothing) in this colour."""
        if not blades:
            self.setData([], [])
            return
        pen = pg.mkPen(colour, width=OPENING_LINE_WIDTH_PX)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)  # so that the opening is not drawn narrower
        self.setData(*_joined(blades), pen=pen)

    def paint(self, painter, option, widget) -> None:
        """Paint them as wide on this screen as on any other."""
        ratio = painter.device().devicePixelRatioF()
        self.opts["pen"].setWidthF(OPENING_LINE_WIDTH_PX * ratio)
        super().paint(painter, option, widget)


class LensShape(ElementShape):
    """The pyqtgraph items that draw a lens.

    A catalogue lens is a filled glass body with its outline. A paraxial lens is a thick
    vertical line with an arrowhead at each end: pointing outwards for a positive lens and
    inwards for a negative one.
    """

    def __init__(self, plot_item: pg.PlotItem, paraxial: bool = False) -> None:
        super().__init__(plot_item)
        self.paraxial = paraxial
        self.outline = pg.PlotCurveItem(connect="finite")

        if paraxial:
            self.arrowheads = pg.ScatterPlotItem(
                size=PARAXIAL_ARROW_SIZE_PX,
                pen=pg.mkPen(None),
                brush=pg.mkBrush(palette.PARAXIAL_ARROW),
            )
            self.items = [self.outline, self.arrowheads]
        else:
            # The fill is one path holding every glass body; the outline curve draws the lines.
            self.fill = GlassFill()
            self.fill.setPen(pg.mkPen(None))
            # The far rims of a plate tilted across the view (#425), faint and dashed.
            self.faint = pg.PlotCurveItem(connect="finite")
            self.band = QGraphicsPathItem()  # a painted ring on a black box's housing
            self.band.setPen(pg.mkPen(None))
            self.blades = OpeningBlades()
            self.items = [self.fill, self.band, self.faint, self.outline, self.blades]
        for item in self.items:
            plot_item.addItem(item)
        self.stamp: StampLabel | None = None  # made when a black box is drawn

    def draw(self, element: AnyElement, colour: str, dashed: bool = False) -> None:
        """Draw the lens body and outline at its current position and orientation.

        A dashed outline and fainter fill mark the ghost of a lens that is being placed.
        """
        assert isinstance(element, PlacedLens)
        line_style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
        if self.paraxial:
            self._draw_paraxial(element, colour, line_style)
            return

        shapes = lens_outline(element)
        shell = box_shell(element)
        if shell is not None:
            self._draw_shell(shell, shapes, line_style, ghost=dashed)
            self.blades.show_blades(shapes.blades, palette.TOOL_INK)
            self._draw_stamp(element, palette.TOOL_INK)
            return
        path = pg.arrayToQPath(*_joined(shapes.bodies), connect="finite")
        path.setFillRule(Qt.FillRule.WindingFill)
        self.fill.setPath(path)
        self.fill.bodies = []
        real_glass = not (dashed or element.is_black_box or element.is_objective)
        if real_glass:
            if (
                len(shapes.bodies) == 1
                and not element.is_tilted
                and all(
                    surface.semi_aperture_mm is None for surface in element.whole_glass().surfaces
                )
            ):
                # The standard outline combines cemented pieces. Split at its actual
                # surface arcs, skipping air gaps. The last two lines are the rims.
                for i, surface in enumerate(element.surfaces_in_use()[:-1]):
                    if surface.material_after != "air":
                        front, back = shapes.lines[i : i + 2]
                        x = np.concatenate((front[0], back[0][::-1]))
                        y = np.concatenate((front[1], back[1][::-1]))
                        self.fill.bodies.append(pg.arrayToQPath(x, y))
            else:
                self.fill.bodies = [pg.arrayToQPath(x, y) for x, y in shapes.bodies]
        self.outline.setData(*_joined(shapes.lines))
        if shapes.faint_lines:
            self.faint.setData(*_joined(shapes.faint_lines))
            faint_colour = colour_with_alpha(colour, FAINT_LINE_ALPHA)
            self.faint.setPen(pg.mkPen(faint_colour, width=1.2, style=Qt.PenStyle.DashLine))
        else:
            self.faint.setData([], [])

        self.outline.setPen(pg.mkPen(colour, width=1.8, style=line_style))
        fill_alpha = GHOST_FILL_ALPHA if dashed else LENS_FILL_ALPHA
        if real_glass and colour == palette.LENS:
            self.fill.setBrush(pg.mkBrush(colour_with_alpha(palette.TOOL_BRASS, 39)))
            self.outline.setPen(pg.mkPen(palette.TOOL_INK, width=1.35))
        else:
            self.fill.setBrush(pg.mkBrush(colour_with_alpha(colour, fill_alpha)))
        self.blades.show_blades(shapes.blades, self.outline.opts["pen"].color())
        self._draw_stamp(element, colour)

    def _draw_shell(self, shell: BoxShell, shapes, line_style, ghost: bool) -> None:
        """A black box that has its housing drawn: pale blue, shaded as a round thing is, in
        ink. A housing whose lenses are known is drawn fainter, as if cut open, with them
        inside it."""
        path = pg.arrayToQPath(*shell.silhouette, connect="all")
        self.fill.setPath(path)
        self.fill.bodies = []
        alpha = GHOST_FILL_ALPHA if ghost else SHELL_FILL_ALPHA
        if shell.is_cut_open and not ghost:
            alpha = CUT_OPEN_FILL_ALPHA
        # In plot coordinates, so it follows the zoom: light from above, dark at both edges.
        shade = QLinearGradient(0.0, shell.radius_mm, 0.0, -shell.radius_mm)
        light, plain, edge = palette.SHELL_TINTS[shell.tint]
        for place, colour in ((0.0, edge), (0.3, light), (0.65, plain), (1.0, edge)):
            shade.setColorAt(place, colour_with_alpha(colour, alpha))
        self.fill.setBrush(QBrush(shade))
        band_path = QPainterPath()
        for z, y in shell.bands:
            band_path.addPath(pg.arrayToQPath(z, y, connect="all"))
        self.band.setPath(band_path)
        self.band.setBrush(pg.mkBrush(colour_with_alpha(palette.SHELL_BAND, alpha)))
        lines = [shell.silhouette]
        faint_lines = list(shell.details)
        if shell.is_cut_open:
            for z, y in shapes.bodies:
                band_path.addPath(pg.arrayToQPath(z, y, connect="all"))
            self.band.setPath(band_path)
            self.band.setBrush(
                pg.mkBrush(colour_with_alpha(palette.TOOL_BRASS, GLASS_IN_HOUSING_ALPHA))
            )
            lines, faint_lines = [shell.silhouette, *shapes.lines], []
        self.outline.setData(*_joined(lines))
        self.outline.setPen(pg.mkPen(palette.TOOL_INK, width=1.35, style=line_style))
        self.faint.setData(*(_joined(faint_lines) if faint_lines else ([], [])))
        self.faint.setPen(pg.mkPen(colour_with_alpha(palette.TOOL_INK, FAINT_LINE_ALPHA), width=1))

    def _draw_stamp(self, element: PlacedLens, colour: str) -> None:
        """The name across a black box, objective or cylinder."""
        stamp = element_stamp(element)
        if stamp is not None and self.stamp is None:  # no cost to any other lens
            self.stamp = StampLabel(self.plot_item)
            self.stamp.allowed = self.is_visible()  # e.g. a ghost not yet shown
        if self.stamp is not None:
            self.stamp.show_stamp(stamp, colour)

    def remove(self) -> None:
        """Take the lens and its stamp off the plot."""
        super().remove()
        if self.stamp is not None:
            self.stamp.remove()

    def set_visible(self, visible: bool) -> None:
        """Show or hide the lens (its stamp only if it has one to show)."""
        super().set_visible(visible)
        if self.stamp is not None:
            self.stamp.allowed = visible
            self.stamp.fit()

    def _draw_paraxial(self, lens: PlacedLens, colour: str, line_style: Qt.PenStyle) -> None:
        """A vertical line the height of the lens, with an arrowhead at the top and bottom."""
        half_height = lens.semi_aperture
        self.outline.setData([lens.z, lens.z], [-half_height, half_height])
        self.outline.setPen(pg.mkPen(colour, width=PARAXIAL_LINE_WIDTH_PX, style=line_style))

        # pyqtgraph's "t1" is a triangle pointing up and "t" one pointing down.
        top_symbol, bottom_symbol = ("t", "t1") if lens.is_negative else ("t1", "t")
        self.arrowheads.setData(
            x=[lens.z, lens.z], y=[half_height, -half_height], symbol=[top_symbol, bottom_symbol]
        )


def _joined(pieces: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Several (z, y) pieces as one pair of arrays, with a gap (NaN) between pieces."""
    return join_with_gaps([z for z, _y in pieces], [y for _z, y in pieces])


class ApertureShape(ElementShape):
    """An aperture: a thick blade from each edge of its opening outwards. A back aperture
    with no size is instead a dashed line of fixed height (#138).

    Attributes
    ----------
    open_diameter_mm : float
        The diameter drawn while the aperture is open, which follows the rays.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        super().__init__(plot_item)
        self.open_diameter_mm = DEFAULT_OPEN_DIAMETER_MM
        self.outline = pg.PlotCurveItem(connect="finite")
        self.items = [self.outline]
        plot_item.addItem(self.outline)

    def draw(self, element: AnyElement, colour: str, dashed: bool = False) -> None:
        """Draw the two blades about the opening, or the plane of a back aperture with no
        size."""
        assert isinstance(element, PlacedAperture)
        if has_no_size(element):
            reach = NO_SIZE_PLANE_HALF_HEIGHT_MM
            self.outline.setData([element.z, element.z], [-reach, reach])
            line_style = Qt.PenStyle.DotLine if dashed else Qt.PenStyle.DashLine
            self.outline.setPen(pg.mkPen(colour, width=NO_SIZE_LINE_WIDTH_PX, style=line_style))
            return
        inner, outer = aperture_blade_mm(aperture_radius_mm(element, self.open_diameter_mm))
        self.outline.setData(
            [element.z, element.z, np.nan, element.z, element.z],
            [inner, outer, np.nan, -inner, -outer],
        )
        pen = pg.mkPen(colour, width=APERTURE_LINE_WIDTH_PX)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)  # so that the opening is not drawn narrower
        if dashed:
            pen.setStyle(Qt.PenStyle.DotLine)
        self.outline.setPen(pen)


# The engraving's wave: its wavelength and its height, in line spacings.
ENGRAVING_WAVELENGTH = 2.6
ENGRAVING_AMPLITUDE = 0.28


@lru_cache(maxsize=2)
def engraving_brush(pitch: int) -> QBrush:
    """Fine wavy engraving across a cut metal face, as the instrument sketches draw it:
    horizontal lines ``pitch`` pixels apart, each a sine wave."""
    wavelength = round(ENGRAVING_WAVELENGTH * pitch * 2)  # whole pixels, so the tile repeats
    tile = QPixmap(wavelength, pitch)
    tile.fill(Qt.GlobalColor.transparent)
    painter = QPainter(tile)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(colour_with_alpha(palette.TOOL_HATCH, 150), 0.65))
    samples = np.linspace(0.0, wavelength, 4 * wavelength + 1)
    heights = ENGRAVING_AMPLITUDE * pitch * np.sin(2.0 * np.pi * samples / wavelength)
    # A line a pitch above and below too, so that a wave leaving the tile enters its neighbour.
    for line in (-pitch, 0, pitch):
        painter.drawPolyline(
            QPolygonF([QPointF(x, 0.5 * pitch + line + h) for x, h in zip(samples, heights)])
        )
    painter.end()
    return QBrush(tile)


class MetalFill(QGraphicsPathItem):
    """A cut metal face: brass, engraved at a pitch fixed in screen pixels."""

    def paint(self, painter, option, widget=None) -> None:
        # Not antialiased, or a faint seam shows where a cube's unfolded halves meet; the
        # ink outline smooths the edges.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        super().paint(painter, option, widget)
        outline = painter.worldTransform().map(self.path())
        painter.save()
        painter.setWorldTransform(QTransform())
        painter.fillPath(outline, engraving_brush(METAL_ENGRAVING_PITCH_PX))
        painter.restore()


class CubeSectionShape(ElementShape):
    """A cage cube (#450), drawn by its front section: the cube cut through its centre by the
    view's plane (``cage_cube_drawing.section_cut``), its metal brass and engraved, outlined
    in ink. The back section draws nothing: the cube is drawn once."""

    def __init__(self, plot_item: pg.PlotItem) -> None:
        super().__init__(plot_item)
        self.footprint = QGraphicsPathItem()  # the cube's base, a light fill under the metal
        self.footprint.setZValue(-10)
        self.fill = MetalFill()
        self.fill.setPen(pg.mkPen(None))
        self.outline = pg.PlotCurveItem(connect="finite")
        self.items = [self.footprint, self.fill, self.outline]
        for item in self.items:
            plot_item.addItem(item)

    def draw(self, element: AnyElement, colour: str, dashed: bool = False) -> None:
        """Draw the cube's cut, or nothing for its back section."""
        assert isinstance(element, PlacedCubeSection)
        cut = section_cut(element)
        if cut is None:
            self.fill.setPath(QPainterPath())
            self.outline.setData([], [])
            self.footprint.setPath(QPainterPath())
            return
        base = QPainterPath()
        base.addPolygon(QPolygonF([QPointF(z, y) for z, y in cut.footprint()]))
        self.footprint.setPath(base)
        grey = QColor(palette.CUBE_FOOTPRINT)
        self.footprint.setPen(pg.mkPen(grey, width=1.0, cosmetic=True))
        fill = QColor(grey)
        fill.setAlphaF(palette.CUBE_FOOTPRINT_FILL_ALPHA * (0.4 if dashed else 1.0))
        self.footprint.setBrush(fill)
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)  # a ring inside another is a hole
        for ring in cut.rings:
            path.addPolygon(QPolygonF([QPointF(z, y) for z, y in ring]))
            path.closeSubpath()
        self.fill.setPath(path)
        alpha = GHOST_FILL_ALPHA if dashed else METAL_FILL_ALPHA
        self.fill.setBrush(pg.mkBrush(colour_with_alpha(palette.TOOL_BRASS, alpha)))
        self.outline.setData(*_joined([(edge[:, 0], edge[:, 1]) for edge in cut.edges]))
        # Ink, as the sketches; the element's colour while it is hovered, blocked or placed.
        ink = colour in (palette.ASSEMBLY, palette.LENS)
        line_style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
        self.outline.setPen(
            pg.mkPen(palette.TOOL_INK if ink else colour, width=1.1, style=line_style)
        )


class MirrorShapeOnPlot(ElementShape):
    """A fold mirror: the outline of its tilted face, as seen from the side.

    The face is drawn at its true angle and size; the light path is drawn straight on past it
    (the side view is unfolded), which the mirror's tag says (``side_view``).

    Attributes
    ----------
    hole_mm : float
        The radius of its central hole (``fold_mirrors.hole_radius_mm``), left open.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        super().__init__(plot_item)
        self.hole_mm = 0.0
        self.outline = pg.PlotCurveItem(connect="finite")
        self.items = [self.outline]
        plot_item.addItem(self.outline)

    def draw(self, element: AnyElement, colour: str, dashed: bool = False) -> None:
        """Draw the outline of the face at its true angle and size."""
        assert isinstance(element, PlacedMirror)
        outline_z, outline_y = mirror_outline_mm(element, self.hole_mm)
        self.outline.setData(outline_z, outline_y)
        style = Qt.PenStyle.DotLine if dashed else Qt.PenStyle.SolidLine
        pen = pg.mkPen(colour, width=MIRROR_LINE_WIDTH_PX, style=style)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        self.outline.setPen(pen)


class ObstructionShapeOnPlot(ElementShape):
    """An obstruction (#374) seen from the side: its body a thick line over the height it
    covers, its vanes a thin one over theirs (``element_drawing.obstruction_lines_mm``). With no
    body the vanes are the outline, which the selection glows round.

    Attributes
    ----------
    reach_mm : float
        How far from the axis the vanes are drawn (``obstructions.drawn_reach_mm``).
    is_hole : bool
        True if it is a mirror's hole (``fold_mirrors.is_mirror_hole``): nothing is drawn.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        super().__init__(plot_item)
        self.reach_mm = obstructions.MINIMUM_REACH_MM
        self.is_hole = False
        self.outline = pg.PlotCurveItem(connect="finite")
        self.vanes = pg.PlotCurveItem(connect="finite")
        self.items = [self.vanes, self.outline]
        for item in self.items:
            plot_item.addItem(item)

    def draw(self, element: AnyElement, colour: str, dashed: bool = False) -> None:
        """Draw the body and the vanes at the obstruction's z."""
        assert isinstance(element, PlacedObstruction)
        if self.is_hole:
            self.outline.setData([], [])
            self.vanes.setData([], [])
            return
        body, vanes = obstructions.side_profile_mm(element, self.reach_mm)
        z = [element.z, element.z]
        style = Qt.PenStyle.DotLine if dashed else Qt.PenStyle.SolidLine
        thick = pg.mkPen(colour, width=OBSTRUCTION_LINE_WIDTH_PX, style=style)
        thin = pg.mkPen(colour, width=VANE_LINE_WIDTH_PX, style=style)
        for pen in (thick, thin):
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        if body is None:
            self.outline.setData(z, list(vanes) if vanes is not None else [0.0, 0.0], pen=thin)
            self.vanes.setData([], [])
            return
        self.outline.setData(z, list(body), pen=thick)
        self.vanes.setData(z if vanes is not None else [], list(vanes or ()), pen=thin)


def shape_for(plot_item: pg.PlotItem, element: AnyElement) -> ElementShape:
    """A new shape of the right kind for this element, on the plot."""
    if isinstance(element, PlacedCubeSection):
        return CubeSectionShape(plot_item)
    if isinstance(element, PlacedObstruction):
        return ObstructionShapeOnPlot(plot_item)
    if isinstance(element, PlacedAperture):
        return ApertureShape(plot_item)
    if isinstance(element, PlacedMirror):
        return MirrorShapeOnPlot(plot_item)
    return LensShape(plot_item, paraxial=element.is_ideal_thin_lens)


def drawn_half_height_mm(
    element: AnyElement, open_diameter_mm: float = DEFAULT_OPEN_DIAMETER_MM
) -> float:
    """How far above the axis an element is drawn (mm)."""
    if has_no_size(element):
        return NO_SIZE_PLANE_HALF_HEIGHT_MM
    if isinstance(element, PlacedAperture):
        return aperture_blade_mm(aperture_radius_mm(element, open_diameter_mm))[1]
    if isinstance(element, PlacedMirror):
        return float(np.abs(mirror_outline_mm(element)[1]).max())
    if isinstance(element, PlacedObstruction):
        body, vanes = obstructions.side_profile_mm(element, obstructions.MINIMUM_REACH_MM)
        return max(abs(value) for value in (*(body or ()), *(vanes or ()), 1.0))
    if isinstance(element, PlacedCubeSection):
        rings = cut_on_bench_mm(
            element.part_number, element.entry_face, element.roll, NOTHING, 0.0
        ).rings
        return max((float(np.abs(ring[:, 1]).max()) for ring in rings), default=1.0)
    if isinstance(element, PlacedLens) and element.is_objective:
        return objective_shape(element).barrel_radius
    if isinstance(element, PlacedLens) and (shell := box_shell(element)) is not None:
        return shell.radius_mm
    if isinstance(element, PlacedLens) and element.rectangle_mm is not None:
        return side_section(
            element
        ).outside_semi_diameter_mm  # a turned rectangle, cut by y-z (#365)
    return element.outside_semi_diameter_mm


def drawn_extent_z(element: AnyElement) -> tuple[float, float]:
    """The front and back of what is drawn of an element along z (mm).

    That is its front and back vertex, except for a datasheet objective: its principal plane
    is a point inside a body that reaches out to its front face and back aperture (#355).
    """
    if isinstance(element, PlacedLens) and element.is_objective:
        shape = objective_shape(element)
        return shape.front_z, shape.back_z
    if isinstance(element, PlacedLens) and (shell := box_shell(element)) is not None:
        return shell.front_z, shell.back_z
    return element.z, element.back_z


def distance_to_outline_px(
    outline_z: np.ndarray,
    outline_y: np.ndarray,
    point: QPointF,
    mm_per_pixel: tuple[float, float],
) -> float:
    """How far (screen pixels) a point is from the nearest part of a polyline in the plot.

    ``mm_per_pixel`` is the plot's scale along z and along y.
    """
    scale_z, scale_y = mm_per_pixel
    start = np.column_stack([outline_z[:-1] / scale_z, outline_y[:-1] / scale_y])
    stride = np.column_stack([np.diff(outline_z) / scale_z, np.diff(outline_y) / scale_y])
    offset = np.array([point.x() / scale_z, point.y() / scale_y]) - start
    length_squared = np.maximum(np.sum(stride**2, axis=1), 1e-12)
    along = np.clip(np.sum(offset * stride, axis=1) / length_squared, 0.0, 1.0)
    return float(np.min(np.hypot(*(offset - along[:, None] * stride).T)))


def mirror_is_at(mirror: PlacedMirror, point: QPointF, mm_per_pixel: tuple[float, float]) -> bool:
    """True if a point (z, y in mm) is on the band round a fold mirror's z, up to its height, or
    near its drawn outline. Away from those, a lens behind its tilted face is picked instead."""
    outline_z, outline_y = mirror_outline_mm(mirror)
    reach_z = PARAXIAL_GRAB_HALF_WIDTH_PX * mm_per_pixel[0]
    in_band = abs(point.x() - mirror.z) <= reach_z and abs(point.y()) <= np.abs(outline_y).max()
    near_outline = (
        distance_to_outline_px(outline_z, outline_y, point, mm_per_pixel)
        <= PARAXIAL_GRAB_HALF_WIDTH_PX
    )
    return bool(in_band or near_outline)


class MirrorDragRegion(pg.LinearRegionItem):
    """The drag region of a fold mirror: the band round its z, and the neighbourhood of its
    drawn face, rather than the whole height of the plot.

    Its face reaches well to either side of z, so a band round z alone could not be taken hold
    of at the ends of the face; and the whole height would take hold of a lens behind it.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.grab_path = QPainterPath()

    def set_grab_area(self, mirror: PlacedMirror, mm_per_pixel: tuple[float, float]) -> None:
        """Take hold of the mirror's band and face (see ``mirror_is_at``)."""
        outline_z, outline_y = mirror_outline_mm(mirror)
        reach_z = PARAXIAL_GRAB_HALF_WIDTH_PX * mm_per_pixel[0]
        # Stroked in z-sized units, in which a pixel is the same either way, then squeezed back.
        shape_ratio = mm_per_pixel[1] / mm_per_pixel[0]
        stroker = QPainterPathStroker()
        stroker.setWidth(2.0 * reach_z)
        face = QPainterPath(QPointF(outline_z[0], outline_y[0] / shape_ratio))
        for z, y in zip(outline_z[1:], outline_y[1:]):
            face.lineTo(QPointF(z, y / shape_ratio))
        half_height = float(np.abs(outline_y).max())
        band = QPainterPath()
        band.addRect(
            QRectF(
                mirror.z - reach_z,
                -half_height / shape_ratio,
                2 * reach_z,
                2 * half_height / shape_ratio,
            )
        )
        path = band
        if np.ptp(outline_z) > mm_per_pixel[0]:
            path = stroker.createStroke(face).united(band)
        # else a flat mirror seen edge on (one that sends the light back): the band is all of it, and
        # Qt lost most of the area in uniting it with the stroke of a line that doubles back (#592)
        self.prepareGeometryChange()
        self.grab_path = QTransform.fromScale(1.0, shape_ratio).map(path)

    def shape(self) -> QPainterPath:
        """Where the pointer takes hold: the band and the face, not the whole region."""
        return self.grab_path

    def boundingRect(self) -> QRectF:
        """Round the area to take hold of (Qt looks for items by this before their shape)."""
        return self.grab_path.boundingRect()


class ElementGraphics:
    """An element on the bench: its shape, the glow that marks it as selected, and an
    invisible region that lets it be dragged.

    The region spans the element from front to back vertex. A paraxial lens and an aperture
    have no thickness, so their region is widened by ``grab_margin_mm`` on each side to give
    the pointer something to hold.
    """

    def __init__(self, plot_item: pg.PlotItem, element: AnyElement) -> None:
        self.plot_item = plot_item
        self.shape = shape_for(plot_item, element)
        self.grab_margin_mm = 0.0
        self.drawn_element: AnyElement | None = None  # as last drawn
        self.front_offset_mm = 0.0  # from the drawn front to the element's z (an objective)
        # Not antialiased: wide antialiased lines are slow to paint, and this one is faint.
        self.glow = pg.PlotCurveItem(connect="finite", antialias=False)
        self.glow.setZValue(-1)  # under the element's own outline
        plot_item.addItem(self.glow)

        # The region is invisible; it only provides whole-element dragging along z. pyqtgraph
        # derives a hover brush from the normal one, and with a transparent brush that came
        # out solid black, so the hover brush is set explicitly (also transparent; the
        # hovered element itself turns darker instead).
        transparent = pg.mkBrush(0, 0, 0, 0)
        region_class = (
            MirrorDragRegion if isinstance(element, PlacedMirror) else pg.LinearRegionItem
        )
        self.region = region_class(values=(0, 1), movable=True, brush=transparent)
        self.region.setHoverBrush(transparent)
        for edge_line in self.region.lines:
            edge_line.setPen(pg.mkPen(None))
            edge_line.setHoverPen(pg.mkPen(None))  # pyqtgraph's own is red (#287)
        self.set_movable(True)
        if isinstance(element, (PlacedAperture, PlacedMirror, PlacedObstruction)):
            # An aperture, mirror or obstruction against a lens must still be grabbable: its
            # region lies on top.
            self.region.setZValue(self.region.zValue() + 1)
        plot_item.addItem(self.region)

    def set_movable(self, movable: bool) -> None:
        """Let the element be dragged (or not). The region's edge lines never move on their
        own: ``setMovable`` on the region would make them movable too, and they would then
        show pyqtgraph's red hover line on either side of the element and take its clicks
        (#287)."""
        self.region.setMovable(movable)
        for edge_line in self.region.lines:
            edge_line.setMovable(False)

    def update(
        self, element: AnyElement, colour: str, selected: bool = False, met_again: bool = False
    ) -> None:
        """Redraw the element, with a glow if it is selected, and move its drag region to
        match. One the light meets again on its way back (#588) is dashed, but
        for the thick strokes of apertures and mirrors, which dashes break up."""
        dashed = met_again and isinstance(element, (PlacedLens, PlacedCubeSection))
        self.shape.draw(element, colour, dashed=dashed)
        self._draw_glow(colour, selected)
        self.drawn_element = element
        self.place_drag_region()

    def place_drag_region(self) -> None:
        """Fit the drag region to the element again: the margin of a thin one is in pixels."""
        element = self.drawn_element
        if element is None:
            return
        front_z, back_z = drawn_extent_z(element)
        self.front_offset_mm = element.z - front_z  # nonzero for an objective
        if element.thickness == 0.0 and not (
            isinstance(element, PlacedLens) and element.is_objective
        ):
            self.grab_margin_mm = paraxial_grab_margin_mm(self.plot_item)
        if isinstance(self.region, MirrorDragRegion):
            assert isinstance(element, PlacedMirror)
            self.region.set_grab_area(element, tuple(self.plot_item.vb.viewPixelSize()))
        self.region.blockSignals(True)
        self.region.setRegion((front_z - self.grab_margin_mm, back_z + self.grab_margin_mm))
        self.region.blockSignals(False)

    def _draw_glow(self, colour: str, selected: bool) -> None:
        """A wide, faint line along the element's outline, shown while it is selected."""
        self.glow.setVisible(selected)
        if not selected:
            return
        outline_z, outline_y = self.shape.outline.getData()
        width = self.shape.outline.opts["pen"].widthF() + SELECTION_GLOW_EXTRA_WIDTH_PX
        pen = pg.mkPen(colour_with_alpha(colour, SELECTION_GLOW_ALPHA), width=width)
        self.glow.setData(outline_z, outline_y, pen=pen)

    def requested_front_z(self) -> float:
        """Where the user has dragged the element's front vertex to (mm)."""
        return float(self.region.getRegion()[0]) + self.grab_margin_mm + self.front_offset_mm

    def remove(self) -> None:
        """Take the element, its glow and its drag region off the plot."""
        self.shape.remove()
        self.plot_item.removeItem(self.glow)
        self.plot_item.removeItem(self.region)


def paraxial_grab_margin_mm(plot_item: pg.PlotItem) -> float:
    """How far either side of a paraxial lens or aperture (mm) the pointer can be and still
    hold it."""
    mm_per_pixel = plot_item.vb.viewPixelSize()[0]
    return PARAXIAL_GRAB_HALF_WIDTH_PX * mm_per_pixel


@dataclass
class Placement:
    """New elements following the pointer, waiting for a click to be put on the bench.

    They are one lens, aperture or fold mirror, or the elements of a user part, which are placed together
    as one assembly.

    Attributes
    ----------
    elements : list of PlacedLens, PlacedAperture or PlacedMirror
        The new elements (not yet in the model); their z is kept at the ghost's position.
    ghosts : list of ElementShape
        Their dashed outlines on the plot, one per element.
    assembly_name : str or None
        For a user part, its name, which the new assembly is given.
    instrument : Instrument or None
        For a user part saved from a live instrument, its recipe: the elements go on as that
        instrument (#398).
    is_collimated_when_placed : bool
        True for a part that is focused, once placed, for the beam that meets it (a beam expander,
        ``core.part_focus``).
    fits : bool
        True if the lenses fit at the ghost's current position.
    met_again : list of ElementShape
        The outlines of the same elements on the way back of a return pass (#588), in the order the
        light meets them; not drawn where they are met once.
    note : str
        What the name tag adds: that they are met twice, or why they cannot go there.
    shadow : GhostShadow or None
        The shadow under the ghosts, which makes them look lifted off the bench.
    section : str
        The section the side view shows (``core.section_view``), which the ghosts are drawn in.
    pointer : QPointF or None
        Where the pointer last had the ghosts (scene coordinates).
    """

    elements: list[AnyElement]
    ghosts: list[ElementShape] = field(default_factory=list)
    assembly_name: str | None = None
    instrument: Instrument | None = None
    is_collimated_when_placed: bool = False
    fits: bool = False
    met_again: list[ElementShape] = field(default_factory=list)
    note: str = ""
    shadow: GhostShadow | None = None
    section: str = Y_SECTION
    pointer: QPointF | None = None

    @property
    def name(self) -> str:
        """What the name tag shows: the part's name, or the element's; or why it cannot go there."""
        if self.note and not self.fits:
            return self.note
        first = self.elements[0]
        name = self.assembly_name or (
            mirror_text(first) if isinstance(first, PlacedMirror) else first.name
        )
        return f"{name} \u00b7 {self.note}" if self.note else name

    @property
    def length_mm(self) -> float:
        """From the first front vertex to the last back vertex (mm)."""
        return self.elements[-1].back_z - self.elements[0].z

    def move_to(self, front_z: float) -> None:
        """Move the lenses together so that the first front vertex is at ``front_z`` (mm)."""
        shift = front_z - self.elements[0].z
        for element in self.elements:
            element.z += shift

    def drawn_elements(self) -> list[AnyElement]:
        """The new elements as the side view draws them in its section."""
        return [drawn_element(element, self.section) for element in self.elements]

    def draw(self) -> None:
        """Draw every ghost dashed, in blue where the lenses fit and red where they do not."""
        colour = ghost_colour(self)
        for element, ghost in zip(self.drawn_elements(), self.ghosts):
            ghost.draw(element, colour, dashed=True)
        if self.shadow is not None:
            self.shadow.follow(self.ghosts)

    def draw_met_again(self, twins: list[AnyElement]) -> None:
        """Draw the same elements where the light would meet them again; none if it would not."""
        for shape in self.met_again:
            shape.set_visible(bool(twins))
        for element, shape in zip(twins, self.met_again):
            shape.draw(drawn_element(element, self.section), ghost_colour(self), dashed=True)

    def set_visible(self, visible: bool) -> None:
        """Show or hide the ghosts (those on the way back are shown by ``draw_met_again``)."""
        for ghost in self.ghosts:
            ghost.set_visible(visible)
        if not visible:
            for shape in self.met_again:
                shape.set_visible(False)
        if self.shadow is not None:
            self.shadow.set_visible(visible)

    def is_visible(self) -> bool:
        """True if the ghosts are drawn."""
        return self.ghosts[0].is_visible()

    def remove(self) -> None:
        """Take the ghosts off the plot."""
        for ghost in (*self.ghosts, *self.met_again):
            ghost.remove()
        if self.shadow is not None:
            self.shadow.remove()


def ghost_colour(placement: Placement) -> str:
    """Lens blue (dark for an aperture, steel for a fold mirror, near black for an obstruction)
    where the new elements fit;
    red where they do not."""
    if not placement.fits:
        return palette.GHOST_BLOCKED
    if all(isinstance(element, PlacedAperture) for element in placement.elements):
        return palette.APERTURE
    if all(isinstance(element, PlacedMirror) for element in placement.elements):
        return palette.FOLD_MIRROR
    if all(isinstance(element, PlacedObstruction) for element in placement.elements):
        return palette.OBSTRUCTION
    return palette.LENS
