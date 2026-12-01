"""How lenses, apertures and fold mirrors are drawn on the side view: shape and drag handle.

``LensShape`` draws a lens (a glass body, or for a paraxial lens a line with arrowheads),
``ApertureShape`` an aperture (a blade each side of its opening) and ``MirrorShapeOnPlot`` a
fold mirror (its tilted face, at true angle and size, the path carrying straight on past it);
``shape_for`` picks one.
``ElementGraphics`` adds the invisible region by which an element on the bench is dragged.
``Placement`` holds the dashed "ghost" of elements being placed, before they are on the
bench. They are kept apart from ``raycrafter.gui.side_view``, which arranges them, to keep
that file a manageable size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QPainterPath, QPainterPathStroker, QTransform

from raycrafter import palette
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.plot_geometry import (
    NO_SIZE_PLANE_HALF_HEIGHT_MM,
    aperture_blade_mm,
    aperture_radius_mm,
    lens_surface_arcs,
    mirror_outline_mm,
    mirror_text,
)
from raycrafter.core.state import AnyElement, PlacedAperture, PlacedLens, PlacedMirror
from raycrafter.gui.style import colour_with_alpha, join_with_gaps

LENS_FILL_ALPHA = 70  # fill opacity (0-255) of a lens on the bench
GHOST_FILL_ALPHA = 35  # fill opacity of a lens being placed
PARAXIAL_LINE_WIDTH_PX = 3  # a paraxial lens is drawn as a line this thick
APERTURE_LINE_WIDTH_PX = 5  # an aperture's blades are drawn this thick
MIRROR_LINE_WIDTH_PX = 3.5  # the outline of a fold mirror's face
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
            # The front and back outlines drive the fill; the outline curve draws the shape.
            self.front_curve = pg.PlotCurveItem()
            self.back_curve = pg.PlotCurveItem()
            self.fill = pg.FillBetweenItem(self.front_curve, self.back_curve)
            self.items = [self.fill, self.outline]
        for item in self.items:
            plot_item.addItem(item)

    def draw(self, element: AnyElement, colour: str, dashed: bool = False) -> None:
        """Draw the lens body and outline at its current position and orientation.

        A dashed outline and fainter fill mark the ghost of a lens that is being placed.
        """
        assert isinstance(element, PlacedLens)
        line_style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
        if self.paraxial:
            self._draw_paraxial(element, colour, line_style)
            return

        edge_y, surface_arcs_z = lens_surface_arcs(element)

        # The glass body runs from the first surface to the last; internal cemented surfaces
        # are drawn as lines on top.
        front_z, back_z = surface_arcs_z[0], surface_arcs_z[-1]
        self.front_curve.setData(front_z, edge_y)
        self.back_curve.setData(back_z, edge_y)

        rim_segments_z = [[front_z[0], back_z[0]], [front_z[-1], back_z[-1]]]
        rim_segments_y = [[edge_y[0]] * 2, [edge_y[-1]] * 2]
        outline_z, outline_y = join_with_gaps(
            surface_arcs_z + rim_segments_z, [edge_y] * len(surface_arcs_z) + rim_segments_y
        )
        self.outline.setData(outline_z, outline_y)

        self.outline.setPen(pg.mkPen(colour, width=1.8, style=line_style))
        fill_alpha = GHOST_FILL_ALPHA if dashed else LENS_FILL_ALPHA
        self.fill.setBrush(pg.mkBrush(colour_with_alpha(colour, fill_alpha)))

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


class MirrorShapeOnPlot(ElementShape):
    """A fold mirror: the outline of its tilted face, as seen from the side.

    The face is drawn at its true angle and size; the light path is drawn straight on past it
    (the side view is unfolded), which the mirror's tag says (``side_view``).
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        super().__init__(plot_item)
        self.outline = pg.PlotCurveItem(connect="finite")
        self.items = [self.outline]
        plot_item.addItem(self.outline)

    def draw(self, element: AnyElement, colour: str, dashed: bool = False) -> None:
        """Draw the outline of the face at its true angle and size."""
        assert isinstance(element, PlacedMirror)
        outline_z, outline_y = mirror_outline_mm(element)
        self.outline.setData(outline_z, outline_y)
        style = Qt.PenStyle.DotLine if dashed else Qt.PenStyle.SolidLine
        pen = pg.mkPen(colour, width=MIRROR_LINE_WIDTH_PX, style=style)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        self.outline.setPen(pen)


def shape_for(plot_item: pg.PlotItem, element: AnyElement) -> ElementShape:
    """A new shape of the right kind for this element, on the plot."""
    if isinstance(element, PlacedAperture):
        return ApertureShape(plot_item)
    if isinstance(element, PlacedMirror):
        return MirrorShapeOnPlot(plot_item)
    return LensShape(plot_item, paraxial=element.is_paraxial)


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
    return element.semi_aperture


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
        path = stroker.createStroke(face).united(band)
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
            edge_line.setMovable(False)
        if isinstance(element, (PlacedAperture, PlacedMirror)):
            # An aperture or mirror against a lens must still be grabbable: its region lies
            # on top.
            self.region.setZValue(self.region.zValue() + 1)
        plot_item.addItem(self.region)

    def update(self, element: AnyElement, colour: str, selected: bool = False) -> None:
        """Redraw the element, with a glow if it is selected, and move its drag region to
        match."""
        self.shape.draw(element, colour)
        self._draw_glow(colour, selected)
        if element.thickness == 0.0:
            self.grab_margin_mm = paraxial_grab_margin_mm(self.plot_item)
        if isinstance(self.region, MirrorDragRegion):
            assert isinstance(element, PlacedMirror)
            self.region.set_grab_area(element, tuple(self.plot_item.vb.viewPixelSize()))
        self.region.blockSignals(True)
        self.region.setRegion(
            (element.z - self.grab_margin_mm, element.back_z + self.grab_margin_mm)
        )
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
        return float(self.region.getRegion()[0]) + self.grab_margin_mm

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
    fits : bool
        True if the lenses fit at the ghost's current position.
    """

    elements: list[AnyElement]
    ghosts: list[ElementShape] = field(default_factory=list)
    assembly_name: str | None = None
    fits: bool = False

    @property
    def name(self) -> str:
        """What the name tag shows: the part's name, or the element's."""
        first = self.elements[0]
        return self.assembly_name or (
            mirror_text(first) if isinstance(first, PlacedMirror) else first.name
        )

    @property
    def length_mm(self) -> float:
        """From the first front vertex to the last back vertex (mm)."""
        return self.elements[-1].back_z - self.elements[0].z

    def move_to(self, front_z: float) -> None:
        """Move the lenses together so that the first front vertex is at ``front_z`` (mm)."""
        shift = front_z - self.elements[0].z
        for element in self.elements:
            element.z += shift

    def draw(self) -> None:
        """Draw every ghost dashed, in blue where the lenses fit and red where they do not."""
        colour = ghost_colour(self)
        for element, ghost in zip(self.elements, self.ghosts):
            ghost.draw(element, colour, dashed=True)

    def set_visible(self, visible: bool) -> None:
        """Show or hide the ghosts."""
        for ghost in self.ghosts:
            ghost.set_visible(visible)

    def is_visible(self) -> bool:
        """True if the ghosts are drawn."""
        return self.ghosts[0].is_visible()

    def remove(self) -> None:
        """Take the ghosts off the plot."""
        for ghost in self.ghosts:
            ghost.remove()


def ghost_colour(placement: Placement) -> str:
    """Lens blue (dark for an aperture, steel for a fold mirror) where the new elements fit;
    red where they do not."""
    if not placement.fits:
        return palette.GHOST_BLOCKED
    if all(isinstance(element, PlacedAperture) for element in placement.elements):
        return palette.APERTURE
    if all(isinstance(element, PlacedMirror) for element in placement.elements):
        return palette.FOLD_MIRROR
    return palette.LENS
