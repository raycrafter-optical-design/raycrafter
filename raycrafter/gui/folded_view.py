"""The side view drawn folded, for looking at only (View > Folded side view, #156; the Fold
button, #498).

``FoldedViewSwitch`` holds the menu item and puts the folded view in the side view's place.

``FoldedSideView`` shows a design with fold mirrors as it would sit on the table: the path
turns at each mirror. The geometry is ``raycrafter.core.folded_drawing``'s. It draws what the
straight side view draws (lenses, apertures, mirrors, rays, axis, source and image planes,
detector) in the same colours, taken from the side view so the two always agree; it hatches the
back of each mirror and tags the image plane and a return mirror (``folded_tags``). Nothing
in it can be dragged or clicked: the bench is edited in the straight view, and the window
switches back to it when an editing tool is chosen (``ToolActions.choose_tool``).

The plot keeps equal scales on both axes, as a folded path must (the straight view stretches
the height). A fold that turns the light out of the plane of the view cannot be drawn: a note
says so in place of the drawing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QPainterPath
from PyQt6.QtWidgets import QGraphicsPathItem, QLabel, QMenu, QStackedWidget

from raycrafter import palette
from raycrafter.core.analysis import FastTrace
from raycrafter.core.cube_ways import CubeWaysDrawing, cube_ways, ways_drawing
from raycrafter.core.fold_path import is_folded, legs
from raycrafter.core.folded_drawing import FoldedDrawing, Polyline, folded_drawing
from raycrafter.core.section_view import drawn_paths
from raycrafter.gui.cube_ways_marks import CubeWaysMarks
from raycrafter.gui.focus_guide_lines import FocusGuideLines
from raycrafter.gui.folded_tags import IMAGE_TAG_FALLBACK, FoldedTags, MirrorBack
from raycrafter.gui.lens_shapes import (
    APERTURE_LINE_WIDTH_PX,
    LENS_FILL_ALPHA,
    MIRROR_LINE_WIDTH_PX,
    NO_SIZE_LINE_WIDTH_PX,
    OBSTRUCTION_LINE_WIDTH_PX,
    PARAXIAL_LINE_WIDTH_PX,
    VANE_LINE_WIDTH_PX,
    MetalFill,
    OpeningBlades,
    StampLabel,
)
from raycrafter.gui.mirror_graphics import LINE_WIDTH_PX as MIRROR_SWING_LINE_WIDTH_PX
from raycrafter.gui.style import colour_with_alpha, join_with_gaps, style_plot

FIT_PADDING = 0.06  # room round the design, as a fraction of its size
OUT_OF_PLANE_NOTE = (
    "A fold mirror turns the light out of the plane of this view, so it cannot be drawn "
    "folded here. The 3D button shows it in space."
)
# Pen widths (px) of what the straight view draws with an InfiniteLine or its own items.
PLANE_LINE_WIDTH_PX = 2
IMAGE_LINE_WIDTH_PX = 3
DETECTOR_LINE_WIDTH_PX = 6
HOUSING_LINE_WIDTH_PX = 1.5  # a named detector's housing
SWING_LINE_WIDTH_PX = MIRROR_SWING_LINE_WIDTH_PX  # a scanning mirror at the ends of its scan


def _joined(pieces: list[Polyline]) -> tuple:
    """Several polylines as one pair of arrays, with a gap (NaN) between pieces."""
    return join_with_gaps([h for h, _v in pieces], [v for _h, v in pieces])


def _present(*pieces: Polyline | None) -> list[Polyline]:
    """Those of these polylines that are there (not None)."""
    return [piece for piece in pieces if piece is not None]


def _set_pieces(curve: pg.PlotCurveItem, pieces: list[Polyline]) -> None:
    """Draw these polylines with one curve; none empties it."""
    if pieces:
        curve.setData(*_joined(pieces), connect="finite")
    else:
        curve.setData([], [])


class FoldedSideView(pg.PlotWidget):
    """A read-only drawing of the bench with its fold mirrors folded.

    Call ``show_drawing`` with a ``FoldedDrawing`` and the side view (for its colours and ray
    pens) after each trace while this view is shown.
    """

    def __init__(self) -> None:
        super().__init__()
        style_plot(self)
        plot = self.getPlotItem()
        plot.showGrid(x=False, y=False)
        plot.getAxis("bottom").showLabel(False)
        plot.getAxis("left").showLabel(False)
        plot.setAspectLocked(True)  # a turned path must keep its angles
        self.setToolTip("The bench drawn folded, to look at. Edit it in the straight view.")

        # Each kind of thing is one item; elements get theirs per element (their colours differ).
        self.axis_curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.AXIS_LINE, width=1, style=Qt.PenStyle.DashLine)
        )
        self.source_curve = pg.PlotCurveItem(
            connect="finite",
            pen=pg.mkPen(palette.SOURCE, width=PLANE_LINE_WIDTH_PX, style=Qt.PenStyle.DashLine),
        )
        self.image_curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.IMAGE, width=IMAGE_LINE_WIDTH_PX, style=Qt.PenStyle.DashLine)
        )
        self.detector_curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.DETECTOR, width=DETECTOR_LINE_WIDTH_PX)
        )
        self.housing_curve = pg.PlotCurveItem(
            connect="finite",
            pen=pg.mkPen(palette.DETECTOR_HOUSING, width=HOUSING_LINE_WIDTH_PX),
        )
        for item in (
            self.axis_curve,
            self.source_curve,
            self.image_curve,
            self.housing_curve,
            self.detector_curve,
        ):
            plot.addItem(item)
        self.element_items: list = []  # remade on each drawing: a handful of items
        self.focus_guides = FocusGuideLines(plot)  # drawn by the main window (#495)
        self.ray_curves: list[pg.PlotCurveItem] = []  # one per field

        self.note = QLabel(OUT_OF_PLANE_NOTE, self)
        self.note.setWordWrap(True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.hide()
        self.tags = FoldedTags(self)
        self.cube_ways = CubeWaysMarks(plot)  # what leaves cubes the other way (#592)
        self.cube_ways.buttons_px = self.tags.button_rects
        plot.vb.sigRangeChanged.connect(self.cube_ways.place)  # after the tags, to keep off them
        plot.vb.sigResized.connect(self.cube_ways.place)

    def resizeEvent(self, event) -> None:
        """Keep the out-of-plane note across the middle of the view."""
        super().resizeEvent(event)
        if not hasattr(self, "note"):  # pyqtgraph resizes the widget while it is being made
            return
        margin = self.width() // 6
        self.note.setGeometry(margin, 0, self.width() - 2 * margin, self.height())

    def show_drawing(
        self,
        drawing: FoldedDrawing,
        side_view,
        fit: bool = True,
        ways: Sequence[CubeWaysDrawing] = (),
    ) -> None:
        """Draw a folded design.

        Parameters
        ----------
        drawing : FoldedDrawing
            From ``raycrafter.core.folded_drawing.folded_drawing``.
        side_view : SideView
            The straight side view, just updated: elements and rays take its colours and pens
            (hover, highlight and the selected field's bold rays included).
        fit : bool
            Fit the axes to the design. False while something is being dragged, so the drawing
            does not jump about under the changes.
        ways : sequence of CubeWaysDrawing
            What leaves its beam splitter cubes, folded as the drawing is.
        """
        plot = self.getPlotItem()
        for item in self.element_items:
            if isinstance(item, StampLabel):
                item.remove()
            else:
                plot.removeItem(item)
        self.element_items = []
        self.note.setVisible(not drawing.in_side_plane)
        if not drawing.in_side_plane:
            for curve in (
                self.axis_curve,
                self.source_curve,
                self.image_curve,
                self.housing_curve,
                self.detector_curve,
            ):
                _set_pieces(curve, [])
            for curve in self.ray_curves:
                _set_pieces(curve, [])
            self.tags.clear()
            self.cube_ways.clear()
            return

        for element in drawing.elements:
            self._draw_element(
                element.kind, element.bodies, element.lines, side_view, element.index
            )
            if element.back is not None and element.lines:
                hatching = MirrorBack(
                    element.lines[0], element.back, side_view.element_colour(element.index)
                )
                plot.addItem(hatching, ignoreBounds=True)
                self.element_items.append(hatching)
            if element.thin_lines:
                # A mirror's thin lines are its swing as it scans, an obstruction's its vanes.
                thin_kind = "swing" if element.kind == "mirror" else "vanes"
                self._draw_element(thin_kind, [], element.thin_lines, side_view, element.index)
            if element.blades:
                blades = OpeningBlades()
                blades.show_blades(element.blades, side_view.element_colour(element.index))
                plot.addItem(blades)
                self.element_items.append(blades)
            if element.stamp is not None:
                label = StampLabel(plot)
                label.show_stamp(element.stamp, side_view.element_colour(element.index))
                self.element_items.append(label)
        self._draw_rays(drawing.rays, side_view)
        _set_pieces(self.axis_curve, _present(drawing.axis))
        _set_pieces(self.source_curve, drawing.source)
        _set_pieces(self.image_curve, _present(drawing.image))
        _set_pieces(self.housing_curve, drawing.housing)
        _set_pieces(self.detector_curve, _present(drawing.detector))
        if fit:
            self.fit_to(drawing, ways)
        mirror = drawing.return_mirror
        self.tags.show(
            drawing,
            side_view.image_label.toPlainText() or IMAGE_TAG_FALLBACK,
            palette.FOLD_MIRROR if mirror is None else side_view.element_colour(mirror),
        )
        boxes = [np.array(_joined(each.bodies)) for each in drawing.elements if each.bodies]
        self.cube_ways.show_ways(
            list(ways),
            [curve.opts["pen"].color().name() for curve in self.ray_curves],
            side_view.model.state.selected_field_index,
            [(*np.nanmin(box, axis=1), *np.nanmax(box, axis=1)) for box in boxes],
            name_the_way_back=drawing.return_mirror is not None,
        )

    def _draw_element(self, kind: str, bodies, lines, side_view, index: int) -> None:
        """One element in the side view's colour for it."""
        plot = self.getPlotItem()
        colour = side_view.element_colour(index)
        if kind == "cube":  # a cage cube's cut: engraved brass, as in the straight view
            path = QPainterPath()
            for horizontal, vertical in bodies:
                path.addPath(pg.arrayToQPath(horizontal, vertical, connect="all"))
            path.setFillRule(Qt.FillRule.OddEvenFill)
            fill = MetalFill(path)
            fill.setPen(pg.mkPen(None))
            fill.setBrush(pg.mkBrush(palette.TOOL_BRASS))
            plot.addItem(fill)
            self.element_items.append(fill)
            if lines:
                outline = pg.PlotCurveItem(
                    *_joined(lines), connect="finite", pen=pg.mkPen(palette.TOOL_INK, width=1.0)
                )
                plot.addItem(outline)
                self.element_items.append(outline)
            return
        if bodies:
            path = QPainterPath()
            for horizontal, vertical in bodies:
                path.addPath(pg.arrayToQPath(horizontal, vertical, connect="all"))
            path.setFillRule(Qt.FillRule.WindingFill)
            fill = QGraphicsPathItem(path)
            fill.setPen(pg.mkPen(None))
            fill.setBrush(pg.mkBrush(colour_with_alpha(colour, LENS_FILL_ALPHA)))
            plot.addItem(fill)
            self.element_items.append(fill)
        widths = {
            "lens": 1.8,
            "paraxial": PARAXIAL_LINE_WIDTH_PX,
            "aperture": APERTURE_LINE_WIDTH_PX,
            "no size": NO_SIZE_LINE_WIDTH_PX,
            "mirror": MIRROR_LINE_WIDTH_PX,
            "obstruction": OBSTRUCTION_LINE_WIDTH_PX,
            "vanes": VANE_LINE_WIDTH_PX,
            "swing": SWING_LINE_WIDTH_PX,
        }
        style = Qt.PenStyle.DashLine if kind == "no size" else Qt.PenStyle.SolidLine
        if kind == "swing":  # faint, as the straight view's ``MirrorGraphics`` draws it
            colour = colour_with_alpha(colour, round(255 * palette.FAINT_MIRROR_ALPHA))
        pen = pg.mkPen(colour, width=widths[kind], style=style)
        if kind in ("aperture", "mirror", "obstruction", "vanes"):
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)  # as the straight view draws them
        if not lines:  # a mirror's hole, which the mirror's outline shows
            return
        outline = pg.PlotCurveItem(*_joined(lines), connect="finite", pen=pen)
        plot.addItem(outline)
        self.element_items.append(outline)

    def _draw_rays(self, rays: list[list[Polyline]], side_view) -> None:
        """Each field's rays with the pen and stacking of the side view's curve for it."""
        plot = self.getPlotItem()
        while len(self.ray_curves) < len(rays):
            curve = pg.PlotCurveItem(connect="finite")
            plot.addItem(curve)
            self.ray_curves.append(curve)
        while len(self.ray_curves) > len(rays):
            plot.removeItem(self.ray_curves.pop())
        for field_rays, curve, straight_curve in zip(rays, self.ray_curves, side_view.ray_curves):
            _set_pieces(curve, field_rays)
            curve.opts["antialias"] = straight_curve.opts.get("antialias", False)
            curve.setPen(straight_curve.opts["pen"])
            curve.setZValue(straight_curve.zValue())

    def fit_to(self, drawing: FoldedDrawing, ways: Sequence[CubeWaysDrawing] = ()) -> None:
        """Fit the axes to the elements, axis, planes and stubs of light at cubes; not to the rays, which may spread
        without limit after the last lens (as in the straight view)."""
        pieces = [*drawing.source, *_present(drawing.axis, drawing.image, drawing.detector)]
        pieces += drawing.housing
        pieces += _present(*(each.aside for each in ways))
        for element in drawing.elements:
            pieces += element.bodies + element.lines
        horizontal, vertical = _joined(pieces)
        self.getPlotItem().getViewBox().setRange(
            xRange=(float(np.nanmin(horizontal)), float(np.nanmax(horizontal))),
            yRange=(float(np.nanmin(vertical)), float(np.nanmax(vertical))),
            padding=FIT_PADDING,
        )


class FoldedViewSwitch:
    """View > Folded side view: shows the folded drawing in the side view's place, or the
    straight side view again.

    The item can be ticked only while the design has fold mirrors; it is unticked when the
    last one goes. The drawing is redrawn only while it is shown, so the straight view's fast
    path costs nothing more.

    Parameters
    ----------
    window : MainWindow
        Its model and side view are used; ``stack`` goes where the side view was.
    """

    def __init__(self, window) -> None:
        self.window = window
        self.view = FoldedSideView()
        self.stack = QStackedWidget()
        self.stack.addWidget(window.side_view)
        self.stack.addWidget(self.view)
        # The item is made here, not with the menu, for the Fold button (``ViewButtons``) to
        # share it: the two always agree.
        self.action = QAction("Folded side view", window)
        self.action.setCheckable(True)
        self.action.setEnabled(False)  # until the design has a fold mirror
        self.action.setToolTip(
            "Draw the bench with its fold mirrors folded, to look at; edit it in the straight view"
        )
        self.action.toggled.connect(self._show)

    def add_menu_action(self, menu: QMenu) -> QAction:
        """Add the checkable item to a menu (View) and return it."""
        menu.addAction(self.action)
        return self.action

    def is_shown(self) -> bool:
        """True while the folded drawing is shown in place of the side view."""
        return self.stack.currentWidget() is self.view

    def show_folded(self) -> None:
        """Show the folded drawing (redrawn at the next update), as a telescope opens (#498)."""
        self.action.setChecked(True)

    def show_straight(self) -> None:
        """Go back to the straight side view, e.g. when a tool that edits on it is chosen."""
        self.action.setChecked(False)

    def _show(self, folded: bool) -> None:
        """Show the folded drawing (redrawn at the next update) or the straight view."""
        self.stack.setCurrentWidget(self.view if folded else self.window.side_view)
        # Straight again, the section shown before folding comes back (``SectionSwitch``).
        section_switch = self.window.side_view.section_switch
        if section_switch.refresh(self.window.model.state, folded) or folded:
            self.window.request_update()

    def update(self, fast_trace: FastTrace, fit: bool) -> None:
        """After a trace: enable the item if the design has fold mirrors (else untick it), and
        redraw the folded drawing if it is shown. ``fit`` refits its axes (not while
        dragging)."""
        folded = is_folded(self.window.model.state)
        self.action.setEnabled(folded)
        if not folded:
            self.show_straight()
            return
        if self.is_shown():
            side_view = self.window.side_view
            drawing = folded_drawing(
                side_view.drawn_state,  # in the section shown (#576)
                drawn_paths(fast_trace.paths, side_view.section),
                fast_trace.aperture_open_diameters_mm,
            )
            self.view.show_drawing(drawing, side_view, fit=fit, ways=self._cube_ways(fast_trace))

    def _cube_ways(self, fast_trace: FastTrace) -> list[CubeWaysDrawing]:
        """What leaves the design's cubes, folded as the drawing is; none if switched off."""
        side_view = self.window.side_view
        ways = cube_ways(self.window.model.state) if side_view.cube_ways.switched_on else []
        if not ways:
            return []
        state = side_view.drawn_state
        paths = drawn_paths(fast_trace.paths, side_view.section)
        return ways_drawing(state, ways, paths, legs(state))
