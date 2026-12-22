"""The side view: the optical axis with its lenses, rays and image plane.

Each field's rays are drawn in the field's colour.

Lenses and the image plane can be dragged along the axis. Hovering a lens darkens it and
shows its part number; that lens is the target of the right-click menu and the keyboard
shortcuts (handled by the main window). Clicking a lens selects it (it stays dark), so
that its settings can be edited in the context bar; clicking empty space clears that. A gap
filled with a medium is washed in its colour, and clicking it selects it
(``raycrafter.gui.medium_graphics``).
The view edits the model directly when something is dragged, then emits ``changed`` so the
main window recomputes and redraws.

To insert a lens (or a user part), the main window calls ``start_placement``: a dashed ghost
of the lens then
follows the pointer along the axis, snapped to the nearest gap it fits in (red where it fits
nowhere). A left click puts it on the bench; Escape or a right click cancels.

The air gaps are dimensioned along the bottom (``raycrafter.gui.gap_dimensions``). Clicking
a dimension opens a box in which to type the gap; right-clicking it asks the main window for
the menu that locks or unlocks it. Lenses joined by locked gaps are dragged, and darkened on
hover, as one. While the gap to the image plane is locked, the image line cannot be dragged.

The source plane, where every field is defined, is a dashed line captioned "source". While
its gap to the first lens is locked (the default, at 0 mm) it moves with the first lens;
right-clicking its caption unlocks it, and it can then be dragged or its gap typed. The
dimension of that gap is left out while it is locked at 0 mm, as it says nothing then. When
the fields are points of a finite object, the source plane is the object plane and is
captioned "object" instead.

The axes have no titles: a small glyph in the bottom-left corner (``raycrafter.gui.axis_glyph``)
shows that z runs right and y up, and every length on the bench is in mm.

A paraxial (ideal thin) lens is drawn as a line with arrowheads. It has no thickness, so it
can be hovered and dragged a few pixels either side of its line.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QPainter
from PyQt6.QtWidgets import QApplication, QWidget

from raycrafter import palette
from raycrafter.core import instruments, moving, obstructions
from raycrafter.core.analysis import RayPaths
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.dispersion import GlassDispersion
from raycrafter.core.field_colours import field_colours
from raycrafter.core.focal_links import gap_notes
from raycrafter.core.fold_mirrors import hole_radius_mm, is_mirror_hole
from raycrafter.core.gaps import (
    MIN_IMAGE_GAP_MM,
    SOURCE_GAP_INDEX,
    AirGap,
    fixed_in_assembly_reason,
)
from raycrafter.core.height_colours import HEIGHT_CLASS_COUNT, fan_ray_classes
from raycrafter.core.instruments import single_part_indices
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    DEFAULT_AXIS_Y_RANGE,
    DEFAULT_AXIS_Z_RANGE,
    IMAGE_EDGE_GAP_MM,
    axis_ranges,
    back_aperture_tag_text,
    black_box_side_text,
    lens_label_text,
    mirror_text,
    ray_polylines,
    scanner_hover_text,
    source_caption,
)
from raycrafter.core.section_view import Y_SECTION, drawn_state
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    Instrument,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.gui.axis_glyph import AxisGlyph
from raycrafter.gui.detector_graphics import SideDetector
from raycrafter.gui.evaluation_plane_view import SideEvaluationPlane
from raycrafter.gui.focus_guide_lines import FocusGuideLines
from raycrafter.gui.gap_dimensions import EDITABLE, FIXED, LOCKED, GapDimensions, GapEditor
from raycrafter.gui.image_surface_view import SideImageSurface
from raycrafter.gui.lens_shapes import (
    ApertureShape,
    ElementGraphics,
    LensShape,
    MirrorShapeOnPlot,
    ObstructionShapeOnPlot,
    Placement,
    drawn_extent_z,
    drawn_half_height_mm,
    ghost_colour,
    hatch_pitch,
    mirror_is_at,
    paraxial_grab_margin_mm,
    shape_for,
)
from raycrafter.gui.medium_graphics import MediumGraphics
from raycrafter.gui.mirror_graphics import MirrorGraphics
from raycrafter.gui.plane_guide import PlaneGuide
from raycrafter.gui.ray_curves import style_ray_curves
from raycrafter.gui.role_markers import RoleMarkers
from raycrafter.gui.section_switch import SectionSwitch
from raycrafter.gui.side_readouts import (
    LEAST_GRID_CELL_PX,
    DocumentNameReadout,
    InstrumentCaption,
    TimingReadout,
    draw_grid,
    grid_step_mm,
)
from raycrafter.gui.style import PLOT_BOTTOM_GAP_PX, join_with_gaps, scaled_font, style_plot
from raycrafter.gui.tag_labels import TAG_TRIM_PX, PlaneLabel, TagLabel
from raycrafter.gui.teaching_overlays import TeachingOverlays

SIDE_PLOT_MIN_HEIGHT_PX = 120  # fit the axes even above a tall editor on a small screen
# Space between the top edge and the top of the y axis: the row of the document's name.
SIDE_PLOT_TOP_GAP_PX = 22
TIMING_FONT_SCALE = 2 / 3  # timing text is this fraction of the default axis number size
TICK_FONT_SCALE = 0.9  # the axis numbers are a little smaller than the default
LENS_NAME_GAP_PX = 3  # gap between the top of a lens and its name tag
IMAGE_HOVER_TOLERANCE_PX = 6  # a pointer this close to the image line counts as over it
GHOST_Z_VALUE = 80  # the ghost is drawn above the lenses on the bench


def option_key_held() -> bool:
    """True while Option (Alt on Windows) is held: it changes the lens label under the pointer.

    Qt reports Option as the Alt modifier on macOS too.
    """
    return bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)


class SideView(pg.PlotWidget):
    """The optical axis, drawn to scale, with draggable lenses and image plane.

    The view shows the whole design: ``fit_to_design`` widens it for a design too long or
    tall for the default range (see ``plot_geometry.axis_ranges``). It is called by the main
    window after each change, but not during a drag, so the axes stay still under the mouse.

    Signals
    -------
    changed
        A lens or the image plane was dragged, a lens was placed or a gap was typed; the
        model has already been updated.
    message_requested(str)
        Something to tell the user, e.g. why a gap cannot be changed.
    element_menu_requested(int, QPoint)
        The user right-clicked lens ``index`` at the given global screen position.
    gap_menu_requested(int, QPoint)
        The user right-clicked the dimension of the gap behind lens ``index``.
    placement_finished(bool)
        Placing a lens ended: True if it was put on the bench, False if cancelled.
    drag_finished
        The mouse was released after dragging a lens or the image plane.
    element_selected(object)
        The selected lens changed: its index, or None when no lens is selected.
    """

    changed = pyqtSignal()
    detector_selected = pyqtSignal(bool)  # the detector was selected, or no longer is
    detector_placed = pyqtSignal()  # a click put the detector on the bench
    image_selected = pyqtSignal(bool)  # the image plane was selected, or no longer is
    detector_menu_requested = pyqtSignal(object)  # a right click on it, at a global QPoint
    element_menu_requested = pyqtSignal(int, QPoint)
    gap_menu_requested = pyqtSignal(int, QPoint)
    placement_finished = pyqtSignal(bool)
    drag_finished = pyqtSignal()
    message_requested = pyqtSignal(str)
    element_selected = pyqtSignal(object)

    def __init__(self, model: OpticalModel) -> None:
        super().__init__()
        self.model = model
        self.element_graphics: list[ElementGraphics] = []  # one per element in the model
        # The diameter (mm) each open aperture is drawn with, by element index.
        self.aperture_open_diameters_mm: dict[int, float] = {}
        self.hovered_index: int | None = None  # lens under the pointer
        self.selected_index: int | None = None  # lens last clicked (see set_selected_element)
        # The lens and field picked in the bench viewer, drawn highlighted (see set_highlight).
        self.highlighted_element_index: int | None = None
        self.highlighted_field_index: int | None = None
        # True while the field editor is shown: the selected field's rays are drawn thick.
        self.selected_field_in_bold = False
        self.rays_settled = False  # True once changes have stopped (see set_rays_settled)
        self.image_line_locked = False  # True while "Lock focus" sets the image plane
        self.point_out_off_focus = False  # see set_point_out_off_focus
        # True while the image line cannot be dragged: "Lock focus" is on or the gap to the
        # image plane is locked (see update_image_line_movable).
        self.image_line_fixed = False
        self.element_drag_active = (
            False  # True from the first drag movement until the mouse is released
        )

        self.placement: Placement | None = None  # set while new lenses follow the pointer
        self.last_placed_elements: list[AnyElement] = []  # put on the bench by the last click
        self.gap_editor: GapEditor | None = None  # set while a gap is being typed

        # The (min, max) of each axis, in mm; changed only by fit_to_design.
        self.z_range: tuple[float, float] = DEFAULT_AXIS_Z_RANGE
        self.y_range: tuple[float, float] = DEFAULT_AXIS_Y_RANGE
        self.fit_closely = False  # see set_fit_closely

        # No axis titles: the small glyph in the corner (AxisGlyph) shows which way z and y
        # run, and every length on the bench is in mm. The titles took a lot of room.
        style_plot(self)
        side = self.getPlotItem()
        side.getAxis("bottom").showLabel(False)
        side.getAxis("left").showLabel(False)
        self.tick_fonts_scaled = False  # see showEvent
        # With no title the y axis would run right up to the top border; a few pixels of top
        # margin keep the plot visibly inside the frame.
        side.layout.setContentsMargins(0, SIDE_PLOT_TOP_GAP_PX, 0, PLOT_BOTTOM_GAP_PX)
        side.showGrid(
            x=False, y=False
        )  # turn off the default grid; the workspace supplies the grid
        side.setXRange(*self.z_range, padding=0)
        side.setYRange(*self.y_range, padding=0)
        side.addLine(y=0, pen=pg.mkPen(palette.AXIS_LINE, width=1, style=Qt.PenStyle.DashLine))
        self.setMinimumHeight(SIDE_PLOT_MIN_HEIGHT_PX)

        self._add_items(side)

        side.vb.sigResized.connect(self.update_grid)
        side.vb.sigResized.connect(self.on_view_resized)
        side.vb.sigResized.connect(self.axis_glyph.place)
        side.vb.sigResized.connect(self.section_switch.place)
        self.image_line.sigPositionChanged.connect(self.on_image_dragged)
        # The signal passes the line itself; drag_finished takes no arguments.
        self.image_line.sigPositionChangeFinished.connect(lambda _line: self.drag_finished.emit())
        self.image_line.sigPositionChanged.connect(self.place_image_label)
        self.source_line.sigPositionChanged.connect(self.on_source_dragged)
        self.source_line.sigPositionChangeFinished.connect(lambda _line: self.drag_finished.emit())
        for line in (self.image_line, self.source_line):
            line.sigPositionChangeFinished.connect(lambda _line: self.stop_guide())
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.on_right_click)
        self.scene().sigMouseMoved.connect(self.on_hover)
        self.scene().sigMouseClicked.connect(self.on_scene_clicked)
        self.viewport().installEventFilter(self)

    def _add_items(self, side: pg.PlotItem) -> None:
        """Create the grid, rays, image line, captions and lens name tag."""

        self.axis_glyph = AxisGlyph(side)
        self.section_switch = SectionSwitch(self)  # y-z or x-z (#449)

        self.ray_curves: list[pg.PlotCurveItem] = []  # one per field, made in update_view
        # "Colour by height" (#360, set by the main window): the one field's rays are
        # drawn with a curve per height in the pupil instead, in ``palette.HEIGHT_COLOURS``.
        self.colour_by_height = False
        self.curves_by_height = False  # whether the curves are drawn so now
        self.teaching = TeachingOverlays(self.getPlotItem())  # drawn by the main window
        self.focus_guides = FocusGuideLines(side)  # likewise, on the slow path (#495)
        self.gap_dimensions = GapDimensions(side)
        self.detector = SideDetector(self)
        self.mirror = MirrorGraphics(self.getPlotItem())
        self.media = MediumGraphics(self)  # immersion media in the gaps
        self.role_markers: RoleMarkers | None = None  # made once the name tag exists
        self.guide: PlaneGuide | None = None  # likewise

        self.image_surface = SideImageSurface(self)  # a curved image, and its selection
        self.image_line = pg.InfiniteLine(
            angle=90,
            movable=True,
            pen=self._image_line_pen(),
            hoverPen=pg.mkPen(palette.IMAGE, width=3),
        )
        side.addItem(self.image_line)
        self.image_line_curved = False  # its pen shows whether the image is

        # The "image" caption is a separate item at a fixed height, moved with the line.
        # (The line's built-in label re-anchors itself on every move, so the text bounced.)
        self.image_label = PlaneLabel(side, "image", palette.IMAGE)
        self.place_image_label()

        # The source plane: dashed, and captioned at the top as the image plane is.
        self.source_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(palette.SOURCE, width=2, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(palette.SOURCE, width=2),
        )
        side.addItem(self.source_line)
        self.source_label = PlaneLabel(side, "source", palette.SOURCE)
        self.evaluation_plane = SideEvaluationPlane(self)  # drawn while separate (#245)

        self.timings = TimingReadout(side)  # its font is set in showEvent
        self.document_name = DocumentNameReadout(side)  # top-right corner of the plot
        self.instrument_caption = InstrumentCaption(side)
        self.instrument_caption.keep_clear = self.document_name.width_px
        self.document_name.on_changed = (
            self.instrument_caption.refit
        )  # an instrument's results (#459)

        # Lens name tag: centred just above the hovered lens, text a little smaller than default.
        self.name_tag = TagLabel("", palette.LENS_HOVER, anchor=(0.5, 1))
        self.name_tag.setZValue(100)
        self.name_tag.hide()
        # The tag is a child of the plot item, not of its view box: the view box clips its
        # children to the data area, which cut the corners off the tag when a tall lens reached
        # near the top edge. Its position is therefore in plot-item pixels (see place_name_tag).
        self.name_tag.setParentItem(side)
        self.role_markers = RoleMarkers(self)
        self.guide = PlaneGuide(self)

    @property
    def section(self) -> str:
        """The section shown: "y" (y-z) or "x" (x-z, the bench from above, #449)."""
        return self.section_switch.section

    @property
    def drawn_state(self) -> OpticalState:
        """The design as drawn: the model's, or its x-z section (``section_view``). For
        drawing only; edits go to the model."""
        return drawn_state(self.model.state, self.section)

    def _image_line_pen(self):
        """The image line's normal look: dashed green (solid when hovered); thin where the
        image is curved, as the surface is then drawn beside it; solid in the colour of a
        selection while the image is selected."""
        curved = math.isfinite(self.drawn_state.image_tangential_radius_mm)
        selected = self.image_surface.selected
        return pg.mkPen(
            palette.ACCENT if selected else palette.IMAGE,
            width=1 if curved else 3,
            style=Qt.PenStyle.SolidLine if selected else Qt.PenStyle.DashLine,
        )

    def restyle_image_line(self) -> None:
        """Redraw the image line after what its look depends on has changed."""
        self.image_line.setPen(self._image_line_pen())

    # ------------------------------------------------------------------ drawing

    def fit_to_design(self) -> None:
        """Set the axis ranges to show the whole design, and move the grid and labels to match.

        Nothing is redrawn if the ranges are unchanged, which is the usual case.
        """
        z_range, y_range = axis_ranges(
            self.drawn_state,
            close_z=self.fit_closely,
            reach_z=self.model.evaluation_z(),
            incoming=self.placement.elements if self.placement is not None else (),
        )
        if (z_range, y_range) == (self.z_range, self.y_range):
            return
        self.z_range, self.y_range = z_range, y_range
        side = self.getPlotItem()
        side.setXRange(*z_range, padding=0)
        side.setYRange(*y_range, padding=0)
        self.update_grid()
        self.timings.place()

    def extend_z_range(self, z_max: float) -> None:
        """Show the axis on to ``z_max`` (mm), while something is dragged off the right-hand
        edge; ``fit_to_design`` settles the range once it is released."""
        self.z_range = (self.z_range[0], z_max)
        self.getPlotItem().setXRange(*self.z_range, padding=0)
        self.update_grid()
        self.timings.place()

    def set_fit_closely(self, closely: bool) -> None:
        """End the z axis just beyond the design (while the view is narrow), or as usual."""
        self.fit_closely = closely
        self.fit_to_design()

    def image_max_z(self) -> float:
        """The furthest z (mm) the image plane can be dragged to: just inside the right edge."""
        return self.z_range[1] - IMAGE_EDGE_GAP_MM

    def set_glass_hatching(self, pieces: list[GlassDispersion]) -> None:
        """Reuse the footer's settled central ray. Do no tracing while painting."""
        pitches: dict[int, list[int | None]] = {}
        for piece in pieces:
            pitches.setdefault(piece.element_index, []).append(hatch_pitch(piece.gdd_fs2))
        for index, graphics in enumerate(self.element_graphics):
            shape = graphics.shape
            if isinstance(shape, LensShape) and not shape.paraxial:
                shape.fill.pitches = pitches.get(index, [])
                shape.fill.update()

    def rebuild_element_graphics(self) -> None:
        """Recreate one set of graphics items per lens (after the lens list changes)."""
        self.close_gap_editor()  # its lens index may now mean another lens
        for graphics in self.element_graphics:
            graphics.remove()
        self.element_graphics = []
        self.hovered_index = None
        self.highlighted_element_index = None  # the lens list changed, so the index may be wrong
        self.set_selected_element(None)  # likewise
        self.media.set_selected_gap(None)  # likewise

        side = self.getPlotItem()
        for element in self.model.state.elements:
            graphics = ElementGraphics(side, element)
            # The signal passes the region as an argument; swallow it and bind our own object.
            graphics.region.sigRegionChanged.connect(
                lambda _region, graphics=graphics: self.on_element_dragged(graphics)
            )
            graphics.region.sigRegionChangeFinished.connect(self.on_element_drag_finished)
            self.element_graphics.append(graphics)

    def update_view(
        self,
        field_paths: list[RayPaths],
        aperture_open_diameters_mm: dict[int, float] | None = None,
    ) -> None:
        """Redraw the rays, elements, gaps and image line from the current model state.

        Parameters
        ----------
        field_paths : list of RayPaths
            The side-view rays of each field, in the order of the model's fields.
        aperture_open_diameters_mm : dict of int to float, optional
            ``FastTrace.aperture_open_diameters_mm``: the size of each open aperture.
        """
        self.aperture_open_diameters_mm = aperture_open_diameters_mm or {}
        fields = self.model.state.fields
        if len(fields) != len(self.ray_curves):
            # Fields were added or removed, so the highlighted index may be another field now.
            self.highlighted_field_index = None
        self.curves_by_height = self.colour_by_height and len(field_paths) == 1
        if self.curves_by_height:
            field_rays = ray_polylines(field_paths[0], self.section)
            classes = fan_ray_classes(len(field_rays))
            ray_groups = [
                [ray for ray, ray_class in zip(field_rays, classes) if ray_class == height_class]
                for height_class in range(HEIGHT_CLASS_COUNT)
            ]
        else:
            ray_groups = [ray_polylines(paths, self.section) for paths in field_paths]
        self._match_ray_curve_count(len(ray_groups))
        for rays, curve in zip(ray_groups, self.ray_curves):
            ray_z, ray_y = join_with_gaps([z for z, _ in rays], [y for _, y in rays])
            curve.setData(ray_z, ray_y)
        self.restyle_ray_curves()

        # Move the draggable image line without re-triggering its own change signal.
        self.image_line.blockSignals(True)
        self.image_line.setValue(self.model.state.image_z)
        self.image_line.blockSignals(False)
        self.place_image_label()
        self.update_image_line_movable()
        self.update_source_line()
        self.evaluation_plane.update()
        self.evaluation_plane.draw_ghost_rays(field_paths, field_colours(self.model.state))
        self.detector.update()
        self.mirror.update(self.model.state)
        self.media.update()

        self.refresh_element_colours()
        self.update_gap_dimensions()

    def restyle_ray_curves(self) -> None:
        """Draw each field's rays in its colour, thicker (and on top) if it is highlighted in
        the bench viewer, or is the selected field while the field editor is shown. How
        smoothly they are drawn depends on whether the design has settled (see
        ``ray_curves``)."""
        state = self.model.state
        # With one field there is nothing to tell it from, and the thick lines look worse (#344).
        bold = self.selected_field_in_bold and len(state.fields) > 1
        bold_index = state.selected_field_index if bold else None
        colours = field_colours(state)
        highlighted: tuple[int | None, ...] = (self.highlighted_field_index, bold_index)
        ray_total = len(state.fields) * state.rays_per_field
        if self.curves_by_height:  # a curve per height, not per field
            colours, highlighted = list(palette.HEIGHT_COLOURS), ()
            ray_total = len(fan_ray_classes())
        style_ray_curves(
            self.ray_curves,
            colours,
            highlighted_indices=highlighted,
            ray_total=ray_total,
            settled=self.rays_settled and self.placement is None,
            faded=self.teaching.active and self.section == Y_SECTION,  # drawn in y-z only
        )

    def set_rays_settled(self, settled: bool) -> None:
        """Note whether the design is changing (False), when many rays are drawn quickly, or
        has settled (True), when they are drawn smoothly (see ``ray_curves``)."""
        if settled != self.rays_settled:
            self.rays_settled = settled
            self.restyle_ray_curves()

    def show_selected_field_in_bold(self, bold: bool) -> None:
        """Draw the selected field's rays thick (as it changes), or stop doing so."""
        self.selected_field_in_bold = bold
        self.restyle_ray_curves()

    def set_highlight(self, element_index: int | None, field_index: int | None) -> None:
        """Highlight a lens (drawn as if hovered) and a field (thicker rays); None for neither."""
        self.highlighted_element_index = element_index
        self.highlighted_field_index = field_index
        self.refresh_element_colours()
        self.restyle_ray_curves()

    def _match_ray_curve_count(self, field_count: int) -> None:
        """Add or remove ray curves so there is one per field (or per height, #360)."""
        side = self.getPlotItem()
        while len(self.ray_curves) < field_count:
            curve = pg.PlotCurveItem(connect="finite")
            side.addItem(curve)
            self.ray_curves.append(curve)
        while len(self.ray_curves) > field_count:
            side.removeItem(self.ray_curves.pop())

    def set_timings(self, trace_ms: float, draw_ms: float) -> None:
        """Show the trace and draw times in the bottom-right corner."""
        self.timings.show(trace_ms, draw_ms)

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        """Paint in viewport pixels so the grid continues through the plot margins."""
        painter.save()
        painter.resetTransform()
        draw_grid(
            painter,
            self.viewport().rect(),
            self.grid_origin(self.viewport()),
            self.grid_cell_px(),
        )
        painter.restore()

    def update_grid(self, *_args) -> None:
        """Refresh the grid painted behind the plot and context controls."""
        self.grid_changed.emit()

    grid_changed = pyqtSignal()

    def grid_cell_px(self) -> tuple[float, float]:
        """The screen size of a major grid cell, whose lines fall on round z and y values, as
        the axis ticks do. The two axes have their own scales, so it need not be square."""
        box = self.getPlotItem().vb
        if box.width() <= 0 or box.height() <= 0:  # not laid out yet
            return (LEAST_GRID_CELL_PX, LEAST_GRID_CELL_PX)
        z_mm, y_mm = box.viewPixelSize()
        return (grid_step_mm(z_mm) / z_mm, grid_step_mm(y_mm) / y_mm)

    def grid_origin(self, target: QWidget) -> QPoint:
        """Map optical zero to a sibling widget through the common window."""
        scene = self.getPlotItem().vb.mapViewToScene(QPointF())
        return target.mapFromGlobal(self.viewport().mapToGlobal(self.mapFromScene(scene)))

    # ------------------------------------------------------------------ gaps

    def update_gap_dimensions(self) -> None:
        """Redraw the dimension of every air gap, and of the gap from the source plane.

        The source gap is left out while it is locked at 0 mm (the fields are then simply
        defined at the first lens).
        """
        state = self.model.state
        # The gaps inside a cage cube are how it is built, not distances the user sets.
        shown_gaps = [
            gap
            for gap in self.model.air_gaps()
            if not (gap.in_assembly and single_part_indices(state, gap.element_index))
        ]
        source_gap = self.model.source_gap()
        if source_gap is not None and not (source_gap.locked and source_gap.width_mm == 0.0):
            shown_gaps = [source_gap, *shown_gaps]
        notes = gap_notes(self.model.state, self.point_out_off_focus)
        self.gap_dimensions.update(shown_gaps, self.gap_label_style, notes)

    def set_point_out_off_focus(self, point_out: bool) -> None:
        """Whether gap labels say that a plane is close to a focal point but not on it (see
        ``focal_links.planes_matter``)."""
        if point_out != self.point_out_off_focus:
            self.point_out_off_focus = point_out
            self.update_gap_dimensions()

    def gap_label_style(self, gap: AirGap) -> str:
        """How a gap's label is drawn (see ``GapDimensions.update``)."""
        if gap.locked:
            return LOCKED
        return EDITABLE if self.why_gap_is_fixed(gap) is None else FIXED

    def on_view_resized(self, *_args) -> None:
        """The dimensions are placed in screen pixels, so a new size moves them."""
        self.close_gap_editor()
        self.update_gap_dimensions()
        if self.role_markers is not None:
            self.role_markers.update()  # placed in screen pixels too

    def why_gap_is_fixed(self, gap: AirGap) -> str | None:
        """Why this gap cannot be typed, in words for the user; None if it can."""
        if gap.in_assembly:
            return fixed_in_assembly_reason(self.model.state, gap.element_index)
        if gap.from_source and gap.locked:
            caption = source_caption(self.model.state)
            return f'The gap from the source plane is locked: right-click "{caption}" to unlock it'
        if gap.locked:
            return "This gap is locked: right-click it to unlock it"
        if gap.to_image and self.image_line_locked:
            return '"Lock focus" sets the distance to the image plane: turn it off to type it'
        return None

    def open_gap_editor(self, gap: AirGap) -> None:
        """Show the box for typing this gap, or say why it cannot be changed."""
        self.close_gap_editor()  # which may apply a value, so read the gap afresh
        if gap.from_source:
            source_gap = self.model.source_gap()
            if source_gap is None:
                return
            gap = source_gap
        else:
            gap = self.model.air_gaps()[gap.element_index]
        reason = self.why_gap_is_fixed(gap)
        if reason is not None:
            self.message_requested.emit(reason)
            return
        scene_centre = self.gap_dimensions.label_scene_centre(gap.element_index)
        centre = QPointF(self.mapFromScene(scene_centre))
        self.gap_editor = GapEditor(gap, centre, parent=self.viewport())
        self.gap_editor.accepted.connect(self.set_gap)
        self.gap_editor.closed.connect(self.on_gap_editor_closed)

    def close_gap_editor(self) -> None:
        """Remove the gap box, if open, without applying it."""
        if self.gap_editor is not None:
            self.gap_editor.close_editor()

    def on_gap_editor_closed(self) -> None:
        self.gap_editor = None

    def set_gap(self, element_index: int, gap_mm: float) -> None:
        """Apply a typed gap to the model, or say why it is not allowed."""
        try:
            if element_index == SOURCE_GAP_INDEX:
                self.model.set_source_gap(gap_mm)
            else:
                self.model.set_gap(element_index, gap_mm)
        except ValueError as error:
            self.message_requested.emit(str(error))
            return
        self.changed.emit()

    def showEvent(self, event) -> None:
        """Once shown, shrink the axis numbers and size the timing text to match.

        The default axis font is only known once the style sheet has been applied, i.e. when
        the view is first shown. The numbers are scaled once; the timing text is 2/3 of the
        default size.
        """
        super().showEvent(event)
        side = self.getPlotItem()
        axis_font = QFont(side.getAxis("bottom").style["tickFont"] or self.viewport().font())
        if not self.tick_fonts_scaled:
            for axis_name in ("bottom", "left"):
                side.getAxis(axis_name).setStyle(tickFont=scaled_font(axis_font, TICK_FONT_SCALE))
            self.tick_fonts_scaled = True
            self.timings.set_font(scaled_font(axis_font, TIMING_FONT_SCALE))
            self.document_name.set_font(scaled_font(axis_font, TICK_FONT_SCALE))
            self.instrument_caption.set_font(scaled_font(axis_font, TICK_FONT_SCALE))
        self.axis_glyph.place()

    # ------------------------------------------------------------- hover and colours

    def element_index_at(self, view_point: QPointF) -> int | None:
        """Index of the (frontmost) element whose outline contains the point, or None.

        A paraxial lens or an aperture has no thickness, so it counts as under the pointer a
        few pixels either side. A fold mirror does, in a band round its z and near its tilted
        face (``mirror_is_at``), but not over the rest of the face, so a lens behind it can
        still be reached. An aperture or mirror is picked in preference to a lens it touches.
        """
        plot_item = self.getPlotItem()
        grab_margin_mm = paraxial_grab_margin_mm(plot_item)
        mm_per_pixel = tuple(plot_item.vb.viewPixelSize())
        found_index = found_thin_insert = None
        for index, element in enumerate(self.model.state.elements):
            if isinstance(element, PlacedMirror):
                found = mirror_is_at(element, view_point, mm_per_pixel)
            else:
                front_z, back_z = drawn_extent_z(element)
                margin_mm = grab_margin_mm if front_z == back_z else 0.0
                found = front_z - margin_mm <= view_point.x() <= back_z + margin_mm and (
                    abs(view_point.y()) <= self.drawn_half_height_mm(index)
                )
            if found:
                found_index = index
                if isinstance(element, (PlacedAperture, PlacedMirror, PlacedObstruction)):
                    found_thin_insert = index
        return found_index if found_thin_insert is None else found_thin_insert

    def open_diameter_mm(self, index: int) -> float:
        """The diameter the aperture at ``index`` has while open, from the last trace."""
        return self.aperture_open_diameters_mm.get(index, DEFAULT_OPEN_DIAMETER_MM)

    def drawn_half_height_mm(self, index: int) -> float:
        """How far above the axis the element at ``index`` is drawn (mm)."""
        element = self.drawn_state.elements[index]
        if isinstance(element, PlacedObstruction):
            reach_mm = obstructions.drawn_reach_mm(self.model.state, element)
            body, vanes = obstructions.side_profile_mm(element, reach_mm)
            return max(abs(value) for value in (*(body or ()), *(vanes or ()), 1.0))
        return drawn_half_height_mm(element, self.open_diameter_mm(index))

    def element_colour(self, index: int) -> str:
        """Blue for a lens (purple in an assembly, as is a mirror in one), grey for an aperture
        (paler while open), steel for a fold mirror, near black for an obstruction; darker when
        it, or an element joined to it by locked gaps, is under the pointer or highlighted in the
        bench viewer. Selection is shown by a glow instead."""
        element = self.model.state.elements[index]
        # Elements joined by locked gaps move as one, so they are highlighted as one.
        darkened = []
        for marked_index in (self.hovered_index, self.highlighted_element_index):
            if marked_index is not None and marked_index < len(self.model.state.elements):
                darkened += self.model.block_indices(marked_index)
        if has_no_size(element):
            normal, hover = palette.BACK_APERTURE, palette.BACK_APERTURE_HOVER
        elif isinstance(element, PlacedAperture):
            normal = palette.APERTURE_OPEN if element.is_open else palette.APERTURE
            hover = palette.APERTURE_OPEN_HOVER if element.is_open else palette.APERTURE_HOVER
        elif isinstance(element, PlacedMirror) and element.assembly_id is None:
            normal, hover = palette.FOLD_MIRROR, palette.FOLD_MIRROR_HOVER
        elif isinstance(element, PlacedObstruction) and element.assembly_id is None:
            normal, hover = palette.OBSTRUCTION, palette.OBSTRUCTION_HOVER
        elif element.assembly_id is not None:
            normal, hover = palette.ASSEMBLY, palette.ASSEMBLY_HOVER
        else:
            normal, hover = palette.LENS, palette.LENS_HOVER
        return hover if index in darkened else normal

    def refresh_element_colours(self) -> None:
        """Redraw the elements in their current colours (no re-trace needed), and the name
        tag."""
        for index, (element, graphics) in enumerate(
            zip(self.drawn_state.elements, self.element_graphics)
        ):
            if isinstance(graphics.shape, ApertureShape):
                graphics.shape.open_diameter_mm = self.open_diameter_mm(index)
            if isinstance(graphics.shape, ObstructionShapeOnPlot):
                assert isinstance(element, PlacedObstruction)
                graphics.shape.reach_mm = obstructions.drawn_reach_mm(self.model.state, element)
                graphics.shape.is_hole = is_mirror_hole(self.model.state, element)
            if isinstance(graphics.shape, MirrorShapeOnPlot):
                assert isinstance(element, PlacedMirror)
                graphics.shape.hole_mm = hole_radius_mm(self.model.state, element)
            selected = index == self.selected_index
            graphics.update(element, self.element_colour(index), selected)
        self.place_name_tag()

    def set_selected_element(self, element_index: int | None) -> None:
        """Select a lens (None: no lens), redraw the colours and emit ``element_selected``."""
        if element_index == self.selected_index:
            return
        self.selected_index = element_index
        if len(self.element_graphics) == len(self.model.state.elements):
            self.refresh_element_colours()
        self.element_selected.emit(element_index)

    def set_hovered_element(self, element_index: int | None) -> None:
        """Remember which lens the pointer is over and recolour the lenses if that changed."""
        if element_index != self.hovered_index:
            self.hovered_index = element_index
            self.refresh_element_colours()

    def place_name_tag(self) -> None:
        """Show the name tag where it belongs, and the stop's tag around it."""
        self._place_hover_tag()
        if self.role_markers is not None and self.guide is not None:
            self.role_markers.update()
            self.guide.update()

    def _place_hover_tag(self) -> None:
        """Show the hovered lens's part number centred above it, a few pixels clear of its top.

        A lens in an assembly is labelled with the assembly's name too. The tag's box is a
        shade darker than the lens outline. It is hidden when no lens is hovered.
        """
        # While lenses are being placed, the tag names the ghost instead.
        placement = self.placement
        if placement is not None:
            if placement.is_visible():
                self._show_name_tag(
                    placement.name,
                    drawn_extent_z(placement.elements[0])[0],
                    drawn_extent_z(placement.elements[-1])[1],
                    max(drawn_half_height_mm(element) for element in placement.elements),
                    ghost_colour(placement),
                )
            else:
                self.name_tag.hide()
            return

        detector = self.model.state.detector
        if self.detector.hovered and detector is not None and not self.is_dragging():
            self._show_name_tag(
                f"Detector {detector.size_text}",
                self.detector.z,
                self.detector.z,
                self.detector.half_height_mm,
                palette.DETECTOR,
            )
            return

        # The tag is not drawn while a lens is being dragged: it would flicker as the hover
        # state changes under the moving lens. It reappears when the drag ends.
        if self.hovered_index is None or self.element_drag_active:
            self.name_tag.hide()
            return

        state = self.model.state
        cube = single_part_indices(state, self.hovered_index)
        if cube is not None:  # a cage cube is named as one part, above the whole of it
            first, last = state.elements[cube[0]], state.elements[cube[-1]]
            self._show_name_tag(
                instruments.describe_part(state, self.hovered_index),
                drawn_extent_z(first)[0],
                drawn_extent_z(last)[1],
                max(self.drawn_half_height_mm(index) for index in cube),
                self.element_colour(self.hovered_index),
            )
            return
        element = state.elements[self.hovered_index]
        name = mirror_text(element) if isinstance(element, PlacedMirror) else element.name
        if element.label and not isinstance(element, PlacedMirror):
            name = f"{element.label} · {element.usual_name}"  # the user's name, then the part
        if isinstance(element, PlacedObstruction):  # its body and vanes in a few words (#374)
            name = f"{element.label or 'Obstruction'} · {obstructions.description(element)}"
        if isinstance(element, PlacedLens) and option_key_held():
            # Option (Alt) swaps the part number for the supplier, diameter and focal length.
            focal_length_mm = self.model.lens_focal_length_mm(self.hovered_index)
            name = lens_label_text(element, focal_length_mm)
            if element.provenance:  # a datasheet objective: how far to trust it (#355)
                name = f"{element.provenance}, {name}"
        assembly_name = self.model.assembly_name(self.hovered_index)
        if isinstance(element, PlacedMirror) and element.scan is not None:
            name, assembly_name = scanner_hover_text(element), None  # short, so not clipped
        text = name if assembly_name is None else f"{name} · {assembly_name}"
        if isinstance(element, PlacedLens) and element.is_black_box:  # which way round (#299)
            text += f" · {black_box_side_text(element)}"
        if element.is_stop:
            text += " · stop"
        if element.is_back_aperture:
            text += f" · {back_aperture_tag_text(element)}"
        self._show_name_tag(
            text,
            *drawn_extent_z(element),
            self.drawn_half_height_mm(self.hovered_index),
            self.element_colour(self.hovered_index),
        )

    def _show_name_tag(
        self, text: str, front_z: float, back_z: float, top_y: float, element_colour: str
    ) -> None:
        """Put the name tag above what runs from ``front_z`` to ``back_z`` and up to ``top_y``.

        Its box is a shade darker than ``element_colour``.
        """
        plot_item = self.getPlotItem()
        lens_top_centre = plot_item.mapFromScene(
            plot_item.vb.mapViewToScene(QPointF(0.5 * (front_z + back_z), top_y))
        )

        # The drawn box is TAG_TRIM_PX inside the text item at top and bottom, so allow
        # for that when leaving the gap above the lens; never let it poke out of the plot top.
        tag_height = self.name_tag.boundingRect().height()
        tag_bottom = max(
            lens_top_centre.y() - LENS_NAME_GAP_PX + TAG_TRIM_PX,
            tag_height - TAG_TRIM_PX + 2.0,
        )

        self.name_tag.setText(text)
        self.name_tag.box_colour = QColor(element_colour).darker(125)
        self.name_tag.setPos(lens_top_centre.x(), tag_bottom)
        self.name_tag.show()

    def is_over_image_line(self, scene_position: QPointF) -> bool:
        """True if the pointer is within a few pixels of the image line and it can be dragged."""
        if self.image_line_fixed:
            return False
        view_box = self.getPlotItem().vb
        line_scene_x = view_box.mapViewToScene(QPointF(self.image_line.value(), 0.0)).x()
        return abs(scene_position.x() - line_scene_x) <= IMAGE_HOVER_TOLERANCE_PX

    def is_over_source_line(self, scene_position: QPointF) -> bool:
        """True if the pointer is within a few pixels of the source line and it can be dragged."""
        if not self.source_line.movable:
            return False
        view_box = self.getPlotItem().vb
        line_scene_x = view_box.mapViewToScene(QPointF(self.source_line.value(), 0.0)).x()
        return abs(scene_position.x() - line_scene_x) <= IMAGE_HOVER_TOLERANCE_PX

    def is_over_evaluation_line(self, scene_position: QPointF) -> bool:
        """True if the pointer is within a few pixels of the evaluation plane's line."""
        line = self.evaluation_plane.line
        if not line.isVisible():
            return False
        view_box = self.getPlotItem().vb
        line_scene_x = view_box.mapViewToScene(QPointF(line.value(), 0.0)).x()
        return abs(scene_position.x() - line_scene_x) <= IMAGE_HOVER_TOLERANCE_PX

    def update_source_line(self) -> None:
        """Put the source line and caption at the source plane; draggable unless its gap is
        locked. Hidden with no lenses, when there is no gap to set."""
        state = self.model.state
        has_lenses = bool(state.focusing_elements)
        self.source_line.setVisible(has_lenses)
        self.source_label.setVisible(has_lenses)
        self.source_label.set_caption(source_caption(state))
        self.source_line.blockSignals(True)
        self.source_line.setValue(state.source_z)
        self.source_line.blockSignals(False)
        movable = has_lenses and not state.source_gap_locked
        if movable != self.source_line.movable:
            self.source_line.setMovable(movable)
        self.source_label.set_plane_z(state.source_z)

    def on_source_dragged(self) -> None:
        """The source line was dragged: keep it between the axis start and the first lens."""
        self.close_gap_editor()
        state = self.model.state
        if not state.focusing_elements or state.source_gap_locked:
            return
        highest_z = self.model.highest_source_z()
        assert self.guide is not None  # made with the plot
        self.guide.start_plane_drag("source")
        snapped_z = self.guide.snapped(self.source_line.value())
        wanted_z = float(np.clip(snapped_z, AXIS_START_Z, highest_z))
        self.guide.arrived(snapped_z, wanted_z)
        self.model.set_source_z(wanted_z)
        self.source_label.set_plane_z(wanted_z)
        self.changed.emit()

    def place_image_label(self, *_args) -> None:
        """Move the "image" caption to where the image line is."""
        self.image_label.set_plane_z(self.image_line.value())
        self.image_surface.update(self.image_line.value())

    def on_hover(self, scene_position: QPointF) -> None:
        """Track the lens under the pointer; show a left/right arrow over anything draggable.

        While a lens is being placed, move its ghost to the pointer instead.
        """
        if self.placement is not None:
            self.move_ghost(self.placement, scene_position)
            return
        if self.detector.placing:
            self.detector.move_ghost(scene_position)
            return

        view_point = self.getPlotItem().vb.mapSceneToView(scene_position)
        gap = self.gap_dimensions.gap_at(scene_position)
        self.detector.set_hovered(gap is None and self.detector.is_at(view_point))
        hovered_index = (
            None if gap is not None or self.detector.hovered else self.element_index_at(view_point)
        )
        self.set_hovered_element(hovered_index)
        over_medium_gap = gap is None and self.media.on_hover(view_point)  # Immersion tool

        if over_medium_gap or (gap is not None and self.why_gap_is_fixed(gap) is None):
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        elif (
            hovered_index is not None
            or self.is_over_image_line(scene_position)
            or self.is_over_source_line(scene_position)
            or self.is_over_evaluation_line(scene_position)
        ):
            self.viewport().setCursor(Qt.CursorShape.SizeHorCursor)
        elif gap is None and not self.detector.hovered and self.image_surface.is_at(scene_position):
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)  # a click selects it
        else:
            self.viewport().unsetCursor()
        self.place_name_tag()

    def eventFilter(self, watched, event) -> bool:
        """Clear the hover when the pointer leaves the view (no mouse-move event is sent then)."""
        if watched is self.viewport() and event.type() == QEvent.Type.Leave:
            self.set_hovered_element(None)
            self.detector.set_hovered(False)
            if self.detector.placing:
                self.detector.ghost.hide()
            elif self.placement is not None:
                self.placement.set_visible(False)
                assert self.guide is not None  # made with the plot
                self.guide.hide_own_planes()
                self.place_name_tag()
            else:
                self.viewport().unsetCursor()
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------ placing a new lens

    def start_placement(
        self,
        new_lenses: list[AnyElement],
        assembly_name: str | None = None,
        instrument: Instrument | None = None,
    ) -> None:
        """Let the user put new lenses on the axis: their ghost follows the pointer.

        ``new_lenses`` is one lens, or the lenses of a user part (``assembly_name`` is then
        the part's name), which are placed together as one assembly: a live instrument if
        ``instrument``, the part's recipe, is given (#398). They are not in the
        model until the user clicks. Lenses on the bench cannot be dragged meanwhile, so a
        click near one places the new lenses rather than moving it.
        """
        self.cancel_placement()  # in case a previous placement is still going on
        self.close_gap_editor()
        placement = Placement(
            elements=new_lenses, assembly_name=assembly_name, instrument=instrument
        )
        for element in new_lenses:
            ghost = shape_for(self.getPlotItem(), element)
            ghost.set_z_value(GHOST_Z_VALUE)
            placement.ghosts.append(ghost)
        placement.set_visible(False)  # shown once the pointer is over the plot
        self.placement = placement
        # Before the ghost is seen, so that nothing changes size when it is put down.
        self.fit_to_design()
        assert self.guide is not None  # made with the plot
        self.guide.start_placement(new_lenses)
        self.restyle_ray_curves()  # quickly: the ghost repaints them as it moves

        for graphics in self.element_graphics:
            graphics.set_movable(False)
        self.set_hovered_element(None)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor)

        # If the pointer is already over the plot, show the ghost there straight away.
        pointer_in_view = self.viewport().mapFromGlobal(QCursor.pos())
        if self.viewport().rect().contains(pointer_in_view):
            self.move_ghost(self.placement, self.mapToScene(pointer_in_view))

    def move_ghost(self, placement: Placement, scene_position: QPointF) -> None:
        """Centre the ghost on the pointer's z, snapped into the nearest gap it fits in.

        The ghost is hidden while the pointer is outside the plotting area (e.g. over an
        axis). Where the lenses fit nowhere, the ghost is drawn red under the pointer.
        """
        view_box = self.getPlotItem().vb
        if not view_box.sceneBoundingRect().contains(scene_position):
            placement.set_visible(False)
            assert self.guide is not None  # made with the plot
            self.guide.hide_own_planes()
            self.place_name_tag()
            return

        pointer_z = view_box.mapSceneToView(scene_position).x()
        assert self.guide is not None  # made with the plot
        requested_front_z = self.guide.snapped(pointer_z - placement.length_mm / 2.0)
        free_front_z = self.model.free_front_z(
            placement.elements,
            requested_front_z,
            max_back_z=self.image_max_z() - MIN_IMAGE_GAP_MM,
        )
        placement.fits = free_front_z is not None
        placement.move_to(requested_front_z if free_front_z is None else free_front_z)
        self.guide.arrived(requested_front_z, placement.elements[0].z)

        placement.draw()
        placement.set_visible(True)
        self.place_name_tag()

    def on_scene_clicked(self, event) -> None:
        """A left click types a gap or selects a lens; while placing, it puts the new lenses
        where their ghost is."""
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.detector.placing:
            if self.detector.place_at(event.scenePos()):
                self.detector.end_placement()
                self.detector.update()
                self.changed.emit()
                self.detector_placed.emit()
            return
        placement = self.placement
        if placement is None:
            gap = self.gap_dimensions.gap_at(event.scenePos())
            if gap is not None:
                # Open the box once the mouse release has been handled: on Linux, focus
                # moving at the end of the release otherwise reached the new box as a
                # focus-out, which accepts and closes it at once.
                QTimer.singleShot(0, lambda: self.open_gap_editor(gap))
                return
            view_point = self.getPlotItem().vb.mapSceneToView(event.scenePos())
            if self.media.picking_medium is not None:  # the Immersion tool
                self.media.fill_at(view_point)
                return
            on_detector = self.detector.is_at(view_point)
            if not on_detector:
                self.detector.set_selected(False)
            element_index = None if on_detector else self.element_index_at(view_point)
            on_image = (
                not on_detector
                and element_index is None
                and self.image_surface.is_at(event.scenePos())
            )
            if not on_image:
                self.image_surface.set_selected(False)
            self.set_selected_element(element_index)
            # A click in a filled gap selects its medium; anything else clears that.
            elsewhere = element_index is None and not on_detector and not on_image
            self.media.select_at(view_point if elsewhere else None)
            if on_detector:
                self.detector.set_selected(True)
            if on_image:
                self.image_surface.set_selected(True)
            return
        self.move_ghost(placement, event.scenePos())  # the ghost may lag a fast click
        if not (placement.fits and placement.is_visible()):
            return
        try:
            if placement.instrument is None:
                self.model.insert_elements(
                    placement.elements,
                    max_image_z=self.image_max_z(),
                    assembly_name=placement.assembly_name,
                )
            else:
                self.model.insert_instrument(
                    placement.instrument,
                    placement.elements,
                    max_image_z=self.image_max_z(),
                    assembly_name=placement.assembly_name,
                )
        except ValueError as error:  # e.g. a black box with no data for a beam (#268)
            self.message_requested.emit(str(error))
            return  # the ghost stays, so the user can change the beam or Escape
        self._end_placement(placement)
        self.last_placed_elements = placement.elements
        self.rebuild_element_graphics()
        self.changed.emit()
        self.placement_finished.emit(True)

    def update_ghost_elements(self, new_lenses: list[AnyElement]) -> None:
        """Swap the lenses being placed for ones of the same kind (e.g. a new focal length)."""
        if self.placement is None:
            return
        self.placement.elements = new_lenses
        self.placement.draw()
        self.place_name_tag()

    def cancel_placement(self) -> None:
        """Stop placing a lens without adding it (Escape or right click)."""
        if self.detector.placing:
            self.detector.end_placement()
            self.placement_finished.emit(False)
        elif self.placement is not None:
            self._end_placement(self.placement)
            self.placement_finished.emit(False)

    def _end_placement(self, placement: Placement) -> None:
        """Remove the ghost and make the lenses on the bench draggable again."""
        placement.remove()
        self.placement = None
        self.fit_to_design()
        assert self.guide is not None  # made with the plot
        self.guide.stop()
        self.restyle_ray_curves()
        for graphics in self.element_graphics:
            graphics.set_movable(True)
        self.viewport().unsetCursor()
        self.name_tag.hide()

    # ------------------------------------------------------------ user interaction

    def set_image_line_locked(self, locked: bool) -> None:
        """Lock focus on: the image plane is set by the software, so the line cannot be dragged."""
        self.image_line_locked = locked
        self.update_image_line_movable()

    def update_image_line_movable(self) -> None:
        """Let the image line be dragged unless "Lock focus" is on or its gap is locked.

        A line that is not movable gets no hover highlight, so it stays dashed; the arrow
        cursor is suppressed in ``is_over_image_line``. Runs on every redraw, so it changes
        the line only when the answer changes.
        """
        state = self.model.state
        fixed = self.image_line_locked or (bool(state.elements) and state.image_gap_locked)
        fixed = fixed or self.detector.placing  # a click then places, rather than drags
        curved = math.isfinite(state.image_tangential_radius_mm)
        if (fixed, curved) == (self.image_line_fixed, self.image_line_curved):
            return
        self.image_line_curved = curved
        self.image_line_fixed = fixed
        self.image_line.setMovable(not fixed)
        self.restyle_image_line()  # clears any hover look
        if fixed:
            self.viewport().unsetCursor()

    def on_right_click(self, _widget_position) -> None:
        """Ask for the gap or lens menu if the pointer is over one; cancel placing a lens."""
        if self.placement is not None or self.detector.placing:
            self.cancel_placement()
            return
        global_position = QCursor.pos()
        scene_position = self.mapToScene(self.viewport().mapFromGlobal(global_position))
        gap = self.gap_dimensions.gap_at(scene_position)
        if gap is not None:
            self.close_gap_editor()
            self.gap_menu_requested.emit(gap.element_index, global_position)
            return
        if self.source_label.isVisible() and self.source_label.sceneBoundingRect().contains(
            scene_position
        ):
            self.gap_menu_requested.emit(SOURCE_GAP_INDEX, global_position)
            return
        view_point = self.getPlotItem().vb.mapSceneToView(scene_position)
        if self.detector.is_at(view_point):
            self.detector_menu_requested.emit(global_position)
            return
        element_index = self.element_index_at(view_point)
        if element_index is not None:
            self.element_menu_requested.emit(element_index, global_position)
            return
        gap_index = self.media.gap_at(view_point)  # anywhere in a gap, as on its dimension
        if gap_index is not None:
            self.gap_menu_requested.emit(gap_index, global_position)

    def on_element_dragged(self, graphics: ElementGraphics) -> None:
        """A lens was dragged: move it and its block, or swap it with a neighbouring block."""
        # pyqtgraph keeps sending drag events to the item under the mouse even after the
        # graphics were rebuilt (e.g. Del pressed mid-drag); that lens is no longer shown.
        if graphics not in self.element_graphics:
            return
        self.close_gap_editor()
        self.element_drag_active = True
        index = self.element_graphics.index(graphics)
        assert self.guide is not None  # made with the plot
        self.guide.start_element_drag(index)
        wanted_z = self.guide.snapped(graphics.requested_front_z())
        element = self.model.state.elements[index]
        try:
            new_order = self.model.move_element(index, wanted_z)
        except ValueError as error:  # it would move one element of an instrument alone (#377)
            self.message_requested.emit(str(error))
            return
        self.guide.arrived(wanted_z, element.z)
        if new_order is None and abs(element.z - wanted_z) > 1e-6:
            # Held back: if a black box is the reason (it needs air on both sides), say so (#270)
            reason = moving.box_move_refusal(self.model.state, index, wanted_z)
            if reason is not None:
                self.message_requested.emit(reason)
        if new_order is not None:
            # The lens list was reordered; reorder the graphics (and the hover marker) to match,
            # so the item being dragged keeps showing the lens it belongs to.
            self.element_graphics = [self.element_graphics[old_index] for old_index in new_order]
            self.hovered_index = new_order.index(index)
            if self.selected_index is not None:
                self.selected_index = new_order.index(self.selected_index)
            if self.highlighted_element_index is not None:
                self.highlighted_element_index = new_order.index(self.highlighted_element_index)
        self.changed.emit()

    def on_element_drag_finished(self) -> None:
        """The mouse was released after dragging a lens: bring the name tag back."""
        self.element_drag_active = False
        assert self.guide is not None  # made with the plot
        self.guide.stop()
        self.place_name_tag()
        self.drag_finished.emit()

    def is_dragging(self) -> bool:
        """True while the mouse is holding a lens or the source, image or evaluation plane."""
        return (
            self.element_drag_active
            or self.image_line.moving
            or self.source_line.moving
            or self.evaluation_plane.is_dragging()
        )

    def stop_guide(self) -> None:
        """A dragged plane was released: no more snapping."""
        if self.guide is not None:
            self.guide.stop()

    def on_image_dragged(self) -> None:
        """The image line was dragged: keep it behind the last lens and inside the view."""
        self.close_gap_editor()
        state = self.model.state
        minimum_z = state.last_back_z() + MIN_IMAGE_GAP_MM if state.elements else self.z_range[0]
        assert self.guide is not None  # made with the plot
        self.guide.start_plane_drag("image")
        wanted_z = self.guide.snapped(self.image_line.value())
        state.image_z = float(np.clip(wanted_z, minimum_z, self.image_max_z()))
        self.guide.arrived(wanted_z, state.image_z)
        self.changed.emit()
