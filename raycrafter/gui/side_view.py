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

The axes have no titles: z runs right and y up (x, in the x-z section), and every length on the
bench is in mm. The y/z button in the bottom-right corner (``raycrafter.gui.view_buttons``) names
the section.

A paraxial (ideal thin) lens is drawn as a line with arrowheads. It has no thickness, so it
can be hovered and dragged a few pixels either side of its line.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor, QFont, QPainter
from PyQt6.QtWidgets import QWidget

from raycrafter import palette
from raycrafter.core import image_gives_way, moving, return_pass, return_pass_edits
from raycrafter.core.analysis import RayPaths
from raycrafter.core.cube_ways import cube_ways, reach_mm, ways_drawing
from raycrafter.core.dispersion import GlassDispersion
from raycrafter.core.field_colours import field_colours
from raycrafter.core.focal_links import gap_notes
from raycrafter.core.focusing import image_z_within_limits
from raycrafter.core.gaps import (
    SOURCE_GAP_INDEX,
    AirGap,
    fixed_in_assembly_reason,
)
from raycrafter.core.height_colours import HEIGHT_CLASS_COUNT, fan_ray_classes
from raycrafter.core.image_surface import image_shape
from raycrafter.core.instruments import single_part_indices
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    DEFAULT_AXIS_Y_RANGE,
    DEFAULT_AXIS_Z_RANGE,
    IMAGE_EDGE_GAP_MM,
    axis_ranges,
    ray_polylines,
    source_caption,
)
from raycrafter.core.scanned_light import drawn_light
from raycrafter.core.section_view import Y_SECTION, drawn_element, drawn_paths, drawn_state
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    OpticalState,
)
from raycrafter.core.stopped_rays import stopped_ends
from raycrafter.gui.bench_zoom import AxisRange, BenchViewBox, BenchZoom
from raycrafter.gui.cube_ways_marks import CubeWaysMarks, elements_mm
from raycrafter.gui.detector_graphics import SideDetector
from raycrafter.gui.evaluation_plane_view import SideEvaluationPlane
from raycrafter.gui.focus_guide_lines import FocusGuideLines
from raycrafter.gui.gap_dimensions import EDITABLE, FIXED, LOCKED, GapDimensions, GapEditor
from raycrafter.gui.image_surface_view import SideImageSurface
from raycrafter.gui.lens_shapes import (
    ElementGraphics,
    LensShape,
    Placement,
    hatch_pitch,
)
from raycrafter.gui.lost_release import forget_scene_drag, release_line
from raycrafter.gui.medium_graphics import MediumGraphics
from raycrafter.gui.mirror_graphics import MirrorGraphics
from raycrafter.gui.plane_guide import PlaneGuide
from raycrafter.gui.ray_curves import style_ray_curves
from raycrafter.gui.return_pass_marks import WayBackMark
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
from raycrafter.gui.side_view_hover import SideViewHover
from raycrafter.gui.side_view_placement import SideViewPlacement
from raycrafter.gui.style import PLOT_BOTTOM_GAP_PX, join_with_gaps, scaled_font, style_plot
from raycrafter.gui.tag_labels import PlaneLabel, TagLabel
from raycrafter.gui.teaching_overlays import TeachingOverlays

SIDE_PLOT_MIN_HEIGHT_PX = 120  # fit the axes even above a tall editor on a small screen
# Space between the top edge and the top of the y axis: the row of the document's name.
SIDE_PLOT_TOP_GAP_PX = 22
TIMING_FONT_SCALE = 2 / 3  # timing text is this fraction of the default axis number size
TICK_FONT_SCALE = 0.9  # the axis numbers are a little smaller than the default
# The image and source lines are under the rays (0) and mirrors (-0.5), and so are their
# captions while not hovered, just above them (#537).
PLANE_LINE_Z_VALUE = -0.8
STOPPED_MARK_PX = 5


class SideView(SideViewHover, SideViewPlacement, pg.PlotWidget):
    """The optical axis, drawn to scale, with draggable lenses and image plane.

    Its methods are in three files: this one (drawing and dragging),
    ``side_view_hover.SideViewHover`` (what is under the pointer, element colours and name
    tags) and ``side_view_placement.SideViewPlacement`` (placing a new element with a ghost
    that follows the pointer).

    The view shows the whole design: ``fit_to_design`` widens it for a design too long or
    tall for the default range (see ``plot_geometry.axis_ranges``). It is called by the main
    window after each change, but not during a drag, so the axes stay still under the mouse.
    The user can zoom in on part of that and pan (``zoom``, a ``bench_zoom.BenchZoom``):
    ``fitted_z_range`` and ``fitted_y_range`` are what fits the design, and say where things can
    be put; ``shown_z_range`` and ``shown_y_range`` are what is on screen.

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
    ghost_turned = pyqtSignal()  # what is being placed is the other way round than it was
    drag_finished = pyqtSignal()
    message_requested = pyqtSignal(str)
    element_selected = pyqtSignal(object)

    def __init__(self, model: OpticalModel) -> None:
        super().__init__(viewBox=BenchViewBox())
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
        self.ghosts_turned = False  # they come turned round ("F"), until the tool is put away
        self.last_placed_elements: list[AnyElement] = []  # put on the bench by the last click
        self.gap_editor: GapEditor | None = None  # set while a gap is being typed

        # The (min, max) of each axis that shows the whole design, in mm; changed only by
        # fit_to_design and extend_z_range. What is on screen is shown_z_range, shown_y_range.
        self.fitted_z_range: AxisRange = DEFAULT_AXIS_Z_RANGE
        self.fitted_y_range: AxisRange = DEFAULT_AXIS_Y_RANGE
        self.zoom = BenchZoom(self)
        self.fit_closely = False  # see set_fit_closely

        # No axis titles: every length on the bench is in mm, and the y/z button names the
        # section. The titles took a lot of room.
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
        side.setXRange(*self.fitted_z_range, padding=0)
        side.setYRange(*self.fitted_y_range, padding=0)
        side.addLine(y=0, pen=pg.mkPen(palette.AXIS_LINE, width=1, style=Qt.PenStyle.DashLine))
        self.setMinimumHeight(SIDE_PLOT_MIN_HEIGHT_PX)

        self._add_items(side)

        side.vb.sigResized.connect(self.place_screen_items)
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

        self.section_switch = SectionSwitch(self)  # y-z or x-z (#449)

        self.ray_curves: list[pg.PlotCurveItem] = []  # one per field, made in update_view
        self.stopped_marks = pg.ScatterPlotItem(symbol="x", size=STOPPED_MARK_PX)
        self.stopped_marks.setZValue(1)
        # A click on a cross is for the lens under it: the item would keep it
        self.stopped_marks.mouseClickEvent = lambda event: event.ignore()
        side.addItem(self.stopped_marks)
        # "Colour by height" (#360, set by the main window): the one field's rays are
        # drawn with a curve per height in the pupil instead, in ``palette.HEIGHT_COLOURS``.
        self.colour_by_height = False
        self.curves_by_height = False  # whether the curves are drawn so now
        self.teaching = TeachingOverlays(self.getPlotItem())  # drawn by the main window
        self.focus_guides = FocusGuideLines(side)  # likewise, on the slow path (#495)
        self.gap_dimensions = GapDimensions(side)
        self.gap_dimensions.selected_index = lambda: self.selected_index
        self.detector = SideDetector(self)
        self.mirror = MirrorGraphics(self.getPlotItem())
        self.media = MediumGraphics(self)  # immersion media in the gaps
        self.way_back = WayBackMark(self)  # what is met again behind a mirror (#588)
        self.cube_ways = CubeWaysMarks(side)  # what leaves cubes the other way (#592)
        self.role_markers: RoleMarkers | None = None  # made once the name tag exists
        self.guide: PlaneGuide | None = None  # likewise

        self.image_surface = SideImageSurface(self)  # a curved image, and its selection
        self.image_line = pg.InfiniteLine(
            angle=90,
            movable=True,
            pen=self._image_line_pen(),
            hoverPen=pg.mkPen(palette.IMAGE, width=3),
        )
        self.image_line.setZValue(PLANE_LINE_Z_VALUE)
        side.addItem(self.image_line)
        self.image_line_curved = False  # its pen shows whether the image is

        # The "image" caption is a separate item at a fixed height, moved with the line.
        # (The line's built-in label re-anchors itself on every move, so the text bounced.)
        self.image_label = PlaneLabel(side, "image", palette.IMAGE, self.image_line)
        self.place_image_label()

        # The source plane: dashed, and captioned at the top as the image plane is.
        self.source_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(palette.SOURCE, width=2, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(palette.SOURCE, width=2),
        )
        self.source_line.setZValue(PLANE_LINE_Z_VALUE)
        side.addItem(self.source_line)
        self.source_label = PlaneLabel(side, "source", palette.SOURCE, self.source_line)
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
        curved = not image_shape(self.drawn_state).is_flat_in_side_view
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
            incoming=[drawn_element(element, self.section) for element in self.placement.elements]
            if self.placement is not None
            else (),
            reach_y=reach_mm(self.drawn_state) if self.cube_ways.switched_on else 0.0,
        )
        if (z_range, y_range) == (self.fitted_z_range, self.fitted_y_range):
            return
        self.fitted_z_range, self.fitted_y_range = z_range, y_range
        self.zoom.follow_fitted_ranges()

    @property
    def shown_z_range(self) -> AxisRange:
        """The (min, max) of the z axis on screen (mm): all of it unless zoomed in."""
        return self.fitted_z_range if self.zoom.ranges is None else self.zoom.ranges[0]

    @property
    def shown_y_range(self) -> AxisRange:
        """The (min, max) of the y axis on screen (mm): all of it unless zoomed in."""
        return self.fitted_y_range if self.zoom.ranges is None else self.zoom.ranges[1]

    def apply_shown_ranges(self) -> None:
        """Put ``shown_z_range`` and ``shown_y_range`` on screen, and move what is placed in
        pixels to match. Only redraws, as it runs on every step of a zoom or a pan."""
        for label in self.plane_labels():
            label.held_at_edge = not self.zoom.is_zoomed
        self.gap_dimensions.shows_gaps_out_of_view = not self.zoom.is_zoomed
        self.getPlotItem().vb.setRange(
            xRange=self.shown_z_range, yRange=self.shown_y_range, padding=0
        )
        self.place_screen_items()

    def extend_z_range(self, z_max: float) -> None:
        """Show the axis on to ``z_max`` (mm), while something is dragged off the right-hand
        edge; ``fit_to_design`` settles the range once it is released."""
        self.fitted_z_range = (self.fitted_z_range[0], max(self.fitted_z_range[1], z_max))
        self.zoom.end_z_at(z_max)
        self.apply_shown_ranges()

    def set_fit_closely(self, closely: bool) -> None:
        """End the z axis just beyond the design (while the view is narrow), or as usual."""
        self.fit_closely = closely
        self.fit_to_design()

    def image_max_z(self) -> float:
        """The furthest z (mm) the image plane can be dragged to: just inside the right edge of
        the whole view, whatever is zoomed in on."""
        return self.fitted_z_range[1] - IMAGE_EDGE_GAP_MM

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
        light_drawn = drawn_light(self.model.state, field_paths, self.section)
        if self.curves_by_height:
            field_rays = ray_polylines(light_drawn[0], self.section)
            classes = fan_ray_classes(len(field_rays))
            ray_groups = [
                [ray for ray, ray_class in zip(field_rays, classes) if ray_class == height_class]
                for height_class in range(HEIGHT_CLASS_COUNT)
            ]
        else:
            ray_groups = [ray_polylines(paths, self.section) for paths in light_drawn]
        self._match_ray_curve_count(len(ray_groups))
        for rays, curve in zip(ray_groups, self.ray_curves):
            ray_z, ray_y = join_with_gaps([z for z, _ in rays], [y for _, y in rays])
            curve.setData(ray_z, ray_y)
        self.restyle_ray_curves()
        self._mark_stopped_rays(light_drawn)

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
        self.mirror.update(self.drawn_state)
        self.media.update()
        self.way_back.update()

        self.refresh_element_colours()
        self.update_gap_dimensions()
        self.update_cube_ways(field_paths)

    def _mark_stopped_rays(self, light_drawn: list[RayPaths]) -> None:
        """A small cross where a ray is stopped, so that it is not taken for a fault."""
        places: list[dict] = []
        for paths, field_colour in zip(light_drawn, field_colours(self.model.state)):
            across = paths.x if self.section != Y_SECTION else paths.y
            colours = [(field_colour, np.full(paths.z.shape[1], True))]
            if self.curves_by_height:
                classes = fan_ray_classes(paths.z.shape[1])
                colours = [(c, classes == n) for n, c in enumerate(palette.HEIGHT_COLOURS)]
            for colour, rays in colours:
                pen = pg.mkPen(colour, width=1.3)
                ends = stopped_ends(paths.z[:, rays], across[:, rays])
                places += [{"pos": end, "pen": pen} for end in zip(*ends)]
        self.stopped_marks.setData(places)

    def update_cube_ways(self, field_paths: list[RayPaths]) -> None:
        """Draw the light that leaves beam splitter cubes the other way, if it is switched on."""
        ways = cube_ways(self.model.state) if self.cube_ways.switched_on else []
        if not ways:
            self.cube_ways.clear()
            return
        state = self.drawn_state
        self.cube_ways.show_ways(
            ways_drawing(state, ways, drawn_paths(field_paths, self.section)),
            field_colours(self.model.state),
            state.selected_field_index,
            elements_mm(state),
        )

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
        faded = self.teaching.active and self.section == Y_SECTION  # drawn in y-z only
        self.stopped_marks.setOpacity(palette.FADED_RAY_ALPHA if faded else 1.0)
        style_ray_curves(
            self.ray_curves,
            colours,
            highlighted_indices=highlighted,
            ray_total=ray_total,
            settled=self.rays_settled and self.placement is None and not self.zoom.is_moving,
            faded=faded,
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
        self.viewport().update()  # its margins too, which a moved picture does not repaint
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

        A gap met again on the way back of a return pass is left out, as it repeats one of the
        way there.

        The source gap is left out while it is locked at 0 mm (the fields are then simply
        defined at the first lens).
        """
        state = self.model.state
        # The gaps inside a cage cube are how it is built, not distances the user sets.
        places = return_pass.layout(state)
        shown_gaps = [
            gap
            for gap in self.model.air_gaps()
            if not (gap.in_assembly and single_part_indices(state, gap.element_index))
            and not (places is not None and places.repeats_a_gap(gap.element_index))
        ]
        source_gap = self.model.source_gap()
        if source_gap is not None and not (source_gap.locked and source_gap.width_mm == 0.0):
            shown_gaps = [source_gap, *shown_gaps]
        notes = gap_notes(self.model.state, self.point_out_off_focus)
        self.gap_dimensions.update(shown_gaps, self.gap_label_style, notes)
        if self.gap_editor is not None and self.gap_editor.is_open:  # its label may have moved
            self.gap_editor.move_to(self._gap_label_centre(self.gap_editor.element_index))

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

    def place_screen_items(self, *_args) -> None:
        """Move what is placed or sized in screen pixels, after a new size or range of the view:
        the grid, the gap dimensions, the tags, and the room to take hold of thin elements. A gap
        box follows its label: a text elsewhere in the window can resize the view while a gap is
        typed."""
        self.update_grid()
        self.timings.place()
        self.gap_dimensions.place()
        if self.gap_editor is not None:
            self.gap_editor.move_to(self._gap_label_centre(self.gap_editor.element_index))
        for graphics in self.element_graphics:
            graphics.place_drag_region()
        if self.role_markers is not None and self.guide is not None:
            self.place_shown_name_tag()
            self.role_markers.update()
            self.guide.place()
        self.way_back.update()
        self.cube_ways.place()

    def why_gap_is_fixed(self, gap: AirGap) -> str | None:
        """Why this gap cannot be typed, in words for the user; None if it can."""
        places = return_pass.layout(self.model.state)
        if places is not None and not gap.from_source:  # one on the way back is the first pass's
            gap = self.model.air_gaps()[places.first_pass_gap(gap.element_index)]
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
        centre = self._gap_label_centre(gap.element_index)
        self.gap_editor = GapEditor(gap, centre, parent=self.viewport())
        self.gap_editor.accepted.connect(self.set_gap)
        self.gap_editor.closed.connect(self.on_gap_editor_closed)
        self.gap_editor.step_requested.connect(self.on_gap_step_requested)

    def on_gap_step_requested(self, element_index: int, step: int) -> None:
        """Tab or Shift+Tab in a gap box: open the box of the next (or previous) gap along the
        axis that can be typed, after the value just accepted has been drawn. Past the last
        (or first) such gap, no box opens (#303)."""
        QTimer.singleShot(0, lambda: self.open_next_gap_editor(element_index, step))

    def open_next_gap_editor(self, element_index: int, step: int) -> None:
        """Open the box of the first gap after (``step`` 1) or before (-1) the gap behind this
        lens, in the order of the labels, that can be typed."""
        if self.gap_editor is not None:  # another box was opened meanwhile
            return
        shown = self.gap_dimensions.gaps
        indices = [gap.element_index for gap in shown]
        if element_index not in indices:
            return
        position = indices.index(element_index) + step
        while 0 <= position < len(shown):
            if self.why_gap_is_fixed(shown[position]) is None:
                self._reveal_gap(shown[position].element_index)
                self.open_gap_editor(shown[position])
                return
            position += step

    def _reveal_gap(self, element_index: int) -> None:
        """Pan a zoomed view to this gap if it is out of view. Read afresh from the model, as the
        value typed in the box before may have moved it and not be drawn yet."""
        if element_index == SOURCE_GAP_INDEX:
            gap = self.model.source_gap()
        else:
            gap = self.model.air_gaps()[element_index]
        if gap is not None:
            self.zoom.reveal(gap.start_z, gap.end_z)

    def _gap_label_centre(self, element_index: int) -> QPointF:
        """Where a gap's label is in the view (pixels), for the gap box laid over it."""
        return QPointF(self.mapFromScene(self.gap_dimensions.label_scene_centre(element_index)))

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

    # ------------------------------------------------------------- hover and colours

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

    def eventFilter(self, watched, event) -> bool:
        """Zoom and pan; clear the hover when the pointer leaves the view (no mouse-move event is
        sent then)."""
        if watched is self.viewport() and self.zoom.handle_event(event):
            return True
        if watched is self.viewport() and event.type() == QEvent.Type.Leave:
            self.set_hovered_element(None)
            self.point_at_gaps(None)
            self.update_plane_labels_hover(None)
            self.detector.set_hovered(False)
            if self.detector.placing:
                self.detector.hide_ghost()
            elif self.placement is not None:
                self.placement.set_visible(False)
                assert self.guide is not None  # made with the plot
                self.guide.hide_own_planes()
                self.place_name_tag()
            else:
                self.viewport().unsetCursor()
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------ placing a new lens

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
        curved = not image_shape(self.drawn_state).is_flat_in_side_view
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
            new_order = self.model.move_element(index, wanted_z, push_image_plane=True)
        except ValueError as error:  # it would move one element of an instrument alone (#377)
            self.message_requested.emit(str(error))
            return
        self.guide.arrived(wanted_z, element.z)
        if new_order is None and abs(element.z - wanted_z) > 1e-6:
            # Held back: if a black box is the reason (it needs air on both sides), say so (#270)
            # or the return pass, which cannot follow (#588)
            state = self.model.state
            asked = {"element_index": index, "requested_front_z": wanted_z}
            with image_gives_way.for_edit(state, self.model.focus_is_locked, "move_element", asked):
                reason = moving.box_move_refusal(
                    state, index, wanted_z, push_image_plane=True
                ) or return_pass_edits.drag_refusal(state, index, wanted_z)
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

    def end_drag(self) -> None:
        """Let go of whatever is held, as a release of the mouse does."""
        for graphics in self.element_graphics:
            graphics.region.moving = False
        for line in (self.image_line, self.source_line, self.evaluation_plane.line):
            release_line(line)
        forget_scene_drag(self.scene())
        if self.element_drag_active:
            self.on_element_drag_finished()

    def stop_guide(self) -> None:
        """A dragged plane was released: no more snapping."""
        if self.guide is not None:
            self.guide.stop()

    def on_image_dragged(self) -> None:
        """The image line was dragged: keep it behind the last lens and inside the view."""
        self.close_gap_editor()
        state = self.model.state
        assert self.guide is not None  # made with the plot
        self.guide.start_plane_drag("image")
        wanted_z = self.guide.snapped(self.image_line.value())
        state.image_z = image_z_within_limits(
            state, wanted_z, self.image_max_z(), lowest_z_when_empty=self.fitted_z_range[0]
        )
        self.guide.arrived(wanted_z, state.image_z)
        self.changed.emit()
