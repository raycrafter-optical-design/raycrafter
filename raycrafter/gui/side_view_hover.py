"""What is under the pointer in the side view (``raycrafter.gui.side_view``), the elements'
colours (hovered, selected, highlighted) and the name tag shown over an element, for
``SideView`` to inherit.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication

from raycrafter import palette
from raycrafter.core import instruments, obstructions, return_pass
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.detector_parts import short_depth_note
from raycrafter.core.element_drawing import (
    back_aperture_tag_text,
    black_box_side_text,
    lens_label_text,
    mirror_text,
    objective_side_text,
    scanner_hover_text,
)
from raycrafter.core.fold_mirrors import hole_radius_mm, is_mirror_hole
from raycrafter.core.instruments import single_part_indices
from raycrafter.core.section_view import drawn_element
from raycrafter.core.state import (
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.gui.lens_shapes import (
    ApertureShape,
    MirrorShapeOnPlot,
    ObstructionShapeOnPlot,
    drawn_extent_z,
    drawn_half_height_mm,
    ghost_colour,
    mirror_is_at,
    paraxial_grab_margin_mm,
)
from raycrafter.gui.tag_labels import TAG_TRIM_PX, PlaneLabel
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.catalog import DISCONTINUED

LENS_NAME_GAP_PX = 3  # gap between the top of a lens and its name tag
IMAGE_HOVER_TOLERANCE_PX = 6  # a pointer this close to the image line counts as over it


def option_key_held() -> bool:
    """True while Option (Alt on Windows) is held: it changes the lens label under the pointer.

    Qt reports Option as the Alt modifier on macOS too.
    """
    return bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)


# The attributes and methods this mixin uses are SideView's: to the type checker its base is
# ``Any``, so that it takes them on trust.
_SideViewPart: Any = object


class SideViewHover(_SideViewPart):
    """Hover, element colours and name tags of the side view."""

    hovered_index: int | None  # set by ``SideView.__init__``, as are the others
    selected_index: int | None
    name_tag_extent: tuple[float, float, float]  # front z, back z and top y of what is named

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
                mirror = drawn_element(element, self.section)
                assert isinstance(mirror, PlacedMirror)
                found = mirror_is_at(mirror, view_point, mm_per_pixel)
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
        element = drawn_element(self.model.state.elements[index], self.section)
        if isinstance(element, PlacedObstruction):
            reach_mm = obstructions.drawn_reach_mm(self.model.state, element)
            body, vanes = obstructions.side_profile_mm(element, reach_mm)
            return max(abs(value) for value in (*(body or ()), *(vanes or ()), 1.0))
        return drawn_half_height_mm(element, self.open_diameter_mm(index))

    def element_colour(self, index: int) -> str:
        """Blue for a lens (purple in an assembly, as is a mirror in one), grey for an aperture
        (paler while open), steel for a fold mirror, near black for an obstruction, brown
        for one met again on the way back; darker when
        it, or an element joined to it by locked gaps, is under the pointer or highlighted in the
        bench viewer. Selection is shown by a glow instead."""
        element = self.model.state.elements[index]
        # Elements joined by locked gaps move as one, so they are highlighted as one.
        darkened = []
        places = return_pass.layout(self.model.state)
        for marked_index in (self.hovered_index, self.highlighted_element_index):
            if marked_index is not None and marked_index < len(self.model.state.elements):
                block = self.model.block_indices(marked_index)
                darkened += block
                if places is not None:  # a part met twice is one part (#588)
                    darkened += [
                        places.twin(each) for each in block if places.first <= each <= places.last
                    ]
        if has_no_size(element):
            normal, hover = palette.BACK_APERTURE, palette.BACK_APERTURE_HOVER
        elif places is not None and places.is_return(index):
            normal, hover = palette.WAY_BACK_LINE, palette.LENS_HOVER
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
        drawn = self.drawn_state  # made anew each time it is asked for in the x-z section
        places = return_pass.layout(drawn)
        for index, (element, graphics) in enumerate(zip(drawn.elements, self.element_graphics)):
            if isinstance(graphics.shape, ApertureShape):
                graphics.shape.open_diameter_mm = self.open_diameter_mm(index)
            if isinstance(graphics.shape, ObstructionShapeOnPlot):
                assert isinstance(element, PlacedObstruction)
                graphics.shape.reach_mm = obstructions.drawn_reach_mm(self.model.state, element)
                graphics.shape.is_hole = is_mirror_hole(self.model.state, element)
            if isinstance(graphics.shape, MirrorShapeOnPlot):
                assert isinstance(element, PlacedMirror)
                graphics.shape.hole_mm = hole_radius_mm(self.model.state, element)
            is_return = places is not None and places.is_return(index)
            part = places.twin(index) if places is not None and is_return else index
            selected = part == self.selected_index
            graphics.update(element, self.element_colour(index), selected, met_again=is_return)
        self.place_name_tag()

    def set_selected_element(self, element_index: int | None) -> None:
        """Select a lens (None: no lens), redraw the colours and emit ``element_selected``. For one
        met again on the way back of a return pass (#588) that is the part itself, on the first
        pass, whose settings are then shown."""
        if element_index is not None:
            part_index = return_pass.part_index(self.model.state, element_index)
            if part_index != element_index:
                self.message_requested.emit(
                    f"{self.model.state.elements[part_index].name} is met twice: what you change "
                    "here is the lens itself, on both passes"
                )
            element_index = part_index
        if element_index == self.selected_index:
            return
        self.selected_index = element_index
        if len(self.element_graphics) == len(self.model.state.elements):
            self.refresh_element_colours()
        self.gap_dimensions.place()  # a label left out for room shows beside what is selected
        self.cube_ways.place()  # clear of it
        self.element_selected.emit(element_index)

    def point_at_gaps(self, scene_position: QPointF | None) -> None:
        """Show a gap's label that was left out for room while the pointer is over the gap (None:
        the pointer has left the view), and keep the shares beside a cube clear of it."""
        if self.gap_dimensions.set_pointer(scene_position):
            self.cube_ways.place()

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
                    max(drawn_half_height_mm(element) for element in placement.drawn_elements()),
                    ghost_colour(placement),
                )
            else:
                self.name_tag.hide()
            return

        detector = self.model.state.detector
        if self.detector.hovered and detector is not None and not self.is_dragging():
            self._show_name_tag(
                f"Detector {detector.size_text}{short_depth_note(detector)}",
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
        if isinstance(element, PlacedLens) and vendors.is_discontinued(
            element.part_number, element.vendor
        ):
            text += f" · {DISCONTINUED}"
        if isinstance(element, PlacedLens) and element.is_black_box:  # which way round (#299)
            text += f" · {black_box_side_text(element)}"
        if isinstance(element, PlacedLens) and element.is_objective:  # (#648)
            text += f" · {objective_side_text(element)}"
        if return_pass.return_of(state, self.hovered_index) is not None:
            text += " · again, on the way back"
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
        self.name_tag.setText(text)
        self.name_tag.box_colour = QColor(element_colour).darker(125)
        self.name_tag.show()
        self.name_tag_extent = (front_z, back_z, top_y)
        self.place_shown_name_tag()

    def place_shown_name_tag(self) -> None:
        """Put the name tag, if shown, above what it names, which may have moved on screen."""
        if not self.name_tag.isVisible():
            return
        lens_top_centre = self.tag_point(*self.name_tag_extent)
        if lens_top_centre is None:
            self.name_tag.hide()
            return

        # The drawn box is TAG_TRIM_PX inside the text item at top and bottom, so allow
        # for that when leaving the gap above the lens; never let it poke out of the plot top.
        tag_height = self.name_tag.boundingRect().height()
        tag_bottom = max(
            lens_top_centre.y() - LENS_NAME_GAP_PX + TAG_TRIM_PX,
            tag_height - TAG_TRIM_PX + 2.0,
        )
        self.name_tag.setPos(lens_top_centre.x(), tag_bottom)

    def tag_point(self, front_z: float, back_z: float, top_y: float) -> QPointF | None:
        """Where a tag goes for what runs from ``front_z`` to ``back_z`` (mm) and up to
        ``top_y``: the middle of its top, in the plot item's pixels. While zoomed in, the middle
        of what shows of it, or None if it is out of view."""
        if self.zoom.is_zoomed:
            z_min, z_max = self.shown_z_range
            if back_z < z_min or front_z > z_max or top_y < self.shown_y_range[0]:
                return None
            front_z, back_z = max(front_z, z_min), min(back_z, z_max)
        plot_item = self.getPlotItem()
        return plot_item.mapFromScene(
            plot_item.vb.mapViewToScene(QPointF(0.5 * (front_z + back_z), top_y))
        )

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

    def plane_labels(self) -> list[PlaneLabel]:
        """The captions of the planes drawn in the side view (image, source, evaluation)."""
        return [self.image_label, self.source_label, self.evaluation_plane.label]

    def update_plane_labels_hover(self, scene_position: QPointF | None) -> None:
        """Bring a plane's caption to the front while the pointer is over the caption or near
        its line, whether or not the line can be dragged (#537). None: the pointer has left."""
        view_box = self.getPlotItem().vb
        for label in self.plane_labels():
            hovered = False
            if scene_position is not None and label.isVisible():
                line_scene_x = view_box.mapViewToScene(QPointF(label.line.value(), 0.0)).x()
                near_line = abs(scene_position.x() - line_scene_x) <= IMAGE_HOVER_TOLERANCE_PX
                over_label = label.sceneBoundingRect().contains(scene_position)
                hovered = near_line or over_label
            label.set_hovered(hovered)

    def on_hover(self, scene_position: QPointF) -> None:
        """Track the lens under the pointer; show a left/right arrow over anything draggable.

        While a lens is being placed, move its ghost to the pointer instead.
        """
        self.update_plane_labels_hover(scene_position)
        if self.placement is not None:
            self.move_ghost(self.placement, scene_position)
            return
        if self.detector.placing:
            self.detector.move_ghost(scene_position)
            return

        view_point = self.getPlotItem().vb.mapSceneToView(scene_position)
        self.point_at_gaps(scene_position)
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
