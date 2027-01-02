"""Placing a new element in the side view (``raycrafter.gui.side_view``): the ghost that follows
the pointer along the axis until a click places it, for ``SideView`` to inherit.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QCursor

from raycrafter.core import part_focus, return_pass_edits
from raycrafter.core.assemblies import turned_round
from raycrafter.core.gaps import (
    MIN_IMAGE_GAP_MM,
)
from raycrafter.core.instruments import own_parts_reason
from raycrafter.core.placement import light_goes_to_sample_at
from raycrafter.core.state import (
    AnyElement,
    Instrument,
    PlacedLens,
)
from raycrafter.gui.ghost_shadow import GhostShadow
from raycrafter.gui.lens_shapes import (
    Placement,
    shape_for,
)

GHOST_Z_VALUE = 80  # the ghost is drawn above the lenses on the bench


# The attributes and methods this mixin uses are SideView's: to the type checker its base is
# ``Any``, so that it takes them on trust.
_SideViewPart: Any = object


class SideViewPlacement(_SideViewPart):
    """Placing new elements with a ghost that follows the pointer."""

    placement: Placement | None  # set by ``SideView.__init__``, as are the others
    ghosts_turned: bool  # "F" was pressed: what is placed goes on the other way round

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
        click near one places the new lenses rather than moving it. They come turned round if
        the ghost before was, with the same tool (``turn_ghost``).
        """
        self.cancel_placement()  # in case a previous placement is still going on
        self.close_gap_editor()
        if instrument is None:
            new_lenses = self._as_ghosts_are_turned(new_lenses)
        placement = Placement(
            elements=new_lenses,
            assembly_name=assembly_name,
            instrument=instrument,
            section=self.section,
        )
        for element in new_lenses:
            ghost = shape_for(self.getPlotItem(), element)
            ghost.set_z_value(GHOST_Z_VALUE)
            placement.ghosts.append(ghost)
        if self.model.state.return_passes:  # met again on the way back, in reverse order (#588)
            for element in reversed(new_lenses):
                ghost = shape_for(self.getPlotItem(), element)
                ghost.set_z_value(GHOST_Z_VALUE)
                placement.met_again.append(ghost)
        placement.shadow = GhostShadow(self.getPlotItem(), GHOST_Z_VALUE - 1)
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

        placement.pointer = scene_position
        pointer_z = view_box.mapSceneToView(scene_position).x()
        assert self.guide is not None  # made with the plot
        state = self.model.state
        # Pointed at on the way back of a return pass, it goes to that place on the first pass
        requested_front_z = self.guide.snapped(
            return_pass_edits.first_pass_front_z(
                state, pointer_z - placement.length_mm / 2.0, placement.length_mm
            )
        )
        preview = return_pass_edits.preview_placement(
            state,
            placement.elements,
            requested_front_z,
            max_back_z=self.image_max_z() - MIN_IMAGE_GAP_MM,
            instrument=placement.instrument,
        )
        placement.fits = preview.front_z is not None
        placement.note = preview.problem or ("met twice" if preview.met_again else "")
        front_z = requested_front_z if preview.front_z is None else preview.front_z
        if self._face_objective(placement, front_z):
            self.guide.start_placement(placement.elements)  # its focal points have moved
        placement.move_to(front_z)
        self.guide.arrived(requested_front_z, preview.front_z)

        placement.section = self.section  # it may be switched while placing
        placement.draw()
        placement.set_visible(True)
        placement.draw_met_again(preview.met_again)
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
        problem = self._collimate_placed() if placement.is_collimated_when_placed else ""
        self.rebuild_element_graphics()
        self.changed.emit()
        self.placement_finished.emit(True)
        if problem:
            self.message_requested.emit(problem)

    def _collimate_placed(self) -> str:
        """Focus the part just placed (a beam expander) for the selected beam; say why it cannot be
        done, or ""."""
        state = self.model.state
        first = next(
            index
            for index, element in enumerate(state.elements)
            if element is self.last_placed_elements[0]
        )
        try:
            inputs, problem = part_focus.collimated_inputs(state, first)
            self.model.set_instrument_inputs(first, inputs)
        except ValueError as error:
            return str(error)
        count = len(self.last_placed_elements)
        self.last_placed_elements = state.elements[first : first + count]
        return problem

    def update_ghost_elements(self, new_lenses: list[AnyElement]) -> None:
        """Swap the lenses being placed for ones of the same kind (e.g. a new focal length)."""
        self._swap_ghost_elements(self._as_ghosts_are_turned(new_lenses))

    def replace_ghost_as_it_faces(self, new_lens: AnyElement) -> None:
        """Swap the lens being placed for one that faces the way it is to (an objective's new values)."""
        self._swap_ghost_elements([new_lens])

    def _swap_ghost_elements(self, new_lenses: list[AnyElement]) -> None:
        if self.placement is None:
            return
        self.placement.elements = new_lenses
        self.placement.draw()
        self.placement.draw_met_again([])  # until the pointer moves
        self.place_name_tag()

    def _as_ghosts_are_turned(self, new_elements: list[AnyElement]) -> list[AnyElement]:
        """New elements the way round the user has chosen for this tool: as they come, or turned
        round, unless they have one way round only."""
        if not self.ghosts_turned:
            return new_elements
        try:
            return turned_round(new_elements)
        except ValueError:
            return new_elements

    def _face_objective(self, placement: Placement, front_z: float) -> bool:
        """Turn the ghost of a datasheet objective the way the light goes at ``front_z``: to the sample
        where a beam has met a lens or a mirror before it (#648), or the other way if the user has turned it
        ("F"). Returns True if it turned."""
        lens = placement.elements[0]
        if len(placement.elements) > 1 or not isinstance(lens, PlacedLens) or not lens.is_objective:
            return False
        to_sample = light_goes_to_sample_at(self.model.state, front_z) != self.ghosts_turned
        if lens.flipped == to_sample:
            return False
        lens.flipped = to_sample
        self.ghost_turned.emit()
        return True

    def ghost_can_turn(self) -> bool:
        """True if turning what is being placed changes anything ("F")."""
        placement = self.placement
        if placement is None or placement.instrument is not None:
            return False
        try:
            return turned_round(placement.elements) != placement.elements
        except ValueError:
            return False

    def turn_ghost(self) -> None:
        """Turn what is being placed round where it is, as Flip would once it is on the bench; what
        is placed next with the same tool comes that way round too.

        Raises
        ------
        ValueError
            If it has one way round only, saying why. Nothing is changed then.
        """
        placement = self.placement
        if placement is None:
            return
        if placement.instrument is not None:
            raise ValueError(
                own_parts_reason(placement.instrument, placement.assembly_name or "part")
            )
        turned = turned_round(placement.elements)
        if turned == placement.elements:  # the same both ways round
            return
        self.ghosts_turned = not self.ghosts_turned
        placement.elements = turned
        placement.ghosts.reverse()  # each draws its own kind of element
        placement.met_again.reverse()
        assert self.guide is not None  # made with the plot
        self.guide.start_placement(turned)  # its focal points have moved
        if placement.is_visible() and placement.pointer is not None:
            self.move_ghost(placement, placement.pointer)
        self.ghost_turned.emit()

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
