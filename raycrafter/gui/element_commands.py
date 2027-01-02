"""What the main window does to elements, the detector, gaps and fields when the user asks:
the element, gap and detector menus and their actions, placement, focusing, for
``MainWindow`` (``raycrafter.gui.main_window``) to inherit.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import (
    QInputDialog,
    QMenu,
    QMessageBox,
)

from raycrafter.core.black_box import check_black_box_wavelengths
from raycrafter.core.element_drawing import black_box_side_text, objective_side_text
from raycrafter.core.focal_links import SCANNER, put_source_on_focus_text, source_link
from raycrafter.core.focusing import SourceOffFocusError, sample_gap_index
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.return_pass import is_met_twice, layout, part_index
from raycrafter.core.state import AnyElement, Instrument, PlacedLens
from raycrafter.gui.element_menu import build_element_menu
from raycrafter.gui.field_controls import GUIDE_RAYS, GUIDE_RAYS_LONG_NAMES
from raycrafter.gui.gaps_window import MENU_ENTRY as GAPS_ENTRY
from raycrafter.gui.user_part_dialog import UserPartDialog

STATUS_MESSAGE_MS = 5000


# The attributes and methods this mixin uses are MainWindow's: to the type checker its base is
# ``Any``, so that it takes them on trust.
_MainWindowPart: Any = object


def _facing_text(lens: PlacedLens) -> str | None:
    """Which way round a black box or a datasheet objective is, in words; None for any other lens."""
    return black_box_side_text(lens) or objective_side_text(lens)


class ElementCommands(_MainWindowPart):
    """The main window's commands on the bench's elements, gaps and fields."""

    def start_element_placement(
        self,
        new_lenses: list[AnyElement],
        assembly_name: str | None = None,
        instrument: Instrument | None = None,
    ) -> None:
        """Make new elements (a lens, an aperture or a user part) follow the pointer until a
        click; with ``instrument`` (a part's recipe), they go on as that live instrument.

        A black box with no data for a beam gets no ghost: the reason is shown instead (#268).
        """
        try:
            check_black_box_wavelengths(
                new_lenses, [light.wavelength_nm for light in self.model.state.fields]
            )
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.side_view.start_placement(new_lenses, assembly_name, instrument)
        self.show_placement_hint(assembly_name or new_lenses[0].name)

    def show_placement_hint(self, name: str) -> None:
        """Say in the status bar how to place what follows the pointer, and which way round a
        black box or a datasheet objective is."""
        ghost = self.side_view.placement
        first = ghost.elements[0] if ghost is not None and len(ghost.elements) == 1 else None
        facing = _facing_text(first) if isinstance(first, PlacedLens) else None
        turning = " F turns it round." if self.side_view.ghost_can_turn() else ""
        self.statusBar().showMessage(
            f"Click on the axis to place {name}{f' ({facing})' if facing else ''}.{turning} "
            "Esc or right-click to cancel."
        )

    def flip_ghost_or_hovered(self) -> None:
        """F: turn round what is being placed, or else the element under the pointer. While a
        replacement is being chosen in the browser that is the lens to be replaced, as the new
        one goes in the same way round."""
        ghost = self.side_view.placement
        if ghost is None:
            to_replace = self.tools.lens_to_replace
            if to_replace is not None and self.side_view.hovered_index is None:
                for index, element in enumerate(self.model.state.elements):
                    if element is to_replace:
                        self.flip_lens(index)
                return
            self.act_on_hovered_element(self.flip_lens)
            return
        try:
            self.side_view.turn_ghost()
        except ValueError as error:  # it has one way round only
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        if ghost.instrument is None:
            self.show_placement_hint(ghost.assembly_name or ghost.elements[0].name)

    def act_on_hovered_element(self, action: Callable[[int], None]) -> None:
        """Keyboard shortcuts: run ``action(index)`` for the lens under the pointer, if any."""
        if self.side_view.hovered_index is not None:
            action(self.side_view.hovered_index)

    def delete_under_pointer(self) -> None:
        """Del: remove the detector or the element under the pointer, if either is; else
        empty the selected gap of its medium."""
        if self.side_view.detector.hovered:
            self.remove_detector()
        elif self.side_view.hovered_index is None and self.side_view.media.selected_gap is not None:
            self.tools.remove_selected_medium()
        else:
            self.act_on_hovered_element(self.delete_element)

    def remove_detector(self) -> None:
        """Take the detector off the image plane, if there is one."""
        if self.model.state.detector is None:
            return
        self.model.remove_detector()
        self.side_view.detector.set_hovered(False)
        self.request_update()

    def show_detector_menu(self, global_position: QPoint) -> None:
        """Pop up the actions for the detector at the pointer."""
        self.build_detector_menu().exec(global_position)

    def build_detector_menu(self) -> QMenu:
        """The detector's context menu."""
        menu = QMenu(self)
        menu.addAction("Remove detector\tDel").triggered.connect(self.remove_detector)
        name_action = menu.addAction("Name\u2026")
        detector = self.model.state.detector
        name_action.setEnabled(detector is not None and detector.part_number is None)
        name_action.triggered.connect(self.ask_detector_name)
        return menu

    def ask_detector_name(self) -> None:
        """Ask for the name of a custom detector (blank: its usual one), and set it."""
        detector = self.model.state.detector
        assert detector is not None
        name, accepted = QInputDialog.getText(
            self, "Name", "Name (blank: Custom detector):", text=detector.label
        )
        if accepted:
            self.model.set_detector(label=name)
            self.request_update()

    def move_element_to(self, element_index: int, front_z: float) -> None:
        """Put an element exactly somewhere (the menu's "Move to"), or say why it cannot go."""
        try:
            self.model.move_to(element_index, front_z)
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.side_view.rebuild_element_graphics()  # the order may have changed
        self.request_update()

    def set_stop(self, element_index: int | None) -> None:
        """Make an element the aperture stop, or have none."""
        try:
            self.model.set_stop(element_index)
        except ValueError as error:  # it would open an instrument's aperture, for example
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        if element_index is not None and not self.model.state.fields_fill_stop:
            self.statusBar().showMessage(
                'To aim the fields at the stop, tick "Fields fill the stop" in the field panel (R)',
                STATUS_MESSAGE_MS,
            )
        self.request_update()

    def set_back_aperture(self, element_index: int | None) -> None:
        """Mark an element as the back aperture, and show its tab; or mark none."""
        self.model.set_back_aperture(element_index)
        if element_index is not None:
            self.show_tab(self.back_aperture_panel)  # if the mode shows it
        self.request_update()

    def delete_element(self, element_index: int) -> None:
        """Remove one element (a lens, an aperture or a fold mirror), or say why not. A cage
        cube's element removes the whole cube: it is one part to the user. So is a lens met twice."""
        name = self.model.state.elements[element_index].name
        was_met_twice = is_met_twice(self.model.state, element_index)
        try:
            self.model.delete_element(element_index)
        except ValueError as error:  # it would leave a black box beside water, for example
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        if was_met_twice:
            self.statusBar().showMessage(
                f"{name} is gone from both passes of the light", STATUS_MESSAGE_MS
            )
        self.side_view.rebuild_element_graphics()
        self.request_update()

    def flip_lens(self, element_index: int) -> None:
        """Turn one lens around; an element in an assembly turns the whole assembly round."""
        # One met again on the way back (#588) is the part itself, which its assembly holds
        element_index = part_index(self.model.state, element_index)
        flipped = self.model.state.elements[element_index]
        in_assembly = flipped.assembly_id is not None
        try:
            if in_assembly:
                self.model.flip_assembly(element_index)
            else:
                self.model.flip_lens(element_index)  # does nothing to an aperture
        except ValueError as error:  # it would overlap a neighbour, for example
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        if in_assembly:
            self.side_view.rebuild_element_graphics()  # the elements inside it changed order
        element = self.model.state.elements[element_index]
        facing = None
        if not in_assembly and isinstance(element, PlacedLens):
            facing = _facing_text(element)
        if facing is not None:  # a black box or an objective: say which way round it now is (#299)
            self.statusBar().showMessage(f"{element.name}: {facing}", STATUS_MESSAGE_MS)
        self.request_update()

    def make_plossl(self, element_index: int) -> None:
        """Turn a lens into a Plossl pair and refocus, or say why that is not possible."""
        try:
            self.model.make_plossl(element_index)
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.side_view.rebuild_element_graphics()
        if not self.model.state.image_gap_locked:
            with contextlib.suppress(ValueError):
                self.model.autofocus(
                    move_source=False
                )  # the pair has a new focal length: the focus is stale
        self.request_update()

    def make_assembly(self, element_index: int) -> None:
        """Make the lenses joined to this one by locked gaps into one assembly."""
        block = self.model.block_indices(element_index)
        try:
            self.model.make_assembly(block[0], block[-1])
        except ValueError as error:  # it would take in an instrument, for example
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.request_update()

    def split_assembly(self, element_index: int) -> None:
        """Dissolve a lens's assembly (e.g. a Plossl pair), unlocking the gaps inside it."""
        try:
            self.model.split_assembly(element_index)
        except ValueError as error:  # an instrument's (#377)
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.request_update()

    def save_as_user_part(self, element_index: int) -> None:
        """Ask for a name, then save the lens, or its assembly, as a user part.

        For a lens saved on its own the vendor and part number are asked for too (not for a
        window or a black box, which keep theirs). If a part of that name exists, ask before
        replacing it.
        """
        element = self.model.state.elements[element_index]
        vendor = part_number = None
        lone_lens = element if isinstance(element, PlacedLens) else None
        if (
            lone_lens
            and lone_lens.assembly_id is None
            and lone_lens.window is None
            and not lone_lens.is_black_box
        ):
            answers = UserPartDialog.ask(self, lone_lens)
            if answers is None:
                return
            name, vendor, part_number = answers
        else:
            suggested = self.model.assembly_name(element_index) or element.name
            name, accepted = QInputDialog.getText(
                self, "Save as user part", "Name of the new user part:", text=suggested
            )
            if not accepted:
                return
        name = name.strip()
        if not name:
            return
        overwrite = False
        if any(part.name == name for part in self.model.user_parts()):
            answer = QMessageBox.question(
                self,
                "Replace user part?",
                f"There is already a user part called {name!r}. Replace it?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        try:
            file_path = self.model.save_user_part(
                element_index, name, overwrite, vendor, part_number
            )
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Could not save the part: {error}", STATUS_MESSAGE_MS)
            return
        self.statusBar().showMessage(f"Saved user part {name!r} to {file_path}", 8000)

    def show_element_menu(self, element_index: int, global_position: QPoint) -> None:
        """Pop up the actions for one lens at the pointer."""
        self.build_element_menu(element_index).exec(global_position)

    def build_element_menu(self, element_index: int) -> QMenu:
        """The context menu for one element (see ``element_menu.build_element_menu``)."""
        return build_element_menu(self, element_index)

    def show_gap_menu(self, element_index: int, global_position: QPoint) -> None:
        """Pop up the actions for the gap behind one element at the pointer."""
        self.build_gap_menu(element_index).exec(global_position)

    def build_gap_menu(self, element_index: int) -> QMenu:
        """The context menu for the gap behind one element: Lock or Unlock gap, its medium, and
        optimise it.

        ``element_index`` is SOURCE_GAP_INDEX for the gap from the source plane to the first lens.

        The gaps inside an assembly cannot be unlocked, and the gap to the image plane
        cannot be locked while "Lock focus" is on, as both would set the image plane.
        """
        if element_index == SOURCE_GAP_INDEX:
            gap = self.model.source_gap()
            if gap is None:
                return QMenu(self)  # no lenses: no gap from the source plane
        else:
            places = layout(self.model.state)
            if places is not None:  # a gap on the way back is one of the first pass (#588)
                element_index = places.first_pass_gap(element_index)
            gap = self.model.air_gaps()[element_index]
        menu = QMenu(self)
        if gap.locked:
            action = menu.addAction("Unlock gap")
            action.setEnabled(not gap.in_assembly)
        else:
            action = menu.addAction("Lock gap")
            action.setEnabled(not (gap.to_image and self.lock_focus_button.isChecked()))
        action.triggered.connect(lambda: self.set_gap_locked(element_index, not gap.locked))
        self.tools.add_medium_menu(menu, element_index)
        state = self.model.state
        if element_index == SOURCE_GAP_INDEX and state.light_guide is not None:
            self.add_guide_rays_menu(menu)
        # An object plane, or a scanner in front of the lenses, is a thing to put on F; a bare
        # source plane is not offered unless autofocus refuses for it (``SourceFocusOffer``).
        link = source_link(state)
        is_scanner_gap = (
            link is not None and link.plane == SCANNER and element_index == link.gap_index
        )
        if is_scanner_gap or (element_index == SOURCE_GAP_INDEX and state.has_finite_object):
            put_text = put_source_on_focus_text(state)
            if put_text is not None:
                menu.addSeparator()
                action = menu.addAction(put_text)
                action.triggered.connect(self.put_source_on_focus)
        if not gap.to_image:  # autofocus is what optimises the gap to the image plane
            menu.addSeparator()
            self.gap_optimiser.add_menu_entries(menu, element_index)
        else:
            menu.addSeparator()
        action = menu.addAction(GAPS_ENTRY)
        action.triggered.connect(lambda: self.show_gaps_window(element_index))
        return menu

    def add_guide_rays_menu(self, menu: QMenu) -> None:
        """Add the light guide's "Rays" submenu: cones from points of the core, or beams across
        it, the current one checked (the Field panel's Rays box)."""
        guide = self.model.state.light_guide
        assert guide is not None
        submenu = menu.addMenu("Fibre rays")
        assert submenu is not None
        for _short, rays in GUIDE_RAYS:
            action = submenu.addAction(GUIDE_RAYS_LONG_NAMES[rays])
            action.setCheckable(True)
            action.setChecked(rays == guide.rays)
            action.triggered.connect(lambda _checked=False, rays=rays: self.set_guide_rays(rays))

    def set_guide_rays(self, rays: str) -> None:
        """Make the light guide draw ``rays`` (the Rays box's choice, here from a menu)."""
        self.field_editor.guide_rays_box.setCurrentIndex(
            self.field_editor.guide_rays_box.findData(rays)
        )

    def put_source_on_focus(self) -> None:
        """Put the source plane, or the scanner in front of the lenses, on the first lens's front
        focal point (the scanner on a scan lens's scan plane), or say why not."""
        try:
            self.model.put_source_on_focus()
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.side_view.rebuild_element_graphics()  # a scanner may have passed a fold mirror
        self.request_update()

    def set_gap_locked(self, element_index: int, locked: bool) -> None:
        """Lock or unlock the gap behind an element, or say why that is not allowed."""
        try:
            if element_index == SOURCE_GAP_INDEX:
                self.model.set_source_gap_locked(locked)
            else:
                self.model.set_gap_locked(element_index, locked)
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.request_update()

    def run_autofocus(self) -> None:
        """Move the image plane to focus (``OpticalModel.autofocus``), or say why not."""
        image_z_before = self.model.state.image_z
        try:
            focus_z = self.model.autofocus()
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            if isinstance(error, SourceOffFocusError):
                self.source_focus_offer.offer(str(error))
            return
        self.source_focus_offer.hide()
        sample_gap = (
            sample_gap_index(self.model.state) if self.model.state.image_gap_locked else None
        )
        if sample_gap is None:
            message = self.gap_optimiser.describe_image_plane(focus_z)
        elif focus_z == image_z_before:  # in focus already, or no light to focus
            message = ""
        else:
            width_mm = self.model.air_gaps()[sample_gap].width_mm
            message = f"Glass and image plane moved together: {width_mm:.3f} mm to the glass"
        if message:
            self.statusBar().showMessage(message, STATUS_MESSAGE_MS)
        self.request_update()

    def choose_focus_criterion(self, criterion: str) -> None:
        """Set what the Focus button and "Lock focus" take as best, and focus by it."""
        self.model.focus_criterion = criterion
        if not self.lock_focus_button.isChecked():  # it focuses as it redraws
            self.run_autofocus()
        self.request_update()

    def name_element(self, element_index: int, name: str) -> None:
        """Give an element the user's name (blank: its usual name), as one undo step."""
        self.model.set_label(element_index, name)
        self.request_update()

    def delete_fields(self, field_indices: list[int]) -> None:
        """Remove fields (the bench viewer's Delete); at least one always remains."""
        self.model.remove_fields(field_indices)
        self.field_editor.refresh()
        self.request_update()
