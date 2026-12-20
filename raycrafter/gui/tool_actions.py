"""What the tools of the palette do: the link between the palette, the context bar and the bench.

Choosing a tool shows its settings in the context bar and starts it:

- Move: lenses can be dragged, hovered, right-clicked and selected (the default). While a
  paraxial lens is selected, the context bar shows its focal length and diameter, and changing
  them changes the lens at once. Its aberrations are in the aberrations panel (#323,
  ``gui.aberration_actions``).
- Add paraxial lens: a ghost of a paraxial lens (default focal length and diameter) follows
  the pointer and the context bar stays empty; a click places it and goes back to Move with
  the new lens selected, when the bar shows its settings. Another needs the tool chosen again.
- Add user part: a ghost of the part chosen in the context bar's drop-down follows the
  pointer; a click places it. Rename and Delete beside the drop-down act on the saved part
  it shows (``rename_chosen_user_part``, ``delete_chosen_user_part``); Delete asks first.
  New designs a glass singlet and saves it as a part (``make_singlet_part``, #368).
- Add aperture: the same, for an open aperture. While an aperture is selected with Move, the
  context bar shows its diameter slider.
- Add obstruction (#374): the same, for an obstruction with the body and spider vanes in the
  context bar, which shows them again while it is selected with Move.
- Add mirror: the same, for a mirror of the shape, size, face and angles (or curvature) in the context
  bar. While a mirror is selected with Move, the bar shows its settings. The side view stays
  straight: the mirror is drawn at its true angle and the path carries on past it.
- Add detector: the context bar shows the shape and size of the detector to be placed, and
  its ghost follows the pointer; the click puts the image plane there with it, and goes back
  to Move with the detector selected, when the bar shows the same settings and Remove. With
  a detector on the bench already, the tool starts from that one, and moves it.
- Add catalogue lens: choose a lens from the left drawer. A click places the ghost
  and leaves the catalogue open for another choice. Escape or V returns to Move.
- Add window (from the Lens button's menu): the same as a mirror, for a window of the
  diameter, thickness, material and coating in the context bar (``window_settings``).
- Add objective (from the Lens button's menu): a datasheet objective (#355) of the values in
  the context bar (``objective_settings``): the same as a window. Its principal plane is
  where the click is; the body is drawn out in front of it to the object's working distance.
- Immersion (from the Lens button's menu): the gap under the pointer is outlined in the
  colour of the medium chosen in the context bar, and a click fills it with that medium
  (``raycrafter.gui.medium_graphics``). The tool stays active, so several gaps can be filled
  in a row, until Escape, V or another tool ends it. With Move, a click in a filled gap
  selects it, and the bar shows and changes its medium; Delete empties it
  (``remove_selected_medium``). The gap's right-click menu has the media too
  (``add_medium_menu``). Air is offered in neither: a medium is removed as other things are.
- Add field: the field editor takes the place of the bottom-right plots. The rays of the
  field selected in its list are drawn thick on the bench.

The lens menu's "Replace with same f…" and "Swap lens…" use the lens browser too
(``start_replacement``): it shows the lenses that could take the place of one on the bench,
with Replace and Cancel buttons.

After placing a catalogue lens, a user part, an aperture or a mirror, the tool goes back to Move with
what was placed selected: a second ghost appearing beside it looked like a mistake, and two
of the same are rarely wanted. Going back to Move selects what was placed last, so its
settings can be changed at once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QDialog, QInputDialog, QMessageBox

from raycrafter.core import cage_cubes, instruments, scanners
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.detector import changed_detector
from raycrafter.core.fold_mirrors import mirror_settings
from raycrafter.core.image_surface import image_shape
from raycrafter.core.instruments import single_part_indices
from raycrafter.core.materials import AIR, material_label
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.obstructions import obstruction_settings
from raycrafter.core.placement import PARAXIAL_SEMI_APERTURE_MM
from raycrafter.core.plate_tilt import is_flat_plate, tilt_angles_deg
from raycrafter.core.singlet_design import SingletSpec
from raycrafter.core.state import (
    AnyElement,
    Detector,
    Instrument,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.user_parts import UserPart
from raycrafter.core.windows import is_window
from raycrafter.gui.medium_settings import FILLING_MEDIA
from raycrafter.gui.singlet_dialog import SingletDialog
from raycrafter.gui.tool_palette import Tool
from raycrafter.gui.window_settings import window_settings_of
from raycrafter.lenscatalog.catalog import CatalogEntry

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QMenu

    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000
DEFAULT_PARAXIAL_FOCAL_LENGTH_MM = 100.0
DEFAULT_PARAXIAL_DIAMETER_MM = 2.0 * PARAXIAL_SEMI_APERTURE_MM


class ToolActions:
    """Carries out the palette's tools for the main window.

    Parameters
    ----------
    window : MainWindow
        Its ``tool_palette``, ``context_bar`` and ``side_view`` are used.
    """

    def __init__(self, window: MainWindow) -> None:
        self.window = window
        self.palette = window.tool_palette
        self.bar = window.context_bar
        # True while a placement is replaced by a new one: the side view then reports the
        # old one as cancelled, which must not end the tool.
        self.restarting_placement = False
        # The user parts as last read from disk (``read_user_parts``), for the part page.
        self.user_parts_read: list[UserPart] = []
        # The focal length and diameter (mm) of the next paraxial lens to be placed.
        # (Changed only here: the context bar shows no settings while one is being placed.)
        self.next_paraxial_mm = (DEFAULT_PARAXIAL_FOCAL_LENGTH_MM, DEFAULT_PARAXIAL_DIAMETER_MM)
        # While the lens browser is choosing a replacement: the lens to replace, and what to
        # do with the chosen part number (see start_replacement).
        self.lens_to_replace: PlacedLens | None = None
        self.replace_with: Callable[[PlacedLens, CatalogEntry], None] | None = None

        # The settings of the next detector, when there is none on the bench to start from.
        self.last_detector = Detector()
        # The shape, size and angles of the next fold mirror (as ``mirror_settings`` gives them).
        self.next_mirror_settings = mirror_settings(window.model.make_mirror(0.0))
        # Filled now, so that its page is never shown at first with every size box: as wide as
        # that, it would push the named designs off a narrow bar for a moment (#128).
        self.bar.mirror_settings.show_mirror(window.model.make_mirror(0.0))
        # The body and vanes of the next obstruction (as ``obstruction_settings`` gives them).
        self.next_obstruction_settings = obstruction_settings(window.model.make_obstruction(0.0))
        # The diameter, thickness, material and coating of the next window.
        self.next_window_settings = window_settings_of(window.model.make_window())
        # The values of the next datasheet objective: a 20x, NA 0.8 objective of a 180 mm tube lens.
        self.next_objective = AplanaticObjective(9.0, 0.8, working_distance_mm=0.6)

        self.palette.tool_chosen.connect(self.choose_tool)
        self.palette.autofocus_requested.connect(window.run_autofocus)
        self.palette.focus_criterion_chosen.connect(window.choose_focus_criterion)
        self.bar.paraxial_changed.connect(self.on_paraxial_changed)
        self.bar.user_part_activated.connect(lambda _name: self.start_user_part_placement())
        self.bar.user_part_rename_requested.connect(self.rename_chosen_user_part)
        self.bar.user_part_delete_requested.connect(self.delete_chosen_user_part)
        self.bar.user_part_new_requested.connect(self.make_singlet_part)
        self.bar.aperture_changed.connect(self.on_aperture_changed)
        self.bar.mirror_settings.settings_changed.connect(self.on_mirror_changed)
        self.bar.mirror_settings.pattern_changed.connect(self.on_scan_pattern_changed)
        self.bar.obstruction_settings.settings_changed.connect(self.on_obstruction_changed)
        self.bar.detector_settings.settings_changed.connect(self.on_detector_changed)
        self.bar.detector_settings.remove_requested.connect(window.remove_detector)
        self.bar.window_settings.settings_changed.connect(self.on_window_changed)
        self.bar.lens_turn_settings.rotation_changed.connect(self.on_lens_rotation_changed)
        self.bar.plate_tilt_settings.tilt_changed.connect(self.on_plate_tilt_changed)
        self.bar.window_settings.tilt.tilt_changed.connect(self.on_plate_tilt_changed)
        self.bar.objective_settings.settings_changed.connect(self.on_objective_changed)
        self.bar.medium_settings.medium_changed.connect(self.on_medium_changed)
        window.side_view.media.gap_clicked.connect(self.fill_gap)
        window.side_view.media.medium_selected.connect(self.on_medium_selected)
        window.side_view.detector_selected.connect(self.on_detector_selected)
        window.side_view.image_selected.connect(self.on_image_selected)
        window.side_view.detector_placed.connect(self.on_detector_placed)
        window.side_view.placement_finished.connect(self.on_placement_finished)
        window.side_view.element_selected.connect(self.on_element_selected)
        browser = window.lens_browser
        browser.lens_selected.connect(self.on_catalogue_lens_chosen)
        browser.replace_confirmed.connect(self.on_replacement_confirmed)
        browser.replace_cancelled.connect(lambda: self.choose_tool(Tool.MOVE))
        window.optomech_browser.cube_chosen.connect(self.on_cube_chosen)

    @property
    def tool(self) -> Tool:
        """The active tool."""
        return self.palette.current_tool()

    def choose_tool(self, tool: Tool) -> None:
        """Make ``tool`` the active tool: show its settings and start it."""
        window = self.window
        side_view = window.side_view
        just_placed = side_view.last_placed_elements
        side_view.last_placed_elements = []
        self.palette.set_tool(tool)
        if tool not in (Tool.MOVE, Tool.ADD_FIELD):
            # The folded view is for looking only; these tools work on the straight one (#156).
            window.folded.show_straight()
        side_view.set_selected_element(None)  # selecting is for the Move tool
        side_view.detector.set_selected(False)
        side_view.image_surface.set_selected(False)
        side_view.media.set_selected_gap(None)
        side_view.media.stop_picking()
        self.lens_to_replace = self.replace_with = None
        window.lens_browser.end_replacement()  # if one was going on, it is abandoned
        # The paraxial lens's ghost has no settings to show: the bar is empty until it is placed.
        if tool == Tool.ADD_PARAXIAL_LENS:
            self.bar.show_empty_page()
        else:
            self.bar.show_page(tool)
        self._replace_placement(None)  # whatever was being placed belongs to the old tool
        panels = {
            Tool.ADD_CATALOGUE_LENS: window.lens_browser,
            Tool.ADD_CAGE_CUBE: window.optomech_browser,
            Tool.ADD_FIELD: window.field_editor,
        }
        window.show_in_bottom_right(panels.get(tool, window.right_tabs))
        side_view.show_selected_field_in_bold(tool == Tool.ADD_FIELD)
        if tool == Tool.MOVE and just_placed:
            self.select_element(just_placed[0])
        if tool == Tool.ADD_PARAXIAL_LENS:
            self.start_paraxial_lens_placement()
        elif tool == Tool.ADD_USER_PART:
            problems = self.read_user_parts()
            self.bar.set_user_parts(self.user_part_labels())
            self.start_user_part_placement()
            if problems:  # e.g. an instrument this version cannot build (#398)
                hint = window.statusBar().currentMessage()  # how to place the part, if any
                count = f"{len(problems)} part{'s' if len(problems) > 1 else ''} unreadable"
                window.statusBar().showMessage(f"{hint}  {count}: {problems[0]}".strip())
        elif tool == Tool.ADD_APERTURE:
            self.start_aperture_placement()
        elif tool == Tool.ADD_MIRROR:
            self.start_mirror_placement()
        elif tool == Tool.ADD_OBSTRUCTION:
            self.start_obstruction_placement()
        elif tool == Tool.ADD_WINDOW:
            self.start_window_placement()
        elif tool == Tool.ADD_OBJECTIVE:
            self.start_objective_placement()
        elif tool == Tool.ADD_MEDIUM:
            self.start_medium_picking()
        elif tool == Tool.ADD_DETECTOR:
            self.start_detector_placement()
        elif tool == Tool.ADD_CATALOGUE_LENS:
            window.lens_browser.set_design_wavelengths(
                [beam.wavelength_nm for beam in window.model.state.fields]
            )
            self.on_catalogue_lens_chosen(window.lens_browser.selected_lens())
        elif tool == Tool.ADD_CAGE_CUBE:
            self.on_cube_chosen(window.optomech_browser.inputs())
        elif tool == Tool.ADD_FIELD:
            window.field_editor.refresh()  # the bench may have changed since it was last shown
        # The aberrations panel shows the next paraxial lens, or keeps its lens (#323).
        window.aberrations.follow_selection(side_view.selected_index)

    def select_element(self, element: AnyElement) -> None:
        """Select an element on the bench (if it is still there), as a click on it would."""
        elements = self.window.model.state.elements
        index = next((index for index, other in enumerate(elements) if other is element), None)
        self.window.side_view.set_selected_element(index)

    def escape(self) -> None:
        """Escape: end the active tool and go back to Move."""
        self.choose_tool(Tool.MOVE)

    # ------------------------------------------------------------------ placing

    def start_paraxial_lens_placement(self) -> None:
        """A ghost of a paraxial lens with the next lens's values follows the pointer."""
        self._replace_placement([self.next_paraxial_lens()])

    def next_paraxial_lens(self, z: float = 0.0) -> PlacedLens:
        """The paraxial lens to be placed: its focal length, diameter and aberrations."""
        focal_length_mm, diameter_mm = self.next_paraxial_mm
        return self.window.model.make_paraxial_lens(
            focal_length_mm, z, diameter_mm, self.window.aberrations.next_aberrations
        )

    def on_paraxial_changed(self, focal_length_mm: float, diameter_mm: float) -> None:
        """New paraxial values from the context bar: for the selected lens."""
        side_view = self.window.side_view
        if self.tool != Tool.MOVE:
            return
        element_index = side_view.selected_index
        if element_index is None or focal_length_mm == 0.0:
            return  # a focal length of 0 is not a lens: the lens keeps its last one
        self.window.model.set_paraxial_lens(element_index, focal_length_mm, diameter_mm)
        # A run of small steps (a slider drag) is one undo step.
        self.window.request_update(undo_merge_key=("paraxial lens", element_index))

    def update_paraxial_ghost(self) -> None:
        """Show the next paraxial lens's new settings (e.g. its aberrations) on its ghost."""
        ghost = self.window.side_view.placement
        if ghost is not None:
            new_lens = self.next_paraxial_lens(ghost.elements[0].z)
            self.window.side_view.update_ghost_elements([new_lens])

    def on_element_selected(self, element_index: int | None) -> None:
        """With Move active, a selected paraxial lens, aperture or fold mirror shows its settings
        in the context bar; an element of an instrument shows the instrument's (#377).

        With the catalogue open and nothing to place, selecting an element ends the catalogue
        tool: a click on the bench is then for that element (#454).
        """
        side_view = self.window.side_view
        if (
            self.tool == Tool.ADD_CATALOGUE_LENS
            and element_index is not None
            and side_view.placement is None
            and not self.window.lens_browser.replacing
        ):
            side_view.last_placed_elements = [self.window.model.state.elements[element_index]]
            self.choose_tool(Tool.MOVE)  # which selects it again
            return
        if self.tool != Tool.MOVE:
            return
        self.window.aberrations.follow_selection(element_index)  # (#323)
        elements = self.window.model.state.elements
        element = None if element_index is None else elements[element_index]
        if element is not None:  # one thing is selected at a time
            self.window.side_view.media.set_selected_gap(None)
            self.window.side_view.image_surface.set_selected(False)
        self._show_cube_in_drawer(element_index)
        if self.window.instruments.show_for(element_index):  # its inputs, not its elements'
            return
        if isinstance(element, PlacedAperture):
            self.bar.show_aperture_page()
            self.show_selected_aperture(self.window.side_view.aperture_open_diameters_mm)
        elif isinstance(element, PlacedMirror):
            self.bar.show_page(Tool.ADD_MIRROR)  # the same controls edit the selected mirror
            self.show_selected_mirror()
        elif isinstance(element, PlacedObstruction):
            self.bar.show_page(Tool.ADD_OBSTRUCTION)  # the same controls edit the selected one
            self.bar.obstruction_settings.show_obstruction(element)
        elif is_window(element):
            assert isinstance(element, PlacedLens)  # as is_window found
            self.bar.show_page(Tool.ADD_WINDOW)  # the same controls edit the selected window
            self.bar.window_settings.show_window(element)
            self.bar.window_settings.tilt.show_plate(element)
            self.bar.window_settings.tilt.setVisible(True)
        elif isinstance(element, PlacedLens) and element.is_objective:
            self.bar.show_page(Tool.ADD_OBJECTIVE)  # the same controls edit the selected one
            self.bar.objective_settings.show_objective(element)
        elif isinstance(element, PlacedLens) and element.paraxial_focal_length_mm is not None:
            diameter_mm = 2.0 * element.semi_aperture
            self.bar.set_paraxial_values_mm(element.paraxial_focal_length_mm, diameter_mm)
            self.bar.show_page(Tool.ADD_PARAXIAL_LENS)  # the same controls edit the selected lens
        elif isinstance(element, PlacedLens) and (
            element.is_cylindrical or element.rectangle_mm is not None
        ):
            self.bar.lens_turn_settings.show_lens(element)  # how far it is turned (#365)
            self.bar.show_lens_turn_page()
        elif is_flat_plate(element):  # an imported dichroic or filter, say (#425)
            assert isinstance(element, PlacedLens)  # as is_flat_plate found
            self.bar.plate_tilt_settings.show_plate(element)
            self.bar.show_plate_tilt_page()
        else:
            self.show_unselected_page()

    def show_unselected_page(self) -> None:
        """With Move and no settings to show: the fields' controls if nothing is selected,
        else an empty bar (the selected thing has no settings)."""
        if self.window.side_view.selected_index is None:
            self.bar.show_page(Tool.MOVE)
        else:
            self.bar.show_empty_page()

    # ------------------------------------------------------------------ apertures

    def start_aperture_placement(self) -> None:
        """A ghost of an open aperture follows the pointer."""
        self._replace_placement([self.window.model.make_aperture(0.0)])

    def selected_aperture_index(self) -> int | None:
        """The index of the selected element if it is an aperture, else None."""
        index = self.window.side_view.selected_index
        elements = self.window.model.state.elements
        if index is None or index >= len(elements):
            return None
        return index if isinstance(elements[index], PlacedAperture) else None

    def show_selected_aperture(self, open_diameters_mm: dict[int, float]) -> None:
        """Bring the diameter slider up to date with the selected aperture, if one is.

        ``open_diameters_mm`` is ``FastTrace.aperture_open_diameters_mm``: its open size
        is the slider's right end.
        """
        index = self.selected_aperture_index()
        if index is None:
            return
        aperture = self.window.model.state.elements[index]
        assert isinstance(aperture, PlacedAperture)  # as selected_aperture_index found
        open_mm = open_diameters_mm.get(index, DEFAULT_OPEN_DIAMETER_MM)
        if aperture.is_stop and aperture.diameter_mm is not None:
            # The stop cannot be opened: the slider reaches twice its present size instead.
            open_mm = max(2.0 * aperture.diameter_mm, DEFAULT_OPEN_DIAMETER_MM)
        self.bar.aperture_slider.show_aperture(
            aperture.diameter_mm,
            open_mm,
            can_open=not aperture.is_stop,
            no_size=has_no_size(aperture),
        )

    def on_aperture_changed(self, diameter_mm: float | None) -> None:
        """The slider or box: set (or open) the selected aperture, or say why not (an aperture
        that holds two media apart cannot be opened)."""
        index = self.selected_aperture_index()
        if index is None:
            return
        try:
            self.window.model.set_aperture_diameter(index, diameter_mm)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.window.request_update()  # which shows the slider at the aperture's size again
            return
        # A run of small steps (arrow presses) is one undo step.
        self.window.request_update(undo_merge_key=("aperture", index))

    # ------------------------------------------------------------------ fold mirrors

    def start_mirror_placement(self) -> None:
        """A ghost of a fold mirror with the context bar's settings follows the pointer."""
        new_mirror = self.window.model.make_mirror(0.0, **self.next_mirror_settings)
        self.bar.mirror_settings.show_mirror(new_mirror)
        self._replace_placement([new_mirror])

    def selected_mirror_index(self) -> int | None:
        """The index of the selected element if it is a fold mirror, else None."""
        index = self.window.side_view.selected_index
        elements = self.window.model.state.elements
        if index is None or index >= len(elements):
            return None
        return index if isinstance(elements[index], PlacedMirror) else None

    def show_selected_mirror(self) -> None:
        """Bring the context bar up to date with the selected fold mirror, if one is."""
        index = self.selected_mirror_index()
        if index is not None:
            state = self.window.model.state
            mirror = state.elements[index]
            assert isinstance(mirror, PlacedMirror)  # as selected_mirror_index found
            count = len(scanners.scanning_mirrors(state))
            self.bar.mirror_settings.show_mirror(mirror, state.scan_pattern, count)

    def on_mirror_changed(self, settings: dict) -> None:
        """The context bar's shape, size or angle: change the mirror being placed, or the
        selected one. A refused value is explained in the status bar and not applied."""
        side_view = self.window.side_view
        model = self.window.model
        try:
            if self.tool == Tool.ADD_MIRROR:
                wanted = {**self.next_mirror_settings, **settings}
                ghost = side_view.placement
                new_mirror = model.make_mirror(ghost.elements[0].z if ghost else 0.0, **wanted)
                self.next_mirror_settings = wanted  # only now it is known to be valid
                if ghost is not None:
                    side_view.update_ghost_elements([new_mirror])  # cheap: no new placement
                return
            index = self.selected_mirror_index()
            if index is None:
                return
            model.set_mirror(index, **settings)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self._restore_mirror_settings()
            return
        # A run of small steps (arrow presses) in one box is one undo step.
        self.window.request_update(undo_merge_key=("mirror", index, *settings))

    def on_scan_pattern_changed(self, pattern: str) -> None:
        """The scan's popup chose another pattern for two or more scanners (#375)."""
        try:
            self.window.model.set_scan_pattern(pattern)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self._restore_mirror_settings()
            return
        self.window.request_update()

    def _restore_mirror_settings(self) -> None:
        """Show again what the mirror being placed or selected really has."""
        if self.tool == Tool.ADD_MIRROR:
            kept = self.window.model.make_mirror(0.0, **self.next_mirror_settings)
            self.bar.mirror_settings.show_mirror(kept)
        else:
            self.show_selected_mirror()

    # ------------------------------------------------------------------ obstructions

    def start_obstruction_placement(self) -> None:
        """A ghost of an obstruction with the context bar's settings follows the pointer."""
        new_obstruction = self.window.model.make_obstruction(0.0, **self.next_obstruction_settings)
        self.bar.obstruction_settings.show_obstruction(new_obstruction)
        self._replace_placement([new_obstruction])

    def selected_obstruction(self) -> tuple[int, PlacedObstruction] | None:
        """The selected element's index and itself if it is an obstruction, else None."""
        index = self.window.side_view.selected_index
        elements = self.window.model.state.elements
        if index is None or index >= len(elements):
            return None
        element = elements[index]
        return (index, element) if isinstance(element, PlacedObstruction) else None

    def on_obstruction_changed(self, settings: dict) -> None:
        """The context bar's shape, size, centre or vanes: change the obstruction being placed,
        or the selected one. A refused value is explained in the status bar and not applied."""
        side_view = self.window.side_view
        model = self.window.model
        selected = self.selected_obstruction()
        try:
            if self.tool == Tool.ADD_OBSTRUCTION:
                wanted = {**self.next_obstruction_settings, **settings}
                ghost = side_view.placement
                z = ghost.elements[0].z if ghost else 0.0
                new_obstruction = model.make_obstruction(z, **wanted)
                self.next_obstruction_settings = wanted  # only now it is known to be valid
                self.bar.obstruction_settings.show_obstruction(new_obstruction)
                if ghost is not None:
                    side_view.update_ghost_elements([new_obstruction])  # cheap: no new placement
                return
            if selected is None:
                return
            model.set_obstruction(selected[0], **settings)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            if self.tool == Tool.ADD_OBSTRUCTION:
                kept = model.make_obstruction(0.0, **self.next_obstruction_settings)
                self.bar.obstruction_settings.show_obstruction(kept)
            elif selected is not None:
                self.bar.obstruction_settings.show_obstruction(selected[1])
            return
        self.bar.obstruction_settings.show_obstruction(selected[1])  # e.g. the shape's sizes
        # A run of small steps (arrow presses) in one box is one undo step.
        self.window.request_update(undo_merge_key=("obstruction", selected[0], *settings))

    # ------------------------------------------------------------------ windows

    def start_window_placement(self) -> None:
        """A ghost of a window with the context bar's settings follows the pointer."""
        new_window = self.window.model.make_window(**self.next_window_settings)
        self.bar.window_settings.show_window(new_window)
        self.bar.window_settings.tilt.setVisible(False)  # a window is placed straight
        self._replace_placement([new_window])

    def selected_window_index(self) -> int | None:
        """The index of the selected element if it is a window, else None."""
        index = self.window.side_view.selected_index
        elements = self.window.model.state.elements
        if index is None or index >= len(elements):
            return None
        return index if is_window(elements[index]) else None

    def on_window_changed(self, settings: dict) -> None:
        """The context bar's size, material or coating: change the window being placed, or
        the selected one. A refused value is explained in the status bar and not applied."""
        side_view = self.window.side_view
        model = self.window.model
        index = None
        try:
            if self.tool == Tool.ADD_WINDOW:
                wanted = {**self.next_window_settings, **settings}
                ghost = side_view.placement
                new_window = model.make_window(**wanted, z=ghost.elements[0].z if ghost else 0.0)
                self.next_window_settings = wanted  # only now it is known to be valid
                if ghost is not None:
                    side_view.update_ghost_elements([new_window])  # cheap: no new placement
                return
            index = self.selected_window_index()
            if index is None:
                return
            window = model.state.elements[index]
            assert isinstance(window, PlacedLens)  # as selected_window_index found
            model.set_window(index, **{**window_settings_of(window), **settings})
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self._restore_window_settings(index)
            return
        # A run of small steps (arrow presses) in one box is one undo step.
        self.window.request_update(undo_merge_key=("window", index, *settings))

    def on_lens_rotation_changed(self, rotation_deg: float) -> None:
        """The context bar's turn: turn the selected cylindrical or rectangular lens by 0 or 90
        degrees (#365). A refused value is explained in the status bar, and the lens shown as
        it is."""
        index = self.window.side_view.selected_index
        model = self.window.model
        lens = None if index is None else model.state.elements[index]
        if index is None or not isinstance(lens, PlacedLens):
            return
        try:
            model.set_lens_rotation(index, rotation_deg)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.bar.lens_turn_settings.show_lens(lens)
            return
        turned = model.state.elements[index]
        assert isinstance(turned, PlacedLens)  # it was a lens and still is
        self.bar.lens_turn_settings.show_lens(turned)
        self.window.request_update()

    def on_plate_tilt_changed(self, tilt_deg: float, axis: str) -> None:
        """The context bar's tilt: tilt the selected flat plate about x or y (#425). A refused
        value is explained in the status bar, and the plate shown as it is."""
        index = self.window.side_view.selected_index
        model = self.window.model
        plate = None if index is None else model.state.elements[index]
        if index is None or not isinstance(plate, PlacedLens):
            return
        tilt_x_deg, tilt_y_deg = tilt_angles_deg(tilt_deg, axis)
        try:
            model.set_plate_tilt(index, tilt_x_deg, tilt_y_deg)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
        tilted = model.state.elements[index]
        assert isinstance(tilted, PlacedLens)  # it was a lens and still is
        for settings in (self.bar.plate_tilt_settings, self.bar.window_settings.tilt):
            settings.show_plate(tilted)
        # A run of small steps (arrow presses) is one undo step.
        self.window.request_update(undo_merge_key=("plate tilt", index))

    def _restore_window_settings(self, index: int | None) -> None:
        """Show again what the window being placed or selected really has."""
        model = self.window.model
        shown = None if index is None else model.state.elements[index]
        if not isinstance(shown, PlacedLens):
            shown = model.make_window(**self.next_window_settings)
        self.bar.window_settings.show_window(shown)

    # ------------------------------------------------------------------ datasheet objectives

    def start_objective_placement(self) -> None:
        """A ghost of an objective with the context bar's values follows the pointer."""
        new_objective = self.window.model.make_objective(self.next_objective)
        self.bar.objective_settings.show_objective(new_objective)
        self._replace_placement([new_objective])

    def selected_objective_index(self) -> int | None:
        """The index of the selected element if it is a datasheet objective, else None."""
        index = self.window.side_view.selected_index
        elements = self.window.model.state.elements
        if index is None or index >= len(elements):
            return None
        element = elements[index]
        return index if isinstance(element, PlacedLens) and element.is_objective else None

    def on_objective_changed(self, settings: dict) -> None:
        """The context bar's values: change the objective being placed, or the selected one.
        A refused value is explained in the status bar and not applied."""
        side_view = self.window.side_view
        model = self.window.model
        index = None
        try:
            if self.tool == Tool.ADD_OBJECTIVE:
                wanted = replace(self.next_objective, **settings)
                ghost = side_view.placement
                new_objective = model.make_objective(wanted, ghost.elements[0].z if ghost else 0.0)
                self.next_objective = wanted  # only now it is known to be valid
                self.bar.objective_settings.show_objective(wanted)  # e.g. the index of a medium
                if ghost is not None:
                    side_view.update_ghost_elements([new_objective])  # cheap: no new placement
                return
            index = self.selected_objective_index()
            if index is None:
                return
            lens = model.state.elements[index]
            assert isinstance(lens, PlacedLens) and lens.objective is not None
            model.set_objective(index, replace(lens.objective, **settings))
            self.bar.objective_settings.show_objective(lens)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self._restore_objective_settings(index)
            return
        # A run of small steps (arrow presses) in one box is one undo step.
        self.window.request_update(undo_merge_key=("objective", index, *settings))

    def _restore_objective_settings(self, index: int | None) -> None:
        """Show again what the objective being placed or selected really has."""
        elements = self.window.model.state.elements
        shown = None if index is None else elements[index]
        if isinstance(shown, PlacedLens) and shown.objective is not None:
            self.bar.objective_settings.show_objective(shown)
        else:
            self.bar.objective_settings.show_objective(self.next_objective)

    # ------------------------------------------------------------------ immersion media

    def start_medium_picking(self) -> None:
        """The gap under the pointer shows the context bar's medium; a click fills it."""
        medium = self.bar.medium_settings.medium()
        self.bar.medium_settings.show_medium(medium)
        self.window.side_view.media.start_picking(medium)
        self.window.statusBar().showMessage(
            f"Click a gap to fill it with {material_label(medium).lower()}. Esc ends."
        )

    def on_medium_changed(self, medium: str) -> None:
        """The context bar's medium: the one the Immersion tool fills with, or the selected
        gap's."""
        if self.tool == Tool.ADD_MEDIUM:
            self.start_medium_picking()
            return
        gap_index = self.window.side_view.media.selected_gap
        if gap_index is not None:
            self.fill_gap(gap_index, medium)

    def fill_gap(self, gap_index: int, medium: str | None = None) -> None:
        """Fill a gap with a medium (default: the context bar's), or say why not."""
        if medium is None:
            medium = self.bar.medium_settings.medium()
        try:
            self.window.model.set_gap_medium(gap_index, medium)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.on_medium_selected(self.window.side_view.media.selected_gap)
            return
        self.window.request_update()

    def remove_selected_medium(self) -> None:
        """Delete with a filled gap selected: empty it (back to air)."""
        gap_index = self.window.side_view.media.selected_gap
        if gap_index is not None:
            self.fill_gap(gap_index, AIR)

    def on_medium_selected(self, gap_index: int | None) -> None:
        """With Move, a selected filled gap shows its medium in the context bar."""
        if self.tool != Tool.MOVE:
            return
        side_view = self.window.side_view
        if gap_index is not None:
            side_view.image_surface.set_selected(False)  # one thing is selected at a time
            medium = self.window.model.state.medium_behind(gap_index)
            self.bar.medium_settings.show_medium(medium, for_gap=True)
            self.bar.show_page(Tool.ADD_MEDIUM)
        elif side_view.selected_index is None and not (
            side_view.detector.selected or side_view.image_surface.selected
        ):
            self.show_unselected_page()

    def add_medium_menu(self, menu: QMenu, gap_index: int) -> None:
        """Add a gap's "Medium" submenu to its right-click menu: each medium, the gap's own
        checked."""
        submenu = menu.addMenu("Medium")
        assert submenu is not None
        current = self.window.model.state.medium_behind(gap_index)
        offered = [medium.name for medium in FILLING_MEDIA]
        shown = offered + ([] if current in offered or current == AIR else [current])
        for name in shown:
            action = submenu.addAction(material_label(name))
            action.setCheckable(True)
            action.setChecked(name == current)
            action.triggered.connect(
                lambda _checked=False, name=name: self.fill_gap(gap_index, name)
            )
        submenu.addSeparator()
        submenu.addAction("Other…", lambda: self.choose_tool(Tool.ADD_MEDIUM))

    # ------------------------------------------------------------------ detector

    def start_detector_placement(self) -> None:
        """Show the settings of the detector to be placed; its ghost follows the pointer."""
        pending = self.window.model.state.detector or self.last_detector
        self.bar.detector_settings.show_detector(pending, on_bench=False)
        self.bar.show_detector_page()
        self.window.side_view.detector.start_placement(pending)

    def on_detector_placed(self) -> None:
        """The detector was put on the bench: go back to Move with it selected."""
        self.last_detector = self.window.side_view.detector.pending
        self.choose_tool(Tool.MOVE)
        self.window.side_view.detector.set_selected(True)
        self.window.show_detector_tab()

    def on_detector_selected(self, selected: bool) -> None:
        """With Move active, a selected detector shows its settings in the context bar."""
        if self.tool != Tool.MOVE:
            return
        if selected:
            self.window.side_view.image_surface.set_selected(False)  # one thing at a time
            self.bar.show_detector_page()
            self.show_detector_settings()
        else:
            self.show_unselected_page()

    def show_detector_settings(self) -> None:
        """Bring the context bar up to date with the detector, if there is one."""
        detector = self.window.model.state.detector
        if detector is not None:
            self.bar.detector_settings.show_detector(detector)

    def on_detector_changed(self, settings: dict) -> None:
        """The context bar's shape or a size: change the detector being placed, or the one
        on the bench."""
        if self.tool == Tool.ADD_DETECTOR:
            ghost = self.window.side_view.detector
            ghost.change_pending(changed_detector(ghost.pending, **settings))
            self.bar.detector_settings.show_detector(ghost.pending, on_bench=False)
            return
        if self.window.model.state.detector is None:
            return
        self.window.model.set_detector(**settings)
        self.last_detector = self.window.model.state.detector or self.last_detector
        self.show_detector_settings()  # a new shape shows other boxes
        # A run of small steps (arrow presses) in one box is one undo step.
        self.window.request_update(undo_merge_key=("detector", *settings))

    # ------------------------------------------------------------------ image surface

    def on_image_selected(self, selected: bool) -> None:
        """With Move active, a selected image plane shows its radius in the context bar."""
        if self.tool != Tool.MOVE:
            return
        if selected:
            self.bar.image_radius.select(image_shape(self.window.model.state))
            self.bar.image_radius.show_aperture(self.window.model.state.image_semi_aperture_mm)
            self.bar.show_image_page()
        elif self.bar.is_showing_image_page():  # else another selection has its page up
            self.show_unselected_page()

    def read_user_parts(self) -> list[str]:
        """Read the saved user parts from disk, once for the drop-down and the ghost
        (``user_parts_read``), and return why each unreadable part file was refused. (Reading
        builds each instrument part again: a few ms for some.)"""
        self.user_parts_read, problems = self.window.model.user_parts_and_problems()
        return problems

    def user_part_labels(self) -> list[tuple[str, str]]:
        """(label, name) of each user part last read, for the drop-down. A live instrument's
        names its kind."""
        labels = []
        for part in self.user_parts_read:
            details = f"{part.length_mm:.1f} mm"
            if part.instrument is not None:
                details = f"{instruments.kind_of(part.instrument.kind).title}, {details}"
            labels.append((f"{part.name}  ({details})", part.name))
        return labels

    def start_user_part_placement(self) -> None:
        """The part chosen in the context bar follows the pointer, as one assembly (a live
        instrument, if it holds one)."""
        name = self.bar.chosen_user_part()
        parts = {part.name: part for part in self.user_parts_read}
        if name not in parts:
            self._replace_placement(None)
            return
        part = parts[name]
        self._replace_placement(part.elements_at(0.0), name, part.instrument)

    def rename_chosen_user_part(self) -> None:
        """Ask for a new name for the part shown in the context bar, and rename it."""
        name = self.bar.chosen_user_part()
        if name is None:
            return
        new_name, accepted = QInputDialog.getText(
            self.window, "Rename user part", f"New name for {name!r}:", text=name
        )
        new_name = new_name.strip()
        if not accepted or not new_name or new_name == name:
            return
        try:
            self.window.model.rename_user_part(name, new_name)
        except (OSError, ValueError) as error:
            self._refresh_user_parts(f"Could not rename the part: {error}")
            return
        self._refresh_user_parts(f"Renamed user part {name!r} to {new_name!r}", new_name)

    def delete_chosen_user_part(self) -> None:
        """Delete the part shown in the context bar, after asking: it cannot be undone."""
        name = self.bar.chosen_user_part()
        if name is None:
            return
        answer = QMessageBox.question(
            self.window,
            "Delete user part?",
            f"Delete the user part {name!r}? This cannot be undone. Lenses already on the "
            "bench stay.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.window.model.delete_user_part(name)
        except (OSError, ValueError) as error:
            self._refresh_user_parts(f"Could not delete the part: {error}")
            return
        self._refresh_user_parts(f"Deleted user part {name!r}")

    def make_singlet_part(self) -> None:
        """Design a glass singlet in the "New lens" dialog and save it as a user part, which
        is then shown in the drop-down and follows the pointer."""
        saved_names: list[str] = []

        def save(spec: SingletSpec, name: str | None) -> None:
            _design, part = self.window.model.make_singlet_part(spec, name)
            saved_names.append(part.name)

        wavelength_nm = self.window.model.state.selected_field.wavelength_nm
        dialog = SingletDialog(self.window, wavelength_nm, save)
        if dialog.exec() != QDialog.DialogCode.Accepted or not saved_names:
            return
        self._refresh_user_parts(f"Saved user part {saved_names[-1]!r}", saved_names[-1])

    def _refresh_user_parts(self, message: str, chosen_name: str | None = None) -> None:
        """Read the saved parts again, restart the ghost, then show ``message``."""
        self.read_user_parts()
        self.bar.set_user_parts(self.user_part_labels(), chosen_name)
        self.start_user_part_placement()
        self.window.statusBar().showMessage(message, STATUS_MESSAGE_MS)

    def on_catalogue_lens_chosen(self, entry: CatalogEntry | None) -> None:
        """A lens was chosen in the browser: its ghost follows the pointer (None: no ghost)."""
        if self.tool != Tool.ADD_CATALOGUE_LENS or self.window.lens_browser.replacing:
            return
        if entry is None:
            self._replace_placement(None)
        else:
            lens = self.window.model.make_lens(entry.part_number, vendor=entry.vendor)
            self._replace_placement([lens])

    def _show_cube_in_drawer(self, element_index: int | None) -> None:
        """A selected cage cube is changed in the optomech drawer (#450): open it on the cube's
        inputs; close it when anything else, or nothing, is selected."""
        window = self.window
        state = window.model.state
        cube = None if element_index is None else single_part_indices(state, element_index)
        if cube is None:
            if not window.optomech_drawer.isHidden():
                window.show_in_bottom_right(window.right_tabs)
            return
        window.optomech_browser.show_inputs(instruments.instrument_of(state, cube[0]).inputs)
        window.show_in_bottom_right(window.optomech_browser)

    def on_cube_chosen(self, inputs: dict | None) -> None:
        """A cage cube was chosen or changed in the drawer (#450). With the cube tool, its ghost
        follows the pointer, to go on as a live instrument; with Move, the selected cube is
        rebuilt from it (or, if that is refused, the drawer shows the cube as it is)."""
        if self.tool == Tool.MOVE and inputs is not None:
            index = self.window.side_view.selected_index
            state = self.window.model.state
            if index is not None and single_part_indices(state, index) is not None:
                if not self.window.instruments.rebuild_selected(inputs):
                    self._show_cube_in_drawer(index)
            return
        if self.tool != Tool.ADD_CAGE_CUBE:
            return
        if inputs is None:
            self._replace_placement(None)
            return
        kind = instruments.kind_of(cage_cubes.KIND_NAME)
        checked = kind.checked_inputs(inputs)
        new_elements = instruments.built_elements(kind, checked, 0.0)
        self._replace_placement(
            new_elements, kind.default_name(checked), Instrument(kind.name, checked)
        )

    # ------------------------------------------------------------------ replacing

    def start_replacement(
        self,
        lens: PlacedLens,
        focal_length_mm: float | None,
        replace_with: Callable[[PlacedLens, CatalogEntry], None],
    ) -> None:
        """Let the user choose, in the lens browser, a catalogue lens to replace ``lens``.

        With a focal length, only lenses of about that focal length are offered (see
        ``LensBrowser.start_replacement``). Once the user presses Replace,
        ``replace_with(lens, catalogue_entry)`` is called and the palette goes back to Move;
        Cancel, Escape or another tool abandons the replacement.
        """
        self.choose_tool(Tool.ADD_CATALOGUE_LENS)
        self._replace_placement(None)  # no ghost: the new lens goes where the old one is
        self.window.lens_browser.start_replacement(lens.part_number, focal_length_mm)
        self.lens_to_replace, self.replace_with = lens, replace_with
        self.window.statusBar().showMessage(
            f"Choose a lens to replace {lens.part_number}, then press Replace. Esc cancels."
        )

    def on_replacement_confirmed(self, entry: CatalogEntry) -> None:
        """Replace was pressed: go back to Move, then put the chosen lens in place."""
        lens, replace_with = self.lens_to_replace, self.replace_with
        self.choose_tool(Tool.MOVE)
        if lens is not None and replace_with is not None:
            replace_with(lens, entry)

    def _replace_placement(
        self,
        new_lenses,
        assembly_name: str | None = None,
        instrument: Instrument | None = None,
    ) -> None:
        """End any placement without ending the tool, then start placing ``new_lenses`` (with
        ``instrument``, the recipe they are a live instrument of)."""
        self.restarting_placement = True
        try:
            self.window.side_view.cancel_placement()
            if new_lenses:
                self.window.start_element_placement(new_lenses, assembly_name, instrument)
            else:
                self.window.statusBar().clearMessage()
        finally:
            self.restarting_placement = False

    def on_placement_finished(self, placed: bool) -> None:
        """Keep the catalogue open between placements. Other tools return to Move."""
        if self.restarting_placement:
            return
        self.window.statusBar().clearMessage()
        if placed and self.tool == Tool.ADD_CATALOGUE_LENS:
            # Disarm after one click. A fresh choice (including the same row) arms the next.
            self.window.lens_browser.tree.setCurrentItem(None)
            self.window.side_view.last_placed_elements = []
            return
        self.choose_tool(Tool.MOVE)  # which selects what was just placed
