"""What the tools of the palette do: the link between the palette, the context bar and the bench.

Choosing a tool shows its settings in the context bar and starts it:

- Move: lenses can be dragged, hovered, right-clicked and selected (the default). While a
  paraxial lens is selected, the context bar shows its focal length and diameter, and changing
  them changes the lens at once. Its aberrations are in the aberrations panel (#323,
  ``gui.aberration_actions``). A selected lens whose coating the catalogue does not state shows
  its coating (#316, ``lens_coating_actions``).
- Add paraxial lens: a ghost of a paraxial lens (default focal length and diameter) follows
  the pointer and the context bar stays empty; a click places it and goes back to Move with
  the new lens selected, when the bar shows its settings. Another needs the tool chosen again.
- Add custom lens (the Custom button, #368): the custom parts drawer opens over Analysis,
  with the saved parts and the form that designs a glass singlet; the part chosen there
  follows the pointer and a click places it (``custom_part_actions``). Add custom mirror: the
  same, with the saved mirrors and the form that designs a curved mirror. Add custom ETL: the same,
  with the saved tunable lenses and the form that designs one. Add saved assembly:
  the same, with the saved assemblies and live instruments, and no form. Add beam expander: the
  same, with the bought beam expanders (#628).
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
- Add window: the same as a mirror, for a window of the diameter, thickness, material and
  coating in the context bar (``window_settings``).
- Add beam splitter cube (the button under Window, #592): the same as a window (``cube_actions``).
- Add half-wave plate, quarter-wave plate or linear polariser (the button under Window, #592): the
  same (``polarisation_actions``).
- Add objective: a datasheet objective (#355) of the values in its own drawer, which opens
  again for a selected one (``objective_actions``, #587). Its principal plane is where the click
  is; the body is drawn out in front of it to the object's working distance.
- Immersion: the gap under the pointer is outlined in the colour of the medium chosen in the
  context bar, and a click fills it with that medium
  (``raycrafter.gui.medium_graphics``). Move is then active again, so that a further
  click does not fill another gap (``fill_clicked_gap``). With Move, a click in a filled gap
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
from typing import TYPE_CHECKING

from raycrafter.core import cage_cubes, instruments
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.detector import changed_detector
from raycrafter.core.fold_mirrors import mirror_settings, with_implied_settings
from raycrafter.core.image_surface import image_shape
from raycrafter.core.materials import AIR, material_in_text, material_label
from raycrafter.core.obstructions import obstruction_settings
from raycrafter.core.placement import PARAXIAL_SEMI_APERTURE_MM
from raycrafter.core.plate_tilt import is_flat_plate, tilt_angles_deg
from raycrafter.core.return_pass import is_met_twice, layout
from raycrafter.core.scanners import beam_fill
from raycrafter.core.state import (
    AnyElement,
    Detector,
    Instrument,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.windows import is_window
from raycrafter.gui.collar_actions import CollarActions
from raycrafter.gui.cube_actions import CubeActions
from raycrafter.gui.custom_part_actions import CustomPartActions
from raycrafter.gui.custom_parts_panel import ASSEMBLY, EXPANDER, LENS, MIRROR, TUNABLE
from raycrafter.gui.lens_coating_actions import LensCoatingActions
from raycrafter.gui.medium_settings import FILLING_MEDIA
from raycrafter.gui.objective_actions import ObjectiveActions, is_objective
from raycrafter.gui.polarisation_actions import PolarisationActions
from raycrafter.gui.scanner_actions import ScannerActions
from raycrafter.gui.tool_palette import CUSTOM_FAMILY, PLATE_TOOLS, POLARISATION_FAMILY, Tool
from raycrafter.gui.window_settings import changed_window_settings, window_settings_of
from raycrafter.lenscatalog.catalog import CatalogEntry

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QMenu

    from raycrafter.gui.context_bar import ContextBar
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000
# The tools whose parts are listed in the custom parts drawer, the bought expanders among them.
DRAWER_PART_TOOLS = (*CUSTOM_FAMILY, Tool.ADD_BEAM_EXPANDER)
# Why a mirror of a return pass (#588) cannot be curved, scan or, for the one behind it, be turned.
SENDS_BACK_TIP = "It sends the light back: delete the mirror to change this"
MET_TWICE_TIP = "The light meets it twice: delete the return mirror to change this"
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
        self.bar: ContextBar = window.context_bar
        # True while a placement is replaced by a new one: the side view then reports the
        # old one as cancelled, which must not end the tool.
        self.restarting_placement = False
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

        # The Custom button's part tools and their drawer (#368).
        self.custom_parts = CustomPartActions(self)
        self.scanner_tool = ScannerActions(self)  # the Scanner tool (#451)
        self.cube_tool: CubeActions = CubeActions(self)  # the Beam splitter cube tool (#592)
        self.polarisation_tool: PolarisationActions = PolarisationActions(
            self
        )  # wave plates (#592)
        self.collar = CollarActions(self)  # an objective's correction collar
        self.objectives = ObjectiveActions(self)  # the Objective tool and its drawer (#587)
        self.lens_coating: LensCoatingActions = LensCoatingActions(
            self
        )  # a selected lens's coating (#316)

        self.palette.tool_chosen.connect(self.choose_tool)
        self.palette.autofocus_requested.connect(window.run_autofocus)
        self.palette.focus_criterion_chosen.connect(window.choose_focus_criterion)
        self.bar.paraxial_changed.connect(self.on_paraxial_changed)
        self.bar.aperture_changed.connect(self.on_aperture_changed)
        self.bar.aperture_rectangle_changed.connect(self.on_aperture_rectangle_changed)
        self.bar.mirror_settings.settings_changed.connect(self.on_mirror_changed)
        self.bar.mirror_settings.fill_changed.connect(self.scanner_tool.on_fill_chosen)
        self.bar.obstruction_settings.settings_changed.connect(self.on_obstruction_changed)
        self.bar.detector_settings.settings_changed.connect(self.on_detector_changed)
        self.bar.detector_settings.remove_requested.connect(window.remove_detector)
        self.bar.window_settings.settings_changed.connect(self.on_window_changed)
        self.bar.lens_turn_settings.rotation_changed.connect(self.on_lens_rotation_changed)
        self.bar.plate_tilt_settings.tilt_changed.connect(self.on_plate_tilt_changed)
        self.bar.rectangle_tilt_settings.tilt_changed.connect(self.on_plate_tilt_changed)
        self.bar.window_settings.tilt.tilt_changed.connect(self.on_plate_tilt_changed)
        self.bar.medium_settings.medium_changed.connect(self.on_medium_changed)
        window.side_view.media.gap_clicked.connect(self.fill_clicked_gap)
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
        window.scanner_browser.scanner_chosen.connect(self.scanner_tool.on_scanner_chosen)
        window.polarisation_browser.part_chosen.connect(self.on_polarisation_part_chosen)

    @property
    def tool(self) -> Tool:
        """The active tool."""
        return self.palette.current_tool()

    def choose_tool(self, tool: Tool) -> None:
        """Make ``tool`` the active tool: show its settings and start it. The Scanner tool
        needs beams: if the light is not beams and the user will not switch it, Move is chosen
        instead (``ScannerActions.light_ready``)."""
        if tool == Tool.ADD_SCANNER and not self.scanner_tool.light_ready():
            tool = Tool.MOVE
        window = self.window
        side_view = window.side_view
        just_placed = side_view.last_placed_elements
        side_view.last_placed_elements = []
        side_view.ghosts_turned = False  # each tool starts with its parts as they come
        self.palette.set_tool(tool)
        if tool not in (Tool.MOVE, Tool.ADD_FIELD):
            # The folded view is for looking only; these tools work on the straight one (#156).
            window.folded.show_straight()
        self.objectives.selected_id = None  # or an undo would select it again, with any tool
        side_view.set_selected_element(None)  # selecting is for the Move tool
        side_view.detector.set_selected(False)
        side_view.image_surface.set_selected(False)
        side_view.media.set_selected_gap(None)
        side_view.media.stop_picking()
        self.lens_to_replace = self.replace_with = None
        window.lens_browser.end_replacement()  # if one was going on, it is abandoned
        # The paraxial lens's ghost has no settings to show: the bar is empty until it is
        # placed. The Custom button's tools and the objective have theirs in a drawer.
        if tool in (Tool.ADD_PARAXIAL_LENS, Tool.ADD_OBJECTIVE, *DRAWER_PART_TOOLS):
            self.bar.show_empty_page()
        else:
            self.bar.show_page(tool)
        self._replace_placement(None)  # whatever was being placed belongs to the old tool
        panels = {
            Tool.ADD_CATALOGUE_LENS: window.lens_browser,
            Tool.ADD_CAGE_CUBE: window.optomech_browser,
            Tool.ADD_SCANNER: window.scanner_browser,
            **dict.fromkeys(POLARISATION_FAMILY, window.polarisation_browser),
            **dict.fromkeys(DRAWER_PART_TOOLS, window.custom_parts_panel),
            Tool.ADD_OBJECTIVE: window.objective_panel,
            Tool.ADD_FIELD: window.field_editor,
        }
        if tool == Tool.MOVE and just_placed and is_objective(just_placed[0]):
            panels[Tool.MOVE] = window.objective_panel  # stays open: it is about to be selected
        window.show_in_bottom_right(panels.get(tool, window.right_tabs))
        side_view.show_selected_field_in_bold(tool == Tool.ADD_FIELD)
        if tool == Tool.MOVE and just_placed:
            self.select_element(just_placed[0])
        if tool == Tool.ADD_PARAXIAL_LENS:
            self.start_paraxial_lens_placement()
        elif tool == Tool.ADD_CUSTOM_LENS:
            self.custom_parts.start(LENS)
        elif tool == Tool.ADD_CUSTOM_MIRROR:
            self.custom_parts.start(MIRROR)
        elif tool == Tool.ADD_CUSTOM_ETL:
            self.custom_parts.start(TUNABLE)
        elif tool == Tool.ADD_ASSEMBLY:
            self.custom_parts.start(ASSEMBLY)
        elif tool == Tool.ADD_BEAM_EXPANDER:
            self.custom_parts.start(EXPANDER)
        elif tool == Tool.ADD_APERTURE:
            self.start_aperture_placement()
        elif tool == Tool.ADD_MIRROR:
            self.start_mirror_placement()
        elif tool == Tool.ADD_SCANNER:
            self.scanner_tool.start_placement()
        elif tool == Tool.ADD_OBSTRUCTION:
            self.start_obstruction_placement()
        elif tool == Tool.ADD_WINDOW:
            self.start_window_placement()
        elif tool == Tool.ADD_BEAM_SPLITTER_CUBE:
            self.cube_tool.start_placement()
        elif tool in PLATE_TOOLS:
            self.polarisation_tool.start_placement()
        elif tool == Tool.ADD_OBJECTIVE:
            self.objectives.start_placement()
        elif tool == Tool.ADD_MEDIUM:
            self.start_medium_picking()
        elif tool == Tool.ADD_DETECTOR:
            self.start_detector_placement()
        elif tool == Tool.ADD_CATALOGUE_LENS:
            self.tell_browser_the_wavelengths()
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
        element = self.window.model.state.elements[element_index]
        if isinstance(element, PlacedLens) and element.sine_condition and focal_length_mm < 0.0:
            return  # nor is a negative one an objective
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

        With the catalogue or the custom parts drawer open and nothing to place, selecting an
        element ends the tool: a click on the bench is then for that element (#454, #368).
        """
        if element_index is None and self.window.instruments.rebuilding:
            return  # it is selected again at once
        side_view = self.window.side_view
        if (
            self.tool in (Tool.ADD_CATALOGUE_LENS, *DRAWER_PART_TOOLS)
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
        self.window.instruments.show_in_drawer(element_index)
        self.objectives.follow_selection()
        if self.window.instruments.show_for(element_index):  # its inputs, not its elements'
            return
        coating_shown = self.lens_coating.show_for(element)
        if isinstance(element, PlacedAperture):
            self.bar.show_aperture_page()
            self.show_selected_aperture(self.window.side_view.aperture_open_diameters_mm)
        elif isinstance(element, PlacedMirror):
            # The same controls edit the selected mirror; a catalogue scanner's are its own.
            is_scanner = self.scanner_tool.selected_mirror() is not None
            self.bar.show_page(Tool.ADD_SCANNER if is_scanner else Tool.ADD_MIRROR)
            self.show_selected_mirror()
        elif isinstance(element, PlacedObstruction):
            self.bar.show_page(Tool.ADD_OBSTRUCTION)  # the same controls edit the selected one
            self.bar.obstruction_settings.show_obstruction(element)
        elif self.cube_tool.show_for(element) or self.polarisation_tool.show_for(element):
            pass  # a beam splitter cube, wave plate or polariser, which are windows too
        elif self.collar.show_for(element):
            pass  # an objective with a correction collar
        elif is_window(element):
            assert isinstance(element, PlacedLens)  # as is_window found
            self.bar.show_page(Tool.ADD_WINDOW)  # the same controls edit the selected window
            self.bar.window_settings.show_window(element)
            self.bar.window_settings.tilt.show_plate(element)
            self.bar.window_settings.tilt.setVisible(True)
        elif is_objective(element):
            self.bar.show_empty_page()  # its settings are in its drawer
        elif isinstance(element, PlacedLens) and element.paraxial_focal_length_mm is not None:
            diameter_mm = 2.0 * element.semi_aperture
            self.bar.set_paraxial_values_mm(
                element.paraxial_focal_length_mm, diameter_mm, element.sine_condition
            )
            self.bar.show_page(Tool.ADD_PARAXIAL_LENS)  # the same controls edit the selected lens
        elif isinstance(element, PlacedLens) and (
            element.is_cylindrical or element.rectangle_mm is not None
        ):
            self.bar.lens_turn_settings.show_lens(element)  # how far it is turned (#365)
            tilt = self.bar.rectangle_tilt_settings  # and tilted, if a flat plate (#438)
            tilt.setVisible(is_flat_plate(element))
            tilt.show_plate(element)
            self.bar.show_lens_turn_page()
        elif is_flat_plate(element):  # an imported dichroic or filter, say (#425)
            assert isinstance(element, PlacedLens)  # as is_flat_plate found
            self.bar.plate_tilt_settings.show_plate(element)
            self.bar.show_plate_tilt_page()
        elif coating_shown:
            self.bar.show_lens_coating_page()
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
        """Bring the shape and size up to date with the selected aperture, if one is.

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
        self.bar.aperture_settings.show_aperture(aperture, open_mm, has_no_size(aperture))

    def on_aperture_changed(self, diameter_mm: float | None) -> None:
        """The slider or box: set (or open) the selected aperture, or say why not (an aperture
        that holds two media apart cannot be opened)."""
        model = self.window.model
        self._change_aperture(lambda index: model.set_aperture_diameter(index, diameter_mm))

    def on_aperture_rectangle_changed(self, width_mm: float, height_mm: float) -> None:
        """The width and height boxes, or "Rectangular": make the selected aperture that, or say
        why not (it is the aperture stop, which is round)."""
        model = self.window.model
        self._change_aperture(
            lambda index: model.set_aperture_rectangle(index, width_mm, height_mm)
        )

    def _change_aperture(self, change: Callable[[int], None]) -> None:
        """Make a change to the selected aperture, by its index; a refusal goes to the status
        bar."""
        index = self.selected_aperture_index()
        if index is None:
            return
        try:
            change(index)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.window.request_update()  # which shows the aperture as it is again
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
            if self.scanner_tool.selected_mirror() is not None:
                self.scanner_tool.show_selected()  # a catalogue scanner's mirror (#451)
                return
            state = self.window.model.state
            mirror = state.elements[index]
            assert isinstance(mirror, PlacedMirror)  # as selected_mirror_index found
            places = layout(state)
            sends_back = places is not None and index == places.mirror
            held = MET_TWICE_TIP if is_met_twice(state, index) else ""
            self.bar.mirror_settings.show_mirror(
                mirror,
                SENDS_BACK_TIP if sends_back else held,
                sends_back=sends_back,
                beam_fill=None if mirror.scan is None else beam_fill(state),
            )

    def on_mirror_changed(self, settings: dict) -> None:
        """The context bar's shape, size or angle: change the mirror being placed, or the
        selected one. A refused value is explained in the status bar and not applied."""
        side_view = self.window.side_view
        model = self.window.model
        if settings.get("scan") is not None and not self.scanner_tool.light_ready():
            self._restore_mirror_settings()  # scanning needs beams, and the user kept the light
            return
        try:
            if self.tool == Tool.ADD_MIRROR:
                current = model.make_mirror(0.0, **self.next_mirror_settings)
                # As for a selected mirror: e.g. at incidence 0 it becomes round
                wanted = {**self.next_mirror_settings, **with_implied_settings(current, settings)}
                ghost = side_view.placement
                new_mirror = model.make_mirror(ghost.elements[0].z if ghost else 0.0, **wanted)
                self.next_mirror_settings = wanted  # only now it is known to be valid
                if ghost is not None:
                    side_view.update_ghost_elements([new_mirror])  # cheap: no new placement
                    self.window.show_placement_hint(new_mirror.name)  # "Flat" or "Fold mirror"
                self.bar.mirror_settings.show_mirror(new_mirror)  # the boxes its shape has
                return
            index = self.selected_mirror_index()
            if index is None:
                return
            model.set_mirror(index, **settings)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self._restore_mirror_settings()
            return
        # A run of small steps (arrow presses) in one box is one undo step; each flip of an
        # off-axis parabola is one of its own (two merged would undo to the state shown).
        merge_key = None if "collimates" in settings else ("mirror", index, *settings)
        self.window.request_update(undo_merge_key=merge_key)

    def on_scan_pattern_changed(self, pattern: str) -> None:
        """The pattern drop-down chose another pattern for two or more scanners (#375)."""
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
                wanted = changed_window_settings(self.next_window_settings, settings)
                ghost = side_view.placement
                new_window = model.make_window(**wanted, z=ghost.elements[0].z if ghost else 0.0)
                self.next_window_settings = wanted  # only now it is known to be valid
                self.bar.window_settings.show_window(new_window)  # e.g. the shape's sizes
                if ghost is not None:
                    side_view.update_ghost_elements([new_window])  # cheap: no new placement
                return
            index = self.selected_window_index()
            if index is None:
                return
            window = model.state.elements[index]
            assert isinstance(window, PlacedLens)  # as selected_window_index found
            wanted = changed_window_settings(window_settings_of(window), settings)
            model.set_window(index, **wanted)
            self._restore_window_settings(index)  # e.g. the shape's sizes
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
        for settings in (
            self.bar.plate_tilt_settings,
            self.bar.rectangle_tilt_settings,
            self.bar.window_settings.tilt,
        ):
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

    # ------------------------------------------------------------------ immersion media

    def start_medium_picking(self) -> None:
        """The gap under the pointer shows the context bar's medium; a click fills it."""
        medium = self.bar.medium_settings.medium()
        self.bar.medium_settings.show_medium(medium)
        self.window.side_view.media.start_picking(medium)
        self.window.statusBar().showMessage(
            f"Click a gap to fill it with {material_in_text(medium)}. Esc ends."
        )

    def fill_clicked_gap(self, gap_index: int) -> None:
        """The Immersion tool's click fills one gap. Then back to Move: a further click would fill
        another by accident (Rob)."""
        if self.fill_gap(gap_index):
            self.choose_tool(Tool.MOVE)

    def on_medium_changed(self, medium: str) -> None:
        """The context bar's medium: the one the Immersion tool fills with, or the selected
        gap's."""
        if self.tool == Tool.ADD_MEDIUM:
            self.start_medium_picking()
            return
        gap_index = self.window.side_view.media.selected_gap
        if gap_index is not None:
            self.fill_gap(gap_index, medium)

    def fill_gap(self, gap_index: int, medium: str | None = None) -> bool:
        """Fill a gap with a medium (default: the context bar's), or say why not. True if filled."""
        if medium is None:
            medium = self.bar.medium_settings.medium()
        try:
            self.window.model.set_gap_medium(gap_index, medium)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.on_medium_selected(self.window.side_view.media.selected_gap)
            return False
        self.window.request_update()
        return True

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
        self.show_detector_settings()  # a new shape shows other boxes,
        self.bar.fit_to_width()  # so make room now: the bar may be painted before Qt asks for it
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

    def tell_browser_the_wavelengths(self) -> None:
        """The beams' wavelengths decide which lenses the browser lists, and which black boxes
        in it can be chosen."""
        self.window.lens_browser.set_design_wavelengths(
            [beam.wavelength_nm for beam in self.window.model.state.fields]
        )

    def on_polarisation_part_chosen(self) -> None:
        """Another catalogue wave plate, polariser or cube, or a custom one: its ghost follows the
        pointer."""
        if self.tool == Tool.ADD_BEAM_SPLITTER_CUBE:
            self.cube_tool.start_placement()
        elif self.tool in PLATE_TOOLS:
            self.polarisation_tool.start_placement()

    def on_catalogue_lens_chosen(self, entry: CatalogEntry | None) -> None:
        """A part was chosen in the browser: its ghost follows the pointer (None: no ghost)."""
        if self.tool != Tool.ADD_CATALOGUE_LENS or self.window.lens_browser.replacing:
            return
        if entry is None:
            self._replace_placement(None)
        else:
            # A lens, with its diode window if it has one (#144), or a mirror (#481, #534)
            elements, assembly_name = self.window.model.make_catalogue_part(
                entry.part_number, vendor=entry.vendor
            )
            self._replace_placement(elements, assembly_name)

    def on_cube_chosen(self, inputs: dict | None) -> None:
        """A cage cube was chosen or changed in the drawer (#450). With the cube tool, its ghost
        follows the pointer, to go on as a live instrument; with Move, the selected cube is
        rebuilt from it (or, if that is refused, the drawer shows the cube as it is)."""
        if self.tool == Tool.MOVE and inputs is not None:
            self.window.instruments.change_selected_cube(inputs)
            return
        if self.tool != Tool.ADD_CAGE_CUBE:
            return
        if inputs is None:
            self._replace_placement(None)
            return
        kind = instruments.kind_of(cage_cubes.KIND_NAME)
        checked = kind.checked_inputs(inputs)
        new_elements = instruments.built_elements(kind, checked, 0.0)
        self.place_instrument(new_elements, Instrument(kind.name, checked))

    def place_instrument(self, new_elements: list[AnyElement], instrument: Instrument) -> None:
        """Let an instrument's elements follow the pointer until a click puts it on the bench."""
        name = instruments.kind_of(instrument.kind).default_name(instrument.inputs)
        self._replace_placement(new_elements, name, instrument)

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
            f"Choose a lens to replace {lens.part_number}, then press Replace. F turns it round, "
            "Esc cancels."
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
