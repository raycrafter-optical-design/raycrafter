"""What the tools for wave plates and polarisers do (#592): the link between the palette's button, its
context bar page (``polarisation_settings``) and the bench.

There is a tool for each kind of plate (``POLARISATION_KINDS``), all on one button. With one of them,
a ghost of its plate with the bar's settings follows the pointer, and a click places it, as for a
window (``ToolActions``). Another kind chosen in the bar meanwhile makes the other tool the active
one. A new wave plate is made for the selected field's wavelength until the user gives another. With
Move, a selected plate shows the same page, and a change there changes the plate. On the way back of a
return pass it is the same plate, and the change is made in both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.polarisation_parts import PLATE_SETTINGS
from raycrafter.core.return_pass import layout
from raycrafter.core.state import AnyElement, PlacedLens, is_polarisation_plate
from raycrafter.core.state_elements import PolarisationPlateKind
from raycrafter.gui.tool_palette import POLARISATION_FAMILY, POLARISATION_KINDS, Tool

if TYPE_CHECKING:
    from raycrafter.gui.tool_actions import ToolActions

STATUS_MESSAGE_MS = 5000
DESIGN_WAVELENGTH = "design_wavelength_nm"


class PolarisationActions:
    """Carries out the wave plate and polariser tools for the main window.

    Parameters
    ----------
    tools : ToolActions
        The tool actions this belongs to; its window, bar and placement are used.
    """

    def __init__(self, tools: ToolActions) -> None:
        self.tools = tools
        self.window = tools.window
        self.settings = tools.bar.polarisation_settings
        self.next_settings: dict = {}  # what the user chose; the rest is as made by default
        self.settings.settings_changed.connect(self.on_changed)

    def _new_plate(self, settings: dict, z: float = 0.0) -> PlacedLens:
        """A plate with these settings, for the selected field's wavelength if none is given."""
        model = self.window.model
        made_for = {DESIGN_WAVELENGTH: model.state.selected_field.wavelength_nm}
        return model.make_polarisation_plate(z, **{**made_for, **settings})

    def _list_parts(self, kind: PolarisationPlateKind) -> None:
        """Fill the drawer with the catalogue's plates of this kind."""
        wavelengths_nm = [beam.wavelength_nm for beam in self.window.model.state.fields]
        self.window.polarisation_browser.show_kind(str(kind), wavelengths_nm)

    def _next_plate(self, settings: dict, z: float = 0.0) -> PlacedLens:
        """The plate a click places: the drawer's part, of which only the axis is the bar's, or one
        with these settings."""
        part_number = self.window.polarisation_browser.chosen_part()
        if part_number is None:
            return self._new_plate(settings, z)
        axis = {name: settings[name] for name in PLATE_SETTINGS if name in settings}
        return self.window.model.make_polarisation_part(part_number, z, **axis)[0][0]

    @staticmethod
    def _tool_of(kind: PolarisationPlateKind) -> Tool:
        """The tool that adds this kind of plate."""
        return next(tool for tool, each in POLARISATION_KINDS.items() if each == kind)

    def start_placement(self) -> None:
        """A ghost of the tool's plate, with the context bar's settings, follows the pointer."""
        self.next_settings["kind"] = POLARISATION_KINDS[self.tools.tool]
        self._list_parts(POLARISATION_KINDS[self.tools.tool])
        new_plate = self._next_plate(self.next_settings)
        self.settings.show_plate(new_plate, placing=True)
        self.tools._replace_placement([new_plate])

    def show_for(self, element: AnyElement | None) -> bool:
        """Show the page if a plate is selected; False if the element is something else."""
        if element is None or not is_polarisation_plate(element):
            return False
        self.tools.bar.show_page(POLARISATION_FAMILY[0])  # all have the same page
        self._show(self.selected_index())
        return True

    def selected_index(self) -> int | None:
        """The index of the selected plate, as the light going in meets it; None without one."""
        index = self.window.side_view.selected_index
        state = self.window.model.state
        if index is None or index >= len(state.elements):
            return None
        if not is_polarisation_plate(state.elements[index]):
            return None
        places = layout(state)
        return index if places is None else places.first_pass_index(index)

    def on_changed(self, changed: dict) -> None:
        """A setting from the context bar: for the plate being placed, or the selected one. A
        refused one is explained in the status bar and not applied."""
        side_view = self.window.side_view
        placing = self.tools.tool in POLARISATION_FAMILY
        index = None if placing else self.selected_index()
        if not placing and index is None:
            return
        try:
            if index is None:
                wanted = {**self.next_settings, **changed}
                ghost = side_view.placement
                if "kind" in changed:  # another kind of plate is none of the drawer's part
                    self.window.polarisation_browser.choose_custom()
                new_plate = self._next_plate(wanted, ghost.elements[0].z if ghost else 0.0)
                self.next_settings = wanted  # only now it is known to be valid
                if ghost is not None:
                    side_view.update_ghost_elements([new_plate])
                    self.window.show_placement_hint(new_plate.name)
                if "kind" in changed:  # the button shows what a click adds
                    self.window.tool_palette.set_tool(self._tool_of(changed["kind"]))
                    self._list_parts(changed["kind"])
            else:
                self.window.model.set_polarisation_plate(index, changed)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self._show(index)
            return
        self._show(index)
        if index is not None:
            # A run of small steps (turning the axis) is one undo step.
            self.window.request_update(undo_merge_key=("polarisation plate", index, *changed))

    def _show(self, index: int | None) -> None:
        """Show what the plate being placed (None) or on the bench really has."""
        plate = None if index is None else self.window.model.state.elements[index]
        if not isinstance(plate, PlacedLens):
            plate = self._next_plate(self.next_settings)
        self.settings.show_plate(plate, placing=index is None)
