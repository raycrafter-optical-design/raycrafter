"""What the Custom button's part tools do (#368): the link between the custom parts drawer
(``custom_parts_panel``), the saved user parts and the bench.

"Add custom lens" (U) opens the drawer with the saved lenses and the form that designs a glass
singlet; "Add custom mirror" with the saved mirrors and the form that designs a mirror; "Add saved
assembly" with the saved assemblies (and live instruments) alone. The part chosen in the list
follows the pointer and a click places it (as one assembly, or a live instrument, if it is one);
"Add custom ETL" opens it with the saved tunable lenses and the form that designs one;
"Add beam expander" lists the bought ones (#628), placed the same way. Rename and the red cross
act on the chosen part, and the cross asks first. A part saved from a form is added to the list,
chosen, and follows the pointer at once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QInputDialog, QMessageBox

from raycrafter.core import beam_expander_parts, instruments, tunable_lens
from raycrafter.core.black_box import check_black_box_wavelengths
from raycrafter.core.mirror_design import MirrorSpec
from raycrafter.core.singlet_design import SingletSpec
from raycrafter.core.state import Instrument, InstrumentInput, PlacedLens, PlacedMirror
from raycrafter.core.user_parts import UserPart
from raycrafter.gui.custom_parts_panel import ASSEMBLY, EXPANDER, LENS, MIRROR, TUNABLE
from raycrafter.gui.tool_palette import Tool

if TYPE_CHECKING:
    from raycrafter.gui.tool_actions import ToolActions

# The tools whose drawer lists saved parts.
PART_TOOLS = (
    Tool.ADD_CUSTOM_LENS,
    Tool.ADD_CUSTOM_MIRROR,
    Tool.ADD_CUSTOM_ETL,
    Tool.ADD_ASSEMBLY,
)

STATUS_MESSAGE_MS = 5000


def part_kind(part: UserPart) -> str:
    """``LENS`` for a lone lens, ``MIRROR`` for a lone mirror, ``TUNABLE`` for a custom ETL, else
    ``ASSEMBLY``."""
    if part.instrument is not None and part.instrument.kind == tunable_lens.KIND_NAME:
        return TUNABLE
    if part.instrument is None and len(part.elements) == 1:
        element = part.elements[0]
        if isinstance(element, PlacedLens):
            return LENS
        if isinstance(element, PlacedMirror):
            return MIRROR
    return ASSEMBLY


def part_label(part: UserPart) -> str:
    """The part's name and its length (an instrument's names its kind), for the list."""
    details = f"{part.length_mm:.1f} mm"
    if part.instrument is not None:
        details = f"{instruments.kind_of(part.instrument.kind).title}, {details}"
    if part_kind(part) == TUNABLE:
        assert part.instrument is not None
        inputs = part.instrument.inputs
        details = f"Ø {inputs['diameter_mm']:g} mm, {tunable_lens.range_text(inputs)}"
    if part_kind(part) == MIRROR:
        mirror = part.elements[0]
        assert isinstance(mirror, PlacedMirror)
        details = f"Ø {mirror.diameter_mm:g} mm"
    return f"{part.name}  ({details})"


class CustomPartActions:
    """Carries out "Add custom lens", "Add custom mirror" and "Add saved assembly" for the
    tools.

    Parameters
    ----------
    tools : ToolActions
        The palette's tools: its window's ``custom_parts_panel`` and model are used, and its
        ``_replace_placement`` starts the ghost.
    """

    def __init__(self, tools: ToolActions) -> None:
        self.tools = tools
        self.window = tools.window
        self.panel = self.window.custom_parts_panel
        # The user parts as last read from disk (``read_parts``).
        self.parts_read: list[UserPart] = []
        # The selected field's wavelength when the forms were last given it (nm).
        self.field_wavelength_nm: float | None = None
        self.panel.part_chosen.connect(lambda _name: self.start_placement())
        self.panel.rename_requested.connect(self.rename_part)
        self.panel.delete_requested.connect(self.delete_part)

    def start(self, kind: str) -> None:
        """Show the drawer's parts and form of this kind (``LENS``, ``MIRROR``, ``TUNABLE``,
        ``ASSEMBLY`` or ``EXPANDER``), and make the part chosen follow the pointer."""
        self.panel.show_kind(kind)
        if kind == EXPANDER:
            self._fill_list()
            self.start_placement()
            return
        # The design wavelength of a singlet or an ETL follows the selected field when that changes; one
        # the user typed is kept otherwise.
        wavelength_nm = self.window.model.state.selected_field.wavelength_nm
        if wavelength_nm != self.field_wavelength_nm:
            self.window.singlet_form.set_wavelength_nm(wavelength_nm)
            self.window.tunable_lens_form.set_wavelength_nm(wavelength_nm)
            self.field_wavelength_nm = wavelength_nm
        problems = self.read_parts()
        self._fill_list()
        self.start_placement()
        if problems:  # e.g. an instrument this version cannot build (#398)
            hint = self.window.statusBar().currentMessage()  # how to place the part, if any
            count = f"{len(problems)} part{'s' if len(problems) > 1 else ''} unreadable"
            self.window.statusBar().showMessage(f"{hint}  {count}: {problems[0]}".strip())

    def read_parts(self) -> list[str]:
        """Read the saved user parts from disk, once for the list and the ghost
        (``parts_read``), and return why each unreadable part file was refused. (Reading
        builds each instrument part again: a few ms for some.)"""
        self.parts_read, problems = self.window.model.user_parts_and_problems()
        return problems

    def part_labels(self, kind: str) -> list[tuple[str, str]]:
        """(label, name) of each part last read of this kind (``LENS``, ``MIRROR``,
        ``TUNABLE`` or ``ASSEMBLY``), or of each bought beam expander (``EXPANDER``)."""
        if kind == EXPANDER:
            parts = beam_expander_parts.PARTS
            return [(beam_expander_parts.part_label(part), part) for part in parts]
        return [
            (part_label(part), part.name) for part in self.parts_read if part_kind(part) == kind
        ]

    def start_placement(self) -> None:
        """The part chosen in the drawer follows the pointer, as one assembly (a live
        instrument, if it holds one)."""
        name = self.panel.chosen_part()
        if self.panel.kind == EXPANDER:
            self._start_expander(name)
            return
        parts = {part.name: part for part in self.parts_read}
        if name not in parts:
            self.tools._replace_placement(None)
            return
        part = parts[name]
        self.tools._replace_placement(part.elements_at(0.0), name, part.instrument)
        if part.note:  # e.g. saved from an instrument RayCrafter no longer has (#453)
            self.window.statusBar().showMessage(part.note, STATUS_MESSAGE_MS)

    def _start_expander(self, part: str | None) -> None:
        """This beam expander follows the pointer, or, if a beam cannot go through it, the drawer
        says why."""
        self.panel.show_refusal("")
        if part is None:
            self.tools._replace_placement(None)
            return
        kind = beam_expander_parts.KIND
        inputs = kind.checked_inputs({**kind.default_inputs(), "part": part})
        state = self.window.model.state
        wavelengths_nm = [light.wavelength_nm for light in state.fields]
        try:
            check_black_box_wavelengths(
                instruments.built_elements(kind, inputs, 0.0), wavelengths_nm
            )
        except ValueError as error:
            self.tools._replace_placement(None)
            self.panel.show_refusal(f"{error}.")
            return
        # The ghost is focused for parallel light, and the part for the beam that meets it, once placed
        inputs, _problem = beam_expander_parts.collimated_inputs(
            inputs, state.selected_field.wavelength_nm
        )
        elements = instruments.built_elements(kind, inputs, 0.0)
        self.tools.place_instrument(elements, Instrument(kind.name, inputs))
        placement = self.window.side_view.placement
        if placement is not None:
            placement.is_collimated_when_placed = True

    def rename_part(self, name: str) -> None:
        """Ask for a new name for a saved part, and rename it."""
        new_name, accepted = QInputDialog.getText(
            self.window, "Rename part", f"New name for {name!r}:", text=name
        )
        new_name = new_name.strip()
        if not accepted or not new_name or new_name == name:
            return
        try:
            self.window.model.rename_user_part(name, new_name)
        except (OSError, ValueError) as error:
            self._refresh(f"Could not rename the part: {error}")
            return
        self._refresh(f"Renamed part {name!r} to {new_name!r}", new_name)

    def delete_part(self, name: str) -> None:
        """Delete a saved part, after asking: it cannot be undone."""
        answer = QMessageBox.question(
            self.window,
            "Delete part?",
            f"Delete the saved part {name!r}? This cannot be undone. Parts already on the "
            "bench stay.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.window.model.delete_user_part(name)
        except (OSError, ValueError) as error:
            self._refresh(f"Could not delete the part: {error}")
            return
        self._refresh(f"Deleted part {name!r}")

    def save_singlet(self, spec: SingletSpec, name: str | None) -> None:
        """Save the singlet designed in the drawer's form as a user part, then choose it.

        Raises
        ------
        ValueError
            If it cannot be designed or saved (the form shows why).
        """
        _design, part = self.window.model.make_singlet_part(spec, name)
        self._refresh(f"Saved custom lens {part.name!r}", part.name)

    def save_mirror(self, spec: MirrorSpec, name: str | None) -> None:
        """Save the mirror designed in the drawer's form as a user part, then choose it.

        Raises
        ------
        ValueError
            If it cannot be designed or saved (the form shows why).
        """
        _mirror, part = self.window.model.make_mirror_part(spec, name)
        self._refresh(f"Saved custom mirror {part.name!r}", part.name)

    def save_tunable_lens(self, inputs: dict[str, InstrumentInput], name: str | None) -> None:
        """Save the ETL designed in the drawer's form as a user part, then choose it.

        Raises
        ------
        ValueError
            If it cannot be made or saved (the form shows why).
        """
        part = self.window.model.make_tunable_lens_part(inputs, name)
        self._refresh(f"Saved custom ETL {part.name!r}", part.name)

    def parts_changed(self, tool_before: Tool) -> None:
        """An agent changed the saved parts while ``tool_before`` was on: if its drawer lists
        them, list them again, keeping the part chosen if it is still there, and start its
        ghost afresh. (If the edit also changed the bench, the redraw ended the ghost, and with
        it the tool, which is then chosen again.)"""
        if tool_before not in PART_TOOLS:
            return
        if self.tools.tool == tool_before:
            self.read_parts()
            self._fill_list()
            self.start_placement()
        else:
            self.window.tool_palette.tool_actions[tool_before].trigger()

    def _fill_list(self, chosen_name: str | None = None) -> None:
        if self.panel.kind == EXPANDER and chosen_name is None:
            chosen_name = self._expander_for_the_beams()
        self.panel.set_parts(self.part_labels(self.panel.kind), chosen_name)

    def _expander_for_the_beams(self) -> str | None:
        """The beam expander chosen last, or, if the beams cannot go through it, the first that
        they can; None if they can go through none."""
        wavelengths_nm = [light.wavelength_nm for light in self.window.model.state.fields]
        suitable = beam_expander_parts.parts_for(wavelengths_nm)
        chosen = self.panel.chosen_part()
        if chosen in suitable:
            return chosen
        return suitable[0] if suitable else None

    def _refresh(self, message: str, chosen_name: str | None = None) -> None:
        """Read the saved parts again, restart the ghost, then show ``message``."""
        self.read_parts()
        self._fill_list(chosen_name)
        self.start_placement()
        self.window.statusBar().showMessage(message, STATUS_MESSAGE_MS)
