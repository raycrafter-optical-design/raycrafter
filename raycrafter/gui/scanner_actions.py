"""What the Scanner tool does (#451): the link between the palette's tool, its context bar page
(``scanner_settings``) and the bench.

With the tool, the scanner drawer (``scanner_browser``) opens, and a ghost of the chosen part
(one mirror, or a pair's two, or one mirror of a pair alone) follows the pointer; a click puts it
on the bench, or between elements, as for the mirror tool (``ToolActions``: the click and its
refusals are the side view's). Choosing another part or rotation makes a new ghost. With Move,
a selected mirror of a catalogue part shows the same page: the part is named, the rotation turns
the unit (by its first mirror, from which a pair's second follows, ``core.scanner_parts``), the
boxes set the scan's range and number of plotted angles, and with two or more scanners a drop-down
the scan pattern. Each change is one undo step.

Scanners need beams (#487). Choosing the tool, or making a mirror scan, while the light is
object points, a light guide or a tissue phantom switches it to beams without asking on an
empty bench, and asks first on one that is not empty (Rob, 261220): "Don't place" leaves the
light and the bench as they are.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QMessageBox

from raycrafter.core import scanner_parts, scanners
from raycrafter.core.state import PlacedMirror
from raycrafter.gui import scanner_browser
from raycrafter.gui.tool_palette import Tool
from raycrafter.lenscatalog import scanners as scanner_catalogue

if TYPE_CHECKING:
    from raycrafter.gui.tool_actions import ToolActions

STATUS_MESSAGE_MS = 5000


class ScannerActions:
    """Carries out the Scanner tool for the main window.

    Parameters
    ----------
    tools : ToolActions
        The tool actions this belongs to; its window, bar and placement are used.
    """

    def __init__(self, tools: ToolActions) -> None:
        self.tools = tools
        # None until the user turns it: each part's default (``scanner_parts.default_rotation_deg``)
        self.chosen_rotation_deg: float | None = None
        settings = self.settings = tools.window.context_bar.scanner_settings
        settings.rotation_changed.connect(self.on_rotation_chosen)
        settings.scan_changed.connect(lambda scan: tools.on_mirror_changed({"scan": scan}))
        settings.pattern_changed.connect(tools.on_scan_pattern_changed)
        settings.fill_changed.connect(self.on_fill_chosen)
        self.browser = tools.window.scanner_browser
        settings.show_part(self.next_label, self.next_rotation_deg)

    # ------------------------------------------------------------------ beams first

    def light_ready(self) -> bool:
        """True if the light is beams, as scanners need, or has just been made beams: without
        asking on an empty bench, else if the user agrees (``ask_to_switch``)."""
        window = self.tools.window
        state = window.model.state
        if scanner_parts.light_is_beams(state):
            return True
        if state.elements and not self.ask_to_switch():
            return False
        window.model.switch_light_to_beams()
        window.field_editor.refresh()
        window.request_update()
        return True

    def ask_to_switch(self) -> bool:
        """Ask whether to make the light beams so that a scanner can be placed."""
        state = self.tools.window.model.state
        if state.tissue_phantom is not None:
            light = "a tissue phantom"
        elif state.light_guide is not None:
            light = "a light guide"
        else:
            light = "object points"
        box = QMessageBox(self.tools.window)
        box.setWindowTitle("Scanners need beams")
        box.setText(f"A scanner needs the light to be beams; it is {light} now.")
        box.setInformativeText(
            "Switch the light to beams? Each beam then enters straight and centred: the "
            "scanners set its angle."
        )
        switch = box.addButton("Switch to beams", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Don't place", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(switch)
        box.exec()
        return box.clickedButton() is switch

    @property
    def next_choice(self) -> tuple[str, int | None]:
        """The part number and mirror alone (None: the whole part) the drawer has chosen."""
        choice = self.browser.chosen()
        assert choice is not None  # the drawer always has one chosen
        return choice

    @property
    def next_label(self) -> str:
        """What the page calls the part being placed."""
        return scanner_browser.chosen_text(
            scanner_catalogue.find_scanner(self.next_choice[0]), self.next_choice[1]
        )

    @property
    def next_is_pair(self) -> bool:
        """True if the next scanner is a whole close-coupled pair (not turned by the user)."""
        part_number, mirror_index = self.next_choice
        return scanner_catalogue.find_scanner(part_number).is_pair and mirror_index is None

    @property
    def next_rotation_deg(self) -> float:
        """The rotation the next scanner gets: the user's choice, else its part's default."""
        if self.chosen_rotation_deg is not None:
            return self.chosen_rotation_deg
        part_number, mirror_index = self.next_choice
        return scanner_parts.default_rotation_deg(
            scanner_catalogue.find_scanner(part_number), mirror_index
        )

    # ------------------------------------------------------------------ placing

    def start_placement(self) -> None:
        """A ghost of the chosen scanner follows the pointer."""
        part_number, mirror_index = self.next_choice
        entry = scanner_catalogue.find_scanner(part_number)
        mirrors = scanner_parts.make_scanner(
            entry,
            0.0,
            self.next_rotation_deg,
            state=self.tools.window.model.state,
            mirror_index=mirror_index,
        )
        whole_pair = entry.is_pair and mirror_index is None
        self.settings.show_part(self.next_label, self.next_rotation_deg, whole_pair)
        self.tools._replace_placement(mirrors, entry.part_number if whole_pair else None)

    # ------------------------------------------------------------------ the selected scanner

    def selected_mirror(self) -> tuple[int, PlacedMirror] | None:
        """The selected element's index and itself if it is a mirror of a catalogue part."""
        index = self.tools.window.side_view.selected_index
        elements = self.tools.window.model.state.elements
        if index is None or index >= len(elements):
            return None
        element = elements[index]
        if isinstance(element, PlacedMirror) and element.scan and element.scan.part is not None:
            return index, element
        return None

    def first_mirror_index(self, index: int) -> int:
        """The index of the mirror that turns the unit the mirror at ``index`` belongs to: its
        own, or for a pair's second the first of that assembly."""
        elements = self.tools.window.model.state.elements
        mirror = elements[index]
        assert isinstance(mirror, PlacedMirror) and mirror.scan is not None
        part = mirror.scan.part
        assert part is not None
        if part.mirror_index == 0 or mirror.assembly_id is None:  # a split pair's mirror is single
            return index
        for other_index, other in enumerate(elements):
            other_part = other.scan.part if isinstance(other, PlacedMirror) and other.scan else None
            if (
                other_part is not None
                and other_part.part_number == part.part_number
                and other_part.mirror_index == 0
                and other.assembly_id == mirror.assembly_id
            ):
                return other_index
        return index

    @staticmethod
    def is_pair_mirror(mirror: PlacedMirror) -> bool:
        """True if the mirror is one of a close-coupled pair still held in one assembly (a
        split pair's mirrors, and one placed alone, are single scanners)."""
        part = mirror.scan.part if mirror.scan else None
        return (
            part is not None
            and mirror.assembly_id is not None
            and scanner_catalogue.find_scanner(part.part_number).is_pair
        )

    def show_selected(self) -> None:
        """Bring the page up to date with the selected scanner mirror (if one is selected)."""
        selected = self.selected_mirror()
        if selected is None:
            return
        index, mirror = selected
        state = self.tools.window.model.state
        first = state.elements[self.first_mirror_index(index)]
        assert isinstance(first, PlacedMirror) and mirror.scan is not None
        assert mirror.scan.part is not None
        self.settings.show_scanner(
            mirror.name,
            first.turn_deg,
            mirror.scan,
            state.scan_pattern,
            len(scanners.scanning_mirrors(state)),
            self.is_pair_mirror(mirror),
            scanners.beam_fill(state),
        )

    # ------------------------------------------------------------------ choices

    def on_scanner_chosen(self, _part_number: str, _mirror_index: int | None) -> None:
        """The drawer: the next scanner is another part, or a pair's mirror alone (only while
        placing; the drawer is open only then)."""
        if self.tools.tool != Tool.ADD_SCANNER:
            return
        self.chosen_rotation_deg = None  # each part starts at its own default
        self.start_placement()

    def on_fill_chosen(self, fraction: float) -> None:
        """The beam fill box: the beam is made as wide as that share of the first scanner."""
        window = self.tools.window
        state = window.model.state
        if not scanners.has_scanners(state):
            return
        width_mm = scanners.beam_width_for_fill(state, fraction)
        try:
            window.model.set_field_value(state.selected_field_index, "diameter_mm", width_mm)
        except ValueError as error:
            window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.show_selected()
            return
        window.request_update(undo_merge_key=("scanner beam fill",))

    def on_rotation_chosen(self, rotation_deg: float) -> None:
        """The rotation box: the next scanner, or the selected one, is turned."""
        window = self.tools.window
        if self.tools.tool == Tool.ADD_SCANNER:
            self.chosen_rotation_deg = rotation_deg
            self.start_placement()
            return
        selected = self.selected_mirror()
        if selected is None:
            return
        first = self.first_mirror_index(selected[0])
        try:
            window.model.set_mirror(first, turn_deg=rotation_deg)
        except ValueError as error:
            window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.show_selected()
            return
        window.request_update(undo_merge_key=("scanner rotation", first))
