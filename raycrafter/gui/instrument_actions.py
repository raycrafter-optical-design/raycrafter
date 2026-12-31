"""The Instruments menu and the live instruments on the bench (#377), for the main window.

Instruments > (a kind) opens ``InstrumentDialog`` for its inputs (the refractor's, the
SCT's and the Hubble's ``TelescopeDialog``, which shows the telescope designed from them), then starts a new design
holding the instrument (asking about unsaved changes first) and selects it. The kinds taken from a
paper (``InstrumentKind.publication``) come last, below a divider: theirs is
``PublishedInstrumentDialog``, which says what they are, and they start at their defaults. While one of its
elements is selected with Move, the context bar shows its inputs (its warnings are above the
side view, its results in its dialog)
(``gui.instrument_settings``; a kind with many inputs has them in ``InstrumentDialog``, opened
by "Inputs…"; a telescope's eyepiece and view are on the bar too, #459): Rebuild builds it
again from the inputs, Detach makes it single elements. The
element menu adds Detach and Remove for an instrument's element. Every edit goes through
``OpticalModel``; the rules, and the reason an edit of one of its elements is refused, are those
of ``raycrafter.core.instruments``."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QWidget,
)

from raycrafter import palette
from raycrafter.core import (
    cage_cubes,
    eyepieces,
    hubble,
    instruments,
    newtonian,
    part_focus,
    refractor,
    relay_4f,
    sct,
)
from raycrafter.core.assemblies import assembly_indices
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind
from raycrafter.core.state import InstrumentInput, OpticalState
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.eyepiece_control import EyepieceControl
from raycrafter.gui.instrument_chooser import InstrumentChooser
from raycrafter.gui.instrument_settings import box_value, input_box, set_box_value
from raycrafter.gui.newtonian_preview import NewtonianPreview
from raycrafter.gui.published_instrument_dialog import PublishedInstrumentDialog
from raycrafter.gui.scrolling_dialog import ScrollingDialog
from raycrafter.gui.style import section_label
from raycrafter.gui.telescope_dialogs import TelescopeDialog
from raycrafter.gui.telescope_sketch import HUBBLE, REFRACTOR, SCT
from raycrafter.gui.tool_palette import Tool

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000
DESCRIPTION_WIDTH_PX = 320
SUMMARY_LINES = 8  # the longest summary, with a line or two wrapped
PART_SUMMARY_LINES = 4  # of a single part (an ETL): its longest refusal, wrapped
RESULTS_LINES = 3  # the most results a kind with no summary has (2, the 4f relay), and one wrapped


class InstrumentDialog(ScrollingDialog):
    """Asks for the inputs of an instrument of one kind: a new one, starting from their
    defaults, or one on the bench, starting from its ``inputs``."""

    def __init__(
        self,
        parent: QWidget | None,
        kind: InstrumentKind,
        inputs: Mapping[str, InstrumentInput] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"New {kind.title}" if inputs is None else f"{kind.title} inputs")
        self.kind = kind
        self.start_inputs = {} if inputs is None else dict(inputs)
        self.boxes = {}
        # A telescope's eyepiece inputs are one control (#419), not a box each.
        self.eyepiece_control = (
            EyepieceControl(with_barrel=all(spec.name != "barrel" for spec in kind.inputs))
            if kind.telescope_optics is not None
            else None
        )
        if self.eyepiece_control is not None:
            self.eyepiece_control.set_values({} if inputs is None else inputs)
        for spec in self._own_inputs():
            box = input_box(spec)
            set_box_value(box, spec.default if inputs is None else inputs[spec.name])
            if kind.single_part and isinstance(box, QDoubleSpinBox):
                # Follow typing: OK, while it is off, takes no focus, so a click would not apply it
                box.setKeyboardTracking(True)
            self.boxes[spec.name] = box
        self.preview = NewtonianPreview() if kind is newtonian.KIND else None
        self.results: QLabel | None = None  # a kind with no summary lists its results here
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if self.preview is not None:
            self.heading = self.preview.heading
            self._layout_newtonian(self.preview, buttons)
        else:
            form = QFormLayout()
            self.heading = QLabel(kind.description)
            self.heading.setWordWrap(True)
            self.heading.setFixedWidth(DESCRIPTION_WIDTH_PX)
            form.addRow(self.heading)
            for spec in self._own_inputs():
                form.addRow(f"{spec.label} =", self.boxes[spec.name])
            if self.eyepiece_control is not None:
                form.addRow(self.eyepiece_control)
            if kind.summary is None:
                # Its results, live (#459): they are nowhere else in the window.
                form.addRow(section_label("Results"))
                self.results = QLabel()
                self.results.setWordWrap(True)
                self.results.setFixedWidth(DESCRIPTION_WIDTH_PX)
                self.results.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
                self.results.setFixedHeight(
                    RESULTS_LINES * self.results.fontMetrics().lineSpacing()
                )
                form.addRow(self.results)
            self.lay_out(form, buttons)
            if kind.summary is not None:
                self.heading.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
                lines = PART_SUMMARY_LINES if kind.single_part else SUMMARY_LINES
                self.heading.setFixedHeight(lines * self.heading.fontMetrics().lineSpacing())
        if self.eyepiece_control is not None:
            self.eyepiece_control.changed.connect(self.show_summary)
        if kind.summary is not None or self.results is not None:
            for box in self.boxes.values():
                changed = (
                    box.currentIndexChanged
                    if isinstance(box, CurrentFirstComboBox)
                    else box.valueChanged
                )
                changed.connect(self.show_summary)
            self.show_summary()

    def _layout_newtonian(self, preview: NewtonianPreview, buttons: QDialogButtonBox) -> None:
        """Keep editable inputs together beside the live section."""
        columns = QHBoxLayout()
        columns.setSpacing(26)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setVerticalSpacing(12)
        for spec in self._own_inputs():
            box = self.boxes[spec.name]
            if not isinstance(box, CurrentFirstComboBox):
                box.setKeyboardTracking(
                    True
                )  # the preview follows typing without editing the bench
            if spec.name == "primary_diameter_mm":
                form.addRow(section_label("Primary mirror"))
            if spec.name == "barrel":
                form.addRow(section_label("Field and focuser"))
            if spec.name == "coma_corrector":
                form.addRow(section_label(spec.label))
                box.setFixedWidth(max(260, box.width()))
                form.addRow(box)
            else:
                box.setFixedWidth(122)
                form.addRow(spec.label, box)
        if self.eyepiece_control is not None:
            form.addRow(section_label("Eyepiece"))
            form.addRow(self.eyepiece_control)
        columns.addLayout(form)
        columns.addWidget(preview)
        self.lay_out(columns, buttons, (20, 16, 20, 16))

    def _own_inputs(self) -> list[InputSpec]:
        """The inputs that have a box of their own: all but a telescope's eyepiece inputs."""
        if self.eyepiece_control is None:
            return list(self.kind.inputs)
        return [spec for spec in self.kind.inputs if spec.name not in eyepieces.INPUT_NAMES]

    def show_summary(self) -> None:
        """Say what the inputs make, or why they make nothing (in the warning colour)."""
        if self.eyepiece_control is not None:
            self._show_eyepiece()
        if self.preview is not None:
            self.ok_button.setEnabled(self.preview.refresh(self.input_values()))
            return
        if self.results is not None:
            self._show_results()
            return
        assert self.kind.summary is not None
        try:
            text, style = self.kind.summary(self.input_values()), ""
        except ValueError as error:
            text, style = str(error), f"color: {palette.WARNING_TEXT};"
        if self.kind.single_part:  # it can be changed again at once, so nothing is lost
            self.ok_button.setEnabled(not style)
        self.heading.setText(text)
        self.heading.setStyleSheet(style)

    def _show_results(self) -> None:
        """List the results of the inputs, one a line, or why they make nothing (in the
        warning colour); OK only if they make something."""
        assert self.results is not None
        try:
            results = self.kind.results(self.kind.checked_inputs(self.input_values()))
            text, style = "\n".join(result.text() for result in results), ""
        except ValueError as error:
            text, style = str(error), f"color: {palette.WARNING_TEXT};"
        self.results.setText(text)
        self.results.setStyleSheet(style)

    def _show_eyepiece(self) -> None:
        """Show the magnifications and the eyepiece's results for the telescope the inputs
        make (nothing if they make none)."""
        control = self.eyepiece_control
        assert control is not None and self.kind.telescope_optics is not None
        values = self.input_values()
        try:
            scope = self.kind.telescope_optics(self.kind.checked_inputs(values))
        except ValueError:
            control.set_telescope_focal_length(None)
            control.readout([])
            return
        control.set_telescope_focal_length(scope.focal_length_mm)
        control.readout(eyepieces.readout(scope, values))

    def input_values(self) -> dict[str, InstrumentInput]:
        """Every input as its box shows it, by name; one that was not changed as it was given, as a
        box rounds."""
        values = {name: self._value(name, box) for name, box in self.boxes.items()}
        if self.eyepiece_control is not None:
            values.update(self.eyepiece_control.values())
        return values

    def _value(self, name: str, box: QDoubleSpinBox | CurrentFirstComboBox) -> InstrumentInput:
        """The value of an input's box, or what it started from if it still shows that."""
        value = box_value(box)
        start = self.start_inputs.get(name)
        if isinstance(box, QDoubleSpinBox) and isinstance(start, int | float):
            if box.textFromValue(float(start)) == box.textFromValue(box.value()):
                return start
        return value


class InstrumentActions:
    """Carries out the Instruments menu and the instrument page for the main window.

    Parameters
    ----------
    window : MainWindow
        Its ``model``, ``context_bar`` and ``side_view`` are used.
    """

    def __init__(self, window: MainWindow) -> None:
        self.window = window
        self.settings = window.context_bar.instrument_settings
        # True while the selected instrument is rebuilt: the selection is cleared and made again,
        # and the cube drawer must stay as it is between the two (it would slide out and in).
        self.reselecting = False
        # True while the selected instrument is rebuilt from the bar: the bar's page stays, as a box
        # that is hidden, even for a moment, stops repeating while its arrow is held down.
        self.rebuilding = False
        self.settings.rebuild_requested.connect(self.rebuild_selected)
        self.settings.inputs_requested.connect(self.edit_selected_inputs)
        self.settings.detach_requested.connect(self.detach_selected)
        self.settings.part_adjusted.connect(self.adjust_selected_part)
        self.settings.collimate_requested.connect(self.collimate_selected_part)
        self.settings.systems_requested.connect(self.choose_another)
        self.panel = window.instrument_panel
        self.panel.changed.connect(self.change_from_panel)
        self.panel.systems_requested.connect(self.choose_another)
        self.panel.closed.connect(self.close_panel)

    def build_menu(self, menu: QMenu) -> None:
        """Fill the Instruments menu: one entry per kind, then, below a divider, those taken from a
        paper (``InstrumentKind.publication``). The 4f relay is left out: files, scripts and agents
        still have it. So are the kinds placed from a window of their own
        (``InstrumentKind.in_instruments_menu``: cage cubes, beam expanders)."""
        kinds = [
            kind
            for kind in instruments.KINDS.values()
            if kind is not relay_4f.KIND and kind.in_instruments_menu
        ]
        for kind in kinds:
            if kind.publication is None and not kind.presets:
                action = menu.addAction(f"{kind.title}…")
                action.triggered.connect(lambda _checked=False, kind=kind: self.add(kind))
        menu.addSeparator()
        for kind in kinds:
            if kind.publication is not None:
                action = menu.addAction(f"{kind.title}…")
                action.triggered.connect(lambda _checked=False, kind=kind: self.introduce(kind))
            elif kind.presets:
                action = menu.addAction(f"{kind.title}…")
                action.triggered.connect(lambda _checked=False, kind=kind: self.choose(kind))

    def _input_dialog(
        self, kind: InstrumentKind, values: Mapping[str, InstrumentInput] | None
    ) -> InstrumentDialog | TelescopeDialog:
        """The dialog that asks for a kind's inputs, starting from ``values`` (None: the
        defaults): the refractor's, the SCT's and the Hubble's ``TelescopeDialog``, else
        ``InstrumentDialog``."""
        if kind is refractor.KIND:
            return TelescopeDialog(self.window, REFRACTOR, values)
        if kind is sct.KIND:
            return TelescopeDialog(self.window, SCT, values)
        if kind is hubble.KIND:
            return TelescopeDialog(self.window, HUBBLE, values)
        return InstrumentDialog(self.window, kind, values)

    def add(self, kind: InstrumentKind) -> None:
        """Ask for the inputs of an instrument of ``kind``, then start a new design that holds
        it (offering to save the one on the bench) and select it. If the inputs are refused,
        the reason is in the status bar and the dialog opens again with them."""
        values = None
        while True:
            dialog = self._input_dialog(kind, values)
            dialog.setWindowTitle(f"New {kind.title}")
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            values = dialog.input_values()
            try:
                # On a bench of its own, so that nothing is lost to inputs that are refused.
                instruments.add_instrument(OpticalState(), kind.name, values)
                break
            except ValueError as error:
                self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
        self._place(kind, values)

    def introduce(self, kind: InstrumentKind) -> None:
        """Say what a published instrument is and, on OK, start a new design that holds it at its
        defaults."""
        if PublishedInstrumentDialog(self.window, kind).exec() == QDialog.DialogCode.Accepted:
            self._place(kind, kind.default_inputs())

    def choose(self, kind: InstrumentKind, chosen: int = 0) -> None:
        """Show the instruments that a kind offers (``InstrumentKind.presets``) and, on OK, put the
        chosen one on the bench: in place of the selected one if they are of one kind, which undo
        takes back, else as a new design."""
        dialog = InstrumentChooser(self.window, kind, chosen)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        preset = dialog.preset
        new_kind = instruments.kind_of(preset.kind)
        inputs = {**new_kind.default_inputs(), **preset.inputs}
        index = self.selected_index()
        if index is not None:
            there = instruments.instrument_of(self.window.model.state, index)
            if there.kind == preset.kind:
                self.rebuild_selected(inputs)
                self.show_in_drawer(self.selected_index())
                return
        self._place(new_kind, inputs)

    def choose_another(self) -> None:
        """Show the list that the selected instrument was chosen from, it chosen."""
        index = self.selected_index()
        if index is None:
            return
        there = instruments.instrument_of(self.window.model.state, index)
        for kind in instruments.KINDS.values():
            for number, preset in enumerate(kind.presets):
                same = all(there.inputs.get(name) == value for name, value in preset.inputs.items())
                if preset.kind == there.kind and same:
                    self.choose(kind, number)
                    return

    def _place(self, kind: InstrumentKind, values: Mapping[str, InstrumentInput]) -> None:
        """Start a new design that holds an instrument (offering to save the one on the bench) and
        select it."""
        model = self.window.model
        if not self.window.files.new_design_with(lambda: model.add_instrument(kind.name, values)):
            return
        self.window.tools.choose_tool(Tool.MOVE)
        first = 0 if kind.return_pass is None else kind.return_pass(values)  # the moving mirror
        self.window.side_view.set_selected_element(first)
        if kind.opens_folded:  # a telescope is less confusing folded (#498)
            self.window.folded.show_folded()
        if kind.opening_view is not None:
            self.window.show_opening_view(kind.opening_view)
        self.show_in_drawer(first)  # which the plots may have covered

    def selected_index(self) -> int | None:
        """The selected element's index if it belongs to an instrument, else None."""
        index = self.window.side_view.selected_index
        state = self.window.model.state
        if index is None or index >= len(state.elements):
            return None
        return index if instruments.instrument_id(state, index) is not None else None

    def show_for(self, element_index: int | None) -> bool:
        """If the element belongs to an instrument, show the instrument's page in the context
        bar and return True; else change nothing and return False."""
        state = self.window.model.state
        if element_index is None or element_index >= len(state.elements):
            return False
        instrument_id = instruments.instrument_id(state, element_index)
        if instrument_id is None:
            return False
        instrument = state.instruments[instrument_id]
        kind = instruments.kind_of(instrument.kind)
        self.settings.show_instrument(
            instruments.instrument_name(state, instrument_id), kind, instrument.inputs
        )
        if kind.name == cage_cubes.KIND_NAME and not self.window.optomech_drawer.isHidden():
            # A cage cube is changed in its drawer, which follows it as the bar would (#450).
            self.window.optomech_browser.show_inputs(instrument.inputs)
        self.window.context_bar.show_instrument_page()
        return True

    def refresh_results(self) -> None:
        """Show the numbers of the instrument in the panel, and the warnings of every instrument on
        the bench above the side view
        (``side_readouts.InstrumentCaption``); its row only while there is one. Called once
        changes have settled."""
        state = self.window.model.state
        firsts: dict[int, int] = {}  # instrument id -> its first element
        for index in range(len(state.elements)):
            instrument_id = instruments.instrument_id(state, index)
            if instrument_id is not None:
                firsts.setdefault(instrument_id, index)
        warnings = [
            result.text()
            for index in firsts.values()
            for result in instruments.instrument_results(state, index)
            if result.warning
        ]
        self.window.side_view.instrument_caption.show(warnings, bool(firsts))
        if not self.window.instrument_drawer.isHidden():  # after an undo, or a change by a script
            self._show_in_panel(self.selected_index())

    def rebuild_selected(
        self, values: dict[str, InstrumentInput], undo_merge_key: Hashable | None = None
    ) -> bool:
        """Rebuild the selected instrument from the inputs in the bar (one undo step, merged
        with the last by ``undo_merge_key``), or say why not and show its inputs as they are.
        True if it was rebuilt."""
        index = self.selected_index()
        if index is None:
            return False
        try:
            index = self._rebuild(index, values)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.show_for(index)
            return False
        self._redraw_with_selected(index, undo_merge_key)
        return True

    def adjust_selected_part(self, values: dict[str, InstrumentInput]) -> None:
        """A box of a part's own page was changed (a beam expander's focus): apply it at once.
        Steps in a row are undone together."""
        self.rebuild_selected(values, ("part adjusted", self.selected_index()))

    def collimate_selected_part(self) -> None:
        """Focus the selected part (a beam expander) so that the selected beam leaves parallel."""
        element_index = self.selected_index()
        if element_index is None:
            return
        try:
            inputs, problem = part_focus.collimated_inputs(self.window.model.state, element_index)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        if self.rebuild_selected(inputs) and problem:
            self.window.statusBar().showMessage(problem, STATUS_MESSAGE_MS)

    def _rebuild(self, element_index: int, values: Mapping[str, InstrumentInput]) -> int:
        """Rebuild the instrument of this element and return which element to select then: the same
        one, or the instrument's last where it has fewer elements now."""
        state = self.window.model.state
        first = assembly_indices(state, element_index)[0]
        self.window.model.set_instrument_inputs(element_index, values)
        return min(element_index, assembly_indices(state, first)[-1])

    def edit_selected_inputs(self) -> None:
        """Open the selected instrument's inputs in a dialog (for a kind with more inputs than
        the bar has room for) and rebuild it from them on OK. If they are refused, the reason
        is in the status bar and the dialog opens again with the values the user gave."""
        index = self.selected_index()
        if index is None:
            return
        instrument = instruments.instrument_of(self.window.model.state, index)
        kind = instruments.kind_of(instrument.kind)
        values = dict(instrument.inputs)
        while True:
            dialog = self._input_dialog(kind, values)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            values = dialog.input_values()
            if self.rebuild_selected(values):
                return

    def detach_selected(self) -> None:
        """Make the selected instrument single elements; the bar then shows the element's own
        settings."""
        index = self.selected_index()
        if index is not None:
            self.detach(index)

    def detach(self, element_index: int) -> None:
        """Make the instrument of this element single elements (one undo step)."""
        self.window.model.detach_instrument(element_index)
        self.window.tools.on_element_selected(element_index)  # its own settings now
        self.window.request_update()

    def remove(self, element_index: int) -> None:
        """Take the whole instrument of this element off the bench, or say why not."""
        try:
            self.window.model.remove_instrument(element_index)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.window.side_view.rebuild_element_graphics()
        self.window.request_update()

    def add_menu_entries(self, menu: QMenu, element_index: int) -> None:
        """Add Detach and Remove to the element menu of an instrument's element; only Delete
        for a single-part one (a cage cube, a beam expander)."""
        menu.addSeparator()
        if instruments.single_part_indices(self.window.model.state, element_index) is not None:
            menu.addAction("Delete\tDel").triggered.connect(lambda: self.remove(element_index))
            return
        menu.addAction("Detach instrument").triggered.connect(lambda: self.detach(element_index))
        menu.addAction("Remove instrument").triggered.connect(lambda: self.remove(element_index))

    def change_from_panel(self, inputs: dict[str, InstrumentInput], name: str) -> None:
        """The panel changed the selected instrument (#605): rebuild it, or say there why not. The
        changes of one input in a row are undone together."""
        index = self.selected_index()
        if index is None:
            return
        try:
            rebuilt_index = self._rebuild(index, inputs)
        except ValueError as error:
            self.panel.show_refusal(str(error))
            return
        self._redraw_with_selected(rebuilt_index, ("instrument input", index, name))
        self._show_in_panel(self.selected_index())

    def close_panel(self) -> None:
        """Back to the plots, the instrument still selected."""
        self.window.show_in_bottom_right(self.window.right_tabs)

    def _show_in_panel(self, index: int | None) -> bool:
        """Show the instrument of this element in the panel; False if it has none."""
        state = self.window.model.state
        instrument_id = None if index is None else instruments.instrument_id(state, index)
        if index is None or instrument_id is None:
            return False
        there = instruments.instrument_of(state, index)
        kind = instruments.kind_of(there.kind)
        if kind.explorer is None:
            return False
        name = instruments.instrument_name(state, instrument_id)
        results = kind.results(there.inputs)
        self.panel.show_instrument(name, kind, there.inputs, results)
        drawer = self.window.instrument_drawer
        if drawer.browser.width() != drawer.body_width():  # another kind may have wider rows
            drawer.refit()  # not at every step of a slider: it repaints the whole window
        return True

    @contextmanager
    def keeping_panel(self) -> Iterator[None]:
        """Round a redraw of a changed design (an undo, an edit by an agent), which clears the
        selection: an open panel stays, and shows what is there now, if there still is such an
        instrument at the place that was selected; else it closes."""
        shown = self.window.side_view.selected_index
        if shown is None or self.window.instrument_drawer.isHidden():
            yield
            return
        self.reselecting = True
        try:
            yield
        finally:
            self.reselecting = False
        is_there = shown < len(self.window.model.state.elements) and self._show_in_panel(shown)
        self.window.side_view.set_selected_element(shown if is_there else None)
        if not is_there:
            self.show_in_drawer(None)  # nothing was selected already, so nobody was told

    def show_in_drawer(self, element_index: int | None) -> None:
        """A selected cage cube is changed in the optomech drawer (#450), and an instrument to be
        played with in its panel (#605): open it on the inputs; close it when anything else, or
        nothing, is selected."""
        window = self.window
        state = window.model.state
        if not self.reselecting:
            if self._show_in_panel(element_index):
                window.show_in_bottom_right(window.instrument_panel)
                return
            if not window.instrument_drawer.isHidden():
                window.show_in_bottom_right(window.right_tabs)
        cube = (
            None if element_index is None else instruments.cage_cube_indices(state, element_index)
        )
        if cube is None:
            if self.reselecting:
                return  # only a rebuild clearing the selection, which is made again at once
            if not window.optomech_drawer.isHidden():
                window.show_in_bottom_right(window.right_tabs)
            return
        window.optomech_browser.show_inputs(instruments.instrument_of(state, cube[0]).inputs)
        window.show_in_bottom_right(window.optomech_browser)

    def change_selected_cube(self, inputs: dict[str, InstrumentInput]) -> None:
        """The drawer changed the selected cage cube (#450): rebuild it, or, if that is refused,
        show it as it is. Steps of the thickness in a row are undone together, as a slider's
        are."""
        index = self.window.side_view.selected_index
        state = self.window.model.state
        if index is None or instruments.cage_cube_indices(state, index) is None:
            return
        before = instruments.instrument_of(state, index).inputs
        changed = {name for name in inputs if inputs[name] != before.get(name)}
        key = ("cube thickness", index) if changed == {"dichroic_thickness_mm"} else None
        if not self.rebuild_selected(inputs, key):
            self.show_in_drawer(index)

    def _redraw_with_selected(
        self, element_index: int, undo_merge_key: Hashable | None = None
    ) -> None:
        """After a rebuild (its elements may differ in number): new graphics, the same element
        selected again, its page brought up to date, the field editor too (a telescope sets
        the fields, #459), and a redraw."""
        side_view = self.window.side_view
        self.reselecting = self.rebuilding = True
        try:
            side_view.rebuild_element_graphics()  # this clears the selection
            side_view.set_selected_element(element_index)
        finally:
            self.reselecting = self.rebuilding = False
        self.show_for(element_index)
        self.window.field_editor.refresh()
        self.window.request_update(undo_merge_key)
