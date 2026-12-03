"""The "Design" controls of the context bar: named designs to keep, choose and compare (#81).

``DesignBar`` sits in the context bar, left of the document's name. Its drop-down lists the
named designs kept with the project (``raycrafter.core.named_designs``); the one the bench
came from is shown, with " (edited)" once the bench has changed since. Beside it:

- **+** keeps the bench as a new design, asking for a name and a note;
- **Update** keeps the bench's changes in the current design;
- **⋯** renames the current design, changes its note, or forgets it (the bench stays);
- **Compare** opens a page in the web browser with every design side by side. While the page
  is built and sent, the button stays pressed and greyed out, and says what is happening; the
  page is served from this computer (``raycrafter.report.page_server``), so the window knows
  when the browser has shown it.

When the context bar is short of room it collapses these controls (``DesignBar.set_compact``)
to one button showing the current design, whose menu holds the designs and every action.

Option (Alt) with the left or right arrow key chooses the previous or next design (the
shortcuts are made by the main window). Choosing a design while the bench has changes asks
whether to keep them first. Choosing is an undo step, so discarded changes can still be
brought back. "Lock focus" is switched off if it would move the chosen design's image plane, and comes back
at the next design it would not move.
"""

from __future__ import annotations

import threading
import webbrowser
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QToolButton,
    QWidget,
)

from raycrafter.core.named_designs import MAX_NAME_LENGTH, suggested_name
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, RIGHT_ALIGNED
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.report.comparison import ComparedDesign, comparison_request
from raycrafter.report.page_server import PageServer
from raycrafter.report.report_process import ReportProcess

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000
COMPARE_TEXT = "Compare"
SHOW_TIMEOUT_MS = 30000  # give up waiting for the browser to show the comparison after this
BUILD_FAILED = "error: "  # starts what the building thread sends back when it failed
DESIGN_BOX_WIDTH_PX = 170
COMPACT_BUTTON_WIDTH_PX = 140
COMPACT_BUTTON_PADDING_PX = 16  # inside the pill, either side of its text together
NOT_KEPT_TEXT = "(not kept)"
KEEP_FIRST_TEXT = "+ Keep design"
LAYOUT_SPACING_PX = 4
# The answers to "keep the bench's changes before choosing another design?"
UPDATE, KEEP_AS_NEW, DISCARD, CANCEL = "update", "keep as new", "discard", "cancel"


class DesignDialog(QDialog):
    """Asks for a design's name and note."""

    def __init__(self, parent: QWidget, title: str, name: str, note: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.name_box = QLineEdit(name)
        self.name_box.setMaxLength(MAX_NAME_LENGTH)
        self.note_box = QLineEdit(note)
        self.note_box.setPlaceholderText("What is special about it (optional)")
        self.note_box.setMinimumWidth(320)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form = QFormLayout(self)
        form.addRow("Name", self.name_box)
        form.addRow("Note", self.note_box)
        form.addRow(buttons)


class DesignBar(QWidget):
    """The named designs' drop-down and buttons; they act on ``window``'s model.

    ``comparison_finished`` carries, from the thread that builds a comparison, the page's
    path or "error: ..." back to the window's thread.
    """

    comparison_finished = pyqtSignal(str)
    comparison_fetched = pyqtSignal()
    comparison_shown = pyqtSignal()

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        self.label = QLabel("Design")
        self.design_box = CurrentFirstComboBox()
        # A fixed width, so that a long name cannot push the bar's other controls off its end.
        self.design_box.setSizeAdjustPolicy(
            CurrentFirstComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.design_box.setFixedSize(DESIGN_BOX_WIDTH_PX, BOX_HEIGHT_PX)
        self.design_box.set_text_alignment(RIGHT_ALIGNED)  # as the bar's other drop-downs
        keys = QKeySequence("Alt+Left, Alt+Right").toString(QKeySequence.SequenceFormat.NativeText)
        self.design_box.setToolTip(
            f"Choose a design kept with this project ({keys} steps through them)"
        )
        self.design_box.activated.connect(self._on_design_activated)

        def button(text: str, tooltip: str, action) -> QToolButton:
            tool_button = QToolButton()
            tool_button.setText(text)
            tool_button.setToolTip(tooltip)
            tool_button.clicked.connect(action)
            return tool_button

        self.add_button = button("+", "Keep the bench as a new design…", self.keep_as_new)
        self.update_button = button(
            "Update", "Keep the bench's changes in this design", self.update_current
        )
        self.more_button = QToolButton()
        self.more_button.setText("⋯")
        self.more_button.setToolTip("More: rename this design, change its note, or forget it")
        self.more_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more_menu = QMenu(self.more_button)
        self.edit_action = more_menu.addAction("Rename or change note…")
        self.edit_action.triggered.connect(self.edit)
        self.remove_action = more_menu.addAction("Forget this design…")
        self.remove_action.triggered.connect(self.remove)
        self.more_button.setMenu(more_menu)
        self.compare_button = button(
            COMPARE_TEXT, "Show every design side by side in the web browser", self.compare
        )
        self.compare_button.setCheckable(True)  # held down while the page is on its way
        self.compact = False  # collapsed to one button (see set_compact)
        self.compact_button = QToolButton()
        self.compact_button.setFixedWidth(COMPACT_BUTTON_WIDTH_PX)
        self.compact_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.compact_menu = QMenu(self.compact_button)
        self.compact_menu.setToolTipsVisible(True)
        self.compact_menu.aboutToShow.connect(self.fill_compact_menu)
        self.compact_button.setMenu(self.compact_menu)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(LAYOUT_SPACING_PX)
        for widget in (
            self.label,
            self.design_box,
            self.add_button,
            self.update_button,
            self.more_button,
            self.compare_button,
            self.compact_button,
        ):
            layout.addWidget(widget)
        self.comparison_finished.connect(self._on_comparison_finished)
        self.comparison_fetched.connect(self._on_comparison_fetched)
        self.comparison_shown.connect(self._on_comparison_shown)
        self.comparison_running = False
        self.page_server: PageServer | None = None
        self.give_up_timer = QTimer(self)  # if the browser never shows the page
        self.give_up_timer.setSingleShot(True)
        self.give_up_timer.timeout.connect(self._on_comparison_not_shown)
        self.refresh()

    @property
    def model(self):
        return self.window.model

    # ------------------------------------------------------------------ showing

    def refresh(self) -> None:
        """Show the designs, and which one the bench is; grey out what cannot be done."""
        model = self.model
        current = model.current_design()
        edited = model.design_is_edited()
        names = [design.name for design in model.named_designs]
        self.design_box.blockSignals(True)
        self.design_box.clear()
        for design in model.named_designs:
            shown = f"{design.name} (edited)" if design.name == current and edited else design.name
            self.design_box.addItem(shown, design.name)
            self.design_box.setItemData(
                self.design_box.count() - 1,
                design.note or design.name,
                3,  # ToolTipRole
            )
        if current is None and names:
            self.design_box.addItem(NOT_KEPT_TEXT, None)
        self.design_box.setCurrentIndex(self.design_box.findData(current))
        self.design_box.blockSignals(False)

        self.update_button.setEnabled(current is not None and edited)
        self.more_button.setEnabled(current is not None)
        for action in (self.edit_action, self.remove_action):  # also in the compact menu
            action.setEnabled(current is not None)
        self.compare_button.setEnabled(not self.comparison_running)
        self.compare_button.setChecked(self.comparison_running)
        self.add_button.setText("+" if names else KEEP_FIRST_TEXT)
        self._show_on_compact_button(current, edited)
        self._show_widgets()

    # ------------------------------------------------------------------ collapsing

    def set_compact(self, compact: bool) -> None:
        """Collapse the controls to one button, or show them all.

        With no design kept there is only the button that keeps one, which loses its label.
        """
        if compact != self.compact:
            self.compact = compact
            self._show_widgets()

    def width_when(self, compact: bool) -> int:
        """The width the controls would take, collapsed or not (px)."""
        widgets = self._widgets_when(compact)
        for widget in widgets:
            widget.ensurePolished()
        widths = [
            max(widget.minimumWidth(), min(widget.sizeHint().width(), widget.maximumWidth()))
            for widget in widgets
        ]
        return sum(widths) + LAYOUT_SPACING_PX * (len(widths) - 1)

    def _widgets_when(self, compact: bool) -> list[QWidget]:
        """The widgets shown, collapsed or not."""
        if not self.model.named_designs:
            return [self.add_button] if compact else [self.label, self.add_button]
        if compact:
            return [self.compact_button]
        return [
            self.label,
            self.design_box,
            self.add_button,
            self.update_button,
            self.more_button,
            self.compare_button,
        ]

    def _show_widgets(self) -> None:
        shown = self._widgets_when(self.compact)
        for widget in (
            self.label,
            self.design_box,
            self.add_button,
            self.update_button,
            self.more_button,
            self.compare_button,
            self.compact_button,
        ):
            widget.setVisible(widget in shown)
        self.updateGeometry()

    def _show_on_compact_button(self, current: str | None, edited: bool) -> None:
        """The current design's name on the compact button, or how far a comparison is."""
        suffix = " (edited)" if current is not None and edited else ""
        name = current or NOT_KEPT_TEXT
        if self.comparison_running:
            name, suffix = self.compare_button.text(), ""
        suffix += " \u25be"  # the drop-down's arrow
        self.compact_button.ensurePolished()
        metrics = self.compact_button.fontMetrics()
        room = (
            COMPACT_BUTTON_WIDTH_PX - COMPACT_BUTTON_PADDING_PX - metrics.horizontalAdvance(suffix)
        )
        shortened = metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, room)
        # "&" would otherwise underline the letter after it.
        self.compact_button.setText((shortened + suffix).replace("&", "&&"))
        self.compact_button.setToolTip(f"Design: {current or NOT_KEPT_TEXT}{suffix[:-2]}")

    def fill_compact_menu(self) -> None:
        """Fill the compact button's menu: the designs (the current one first, as in every
        drop-down), then what can be done with them."""
        menu = self.compact_menu
        menu.clear()
        current = self.model.current_design()
        for design in sorted(self.model.named_designs, key=lambda each: each.name != current):
            action = menu.addAction(design.name.replace("&", "&&"))
            action.setCheckable(True)
            action.setChecked(design.name == current)
            action.setToolTip(design.note or design.name)
            action.triggered.connect(lambda _checked, name=design.name: self._choose_listed(name))
        menu.addSeparator()
        menu.addAction("Keep as new design\u2026").triggered.connect(lambda: self.keep_as_new())
        update = menu.addAction("Update this design")
        update.setEnabled(self.update_button.isEnabled())
        update.triggered.connect(self.update_current)
        menu.addAction(self.edit_action)
        menu.addAction(self.remove_action)
        menu.addSeparator()
        compare = menu.addAction("Compare all in the browser")
        compare.setEnabled(not self.comparison_running)
        compare.triggered.connect(self.compare)

    def _choose_listed(self, name: str) -> None:
        self.choose(name)
        self.refresh()

    # ------------------------------------------------------------------ asking

    def ask_name_and_note(self, title: str, name: str, note: str) -> tuple[str, str] | None:
        """The name and note the user gives, or None if they cancel."""
        dialog = DesignDialog(self.window, title, name, note)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.name_box.text(), dialog.note_box.text()

    def ask_before_leaving(self, current: str | None) -> str:
        """What to do with the bench's changes before another design is chosen: UPDATE,
        KEEP_AS_NEW, DISCARD or CANCEL."""
        box = QMessageBox(self.window)
        box.setIcon(QMessageBox.Icon.Question)
        if current is None:
            box.setText("The bench is not kept as a design. Keep it before choosing another?")
        else:
            box.setText(f"The bench has changed since “{current}”. Keep the changes?")
        box.setInformativeText("Discarded changes can be brought back with Undo.")
        answers = {}
        if current is not None:
            answers[box.addButton(f"Update “{current}”", QMessageBox.ButtonRole.AcceptRole)] = (
                UPDATE
            )
        answers[box.addButton("Keep as new…", QMessageBox.ButtonRole.AcceptRole)] = KEEP_AS_NEW
        answers[box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)] = DISCARD
        answers[box.addButton(QMessageBox.StandardButton.Cancel)] = CANCEL
        box.exec()
        return answers.get(box.clickedButton(), CANCEL)

    def confirm_removal(self, name: str) -> bool:
        """True if the user agrees to forget the design."""
        answer = QMessageBox.question(
            self.window,
            "Forget design",
            f"Forget the design “{name}”? The bench is not changed.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    # ------------------------------------------------------------------ actions

    def keep_as_new(self) -> bool:
        """Ask for a name and note and keep the bench as a new design; False if not kept."""
        answer = self.ask_name_and_note(
            "Keep as a new design", suggested_name(self.model.named_designs), ""
        )
        if answer is None:
            return False
        try:
            self.model.add_named_design(*answer)
        except ValueError as error:
            self._say(str(error))
            return False
        self._changed()
        return True

    def update_current(self) -> None:
        """Keep the bench's changes in the current design."""
        current = self.model.current_design()
        if current is not None:
            self.model.update_named_design(current)
            self._changed()

    def edit(self) -> None:
        """Rename the current design or change its note."""
        current = self.model.current_design()
        if current is None:
            return
        design = next(each for each in self.model.named_designs if each.name == current)
        answer = self.ask_name_and_note("Design name and note", design.name, design.note)
        if answer is None:
            return
        try:
            self.model.edit_named_design(current, *answer)
        except ValueError as error:
            self._say(str(error))
        self._changed()

    def remove(self) -> None:
        """Forget the current design, once the user agrees."""
        current = self.model.current_design()
        if current is not None and self.confirm_removal(current):
            self.model.remove_named_design(current)
            self._changed()

    def choose(self, name: str) -> None:
        """Put a design on the bench, first asking about the bench's changes, if any."""
        model = self.model
        current = model.current_design()
        if name == current and not model.design_is_edited():
            return
        if model.design_is_edited():
            answer = self.ask_before_leaving(current)
            if answer == CANCEL or (answer == KEEP_AS_NEW and not self.keep_as_new()):
                self.refresh()
                return
            if answer == UPDATE and current is not None:
                model.update_named_design(current)
        model.choose_named_design(name)
        lock_change = self.window.suit_lock_focus_to_chosen_design()
        self.window.show_new_design()  # redraws, and makes the choice an undo step
        self._changed()
        if lock_change:
            self._say(f"Design: {name} ({lock_change})")

    def choose_neighbour(self, step: int) -> None:
        """Choose the design ``step`` places after the current one (before, if negative),
        going round from the last to the first; the first design if none is current."""
        names = [design.name for design in self.model.named_designs]
        if not names:
            self._say("There are no designs to switch between: keep one with +")
            return
        current = self.model.current_design()
        if current is None:
            target = names[0]
        else:
            target = names[(names.index(current) + step) % len(names)]
        self.window.statusBar().clearMessage()
        self.choose(target)
        if not self.window.statusBar().currentMessage():  # it may already say more
            self._say(f"Design: {target}")

    def compare(self) -> None:
        """Build a page of every design side by side, then open it in the web browser.

        It is built in a separate process, as the report is, from a thread that waits for
        it, so the window carries on meanwhile.
        """
        designs = [
            ComparedDesign(each.name, each.note, each.state) for each in self.model.named_designs
        ]
        current = self.model.current_design()
        if self.model.design_is_edited():
            name = "Bench (not kept)" if current is None else f"{current} (edited)"
            designs.append(ComparedDesign(name, "The bench as it is now", self.model.state))
        request = comparison_request(designs)
        self._set_comparison_stage(
            f"Building the comparison of {len(designs)} designs…", "Building…"
        )

        def build() -> None:
            builder = ReportProcess()
            try:
                self.comparison_finished.emit(builder(request))
            except (OSError, RuntimeError) as error:
                self.comparison_finished.emit(f"{BUILD_FAILED}{error}")
            finally:
                builder.close()

        threading.Thread(target=build, daemon=True).start()

    # ------------------------------------------------------------------ internals

    def _on_design_activated(self, row: int) -> None:
        name = self.design_box.itemData(row)
        if name is None:
            self.refresh()
        else:
            self.choose(name)

    def stop(self) -> None:
        """Stop serving the last comparison (when the window closes)."""
        if self.page_server is not None:
            self.page_server.stop()
            self.page_server = None

    def _set_comparison_stage(self, message: str, button_text: str | None) -> None:
        """Show how far the comparison has got; None as the text ends it."""
        self.comparison_running = button_text is not None
        self.compare_button.setText(button_text or COMPARE_TEXT)
        self.refresh()
        self._say(message, None if self.comparison_running else STATUS_MESSAGE_MS)

    def _on_comparison_finished(self, outcome: str) -> None:
        """The page is built (or failed): serve it and open it in the browser."""
        if outcome.startswith(BUILD_FAILED):
            self._set_comparison_stage(
                f"The comparison failed: {outcome.removeprefix(BUILD_FAILED)}", None
            )
            return
        if self.page_server is not None:
            self.page_server.stop()  # the last comparison's page stays open, as it was
        self.page_server = PageServer(
            outcome, self.comparison_fetched.emit, self.comparison_shown.emit
        )
        try:
            self.page_server.start()
        except OSError as error:
            self._set_comparison_stage(f"The comparison could not be served: {error}", None)
            return
        self._set_comparison_stage("Sending the comparison to your web browser…", "Opening…")
        webbrowser.open(self.page_server.url)
        self.give_up_timer.start(SHOW_TIMEOUT_MS)

    def _on_comparison_fetched(self) -> None:
        if self.comparison_running:
            self._set_comparison_stage("Your web browser is drawing the comparison…", "Opening…")

    def _on_comparison_shown(self) -> None:
        self.give_up_timer.stop()
        self._set_comparison_stage("Comparison shown in your web browser", None)

    def _on_comparison_not_shown(self) -> None:
        if self.comparison_running:
            address = self.page_server.url if self.page_server is not None else ""
            self._set_comparison_stage(
                f"The browser has not shown the comparison yet; it is at {address}", None
            )

    def _changed(self) -> None:
        """Show the change in the bar and in the window's title (unsaved changes)."""
        self.refresh()
        self.window.files.update_title()

    def _say(self, message: str, timeout_ms: int | None = STATUS_MESSAGE_MS) -> None:
        """A message in the status bar; with no timeout it stays until the next one."""
        self.window.statusBar().showMessage(message, timeout_ms or 0)
