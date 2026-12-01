"""The tool palette: the narrow strip of labelled tool icons down the left of the main window.

One tool is active at a time, as in a graphics editor. Move is the default. After placing
something an add tool goes back to Move, except the paraxial lens tool, which stays active so
that several can be placed in a row (see ``raycrafter.gui.tool_actions``). Below a separator,
Autofocus is an action, not a tool: it runs once and leaves the active tool as it was. Its
right-click menu chooses what best focus means.

What each tool does is up to the main window (see ``raycrafter.gui.tool_actions``); this
module only shows the tools and reports the user's choice.
"""

from __future__ import annotations

from enum import Enum

from PyQt6.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QIcon, QKeySequence
from PyQt6.QtWidgets import QMenu, QToolBar, QWidget

from raycrafter.core.focusing import FOCUS_ON_SPOT, FOCUS_ON_WAVEFRONT
from raycrafter.gui.tool_icons import (
    aperture_icon,
    autofocus_icon,
    catalogue_lens_icon,
    detector_icon,
    field_icon,
    fold_mirror_icon,
    move_icon,
    paraxial_lens_icon,
    user_part_icon,
)

PALETTE_WIDTH_PX = 68  # a little wider than the buttons, for room either side
TOOL_ICON_SIZE_PX = 38


class Tool(Enum):
    """The tools of the palette, in the order they are shown."""

    MOVE = "move"
    ADD_PARAXIAL_LENS = "add paraxial lens"
    ADD_CATALOGUE_LENS = "add catalogue lens"
    ADD_USER_PART = "add user part"
    ADD_APERTURE = "add aperture"
    ADD_MIRROR = "add fold mirror"
    ADD_DETECTOR = "add detector"
    ADD_FIELD = "add field"


# Per tool: icon maker, label under the icon, name for the tooltip, and keyboard shortcut. F is not used: it flips
# the lens under the pointer.
TOOL_DETAILS: dict[Tool, tuple] = {
    Tool.MOVE: (move_icon, "Move", "Move", "V"),
    Tool.ADD_PARAXIAL_LENS: (paraxial_lens_icon, "Paraxial", "Add paraxial lens", "P"),
    Tool.ADD_CATALOGUE_LENS: (catalogue_lens_icon, "Lens", "Add catalogue lens", "L"),
    Tool.ADD_USER_PART: (user_part_icon, "My parts", "Add user part", "U"),
    Tool.ADD_APERTURE: (aperture_icon, "Aperture", "Add aperture", "A"),
    Tool.ADD_MIRROR: (fold_mirror_icon, "Mirror", "Add fold mirror", "M"),
    Tool.ADD_DETECTOR: (detector_icon, "Detector", "Add detector to the image plane", "D"),
    Tool.ADD_FIELD: (field_icon, "Fields", "Add field", "R"),
}

FOCUS_CRITERION_NAMES = {
    FOCUS_ON_SPOT: "Smallest spot (RMS radius)",
    FOCUS_ON_WAVEFRONT: "Smallest wavefront error (RMS)",
}

# Where the per-lens actions are, since they are not buttons.
MOVE_HINT = (
    "\nDrag a lens to move it; drag it past its neighbour to swap them."
    "\nRight-click a lens to flip it (F), delete it (Del), make a Plossl pair or an assembly."
    "\nClick a gap to type it; right-click it to lock it."
)


class ToolPalette(QToolBar):
    """The tool buttons (one checked at a time) and the Autofocus button.

    Parameters
    ----------
    parent : QWidget, optional
        The main window; the tools' keyboard shortcuts work anywhere in it.

    Signals
    -------
    tool_chosen(Tool)
        The user chose a tool, by clicking it or with its shortcut. Not emitted by
        ``set_tool``.
    autofocus_requested
        The Autofocus button was pressed.
    focus_criterion_chosen(str)
        What best focus means was chosen (one of ``focusing.FOCUS_CRITERIA``).
    """

    tool_chosen = pyqtSignal(object)
    autofocus_requested = pyqtSignal()
    focus_criterion_chosen = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Tools", parent)
        self.setObjectName("toolPalette")  # styled in raycrafter.gui.style
        self.setMovable(False)
        self.setOrientation(Qt.Orientation.Vertical)
        self.setFixedWidth(PALETTE_WIDTH_PX)
        self.setIconSize(QSize(TOOL_ICON_SIZE_PX, TOOL_ICON_SIZE_PX))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.toggleViewAction().setVisible(False)  # no right-click menu offering to hide it

        self.tool_group = QActionGroup(self)  # exclusive: checking one unchecks the others
        self.tool_actions: dict[Tool, QAction] = {}
        for tool, (make_icon, label, name, shortcut) in TOOL_DETAILS.items():
            tooltip = f"{name} ({shortcut})"
            if tool == Tool.MOVE:
                tooltip += MOVE_HINT
            action = self._add_button(make_icon(), label, tooltip)
            action.setCheckable(True)
            action.setShortcut(QKeySequence(shortcut))
            # Shortcuts work wherever the focus is in the window, except in a text box, which
            # takes the letter keys first.
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            action.triggered.connect(lambda _checked=False, tool=tool: self.tool_chosen.emit(tool))
            self.tool_group.addAction(action)
            self.tool_actions[tool] = action
        self.tool_actions[Tool.MOVE].setChecked(True)

        self.addSeparator()
        self.autofocus_action = self._add_button(
            autofocus_icon(),
            "Focus",
            "Autofocus: move the image plane to best focus.\nRight-click to choose what is best.",
        )
        self.autofocus_action.triggered.connect(self.autofocus_requested.emit)
        self._add_focus_criteria()

    def _add_focus_criteria(self) -> None:
        """Give the Focus button its right-click menu of what best focus means."""
        self.focus_criteria_menu = QMenu(self)
        group = QActionGroup(self)  # exclusive
        self.focus_criterion_actions: dict[str, QAction] = {}
        for criterion, text in FOCUS_CRITERION_NAMES.items():
            action = QAction(text, group)
            action.setCheckable(True)
            action.triggered.connect(
                lambda _checked=False, criterion=criterion: self.focus_criterion_chosen.emit(
                    criterion
                )
            )
            self.focus_criteria_menu.addAction(action)
            self.focus_criterion_actions[criterion] = action
        self.focus_criterion_actions[FOCUS_ON_SPOT].setChecked(True)

        button = self.widgetForAction(self.autofocus_action)
        button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        # Not a lambda that holds the button: Python's garbage collector clears that cycle while
        # Qt still has the connection, and the next right-click crashes.
        button.customContextMenuRequested.connect(self._show_focus_criteria)

    def _show_focus_criteria(self, place: QPoint) -> None:
        """Open the Focus button's menu where it was right-clicked (``place`` is in the button)."""
        button = self.widgetForAction(self.autofocus_action)
        self.focus_criteria_menu.popup(button.mapToGlobal(place))

    def _add_button(self, icon: QIcon, label: str, tooltip: str) -> QAction:
        action = QAction(icon, label, self)
        action.setToolTip(tooltip)
        self.addAction(action)
        return action

    def current_tool(self) -> Tool:
        """The tool whose button is checked."""
        for tool, action in self.tool_actions.items():
            if action.isChecked():
                return tool
        return Tool.MOVE

    def set_tool(self, tool: Tool) -> None:
        """Check a tool's button without emitting ``tool_chosen`` (the caller acts on it)."""
        self.tool_actions[tool].setChecked(True)
