"""The tool palette: the narrow strip of tool icons (no words) down the left of the main window.

One tool is active at a time, as in a graphics editor. Move is the default. In the footer,
Autofocus is an action, not a tool: it runs once and leaves the active tool as it was. Its
menu chooses what best focus means; the icon shows that choice (S or W).

A corner triangle marks a button with a menu: clicking the triangle (or right-clicking the
button) opens it beside the palette.

Some buttons hold a family of tools (``TOOL_FAMILIES``) and show one of them at a time. The Lens
button holds a catalogue lens and a bought beam expander (``LENS_FAMILY``, #628); the Custom
button a custom lens (designed, or saved by the user), a custom mirror, a custom ETL (tunable lens)
and a saved assembly (``CUSTOM_FAMILY``, #368); the Aperture button an aperture and an
obstruction (``APERTURE_FAMILY``), and the button under Window a half-wave plate, a
quarter-wave plate, a linear polariser and a beam splitter cube (``POLARISATION_FAMILY``, #592).
The button's menu chooses which tool it shows and starts it; each tool keeps its own shortcut and
icon.

What each tool does is up to the main window (see ``raycrafter.gui.tool_actions``); this
module only shows the tools and reports the user's choice.
"""

from __future__ import annotations

import math
from enum import Enum

from PyQt6.QtCore import QEvent, QObject, QPoint, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QShortcut,
)
from PyQt6.QtWidgets import QMenu, QToolBar, QToolButton, QWidget

from raycrafter import palette
from raycrafter.core.focusing import FOCUS_ON_SPOT, FOCUS_ON_WAVEFRONT
from raycrafter.core.state_elements import PolarisationPlateKind
from raycrafter.gui.style import TOOL_ICON_SIZE_PX
from raycrafter.gui.tool_icons import (
    aperture_icon,
    autofocus_icon,
    beam_expander_icon,
    beam_splitter_cube_icon,
    catalogue_lens_icon,
    custom_mirror_icon,
    detector_icon,
    field_icon,
    fold_mirror_icon,
    half_wave_plate_icon,
    immersion_icon,
    move_icon,
    objective_icon,
    obstruction_icon,
    optomech_icon,
    paraxial_lens_icon,
    polariser_icon,
    quarter_wave_plate_icon,
    saved_assembly_icon,
    scanner_icon,
    tunable_lens_icon,
    user_part_icon,
    window_icon,
)

PALETTE_WIDTH_PX = TOOL_ICON_SIZE_PX + 2  # the icons and 1 px on each side, as in graphics editors
LEAST_ICON_SIZE_PX = 26  # in a low window (``ToolPalette.fit_icons``)
# What Qt adds to a smaller icon for its button; one of the full size has none (the style sheet).
BUTTON_RIM_PX = 3
MENU_CORNER_PX = 14  # a click this close to a button's bottom right opens its menu

# The palette's shape: a strip with rounded right-hand corners (the left ones are square, at the
# window's edge). Its place in the window is set by raycrafter.gui.palette_frame.
CORNER_RADIUS_PX = 10
# The chosen tool: a tile a little inside its button, so that it stays clear of the palette's
# edges, and a short bright blue marker at the window's edge beside it. The tool under the pointer
# gets a fainter tile and no marker.
TILE_INSET_PX = 3
TILE_RADIUS_PX = 7
HOVER_TILE_OPACITY = 0.55
MARKER_WIDTH_PX = 4  # as much of the marker as shows: it is a pill half beyond the edge
MARKER_INSET_PX = 6  # from the button's top and bottom


class Tool(Enum):
    """The tools of the palette, in the order they are shown."""

    MOVE = "move"
    ADD_PARAXIAL_LENS = "add paraxial lens"
    ADD_OBJECTIVE = "add objective"
    ADD_CATALOGUE_LENS = "add catalogue lens"
    ADD_BEAM_EXPANDER = "add beam expander"
    ADD_CUSTOM_LENS = "add custom lens"
    ADD_CUSTOM_MIRROR = "add custom mirror"
    ADD_CUSTOM_ETL = "add custom ETL"
    ADD_ASSEMBLY = "add saved assembly"
    ADD_WINDOW = "add window"
    ADD_HALF_WAVE_PLATE = "add half-wave plate"
    ADD_QUARTER_WAVE_PLATE = "add quarter-wave plate"
    ADD_POLARISER = "add linear polariser"
    ADD_BEAM_SPLITTER_CUBE = "add beam splitter cube"
    ADD_MEDIUM = "immersion medium"
    ADD_APERTURE = "add aperture"
    ADD_OBSTRUCTION = "add obstruction"
    ADD_MIRROR = "add fold mirror"
    ADD_SCANNER = "add scanner"
    ADD_CAGE_CUBE = "add cage cube"
    ADD_DETECTOR = "add detector"
    ADD_FIELD = "add field"


# Per tool: icon maker, label under the icon, name for the tooltip, and keyboard shortcut. F is not used: it flips
# the lens under the pointer.
TOOL_DETAILS: dict[Tool, tuple] = {
    Tool.MOVE: (move_icon, "Move", "Move", "V"),
    Tool.ADD_PARAXIAL_LENS: (paraxial_lens_icon, "Paraxial", "Add paraxial lens", "P"),
    Tool.ADD_OBJECTIVE: (objective_icon, "Objective", "Add datasheet objective", "O"),
    Tool.ADD_CATALOGUE_LENS: (
        lambda: catalogue_lens_icon(with_menu_mark=True),
        "Lens",
        "Add catalogue lens",
        "L",
    ),
    Tool.ADD_BEAM_EXPANDER: (
        lambda: beam_expander_icon(with_menu_mark=True),
        "Expander",
        "Add beam expander",
        "",
    ),
    Tool.ADD_CUSTOM_LENS: (
        lambda: user_part_icon(with_menu_mark=True),
        "Custom",
        "Add custom lens",
        "U",
    ),
    Tool.ADD_CUSTOM_MIRROR: (
        lambda: custom_mirror_icon(with_menu_mark=True),
        "Custom",
        "Add custom mirror",
        "",  # no key of its own (Rob, 2026-12-20)
    ),
    Tool.ADD_CUSTOM_ETL: (
        lambda: tunable_lens_icon(with_menu_mark=True),
        "ETL",
        "Add custom ETL",
        "",
    ),
    Tool.ADD_ASSEMBLY: (
        lambda: saved_assembly_icon(with_menu_mark=True),
        "Custom",
        "Add saved assembly",
        "",
    ),
    Tool.ADD_WINDOW: (window_icon, "Window", "Add window", "W"),
    Tool.ADD_HALF_WAVE_PLATE: (
        lambda: half_wave_plate_icon(with_menu_mark=True),
        "Half-wave",
        "Add half-wave plate",
        "",
    ),
    Tool.ADD_QUARTER_WAVE_PLATE: (
        lambda: quarter_wave_plate_icon(with_menu_mark=True),
        "Quarter-wave",
        "Add quarter-wave plate",
        "",
    ),
    Tool.ADD_POLARISER: (
        lambda: polariser_icon(with_menu_mark=True),
        "Polariser",
        "Add linear polariser",
        "",
    ),
    Tool.ADD_BEAM_SPLITTER_CUBE: (
        lambda: beam_splitter_cube_icon(with_menu_mark=True),
        "Splitter",
        "Add beam splitter cube",
        "",
    ),
    Tool.ADD_MEDIUM: (immersion_icon, "Immersion", "Immersion medium", "I"),
    Tool.ADD_APERTURE: (
        lambda: aperture_icon(with_menu_mark=True),
        "Aperture",
        "Add aperture",
        "A",
    ),
    Tool.ADD_OBSTRUCTION: (
        lambda: obstruction_icon(with_menu_mark=True),
        "Obstruct",
        "Add obstruction",
        "B",
    ),
    Tool.ADD_MIRROR: (
        fold_mirror_icon,
        "Mirror",
        "Add mirror",
        "M",
    ),
    Tool.ADD_SCANNER: (scanner_icon, "Scanner", "Add scanner", "S"),
    Tool.ADD_CAGE_CUBE: (optomech_icon, "Cube", "Add cage cube", "C"),
    Tool.ADD_DETECTOR: (detector_icon, "Detector", "Add detector to the image plane", "D"),
    Tool.ADD_FIELD: (field_icon, "Fields", "Add field", "R"),
}

# Tools that share one button, which shows one of them at a time (they follow one another in
# TOOL_DETAILS, so that the button stays in its place); the first is shown at start,
# unless SHOWN_AT_START names another.
CUSTOM_FAMILY = (
    Tool.ADD_CUSTOM_LENS,
    Tool.ADD_CUSTOM_MIRROR,
    Tool.ADD_CUSTOM_ETL,
    Tool.ADD_ASSEMBLY,
)
# Parts bought off the shelf, on the Lens button.
LENS_FAMILY = (Tool.ADD_CATALOGUE_LENS, Tool.ADD_BEAM_EXPANDER)
APERTURE_FAMILY = (Tool.ADD_APERTURE, Tool.ADD_OBSTRUCTION)
# Wave plates and polarisers (#592): each tool and the kind of plate it adds, in the order of the
# context bar's drop-down.
POLARISATION_KINDS = {
    Tool.ADD_HALF_WAVE_PLATE: PolarisationPlateKind.HALF_WAVE,
    Tool.ADD_QUARTER_WAVE_PLATE: PolarisationPlateKind.QUARTER_WAVE,
    Tool.ADD_POLARISER: PolarisationPlateKind.POLARISER,
}
PLATE_TOOLS = tuple(POLARISATION_KINDS)
# With the cubes, polarising or not, on the same button (Rob, 2026-12-29): they are used together.
POLARISATION_FAMILY = (*PLATE_TOOLS, Tool.ADD_BEAM_SPLITTER_CUBE)
TOOL_FAMILIES = (LENS_FAMILY, CUSTOM_FAMILY, POLARISATION_FAMILY, APERTURE_FAMILY)
SHOWN_AT_START = {POLARISATION_FAMILY: Tool.ADD_QUARTER_WAVE_PLATE}
# The family menus' icons: the tools' own, without the corner triangle.
FAMILY_MENU_ICONS = {
    Tool.ADD_CATALOGUE_LENS: catalogue_lens_icon,
    Tool.ADD_BEAM_EXPANDER: beam_expander_icon,
    Tool.ADD_CUSTOM_LENS: user_part_icon,
    Tool.ADD_CUSTOM_MIRROR: custom_mirror_icon,
    Tool.ADD_CUSTOM_ETL: tunable_lens_icon,
    Tool.ADD_ASSEMBLY: saved_assembly_icon,
    Tool.ADD_HALF_WAVE_PLATE: half_wave_plate_icon,
    Tool.ADD_QUARTER_WAVE_PLATE: quarter_wave_plate_icon,
    Tool.ADD_POLARISER: polariser_icon,
    Tool.ADD_APERTURE: aperture_icon,
    Tool.ADD_OBSTRUCTION: obstruction_icon,
    Tool.ADD_BEAM_SPLITTER_CUBE: beam_splitter_cube_icon,
}

# Each tool that belongs to a family, and its family.
FAMILY_OF = {tool: family for family in TOOL_FAMILIES for tool in family}


FOCUS_CRITERION_NAMES = {
    FOCUS_ON_SPOT: "Smallest spot (RMS radius)",
    FOCUS_ON_WAVEFRONT: "Smallest wavefront error (RMS)",
}


def with_shortcut(name: str, shortcut: str) -> str:
    """A tool's name with its key in brackets, for a tooltip or menu ("Add window (W)"), or
    the name alone for a tool without one."""
    return f"{name} ({shortcut})" if shortcut else name


def palette_outline(width_px: float, height_px: float) -> QPainterPath:
    """The outline of the palette's body, in its own coordinates: rounded at the right-hand
    corners only. The left corners lie beyond the left edge, where they are cut off.

    It runs along the middle of the 1 px border, so that the border is drawn crisply.
    """
    outline = QPainterPath()
    outline.addRoundedRect(
        QRectF(-2 * CORNER_RADIUS_PX, 0.5, width_px - 0.5 + 2 * CORNER_RADIUS_PX, height_px - 1),
        CORNER_RADIUS_PX,
        CORNER_RADIUS_PX,
    )
    return outline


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
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.toggleViewAction().setVisible(False)  # no right-click menu offering to hide it

        self.tool_group = QActionGroup(self)  # exclusive: checking one unchecks the others
        self.tool_actions: dict[Tool, QAction] = {}
        for tool, (make_icon, label, name, shortcut) in TOOL_DETAILS.items():
            tooltip = with_shortcut(name, shortcut)
            if tool == Tool.ADD_FIELD:
                # R opens the active source. Its visible controls live at the right edge.
                action = QAction(label, self)
                if parent is not None:
                    parent.addAction(action)
                else:
                    self.addAction(action)
            else:
                action = self._add_button(make_icon(), label, tooltip)
            action.setCheckable(True)
            # Shortcuts work wherever the focus is in the window, except in a text box, which
            # takes the letter keys first. A hidden button's action takes no shortcut, so the
            # tools of a family have shortcuts of their own.
            if not shortcut:
                pass  # a tool without a key of its own
            elif tool in FAMILY_OF:
                QShortcut(
                    QKeySequence(shortcut),
                    self,
                    activated=lambda tool=tool: self.tool_actions[tool].trigger(),
                    context=Qt.ShortcutContext.WindowShortcut,
                )
            else:
                action.setShortcut(QKeySequence(shortcut))
                action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            action.triggered.connect(lambda _checked=False, tool=tool: self.tool_chosen.emit(tool))
            self.tool_group.addAction(action)
            self.tool_actions[tool] = action
        self.tool_actions[Tool.MOVE].setChecked(True)
        # The palette paints the chosen tool's and the hovered tool's tiles (paintEvent), so it
        # repaints when either changes.
        for action in self.tool_actions.values():
            action.toggled.connect(lambda _checked: self.update())
            button = self.widgetForAction(action)
            if button is not None:  # not Fields, which has no button here
                button.installEventFilter(self)
        self.family_menus: dict[tuple[Tool, ...], QMenu] = {}
        self.family_shown: dict[tuple[Tool, ...], Tool] = {}
        for family in TOOL_FAMILIES:
            self._add_family_menu(family)
            self.show_in_button(SHOWN_AT_START.get(family, family[0]))
        self.lens_family_menu = self.family_menus[LENS_FAMILY]
        self.custom_family_menu = self.family_menus[CUSTOM_FAMILY]
        self.polarisation_family_menu = self.family_menus[POLARISATION_FAMILY]
        self.aperture_family_menu = self.family_menus[APERTURE_FAMILY]

        self.autofocus_action = QAction(autofocus_icon(with_menu_mark=False), "Spot", self)
        self.autofocus_action.setToolTip("Focus at smallest RMS spot")
        self.autofocus_action.triggered.connect(self.autofocus_requested.emit)
        self._add_focus_criteria()

    def _tool_menu(self) -> QMenu:
        """Use full-size illustrations and a small gap before each label.

        On macOS Qt hides every menu's icons by default (``AA_DontShowIconsInMenus``), so each
        entry of these menus is told to show its icon (``setIconVisibleInMenu``).
        """
        menu = QMenu(self)
        menu.setObjectName("toolMenu")
        return menu

    def _add_family_menu(self, family: tuple[Tool, ...]) -> None:
        """Give each tool of a family the menu that chooses among them (corner or right-click)."""
        menu = self._tool_menu()
        self.family_menus[family] = menu
        for tool in family:
            _make_icon, _label, name, shortcut = TOOL_DETAILS[tool]
            entry = menu.addAction(FAMILY_MENU_ICONS[tool](), with_shortcut(name, shortcut))
            entry.setIconVisibleInMenu(True)  # see _tool_menu
            entry.triggered.connect(
                lambda _checked=False, tool=tool: self.tool_actions[tool].trigger()
            )
            others = [TOOL_DETAILS[each][2].removeprefix("Add ") for each in family if each != tool]
            self.tool_actions[tool].setToolTip(
                f"{with_shortcut(name, shortcut)}\nCorner: {', '.join(others)}"
            )
            button = self.widgetForAction(self.tool_actions[tool])
            button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            # Not a lambda that holds the button (see _add_focus_criteria).
            button.customContextMenuRequested.connect(self._show_family_menu)
            # The corner triangle is handled in eventFilter, installed in __init__.

    def _show_family_menu(self, place: QPoint) -> None:
        """Open a family button's menu where it was right-clicked (``place`` is in the button)."""
        button = self.sender()
        self._menu_of(button).popup(button.mapToGlobal(place))

    def _menu_of(self, button: QWidget) -> QMenu:
        """The menu a button's corner triangle opens."""
        action = button.defaultAction()
        tool = next(
            tool for tool, tool_action in self.tool_actions.items() if tool_action is action
        )
        return self.family_menus[FAMILY_OF[tool]]

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802  (Qt's name)
        """Open a button's menu on a left click on its corner triangle, in place of the
        button's own action; repaint the tiles as the pointer enters or leaves a button."""
        if event.type() in (QEvent.Type.Enter, QEvent.Type.Leave):
            self.update()
            return False
        clicks = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick)
        if (
            event.type() in clicks
            and event.button() == Qt.MouseButton.LeftButton
            and any(self.widgetForAction(self.tool_actions[tool]) is watched for tool in FAMILY_OF)
        ):
            place = event.position().toPoint()
            in_corner = (
                place.x() >= watched.width() - MENU_CORNER_PX
                and place.y() >= watched.height() - MENU_CORNER_PX
            )
            if in_corner:
                self._open_menu_beside(watched)
                return True  # the click does not also choose the tool or run autofocus
        return super().eventFilter(watched, event)

    def _open_menu_beside(self, button: QWidget) -> None:
        """Open a button's menu just right of the palette, level with the button."""
        self._menu_of(button).popup(button.mapToGlobal(QPoint(button.width() + 4, 0)))

    def show_in_button(self, tool: Tool) -> None:
        """Make the button of ``tool``'s family (``TOOL_FAMILIES``) show that tool."""
        family = FAMILY_OF[tool]
        self.family_shown[family] = tool
        for member in family:
            self.tool_actions[member].setVisible(member == tool)

    def _add_focus_criteria(self) -> None:
        """Give the Focus button its right-click menu of what best focus means."""
        self.focus_criteria_menu = self._tool_menu()
        group = QActionGroup(self)  # exclusive
        self.focus_criterion_actions: dict[str, QAction] = {}
        for criterion, text in FOCUS_CRITERION_NAMES.items():
            action = QAction(autofocus_icon(with_menu_mark=False), text, group)
            action.setCheckable(True)
            action.setIconVisibleInMenu(True)  # see _tool_menu
            action.triggered.connect(
                lambda _checked=False, criterion=criterion: self.focus_criterion_chosen.emit(
                    criterion
                )
            )
            self.focus_criteria_menu.addAction(action)
            self.focus_criterion_actions[criterion] = action
        self.focus_criterion_actions[FOCUS_ON_SPOT].setChecked(True)
        self.focus_criterion_chosen.connect(self._show_focus_criterion_on_icon)

    def footer_focus(self, parent: QWidget) -> QToolButton:
        """Make the footer split button. The main area repeats the chosen focus."""
        button = QToolButton(parent)
        button.setObjectName("focusButton")
        button.setDefaultAction(self.autofocus_action)
        button.setMenu(self.focus_criteria_menu)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        button.setIconSize(QSize(22, 22))
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setAccessibleName("Focus")
        button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        button.customContextMenuRequested.connect(self._show_focus_criteria)
        return button

    def _show_focus_criterion_on_icon(self, criterion: str) -> None:
        """Keep the short label and tooltip in sync with the menu."""
        self.autofocus_action.setText("Spot" if criterion == FOCUS_ON_SPOT else "Wavefront")
        self.autofocus_action.setToolTip(FOCUS_CRITERION_NAMES[criterion])

    def _show_focus_criteria(self, place: QPoint) -> None:
        """Right-click is still a shortcut to the focus choices."""
        self.focus_criteria_menu.popup(self.sender().mapToGlobal(place))

    def _add_button(self, icon: QIcon, label: str, tooltip: str) -> QAction:
        action = QAction(icon, label, self)
        action.setToolTip(tooltip)
        self.addAction(action)
        return action

    def shortest_px(self) -> int:
        """The least height that shows every button, with its icon ``LEAST_ICON_SIZE_PX`` high."""
        spared_px = TOOL_ICON_SIZE_PX - LEAST_ICON_SIZE_PX - BUTTON_RIM_PX
        return self._full_height_px() - self._button_count() * spared_px

    def fit_icons(self, height_px: int) -> None:
        """Make the icons as large as ``height_px`` has room for, up to TOOL_ICON_SIZE_PX, so that
        a low window (a small laptop at 150 %) still shows every tool."""
        size_px = TOOL_ICON_SIZE_PX
        missing_px = self._full_height_px() - height_px
        if missing_px > 0:
            size_px -= math.ceil(missing_px / self._button_count()) + BUTTON_RIM_PX
        size_px = max(size_px, LEAST_ICON_SIZE_PX)
        if self.iconSize().height() != size_px:
            self.setIconSize(QSize(size_px, size_px))

    def _button_count(self) -> int:
        """How many buttons show (one for each family of tools)."""
        return sum(
            each.isVisible() and isinstance(self.widgetForAction(each), QToolButton)
            for each in self.actions()
        )

    def _full_height_px(self) -> int:
        """The height of the palette with its icons at their full size."""
        self.ensurePolished()  # the margins come from the style sheet
        smaller_px = max(TOOL_ICON_SIZE_PX - self.iconSize().height() - BUTTON_RIM_PX, 0)
        return self.sizeHint().height() + self._button_count() * smaller_px

    def current_tool(self) -> Tool:
        """The tool whose button is checked."""
        for tool, action in self.tool_actions.items():
            if action.isChecked():
                return tool
        return Tool.MOVE

    def set_tool(self, tool: Tool) -> None:
        """Check a tool's button without emitting ``tool_chosen`` (the caller acts on it). A
        tool of a family is shown in its family's button."""
        if tool in FAMILY_OF:
            self.show_in_button(tool)
        self.tool_actions[tool].setChecked(True)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802  (Qt's name)
        """Paint the body (rounded, with its border), the hovered tool's tile and the chosen
        tool's tile and marker. The buttons draw their icons on top."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = palette_outline(self.width(), self.height())
        painter.fillPath(outline, QColor(palette.BAR))
        painter.setPen(Qt.PenStyle.NoPen)
        for action in self.tool_actions.values():
            button = self.widgetForAction(action)
            if button is None or not button.isVisible():
                continue
            chosen = action.isChecked()
            if not chosen and not button.underMouse():
                continue
            box = QRectF(button.geometry())
            tile = box.adjusted(TILE_INSET_PX, TILE_INSET_PX, -TILE_INSET_PX, -TILE_INSET_PX)
            painter.setOpacity(1.0 if chosen else HOVER_TILE_OPACITY)
            painter.setBrush(QColor(palette.HOVER))
            painter.drawRoundedRect(tile, TILE_RADIUS_PX, TILE_RADIUS_PX)
            painter.setOpacity(1.0)
            if chosen:
                marker = QRectF(
                    -MARKER_WIDTH_PX,
                    box.top() + MARKER_INSET_PX,
                    2 * MARKER_WIDTH_PX,
                    box.height() - 2 * MARKER_INSET_PX,
                )
                painter.setBrush(QColor(palette.TOOL_MARKER))
                painter.drawRoundedRect(marker, MARKER_WIDTH_PX, MARKER_WIDTH_PX)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(palette.BORDER), 1))
        painter.drawPath(outline)
