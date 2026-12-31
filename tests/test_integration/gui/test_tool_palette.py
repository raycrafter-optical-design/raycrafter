"""GUI tests: the tool palette's menus, opened from the corner triangle."""

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QShortcut
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QStyle

from raycrafter import palette as colours
from raycrafter.gui.style import style_sheet
from raycrafter.gui.tool_palette import (
    APERTURE_FAMILY,
    PALETTE_WIDTH_PX,
    POLARISATION_FAMILY,
    TOOL_FAMILIES,
    Tool,
    ToolPalette,
)

MENU_NAMES = [
    "lens_family_menu",
    "custom_family_menu",
    "polarisation_family_menu",
    "aperture_family_menu",
    "focus_criteria_menu",
]


@pytest.fixture
def palette(application):
    palette = ToolPalette()
    palette.setStyleSheet(style_sheet())  # the buttons' size comes from it
    palette.resize(PALETTE_WIDTH_PX, 700)
    palette.show()
    application.processEvents()
    yield palette
    palette.close()


def _click(palette, action, in_corner):
    button = palette.widgetForAction(action)
    place = QPoint(button.width() - 3, button.height() - 3) if in_corner else button.rect().center()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=place)


@pytest.mark.parametrize("menu_name", MENU_NAMES[:3])
def test_the_corner_triangle_opens_the_menu_and_nothing_else(palette, menu_name):
    action = {
        "lens_family_menu": palette.tool_actions[Tool.ADD_CATALOGUE_LENS],
        "custom_family_menu": palette.tool_actions[Tool.ADD_CUSTOM_LENS],
        "polarisation_family_menu": palette.tool_actions[Tool.ADD_QUARTER_WAVE_PLATE],
        "aperture_family_menu": palette.tool_actions[Tool.ADD_APERTURE],
    }[menu_name]
    used = []
    action.triggered.connect(lambda: used.append(True))
    _click(palette, action, in_corner=True)
    menu = getattr(palette, menu_name)
    assert menu.isVisible() and not used
    menu.close()


def test_a_click_elsewhere_on_the_button_chooses_the_tool(palette):
    _click(palette, palette.tool_actions[Tool.ADD_CUSTOM_LENS], in_corner=False)
    assert palette.current_tool() == Tool.ADD_CUSTOM_LENS
    assert not palette.custom_family_menu.isVisible()


def test_every_button_fits_the_narrow_palette(palette):
    for action in palette.tool_actions.values():
        button = palette.widgetForAction(action)
        if button.isVisible():
            assert button.geometry().right() < PALETTE_WIDTH_PX


@pytest.mark.parametrize("menu_name", MENU_NAMES)
def test_each_menu_entry_has_a_full_size_tool_icon(palette, menu_name):
    menu = getattr(palette, menu_name)
    menu.ensurePolished()
    size = menu.style().pixelMetric(QStyle.PixelMetric.PM_SmallIconSize, None, menu)
    assert size == palette.iconSize().width() == 38
    for action in menu.actions():
        assert not action.icon().isNull()
        assert menu.actionGeometry(action).height() >= size


@pytest.mark.parametrize("menu_name", MENU_NAMES)
def test_menu_icons_show_where_qt_hides_menu_icons(application, menu_name):
    """macOS hides menu icons by default; headless tests do not, which hid this bug."""
    hide_icons = Qt.ApplicationAttribute.AA_DontShowIconsInMenus
    was_hidden = application.testAttribute(hide_icons)
    application.setAttribute(hide_icons, True)  # as on macOS
    try:
        palette = ToolPalette()
        for action in getattr(palette, menu_name).actions():
            assert action.isIconVisibleInMenu()
    finally:
        application.setAttribute(hide_icons, was_hidden)


def test_the_aperture_button_holds_the_obstruction(palette):
    menu = palette.aperture_family_menu
    assert [action.text() for action in menu.actions()] == [
        "Add aperture (A)",
        "Add obstruction (B)",
    ]
    assert palette.widgetForAction(palette.tool_actions[Tool.ADD_APERTURE]).isVisible()
    assert not palette.widgetForAction(palette.tool_actions[Tool.ADD_OBSTRUCTION]).isVisible()

    menu.actions()[1].trigger()
    palette.set_tool(Tool.ADD_OBSTRUCTION)  # as ToolActions does on tool_chosen
    shown = [tool for tool in APERTURE_FAMILY if palette.tool_actions[tool].isVisible()]
    assert shown == [Tool.ADD_OBSTRUCTION]
    assert palette.current_tool() == Tool.ADD_OBSTRUCTION
    assert palette.tool_actions[Tool.ADD_CATALOGUE_LENS].isVisible()  # other family unchanged

    obstruction_button = palette.widgetForAction(palette.tool_actions[Tool.ADD_OBSTRUCTION])
    QTest.mouseClick(
        obstruction_button,
        Qt.MouseButton.LeftButton,
        pos=QPoint(obstruction_button.width() - 3, obstruction_button.height() - 3),
    )
    assert menu.isVisible()  # the triangle opens the same menu from either tool
    menu.close()


def test_window_and_immersion_have_their_own_buttons_in_front_of_the_aperture(palette):
    """#368: the lens, window and immersion tools are buttons of their own, each shown, and
    the custom parts' button comes before them. #587: so is the objective, directly under the
    paraxial lens, the other ideal lens."""
    visible = [
        tool
        for tool, action in palette.tool_actions.items()
        if palette.widgetForAction(action) is not None and action.isVisible()
    ]
    window = visible.index(Tool.ADD_WINDOW)
    assert visible[window + 1] == Tool.ADD_QUARTER_WAVE_PLATE
    paraxial = visible.index(Tool.ADD_PARAXIAL_LENS)
    assert visible[paraxial + 1] == Tool.ADD_OBJECTIVE
    order = [
        Tool.ADD_CATALOGUE_LENS,
        Tool.ADD_CUSTOM_LENS,
        Tool.ADD_WINDOW,
        Tool.ADD_QUARTER_WAVE_PLATE,  # directly below the window (#592)
        Tool.ADD_MEDIUM,
        Tool.ADD_APERTURE,
    ]
    assert [tool for tool in visible if tool in order] == order


@pytest.mark.parametrize("family", TOOL_FAMILIES)
def test_a_shared_button_stays_in_its_place_whichever_tool_it_shows(palette, family):
    def place():
        actions = palette.tool_actions
        visible = [tool for tool, action in actions.items() if action.isVisible()]
        return [index for index, tool in enumerate(visible) if tool in family]

    places = []
    for tool in family:
        palette.show_in_button(tool)
        places.append(place())
    assert len(places[0]) == 1 and places == places[:1] * len(family)


def test_the_keys_choose_the_tools_whether_on_a_button_or_in_a_menu(palette):
    """#368: I, O (#587) and W are the buttons' own shortcuts; U and A, of buttons with a menu of
    tools, are shortcuts of their own, as a hidden action takes none. Custom mirror has no key, nor
    have the wave plates and the polariser (#592)."""
    assert palette.tool_actions[Tool.ADD_MEDIUM].shortcut().toString() == "I"
    assert palette.tool_actions[Tool.ADD_OBJECTIVE].shortcut().toString() == "O"
    chosen = []
    palette.tool_chosen.connect(chosen.append)
    family_keys = {
        shortcut.key().toString(): shortcut for shortcut in palette.findChildren(QShortcut)
    }
    family_keys["U"].activated.emit()
    assert chosen[-1] == Tool.ADD_CUSTOM_LENS
    palette.show_in_button(Tool.ADD_OBSTRUCTION)
    family_keys["A"].activated.emit()  # its action is hidden
    assert chosen[-1] == Tool.ADD_APERTURE
    assert palette.tool_actions[Tool.ADD_WINDOW].shortcut().toString() == "W"
    assert "O" not in family_keys  # one way to it, not two that would cancel each other
    for tool in (Tool.ADD_CUSTOM_MIRROR, *POLARISATION_FAMILY):
        assert palette.tool_actions[tool].shortcut().isEmpty()
    assert "" not in family_keys


def _colour_at(palette, x, y):
    return palette.grab().toImage().pixelColor(x, y).name()


def test_the_chosen_tool_has_a_marker_at_the_edge_and_a_tile_clear_of_the_sides(palette):
    for tool in (Tool.MOVE, Tool.ADD_CATALOGUE_LENS):
        palette.set_tool(tool)
        middle = palette.widgetForAction(palette.tool_actions[tool]).geometry().center().y()
        assert _colour_at(palette, 1, middle) == QColor(colours.TOOL_MARKER).name()
        assert _colour_at(palette, 20, middle - 15) == QColor(colours.HOVER).name()
        # The tile stops short of the palette's right-hand border.
        assert _colour_at(palette, PALETTE_WIDTH_PX - 3, middle) == QColor(colours.BAR).name()
    other = palette.widgetForAction(palette.tool_actions[Tool.MOVE]).geometry().center().y()
    assert _colour_at(palette, 1, other) == QColor(colours.BAR).name()  # one marker only
