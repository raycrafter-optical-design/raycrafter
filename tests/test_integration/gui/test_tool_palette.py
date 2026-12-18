"""GUI tests: the tool palette's menus, opened from the corner triangle."""

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QStyle

from raycrafter.gui.style import style_sheet
from raycrafter.gui.tool_palette import PALETTE_WIDTH_PX, Tool, ToolPalette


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


@pytest.mark.parametrize("menu_name", ["lens_family_menu", "focus_criteria_menu"])
def test_the_corner_triangle_opens_the_menu_and_nothing_else(palette, menu_name):
    action = (
        palette.tool_actions[Tool.ADD_CATALOGUE_LENS]
        if menu_name == "lens_family_menu"
        else palette.autofocus_action
    )
    used = []
    action.triggered.connect(lambda: used.append(True))
    _click(palette, action, in_corner=True)
    menu = getattr(palette, menu_name)
    assert menu.isVisible() and not used
    menu.close()


def test_a_click_elsewhere_on_the_button_chooses_the_tool(palette):
    _click(palette, palette.tool_actions[Tool.ADD_CATALOGUE_LENS], in_corner=False)
    assert palette.current_tool() == Tool.ADD_CATALOGUE_LENS
    assert not palette.lens_family_menu.isVisible()


def test_every_button_fits_the_narrow_palette(palette):
    for action in [*palette.tool_actions.values(), palette.autofocus_action]:
        button = palette.widgetForAction(action)
        if button.isVisible():
            assert button.geometry().right() < PALETTE_WIDTH_PX


@pytest.mark.parametrize("menu_name", ["lens_family_menu", "focus_criteria_menu"])
def test_each_menu_entry_has_a_full_size_tool_icon(palette, menu_name):
    menu = getattr(palette, menu_name)
    menu.ensurePolished()
    size = menu.style().pixelMetric(QStyle.PixelMetric.PM_SmallIconSize, None, menu)
    assert size == palette.iconSize().width() == 38
    for action in menu.actions():
        assert not action.icon().isNull()
        assert menu.actionGeometry(action).height() >= size


@pytest.mark.parametrize("menu_name", ["lens_family_menu", "focus_criteria_menu"])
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
