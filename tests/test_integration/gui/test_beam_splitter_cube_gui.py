"""GUI tests: placing a beam splitter cube, choosing which way the light goes in it, and what the
window then draws (#592)."""

import sys

import numpy as np
import pytest

from raycrafter.core.return_pass import layout
from raycrafter.gui.bench_viewer import element_rows
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.return_pass_actions import SendBackDialog
from raycrafter.gui.tool_palette import POLARISATION_FAMILY, Tool
from tests.return_pass_benches import check_exact
from tests.test_unit.test_beam_splitter_cube import case_that_must_work, two_arms

from .helpers import (
    LINUX_TEXT_ROOM_PX,
    NARROW_SCREEN_PX,
    WIDEST_MINIMUM_PX,
    FakeClick,
    element_menu_action,
    scene_point_on_axis,
)


@pytest.fixture
def two_ways(application) -> MainWindow:
    """0 the cube, 1 a lens, 2 the mirror, 3 the lens again, 4 the cube again, 5 a lens."""
    window = MainWindow(case_that_must_work().model)
    window.show()
    application.processEvents()
    return window


def new_window(application) -> MainWindow:
    window = MainWindow()
    window.show()
    application.processEvents()
    return window


def choose(box, value) -> None:
    """Choose an entry of a drop-down as a user does."""
    box.setCurrentIndex(box.findData(value))
    box.activated.emit(box.currentIndex())


def cube_page(window: MainWindow):
    return window.context_bar.cube_page.parentWidget()


def test_the_menu_shared_with_the_wave_plates_places_a_cube_and_selects_it(application):
    window = new_window(application)
    menu = window.tool_palette.polarisation_family_menu
    assert [entry.text() for entry in menu.actions()] == [
        "Add half-wave plate",
        "Add quarter-wave plate",
        "Add linear polariser",
        "Add beam splitter cube",
    ]
    menu.actions()[-1].trigger()
    assert window.tools.tool == Tool.ADD_BEAM_SPLITTER_CUBE
    actions = window.tool_palette.tool_actions
    shown = [tool for tool in POLARISATION_FAMILY if actions[tool].isVisible()]
    assert shown == [Tool.ADD_BEAM_SPLITTER_CUBE]
    assert window.context_bar.pages.currentWidget() is cube_page(window)

    settings = window.context_bar.cube_settings
    settings.size_box.setValue(20.0)
    choose(settings.material_choice.material_box, "N-SF1")
    point = scene_point_on_axis(window.side_view, 200.0)
    window.side_view.on_scene_clicked(FakeClick(point))
    window.recompute_and_redraw()
    placed = window.model.state.elements[1]
    assert placed.name == "Beam splitter cube N-SF1 20 mm"
    assert (placed.cube.turns, placed.cube.turns_back) == (False, True)
    assert window.tools.tool == Tool.MOVE and window.side_view.selected_index == 1
    assert window.context_bar.pages.currentWidget() is cube_page(window)


@pytest.mark.parametrize("index", [0, 4])
def test_the_bar_edits_the_part_whichever_way_through_it_is_selected(two_ways, index):
    window = two_ways
    window.side_view.set_selected_element(index)
    settings = window.context_bar.cube_settings
    assert settings.going_in_box.currentText() == "straight"
    assert settings.coming_back_box.currentText() == "turned"
    choose(settings.side_box, 270.0)
    window.recompute_and_redraw()
    state = window.model.state
    assert state.elements[4].cube.turn_deg == 270.0
    check_exact(state)
    window.undo()
    assert window.model.state.elements[4].cube.turn_deg == 90.0


def test_a_refused_setting_is_explained_and_the_bar_shows_what_the_cube_has(two_ways):
    window = two_ways
    window.side_view.set_selected_element(0)
    settings = window.context_bar.cube_settings
    settings.size_box.blockSignals(True)
    settings.size_box.setValue(30.0)
    settings.size_box.blockSignals(False)
    settings.settings_changed.emit({"size_mm": 30.0, "side_deg": 45.0})
    assert "one of its four sides" in window.statusBar().currentMessage()
    assert settings.size_box.value() == 25.4
    assert window.model.state.elements[0].thickness == 25.4


def test_dragging_the_cube_takes_its_way_back_and_what_is_behind_along(two_ways):
    window = two_ways
    state = window.model.state
    behind_z = state.elements[5].z
    graphics = window.side_view.element_graphics[0]
    low, high = graphics.region.getRegion()
    graphics.region.blockSignals(True)  # setRegion would also report that the drag ended
    graphics.region.setRegion((low + 5.0, high + 5.0))
    graphics.region.blockSignals(False)
    window.side_view.on_element_dragged(graphics)
    window.recompute_and_redraw()
    assert state.elements[5].z == pytest.approx(behind_z - 5.0)
    check_exact(state)


def test_what_does_not_apply_is_greyed_out(two_ways):
    flip = element_menu_action(two_ways, 0, "Flip\tF")
    assert not flip.isEnabled() and "side" in flip.toolTip()


def test_the_bench_list_says_which_way_the_light_goes(two_ways):
    rows = element_rows(two_ways.model.state, {})
    assert "light in: straight on, light back: turned to +y" in rows[0][2][3]
    assert "0 again, on the way back" in rows[4][2][3]


def test_the_folded_view_shows_the_side_arm(two_ways, application):
    window = two_ways
    window.folded.show_folded()
    window.recompute_and_redraw()
    application.processEvents()
    assert window.folded.is_shown
    window.folded.show_straight()
    assert layout(window.model.state) is not None


def test_the_dialog_draws_light_that_leaves_by_the_side(two_ways):
    from raycrafter.core.return_pass import release

    release(two_ways.model.state)
    dialog = SendBackDialog(None, two_ways.model.state, [2])
    picture = dialog.sketch.grab().toImage()
    assert not picture.isNull()


def test_the_cubes_page_fits_the_smallest_window(application):
    window = new_window(application)
    window.tools.choose_tool(Tool.ADD_BEAM_SPLITTER_CUBE)
    choose(window.context_bar.cube_settings.material_choice.material_box, "custom")
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    # And it is shown there, not put behind the bar's >> button
    window.resize(
        NARROW_SCREEN_PX if sys.platform == "darwin" else NARROW_SCREEN_PX + LINUX_TEXT_ROOM_PX, 800
    )
    application.processEvents()
    assert cube_page(window).isVisible()


def width_a_custom_glass_needs_px(application) -> int:
    """The narrowest bar that keeps the page of a cube of custom glass, whatever the font."""
    window = new_window(application)
    window.resize(1900, 800)  # a window opens no wider than the screen, 800 px on Linux
    application.processEvents()
    window.tools.choose_tool(Tool.ADD_BEAM_SPLITTER_CUBE)
    choose(window.context_bar.cube_settings.material_choice.material_box, "custom")
    application.processEvents()
    assert cube_page(window).isVisible()
    return window.context_bar._width_of_the_rest()


def test_a_custom_glass_chosen_where_it_just_fits_stays_in_the_bar(application):
    width_px = width_a_custom_glass_needs_px(application) + 10
    window = new_window(application)
    window.resize(width_px, 800)
    window.activateWindow()
    window.tools.choose_tool(Tool.ADD_BEAM_SPLITTER_CUBE)
    material_box = window.context_bar.cube_settings.material_choice.material_box
    material_box.setFocus()
    application.processEvents()
    assert cube_page(window).isVisible() and material_box.hasFocus()
    # Its boxes appear one by one, and the page must never be too wide on the way: behind >>
    # even for a moment, the drop-down loses the keyboard (#640)
    choose(material_box, "custom")
    application.processEvents()
    assert cube_page(window).isVisible()
    assert material_box.hasFocus()


def test_a_page_made_narrower_behind_the_button_comes_back(application):
    too_narrow_px = width_a_custom_glass_needs_px(application) - 10
    window = new_window(application)
    window.tools.choose_tool(Tool.ADD_BEAM_SPLITTER_CUBE)
    material_box = window.context_bar.cube_settings.material_choice.material_box
    choose(material_box, "custom")
    application.processEvents()
    if window.minimumSizeHint().width() > too_narrow_px:
        pytest.skip("With this system's text no window is so narrow that the page does not fit")
    window.resize(window.minimumSizeHint().width(), 800)
    application.processEvents()
    assert not cube_page(window).isVisible()
    # A named glass needs less room, though the hidden widgets do not say so (#640)
    choose(material_box, "N-SF1")
    application.processEvents()
    window.resize(too_narrow_px, 800)  # for a custom glass, not for a named one
    application.processEvents()
    assert cube_page(window).isVisible()


def test_the_diagonal_is_drawn_on_the_bench(two_ways):
    outline = next(
        item
        for item in two_ways.side_view.getPlotItem().items
        if getattr(item, "getData", None) is not None
        and item.getData()[0] is not None
        and len(item.getData()[0]) > 2
        and item.getData()[0][0] == pytest.approx(30.0)
    )
    z, y = (np.asarray(values) for values in outline.getData())
    ends = {(round(z_mm, 6), round(y_mm, 6)) for z_mm, y_mm in zip(z[-3:], y[-3:])}
    # Light coming back along -z is turned to +y by a diagonal from the top left to the bottom right
    assert {(30.0, 12.7), (55.4, -12.7)} <= ends


def test_the_side_can_be_chosen_only_if_the_light_is_turned(two_ways):
    window = two_ways
    window.side_view.set_selected_element(0)
    settings = window.context_bar.cube_settings
    assert settings.side_box.isEnabled()
    choose(settings.coming_back_box, False)
    assert not settings.side_box.isEnabled()
    choose(settings.going_in_box, True)
    assert settings.side_box.isEnabled()


def test_lenses_in_one_anothers_way_are_named_in_the_status_bar(application):
    window = MainWindow(two_arms("AC508-100-A", "AC508-075-A", 5.0).model)
    window.show()
    window.recompute_and_redraw()
    readouts = window.status_label
    assert readouts.text().startswith("Elements 1 and 5 overlap")  # first: never cut off
    assert "AC508-075-A (element 5) overlaps AC508-100-A (element 1)" in readouts.toolTip()
