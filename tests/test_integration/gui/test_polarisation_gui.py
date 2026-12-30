"""GUI tests: wave plates, polarisers, a cube that shares the light, how the light starts, and where the
window says what becomes of it (#592)."""

import math
import sys

import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.polarisation import SHARE_NAME
from raycrafter.core.state import CubeKind, PolarisationKind, PolarisationPlateKind
from raycrafter.gui.bench_viewer import element_rows
from raycrafter.gui.light_delivered_dialog import glass_rows
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.material_choice import CUSTOM
from raycrafter.gui.tool_palette import PLATE_TOOLS, POLARISATION_FAMILY, POLARISATION_KINDS, Tool
from raycrafter.report.html_report import build_report_html
from tests.test_unit.test_polarisation import double_pass, folded

from .helpers import (
    LINUX_TEXT_ROOM_PX,
    NARROW_SCREEN_PX,
    WIDEST_MINIMUM_PX,
    FakeClick,
    scene_point_on_axis,
)

PLATE = 1  # of ``double_pass``: 0 cube, 1 plate, 2 lens, 3 mirror, then the way back
BAR_MARGINS_PX = 21  # what the bar on Linux needs beside its page


def shown(model, application) -> MainWindow:
    window = MainWindow(model)
    window.show()
    window.recompute_and_redraw()
    application.processEvents()
    return window


@pytest.fixture
def window(application) -> MainWindow:
    """The issue's case: light turned by a quarter-wave plate and a polarising cube."""
    return shown(double_pass(45.0)._tools.model, application)


def choose(box, value) -> None:
    """Choose an entry of a drop-down as a user does."""
    box.setCurrentIndex(box.findData(value))
    box.activated.emit(box.currentIndex())


def plate_indices(window: MainWindow) -> list[int]:
    elements = window.model.state.elements
    return [row for row, each in enumerate(elements) if getattr(each, "polarisation", None)]


def shown_plate_tools(window: MainWindow) -> list[Tool]:
    actions = window.tool_palette.tool_actions
    return [tool for tool in POLARISATION_FAMILY if actions[tool].isVisible()]


def test_the_plates_buttons_menu_places_a_wave_plate_for_the_fields_wavelength(application):
    window = MainWindow()
    window.show()
    application.processEvents()
    menu = window.tool_palette.polarisation_family_menu
    entries = {entry.text(): entry for entry in menu.actions()}
    assert list(entries) == [
        "Add half-wave plate",
        "Add quarter-wave plate",
        "Add linear polariser",
        "Add beam splitter cube",
    ]
    assert shown_plate_tools(window) == [Tool.ADD_QUARTER_WAVE_PLATE]
    entries["Add half-wave plate"].trigger()
    assert window.tools.tool == Tool.ADD_HALF_WAVE_PLATE
    assert shown_plate_tools(window) == [Tool.ADD_HALF_WAVE_PLATE]
    settings = window.context_bar.polarisation_settings
    assert settings.kind_box.currentData() == PolarisationPlateKind.HALF_WAVE
    assert settings.wavelength_box.value() == window.model.state.selected_field.wavelength_nm
    settings.axis_box.setValue(22.5)
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 200.0)))
    window.recompute_and_redraw()
    (index,) = plate_indices(window)
    placed = window.model.state.elements[index].polarisation
    assert (placed.kind, placed.axis_deg) == (PolarisationPlateKind.HALF_WAVE, 22.5)
    assert window.tools.tool == Tool.MOVE and window.side_view.selected_index == index
    assert window.context_bar.pages.currentWidget() is settings.parentWidget()
    assert shown_plate_tools(window) == [Tool.ADD_HALF_WAVE_PLATE]  # what the button adds next
    window.undo()
    assert plate_indices(window) == []


@pytest.mark.parametrize("tool", PLATE_TOOLS)
def test_each_plate_tool_places_its_own_kind_on_an_empty_bench(application, tool):
    model = OpticalModel()
    while model.state.elements:
        model.delete_element(0)
    window = MainWindow(model)
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[tool].trigger()
    (ghost,) = window.side_view.placement.elements
    assert ghost.polarisation.kind == POLARISATION_KINDS[tool]
    window.tools.escape()
    assert window.side_view.placement is None and window.tools.tool == Tool.MOVE
    window.tool_palette.tool_actions[tool].trigger()
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 50.0)))
    (plate,) = window.model.state.elements
    assert plate.polarisation.kind == POLARISATION_KINDS[tool]


def test_another_kind_chosen_in_the_bar_while_placing_is_the_tool_on_the_button(application):
    """The button shows what a click on the bench adds; a plate already there is only changed."""
    window = MainWindow()
    window.show()
    application.processEvents()
    window.tools.choose_tool(Tool.ADD_QUARTER_WAVE_PLATE)
    choose(window.context_bar.polarisation_settings.kind_box, PolarisationPlateKind.POLARISER)
    assert window.tools.tool == Tool.ADD_POLARISER
    assert shown_plate_tools(window) == [Tool.ADD_POLARISER]
    (ghost,) = window.side_view.placement.elements
    assert ghost.polarisation.kind == PolarisationPlateKind.POLARISER
    assert "polariser" in window.statusBar().currentMessage()
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 200.0)))
    window.recompute_and_redraw()
    choose(window.context_bar.polarisation_settings.kind_box, PolarisationPlateKind.HALF_WAVE)
    (index,) = plate_indices(window)
    kind = window.model.state.elements[index].polarisation.kind
    assert kind == PolarisationPlateKind.HALF_WAVE
    assert window.tools.tool == Tool.MOVE
    assert shown_plate_tools(window) == [Tool.ADD_POLARISER]


@pytest.mark.parametrize("which", [0, 1])
def test_turning_the_plate_moves_the_light_whichever_pass_is_selected(window, which):
    window.side_view.set_selected_element(plate_indices(window)[which])
    axis_box = window.context_bar.polarisation_settings.axis_box
    for axis_deg in (30.0, 15.0):
        axis_box.setValue(axis_deg)
        window.recompute_and_redraw()
        window.glass_readout.refresh()
        percent = 100.0 * math.sin(math.radians(2.0 * axis_deg)) ** 2
        assert f"Polarisation {percent:.0f}" in window.glass_readout.text()
    axes = [window.model.state.elements[row].polarisation.axis_deg for row in plate_indices(window)]
    assert axes == [15.0, 15.0]
    window.undo()  # a run of steps is one
    axes = [window.model.state.elements[row].polarisation.axis_deg for row in plate_indices(window)]
    assert axes == [45.0, 45.0]


def test_the_share_follows_every_step_of_a_plate_being_turned(window, application):
    """An arrow held down restarts the slow path's wait at every step, so the footer's share stood
    still until the plate did (#592, review of the whole)."""
    window.side_view.set_selected_element(PLATE)
    window.recompute_and_redraw()
    window.update_slow_plots()
    glass, _, rest = window.glass_readout.text().partition("   Polarisation ")
    assert rest.startswith("100.0% left")
    axis_box = window.context_bar.polarisation_settings.axis_box
    for left in ("97.0%", "88.3%", "75.0%"):  # sin^2(2 x axis) at 40, 35 and 30 degrees
        axis_box.stepBy(-1)
        window.recompute_and_redraw()  # the slow path has not run
        assert window.slow_timer.isActive()
        assert window.glass_readout.text().startswith(f"{glass}   Polarisation {left} left   GDD")


def test_the_arrows_of_a_direction_pass_through_zero(window):
    """One step down from 0 is 175: Qt's wrapping gives 180, which is 0 again, and it stuck there."""
    window.side_view.set_selected_element(PLATE)
    axis_box = window.context_bar.polarisation_settings.axis_box
    angle_box = window.field_editor.polarisation_row.angle_box
    window.model.set_polarisation_plate(PLATE, {"axis_deg": 5.0})
    window.model.set_source_polarisation("linear", 5.0)
    window.recompute_and_redraw()
    window.side_view.set_selected_element(None)
    window.side_view.set_selected_element(PLATE)
    window.field_editor.refresh()
    for box in (axis_box, angle_box):
        seen = []
        for step in (-1, -1, -1, 1, 1):
            box.stepBy(step)
            seen.append(box.value())
        assert seen == [0.0, 175.0, 170.0, 175.0, 0.0]
    assert window.model.state.elements[PLATE].polarisation.axis_deg == 0.0
    assert window.model.state.source_polarisation.angle_deg == 0.0


def test_the_cubes_page_changes_how_it_shares_the_light(window):
    window.side_view.set_selected_element(0)
    settings = window.context_bar.cube_settings
    settings.p_box.setValue(90.0)
    cube = window.model.state.elements[0].cube
    assert (cube.kind, cube.p_transmitted, cube.s_turned) == (CubeKind.POLARISING, 0.9, 1.0)
    choose(settings.kind_box, CubeKind.SPLIT)
    settings.turned_box.setValue(30.0)
    cube = window.model.state.elements[0].cube
    assert (cube.kind, cube.turned_share) == (CubeKind.SPLIT, pytest.approx(0.3))


def test_choosing_the_kind_moves_nothing_else_on_the_page(window, application):
    window.side_view.set_selected_element(0)
    settings = window.context_bar.cube_settings
    before = settings.going_in_box.mapTo(settings, settings.going_in_box.rect().topLeft())
    choose(settings.kind_box, CubeKind.SPLIT)
    application.processEvents()
    assert settings.going_in_box.mapTo(settings, settings.going_in_box.rect().topLeft()) == before


def test_the_fields_panel_sets_how_the_light_starts(window):
    row = window.field_editor.polarisation_row
    assert row.kind_box.currentText() == "Linear" and row.angle_box.value() == 90.0
    row.angle_box.setValue(30.0)
    assert window.model.state.source_polarisation.angle_deg == 30.0
    choose(row.kind_box, PolarisationKind.RIGHT_CIRCULAR)
    assert window.model.state.source_polarisation.kind == PolarisationKind.RIGHT_CIRCULAR
    assert row.angle_box.isHidden()
    window.recompute_and_redraw()
    choose(row.kind_box, PolarisationKind.UNPOLARISED)
    window.recompute_and_redraw()
    window.undo()
    assert row.kind_box.currentText() == "Right circular"


def test_the_glass_window_lists_the_light_behind_each_part(window):
    window.glass_readout.show_dialog()
    dialog = window.glass_readout.dialog
    table = dialog.polarisation_table
    assert table.isVisible()
    texts = [
        [table.item(row, column).text() if table.item(row, column) else "" for column in range(5)]
        for row in range(table.rowCount())
    ]
    assert texts[0][0] == "633 nm" and texts[1][2] == "linear, 90 deg"
    assert texts[-1][3] == "100.0%" and texts[-1][4].startswith("0.0% straight on")
    assert "circular" in texts[3][2]
    rows = [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())]
    assert SHARE_NAME in rows
    dialog.close()


def test_a_design_with_nothing_polarised_shows_nothing_of_it(application):
    window = MainWindow()
    window.show()
    window.recompute_and_redraw()
    window.glass_readout.show_dialog()
    assert "Polarisation" not in window.glass_readout.text()
    assert not window.glass_readout.dialog.polarisation_table.isVisible()
    assert "Leaves the other way" not in build_report_html(window.model)
    window.glass_readout.dialog.close()


def test_the_warning_is_where_the_number_is(application):
    window = shown(folded("linear", 45.0)._tools.model, application)
    window.model.add_lens("AC254-100-A")
    window.recompute_and_redraw()
    window.glass_readout.refresh()
    assert "neither s nor p" in window.glass_readout.toolTip()
    window.glass_readout.show_dialog()
    assert "neither s nor p" in window.glass_readout.dialog.notes.text()
    window.glass_readout.dialog.close()


def test_an_uncertain_share_is_shown_with_its_range(application):
    """Light at 45 degrees leaks through the cube in both polarisations (#592)."""
    bench = double_pass(22.5, 45.0, p_transmitted=0.95, s_turned=0.995)
    window = shown(bench._tools.model, application)
    window.glass_readout.show_dialog()
    assert "Polarisation 24.9% (21.7 to 28.2%) left" in window.glass_readout.text()
    assert "uncertain" in window.glass_readout.toolTip()
    table = window.glass_readout.dialog.polarisation_table
    assert table.item(table.rowCount() - 1, 3).text() == "24.9% (21.7 to 28.2%)"
    assert "24.9% (21.7 to 28.2%)" in build_report_html(window.model)
    window.glass_readout.dialog.close()


def test_the_lists_say_how_a_plate_stands_and_a_cube_shares(window):
    rows = element_rows(window.model.state, {})
    assert "polarising, Tp 100%, Rs 100%" in rows[0][2][3]
    assert "fast axis 45 deg" in rows[PLATE][2][3]
    assert glass_rows(window.model.compute_transmission())[-1][0] == "Polarisation"


def test_the_report_has_a_table_for_each_wavelength(window):
    window.model.add_field()
    window.model.set_field_value(1, "wavelength_nm", 800.0)
    page = build_report_html(window.model)
    assert "Polarisation along the central ray" in page
    assert "<h3>633 nm</h3>" in page and "<h3>800 nm</h3>" in page


@pytest.mark.parametrize(
    "tool", [Tool.ADD_WINDOW, Tool.ADD_QUARTER_WAVE_PLATE, Tool.ADD_BEAM_SPLITTER_CUBE]
)
def test_the_pages_fit_the_smallest_window_with_a_custom_glass(application, tool):
    window = MainWindow()
    window.show()
    application.processEvents()
    window.tools.choose_tool(tool)
    page = window.context_bar.pages.currentWidget()
    bar = window.context_bar
    settings, changing_box = {
        Tool.ADD_WINDOW: (bar.window_settings, bar.window_settings.shape_box),
        Tool.ADD_QUARTER_WAVE_PLATE: (
            bar.polarisation_settings,
            bar.polarisation_settings.kind_box,
        ),
        Tool.ADD_BEAM_SPLITTER_CUBE: (bar.cube_settings, bar.cube_settings.kind_box),
    }[tool]
    choose(settings.material_choice.material_box, CUSTOM)
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    # On Linux the bar is never narrower than its page, which macOS does not count: so count it
    window.resize(1600, 800)
    for row in range(changing_box.count()):
        choose(changing_box, changing_box.itemData(row))
        application.processEvents()
        assert page.sizeHint().width() + BAR_MARGINS_PX <= WIDEST_MINIMUM_PX
    room = 0 if sys.platform == "darwin" else LINUX_TEXT_ROOM_PX
    window.resize(NARROW_SCREEN_PX + room, 800)
    application.processEvents()
    assert page.isVisible()
