"""The drawer of catalogue wave plates, polarisers and cubes, and the tools it goes with (#592)."""

from __future__ import annotations

import pytest

from raycrafter.core.beam_splitter_cube import side_deg
from raycrafter.core.model import OpticalModel
from raycrafter.core.state_elements import PolarisationPlateKind
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import POLARISATION_KINDS, Tool

QUARTER_TOOL = next(
    tool for tool, kind in POLARISATION_KINDS.items() if kind == PolarisationPlateKind.QUARTER_WAVE
)


@pytest.fixture
def window(application) -> MainWindow:
    """A window with the example lens and nothing else."""
    window = MainWindow(OpticalModel())
    window.show()
    application.processEvents()
    return window


def choose(window, part_number: str) -> None:
    """Choose a part in the drawer, of any wavelength."""
    window.polarisation_browser.suits_box.setChecked(False)
    assert window.polarisation_browser.choose(part_number)


def test_a_part_is_chosen_in_the_drawer_and_only_its_axis_can_be_set(window):
    window.tools.choose_tool(QUARTER_TOOL)
    browser, settings = window.polarisation_browser, window.tools.bar.polarisation_settings
    assert browser.chosen_part() is None and settings.thickness_box.isEnabled()  # custom, as before
    choose(window, "WPMQ05M-633")
    [ghost] = window.side_view.placement.elements
    assert ghost.part_number == "WPMQ05M-633" and ghost.polarisation.waves == 14.25
    assert not settings.thickness_box.isEnabled() and settings.axis_box.isEnabled()
    assert settings.coating_box.currentText().startswith("AR 0.25%")
    settings.axis_box.setValue(20.0)
    [ghost] = window.side_view.placement.elements
    assert ghost.part_number == "WPMQ05M-633" and ghost.polarisation.axis_deg == 20.0
    browser.choose("Custom")
    assert window.side_view.placement.elements[0].vendor is None
    assert settings.thickness_box.isEnabled()
    assert settings.coating_box.findText("AR 0.25% 626.7-639.3 nm") < 0  # only while it is shown


def test_another_kind_of_plate_in_the_bar_leaves_the_part(window):
    window.tools.choose_tool(QUARTER_TOOL)
    choose(window, "WPMQ05M-633")
    window.tools.bar.polarisation_settings.settings_changed.emit(
        {"kind": PolarisationPlateKind.POLARISER}
    )
    browser = window.polarisation_browser
    assert browser.chosen_part() is None and browser.kind == "linear_polariser"
    [ghost] = window.side_view.placement.elements
    assert ghost.vendor is None and ghost.polarisation.kind == PolarisationPlateKind.POLARISER


def test_a_variable_beam_splitter_is_placed_whole(window):
    window.tools.choose_tool(Tool.ADD_BEAM_SPLITTER_CUBE)
    choose(window, "VA5-633")
    settings = window.tools.bar.cube_settings
    settings.settings_changed.emit({"side_deg": 270.0})
    plate, cube = window.side_view.placement.elements
    assert plate.polarisation is not None and side_deg(cube.cube) == 270.0
    assert not settings.size_box.isEnabled() and settings.side_box.isEnabled()
    assert window.side_view.placement.assembly_name == "VA5-633"


def test_the_drawer_lists_the_parts_for_the_beams(window):
    window.model.set_all_fields("wavelength_nm", 1064.0)
    window.tools.choose_tool(Tool.ADD_BEAM_SPLITTER_CUBE)
    browser = window.polarisation_browser
    listed = {row.text(0) for row in browser.rows()}
    assert "PBS25-1064" in listed and "PBS25-633" not in listed
    browser.search_box.setText("cage")
    listed = {row.text(0) for row in browser.rows()}
    assert "CCM1-PBS25-1064(/M)" in listed and "PBS25-1064" not in listed
