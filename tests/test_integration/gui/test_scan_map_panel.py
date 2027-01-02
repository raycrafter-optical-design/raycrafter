"""GUI tests: the "Quality 2D" tab, the fields' names with their scan angles, and the line a
curve follows (#645)."""

import pytest
from PyQt6.QtWidgets import QApplication, QStyleOptionComboBox

from raycrafter.core import scanners
from raycrafter.core.examples import galvo_pair_scan_tube_catalogue, parabolic_scan_engine
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_map import RMS_WAVEFRONT, STREHL, cell_text
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow

from .helpers import NARROW_SCREEN_PX, WIDEST_MINIMUM_PX
from .test_star_pictures import settle, title, wait_for


def window_with(state) -> MainWindow:
    model = OpticalModel(empty=True)
    model.state = state
    window = MainWindow(model)
    window.show()
    window.set_analysis_mode(Mode.FIELD)
    return window


@pytest.fixture
def window(application):
    window = window_with(galvo_pair_scan_tube_catalogue())
    yield window
    window.model.mark_saved()  # so that closing asks nothing
    window.close()


def texts(panel) -> list[str]:
    return [text.toPlainText() for text in panel.texts]


def test_the_map_is_drawn_when_its_tab_comes_to_the_front_and_not_before(window):
    panel = window.scan_map_panel
    settle(window)
    assert not panel.job.busy and panel.result is None
    window.show_tab(panel)
    settle(window)
    wait_for(panel)
    result = panel.result
    assert texts(panel)[12] == cell_text(result, STREHL, 2, 2) == "1.00"
    assert title(panel).startswith("Strehl ratio, 555 nm")
    panel.choose(RMS_WAVEFRONT)
    assert not panel.job.busy and panel.result is result  # the same map drawn again
    assert texts(panel)[0] == cell_text(result, RMS_WAVEFRONT, 0, 0)


def test_nothing_is_worked_out_while_something_is_dragged(window, monkeypatch):
    panel = window.scan_map_panel
    window.show_tab(panel)
    settle(window)
    wait_for(panel)
    before = panel.result
    monkeypatch.setattr(window, "is_dragging", lambda: True)
    window.model.state.image_z += 1.0
    settle(window)
    assert not panel.job.busy and panel.result is before
    monkeypatch.undo()
    settle(window)
    assert panel.job.busy
    wait_for(panel)
    assert panel.result is not before


def test_the_finer_grid(window):
    panel = window.scan_map_panel
    window.show_tab(panel)
    settle(window)
    wait_for(panel)
    panel.grid_buttons.button(1).setChecked(True)
    wait_for(panel, 90.0)
    assert len(panel.texts) == 81


def test_the_tab_is_there_only_for_a_scan_in_two_directions(window):
    panel = window.scan_map_panel

    def is_there() -> bool:
        window.show_present_tabs()
        pane = window.tabs_holding(panel)
        return pane is not None and pane.isTabVisible(pane.indexOf(panel))

    assert is_there()
    mirror = scanners.scanning_mirrors(window.model.state)[1]
    mirror.turn_deg = 180.0  # both move the beam in x
    assert not is_there()
    mirror.turn_deg = 270.0
    assert is_there()
    mirror.scan = None
    scanners.sync_fields(window.model.state)
    assert not is_there()


def test_the_curve_says_which_line_it_follows(window):
    window.quality_panel.choose("Strehl")
    window.select_field(0)
    window.show_tab(window.quality_panel)
    settle(window)
    label = window.quality_panel.wavefront_panel.getPlotItem().getAxis("bottom").labelText
    assert label == "scan angle (deg) · x swept, y at -5.00°"


def test_the_fields_list_and_titles_name_the_scan_angles(window):
    window.select_field(1)
    settle(window)
    name = "Field 1: x=-5.00°, y=0.00°"
    assert window.field_editor.field_list.item(1).text() == name
    assert window.field_title(1) == name == window.psf_panel.field_title(1)
    assert window.field_position() == "x=-5.00°, y=0.00°"


@pytest.mark.parametrize("turns_deg", [(0.0, 90.0), (90.0, 135.0)])
def test_the_longest_name_fits_in_the_context_bar_of_a_13_inch_screen(application, turns_deg):
    """Ten degrees and 25 fields: "Field 20: x=10.00°, y=-10.00°", and at an odd angle the
    mirrors' names, as long as those of the catalogue's scanners."""
    state = parabolic_scan_engine()
    for mirror, turn_deg, name in zip(
        scanners.scanning_mirrors(state), turns_deg, ("GVS002 fast", "GVS002 slow")
    ):
        mirror.turn_deg, mirror.label = turn_deg, name
    window = window_with(state)
    window.resize(NARROW_SCREEN_PX, 700)
    settle(window)
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    assert window.width() <= NARROW_SCREEN_PX
    settings = window.context_bar.field_settings
    box = settings.field_box
    names = [box.itemText(row) for row in range(box.count())]
    longest = max(
        range(len(names)), key=lambda row: box.fontMetrics().horizontalAdvance(names[row])
    )
    width_px = box.width()
    settings._on_field_chosen(longest)
    QApplication.processEvents()
    option = QStyleOptionComboBox()
    box.initStyleOption(option)
    assert box.shown_text(option) == names[longest]  # not cut short
    assert ("x=" in names[longest]) == (turns_deg == (0.0, 90.0))
    assert box.width() == width_px and box.visibleRegion().boundingRect().width() == width_px
    window.model.mark_saved()  # so that closing asks nothing
    window.close()
