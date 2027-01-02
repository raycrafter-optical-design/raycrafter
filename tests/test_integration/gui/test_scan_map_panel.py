"""GUI tests: the "Quality 2D" tab, the fields' names with their scan angles, and the line a
curve follows (#645)."""

import threading
from dataclasses import replace

import pytest
from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication, QStyleOptionComboBox

from raycrafter.core import scan_map, scanners
from raycrafter.core.examples import (
    galvo_pair_scan_tube_catalogue,
    parabolic_scan_engine,
    relay_4f_galvos_catalogue,
    two_photon_cousa,
)
from raycrafter.core.focal_bow import FocalSheet
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_map import RMS_WAVEFRONT, STREHL, cell_text
from raycrafter.gui import scan_map_panel
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.star_panels import COMPUTING_SUFFIX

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


def test_the_values_buttons_are_where_and_as_those_of_the_quality_tab(window):
    """Rob: the same order, at the right end of the row; and no line of notes under the map."""
    panel = window.scan_map_panel
    window.show_tab(panel)
    settle(window)
    wait_for(panel)
    names = [button.text() for button in panel.view_buttons.buttons()]
    assert names == [button.text() for button in window.quality_panel.buttons.buttons()][-2:]
    assert panel.view == STREHL
    left = [
        group.buttons()[0].mapToGlobal(QPoint(0, 0)).x()
        for group in (panel.grid_buttons, panel.view_buttons)
    ]
    assert left[0] < left[1]
    assert scan_map.is_marked(panel.result, STREHL).any()
    assert not panel.notes.isVisible()
    assert panel.plot_widget.geometry().bottom() == panel.rect().bottom()
    assert "own best focus" in panel.plot_widget.toolTip()  # beside the cells


def test_the_tab_is_there_only_with_two_scanners(window):
    panel = window.scan_map_panel

    def is_there() -> bool:
        window.show_present_tabs()
        pane = window.tabs_holding(panel)
        return pane is not None and pane.isTabVisible(pane.indexOf(panel))

    assert is_there()
    mirror = scanners.scanning_mirrors(window.model.state)[1]
    mirror.turn_deg = 180.0  # both move the beam in x: it says so (#652)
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
    assert label == "scan angle (deg) · x swept, y at 5.00°"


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


def shown_map(window):
    """The panel, in front and with its map drawn."""
    panel = window.scan_map_panel
    window.show_tab(panel)
    settle(window)
    wait_for(panel)
    return panel


def test_the_map_is_of_the_evaluation_plane(application):
    window = window_with(two_photon_cousa())
    window.model.set_ignore_field_curvature(False)  # else the plane makes no difference
    panel = shown_map(window)
    focused = texts(panel)[12]
    window.model.set_evaluation_plane(window.model.state.image_z - 0.01)
    settle(window)
    wait_for(panel)
    curve = window.model.compute_wavefront_vs_field(points=3)
    assert panel.result.strehl[2, 2] == pytest.approx(curve.strehl[0, 0], rel=1e-6)
    assert texts(panel)[12] != focused
    assert "at the evaluation plane" in panel.notes_text
    window.model.mark_saved()
    window.close()


def test_an_old_map_never_looks_current(window, monkeypatch):
    """Changing the value shown while the next map is worked out, and after that has failed."""
    panel = shown_map(window)
    let_go = threading.Event()

    def fails(_state, _size):
        let_go.wait(30.0)
        raise ValueError("no such map")

    monkeypatch.setattr(scan_map_panel, "compute_scan_map", fails)
    window.model.state.image_z += 1.0
    settle(window)
    assert title(panel).endswith(COMPUTING_SUFFIX)
    for view in (RMS_WAVEFRONT, STREHL):
        panel.choose(view)
        assert title(panel).endswith(COMPUTING_SUFFIX) and len(panel.texts) == 25
    let_go.set()
    wait_for(panel)
    for view in (RMS_WAVEFRONT, STREHL):
        panel.choose(view)
        assert title(panel) == "Failed (hover for why)" and panel.texts == []
    assert panel.plot_widget.toolTip() == "no such map" and panel.notes_text == ""


def test_choosing_another_position_of_the_scan_works_nothing_out(window):
    state = window.model.state
    count = len(state.fields)
    state.fields += [replace(light, diameter_mm=1.0) for light in state.fields]
    panel = shown_map(window)
    before = panel.result
    window.select_field(3)
    settle(window)
    assert not panel.job.busy and panel.result is before
    assert COMPUTING_SUFFIX not in title(panel)
    window.select_field(count)  # the other beam
    settle(window)
    assert panel.job.busy
    wait_for(panel)
    assert "1 mm beam" in title(panel)


def test_the_tick_box_is_one_setting_for_the_map_the_curves_and_the_design(window):
    """Ticked by itself as mirrors scan; a click is the user's choice, and can be undone (#646)."""
    shown_map(window)
    panel, quality = window.scan_map_panel, window.quality_panel
    assert panel.own_focus.box.isChecked() and not panel.result.sheet.is_counted
    assert window.model.state.ignore_field_curvature is None
    own = panel.result.rms_waves

    panel.own_focus.box.click()
    settle(window)
    wait_for(panel)
    assert panel.result.sheet.is_counted
    assert window.model.state.ignore_field_curvature is False
    assert (own <= panel.result.rms_waves + 1e-4).all()
    assert panel.own_focus.warning.text() == "Bow 12 \u00b5m"  # large, so said unticked too
    quality.refresh(window.model)
    assert not quality.own_focus.box.isChecked()

    window.undo()
    settle(window)
    wait_for(panel)
    assert not panel.result.sheet.is_counted
    assert window.model.state.ignore_field_curvature is None and panel.own_focus.box.isChecked()


def test_a_large_bow_is_pointed_out_beside_the_tick_box(window):
    row = window.quality_panel.own_focus
    row.show_sheet(FocalSheet(0.3, 12.4, "why"))
    assert row.warning.text() == "Bow 12 \u00b5m" and row.warning.toolTip() == "why"
    row.show_sheet(FocalSheet(0.1, 4.0, "why"))
    assert row.warning.text() == ""


def test_a_strong_paraxial_lens_is_warned_of_beside_the_tick_box(application):
    """On both tabs, but not with the RMS spot, which it does nothing odd to."""
    state = galvo_pair_scan_tube_catalogue()
    lens = OpticalModel.make_paraxial_lens(20.0, state.image_z + 2.0, 60.0)
    state.elements.append(lens)
    state.image_z = lens.z + 20.0
    window = window_with(state)
    panel = shown_map(window)
    assert panel.own_focus.warning.text() == "Strehl reads high"
    assert "paraxial lens" in panel.own_focus.warning.toolTip()
    quality = window.quality_panel
    window.show_tab(quality)
    for view, said in (("Strehl", True), ("RMS spot", False)):
        quality.choose(view)
        settle(window)
        assert (quality.own_focus.warning.text() == "Strehl reads high") is said
    window.model.mark_saved()
    window.close()


def test_two_scanners_that_scan_the_same_way_say_so_in_the_tab(application):
    """#652: the tab was hidden, and nothing said why."""
    state = relay_4f_galvos_catalogue()
    first, second = scanners.scanning_mirrors(state)
    across = second.turn_deg
    second.turn_deg = first.turn_deg
    window = window_with(state)
    panel = shown_map(window)
    pane = window.tabs_holding(panel)
    assert pane is not None and pane.isTabEnabled(pane.indexOf(panel))
    said = panel.reason_text.toPlainText()
    assert said == scan_map.one_way_reason(state) and "both scan in" in said
    assert title(panel) == "No map" and not panel.texts
    second.turn_deg = across  # and there is a map
    settle(window)
    wait_for(panel)
    assert panel.reason_text is None and len(panel.texts) == 25
    window.model.mark_saved()
    window.close()
