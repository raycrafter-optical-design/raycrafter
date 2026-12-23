"""A walk through the window as a demonstration goes (Rob's demo, 261210), so that it stays
working: the light guide and its values, back to beams, the tissue phantom and its scattering
length, every analysis tab, undo and redo, saving and opening the project, and the report.

The window's safety net re-raises here (``conftest.errors_fail_tests``), so any error in an
update fails the test, as does anything logged as an error.
"""

import logging
from dataclasses import replace

import numpy as np
import pytest
from PyQt6.QtWidgets import QFileDialog

from raycrafter.core.light_guide import LIGHT_GUIDE_REASON
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import state_to_dict
from raycrafter.gui.field_controls import GUIDE_LIGHT, PHANTOM_LIGHT
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.report.html_report import build_report_from_data
from tests.test_integration.gui.test_tissue_phantom import choose_light, phantom_window, settle
from tests.test_unit.test_collection import relay


def without_ids(data):
    """Design data without the elements' ids, which each session makes anew."""
    if isinstance(data, dict):
        return {key: without_ids(value) for key, value in data.items() if key != "element_id"}
    if isinstance(data, list):
        return [without_ids(value) for value in data]
    return data


def every_tab(window, application) -> int:
    """Bring each enabled analysis tab to the front in turn, as a demonstrator clicks through
    them, letting each draw; returns how many were shown."""
    shown = 0
    for tabs in window.analysis_tab_widgets():
        for index in range(tabs.count()):
            if tabs.isTabEnabled(index):
                tabs.setCurrentIndex(index)
                window.update_shown_plots()
                application.processEvents()
                shown += 1
        tabs.setCurrentIndex(0)
    return shown


def walk_the_demo(window, application, tmp_path, monkeypatch) -> None:
    """The demonstration's path, from whatever design the window has."""
    editor = window.field_editor

    # The light guide: on, its core and NA changed, its analyses of one field greyed out.
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    assert window.model.state.light_guide is not None
    editor.value_sliders["guide_diameter_mm"].box.setValue(0.4)
    settle(window, application)
    editor.value_sliders["guide_numerical_aperture"].box.setValue(0.39)
    settle(window, application)
    assert window.model.state.light_guide.diameter_mm == 0.4
    assert window.model.state.light_guide.numerical_aperture == 0.39
    every_tab(window, application)
    tabs = window.tabs_holding(window.mtf_panel)
    assert not tabs.isTabEnabled(tabs.indexOf(window.mtf_panel))
    assert tabs.tabToolTip(tabs.indexOf(window.mtf_panel)).startswith(LIGHT_GUIDE_REASON)
    # The status bar gives the image of the core, not one point's spot (#331).
    assert "core image RMS=" in window.status_label.text()
    assert "Airy" not in window.status_label.text()
    guide_page = build_report_from_data(state_to_dict(window.model.state))
    assert 'data-card="mtf"' not in guide_page and 'data-card="spot"' in guide_page

    # Back to beams and to the guide again: it comes back as it was.
    choose_light(window, False)
    settle(window, application)
    assert window.model.state.light_guide is None
    every_tab(window, application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    assert window.model.state.light_guide.diameter_mm == 0.4

    # The tissue phantom, its preset, and its scattering length changed a lot.
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    phantom = window.phantom_editor
    phantom.preset_box.setCurrentIndex(phantom.preset_box.findData("ZINTER_2011_LS100"))
    settle(window, application)
    assert window.model.state.tissue_phantom.name.startswith("Zinter")
    box = phantom.phantom_boxes["scattering_length_um"]
    for length_um in (box.maximum(), 20.0, 1000.0, box.minimum(), 100.0):
        box.setValue(length_um)
        settle(window, application)
    assert window.model.state.tissue_phantom.scattering_length_um == pytest.approx(100.0)
    every_tab(window, application)

    # Undo and redo all the way back and forth.
    steps = 0
    while window.model.history.can_undo:
        window.undo()
        settle(window, application)
        steps += 1
    assert steps >= 5
    for _ in range(steps):
        window.redo()
        settle(window, application)
    assert window.model.state.tissue_phantom is not None

    # Save, open again, and the report.
    project_path = tmp_path / "demo.raycrafter"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(project_path), ""))
    assert window.files.save()
    saved = state_to_dict(window.model.state)
    window.files.new_design()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(project_path), ""))
    window.files.open_project()
    settle(window, application)
    assert without_ids(state_to_dict(window.model.state)) == without_ids(saved)
    every_tab(window, application)
    page = build_report_from_data(state_to_dict(window.model.state))
    assert 'data-card="rays"' in page


def test_the_demo_path_from_the_default_design(application, tmp_path, monkeypatch, caplog):
    window = MainWindow()
    window.resize(1450, 800)
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    application.processEvents()
    with caplog.at_level(logging.ERROR):
        walk_the_demo(window, application, tmp_path, monkeypatch)
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    window.close()


@pytest.mark.parametrize(
    "example", ["Relay imaging a tissue phantom", "Relay imaging an optical fibre"]
)
def test_the_demo_examples_open_and_every_tab_draws(application, example):
    window = MainWindow()
    window.show()
    window.files.new_from_example(example)
    settle(window, application)
    state = window.model.state
    assert (state.tissue_phantom is not None) or (state.light_guide is not None)
    assert every_tab(window, application) >= 4
    assert 'data-card="rays"' in build_report_from_data(state_to_dict(state))
    window.close()


def test_the_strehl_tab_draws_a_design_with_no_strehl_ratio_at_all(application):
    """The relay in water, not refocused, is too far from focus to work out any Strehl ratio:
    it is about 0 (#551). A curve that is all NaN (no bound either) pyqtgraph could not find the
    bounds of (a warning, an error here)."""
    window, _phantom = phantom_window(application)
    unfocused = OpticalModel(empty=True)
    unfocused.state = relay(source_medium="WATER")
    result = unfocused.compute_wavefront_vs_field()
    assert result.strehl.size > 0 and (result.strehl == 0.0).all()
    window.quality_panel.wavefront_panel.show_result(result)
    application.processEvents()
    no_bound = replace(result, strehl=np.full_like(result.strehl, np.nan))
    window.quality_panel.wavefront_panel.show_result(no_bound)
    application.processEvents()
    window.close()


def test_the_demo_path_from_the_relay_in_water(application, tmp_path, monkeypatch, caplog):
    window, _phantom = phantom_window(application)
    with caplog.at_level(logging.ERROR):
        walk_the_demo(window, application, tmp_path, monkeypatch)
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    window.close()
