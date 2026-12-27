"""The drawing and sizes of a detector's housing (#593), from the search's form to the bench."""

import pytest
from PyQt6.QtWidgets import QDialogButtonBox, QInputDialog

from raycrafter.core.collection_adapter import joined_form
from raycrafter.core.detector import changed_detector
from raycrafter.core.detector_parts import own_detector
from raycrafter.core.state import Detector
from raycrafter.gui import search_values
from raycrafter.gui.housing_dialog import HousingDialog
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.search_values import ValuesPage


@pytest.fixture
def dialog(application):
    shown = HousingDialog(changed_detector(Detector(), part_number="PMT5101/M"), "PMT5101/M")
    shown.show()
    yield shown
    shown.close()


def test_a_changed_size_makes_it_ones_own_and_a_wrong_one_is_said(dialog):
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not dialog.is_changed and dialog.heading.text() == "PMT5101/M"
    dialog.depth_box.setValue(9.5)
    assert dialog.is_changed and dialog.detector.housing.active_depth_mm == 9.5
    assert dialog.heading.text() == "Custom detector"
    dialog.openings[2][2].setValue(12.0)
    assert not ok.isEnabled() and "behind the active area" in dialog.words.text()
    dialog.openings[2][0].setValue(0.0)  # that opening is not there
    assert ok.isEnabled() and len(dialog.detector.housing.openings) == 2
    dialog.shape_box.setCurrentIndex(1)
    assert dialog.sizes["width_mm"].isVisible() and not dialog.sizes["diameter_mm"].isVisible()
    assert not dialog.grab().isNull()


def test_the_form_takes_the_changed_detector_and_starts_from_the_one_chosen(
    application, monkeypatch
):
    page = ValuesPage(joined_form())
    choice, button = page.rows["detector"].boxes
    choice.set_value("PMT5101/M")
    pmt = own_detector(changed_detector(Detector(), part_number="PMT5101/M"))
    assert page.values()["own"]["housing"]["active_depth_mm"] == pmt.housing.active_depth_mm

    def exec_changed(dialog):
        dialog.depth_box.setValue(9.5)
        return HousingDialog.DialogCode.Accepted

    monkeypatch.setattr(search_values.HousingDialog, "exec", exec_changed)
    button.widget.click()
    values = page.values()
    assert values["detector"] == "own" and values["own"]["housing"]["active_depth_mm"] == 9.5
    assert page.is_ready
    choice.set_value("PDA45")
    assert page.values()["own"]["housing"]["active_depth_mm"] == 3.36


def test_ones_own_detector_is_named_in_its_menu(application, monkeypatch):
    window = MainWindow(focus_on_start=False)
    own = own_detector(changed_detector(Detector(), part_number="PDA45"))
    window.model.state.detector = own
    window.request_update()
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_more: ("My diode", True))
    entry = window.build_detector_menu().actions()[1]
    assert entry.isEnabled()
    entry.trigger()
    assert window.model.state.detector.name == "My diode"
    settings = window.context_bar.detector_settings
    settings.show_detector(window.model.state.detector)
    assert settings.part_box.currentText() == "My diode"
    window.model.set_detector(part_number="PDA45")
    assert not window.build_detector_menu().actions()[1].isEnabled()
