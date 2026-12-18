"""GUI-only instruments and component pickers must leave a loaded bench alone; the refractor's
dialog (#420) designs its objective live."""

import pytest
from PyQt6.QtWidgets import QDialogButtonBox

from raycrafter.core.model import OpticalModel
from raycrafter.core.objective_design import ED_DOUBLET
from raycrafter.core.objective_design import TRIPLET as TRIPLET_OBJECTIVE
from raycrafter.core.project_file import project_to_dict
from raycrafter.core.state import PlacedLens
from raycrafter.gui.component_previews import OPTOMECH, PAIR, SCANNER, ComponentPreview
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.telescope_dialogs import CUSTOM, NONE, TelescopeDialog
from raycrafter.gui.telescope_sketch import (
    EYE,
    EYEPIECE,
    FLAT,
    FOCAL_PLANE,
    HUBBLE,
    REDESIGNED,
    REFRACTOR,
    SCT,
)
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model


def select(box, value):
    index = box.findData(value)
    assert index >= 0
    box.setCurrentIndex(index)


def test_all_four_preview_actions_leave_the_bench_and_tool_alone(application, monkeypatch):
    window = MainWindow(act508_model())
    window.resize(1150, 700)
    window.show()
    application.processEvents()
    toolbar = window.tool_palette
    toolbar.tool_actions[Tool.ADD_FIELD].trigger()
    menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Instruments")
    before = project_to_dict(window.model.state)
    opened = []

    def try_dialog(dialog):
        opened.append(dialog.kind)
        if isinstance(dialog, TelescopeDialog):
            dialog.view.setCurrentIndex(dialog.view.findData(EYE))
        else:
            dialog.rotation.setCurrentIndex(dialog.rotation.findData("90°"))
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TelescopeDialog, "exec", try_dialog)
    monkeypatch.setattr(ComponentPreview, "exec", try_dialog)
    texts = [action.text() for action in menu.actions()]
    assert texts.index("Refractor telescope…") + 1 == texts.index(SCT + "…")
    for name in (SCT, HUBBLE):
        action = next(a for a in menu.actions() if a.text() == name + "…")
        action.trigger()
    for action in (toolbar.scanner_action, toolbar.optomech_action):
        assert not action.icon().isNull()
        assert toolbar.widgetForAction(action).isVisible()
        action.trigger()
    assert opened == [SCT, HUBBLE, SCANNER, OPTOMECH]
    assert toolbar.current_tool() == Tool.ADD_FIELD
    assert project_to_dict(window.model.state) == before
    window.close()


@pytest.mark.parametrize("kind", [REFRACTOR, SCT, HUBBLE])
def test_view_eyepiece_and_reset_stay_in_sync(application, kind):
    dialog = TelescopeDialog(None, kind)
    dialog.show()
    application.processEvents()
    assert dialog.width() < 1150 and dialog.height() < 700
    initial = dialog.sketch.grab().toImage()
    select(dialog.view, EYE)
    assert dialog.eyepiece.currentData() == 25
    assert "×" in dialog.eyepiece.currentText()
    if kind == HUBBLE:
        assert "2304" in dialog.eyepiece.currentText()
    assert dialog.sketch.grab().toImage() != initial
    select(dialog.eyepiece, CUSTOM)
    assert dialog.custom.isEnabled()
    previous = dialog.values["Magnification"].text()
    dialog.custom.setValue(12)
    assert dialog.values["Magnification"].text() != previous
    select(dialog.eyepiece, NONE)
    assert dialog.view.currentData() == FOCAL_PLANE
    select(dialog.eyepiece, 10)
    assert dialog.view.currentData() == EYEPIECE
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Reset).click()
    assert dialog.eyepiece.currentData() == NONE and dialog.custom.value() == 25
    assert dialog.sketch.grab().toImage() == initial
    dialog.close()


def test_telescope_specific_controls_update_the_section(application):
    refractor = TelescopeDialog(None, REFRACTOR)
    select(refractor.objective, TRIPLET_OBJECTIVE)
    assert refractor.ratio.value() == 7
    assert (refractor.aperture.minimum(), refractor.aperture.maximum()) == (2, 12)
    sct = TelescopeDialog(None, SCT)
    assert (sct.aperture.minimum(), sct.aperture.maximum()) == (5, 18)
    select(sct.secondary, FLAT)
    assert "inside the tube" in sct.detail.text()
    assert not sct.back.isEnabled()
    select(sct.secondary, REDESIGNED)
    assert sct.back.isEnabled() and not sct.primary.isEnabled()
    hubble = TelescopeDialog(None, HUBBLE)
    original = hubble.sketch.grab().toImage()
    select(hubble.mirror, "Corrected")
    assert hubble.sketch.grab().toImage() != original


def test_scanner_pair_and_cube_orientation(application):
    scanner = ComponentPreview(None, SCANNER)
    select(scanner.part, PAIR)
    assert scanner.order.isEnabled() and not scanner.axis.isEnabled()
    select(scanner.order, "Slow then fast")
    assert "Slow then fast" in scanner.caption.text()
    cube = ComponentPreview(None, OPTOMECH)
    original = cube.picture.pixmap().toImage()
    select(cube.face, "Left")
    select(cube.rotation, "90°")
    assert "Left" in cube.caption.text() and cube.picture.pixmap().toImage() != original


def test_the_refractor_dialog_shows_the_designed_objective(application):
    """#420: the prescription, focal length and back focus are the design's, and follow the
    inputs; the triplet's third row appears."""
    dialog = TelescopeDialog(None, REFRACTOR)
    dialog.show()
    application.processEvents()
    assert dialog.input_values() == {
        "objective": "achromat",
        "aperture_in": 4.0,
        "focal_ratio": 10.0,
    }
    assert [label.text() for label in dialog.elements[0][1:2]] == ["N-BK7"]
    assert dialog.elements[0][2].text() != "—"
    assert dialog.values["Focal length"].text() == "1016 mm"
    assert "Back focus" in dialog.detail.text() and "f/1," in dialog.detail.text()
    assert not dialog.elements[2][0].isVisible()
    first_radius = dialog.elements[0][2].text()
    dialog.ratio.setValue(8.0)
    assert dialog.values["Focal length"].text() == "812.8 mm"
    assert dialog.elements[0][2].text() != first_radius
    select(dialog.objective, TRIPLET_OBJECTIVE)
    application.processEvents()
    assert dialog.elements[2][0].isVisible()
    assert [row[1].text() for row in dialog.elements] == ["S-FPL53", "N-KZFS2", "S-FPL53"]
    assert dialog.ok_button.isEnabled()
    dialog.close()


def test_the_refractor_menu_entry_puts_the_designed_objective_on_the_bench(
    application, monkeypatch
):
    window = MainWindow(OpticalModel(empty=True))
    window.resize(1150, 800)
    window.show()
    application.processEvents()

    def choose_an_ed_doublet(dialog):
        select(dialog.objective, ED_DOUBLET)
        dialog.aperture.setValue(5.0)
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TelescopeDialog, "exec", choose_an_ed_doublet)
    menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Instruments")
    next(a for a in menu.actions() if a.text() == "Refractor telescope…").trigger()
    window.recompute_and_redraw()
    state = window.model.state
    assert [type(element) for element in state.elements] == [PlacedLens, PlacedLens]
    assert [lens.surfaces[0].material_after for lens in state.elements] == ["S-FPL53", "N-KZFS2"]
    [instrument] = state.instruments.values()
    assert instrument.inputs["aperture_in"] == 5.0 and instrument.inputs["focal_ratio"] == 7.0
    # Its inputs are in its dialog ("Inputs…"), which rebuilds it on OK; the page fits.
    settings = window.context_bar.instrument_settings
    assert settings.inputs_in_dialog and settings.boxes == {}
    application.processEvents()
    assert settings.inputs_button.isVisible()
    assert window.design_bar.isVisible() and window.width() <= 1150

    def make_it_a_triplet(dialog):
        assert dialog.input_values()["aperture_in"] == 5.0  # opens with its inputs
        select(dialog.objective, TRIPLET_OBJECTIVE)
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TelescopeDialog, "exec", make_it_a_triplet)
    settings.inputs_button.click()
    assert len(window.model.state.elements) == 3
    window.close()
