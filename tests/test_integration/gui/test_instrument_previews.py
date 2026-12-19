"""GUI-only instruments and component pickers must leave a loaded bench alone; the refractor's
dialog (#420) designs its objective live, and the SCT's (#421) its corrector and mirrors."""

import pytest
from PyQt6.QtWidgets import QDialogButtonBox, QWidget

from raycrafter.core.eyepieces import EYE_VIEW, EYEPIECE_VIEW
from raycrafter.core.eyepieces import FOCAL_PLANE as FOCAL_PLANE_VIEW
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective_design import ED_DOUBLET
from raycrafter.core.objective_design import TRIPLET as TRIPLET_OBJECTIVE
from raycrafter.core.project_file import project_to_dict
from raycrafter.core.sct_design import FLAT_PLATE, FLAT_SAME_PRIMARY, FLAT_SLOWER_PRIMARY
from raycrafter.core.state import PlacedAperture, PlacedLens, PlacedMirror, PlacedObstruction
from raycrafter.gui.component_previews import OPTOMECH, PAIR, SCANNER, ComponentPreview
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.telescope_dialogs import TelescopeDialog
from raycrafter.gui.telescope_sketch import HUBBLE, REFRACTOR, SCT
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

# What the dialogs give for the eyepiece when none is chosen.
NO_EYEPIECE_INPUTS = {
    "eyepiece": "none",
    "eyepiece_focal_length_mm": 25.0,
    "eyepiece_view": "eyepiece",
    "eyepiece_barrel": "1.25 inch",
}


def select(box, value):
    index = box.findData(value)
    assert index >= 0
    box.setCurrentIndex(index)


def test_the_two_preview_actions_leave_the_bench_and_tool_alone(application, monkeypatch):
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
            dialog.eyepiece_control.view.setCurrentIndex(
                dialog.eyepiece_control.view.findData(EYE_VIEW)
            )
        else:
            dialog.rotation.setCurrentIndex(dialog.rotation.findData("90°"))
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TelescopeDialog, "exec", try_dialog)
    monkeypatch.setattr(ComponentPreview, "exec", try_dialog)
    texts = [action.text() for action in menu.actions()]
    refractor_at = texts.index("Refractor telescope…")
    assert texts[refractor_at + 1 : refractor_at + 3] == [
        "Schmidt-Cassegrain telescope…",
        HUBBLE + "…",
    ]
    for action in (toolbar.scanner_action, toolbar.optomech_action):
        assert not action.icon().isNull()
        assert toolbar.widgetForAction(action).isVisible()
        action.trigger()
    assert opened == [SCANNER, OPTOMECH]
    assert toolbar.current_tool() == Tool.ADD_FIELD
    assert project_to_dict(window.model.state) == before
    window.close()


@pytest.mark.parametrize("kind", [REFRACTOR, SCT, HUBBLE])
def test_view_eyepiece_and_reset_stay_in_sync(application, kind):
    dialog = TelescopeDialog(None, kind)
    dialog.show()
    application.processEvents()
    control = dialog.eyepiece_control
    assert dialog.width() < 1150 and dialog.height() < 700
    initial = dialog.sketch.grab().toImage()
    select(control.view, EYEPIECE_VIEW)
    assert control.eyepiece.currentData() == "plossl:25"
    assert "×" in control.eyepiece.currentText()
    if kind == HUBBLE:
        assert "2304×" in control.eyepiece.currentText()
    select(control.view, EYE_VIEW)
    assert dialog.sketch.grab().toImage() != initial
    select(control.eyepiece, "custom:kellner")
    assert control.custom.isVisible()
    previous = dialog.values["Magnification"].text()
    control.custom.setValue(12)
    assert dialog.values["Magnification"].text() != previous
    assert control.values()["eyepiece"] == "kellner"
    select(control.eyepiece, "none")
    assert control.view.currentData() == FOCAL_PLANE_VIEW
    select(control.eyepiece, "erfle:10")
    assert control.view.currentData() == EYE_VIEW  # the view last chosen
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Reset).click()
    assert control.eyepiece.currentData() == "none"
    assert dialog.sketch.grab().toImage() == initial
    dialog.close()


def test_the_dialog_gives_the_eyepiece_as_inputs_and_shows_warnings(application):
    dialog = TelescopeDialog(None, REFRACTOR)
    dialog.show()
    control = dialog.eyepiece_control
    select(control.eyepiece, "kellner:40")
    values = dialog.input_values()
    assert values["eyepiece"] == "kellner" and values["eyepiece_focal_length_mm"] == 40.0
    assert values["eyepiece_view"] == "eyepiece" and values["eyepiece_barrel"] == "1.25 inch"
    assert dialog.values["Exit pupil"].text().endswith(" mm")
    assert dialog.values["Magnification"].text().endswith("×")
    # An f/7 telescope of 4 in aperture: the 40 mm eyepiece's exit pupil is 4 in / 17.9 = 5.7 mm.
    select(control.eyepiece, "custom:plossl")
    control.custom.setValue(60.0)
    dialog.aperture.setValue(12.0)
    assert control.results.styleSheet() != ""  # in the warning colour
    assert "exit pupil" in control.results.text()
    dialog.close()


def test_the_custom_box_moves_nothing_when_it_appears(application):
    dialog = TelescopeDialog(None, REFRACTOR)
    dialog.show()
    application.processEvents()
    control = dialog.eyepiece_control
    widgets = [control.eyepiece, control.view, control.barrel, control.results, dialog.sketch]
    before = [widget.mapTo(dialog, widget.rect().topLeft()) for widget in widgets]
    size = dialog.size()
    select(control.eyepiece, "custom:erfle")
    application.processEvents()
    assert control.custom.isVisible()
    assert [w.mapTo(dialog, w.rect().topLeft()) for w in widgets] == before
    assert dialog.size() == size
    select(control.eyepiece, "plossl:6")
    application.processEvents()
    assert not control.custom.isVisible()
    assert [w.mapTo(dialog, w.rect().topLeft()) for w in widgets] == before
    dialog.close()


def test_changing_the_objective_type_moves_nothing_outside_the_table(application):
    """The prescription grid has room for the widest type, and keeps the room of the triplet's
    third row: no other widget moves, and the dialog keeps its size (review, 2026-12-19)."""
    dialog = TelescopeDialog(None, REFRACTOR)
    dialog.show()
    application.processEvents()
    table = {label for row in dialog.elements for label in row}
    others = [
        widget
        for widget in dialog.findChildren(QWidget)
        if widget.isVisible() and widget not in table
    ]
    assert len(others) > 10

    def positions():
        return [(w.mapTo(dialog, w.rect().topLeft()), w.size()) for w in others]

    before, size = positions(), dialog.size()
    for objective in (TRIPLET_OBJECTIVE, ED_DOUBLET, "achromat"):
        select(dialog.objective, objective)
        application.processEvents()
        assert positions() == before
        assert dialog.size() == size
    dialog.close()


def test_telescope_specific_controls_update_the_section(application):
    refractor = TelescopeDialog(None, REFRACTOR)
    select(refractor.objective, TRIPLET_OBJECTIVE)
    assert refractor.ratio.value() == 7
    assert (refractor.aperture.minimum(), refractor.aperture.maximum()) == (2, 12)
    sct = TelescopeDialog(None, SCT)
    assert (sct.aperture.minimum(), sct.aperture.maximum()) == (5, 18)
    select(sct.secondary, FLAT_SAME_PRIMARY)
    assert "inside the tube" in sct.detail.text() and "inside the tube" in sct.notice.text()
    select(sct.secondary, FLAT_SLOWER_PRIMARY)
    assert "f/3.8" in sct.detail.text() and sct.notice.text() == ""
    hubble = TelescopeDialog(None, HUBBLE)
    original = hubble.sketch.grab().toImage()
    select(hubble.mirror, "corrected")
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
        **NO_EYEPIECE_INPUTS,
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


def test_the_sct_dialog_shows_the_designed_telescope(application):
    """#421: the prescription and focal length are the design's and follow the inputs; a flat
    secondary on the same primary is shown with its focus inside the tube, and may still be
    placed."""
    dialog = TelescopeDialog(None, SCT)
    dialog.show()
    application.processEvents()
    assert dialog.input_values() == {
        "aperture_in": 8.0,
        "primary_ratio": 2.0,
        "focal_ratio": 10.0,
        "back_focus_mm": 150.0,
        "field_mm": 18.0,
        "corrector": "asphere",
        "secondary": "convex",
        **NO_EYEPIECE_INPUTS,
    }
    assert dialog.values["Focal length"].text() == "2032 mm"
    assert [row[0].text() for row in dialog.elements] == ["Corrector", "Primary", "Secondary"]
    assert dialog.elements[2][1].text() == "Convex sphere"
    assert "A₄" in dialog.asphere.text()
    dialog.aperture.setValue(11.0)
    assert dialog.values["Focal length"].text() == "2794 mm"
    select(dialog.corrector, FLAT_PLATE)
    assert "flat both sides" in dialog.asphere.text()
    select(dialog.secondary, FLAT_SAME_PRIMARY)
    assert dialog.elements[2][1].text() == "Flat"
    assert dialog.ok_button.isEnabled()
    dialog.ratio.setValue(4.0)
    dialog.primary.setValue(5.0)  # slower than the system: no telescope
    assert not dialog.ok_button.isEnabled() and "slower than the primary" in dialog.notice.text()
    dialog.close()


def test_the_sct_menu_entry_puts_the_telescope_on_the_bench(application, monkeypatch):
    window = MainWindow(OpticalModel(empty=True))
    window.resize(1150, 800)
    window.show()
    application.processEvents()

    def choose_a_flat_secondary(dialog):
        select(dialog.secondary, FLAT_SLOWER_PRIMARY)
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TelescopeDialog, "exec", choose_a_flat_secondary)
    menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Instruments")
    next(a for a in menu.actions() if a.text() == "Schmidt-Cassegrain telescope…").trigger()
    window.recompute_and_redraw()
    state = window.model.state
    assert [type(element) for element in state.elements] == [
        PlacedLens,
        PlacedObstruction,
        PlacedObstruction,  # the primary's hole (#456)
        PlacedMirror,
        PlacedMirror,
        PlacedAperture,  # the light back through the hole
    ]
    assert state.elements[4].radius_mm is None and state.elements[4].incidence_deg == 0.0
    [instrument] = state.instruments.values()
    assert instrument.inputs["secondary"] == FLAT_SLOWER_PRIMARY
    settings = window.context_bar.instrument_settings
    application.processEvents()
    assert settings.inputs_in_dialog and settings.inputs_button.isVisible()

    def back_to_convex(dialog):
        assert dialog.input_values()["secondary"] == FLAT_SLOWER_PRIMARY  # opens with its inputs
        select(dialog.secondary, "convex")
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TelescopeDialog, "exec", back_to_convex)
    settings.inputs_button.click()
    assert window.model.state.elements[4].radius_mm < 0  # the secondary
    window.close()


def test_the_hubble_dialog_shows_the_telescope_and_both_mirrors(application):
    """#422: the Mirror input, the figures of the telescope designed (f/24, 57.6 m), the
    prescription with the conic constants, and the shared eyepiece control."""
    dialog = TelescopeDialog(None, HUBBLE)
    dialog.show()
    application.processEvents()
    assert dialog.input_values() == {"mirror": "original", **NO_EYEPIECE_INPUTS}
    assert dialog.windowTitle() == HUBBLE
    assert [box.currentText() for box in (dialog.mirror,)] == ["Original (as flown)"]
    assert dialog.values["Aperture"].text() == "2400 mm"
    assert dialog.values["Focal ratio"].text() == "f/24"
    assert dialog.values["Focal length"].text() == "57612 mm"
    assert [row[0].text() for row in dialog.elements] == ["Primary", "Secondary"]
    assert dialog.elements[0][2].text() == "-1.0132360"
    assert "Failure Report" in dialog.asphere.text()
    assert "spherical aberration" in dialog.detail.text()
    select(dialog.mirror, "corrected")
    assert dialog.elements[0][2].text() == "-1.0022985"
    assert "intended figure" in dialog.detail.text()
    assert dialog.ok_button.isEnabled()
    select(dialog.eyepiece_control.eyepiece, "plossl:25")
    assert dialog.values["Magnification"].text() == "2304×"
    assert dialog.input_values()["mirror"] == "corrected"
    dialog.close()


def test_the_hubble_menu_entry_puts_the_telescope_on_the_bench(application, monkeypatch):
    window = MainWindow(OpticalModel(empty=True))
    window.resize(1150, 800)
    window.show()
    application.processEvents()

    def choose_the_corrected_mirror(dialog):
        select(dialog.mirror, "corrected")
        select(dialog.eyepiece_control.eyepiece, "plossl:25")
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TelescopeDialog, "exec", choose_the_corrected_mirror)
    menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Instruments")
    next(a for a in menu.actions() if a.text() == HUBBLE + "…").trigger()
    window.recompute_and_redraw()
    state = window.model.state
    assert [type(element) for element in state.elements[:5]] == [
        PlacedObstruction,
        PlacedObstruction,
        PlacedMirror,
        PlacedMirror,
        PlacedAperture,
    ]
    assert state.elements[2].conic == pytest.approx(-1.0022985) and state.elements[2].is_stop
    [instrument] = state.instruments.values()
    assert instrument.kind == "hubble"
    assert instrument.inputs["mirror"] == "corrected"
    assert instrument.inputs["eyepiece"] == "plossl"
    settings = window.context_bar.instrument_settings
    application.processEvents()
    assert settings.inputs_in_dialog and settings.inputs_button.isVisible()

    def back_to_the_original(dialog):
        assert dialog.input_values()["mirror"] == "corrected"  # opens with its inputs
        select(dialog.mirror, "original")
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TelescopeDialog, "exec", back_to_the_original)
    settings.inputs_button.click()
    assert window.model.state.elements[2].conic == pytest.approx(-1.013236)
    window.close()
