"""GUI tests: the Instruments menu and a live instrument's context bar page (#377)."""

from dataclasses import replace

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog, QMessageBox

from raycrafter.core import galvo_pair, newtonian, relay_4f, scanner_relay, user_parts
from raycrafter.core.analysis import trace_fast
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.instruments import instrument_id, instrument_results
from raycrafter.core.model import OpticalModel
from raycrafter.gui import file_actions
from raycrafter.gui.bench_viewer import assembly_text
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.custom_part_actions import ASSEMBLY
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.element_menu import build_element_menu
from raycrafter.gui.instrument_actions import InstrumentDialog
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis

NARROW_SCREEN_PX = 1150


@pytest.fixture
def accept_dialogs(monkeypatch):
    """The inputs dialog is accepted as it opens, with its boxes at their defaults."""
    monkeypatch.setattr(InstrumentDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)


def results_text(window: MainWindow) -> str:
    """The results of the selected instrument (else the first), as its dialog lists them; the
    window shows only their warnings, above the side view (#459)."""
    state = window.model.state
    index = window.instruments.selected_index()
    if index is None:
        index = next(i for i in range(len(state.elements)) if instrument_id(state, i) is not None)
    return ", ".join(result.text() for result in instrument_results(state, index))


def caption_text(window: MainWindow) -> str:
    """The warnings above the side view."""
    return window.side_view.instrument_caption.text


def window_with_relay(application) -> MainWindow:
    """A window on a saved design, then a new 4f relay, as a menu entry would."""
    window = MainWindow(act508_model())
    window.resize(NARROW_SCREEN_PX, 800)
    window.show()
    application.processEvents()
    window.instruments.add(relay_4f.KIND)
    window.recompute_and_redraw()
    return window


def test_the_menu_has_no_4f_relay(application):
    window = MainWindow(act508_model())
    menu = next(
        action.menu() for action in window.menuBar().actions() if action.text() == "Instruments"
    )
    texts = [action.text() for action in menu.actions()]
    assert "Newtonian telescope…" in texts and "4f relay…" not in texts
    window.close()


def test_placing_a_relay_and_selecting_it_shows_its_inputs(application, accept_dialogs):
    window = window_with_relay(application)
    bar, model = window.context_bar, window.model
    assert len(model.state.instruments) == 1
    assert window.side_view.selected_index == 0
    assert bar.pages.currentWidget() is bar.instrument_page.parentWidget()
    settings = bar.instrument_settings
    assert settings.title_label.text() == "4f relay"
    assert settings.input_values() == {"f1_mm": 100.0, "f2_mm": 100.0, "diameter_mm": 25.4}
    assert results_text(window) == "M = -1, length = 400 mm"
    application.processEvents()
    assert window.design_bar.isVisible()  # the page fits a small laptop's bar
    window.close()


def test_rebuild_is_one_undo_step(application, accept_dialogs):
    window = window_with_relay(application)
    model, settings = window.model, window.context_bar.instrument_settings
    window.recompute_and_redraw()  # the placing is its own undo step

    settings.boxes["f2_mm"].setValue(250.0)
    settings.rebuild_button.click()
    window.recompute_and_redraw()
    first, second = model.state.elements[0:2]
    assert second.z - first.z == pytest.approx(350.0)
    assert window.side_view.selected_index == 0  # still selected, its page up to date
    assert results_text(window) == "M = -2.5, length = 700 mm"

    window.undo()
    first, second = model.state.elements[0:2]
    assert second.z - first.z == pytest.approx(200.0)
    window.redo()
    assert model.state.elements[1].paraxial_focal_length_mm == 250.0
    window.close()


def test_editing_one_of_its_elements_is_refused_with_the_reason(application, accept_dialogs):
    window = window_with_relay(application)
    window.delete_element(1)
    assert len(window.model.state.elements) == 2
    assert "Detach" in window.statusBar().currentMessage()
    window.close()


def test_detach_shows_the_elements_own_settings_and_frees_them(application, accept_dialogs):
    window = window_with_relay(application)
    bar = window.context_bar
    bar.instrument_settings.detach_button.click()
    assert window.model.state.instruments == {}
    assert bar.pages.currentWidget() is bar.paraxial_page.parentWidget()
    window.delete_element(1)
    assert len(window.model.state.elements) == 1
    window.close()


def test_the_element_menu_offers_detach_and_remove_and_no_edits(application, accept_dialogs):
    window = window_with_relay(application)
    texts = [action.text() for action in build_element_menu(window, 1).actions()]
    assert "Detach instrument" in texts and "Remove instrument" in texts
    assert not any(text.startswith(("Delete", "Flip", "Split")) for text in texts)
    remove = next(
        action
        for action in build_element_menu(window, 1).actions()
        if action.text() == "Remove instrument"
    )
    remove.trigger()
    assert window.model.state.elements == [] and window.model.state.instruments == {}
    window.close()


@pytest.mark.parametrize(
    ("answer", "replaced"),
    [(QMessageBox.StandardButton.Discard, True), (QMessageBox.StandardButton.Cancel, False)],
)
def test_it_starts_a_new_design_asking_about_unsaved_changes(
    application, accept_dialogs, monkeypatch, answer, replaced
):
    window = window_with_relay(application)
    model = window.model
    assert model.has_unsaved_changes()  # an instrument's design has not been saved
    questions = []

    def reply(*_args):
        questions.append(True)
        return answer

    monkeypatch.setattr(file_actions, "_ask_to_save", reply)
    window.instruments.add(newtonian.KIND)
    window.recompute_and_redraw()
    assert questions == [True]
    kinds = [instrument.kind for instrument in model.state.instruments.values()]
    assert kinds == (["newtonian"] if replaced else ["relay_4f"])
    assert len(model.state.elements) == (3 if replaced else 2)
    monkeypatch.setattr(
        file_actions, "_ask_to_save", lambda *_args: QMessageBox.StandardButton.Discard
    )
    window.close()


def test_saving_first_keeps_the_old_design_and_clears_the_bench(
    application, accept_dialogs, monkeypatch, tmp_path
):
    window = window_with_relay(application)
    path = tmp_path / "relay.raycrafter"
    window.model.save_project(path)
    window.model.add_field()  # unsaved again
    monkeypatch.setattr(
        file_actions, "_ask_to_save", lambda *_args: QMessageBox.StandardButton.Save
    )
    window.instruments.add(newtonian.KIND)
    saved = OpticalModel(empty=True)
    saved.load_project(path)
    assert [instrument.kind for instrument in saved.state.instruments.values()] == ["relay_4f"]
    assert len(saved.state.fields) == 2
    assert len(window.model.state.elements) == 3 and window.model.project_path is None
    monkeypatch.setattr(
        file_actions, "_ask_to_save", lambda *_args: QMessageBox.StandardButton.Discard
    )
    window.close()


# ------------------------------------------------------------------ the Newtonian (#369)


def window_with_newtonian(application) -> MainWindow:
    """A window with an empty bench and a Newtonian placed from the Instruments menu."""
    window = MainWindow(OpticalModel(empty=True))
    window.resize(NARROW_SCREEN_PX, 800)
    window.show()
    application.processEvents()
    menu = next(
        action.menu() for action in window.menuBar().actions() if action.text() == "Instruments"
    )
    [action] = [action for action in menu.actions() if action.text() == "Newtonian telescope…"]
    action.trigger()
    window.recompute_and_redraw()
    return window


def test_the_newtonian_dialog_fits_and_shows_auto_l(application):
    dialog = InstrumentDialog(None, newtonian.KIND)
    size = dialog.sizeHint()
    assert size.width() < NARROW_SCREEN_PX and size.height() < 700
    assert dialog.boxes["diagonal_to_focus_mm"].text() == "auto"
    assert dialog.input_values()["diagonal_to_focus_mm"] == 0.0


def test_the_newtonian_dialog_summary_follows_the_numbers(application):
    """#444: what the inputs make, in place of a description, without moving the boxes."""
    dialog = InstrumentDialog(None, newtonian.KIND)
    dialog.show()
    application.processEvents()
    assert "Focal length 1000 mm" in dialog.heading.text()
    preview = dialog.preview
    assert preview.section.isVisible()
    assert preview.x() > dialog.boxes["focal_ratio"].geometry().right()
    initial = preview.section.grab().toImage()
    assert preview.values[0].text() == "41.2 mm"
    before = dialog.boxes["focal_ratio"].geometry()
    dialog.boxes["focal_ratio"].setValue(6.0)
    assert "Focal length 1200 mm, f/6" in dialog.heading.text()
    assert preview.section.grab().toImage() != initial
    assert preview.values[0].text() != "41.2 mm"
    dialog.boxes["diagonal_to_focus_mm"].setValue(2000.0)
    assert "less than the focal length" in dialog.heading.text()
    application.processEvents()
    assert dialog.boxes["focal_ratio"].geometry() == before
    assert not dialog.ok_button.isEnabled() and not preview.section.isVisible()
    assert all(label.text() == "—" for label in preview.values)
    dialog.boxes["diagonal_to_focus_mm"].setValue(0)
    application.processEvents()
    assert dialog.ok_button.isEnabled() and preview.section.isVisible()
    assert dialog.boxes["focal_ratio"].geometry() == before
    dialog.close()


def test_the_newtonian_page_has_its_inputs_in_a_dialog_and_fits(application, accept_dialogs):
    window = window_with_newtonian(application)
    bar, model = window.context_bar, window.model
    assert [type(element).__name__ for element in model.state.elements] == [
        "PlacedObstruction",
        "PlacedMirror",
        "PlacedMirror",
    ]
    assert bar.pages.currentWidget() is bar.instrument_page.parentWidget()
    settings = bar.instrument_settings
    assert settings.inputs_in_dialog and settings.boxes == {}
    assert results_text(window).startswith("diagonal = 41.23 mm, obstruction = 20.61 %")
    application.processEvents()
    assert settings.inputs_button.isVisible()
    assert window.design_bar.isVisible()  # the page fits a small laptop's bar
    assert window.width() <= NARROW_SCREEN_PX
    window.close()


def test_the_newtonian_inputs_dialog_rebuilds_it(application, accept_dialogs, monkeypatch):
    window = window_with_newtonian(application)
    model, settings = window.model, window.context_bar.instrument_settings
    window.recompute_and_redraw()  # the placing is its own undo step
    shown_values = {}

    def accept_with_f6(dialog):
        shown_values.update(dialog.input_values())
        dialog.boxes["focal_ratio"].setValue(6.0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InstrumentDialog, "exec", accept_with_f6)
    settings.inputs_button.click()
    assert shown_values["focal_ratio"] == 5.0  # it opened with the instrument's inputs
    primary = model.state.elements[1]
    assert primary.radius_mm == pytest.approx(2400.0)
    assert window.side_view.selected_index is not None
    assert "focal length = 1200 mm" in results_text(window)
    window.recompute_and_redraw()
    window.undo()
    assert model.state.elements[1].radius_mm == pytest.approx(2000.0)
    window.close()


def test_the_newtonian_dialog_has_the_shared_eyepiece_control(application):
    """#419: None first, then the generated eyepieces with their magnification; no raw boxes."""
    dialog = InstrumentDialog(None, newtonian.KIND)
    dialog.show()
    application.processEvents()
    control = dialog.eyepiece_control
    assert not {"eyepiece", "eyepiece_view", "eyepiece_focal_length_mm"} & set(dialog.boxes)
    texts = [control.eyepiece.itemText(row) for row in range(control.eyepiece.count())]
    assert texts[0] == "None (focal plane)"
    assert "25 mm Plössl, 40×" in texts  # a 1000 mm Newtonian
    assert any(text.startswith("Custom Erfle") for text in texts)
    assert control.view.currentData() == "focal_plane"
    assert dialog.input_values()["eyepiece"] == "none"
    other = [dialog.boxes["focal_ratio"], control.view, control.eyepiece]
    before = [widget.mapTo(dialog, widget.rect().topLeft()) for widget in other]
    control.eyepiece.setCurrentIndex(control.eyepiece.findData("custom:plossl"))
    application.processEvents()
    assert [w.mapTo(dialog, w.rect().topLeft()) for w in other] == before
    control.custom.setValue(60.0)
    assert dialog.input_values()["eyepiece_focal_length_mm"] == 60.0
    # An f/5 200 mm Newtonian with a 60 mm eyepiece: exit pupil 12 mm, over the eye's 7 mm.
    assert control.results.styleSheet() != "" and "exit pupil" in control.results.text()
    dialog.close()


def test_choosing_an_eyepiece_rebuilds_the_newtonian_as_one_undo_step(
    application, accept_dialogs, monkeypatch
):
    window = window_with_newtonian(application)
    model, settings = window.model, window.context_bar.instrument_settings
    window.recompute_and_redraw()
    before = len(model.state.elements)

    def choose_a_plossl_and_the_eye(dialog):
        control = dialog.eyepiece_control
        control.eyepiece.setCurrentIndex(control.eyepiece.findData("plossl:25"))
        control.view.setCurrentIndex(control.view.findData("eye"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InstrumentDialog, "exec", choose_a_plossl_and_the_eye)
    settings.inputs_button.click()
    window.recompute_and_redraw()
    names = [getattr(element, "part_number", "") for element in model.state.elements]
    assert len(model.state.elements) > before
    assert "25 mm Plössl eyepiece" in names and "Eye" in names
    text = results_text(window)
    assert "magnification = 40" in text and "true field" in text and "exit pupil" in text
    assert window.side_view.element_graphics  # the eyepiece and the eye are drawn
    window.undo()
    assert len(model.state.elements) == before
    window.close()


def test_the_bar_switches_the_newtonian_s_eyepiece_and_view(application, accept_dialogs):
    """#459: the eyepiece and the view on the bar; each choice is one undo step, moves nothing
    on the page and brings the edge field with it."""
    window = window_with_newtonian(application)
    model, settings = window.model, window.context_bar.instrument_settings
    window.recompute_and_redraw()
    application.processEvents()
    bar = settings.eyepiece_bar
    assert bar is not None and bar.isVisible()
    assert window.design_bar.isVisible() and window.width() <= NARROW_SCREEN_PX
    assert bar.eyepiece.currentData() == "none" and bar.view.currentData() == "focal_plane"
    texts = [bar.eyepiece.itemText(row) for row in range(bar.eyepiece.count())]
    assert texts[0] == "None (focal plane)" and "25 mm Plössl, 40×" in texts
    others = [settings.title_label, settings.inputs_button, settings.detach_button]
    before = [widget.mapTo(settings, widget.rect().topLeft()) for widget in others]
    edge_before = max(light.angle_deg for light in model.state.fields)
    elements_before = len(model.state.elements)

    bar.eyepiece.setCurrentIndex(bar.eyepiece.findData("plossl:10"))
    window.recompute_and_redraw()
    application.processEvents()
    names = [getattr(element, "part_number", "") for element in model.state.elements]
    assert "10 mm Plössl eyepiece" in names
    assert bar.view.currentData() == "eyepiece"  # the eyepiece brings its view
    assert "magnification = 100" in results_text(window)
    assert max(light.angle_deg for light in model.state.fields) < edge_before
    assert [widget.mapTo(settings, widget.rect().topLeft()) for widget in others] == before

    bar.view.setCurrentIndex(bar.view.findData("eye"))
    window.recompute_and_redraw()
    assert "Eye" in [getattr(element, "part_number", "") for element in model.state.elements]
    assert bar.eyepiece.currentData() == "plossl:10"

    bar.view.setCurrentIndex(bar.view.findData("focal_plane"))  # takes the eyepiece out
    window.recompute_and_redraw()
    assert len(model.state.elements) == elements_before
    assert bar.eyepiece.currentData() == "none"
    window.undo()
    window.undo()
    instrument = next(iter(model.state.instruments.values()))
    assert instrument.inputs["eyepiece_view"] == "eyepiece"  # each choice was one step
    assert instrument.inputs["eyepiece"] == "plossl"
    window.close()


def test_the_bar_lists_a_custom_eyepiece_while_it_is_on(application, accept_dialogs):
    window = window_with_newtonian(application)
    index = window.instruments.selected_index()
    assert index is not None
    window.instruments.rebuild_selected(
        {"eyepiece": "erfle", "eyepiece_focal_length_mm": 18.0, "eyepiece_view": "eyepiece"}
    )
    bar = window.context_bar.instrument_settings.eyepiece_bar
    assert bar.eyepiece.currentText() == "18 mm Erfle, 55.6×"  # a 1000 mm Newtonian
    count = bar.eyepiece.count()
    bar.eyepiece.setCurrentIndex(bar.eyepiece.findData("erfle:25"))
    assert bar.eyepiece.count() == count - 1  # gone once it is off
    assert bar.eyepiece.findData("erfle:18") < 0
    window.close()


def test_refused_inputs_reopen_the_dialog_with_the_users_values(
    application, accept_dialogs, monkeypatch
):
    window = window_with_newtonian(application)
    seen = []

    def give_too_wide_a_field_then_cancel(dialog):
        seen.append(dialog.input_values()["illuminated_field_mm"])
        if len(seen) == 1:
            dialog.boxes["illuminated_field_mm"].setValue(30.0)  # over the 27 mm field stop
            return QDialog.DialogCode.Accepted
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(InstrumentDialog, "exec", give_too_wide_a_field_then_cancel)
    window.context_bar.instrument_settings.inputs_button.click()
    assert seen == [12.7, 30.0]
    assert "field stops up to 27" in window.statusBar().currentMessage()
    assert window.model.state.instruments[1].inputs["illuminated_field_mm"] == 12.7
    window.close()


# ------------------------------------------------------------------ the scanner relay (#366)


def window_with_scanner_relay(application, title: str = "Scanner relay") -> MainWindow:
    """A window with an empty bench and a scanner relay (or the kind ``title``) placed from
    the Instruments menu."""
    window = MainWindow(OpticalModel(empty=True))
    window.resize(NARROW_SCREEN_PX, 800)
    window.show()
    application.processEvents()
    menu = next(
        action.menu() for action in window.menuBar().actions() if action.text() == "Instruments"
    )
    [action] = [action for action in menu.actions() if action.text() == f"{title}…"]
    action.trigger()
    window.recompute_and_redraw()
    return window


def test_the_scanner_relay_dialog_fits(application):
    dialog = InstrumentDialog(None, scanner_relay.KIND)
    size = dialog.sizeHint()
    assert size.width() < NARROW_SCREEN_PX and size.height() < 700
    assert dialog.input_values()["scanner_2_axis"] == "y"


def test_the_scanner_relay_page_fits_and_its_rebuild_makes_the_scan_fields(
    application, accept_dialogs, monkeypatch
):
    window = window_with_scanner_relay(application)
    bar, model = window.context_bar, window.model
    assert [type(element).__name__ for element in model.state.elements] == [
        "PlacedMirror",
        "PlacedLens",
        "PlacedLens",
        "PlacedMirror",
    ]
    assert len(model.state.fields) == 9  # the two scanners' 3 x 3 angles
    settings = bar.instrument_settings
    assert settings.inputs_in_dialog
    # The default 12 mm mirrors hold the 10 mm beam over the 5 degree scan: no warning (#405).
    assert results_text(window).startswith("beam × = 1, scan 1 at mirror 2 = 5 °")
    assert caption_text(window) == ""
    application.processEvents()
    assert settings.inputs_button.isVisible()
    assert window.design_bar.isVisible()  # the page fits a small laptop's bar
    assert window.width() <= NARROW_SCREEN_PX

    def accept_with_five_angles(dialog):
        dialog.boxes["scanner_1_angle_count"].setValue(5)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InstrumentDialog, "exec", accept_with_five_angles)
    settings.inputs_button.click()
    assert len(model.state.fields) == 11  # lines and corners (the default) of 5 x 3 angles
    window.recompute_and_redraw()
    window.close()


def test_the_newtonian_dialog_offers_the_coma_corrector(application, accept_dialogs, monkeypatch):
    """#411: a drop-down of none and the catalogue's correctors, labelled with their design
    focal ratio; choosing one rebuilds the telescope with it, and the page still fits."""
    dialog = InstrumentDialog(None, newtonian.KIND)
    box = dialog.boxes["coma_corrector"]
    assert isinstance(box, CurrentFirstComboBox)
    labels = [box.itemText(row) for row in range(box.count())]
    assert "ROSS-CC-F4, designed for f/4" in labels and "none" in labels
    assert box.fontMetrics().horizontalAdvance(labels[-1]) < box.width()
    size = dialog.sizeHint()
    assert size.width() < NARROW_SCREEN_PX and size.height() < 700

    window = window_with_newtonian(application)
    settings = window.context_bar.instrument_settings

    def choose_the_corrector(dialog):
        corrector_box = dialog.boxes["coma_corrector"]
        corrector_box.setCurrentIndex(corrector_box.findData("ROSS-CC-F4"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InstrumentDialog, "exec", choose_the_corrector)
    settings.inputs_button.click()
    assert window.model.state.elements[-1].part_number == "ROSS-CC-F4"
    assert results_text(window).startswith("corrector designed for f/4; mirror f/5, EFL = 990.9 mm")
    application.processEvents()
    assert window.context_bar.pages.isVisible()
    assert window.width() <= NARROW_SCREEN_PX
    window.close()


def test_the_results_warn_of_clipping_and_follow_the_beam(application, accept_dialogs):
    """#405: an element that clips the beam is named first, in the warning colour; the
    results are worked out again once a change of the beam has settled."""
    window = window_with_scanner_relay(application)
    model = window.model
    assert results_text(window).startswith("beam × = 1")
    assert caption_text(window) == ""

    model.state.fields = [replace(light, diameter_mm=14.0) for light in model.state.fields]
    window.update_slow_plots()
    assert results_text(window).startswith("mirror 1 clips the beam")  # wider than the 12 mm mirror
    assert caption_text(window).startswith("mirror 1 clips the beam")

    model.state.fields = [replace(light, diameter_mm=10.0) for light in model.state.fields]
    window.update_slow_plots()
    assert caption_text(window) == ""
    window.close()


def test_a_gap_inside_an_instrument_points_to_its_inputs(application, accept_dialogs):
    """#398: not "split it", which the instrument refuses."""
    window = window_with_relay(application)
    inner_gap = window.model.air_gaps()[0]
    reason = window.side_view.why_gap_is_fixed(inner_gap)
    assert reason.startswith("The gaps inside the 4f relay are set by its inputs")
    assert "Detach" in reason and "split" not in reason
    window.close()


def test_the_aberrations_panel_is_greyed_for_an_instruments_lens(application, accept_dialogs):
    """#398: its edits would be refused, so its controls are greyed, with a note, until the
    instrument is detached."""
    window = window_with_relay(application)
    aberrations = window.aberrations
    panel = aberrations.panel
    aberrations.open_for_element(0)
    application.processEvents()
    assert not panel.enabled_box.isEnabled()
    assert not panel.fill_button.isEnabled()
    assert panel.note_label.full_text == "Part of the 4f relay: Detach it to edit"

    window.instruments.detach(0)
    aberrations.open_for_element(0)
    assert panel.enabled_box.isEnabled()
    panel.enabled_box.setChecked(True)
    assert window.model.state.elements[0].aberrations is not None
    assert all(slider.isEnabled() for slider in panel.sliders.values())
    window.close()


@pytest.mark.parametrize("title", ["Scanner relay", "OAP scanner relay"])
def test_the_default_relays_place_with_no_warning(application, accept_dialogs, title):
    window = window_with_scanner_relay(application, title)
    assert results_text(window).startswith("beam × = 1")
    assert "clips" not in results_text(window)
    assert caption_text(window) == ""
    window.close()


def test_the_galvo_pair_places_from_the_menu_and_shows_the_y_mirror_and_walk(
    application, accept_dialogs, monkeypatch
):
    """#428: its six inputs are in the dialog, which fits; its results give the y mirror's width
    and length and the walk, with no warning for the default pair; a wider gap rebuilds a wider
    y mirror."""
    dialog = InstrumentDialog(None, galvo_pair.KIND)
    size = dialog.sizeHint()
    assert size.width() < NARROW_SCREEN_PX and size.height() < 700

    window = window_with_scanner_relay(application, "X-Y galvo pair")
    model, settings = window.model, window.context_bar.instrument_settings
    assert [element.turn_deg for element in model.state.elements] == [0.0, 90.0]
    assert settings.inputs_in_dialog
    assert results_text(window) == (
        "y mirror width = 15 mm, y mirror length = 18 mm, walk on y mirror = ±1.312 mm"
    )
    assert caption_text(window) == ""

    def accept_with_a_wider_gap(dialog):
        dialog.boxes["gap_mm"].setValue(30.0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InstrumentDialog, "exec", accept_with_a_wider_gap)
    settings.inputs_button.click()
    assert model.state.elements[1].z - model.state.elements[0].z == 30.0
    assert (model.state.elements[1].width_mm, model.state.elements[1].length_mm) == (17.5, 18.0)
    application.processEvents()
    assert window.width() <= NARROW_SCREEN_PX
    window.close()


# ------------------------------------------------------------------ user parts and the viewer (#398)


def test_a_relay_saved_as_a_user_part_is_placed_as_a_live_relay(
    application, accept_dialogs, monkeypatch, tmp_path
):
    window = window_with_relay(application)
    window.model.parts_folder = tmp_path
    window.instruments.settings.boxes["f2_mm"].setValue(150.0)
    window.instruments.settings.rebuild_button.click()
    monkeypatch.setattr(
        "raycrafter.gui.main_window.QInputDialog.getText", lambda *_args, **_kw: ("Relay", True)
    )
    window.save_as_user_part(1)
    window.close()

    window = MainWindow(OpticalModel(empty=True))
    window.model.parts_folder = tmp_path
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_ASSEMBLY].trigger()
    assert window.tools.custom_parts.part_labels(ASSEMBLY) == [
        ("Relay  (4f relay, 250.0 mm)", "Relay")
    ]
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 60.0)))
    model = window.model
    (instrument,) = model.state.instruments.values()
    assert instrument.inputs["f2_mm"] == 150.0
    assert window.tool_palette.current_tool() == Tool.MOVE
    assert window.context_bar.instrument_settings.title_label.text() == "Relay"  # selected, live
    window.recompute_and_redraw()  # the placing is its own undo step
    window.undo()
    assert model.state.elements == [] and model.state.instruments == {}
    window.redo()
    assert len(model.state.instruments) == 1
    window.close()


def test_unreadable_parts_are_counted_after_the_placing_hint_and_read_once(
    application, monkeypatch, tmp_path
):
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    model.add_instrument("relay_4f")
    for name in ("Broken 1", "Broken 2"):
        file_path = model.save_user_part(0, name)
        file_path.write_text(file_path.read_text().replace('"relay_4f"', '"periscope"'))
    model.save_user_part(0, "Relay")
    window = MainWindow(OpticalModel(empty=True))
    window.model.parts_folder = tmp_path
    readings = []
    load_parts = user_parts.load_parts
    monkeypatch.setattr(
        user_parts, "load_parts", lambda folder: readings.append(folder) or load_parts(folder)
    )
    window.tool_palette.tool_actions[Tool.ADD_ASSEMBLY].trigger()
    assert len(readings) == 1  # one reading for the list, the ghost and the problems
    message = window.statusBar().currentMessage()
    assert message.startswith("Click on the axis to place Relay.")
    assert "2 parts unreadable: Broken 1.raycrafter-part holds an instrument" in message
    assert message.count("cannot build") == 1  # only the first reason
    window.close()


def test_the_bench_viewer_shows_the_instrument_and_nothing_moves_when_it_goes(
    application, accept_dialogs
):
    window = window_with_relay(application)
    window.docked.show_view(DockedView.BENCH)
    application.processEvents()
    viewer = window.docked.bench_viewer
    rows = [viewer.element_section.child(index) for index in range(2)]
    instrument_id = window.model.state.elements[0].assembly_id
    assert f"in instrument 4f relay ({instrument_id})" in rows[0].text(3)

    def geometry():
        tree = viewer.tree
        return (
            [tree.columnWidth(column) for column in range(tree.columnCount())],
            [tree.visualItemRect(row) for row in rows],
            viewer.delete_button.geometry(),
            tree.geometry(),
        )

    before = geometry()
    window.instruments.detach(0)
    window.docked.refresh_bench()
    application.processEvents()
    assert f"in 4f relay ({instrument_id})" in rows[0].text(3)
    assert geometry() == before
    window.close()


def test_a_renamed_instrument_is_listed_with_its_kind():
    model = OpticalModel(empty=True)
    instrument_id = model.add_instrument("newtonian")
    model.rename_assembly(0, "My scope")
    assert assembly_text(model.state, instrument_id) == (
        f"in instrument My scope ({instrument_id}, Newtonian telescope)"
    )


# ------------------------------------------------------------------ the SCT's primary (#456)


def test_the_scts_primary_is_drawn_with_its_hole(application):
    """Straight and folded: the mirror's outline has a gap, and the obstruction that stands for
    the hole is not drawn as a body (the folded view once failed on its empty outline)."""
    model = OpticalModel(empty=True)
    model.add_instrument("sct", {})
    window = MainWindow(model)
    window.resize(NARROW_SCREEN_PX, 800)
    window.show()
    window.recompute_and_redraw()
    hole, primary = (window.side_view.element_graphics[index].shape for index in (2, 3))
    assert hole.outline.getData()[0] is None or len(hole.outline.getData()[0]) == 0
    heights = primary.outline.getData()[1]
    assert np.nanmin(np.abs(heights)) == pytest.approx(0.5 * model.state.elements[2].diameter_mm)

    trace = trace_fast(model.state)
    drawing = folded_drawing(model.state, trace.paths, trace.aperture_open_diameters_mm)
    window.folded.view.show_drawing(drawing, window.side_view)  # raised before
    window.close()


def test_only_warnings_are_above_the_side_view_and_their_row_moves_nothing(
    application, accept_dialogs
):
    """#459: the row above the plot holds the instruments' warnings alone, cut to the plot's
    width; it is kept while an instrument is on the bench, so a warning moves nothing, and goes
    with the last instrument."""
    window = window_with_scanner_relay(application)
    model, caption = window.model, window.side_view.instrument_caption
    view_box = window.side_view.getPlotItem().vb
    window.update_slow_plots()  # as once the placing has settled
    application.processEvents()
    assert caption.text == "" and caption.label.isVisible()
    geometry = view_box.sceneBoundingRect()

    model.state.fields = [replace(light, diameter_mm=14.0) for light in model.state.fields]
    window.update_slow_plots()
    application.processEvents()
    assert caption.text.startswith("mirror 1 clips the beam")
    assert "beam ×" not in caption.text  # its other results are in its dialog
    assert caption.label.toolTip() == caption.text
    assert caption.label.item.boundingRect().width() <= view_box.width()
    assert view_box.sceneBoundingRect() == geometry

    window.instruments.remove(0)
    window.update_slow_plots()
    application.processEvents()
    assert caption.text == "" and not caption.label.isVisible()
    window.close()


def test_a_dialog_with_no_summary_lists_the_results_live(application):
    """#459: the scanner relay's results are in its dialog, following its inputs."""
    dialog = InstrumentDialog(None, scanner_relay.KIND)
    assert dialog.results is not None
    assert dialog.results.text().startswith("beam × = 1\nscan 1 at mirror 2 = 5 °")
    dialog.boxes["f2_mm"].setValue(100.0)
    assert dialog.results.text().startswith("beam × = 2")
    dialog.close()
