"""GUI tests: the y/z and Fold pills in the side view's corner (#498)."""

import pytest
from PyQt6.QtCore import QRectF, QSizeF
from PyQt6.QtWidgets import QDialog

from raycrafter import Bench
from raycrafter.core import hubble, newtonian, sct
from raycrafter.core.model import OpticalModel
from raycrafter.core.section_view import X_SECTION, Y_SECTION
from raycrafter.gui.instrument_actions import InstrumentDialog
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.telescope_dialogs import TelescopeDialog
from tests.act508 import act508_model
from tests.test_integration.gui.test_cylinder_gui import cylinder_model
from tests.test_integration.gui.test_fold_mirrors import window_with_a_placed_mirror


@pytest.fixture(autouse=True)
def accept_dialogs(monkeypatch):
    """The inputs dialogs are accepted as they open, with their boxes at their defaults."""
    for dialog in (InstrumentDialog, TelescopeDialog):
        monkeypatch.setattr(dialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)


def shown(window: MainWindow, application) -> MainWindow:
    window.show()
    application.processEvents()
    window.recompute_and_redraw()
    application.processEvents()
    return window


def test_fold_pill_is_there_only_with_fold_mirrors(application):
    window = shown(MainWindow(act508_model()), application)
    buttons = window.view_buttons
    assert not buttons.fold_button.isVisible()
    assert not hasattr(window.side_view, "axis_glyph")
    window.close()

    window = window_with_a_placed_mirror(application)
    application.processEvents()
    buttons = window.view_buttons
    assert buttons.fold_button.isVisible() and buttons.fold_button.text() == "Fold"
    window.delete_element(1)
    window.recompute_and_redraw()
    assert not buttons.fold_button.isVisible()
    window.close()


@pytest.mark.parametrize("width_px", [1070, 1150, 1300])
def test_the_pills_cover_no_gaps_label(application, width_px):
    """The Fold pill lay over the label of the last gap but one. In a window narrower than these
    there may be no free place left for a label."""
    bench = Bench(empty=True)
    for front_z_mm in (60.0, 440.0, 470.0):
        bench.add_lens("LB1471", front_z_mm=front_z_mm)
    bench.add_mirror(z_mm=150.0)
    window = MainWindow(bench._tools.model)
    window.resize(width_px, 850)
    shown(window, application)
    view, buttons = window.side_view, window.view_buttons
    assert buttons.fold_button.isVisible()
    pills = [
        QRectF(view.mapToScene(view.mapFrom(buttons.stack, pill.pos())), QSizeF(pill.size()))
        for pill in (buttons.fold_button, buttons.fit_button, buttons.section_button)
    ]
    labels = [label for label in view.gap_dimensions.labels if label.isVisible()]
    assert len(labels) >= 4
    for label in labels:
        assert not any(label.sceneBoundingRect().intersects(pill) for pill in pills)
    window.close()


def test_fold_pill_and_menu_item_stay_in_step(application):
    window = window_with_a_placed_mirror(application)
    buttons = window.view_buttons
    buttons.fold_button.click()
    window.recompute_and_redraw()
    assert window.folded.is_shown() and window.folded.action.isChecked()
    assert buttons.fold_button.text() == "Unfold"
    assert not buttons.fit_button.isEnabled() and buttons.fit_button.text() == "1:1"

    window.folded.action.setChecked(False)  # from the menu
    assert buttons.fold_button.text() == "Fold" and not window.folded.is_shown()
    window.close()


def test_y_z_pill_names_the_section_and_switches(application):
    window = shown(MainWindow(cylinder_model()), application)
    pill = window.side_view.section_switch.button
    assert pill.isEnabled() and pill.text() == "y/z"
    pill.click()
    application.processEvents()
    assert window.side_view.section == X_SECTION and pill.text() == "x/z"
    pill.click()
    assert window.side_view.section == Y_SECTION and pill.text() == "y/z"
    window.close()


def test_y_z_pill_is_greyed_while_folded_out_of_the_other_section(application):
    window = window_with_a_placed_mirror(application)  # it turns the light up
    pill = window.side_view.section_switch.button
    assert pill.isEnabled()
    pill.click()
    window.recompute_and_redraw()
    assert window.side_view.section == X_SECTION
    window.view_buttons.fold_button.click()
    window.recompute_and_redraw()
    assert window.side_view.section == Y_SECTION  # the one that can be drawn folded
    assert not pill.isEnabled() and pill.isVisible()  # still there over the folded view
    assert pill.toolTip() == "Folds out of x/z"
    window.view_buttons.fold_button.click()
    assert pill.isEnabled() and window.side_view.section == X_SECTION  # as before folding
    window.close()


def test_unfolding_goes_back_to_the_section_shown_before_folding(application):
    """Also after the fold was turned from one plane into the other while folded."""
    window = window_with_a_placed_mirror(application)
    switch = window.side_view.section_switch
    mirror = window.model.state.elements[1]
    for turn_deg, section in ((90.0, Y_SECTION), (0.0, X_SECTION), (90.0, Y_SECTION)):
        mirror.turn_deg = turn_deg
        switch.refresh(window.model.state, folded=True)
        assert switch.section == section
    mirror.turn_deg = 0.0
    switch.refresh(window.model.state, folded=True)
    assert switch.refresh(window.model.state, folded=False)
    assert switch.section == Y_SECTION and switch.button.isEnabled()
    window.close()


def test_the_fold_pill_appearing_moves_nothing_else(application):
    window = shown(MainWindow(act508_model()), application)
    buttons = window.view_buttons
    pill = window.side_view.section_switch.button
    others = [widget.geometry() for widget in (pill, window.side_view, window.field_editor)]

    window.model.add_mirror()  # a fold mirror: Fold pops in
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    application.processEvents()
    assert buttons.fold_button.isVisible()
    assert buttons.fold_button.geometry().right() < pill.geometry().left()
    assert [pill.geometry(), window.side_view.geometry(), window.field_editor.geometry()] == [
        others[0],
        others[1],
        others[2],
    ]
    window.close()


@pytest.mark.parametrize("kind", [newtonian.KIND, sct.KIND, hubble.KIND])
def test_the_telescopes_open_folded(application, kind):
    window = shown(MainWindow(OpticalModel(empty=True)), application)
    window.instruments.add(kind)
    window.recompute_and_redraw()
    assert window.folded.is_shown()
    assert window.view_buttons.fold_button.text() == "Unfold"
    window.close()
