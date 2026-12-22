"""GUI tests: the y/z and Fold pills in the side view's corner (#498)."""

import pytest
from PyQt6.QtWidgets import QDialog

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


def test_fold_pill_and_menu_item_stay_in_step(application):
    window = window_with_a_placed_mirror(application)
    buttons = window.view_buttons
    buttons.fold_button.click()
    window.recompute_and_redraw()
    assert window.folded.is_shown() and window.folded.action.isChecked()
    assert buttons.fold_button.text() == "Unfold"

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


def test_y_z_pill_is_greyed_where_x_z_is_not_drawn_and_while_folded(application):
    window = window_with_a_placed_mirror(application)
    pill = window.side_view.section_switch.button
    assert not pill.isEnabled()
    window.view_buttons.fold_button.click()
    window.recompute_and_redraw()
    assert not pill.isEnabled() and pill.isVisible()  # still there over the folded view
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
