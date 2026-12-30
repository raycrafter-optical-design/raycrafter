"""GUI tests: a bought beam expander from the Instruments menu, onto the bench there is (#628)."""

import pytest
from PyQt6.QtWidgets import QDialog

from raycrafter.core.instruments import instrument_of
from raycrafter.gui.instrument_actions import InstrumentDialog
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis


@pytest.fixture
def window(application, monkeypatch):
    """A window on a bench with a lens, whose dialogs are accepted as they open (once each: a dialog
    that comes back for ever would hang the test)."""
    opened = []

    def accept_once(dialog):
        opened.append(dialog)
        assert len(opened) == 1, "the dialog opened again"
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InstrumentDialog, "exec", accept_once)
    window = MainWindow(act508_model())
    window.resize(1400, 900)
    window.show()
    application.processEvents()
    yield window
    window.close()


def choose_from_menu(window: MainWindow) -> None:
    menu = next(
        action.menu() for action in window.menuBar().actions() if action.text() == "Instruments"
    )
    next(each for each in menu.actions() if each.text() == "Beam expander…").trigger()


def test_a_click_puts_it_on_the_bench_there_is_with_its_own_beam(window, modal_messages):
    model = window.model
    model.set_field_value(0, "wavelength_nm", 780.0)
    lens, before = model.state.elements[0], len(model.state.elements)

    choose_from_menu(window)
    assert not modal_messages
    assert len(model.state.elements) == before  # it follows the pointer
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, lens.back_z + 60.0)))
    window.recompute_and_redraw()

    state = window.model.state
    assert len(state.elements) == before + 2
    assert state.elements[0] is lens
    assert state.fields[0].wavelength_nm == 780.0
    assert instrument_of(state, 1).inputs["part"] == "GBE02-B"
    assert window.instruments.selected_index() == 1  # its Part and Focus are on the bar


def test_a_beam_it_is_not_made_for_is_said_in_a_message(window, modal_messages):
    window.model.set_field_value(0, "wavelength_nm", 555.0)
    before = len(window.model.state.elements)
    choose_from_menu(window)
    ((_title, text),) = modal_messages
    assert "GBE02-B is known only from 620 to 1070 nm, and a beam is at 555 nm" in text
    assert window.side_view.placement is None
    assert len(window.model.state.elements) == before
