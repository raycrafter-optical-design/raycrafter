"""The context bar's correction collar of the Cousa from its published lenses."""

import pytest

from raycrafter.core import correction_collar, examples
from raycrafter.core.model import OpticalModel
from raycrafter.gui.main_window import MainWindow

from .helpers import NARROW_SCREEN_PX

OBJECTIVE = 5  # in the example, behind its two galvo mirrors


@pytest.fixture
def window(application):
    model = OpticalModel()
    model.state = examples.two_photon_cousa()
    window = MainWindow(model)
    window.resize(NARROW_SCREEN_PX, 800)
    window.show()
    window.finish_pending_redraw()
    yield window
    window.close()


def select(window, application, index: int) -> None:
    window.tools.select_element(window.model.state.elements[index])
    application.processEvents()


def test_the_page_turns_the_collar_and_undo_turns_it_back(window, application):
    bar = window.context_bar
    settings = bar.collar_settings
    select(window, application, OBJECTIVE)
    assert bar.pages.currentWidget() is bar.collar_page.parentWidget()
    assert settings.glass_box.value() == 0.17
    assert settings.gap_box.value() == pytest.approx(5.622)

    settings.glass_box.setValue(0.5)
    window.finish_pending_redraw()
    lens = window.model.state.elements[OBJECTIVE]
    assert correction_collar.cover_glass_mm(lens) == 0.5
    assert settings.gap_box.value() == pytest.approx(5.770)

    settings.gap_box.setValue(5.45)  # past the mark for no glass
    window.finish_pending_redraw()
    assert settings.glass_box.value() < 0.0

    window.undo()
    window.finish_pending_redraw()
    lens = window.model.state.elements[OBJECTIVE]
    assert correction_collar.cover_glass_mm(lens) == 0.17
    select(window, application, OBJECTIVE)
    assert settings.glass_box.value() == 0.17


@pytest.mark.xfail(strict=True, reason="#599: the galvo example finds another collar setting")
def test_set_for_this_bench(window, application):
    window.model.set_window(OBJECTIVE + 1, thickness_mm=0.5)
    window.show_new_design()
    window.finish_pending_redraw()
    select(window, application, OBJECTIVE)
    window.context_bar.collar_settings.best_button.click()
    assert window.context_bar.collar_settings.glass_box.value() == pytest.approx(0.5, abs=0.02)
    assert "Collar gap 5.7" in window.statusBar().currentMessage()


def test_other_lenses_have_no_collar_page(window, application):
    bar = window.context_bar
    select(window, application, OBJECTIVE - 1)
    assert bar.pages.currentWidget() is not bar.collar_page.parentWidget()
