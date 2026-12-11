"""Teaching > Linearised lenses (#343): a checkable menu entry, red text in place of the glass
readout, the spot changed, and the switch left off afterwards."""

from __future__ import annotations

import pytest

from raycrafter.core import linearised_refraction
from tests.act508 import act508_model


@pytest.fixture(autouse=True)
def switch_off_afterwards():
    yield
    linearised_refraction.set_enabled(False)


def test_the_menu_entry_switches_refraction_and_the_red_label(application):
    from raycrafter.gui.main_window import MainWindow

    window = MainWindow(act508_model())
    window.show()
    window.update_slow_plots()
    teaching = next(a.menu() for a in window.menuBar().actions() if a.text() == "Teaching")
    assert [a.text() for a in teaching.actions()] == [
        "Optics tutorials",
        "",  # the separator
        "Linearised lenses",
    ]
    assert not window.linearised_action.isChecked()
    assert "Glass/coatings" in window.glass_readout.text()

    window.linearised_action.setChecked(True)
    window.update_slow_plots()
    assert linearised_refraction.is_enabled()
    assert window.glass_readout.isVisible()
    assert window.glass_readout.text() == "Linearised lenses"
    assert "color" in window.glass_readout.styleSheet()

    window.linearised_action.setChecked(False)
    window.update_slow_plots()
    assert not linearised_refraction.is_enabled()
    assert "Glass/coatings" in window.glass_readout.text()
    assert window.glass_readout.styleSheet() == ""
    window.close()
