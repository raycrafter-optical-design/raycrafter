"""GUI tests: the "Focus rays" tab (#82)."""

import pytest

from raycrafter.core.state import BeamField
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model


@pytest.fixture
def window(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.state.fields += [BeamField(wavelength_nm=486.0), BeamField(angle_deg=2.0)]
    window.model.autofocus()
    settle(window)
    yield window
    window.close()


def settle(window: MainWindow) -> None:
    window.recompute_and_redraw()
    window.slow_timer.stop()
    window.update_slow_plots()


def curve_names(window: MainWindow) -> list[str]:
    items = window.focal_rays_panel.plot_widget.getPlotItem().listDataItems()
    return [item.name() for item in items]


def test_the_tab_draws_each_wavelength_only_while_it_shows(window):
    panel = window.focal_rays_panel
    assert curve_names(window) == []
    window.spot_tabs.setCurrentWidget(panel)
    assert curve_names(window) == ["486 nm", "555 nm"]
    assert panel.entry_box.count() == 2  # the two on-axis fields share an entry


def test_the_drop_down_follows_and_changes_the_selected_field(window):
    panel = window.focal_rays_panel
    window.spot_tabs.setCurrentWidget(panel)
    window.select_field(2)
    settle(window)
    assert panel.entry_box.currentText() == "+2.0 deg"

    position = panel.entry_box.findData(0)
    panel.entry_box.activated.emit(position)
    assert window.model.state.selected_field_index == 0
    settle(window)
    assert panel.entry_box.currentText() == "+0.0 deg"


def test_the_plot_zooms_and_resets(window):
    panel = window.focal_rays_panel
    window.spot_tabs.setCurrentWidget(panel)
    view_box = panel.plot_widget.getPlotItem().vb
    assert view_box.state["mouseEnabled"] == [True, True]
    whole = view_box.viewRange()
    view_box.scaleBy((0.2, 0.2))
    assert view_box.viewRange() != whole
    panel.reset_button.click()
    assert view_box.viewRange()[0] == pytest.approx(whole[0])
