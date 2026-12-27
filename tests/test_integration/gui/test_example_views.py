"""Every example opens from its Help submenu with the plots chosen for it (``ExampleView``)."""

import pytest

from raycrafter.core.examples import EXAMPLE_VIEWS
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.main_window import MainWindow


@pytest.mark.parametrize("name", list(EXAMPLE_VIEWS))
def test_an_example_opens_with_its_plots_in_front_and_none_greyed(application, name):
    view = EXAMPLE_VIEWS[name]
    window = MainWindow()
    window.files.new_from_example(name)
    window.update_slow_plots()

    assert window.panes.mode.value == view.mode
    assert window.docked.shown is (DockedView.VIEW_3D if view.view_3d else DockedView.PLOTS)
    for key in view.plots:
        panel = window.panes.tabs[key][1]
        pane = window.tabs_holding(panel)
        assert pane is not None and pane.currentWidget() is panel, key
        assert pane.isTabEnabled(pane.indexOf(panel)), f"{key}: {window.panes.reasons.get(panel)}"
    assert window.quality_panel.view == view.quality
    if view.footprints_on_image:
        surfaces = window.footprint_diagram_panel.surface_box
        assert "Image" in surfaces.currentText() or not window.is_in_front(
            window.footprint_diagram_panel
        )
    window.close()
