"""Every example opens from its Help submenu with the plots chosen for it (``OpeningView``)."""

import pytest

from raycrafter.core.examples import EXAMPLE_VIEWS, EXAMPLES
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


def test_tuning_the_etl_of_the_light_sheet_example_moves_the_image_plane_through_the_sample(
    application,
):
    window = MainWindow()
    window.resize(1400, 900)
    window.show()
    window.files.new_from_example("Light-sheet detection with an ETL, camera to sample")
    window.recompute_and_redraw()
    assert window.lock_focus_button.isChecked()
    state = window.model.state
    camera_z, sample_z = state.source_z, state.image_z
    power_box = window.instruments.settings.boxes["power_dpt"]
    assert power_box.isVisible()  # the ETL is selected
    for power_dpt, moved_mm in ((9.87, 0.344), (13.87, -0.344)):
        power_box.setValue(power_dpt)
        window.recompute_and_redraw()
        assert state.source_z == camera_z
        assert state.image_z - sample_z == pytest.approx(moved_mm, abs=0.01)
    window.close()


@pytest.mark.parametrize("locked_by_user", [False, True])
def test_lock_focus_switched_on_by_an_example_does_not_move_the_next_design(
    application, locked_by_user
):
    window = MainWindow()
    window.lock_focus_button.setChecked(locked_by_user)
    window.files.new_from_example("Light-sheet detection with an ETL, camera to sample")
    window.recompute_and_redraw()
    assert window.lock_focus_button.isChecked()
    name = "Laser power control, half-wave plate and cube"
    window.files.new_from_example(name)
    window.recompute_and_redraw()
    assert window.lock_focus_button.isChecked() == locked_by_user
    if not locked_by_user:
        assert window.model.state.image_z == EXAMPLES[name]().image_z
        assert not window.model.has_unsaved_changes()
    window.close()
