"""The plots that mean nothing for a design are greyed out (#114)."""

from raycrafter.gui.main_window import MainWindow


def enabled(tabs, panel) -> bool:
    return tabs.isTabEnabled(tabs.indexOf(panel))


def test_tabs_are_greyed_with_the_reason_and_come_back(application, discard_unsaved_changes):
    window = MainWindow()
    window.show()
    window.spot_tabs.setCurrentWidget(window.through_focus_panel)
    window.update_slow_plots()

    # The starting design: a focus, but no field off the axis.
    field_tabs, spot_tabs = window.field_tabs, window.spot_tabs
    assert enabled(spot_tabs, window.through_focus_panel) and enabled(spot_tabs, window.psf_panel)
    assert not enabled(field_tabs, window.field_curvature_panel)
    assert field_tabs.currentWidget() is window.distortion_panel
    # The tab that came to the front is computed.
    assert window.distortion_panel.grid_plot.getPlotItem().titleLabel.text

    window.model.add_field().angle_deg = 3.0
    window.update_slow_plots()
    assert enabled(field_tabs, window.field_curvature_panel)
    assert field_tabs.tabToolTip(field_tabs.indexOf(window.field_curvature_panel)) == ""
    assert field_tabs.currentWidget() is window.distortion_panel  # the choice is left alone

    window.files.new_from_example("4f scan system")  # collimated
    window.update_slow_plots()
    for panel in (window.through_focus_panel, window.psf_panel):
        assert not enabled(spot_tabs, panel)
        assert "collimated" in spot_tabs.tabToolTip(spot_tabs.indexOf(panel))
    assert not enabled(field_tabs, window.field_curvature_panel)
    assert not enabled(window.mtf_tabs, window.mtf_panel)
    assert window.mtf_tabs.currentWidget() is window.ray_fan_panel
    assert spot_tabs.currentWidget() is window.spot_panel  # the first enabled tab
    window.close()


def test_the_through_focus_plot_says_why_it_is_empty(application, discard_unsaved_changes):
    window = MainWindow()
    window.show()
    panel = window.through_focus_panel
    window.files.new_from_example("4f scan system")
    window.recompute_and_redraw()  # as during a drag, before the tabs are greyed out

    assert "No focus" in panel.getPlotItem().titleLabel.text and "collimated" in panel.toolTip()
    assert not panel.best_focus_line.isVisible() and panel.current_curve.getData()[0] is None

    window.model.state = window.model.__class__().state
    window.recompute_and_redraw()
    assert panel.getPlotItem().titleLabel.text == "Through-focus RMS radius" and not panel.toolTip()
    assert panel.best_focus_line.isVisible() and panel.current_curve.getData()[0].size > 0
    window.close()
