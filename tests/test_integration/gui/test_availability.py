"""The plots that mean nothing for a design are greyed out (#114)."""

from raycrafter.core import examples
from raycrafter.gui.main_window import MainWindow


def open_scan_relay(window) -> None:
    """Put the 4f scan relay on the window, as opening an example does."""
    window.model.state = examples.scan_relay()
    window.show_replaced_design()


def enabled(window, panel) -> bool:
    tabs = window.tabs_holding(panel)
    return tabs.isTabEnabled(tabs.indexOf(panel))


def tooltip(window, panel) -> str:
    tabs = window.tabs_holding(panel)
    return tabs.tabToolTip(tabs.indexOf(panel))


def test_tabs_are_greyed_with_the_reason_and_come_back(application, discard_unsaved_changes):
    window = MainWindow()
    window.show()
    window.show_tab(window.through_focus_panel)
    window.show_tab(window.mtf_panel)
    window.show_tab(window.distortion_panel)
    window.update_slow_plots()

    # The starting design: a focus, but no field off the axis. The field curvature's tab is
    # greyed with the reason; the distortion's applies.
    distortion = window.distortion_panel
    assert enabled(window, window.through_focus_panel) and enabled(window, window.psf_panel)
    assert enabled(window, distortion) and tooltip(window, distortion) == ""
    assert not enabled(window, window.curvature_panel)
    assert tooltip(window, window.curvature_panel)

    open_scan_relay(window)  # collimated
    window.update_slow_plots()
    assert enabled(window, window.psf_panel)  # its far field, as an angle (#596)
    for panel in (window.through_focus_panel, window.mtf_panel):
        assert not enabled(window, panel)
        assert "collimated" in tooltip(window, panel).lower()
    assert enabled(window, distortion)  # the distortion of an afocal output still applies
    for panel in (window.mtf_panel, window.through_focus_panel):
        tabs = window.tabs_holding(panel)  # the first enabled tab came to the front
        assert tabs.currentWidget() is not panel and tabs.isTabEnabled(tabs.currentIndex())
    window.close()


def test_a_tab_of_two_analyses_is_greyed_only_if_neither_applies(application):
    window = MainWindow()
    window.model.add_field().angle_deg = 3.0
    window.update_slow_plots()
    assert enabled(window, window.curvature_panel)
    assert enabled(window, window.quality_panel)
    window.files.new_from_example("Relay imaging an optical fibre")  # a light guide (#330)
    window.update_slow_plots()
    for panel in (window.curvature_panel, window.distortion_panel, window.quality_panel):
        assert not enabled(window, panel) and tooltip(window, panel)
    window.close()


def test_the_through_focus_plot_says_why_it_is_empty(application, discard_unsaved_changes):
    window = MainWindow()
    window.show()
    panel = window.through_focus_panel
    window.show_tab(panel)  # a hidden plot is not drawn
    open_scan_relay(window)
    window.recompute_and_redraw()  # as during a drag, before the tabs are greyed out

    assert "No focus" in panel.getPlotItem().titleLabel.text and "collimated" in panel.toolTip()
    assert not panel.best_focus_line.isVisible() and panel.current_curve.getData()[0] is None

    window.model.state = window.model.__class__().state
    window.recompute_and_redraw()
    assert not panel.getPlotItem().titleLabel.isVisible() and not panel.toolTip()
    assert panel.best_focus_line.isVisible() and panel.current_curve.getData()[0].size > 0
    window.close()
