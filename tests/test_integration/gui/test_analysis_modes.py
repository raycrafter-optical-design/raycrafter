"""The analysis modes (#345, #346): Summary | Rays | Field | Wavefront choose the tabs of the
three panes below the side view; switched by the buttons, Cmd/Ctrl+1 to 4 and a double click
in Summary, never by themselves; remembered as window settings."""

import pytest
from PyQt6.QtGui import QKeySequence

from raycrafter.core.examples import EXAMPLES
from raycrafter.core.model import OpticalModel
from raycrafter.gui.analysis_modes import MODE_TIPS, PANES, Mode
from raycrafter.gui.main_window import MainWindow


def tab_labels(window: MainWindow) -> list[list[str]]:
    return [[pane.tabText(index) for index in range(pane.count())] for pane in window.panes.panes]


def off_axis_window() -> MainWindow:
    model = OpticalModel()
    model.add_field().angle_deg = 3.0
    window = MainWindow(model)
    window.show()
    window.update_slow_plots()
    return window


def test_a_fresh_window_starts_in_summary_with_one_pane_per_stage(application):
    window = off_axis_window()
    assert window.panes.mode == Mode.SUMMARY
    assert window.mode_buttons.buttons[Mode.SUMMARY].isChecked()
    assert window.mode_actions[Mode.SUMMARY].isChecked()
    assert tab_labels(window) == [
        ["Spot", "Detector", "Ray fan", "Through-focus", "Focus rays"],
        [
            "Field of view",
            "Footprint diagram",
            "Field curvature / distortion",
            "Quality/field",
            "Vignetting",
            "Back aperture",
        ],
        ["OPD fan", "Wavefront map", "PSF", "MTF"],
    ]
    for mode, button in window.mode_buttons.buttons.items():
        assert button.toolTip() == MODE_TIPS[mode]
    window.close()


@pytest.mark.parametrize(
    "mode, labels",
    [
        (Mode.RAYS, [["Spot", "Detector"], ["Ray fan"], ["Through-focus", "Focus rays"]]),
        (
            Mode.FIELD,
            [
                ["Field of view", "Footprint diagram"],
                ["Field curvature / distortion"],
                ["Quality/field", "Vignetting", "Back aperture"],
            ],
        ),
        (Mode.WAVEFRONT, [["OPD fan", "Wavefront map"], ["PSF"], ["MTF"]]),
    ],
)
def test_each_stage_puts_its_main_plots_side_by_side(application, mode, labels):
    window = off_axis_window()
    window.mode_buttons.buttons[mode].click()
    assert window.panes.mode == mode and tab_labels(window) == labels
    assert window.mode_actions[mode].isChecked()
    # The plots now in front are brought up to date.
    for panel in window.panes.front_panels():
        assert window.is_in_front(panel)
    if mode == Mode.WAVEFRONT:
        assert "MTF at" in window.mtf_panel.getPlotItem().titleLabel.text
        assert "Strehl" in window.psf_panel.plot_widget.getPlotItem().titleLabel.text
    window.close()


def test_the_view_menu_lists_the_modes_with_cmd_or_ctrl_and_their_number(application):
    window = off_axis_window()
    for number, mode in enumerate(Mode, start=1):
        action = window.mode_actions[mode]
        assert action.shortcut() == QKeySequence(f"Ctrl+{number}")
        action.trigger()
        assert window.panes.mode == mode and action.isChecked()
        assert window.mode_buttons.buttons[mode].isChecked()
    window.close()


def test_a_double_click_in_summary_opens_that_tabs_stage_with_it_in_front(application):
    window = off_axis_window()
    left = window.left_tabs
    left.tabBarDoubleClicked.emit(left.indexOf(window.ray_fan_panel))
    assert window.panes.mode == Mode.RAYS
    assert window.middle_tabs.currentWidget() is window.ray_fan_panel
    assert "Ray fan at" in window.ray_fan_panel.getPlotItem().titleLabel.text

    # Outside Summary a double click switches nothing.
    window.left_tabs.tabBarDoubleClicked.emit(0)
    assert window.panes.mode == Mode.RAYS

    window.set_analysis_mode(Mode.SUMMARY)
    middle = window.middle_tabs
    middle.tabBarDoubleClicked.emit(middle.indexOf(window.vignetting_panel))
    assert window.panes.mode == Mode.FIELD
    assert window.right_tabs.currentWidget() is window.vignetting_panel
    window.close()


def test_each_mode_remembers_its_tabs_and_a_new_window_the_mode(application):
    window = off_axis_window()
    window.set_analysis_mode(Mode.RAYS)
    window.show_tab(window.focal_rays_panel)
    window.set_analysis_mode(Mode.SUMMARY)
    window.show_tab(window.psf_panel)
    assert window.right_tabs.currentWidget() is window.psf_panel
    window.set_analysis_mode(Mode.RAYS)
    assert window.right_tabs.currentWidget() is window.focal_rays_panel
    assert window.left_tabs.currentWidget() is window.spot_panel  # never chosen: the first
    window.set_analysis_mode(Mode.SUMMARY)
    assert window.right_tabs.currentWidget() is window.psf_panel
    window.set_analysis_mode(Mode.RAYS)
    window.close()

    # Window settings, not the design's: the next window opens as this one was left.
    again = MainWindow()
    assert again.panes.mode == Mode.RAYS and again.mode_buttons.buttons[Mode.RAYS].isChecked()
    assert again.right_tabs.currentWidget() is again.focal_rays_panel
    again.close()


def test_switching_mode_leaves_the_design_and_its_undo_alone(application):
    window = MainWindow()
    window.show()
    window.update_slow_plots()
    assert not window.model.has_unsaved_changes()
    for mode in Mode:
        window.set_analysis_mode(mode)
        window.update_slow_plots()
    assert not window.model.has_unsaved_changes()
    assert not window.undo_action.isEnabled()
    window.close()


def test_every_plot_is_in_its_stage_and_in_summary(application):
    """A plot lives in one pane of its stage's mode and the same pane of Summary."""
    for stage, number in ((Mode.RAYS, 0), (Mode.FIELD, 1), (Mode.WAVEFRONT, 2)):
        keys = {key for pane in PANES[stage] for key in pane}
        assert keys == set(PANES[Mode.SUMMARY][number])


def test_a_mode_with_nothing_to_show_is_greyed_and_never_left_by_itself(application):
    """A light guide (#330) has no wavefront: every tab of Wavefront is greyed, so its button is,
    with the reason; a window already in Wavefront stays there, its tabs greyed."""
    window = off_axis_window()
    window.set_analysis_mode(Mode.WAVEFRONT)
    window.model.state = EXAMPLES["Relay imaging an optical fibre"]()
    window.show_replaced_design()
    window.update_slow_plots()
    button = window.mode_buttons.buttons[Mode.WAVEFRONT]
    assert not button.isEnabled() and "light guide" in button.toolTip()
    assert not window.mode_actions[Mode.WAVEFRONT].isEnabled()
    assert window.panes.mode == Mode.WAVEFRONT
    for pane in window.panes.panes:
        assert not any(pane.isTabEnabled(index) for index in range(pane.count()))
    for mode in (Mode.SUMMARY, Mode.RAYS, Mode.FIELD):
        assert window.mode_buttons.buttons[mode].isEnabled()
    window.close()


def test_the_evaluation_plane_works_in_every_mode(application):
    window = off_axis_window()
    for mode in Mode:
        window.set_analysis_mode(mode)
        window.evaluation_bar.separate_box.setChecked(True)
        window.recompute_and_redraw()
        assert window.model.evaluation_z() is not None
        window.update_slow_plots()
        window.evaluation_bar.separate_box.setChecked(False)
        window.recompute_and_redraw()
        assert window.model.evaluation_z() is None
    window.close()
