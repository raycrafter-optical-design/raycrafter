"""The analysis modes (#345, #346): Summary | Rays | Field | Wavefront choose the tabs of the
three panes below the side view; switched by the buttons, Cmd/Ctrl+1 to 4 and a double click
in Summary, never by themselves; remembered as window settings."""

import pytest
from PyQt6.QtGui import QKeySequence

from raycrafter.core.examples import EXAMPLES
from raycrafter.core.model import OpticalModel
from raycrafter.gui.analysis_modes import FRONT_KEY, MODE_TIPS, PANES, Mode, mode_for_plots
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model


def tab_labels(window: MainWindow) -> list[list[str]]:
    return [[pane.tabText(index) for index in range(pane.count())] for pane in window.panes.panes]


def click_tab(window: MainWindow, panel) -> None:
    """Click a plot's tab, as the user does (``show_tab`` alone is no choice to remember)."""
    pane = window.tabs_holding(panel)
    index = pane.indexOf(panel)
    pane.tabBar().tabBarClicked.emit(index)
    pane.setCurrentIndex(index)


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
        ["Spot", "Ray fan", "Through-focus", "Focus rays"],  # no detector: no tab
        [
            "Field of view",
            "Footprints",
            "Card",
            "Field curv.",
            "Distortion",
            "Quality",
            "Vignetting",
            "Back aperture",
        ],
        [
            "OPD fan",
            "Wavefront map",
            "Zernike",
            "PSF",
            "Two-photon",
            "MTF",
        ],  # no telescope: no star tabs
    ]
    for mode, button in window.mode_buttons.buttons.items():
        assert button.toolTip() == MODE_TIPS[mode]
    window.close()


@pytest.mark.parametrize(
    "mode, labels",
    [
        (Mode.RAYS, [["Spot"], ["Ray fan"], ["Through-focus", "Focus rays"]]),
        (
            Mode.FIELD,
            [
                ["Field of view", "Footprints", "Card"],
                ["Field curv.", "Distortion"],
                ["Quality", "Vignetting", "Back aperture"],
            ],
        ),
        (Mode.WAVEFRONT, [["OPD fan", "Wavefront map", "Zernike"], ["PSF", "Two-photon"], ["MTF"]]),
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
        assert window.right_tabs.heading.value.full_text == window.field_position()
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
    assert window.middle_tabs.heading.value.full_text == window.field_position()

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
    click_tab(window, window.focal_rays_panel)
    window.set_analysis_mode(Mode.SUMMARY)
    click_tab(window, window.psf_panel)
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


def count_computes(window: MainWindow) -> list[str]:
    """Wrap every plot's update so that each call is listed, by the plot's key."""
    computed: list[str] = []
    for panel, update in list(window.plot_updates.items()):
        key = window.panes.key_of[panel]
        window.plot_updates[panel] = lambda key=key, update=update: (
            computed.append(key),
            update(),
        )
    return computed


@pytest.mark.parametrize("mode", list(Mode))
def test_a_mode_switch_computes_each_plot_in_front_once_and_nothing_else(application, mode):
    """Filling the panes moves panels between them; no tab coming to the front meanwhile is
    computed (#345 review: Summary to Wavefront computed six plots, two of them twice)."""
    window = off_axis_window()
    start = Mode.WAVEFRONT if mode == Mode.SUMMARY else Mode.SUMMARY
    window.set_analysis_mode(start)
    computed = count_computes(window)
    window.set_analysis_mode(mode)
    fronts = [window.panes.key_of[panel] for panel in window.panes.front_panels()]
    assert sorted(computed) == sorted(key for key in fronts if key in computed)
    assert len(computed) == len(set(computed))
    assert set(computed) <= set(fronts)
    window.close()


def test_a_double_click_on_a_greyed_tab_switches_nothing(application):
    """A light guide greys the wavefront tabs: double-clicking one stays in Summary."""
    window = off_axis_window()
    window.model.state = EXAMPLES["Relay imaging an optical fibre"]()
    window.show_replaced_design()
    window.update_slow_plots()
    right = window.right_tabs
    index = right.indexOf(window.psf_panel)
    assert not right.isTabEnabled(index)
    right.tabBarDoubleClicked.emit(index)
    assert window.panes.mode == Mode.SUMMARY
    window.close()


def test_greying_a_tab_leaves_the_users_choice_remembered(application):
    """A greyed tab in front gives way to another, which is no choice of the user's: the
    tab clicked is still the one shown once the design lets it mean something again."""
    window = off_axis_window()
    click_tab(window, window.ray_fan_panel)
    key = FRONT_KEY.format(mode=Mode.SUMMARY.value, pane=0)
    assert window.panes.settings.value(key) == "ray_fan"
    window.model.state = EXAMPLES["Relay imaging an optical fibre"]()
    window.show_replaced_design()
    window.update_slow_plots()
    assert window.left_tabs.currentWidget() is window.spot_panel  # the ray fan is greyed
    assert window.panes.settings.value(key) == "ray_fan"
    window.show_tab(window.detector_panel)  # the program's choice, not the user's
    assert window.panes.settings.value(key) == "ray_fan"
    window.close()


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


@pytest.mark.parametrize(
    "keys, current, expected",
    [
        # Summary shows spot and ray fan in one pane: Rays shows both side by side.
        (["spot", "ray_fan"], Mode.SUMMARY, Mode.RAYS),
        (["spot", "ray_fan"], Mode.RAYS, Mode.RAYS),
        # Rays shows no field plot: Summary, the first mode to show it.
        (["field_of_view"], Mode.RAYS, Mode.SUMMARY),
        (["back_aperture"], Mode.RAYS, Mode.SUMMARY),
        (["spot", "field_of_view", "psf"], Mode.WAVEFRONT, Mode.SUMMARY),
        (["distortion", "quality"], Mode.SUMMARY, Mode.FIELD),
        (["spot"], Mode.FIELD, Mode.SUMMARY),
        (["mtf"], Mode.WAVEFRONT, Mode.WAVEFRONT),  # kept when it shows them all
        # No mode shows all: the most, with the first named, the current one of equals.
        (["spot", "ray_fan", "opd_fan"], Mode.SUMMARY, Mode.SUMMARY),
        (["spot", "ray_fan", "opd_fan"], Mode.FIELD, Mode.SUMMARY),
        (["ray_fan", "through_focus", "psf"], Mode.WAVEFRONT, Mode.SUMMARY),
        (["psf", "ray_fan", "through_focus"], Mode.FIELD, Mode.SUMMARY),
        ([], Mode.FIELD, Mode.FIELD),
    ],
)
def test_a_lesson_step_picks_a_mode_showing_all_its_plots(application, keys, current, expected):
    assert mode_for_plots(keys, current) == expected


def test_a_lesson_step_never_picks_a_greyed_mode(application):
    greyed = frozenset({Mode.RAYS})
    assert mode_for_plots(["spot", "ray_fan"], Mode.SUMMARY, greyed) == Mode.SUMMARY


def test_every_panes_tabs_fit_without_scroll_arrows_at_1450_px(application):
    """Summary's middle pane has six tabs; "Quality/" sat behind a scroll arrow (#345 review)."""
    window = MainWindow()
    window.resize(1450, 900)
    window.show()
    for mode in Mode:
        window.set_analysis_mode(mode)
        application.processEvents()
        for pane in window.panes.panes:
            assert pane.tabBar().sizeHint().width() <= pane.width(), (mode, tab_labels(window))
    window.close()


def test_compact_plot_chooser_follows_modes_and_remembers_the_choice(application):
    window = MainWindow()
    window.show()
    application.processEvents()
    pane = window.left_tabs
    heading = pane.heading
    heading.populate()
    actions = heading.choices.actions()
    assert [a.text() for a in actions] == tab_labels(window)[0]
    assert actions[pane.currentIndex()].isChecked()
    actions[pane.indexOf(window.ray_fan_panel)].trigger()
    assert pane.currentWidget() is window.ray_fan_panel
    assert heading.selector.text() == "Ray fan"
    assert heading.value.full_text == window.field_position()
    window.set_analysis_mode(Mode.FIELD)
    heading.populate()
    assert [a.text() for a in heading.choices.actions()] == tab_labels(window)[0]
    window.set_analysis_mode(Mode.SUMMARY)
    assert pane.currentWidget() is window.ray_fan_panel
    window.close()


def test_plot_headings_share_one_row_across_modes(application):
    from PyQt6.QtCore import QPoint

    window = off_axis_window()
    window.resize(1440, 840)
    for mode in Mode:
        window.set_analysis_mode(mode)
        application.processEvents()
        tops = set()
        for pane in window.panes.panes:
            heading = pane.heading
            tops.add(heading.mapTo(window, QPoint()).y())
            assert (heading.selector.menu() is not None) == (pane.count() > 1)
            heading.populate()
            assert all(
                action.isIconVisibleInMenu() and not action.icon().pixmap(32).isNull()
                for action in heading.choices.actions()
            )
        assert len(tops) == 1
    window.close()


def test_field_controls_follow_their_plot_into_the_narrow_menu(application):
    window = off_axis_window()
    window.set_analysis_mode(Mode.FIELD)
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    window.resize(1150, 700)
    application.processEvents()
    heading = window.left_tabs.heading
    assert heading.options.isVisible()
    heading.options.click()
    assert panel.surface_box.isVisible()
    heading.popup.hide()
    window.resize(1650, 900)
    application.processEvents()
    assert heading.isAncestorOf(panel.surface_box) and panel.surface_box.isVisible()
    window.set_analysis_mode(Mode.SUMMARY)
    window.show_tab(panel)
    application.processEvents()
    assert window.middle_tabs.heading.isAncestorOf(panel.surface_box)
    window.close()


def test_the_airy_radius_label_starts_inside_the_through_focus_plot(application):
    """#454: centred near the left edge, the label's start ran off the axis."""
    window = MainWindow(act508_model())
    window.resize(1150, 700)
    window.show()
    window.show_tab(window.through_focus_panel)
    window.update_shown_plots()
    application.processEvents()
    label = window.through_focus_panel.airy_line.label
    box = window.through_focus_panel.getPlotItem().vb.sceneBoundingRect()
    assert label.isVisible()
    assert label.sceneBoundingRect().left() >= box.left()
    window.close()
