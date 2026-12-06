"""GUI tests: gap labels at focal points, and the bar that says a plane has left one."""

import pytest

from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.gui.main_window import MainWindow


def relay_window() -> MainWindow:
    """A window showing a 4f relay of ideal lenses with beams at two angles."""
    window = MainWindow()
    model = window.model
    model.delete_element(0)
    model.insert_element(model.make_paraxial_lens(75.0, z=100.0))
    model.insert_element(model.make_paraxial_lens(300.0, z=475.0))
    state = model.state
    state.source_gap_locked = False
    state.source_z = 25.0
    state.source_gap_locked = True
    state.image_z = 775.0
    model.add_field()
    state.selected_field.angle_deg = 5.0
    window.show_new_design()
    window.show()
    window.update_timer.stop()  # redrawn here instead
    window.recompute_and_redraw()
    window.update_slow_plots()
    return window


def gap_labels(window: MainWindow) -> list[str]:
    return [
        label.textItem.toPlainText()
        for label in window.side_view.gap_dimensions.labels
        if label.isVisible()
    ]


def replace_scan_lens(window: MainWindow) -> None:
    window.model.replace_lens(0, window.model.make_paraxial_lens(70.0))
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    window.update_slow_plots()


def test_the_bar_appears_after_a_lens_change_and_move_back_clears_it(application):
    window = relay_window()
    assert gap_labels(window)[0] == "75.00 mm  = F"
    assert not window.focus_notice.isVisible()

    replace_scan_lens(window)
    assert window.focus_notice.isVisible()
    assert "Source plane was on F" in window.focus_notice.label.text()
    assert gap_labels(window)[0] == "75.00 mm  5.0 off F"

    window.focus_notice.move_button.click()
    window.update_timer.stop()
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert not window.focus_notice.isVisible()
    assert gap_labels(window)[0] == "70.00 mm  = F"
    window.close()


def test_undo_clears_the_bar(application):
    window = relay_window()
    replace_scan_lens(window)
    window.undo()
    window.update_timer.stop()
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert not window.focus_notice.isVisible()
    assert gap_labels(window)[0] == "75.00 mm  = F"
    window.close()


def test_the_bar_does_not_widen_the_window(application):
    window = relay_window()
    replace_scan_lens(window)
    assert window.focus_notice.minimumSizeHint().width() < 600
    window.close()


# ------------------------------------------------------------ a scanner off F (#279)


def settle(window: MainWindow) -> None:
    window.side_view.rebuild_element_graphics()
    window.update_timer.stop()
    window.recompute_and_redraw()
    window.update_slow_plots()


def window_with_source_off_focus(scanner: bool) -> MainWindow:
    """The relay with its source plane 100 mm in front of the scan lens, 25 mm off F (not
    "near"), in an unlocked gap: its image of the source is virtual, so autofocus refuses."""
    window = relay_window()
    state = window.model.state
    state.source_gap_locked = False
    state.source_z = 0.0
    state.scan_mirror.enabled = scanner
    settle(window)
    return window


def source_label(window: MainWindow):
    return window.side_view.gap_dimensions.labels[0]


def test_a_scanner_far_off_F_is_flagged_but_a_source_plane_is_not(application):
    window = window_with_source_off_focus(scanner=False)
    assert gap_labels(window)[0] == "100.00 mm"
    assert source_label(window).toolTip() == ""

    window.model.state.scan_mirror.enabled = True
    settle(window)
    assert gap_labels(window)[0] == "100.00 mm  25.0 off F"
    tooltip = source_label(window).toolTip()
    assert "Scanner is 25.00 mm in front of F" in tooltip
    assert "normally sits on the front focal point" in tooltip

    window.model.state.scan_mirror.enabled = False
    settle(window)
    assert gap_labels(window)[0] == "100.00 mm"
    window.close()


def test_the_source_gap_menu_puts_the_scanner_on_F_and_undo_puts_it_back(application):
    window = window_with_source_off_focus(scanner=True)
    menu = window.build_gap_menu(SOURCE_GAP_INDEX)
    (action,) = [each for each in menu.actions() if each.text().startswith("Put ")]
    assert action.text() == "Put scanner on F of Paraxial f=+75 mm"

    action.trigger()
    settle(window)
    assert window.model.state.source_z == pytest.approx(25.0)
    assert gap_labels(window)[0] == "75.00 mm  = F"
    assert not [a for a in window.build_gap_menu(SOURCE_GAP_INDEX).actions() if "Put " in a.text()]

    window.undo()
    settle(window)
    assert window.model.state.source_z == 0.0
    window.close()


def test_a_bare_source_plane_gets_no_menu_entry(application):
    window = window_with_source_off_focus(scanner=False)
    assert not [a for a in window.build_gap_menu(SOURCE_GAP_INDEX).actions() if "Put " in a.text()]
    window.close()


def test_the_menu_entry_says_why_a_locked_gap_refuses(application):
    window = window_with_source_off_focus(scanner=True)
    window.model.state.source_gap_locked = True
    menu = window.build_gap_menu(SOURCE_GAP_INDEX)
    (action,) = [each for each in menu.actions() if each.text().startswith("Put ")]

    action.trigger()

    assert window.model.state.source_z == 0.0
    assert "locked" in window.statusBar().currentMessage()
    window.close()


def test_autofocus_that_refuses_offers_to_put_the_scanner_on_F(application):
    window = window_with_source_off_focus(scanner=True)
    assert not window.source_focus_offer.isVisible()

    window.run_autofocus()

    assert "The scanned beams cross nowhere" in window.statusBar().currentMessage()
    assert window.source_focus_offer.isVisible()
    assert "the scanner is 25.0 mm in front of the front focal point" in (
        window.source_focus_offer.label.text()
    )
    assert window.source_focus_offer.put_button.text() == "Put scanner on F of Paraxial f=+75 mm"

    window.source_focus_offer.put_button.click()
    settle(window)
    assert not window.source_focus_offer.isVisible()
    window.run_autofocus()
    assert window.model.state.image_z == pytest.approx(775.0)  # the tube lens's F'
    window.close()


def test_the_offer_goes_when_the_plane_is_put_on_F_by_other_means_or_dismissed(application):
    window = window_with_source_off_focus(scanner=True)
    window.run_autofocus()
    assert window.source_focus_offer.isVisible()
    window.model.state.source_z = 25.0  # by hand
    settle(window)
    assert not window.source_focus_offer.isVisible()

    window.model.state.source_z = 0.0
    window.run_autofocus()
    assert window.source_focus_offer.isVisible()
    window.source_focus_offer.dismiss_button.click()
    assert not window.source_focus_offer.isVisible()
    window.close()


def test_the_offer_does_not_widen_the_window(application):
    window = window_with_source_off_focus(scanner=True)
    window.run_autofocus()
    assert window.source_focus_offer.minimumSizeHint().width() < 700
    window.close()
