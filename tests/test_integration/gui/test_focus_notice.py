"""GUI tests: gap labels at focal points, and the bar that says a plane has left one."""

from raycrafter.core.focal_links import put_source_on_focus_text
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


# ------------------------------------------------------------ a source plane off F (#279)


def settle(window: MainWindow) -> None:
    window.side_view.rebuild_element_graphics()
    window.update_timer.stop()
    window.recompute_and_redraw()
    window.update_slow_plots()


def window_with_source_off_focus() -> MainWindow:
    """The relay with its source plane 100 mm in front of the scan lens, 25 mm off F (not
    "near"), in an unlocked gap."""
    window = relay_window()
    state = window.model.state
    state.source_gap_locked = False
    state.source_z = 0.0
    settle(window)
    return window


def source_label(window: MainWindow):
    return window.side_view.gap_dimensions.labels[0]


def test_a_source_plane_far_off_F_is_not_flagged(application):
    """Only a scanner at the source plane was (#482 removed it): nothing is assumed about what
    the user intends with a bare source plane."""
    window = window_with_source_off_focus()
    assert gap_labels(window)[0] == "100.00 mm"
    assert source_label(window).toolTip() == ""
    window.close()


def test_a_bare_source_plane_gets_no_menu_entry(application):
    window = window_with_source_off_focus()
    assert not [a for a in window.build_gap_menu(SOURCE_GAP_INDEX).actions() if "Put " in a.text()]
    window.close()


# ------------------------------------------- a scanner in front of the scan lens (#501)


def window_with_scanner_off_focus() -> MainWindow:
    """The relay with a scanning mirror at 60 mm, 35 mm behind F of the scan lens."""
    window = relay_window()
    model = window.model
    model.state.source_gap_locked = False
    model.state.source_z = 0.0
    model.remove_fields([1])
    model.insert_element(model.make_mirror(60.0))
    model.set_mirror_scan(0, max_angle_deg=5.0, angle_count=3)
    settle(window)
    return window


def test_a_front_scanner_off_F_is_labelled_and_offered_in_the_gap_menu(application):
    window = window_with_scanner_off_focus()
    assert gap_labels(window)[1] == "40.00 mm  35.0 off F"

    menu = window.build_gap_menu(0)
    (put,) = [action for action in menu.actions() if "Put " in action.text()]
    assert put.text() == "Put scanner on F of Paraxial f=+75 mm"
    put.trigger()
    settle(window)

    assert window.model.state.elements[0].z == 25.0
    assert gap_labels(window)[1] == "75.00 mm  = F"
    window.close()


def test_autofocus_offers_to_put_the_scanner_on_F(application):
    window = window_with_scanner_off_focus()
    window.model.state.elements[0].z = 0.0  # its image is then virtual
    settle(window)

    window.run_autofocus()

    offer = window.source_focus_offer
    assert offer.isVisible()
    assert offer.put_button.text() == "Put scanner on F of Paraxial f=+75 mm"
    offer.put_button.click()
    assert window.model.state.elements[0].z == 25.0
    assert not offer.isVisible()
    window.close()


def test_a_scan_lens_box_labels_and_offers_its_scan_plane(application):
    """The vendor's scan mirror position (#529), 17.8 mm in front of the LSM54-850, not F."""
    window = MainWindow()
    model = window.model
    model.delete_element(0)
    for light in model.state.fields:
        light.wavelength_nm = 850.0
    model.insert_element(model.make_lens("Thorlabs LSM54-850", front_z=200.0))
    model.state.source_gap_locked = False
    model.state.source_z = 0.0
    model.insert_element(model.make_mirror(150.0))
    model.set_mirror_scan(0, max_angle_deg=5.0, angle_count=3)
    window.show_new_design()
    window.show()
    settle(window)
    assert gap_labels(window)[1] == "50.00 mm  32.2 off scan plane"
    assert "vendor's scan mirror position" in window.side_view.gap_dimensions.labels[1].toolTip()

    menu = window.build_gap_menu(0)
    (put,) = [action for action in menu.actions() if "Put " in action.text()]
    assert put.text() == "Put scanner on the scan plane of Thorlabs LSM54-850"
    put.trigger()
    settle(window)

    assert gap_labels(window)[1] == "17.80 mm  = scan plane"
    window.close()


def test_with_a_tissue_phantom_the_button_moves_the_emitter(application):
    """It says so, and leaves nothing to do once clicked."""
    window = window_with_source_off_focus()
    window.model.set_tissue_phantom("ZINTER_2011_LS100")
    window.model.set_source_gap_locked(False)
    settle(window)
    assert window.source_focus_offer.offer("Out of focus")
    assert window.source_focus_offer.put_button.text().startswith("Put emitter on F of")
    assert window.source_focus_offer.put_button.toolTip().startswith(
        "Move the emitter, with its tissue,"
    )
    window.source_focus_offer.put_button.click()
    settle(window)
    assert put_source_on_focus_text(window.model.state) is None
    window.close()
