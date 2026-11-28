"""GUI tests: the field editor and field window."""

import numpy as np
import pytest

from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.report import build_report_html


def test_add_field_tool_shows_the_field_editor_and_light_switch(application):
    """#70: the field editor takes the bottom-right corner, the Light switch the bar; the
    switch's list always opens with the current choice at the top."""
    window = MainWindow()
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    assert window.bottom_right.currentWidget() is editor
    assert window.context_bar.pages.currentWidget() is editor.light_controls

    light_box = editor.light_kind_box
    light_box.setCurrentIndex(light_box.findData(True))  # object points
    assert window.model.state.has_finite_object
    light_box.showPopup()
    assert light_box.itemData(0) is True and light_box.currentIndex() == 0
    light_box.hidePopup()
    assert window.model.state.has_finite_object  # reordering changed nothing

    # The rays of the field selected in the list are drawn thick, and only while it is shown.
    editor.add_button.click()  # a second field, now the selected one
    window.recompute_and_redraw()
    widths = [curve.opts["pen"].widthF() for curve in window.side_view.ray_curves]
    assert widths[1] > widths[0]
    editor.field_list.setCurrentRow(0)
    window.recompute_and_redraw()  # as the window does straight after
    widths = [curve.opts["pen"].widthF() for curve in window.side_view.ray_curves]
    assert widths[0] > widths[1]

    window.tools.escape()
    assert window.bottom_right.currentWidget() is window.field_tabs
    widths = [curve.opts["pen"].widthF() for curve in window.side_view.ray_curves]
    assert widths[0] == widths[1]
    window.close()


def test_field_window_adds_edits_and_removes_fields_live(application):
    window = MainWindow()
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    assert editor.isVisible() and editor.field_list.count() == 1
    assert not editor.remove_button.isEnabled()  # the only field cannot be removed

    # "+" adds a copy of the selected field and selects it; edits go to that field at once.
    editor.add_button.click()
    assert editor.field_list.count() == 2 and window.model.state.selected_field_index == 1
    editor.value_boxes["angle_deg"].setValue(4.0)
    editor.value_boxes["wavelength_nm"].setValue(450.0)
    assert window.model.state.fields[1].angle_deg == 4.0
    assert window.model.state.fields[0].angle_deg == 0.0
    assert window.update_timer.isActive()  # the window redraws without waiting for "OK"

    window.recompute_and_redraw()
    assert len(window.side_view.ray_curves) == len(window.spot_panel.field_scatters) == 2

    # A colour of the user's own; "From wavelength" goes back to the automatic one.
    editor.set_colour("#ff00ff")
    assert window.model.state.selected_field.display_colour() == "#ff00ff"
    editor.auto_colour_button.click()
    assert window.model.state.selected_field.colour is None

    # Picking the first field in the list fills the form with its values.
    editor.field_list.setCurrentRow(0)
    assert window.model.state.selected_field_index == 0
    assert editor.value_boxes["angle_deg"].value() == 0.0

    # "-" removes the selected fields.
    editor.field_list.item(1).setSelected(True)
    editor.field_list.item(0).setSelected(False)
    editor.remove_button.click()
    assert len(window.model.state.fields) == 1 and editor.field_list.count() == 1
    window.recompute_and_redraw()
    assert len(window.side_view.ray_curves) == 1
    window.close()


def test_fields_are_numbered_from_zero_everywhere(application):
    window = MainWindow()
    window.model.add_field()  # added and selected: field 1
    window.show()
    window.recompute_and_redraw()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    window.open_bench_viewer()

    # The field window and the bench viewer name the fields as scripts number them.
    field_list = window.field_editor.field_list
    assert [field_list.item(row).text() for row in range(2)] == ["Field 0", "Field 1"]
    section = window.bench_viewer.field_section
    assert [section.child(row).text(1) for row in range(2)] == ["Field 0", "Field 1"]

    # So do the spot diagram's title and the report.
    assert "Field 1:" in window.spot_panel.getPlotItem().titleLabel.text
    page = build_report_html(window.model)
    assert "Field 0:" in page and "Field 1, at" in page
    assert "Field 2" not in page
    window.close()


def test_field_window_shows_values_outside_its_usual_ranges(application):
    """A -20 D beam (an object 50 mm away, from a ZMX file) was shown, and edited, as -10 D."""
    window = MainWindow()
    window.model.state.selected_field.vergence_dioptres = -20.0
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    vergence_box = window.field_editor.value_boxes["vergence_dioptres"]
    assert vergence_box.value() == -20.0
    vergence_box.stepUp()
    assert window.model.state.selected_field.vergence_dioptres == pytest.approx(-19.95)
    window.close()


def test_picking_another_field_is_not_an_unsaved_change(application):
    """Zemax files do not store which field is selected, so selecting one changes nothing."""
    window = MainWindow()
    window.model.add_field()
    window.model.mark_saved()
    window.model.select_field(0)
    assert not window.model.has_unsaved_changes()
    window.close()


def test_the_field_editor_sets_the_number_of_rays_per_field(application):
    """#84: odd numbers only; the side view draws them, and undo takes them back."""
    window = MainWindow()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    assert editor.rays_box.value() == 5

    editor.rays_box.setValue(11)
    window.recompute_and_redraw()
    ray_z, _ray_y = window.side_view.ray_curves[0].getData()
    assert np.isnan(ray_z).sum() == 11  # one break after each of the 11 rays

    editor.rays_box.setValue(20)  # typed even numbers become the next odd one
    assert editor.rays_box.value() == window.model.state.rays_per_field == 21
    window.recompute_and_redraw()
    window.undo()
    assert window.model.state.rays_per_field == editor.rays_box.value() == 5
    window.close()


# ------------------------------------------------------------- a finite object (#29)


def test_the_field_window_switches_the_design_to_object_points(application):
    window = MainWindow()
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    assert not editor.form.isRowVisible(editor.value_boxes["numerical_aperture"])

    editor.light_kind_box.setCurrentIndex(1)  # "Object points"
    window.recompute_and_redraw()  # completes the switch as one undo step
    state = window.model.state
    assert state.has_finite_object and not state.source_gap_locked
    assert editor.form.isRowVisible(editor.value_boxes["numerical_aperture"])
    assert not editor.form.isRowVisible(editor.value_boxes["diameter_mm"])

    editor.value_boxes["height_y_mm"].setValue(2.0)
    assert state.fields[0].height_y_mm == 2.0
    window.recompute_and_redraw()
    assert window.side_view.source_label.toPlainText() == "object"
    assert "image y=" in window.status_label.text()

    window.undo()  # the height
    window.undo()  # the switch
    assert not window.model.state.has_finite_object
    window.recompute_and_redraw()
    assert window.side_view.source_label.toPlainText() == "source"
