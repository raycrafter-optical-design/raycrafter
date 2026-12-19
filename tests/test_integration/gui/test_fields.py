"""GUI tests: the field editor and field window."""

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QComboBox, QInputDialog

from raycrafter.core.field_colours import AUTOMATIC, field_colours
from raycrafter.core.state import BeamField, BeamProfile, ColourRule, VignettingFactors
from raycrafter.gui.field_editor import COMBO_HEIGHT_PX, SPIN_BOX_HEIGHT_PX
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.report import build_report_html
from tests.act508 import act508_model


def test_add_field_tool_shows_the_field_editor_and_light_switch(application):
    """#70, #86: the field editor takes the bottom-right corner, with the Light switch at its
    top; the switch's list keeps its order."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    assert window.bottom_right.currentWidget() is window.editor_scroll
    bar = window.context_bar
    assert bar.pages.currentWidget() is bar.page_of_tool[Tool.ADD_FIELD]  # the fields'
    assert editor.light_kind_box.isVisibleTo(editor)

    light_box = editor.light_kind_box
    light_box.setCurrentIndex(light_box.findData(True))  # object points
    assert window.model.state.has_finite_object
    order = [light_box.itemData(row) for row in range(light_box.count())]
    light_box.showPopup()
    assert [light_box.itemData(row) for row in range(light_box.count())] == order
    assert light_box.currentData() is True
    light_box.hidePopup()
    assert window.model.state.has_finite_object  # opening the list changed nothing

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
    assert window.bottom_right.currentWidget() is window.right_tabs
    widths = [curve.opts["pen"].widthF() for curve in window.side_view.ray_curves]
    assert widths[0] == widths[1]
    window.close()


def test_field_window_adds_edits_and_removes_fields_live(application):
    window = MainWindow(act508_model())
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

    # A colour of the user's own switches "Colour by" to "My choice".
    editor.set_colour("#ff00ff")
    assert field_colours(window.model.state)[1] == "#ff00ff"
    assert editor.colour_rule_box.currentText() == "My choice"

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
    window = MainWindow(act508_model())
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
    window = MainWindow(act508_model())
    window.model.state.selected_field.vergence_dioptres = -20.0
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    vergence_box = window.field_editor.value_boxes["vergence_dioptres"]
    assert vergence_box.value() == -20.0
    vergence_box.stepUp()
    assert window.model.state.selected_field.vergence_dioptres == pytest.approx(-19.95)
    window.close()


def test_the_field_editor_sets_the_number_of_rays_per_field(application):
    """#84: odd numbers only; the side view draws them, and undo takes them back."""
    window = MainWindow(act508_model())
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


# ------------------------------------------------------------- sliders and colours (#86)


def editor_of_a_new_window(application) -> tuple:
    window = MainWindow(act508_model())
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    application.processEvents()
    return window, window.field_editor


def test_dragging_a_field_slider_is_one_drag_and_one_undo_step(application):
    window, editor = editor_of_a_new_window(application)
    slider = editor.value_sliders["angle_deg"]

    slider.slider.setSliderDown(True)  # the mouse takes the handle
    for step in (600, 700, 750):
        slider.slider.setValue(step)
        window.recompute_and_redraw()
        assert window.is_dragging()
        # The slow plots wait, faded; the ray fan and focus rays are live, so never faded (#360)
        live = {window.ray_fan_panel, window.focal_rays_panel.plot_widget}
        for fade in window.slow_plot_fades:
            assert fade.isEnabled() == (fade.parent() not in live)
    assert window.model.state.fields[0].angle_deg == pytest.approx(5.0)
    assert not window.model.history.can_undo

    slider.slider.setSliderDown(False)  # released
    assert not window.is_dragging() and window.update_timer.isActive()
    window.recompute_and_redraw()
    window.undo()
    assert window.model.state.fields[0].angle_deg == 0.0
    assert not window.model.history.can_undo
    window.close()


@pytest.mark.parametrize(
    ("attribute", "slider_ends", "box_ends"),
    [
        ("diameter_mm", (0.1, 50.0), (0.1, 200.0)),
        ("angle_deg", (-10.0, 10.0), (-45.0, 45.0)),
        ("vergence_dioptres", (-5.0, 5.0), (-50.0, 50.0)),
        ("offset_mm", (-25.0, 25.0), (-100.0, 100.0)),
        ("height_y_mm", (-25.0, 25.0), (-100.0, 100.0)),
        ("numerical_aperture", (0.001, 0.8), (0.001, 0.95)),
        ("wavelength_nm", (400.0, 1100.0), (300.0, 2000.0)),
    ],
)
def test_each_slider_covers_the_common_values_and_its_box_more(
    application, attribute, slider_ends, box_ends
):
    window, editor = editor_of_a_new_window(application)
    if attribute in ("height_y_mm", "numerical_aperture"):
        editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))
    slider = editor.value_sliders[attribute]
    ends = []
    for step in (0, slider.slider.maximum()):
        slider.slider.setValue(step)
        ends.append(getattr(window.model.state.selected_field, attribute))
    assert ends == pytest.approx(slider_ends)
    assert (slider.box.minimum(), slider.box.maximum()) == pytest.approx(box_ends)
    window.close()


def test_a_slider_with_zero_in_the_middle_snaps_to_it(application):
    window, editor = editor_of_a_new_window(application)
    slider = editor.value_sliders["vergence_dioptres"]
    slider.slider.setValue(800)
    slider.slider.setValue(507)  # close to the middle
    assert window.model.state.selected_field.vergence_dioptres == 0.0
    assert slider.slider.value() == 500
    slider.slider.setValue(400)
    assert window.model.state.selected_field.vergence_dioptres == pytest.approx(-1.0)
    window.close()


def test_colours_follow_the_values_under_a_rule(application):
    window, editor = editor_of_a_new_window(application)
    editor.add_button.click()
    editor.colour_rule_box.setCurrentIndex(editor.colour_rule_box.findData(ColourRule.ANGLE))
    assert len(set(field_colours(window.model.state))) == 1  # both at the same angle

    editor.value_boxes["angle_deg"].setValue(3.0)
    colours = field_colours(window.model.state)
    assert len(set(colours)) == 2
    window.recompute_and_redraw()
    assert [curve.opts["pen"].color().name() for curve in window.side_view.ray_curves] == colours
    window.close()


def test_picking_a_hue_changes_one_field_and_keeps_the_others(application):
    window, editor = editor_of_a_new_window(application)
    editor.add_button.click()
    editor.colour_rule_box.setCurrentIndex(editor.colour_rule_box.findData(ColourRule.ANGLE))
    editor.value_boxes["angle_deg"].setValue(3.0)
    window.recompute_and_redraw()
    before = field_colours(window.model.state)

    editor.colour_menu.popup(
        editor.wheel_button.mapToGlobal(editor.wheel_button.rect().bottomLeft())
    )
    application.processEvents()
    strip = editor.hue_strip
    magenta_x = strip.width() * 5.0 / 6.0
    press = QPointF(magenta_x, strip.height() / 2)
    QTest.mousePress(strip, Qt.MouseButton.LeftButton, pos=press.toPoint())
    assert window.is_dragging()
    QTest.mouseRelease(strip, Qt.MouseButton.LeftButton, pos=press.toPoint())
    assert not window.is_dragging()
    editor.colour_menu.close()

    after = field_colours(window.model.state)
    assert after[0] == before[0] and after[1] != before[1]
    red, green, blue = (int(after[1][start : start + 2], 16) for start in (1, 3, 5))
    assert red > 150 and blue > 150 and green < 40  # magenta
    assert window.model.state.colour_rule == ColourRule.CUSTOM

    window.recompute_and_redraw()
    window.undo()
    assert window.model.state.colour_rule == ColourRule.ANGLE
    assert field_colours(window.model.state) == before
    window.close()


def test_object_points_are_coloured_by_position_and_have_no_offset_rule(application):
    window, editor = editor_of_a_new_window(application)
    box = editor.colour_rule_box
    assert [box.itemText(row) for row in range(box.count())] == [
        "Automatic (by wavelength)", "Wavelength", "Angle", "Offset", "My choice",
    ]  # fmt: skip
    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))
    assert sorted(box.itemText(row) for row in range(box.count())) == [
        "Automatic (by wavelength)", "My choice", "Position", "Wavelength",
    ]  # fmt: skip
    window.close()


def test_colour_by_shows_the_automatic_rule_in_force(application):
    window, editor = editor_of_a_new_window(application)
    box = editor.colour_rule_box
    assert box.currentText() == "Automatic (by wavelength)"

    editor.add_button.click()
    editor.value_boxes["angle_deg"].setValue(3.0)  # a second angle: by angle
    assert box.currentText() == "Automatic (by angle)"
    assert box.currentData() == AUTOMATIC

    editor.value_boxes["wavelength_nm"].setValue(650.0)  # several of both: wavelength, stops
    assert box.currentText() == "Wavelength"
    assert not window.model.state.colour_rule_automatic
    editor.value_boxes["wavelength_nm"].setValue(555.0)  # one wavelength, two angles
    assert window.model.state.colour_rule == ColourRule.WAVELENGTH  # no longer follows
    assert [box.itemText(row) for row in range(box.count())][0] == "Automatic"

    box.setCurrentIndex(box.findData(AUTOMATIC))
    assert box.currentText() == "Automatic (by angle)"
    assert window.model.state.colour_rule_automatic
    window.close()


# ------------------------------------------------------------- a finite object (#29)


def test_the_field_window_switches_the_design_to_object_points(application):
    window = MainWindow(act508_model())
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    assert editor.form.isRowVisible(editor.paired_rows["offset"])

    editor.light_kind_box.setCurrentIndex(1)  # "Object points"
    window.recompute_and_redraw()  # completes the switch as one undo step
    state = window.model.state
    assert state.has_finite_object and not state.source_gap_locked
    assert not editor.form.isRowVisible(editor.paired_rows["offset"])
    # The table's values (#454) have no box of their own.
    assert not editor.form.isRowVisible(editor.value_sliders["height_x_mm"])
    assert not editor.form.isRowVisible(editor.value_sliders["numerical_aperture"])
    assert not editor.form.isRowVisible(editor.value_sliders["diameter_mm"])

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


def holds_its_longest_value(spin_box) -> bool:
    """Whether a spin box's text field (its line edit, where the text is drawn) is wide
    enough for the widest value of its range.

    Measured on the line edit, not with ``sizeHint()``: Linux CI lays the box out at its
    least width, 2 px short of its size hint (#262).
    """
    ends = (spin_box.minimum(), spin_box.maximum())
    texts = [spin_box.prefix() + spin_box.textFromValue(end) + spin_box.suffix() for end in ends]
    widest_px = max(spin_box.fontMetrics().horizontalAdvance(text) for text in texts)
    return spin_box.lineEdit().contentsRect().width() >= widest_px


def shows_its_current_text(box) -> bool:
    """Whether a drop-down is as wide as its style asks for the text it shows.

    Its size hint is for its longest text; that text's width is swapped for the current
    one's. On Linux the scan mirror's rows narrow the light drop-down below its hint (#262):
    too narrow for "Object points (finite object)", which never shows with a mirror, but
    not for the beams' text that it shows.
    """
    metrics = box.fontMetrics()
    widest_px = max(metrics.horizontalAdvance(box.itemText(index)) for index in range(box.count()))
    needed_px = box.sizeHint().width() - widest_px + metrics.horizontalAdvance(box.currentText())
    return box.width() >= needed_px


def shows_a_line_of_text(widget) -> bool:
    """Whether a widget is tall enough for one line of its font (it is not squeezed)."""
    return widget.height() >= widget.fontMetrics().height()


def test_the_light_drop_downs_fit_their_text_in_a_wider_font(application):
    window, editor = editor_of_a_new_window(application)
    window.resize(1920, 1000)  # the fill factor keeps its room, so a wider font needs the width
    for box in (editor.light_kind_box, editor.profile_box):
        box.setStyleSheet("font-size: 15px")  # wider than Linux's, with room to spare
    application.processEvents()
    for box in (editor.light_kind_box, editor.profile_box):  # #133: they grow with the font
        assert box.width() >= box.sizeHint().width()


def geometries(editor) -> dict[str, tuple]:
    """Where each control of the editor is, and how big: (x, y, width, height) in the editor."""
    controls = {
        "light": editor.light_kind_box,
        "profile": editor.profile_box,
        "fill group": editor.fill_group,
        "list": editor.field_list,
        "colour": editor.colour_rule_box,
        "rays": editor.rays_box,
        "fill stop": editor.fill_stop_box,
        "mirror": editor.mirror_box,
        **{name: slider for name, slider in editor.value_sliders.items()},
    }
    found = {}
    for name, widget in controls.items():
        corner = widget.mapTo(editor, widget.rect().topLeft())
        found[name] = (corner.x(), corner.y(), widget.width(), widget.height())
    found["editor"] = (0, 0, editor.width(), editor.height())
    return found


def test_a_gaussian_profile_brings_its_fill_in_and_moves_nothing(application):
    """The fill factor has its room from the start: it pops in and out, and no control of the
    panel moves or changes size (CLAUDE.md, "GUI conventions")."""
    window, editor = editor_of_a_new_window(application)
    application.processEvents()
    window.resize(1280, 800)
    application.processEvents()
    editor.profile_box.setCurrentIndex(editor.profile_box.findData(BeamProfile.UNIFORM))
    application.processEvents()
    assert not editor.fill_group.isVisibleTo(editor)
    before = geometries(editor)

    editor.profile_box.setCurrentIndex(editor.profile_box.findData(BeamProfile.GAUSSIAN))
    application.processEvents()
    assert editor.fill_group.isVisibleTo(editor)
    assert geometries(editor) == before

    # Object points have no profile at all: the light row keeps its places (the rows below it
    # are other values then, and share out the height afresh).
    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))
    application.processEvents()
    assert not editor.profile_box.isVisibleTo(editor)
    after = geometries(editor)
    assert after["light"][1] == before["light"][1]
    assert after["light"][3] == before["light"][3]
    window.close()


def test_the_light_drop_downs_and_the_number_boxes_have_room_for_their_text(application):
    window, editor = editor_of_a_new_window(application)
    for box in (editor.light_kind_box, editor.profile_box):
        assert box.height() >= COMBO_HEIGHT_PX
    boxes = [slider.box for slider in editor.value_sliders.values()]
    boxes += [editor.rays_box, editor.fill_box, editor.fill_fraction_box]
    for box in boxes:
        assert box.height() >= SPIN_BOX_HEIGHT_PX
        assert box.height() >= box.fontMetrics().height() + 6  # not tight around the text
        assert box.alignment() & Qt.AlignmentFlag.AlignVCenter  # the text is mid-height
    window.close()


def test_the_fill_fraction_is_under_the_fields_fill_the_stop_box(application):
    window, editor = editor_of_a_new_window(application)
    application.processEvents()
    window.resize(1280, 800)
    application.processEvents()
    before = geometries(editor)
    row, checkbox = editor.fill_fraction_row, editor.fill_stop_box
    window.model.set_stop(0)
    editor.fill_stop_box.setChecked(True)
    application.processEvents()
    assert editor.fill_fraction_row.isVisibleTo(editor)
    below = row.mapTo(editor, row.rect().topLeft()).y()
    assert below >= checkbox.mapTo(editor, checkbox.rect().bottomLeft()).y()
    assert row.mapTo(editor, row.rect().topLeft()).x() == checkbox.mapTo(editor, QPoint(0, 0)).x()
    # Advanced options use the compact sampling block's spare space. The
    # field selection and optical controls keep their positions.
    after = geometries(editor)
    for name in ("light", "profile", "list", "fill group"):
        assert after[name] == before[name], name
    window.close()


# ------------------------------------------------------------------ the scan mirror (#79)


def test_the_scan_mirror_turns_the_panel_into_a_scan_and_moves_nothing(application):
    window, editor = editor_of_a_new_window(application)
    window.resize(1280, 800)  # a small laptop screen
    application.processEvents()
    shown = lambda widget: widget.isVisibleTo(editor)  # noqa: E731
    count_box = editor.mirror_boxes["angle_count"]
    assert shown(editor.value_sliders["offset_mm"]) and not shown(count_box)
    assert not shown(editor.value_sliders["diameter_mm"])  # in the table (#454)
    application.processEvents()

    editor.mirror_box.setChecked(True)
    window.recompute_and_redraw()
    application.processEvents()
    for widget in (editor.colour_rule_box, editor.rays_box, count_box):  # none is squeezed
        assert shows_a_line_of_text(widget)
    for box in (editor.light_kind_box, editor.profile_box):  # nor is a drop-down's text cut
        assert shows_its_current_text(box)
    assert shown(editor.mirror_sliders["minor_diameter_mm"]) and shown(count_box)
    assert shown(editor.mirror_sliders["max_scan_angle_deg"])
    assert not shown(editor.value_sliders["diameter_mm"])
    assert not shown(editor.value_sliders["angle_deg"])
    assert not editor.value_sliders["offset_mm"].isEnabled()
    assert not editor.add_button.isEnabled() and editor.field_list.count() == 3
    assert window.side_view.source_label.toPlainText() == "scan mirror"
    assert sum(shape.isVisible() for shape in window.side_view.mirror.shapes) == 3
    assert "Scan mirror" in build_report_html(window.model)

    count_box.setValue(5)
    window.recompute_and_redraw()  # an undo step of its own
    editor.mirror_sliders["max_scan_angle_deg"].box.setValue(8.0)
    window.recompute_and_redraw()
    assert editor.field_list.count() == 5
    assert [light.angle_deg for light in window.model.state.fields] == [-8, -4, 0, 4, 8]
    assert editor.field_list.currentRow() == window.model.state.selected_field_index == 2

    window.undo()  # the largest angle
    assert window.model.state.scan_mirror.max_scan_angle_deg == 5.0
    window.undo()  # the number of angles
    assert editor.field_list.count() == 3 and count_box.value() == 3
    window.undo()  # the mirror
    window.recompute_and_redraw()
    application.processEvents()
    assert not editor.mirror_box.isChecked() and editor.field_list.count() == 1
    assert editor.value_sliders["offset_mm"].isEnabled() and editor.add_button.isEnabled()
    assert not any(shape.isVisible() for shape in window.side_view.mirror.shapes)

    editor.light_kind_box.setCurrentIndex(1)  # object points: no mirror to be had
    window.recompute_and_redraw()
    assert not editor.mirror_box.isEnabled()
    window.close()


# ------------------------------------------------------------------ the beam profile (#133)


def test_the_fill_factor_shows_with_a_gaussian_beam_and_can_be_undone(application):
    """#141: how much the Gaussian fills its edge, beside the profile."""
    window, editor = editor_of_a_new_window(application)
    application.processEvents()
    assert not editor.fill_group.isVisibleTo(editor)  # uniform light has none
    editor.profile_box.setCurrentIndex(editor.profile_box.findData(BeamProfile.GAUSSIAN))
    window.recompute_and_redraw()
    application.processEvents()
    assert editor.fill_group.isVisibleTo(editor) and editor.fill_box.value() == 1.0
    assert holds_its_longest_value(editor.fill_box)
    rms_at_1 = window.model.trace_fast().spot.rms_radius

    editor.fill_box.setValue(2.0)
    window.recompute_and_redraw()
    assert window.model.state.gaussian_fill_factor == 2.0
    assert window.model.trace_fast().spot.rms_radius != pytest.approx(rms_at_1, rel=1e-4)
    assert "1/e² diameter 2 ×" in build_report_html(window.model)

    window.undo()
    assert editor.fill_box.value() == 1.0 and window.model.state.gaussian_fill_factor == 1.0
    editor.light_kind_box.setCurrentIndex(1)  # object points are uniform
    window.recompute_and_redraw()
    assert not editor.fill_group.isVisibleTo(editor)
    window.close()


def test_the_beam_profile_is_chosen_beside_the_end_view(application):
    window, editor = editor_of_a_new_window(application)
    application.processEvents()
    box = editor.profile_box
    assert box.isVisibleTo(editor) and box.currentData() == BeamProfile.UNIFORM
    window.recompute_and_redraw()
    uniform_rms = window.model.trace_fast().spot.rms_radius

    box.setCurrentIndex(box.findData(BeamProfile.GAUSSIAN))
    window.show_in_bottom_right(window.right_tabs)  # the MTF's pane, under the field editor
    window.show_tab(window.mtf_panel)
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert window.model.state.beam_profile == BeamProfile.GAUSSIAN
    assert window.model.trace_fast().spot.rms_radius != pytest.approx(uniform_rms, rel=1e-3)
    limit = window.mtf_panel.limit_curve.getData()[1]
    assert limit is not None and limit.size
    assert "Beam profile" in build_report_html(window.model)

    window.undo()
    assert box.currentData() == BeamProfile.UNIFORM

    editor.mirror_box.setChecked(True)  # a mirror makes the beams Gaussian
    window.recompute_and_redraw()
    assert box.currentData() == BeamProfile.GAUSSIAN
    window.tools.escape()  # the plots come back in place of the field editor
    panel = window.back_aperture_panel
    window.show_tab(panel)
    panel.power_button.click()
    window.update_slow_plots()
    assert panel.stack.currentWidget() is panel.power_plot
    # No back aperture is marked, and the power off the mirror needs none.
    assert [curve.name() for curve in panel.power_plot.getPlotItem().listDataItems()] == [
        "off the mirror"
    ]

    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))
    window.recompute_and_redraw()
    assert not box.isVisibleTo(editor)  # object points are uniform
    window.close()


def test_the_scan_angle_is_said_to_be_the_optical_one(application):
    """Galvos are specified by their mechanical angle, which is half of it (#172)."""
    window, editor = editor_of_a_new_window(application)
    slider = editor.mirror_sliders["max_scan_angle_deg"]
    label = editor.form.labelForField(slider)

    assert label.text() == "Max optical scan angle (deg)"
    assert "mirror turns half" in label.toolTip() and slider.box.toolTip() == label.toolTip()


def test_the_round_across_the_beam_box_sets_the_field_and_is_greyed_out_when_it_does_nothing(
    application,
):
    window, editor = editor_of_a_new_window(application)
    application.processEvents()
    assert editor.round_box.isVisibleTo(editor) and editor.round_box.isEnabled()
    assert not editor.round_box.isChecked()

    editor.round_box.setChecked(True)
    assert window.model.state.fields[0].round_across_beam is True
    window.undo()  # undo replaces the state
    assert window.model.state.fields[0].round_across_beam is False
    assert not editor.round_box.isChecked()

    # Another field has its own setting, and the box follows the selected one.
    window.model.set_field_value(0, "round_across_beam", True)
    window.model.add_field()
    window.model.set_field_value(1, "round_across_beam", False)
    editor.refresh()
    assert not editor.round_box.isChecked()
    editor.field_list.setCurrentRow(0)
    assert editor.round_box.isChecked()

    # The stop and a scan mirror set the beams: each hides the box, for a row of its own.
    window.model.set_stop(0)
    window.model.set_fields_fill_stop(True)
    editor.refresh()
    assert not editor.round_box.isVisibleTo(editor)  # the fill fraction takes its row
    assert editor.fill_fraction_row.isVisibleTo(editor)
    window.model.set_fields_fill_stop(False)
    window.model.set_scan_mirror(True)
    editor.refresh()
    assert not editor.round_box.isVisibleTo(editor)  # the mirror's own row takes its place
    window.model.set_scan_mirror(False)

    # Object points have none.
    window.model.set_finite_object(True)
    editor.refresh()
    assert not editor.round_box.isVisibleTo(editor)
    window.close()


def test_the_underfilled_box_and_laser_diameter_set_the_mirror_and_follow_it(application):
    window, editor = editor_of_a_new_window(application)
    shown = lambda widget: widget.isVisibleTo(editor)  # noqa: E731
    laser_box = editor.laser_box
    assert not shown(editor.underfilled_box)  # only with a mirror

    editor.mirror_box.setChecked(True)
    application.processEvents()
    assert shown(editor.underfilled_box) and shown(laser_box)
    assert not shown(editor.round_box)
    assert not editor.underfilled_box.isChecked() and not laser_box.isEnabled()

    editor.underfilled_box.setChecked(True)
    assert window.model.state.scan_mirror.underfilled
    assert laser_box.isEnabled()
    laser_box.setValue(3.0)
    mirror = window.model.state.scan_mirror
    assert mirror.laser_diameter_mm == 3.0
    assert {beam.diameter_mm for beam in window.model.state.fields} == {3.0}
    assert "laser 3 mm" in build_report_html(window.model)

    window.undo()  # the diameter
    window.undo()  # the box
    assert not window.model.state.scan_mirror.underfilled
    assert not editor.underfilled_box.isChecked() and not laser_box.isEnabled()
    window.close()


def test_the_fill_fraction_box_shows_while_the_fields_fill_the_stop(application):
    window, editor = editor_of_a_new_window(application)
    application.processEvents()
    shown = lambda widget: widget.isVisibleTo(editor)  # noqa: E731
    assert not shown(editor.fill_fraction_row)

    window.model.set_stop(0)
    editor.fill_stop_box.setChecked(True)  # as the user does
    application.processEvents()
    assert shown(editor.fill_fraction_row) and not shown(editor.round_box)
    assert editor.fill_fraction_box.value() == 100

    editor.fill_fraction_box.setValue(40)
    assert window.model.state.stop_fill_fraction == pytest.approx(0.4)
    window.undo()
    assert window.model.state.stop_fill_fraction == 1.0
    assert editor.fill_fraction_box.value() == 100

    editor.fill_stop_box.setChecked(False)
    application.processEvents()
    assert not shown(editor.fill_fraction_row) and shown(editor.round_box)
    window.close()


def test_the_field_editor_shows_a_beams_vignetting_factors_read_only(application):
    """#222: a beam imported with Zemax's vignetting factors says so; one without shows nothing."""
    window = MainWindow(act508_model())
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    editor = window.field_editor
    window.model.state.fields = [
        BeamField(),
        BeamField(angle_deg=4.0, vignetting=VignettingFactors(decenter_y=-0.136, compress_x=0.25)),
    ]
    window.recompute_and_redraw()
    editor.field_list.setCurrentRow(0)
    application.processEvents()
    assert not editor.vignetting_label.isVisibleTo(editor)
    editor.field_list.setCurrentRow(1)
    application.processEvents()
    assert editor.vignetting_label.isVisibleTo(editor)
    text = editor.vignetting_label.text()
    assert "VDY -0.136" in text and "VCX 0.25" in text and "from the file" in text


def test_a_wavelength_a_black_box_has_no_data_for_is_refused_with_its_reason(application):
    """Release review: with a Whitebox part on the bench, typing a wavelength outside its fitted
    range was refused inside the Qt slot and lost: the box showed 555 nm, the beam stayed at
    850 nm and nothing said why. Now the reason is in the status bar and the box shows 850."""
    window = MainWindow(act508_model())
    window.show()
    model = window.model
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.insert_elements([model.make_lens("Thorlabs LSM54-850", front_z=200.0)])
    window.field_editor.refresh()
    wavelength_box = window.field_editor.value_sliders["wavelength_nm"].box

    wavelength_box.setValue(555.0)

    assert model.state.fields[0].wavelength_nm == 850.0
    assert wavelength_box.value() == 850.0
    assert "known only from 750 to 1070 nm" in window.statusBar().currentMessage()
    window.close()


def test_a_refused_light_switch_says_why_and_shows_the_fields_kind(application, monkeypatch):
    """Release review: a refusal of the "Light" switch was lost in the Qt slot, and the switch
    then showed object points while the fields were still beams."""
    window = MainWindow(act508_model())
    window.show()
    editor = window.field_editor

    def refuse(_finite: bool) -> None:
        raise ValueError("Not with this bench")

    monkeypatch.setattr(window.model, "set_finite_object", refuse)
    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))

    assert not window.model.state.has_finite_object
    assert editor.light_kind_box.currentData() is False
    assert window.statusBar().currentMessage() == "Not with this bench"
    window.close()


def test_the_light_switch_gives_object_points_with_a_black_box_first(application):
    """#273: the switch was impossible with a Whitebox part as the first lens."""
    window = MainWindow(act508_model())
    window.show()
    model = window.model
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.state.elements = []
    model.insert_elements([model.make_lens("Thorlabs LSM54-850", front_z=200.0)])
    model.state.source_z = model.state.elements[0].z  # the default: the source on the first lens
    window.field_editor.refresh()
    editor = window.field_editor

    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))

    assert model.state.has_finite_object
    assert editor.light_kind_box.currentData() is True
    window.close()


def test_wavelengths_button_gives_every_angle_every_wavelength_as_one_undo_step(application):
    """#137: the λ button's text becomes angles x wavelengths, the colour rule goes to
    wavelength, a bad text is refused with a message, and one undo takes it all back."""
    window, editor = editor_of_a_new_window(application)
    editor.add_button.click()
    window.model.set_field_value(1, "angle_deg", 3.0)
    window.model.record_undo_step()
    refusals = []
    editor.refused.connect(refusals.append)

    editor.set_wavelengths_from_text("486, 656 800")
    state = window.model.state
    assert [(f.angle_deg, f.wavelength_nm) for f in state.fields] == [
        (0.0, 486.0),
        (0.0, 656.0),
        (0.0, 800.0),
        (3.0, 486.0),
        (3.0, 656.0),
        (3.0, 800.0),
    ]
    assert editor.field_list.count() == 6
    assert state.colour_rule == ColourRule.WAVELENGTH

    editor.set_wavelengths_from_text("blue")
    editor.set_wavelengths_from_text("500, 500")
    editor.set_wavelengths_from_text("500, 100")  # outside the form's wavelength box
    assert len(refusals) == 3 and len(state.fields) == 6

    window.undo()
    assert [(f.angle_deg, f.wavelength_nm) for f in window.model.state.fields] == [
        (0.0, 555.0),
        (3.0, 555.0),
    ]
    window.close()


def test_the_wavelengths_dialog_offers_them_in_full(application, monkeypatch):
    """Accepting the dialog's text unchanged keeps every field: a wavelength shown rounded
    (1064.123 as 1064.12) would no longer match its fields, which would be made afresh."""
    window, editor = editor_of_a_new_window(application)
    window.model.set_field_value(0, "wavelength_nm", 1064.123)
    window.model.state.fields[0].colour = "#123456"
    offered = []

    def accept_unchanged(*args, text: str = "", **kwargs):
        offered.append(text)
        return text, True

    monkeypatch.setattr(QInputDialog, "getText", accept_unchanged)
    editor.ask_for_wavelengths()
    assert offered == ["1064.123"]
    assert window.model.state.fields[0].wavelength_nm == 1064.123
    assert window.model.state.fields[0].colour == "#123456"
    window.close()


def test_the_offset_in_x_is_edited_like_the_offset_in_y_and_survives_a_file(application, tmp_path):
    """#399: its box is always there, beside the y offset's; it undoes and is saved."""
    window, editor = editor_of_a_new_window(application)
    box = editor.value_sliders["offset_x_mm"].box
    assert box.isVisibleTo(editor) and holds_its_longest_value(box)

    box.setValue(2.5)
    window.recompute_and_redraw()
    assert window.model.state.fields[0].offset_x_mm == 2.5
    assert window.model.state.fields[0].offset_mm == 0.0

    window.undo()
    assert window.model.state.fields[0].offset_x_mm == 0.0
    assert box.value() == 0.0

    box.setValue(2.5)
    window.recompute_and_redraw()
    path = tmp_path / "sideways.raycrafter"
    window.model.save_project(path)
    window.model.load_project(path)
    assert window.model.state.fields[0].offset_x_mm == 2.5
    window.close()


def test_the_offset_in_x_box_stays_put_when_the_light_changes_kind(application):
    """Return to the same offset row after changing the light kind."""
    window, editor = editor_of_a_new_window(application)
    rows = ("diameter_mm", "angle_deg", "offset_mm", "offset_x_mm", "wavelength_nm")

    def geometry(attribute):
        return editor.value_sliders[attribute].geometry().topLeft()

    before = {name: geometry(name) for name in rows}
    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))
    application.processEvents()
    assert not editor.value_sliders["offset_x_mm"].box.isVisibleTo(editor)  # no beam, no offset
    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(False))
    application.processEvents()
    assert {name: geometry(name) for name in rows} == before
    assert editor.value_sliders["offset_x_mm"].box.toolTip() == "Offset in x"
    assert editor.value_sliders["offset_mm"].box.toolTip() == "Offset in y"
    # x and y on one row (#454)
    assert editor.form.labelForField(editor.paired_rows["offset"]).text() == "Offset (mm)"
    assert geometry("offset_x_mm").x() < geometry("offset_mm").x()
    window.close()


def test_the_field_selector_is_disabled_with_only_one_field(application):
    """#454: with one field there is nothing to choose."""
    window = MainWindow(act508_model())
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    box = window.context_bar.page_of_tool[Tool.ADD_FIELD].findChild(QComboBox, "fieldSelector")
    assert not box.isEnabled()
    window.field_editor.add_button.click()
    application.processEvents()
    assert box.isEnabled()
    window.close()


def test_end_view_moves_the_beam_in_one_undoable_drag(application):
    """#454: the end view alone, square, with one scale for x and y; dragging it moves the
    beam (or object point) in x and y, as one step to undo."""
    window, editor = editor_of_a_new_window(application)
    sketch = editor.field_sketch
    assert sketch.isVisibleTo(editor)
    assert not hasattr(editor, "view_buttons")
    assert not editor.value_sliders["angle_deg"].slider.isVisibleTo(editor)
    assert editor.field_list.isVisibleTo(editor)
    assert editor.settings_panel.isVisibleTo(editor)

    sketch.resize(220, 140)  # wider than tall: the plot is still square
    sketch.repaint()
    square = sketch.square()
    assert square.width() == square.height() >= 120  # the height, less the labels' row
    assert square.center().x() == 110

    def drag(dx, dy):
        sketch.repaint()
        point = sketch.handle.toPoint()
        QTest.mousePress(sketch, Qt.MouseButton.LeftButton, pos=point)
        assert window.is_dragging()
        QTest.mouseMove(sketch, point + QPoint(dx, dy))
        window.recompute_and_redraw()
        QTest.mouseRelease(sketch, Qt.MouseButton.LeftButton, pos=point + QPoint(dx, dy))
        assert not window.is_dragging()
        window.recompute_and_redraw()

    drag(8, -8)
    light = window.model.state.selected_field
    assert light.offset_x_mm > 0 and light.offset_mm > 0
    assert light.offset_x_mm == pytest.approx(light.offset_mm, abs=0.11)  # one scale
    window.undo()
    assert window.model.state.selected_field.offset_x_mm == 0
    assert window.model.state.selected_field.offset_mm == 0
    application.processEvents()

    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))
    application.processEvents()
    drag(0, -8)
    assert window.model.state.selected_field.height_y_mm > 0

    # The ray settings are shown beside the end view, with no drill-down (#454).
    assert editor.settings_panel.isVisibleTo(editor) and sketch.isVisibleTo(editor)
    window.close()


def test_end_view_shows_the_side_views_height_whatever_the_beam(application):
    """#454: the end view's half-width is a quarter more than the side view's half-height. A
    beam moved beyond it, where there are no lenses, does not rescale it: its handle waits on
    the edge."""
    from raycrafter.gui.field_sketch import end_view_extent_mm

    assert end_view_extent_mm(32) == 40
    assert end_view_extent_mm(25.4) == 32  # 31.75, up to a whole mm
    assert end_view_extent_mm(4) == 5

    window, editor = editor_of_a_new_window(application)
    window.recompute_and_redraw()
    sketch = editor.field_sketch
    assert sketch.extent_mm == end_view_extent_mm(window.side_view.y_range[1])
    before = sketch.extent_mm
    editor.value_boxes["offset_x_mm"].setValue(90)
    window.recompute_and_redraw()
    sketch.repaint()
    assert sketch.extent_mm == before
    assert sketch.handle.x() == sketch.square().right()
    window.close()


def _cell_point(table, row, column):
    """The middle of a cell of the field table, in its viewport."""
    from raycrafter.gui.field_table import column_rect

    return column_rect(table.visualItemRect(table.item(row)), column).center()


def _type_in_open_cell(application, table, text, key=Qt.Key.Key_Return):
    """Type ``text`` in the table's open number box, then press ``key``."""
    application.processEvents()
    editor = application.focusWidget()
    assert editor.lineEdit().width() > 20  # not collapsed: what is typed can be seen
    editor.lineEdit().selectAll()
    QTest.keyClicks(editor, text)
    QTest.keyClick(editor, key)
    application.processEvents()


def test_field_table_values_are_edited_in_place(application):
    """#454: a click on a value makes it the current cell, and typing replaces it; the value
    goes to the field, as one step to undo. A second click edits it, Tab moves on to the
    row's next value, left and right move the current cell."""
    window, editor = editor_of_a_new_window(application)
    table = editor.field_list
    editor.add_button.click()
    window.recompute_and_redraw()
    table.setCurrentRow(0)
    application.processEvents()

    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=_cell_point(table, 1, 3))
    assert table.currentRow() == 1 and table.current_column == 3 and not table.is_editing()
    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=_cell_point(table, 0, 3))
    assert table.currentRow() == 0 and not table.is_editing()
    QTest.keyClick(table, Qt.Key.Key_4)  # typing starts the new value
    assert table.is_editing()
    QTest.keyClick(application.focusWidget(), Qt.Key.Key_Return)
    application.processEvents()
    window.recompute_and_redraw()
    fields = window.model.state.fields
    assert fields[0].angle_deg == 4 and fields[1].angle_deg == 0
    assert editor.value_boxes["angle_deg"].value() == 4
    window.undo()
    assert window.model.state.fields[0].angle_deg == 0

    # The name is not edited; left goes from the angle to the wavelength; a second click
    # on a value edits it; Tab goes from the wavelength to the width.
    assert not table.edit_cell(0, 0)
    table.setFocus()
    QTest.keyClick(table, Qt.Key.Key_Left)
    QTest.keyClick(table, Qt.Key.Key_Left)
    assert table.current_column == 1 and not table.is_editing()
    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=_cell_point(table, 0, 1))
    assert table.is_editing() and table.current_column == 1
    _type_in_open_cell(application, table, "600", Qt.Key.Key_Tab)
    assert table.current_column == 2
    _type_in_open_cell(application, table, "7")
    window.recompute_and_redraw()
    light = window.model.state.fields[0]
    assert light.wavelength_nm == 600 and light.diameter_mm == 7
    window.close()


def test_field_table_edit_goes_to_every_selected_row(application):
    """#454: with several rows selected, a value typed in one goes to all of them, as one step
    to undo."""
    window, editor = editor_of_a_new_window(application)
    table = editor.field_list
    for _ in range(2):
        editor.add_button.click()
    window.recompute_and_redraw()
    table.setCurrentRow(0)
    table.item(1).setSelected(True)
    application.processEvents()
    assert table.selected_rows() == [0, 1]

    # A click on a value of a row of the selection edits it and keeps the selection.
    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=_cell_point(table, 1, 3))
    assert table.is_editing() and table.selected_rows() == [0, 1]
    _type_in_open_cell(application, table, "3")
    window.recompute_and_redraw()
    assert [light.angle_deg for light in window.model.state.fields] == [3, 3, 0]
    window.undo()
    assert [light.angle_deg for light in window.model.state.fields] == [0, 0, 0]
    window.close()


def test_the_table_holds_vergence_and_both_heights(application):
    """#454: a beam's vergence is the table's last column; an object point's x and y heights
    are both in the table, and none of these has a box below it."""
    window, editor = editor_of_a_new_window(application)
    table = editor.field_list
    assert [label.text() for label in editor.column_labels][-1] == "Vergence"
    assert table.edit_cell(0, 4)
    _type_in_open_cell(application, table, "0.5")
    assert window.model.state.fields[0].vergence_dioptres == 0.5
    assert not editor.form.isRowVisible(editor.value_sliders["vergence_dioptres"])

    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(True))
    window.recompute_and_redraw()
    application.processEvents()
    assert [label.text() for label in editor.column_labels][2:4] == ["Height x", "Height y"]
    assert table.edit_cell(0, 2)
    _type_in_open_cell(application, table, "1.5")
    assert window.model.state.fields[0].height_x_mm == 1.5
    for attribute in ("height_x_mm", "height_y_mm", "numerical_aperture"):
        assert not editor.form.isRowVisible(editor.value_sliders[attribute])
    window.close()


def open_and_commit_cell(table, row, column):
    """Open a value's box and commit it untouched, as Enter or clicking elsewhere does."""
    table.current_column = column
    index = table.model().index(row, 0)
    delegate = table.cell_delegate
    editor = delegate.createEditor(table.viewport(), None, index)
    delegate.setEditorData(editor, index)
    delegate.setModelData(editor, table.model(), index)


def test_a_cell_opened_and_left_alone_changes_nothing(application):
    """#454: the box's rounding and the other selected rows must not take the value."""
    model = act508_model()
    for _ in range(2):
        model.add_field()
    wavelengths = [486.1, 587.6, 656.3]
    for light, wavelength in zip(model.state.fields, wavelengths, strict=True):
        light.wavelength_nm = wavelength
    window = MainWindow(model)
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    table = window.field_editor.field_list
    table.selectAll()

    open_and_commit_cell(table, 2, 1)

    assert [light.wavelength_nm for light in model.state.fields] == wavelengths
    window.close()


def test_the_table_shows_the_width_the_stop_sets(application):
    """#454: with "Fields fill the stop" the stored width is not the one traced."""
    model = act508_model()
    model.add_aperture(20.0)
    model.set_stop(1)
    model.set_fields_fill_stop(True)
    window = MainWindow(model)
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    window.recompute_and_redraw()
    table = window.field_editor.field_list

    assert table.stop_set_values(0).diameter_mm != pytest.approx(model.state.fields[0].diameter_mm)
    assert not table.may_edit(2)

    model.set_fields_fill_stop(False)
    window.recompute_and_redraw()
    assert table.stop_set_values(0) is None
    window.close()


def test_a_bench_click_with_the_catalogue_open_selects_the_element(application):
    """#454: after a placement the catalogue stays open; a click on the bench is for the
    element clicked, whose settings must show."""
    window = MainWindow(act508_model())
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    assert window.side_view.placement is None

    window.side_view.set_selected_element(0)

    assert window.tools.tool == Tool.MOVE
    assert window.side_view.selected_index == 0
    window.close()
