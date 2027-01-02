"""GUI tests: the datasheet objective (#355): its tool and drawer (#587; the diagram's own tests
are in ``test_objective_sketch``), how it is drawn and picked on the bench, and the menus that
must not offer it what it cannot do."""

import importlib.util

import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialog, QPushButton

from raycrafter.core.element_drawing import element_stamp, objective_shape
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.objective_field_limit import FieldFalloff, FrontAperture
from raycrafter.gui.bench_viewer import element_rows
from raycrafter.gui.lens_shapes import LensShape, drawn_extent_z
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.objective_panel import falloff_from_text, falloff_text, medium_name
from raycrafter.gui.tool_palette import CUSTOM_FAMILY, Tool
from tests.act508 import act508_model

from .helpers import NARROW_SCREEN_PX, WIDEST_MINIMUM_PX, FakeClick, element_menu_action


def new_window(application) -> MainWindow:
    window = MainWindow()
    window.show()
    application.processEvents()
    return window


def click_at(window: MainWindow, z_mm: float, y_mm: float = 0.0) -> None:
    side_view = window.side_view
    point = side_view.getPlotItem().vb.mapViewToScene(QPointF(z_mm, y_mm))
    side_view.on_scene_clicked(FakeClick(point))
    window.recompute_and_redraw()


def place_objective(window: MainWindow, z_mm: float = 200.0) -> int:
    window.tool_palette.tool_actions[Tool.ADD_OBJECTIVE].trigger()
    click_at(window, z_mm)
    return window.side_view.selected_index


def menu_texts(window: MainWindow, index: int) -> list[str]:
    return [action.text() for action in window.build_element_menu(index).actions()]


def choose(box, text: str) -> None:
    """Choose a row of a drop-down as the user does."""
    row = box.findText(text)
    box.setCurrentIndex(row)
    box.activated.emit(row)


def type_in(box, text: str) -> None:
    """Type a number over the one in a box, without Enter."""
    box.selectAll()
    QTest.keyClicks(box.lineEdit(), text)


def test_the_objective_tool_has_its_own_button_and_drawer(application):
    window = new_window(application)
    palette = window.tool_palette
    action = palette.tool_actions[Tool.ADD_OBJECTIVE]
    assert action.isVisible() and action.toolTip() == "Add datasheet objective (O)"
    assert Tool.ADD_OBJECTIVE not in CUSTOM_FAMILY
    texts = [action.text() for action in palette.custom_family_menu.actions()]
    assert not any("objective" in text.lower() for text in texts)

    action.trigger()
    assert window.tools.tool == Tool.ADD_OBJECTIVE
    assert not window.objective_drawer.isHidden() and window.custom_drawer.isHidden()
    assert "Click on the axis to place Objective f=9 mm NA 0.8" in (
        window.statusBar().currentMessage()
    )
    placement = window.side_view.placement
    point = window.side_view.getPlotItem().vb.mapViewToScene(QPointF(200.0, 0.0))
    window.side_view.move_ghost(placement, point)  # drawn once the pointer is over the plot
    assert placement.elements[0].is_objective and placement.ghosts[0].stamp is not None

    window.tools.escape()
    assert window.objective_drawer.isHidden() and window.side_view.placement is None
    window.close()


def test_there_is_no_dialog_no_row_in_the_bar_and_no_form_among_the_custom_parts(application):
    """#587 replaced each of these ways in by the one drawer."""
    assert importlib.util.find_spec("raycrafter.gui.objective_settings") is None
    window = new_window(application)
    bar = window.context_bar
    assert Tool.ADD_OBJECTIVE not in bar.page_of_tool and not hasattr(bar, "objective_settings")
    assert set(window.custom_parts_panel.forms) == {"lens", "mirror", "tunable lens"}

    place_objective(window)
    assert bar.pages.currentWidget() is bar.empty_page.parentWidget()
    panel = window.objective_panel
    assert not panel.findChildren(QPushButton) and not panel.findChildren(QDialog)
    window.close()


def test_the_tool_places_an_objective_with_the_drawers_values_and_selects_it(application):
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_OBJECTIVE].trigger()
    panel = window.objective_panel
    panel.na_box.setValue(0.5)  # the next objective's
    panel.pupil_distance_box.setValue(12.0)
    choose(panel.kind_box, "Front aperture")
    panel.front_diameter_box.setValue(1.5)
    panel.front_distance_box.setValue(0.4)
    ghost = window.side_view.placement.elements[0]
    wanted = AplanaticObjective(9.0, 0.5, 1.0, 0.6, None, 12.0, FrontAperture(1.5, 0.4))
    assert ghost.objective == wanted
    assert "NA 0.5" in window.statusBar().currentMessage()  # the hint names what is placed

    click_at(window, 200.0)
    placed = window.model.state.elements[window.side_view.selected_index]
    assert placed.objective == wanted and placed.provenance == "datasheet-only"
    assert window.tools.tool == Tool.MOVE
    assert not window.objective_drawer.isHidden()  # now for the one placed
    assert panel.note_label.text() == placed.name and panel.objective == wanted

    # The tool starts again from the same values, whatever the one on the bench becomes.
    panel.na_box.setValue(0.6)
    window.tool_palette.tool_actions[Tool.ADD_OBJECTIVE].trigger()
    assert panel.na_box.value() == 0.5 and placed.objective.numerical_aperture == 0.6
    window.close()


def test_the_drawer_opens_for_a_selected_objective_and_closes_with_the_selection(application):
    window = new_window(application)
    index = place_objective(window)
    window.side_view.set_selected_element(None)
    assert window.objective_drawer.isHidden()
    window.side_view.set_selected_element(index)
    assert not window.objective_drawer.isHidden()
    other = next(i for i in range(len(window.model.state.elements)) if i != index)
    window.side_view.set_selected_element(other)
    assert window.objective_drawer.isHidden()
    window.close()


def test_the_drawer_edits_the_selected_objective_and_each_run_is_one_undo_step(application):
    window = new_window(application)
    # A frozen clock: on a slow machine a redraw between two edits of a run could take longer
    # than the history's merge window, which would split the run into two undo steps.
    window.model.history._clock = lambda: 0.0
    index = place_objective(window)
    panel = window.objective_panel
    placed = window.model.state.elements[index]
    assert panel.focal_length_box.value() == 9.0
    assert medium_name(placed.objective.object_index) == "Air"

    panel.focal_length_box.setValue(10.0)
    application.processEvents()
    panel.focal_length_box.setValue(12.0)  # a run in one box: one undo step
    application.processEvents()
    assert placed.objective.focal_length_mm == 12.0
    assert placed.semi_aperture == pytest.approx(0.8 * 12.0)  # back aperture 2 f NA / 2
    assert "f=12 mm" in placed.name and panel.note_label.text() == placed.name

    choose(panel.medium_box, "Water")
    assert placed.objective.object_index == pytest.approx(1.333)
    assert panel.index_box.value() == pytest.approx(1.333)
    application.processEvents()
    panel.working_distance_box.setValue(0.0)  # "not stated"
    assert placed.objective.working_distance_mm is None
    application.processEvents()
    panel.pupil_diameter_box.setValue(15.0)
    application.processEvents()
    assert placed.objective.pupil_diameter_mm == 15.0

    # Undo shows in the drawer and its diagram, with the objective still selected.
    def objective() -> AplanaticObjective:
        shown = window.model.state.elements[index].objective
        assert window.side_view.selected_index == index
        assert not window.objective_drawer.isHidden()
        assert panel.objective == panel.sketch.objective == shown
        return shown

    window.undo()  # the back aperture
    assert objective().pupil_diameter_mm is None and panel.pupil_diameter_box.text() == "auto"
    window.undo()  # the working distance
    assert objective().working_distance_mm == 0.6 == panel.working_distance_box.value()
    window.undo()  # the medium
    assert objective().object_index == 1.0 and panel.medium_box.currentText() == "Air"
    window.undo()  # the whole run of focal lengths
    assert objective().focal_length_mm == 9.0 == panel.focal_length_box.value()
    window.redo()
    assert objective().focal_length_mm == 12.0
    window.close()


def test_undoing_the_placement_closes_the_drawer(application):
    window = new_window(application)
    place_objective(window)
    window.undo()
    assert not any(element.is_objective for element in window.model.state.elements)
    assert window.objective_drawer.isHidden() and window.side_view.selected_index is None
    window.close()


def test_a_change_made_elsewhere_shows_in_the_open_drawer(application):
    """An agent's edit redraws the whole design; the API's may only ask for an update."""
    window = new_window(application)
    index = place_objective(window)
    panel = window.objective_panel
    changed = AplanaticObjective(20.0, 0.5, 1.0, 2.0, None, None, FrontAperture(3.0, 2.0))
    window.model.set_objective(index, changed)
    window.show_new_design()
    assert window.side_view.selected_index == index and not window.objective_drawer.isHidden()
    assert panel.objective == panel.sketch.objective == changed
    assert panel.focal_length_box.value() == 20.0 and panel.front_diameter_box.value() == 3.0

    window.model.set_objective(index, AplanaticObjective(30.0, 0.5))
    window.request_update()
    window.recompute_and_redraw()
    assert panel.focal_length_box.value() == 30.0 and panel.sketch.objective.focal_length_mm == 30.0
    assert panel.kind_box.currentText() == "No field limit"
    window.close()


def test_an_agents_edit_of_something_else_keeps_what_is_being_typed(application):
    window = new_window(application)
    index = place_objective(window)
    panel = window.objective_panel
    other = next(i for i in range(len(window.model.state.elements)) if i != index)

    def edit_the_other() -> None:
        window.model.move_to(other, window.model.state.elements[other].z + 1.0)
        window.show_new_design()
        window.recompute_and_redraw()

    choose(panel.kind_box, "Fall-off table")
    panel.falloff_edit.setPlainText("0 1\n0.3 0.5\n0.6")  # the last row is not finished
    panel.na_box.setValue(1.2)  # refused in air
    type_in(panel.focal_length_box, "12")
    edit_the_other()
    assert panel.falloff_edit.toPlainText().endswith("0.6") and panel.na_box.value() == 1.2
    assert panel.focal_length_box.text().startswith("12") and panel.message.text()

    choose(panel.medium_box, "Water")  # and it is all still applied
    placed = window.model.state.elements[index].objective
    assert (placed.numerical_aperture, placed.object_index) == (1.2, 1.333)

    window.side_view.set_selected_element(None)  # but selecting it anew starts afresh
    window.side_view.set_selected_element(index)
    assert not panel.message.text()
    window.close()


@pytest.mark.parametrize("tool", [Tool.ADD_FIELD, Tool.ADD_MEDIUM, Tool.ADD_WINDOW])
def test_an_undo_with_another_tool_does_not_select_the_objective_again(application, tool):
    """It was selected, and its drawer opened, though the user had gone on to something else."""
    window = new_window(application)
    place_objective(window)
    window.objective_panel.na_box.setValue(0.7)
    window.recompute_and_redraw()
    window.tools.choose_tool(tool)
    window.undo()
    assert window.side_view.selected_index is None and window.objective_drawer.isHidden()
    window.close()


def test_changing_one_value_keeps_the_others_as_they_are_not_as_their_boxes_round_them(application):
    window = new_window(application)
    index = place_objective(window)
    window.model.set_objective(
        index,
        AplanaticObjective(8.9812, 0.8, 1.0, 1.23456, None, None, FrontAperture(4.0, 1.23456)),
    )
    window.show_new_design()
    panel = window.objective_panel
    panel.na_box.setValue(0.7)
    panel.front_diameter_box.setValue(3.0)
    assert window.model.state.elements[index].objective == AplanaticObjective(
        8.9812, 0.7, 1.0, 1.23456, None, None, FrontAperture(3.0, 1.23456)
    )
    window.close()


def test_an_arrow_press_changes_a_value_by_a_useful_step(application):
    """A step of 1 took the NA from 0.8 to 1.8, which no medium allows."""
    window = new_window(application)
    index = place_objective(window)
    panel = window.objective_panel
    choose(panel.kind_box, "Front aperture")
    panel.front_diameter_box.setValue(2.0)
    for box in (
        panel.na_box,
        panel.index_box,
        panel.working_distance_box,
        panel.front_diameter_box,
    ):
        box.stepUp()
        assert not panel.message.text()
    placed = window.model.state.elements[index].objective
    values = (placed.numerical_aperture, placed.object_index, placed.working_distance_mm)
    assert values == pytest.approx((0.85, 1.01, 0.7))
    assert placed.field_limit.diameter_mm == pytest.approx(2.1)
    window.close()


def test_editing_marks_the_design_unsaved(application, discard_unsaved_changes):
    window = new_window(application)
    index = place_objective(window)
    window.model.mark_saved()
    assert not window.model.has_unsaved_changes()
    window.objective_panel.na_box.setValue(0.6)
    assert window.model.has_unsaved_changes()
    assert window.model.state.elements[index].objective.numerical_aperture == 0.6
    window.close()


def test_the_diagram_follows_a_number_while_it_is_typed(application):
    window = new_window(application)
    index = place_objective(window)
    panel = window.objective_panel
    before = window.model.state.elements[index].objective

    type_in(panel.na_box, "0.")  # unfinished: nothing changes and nothing is said
    assert panel.sketch.objective == before and not panel.message.text()
    QTest.keyClicks(panel.na_box.lineEdit(), "5")
    assert panel.sketch.objective.numerical_aperture == 0.5
    assert window.model.state.elements[index].objective == before  # until it is finished
    QTest.keyClick(panel.na_box.lineEdit(), Qt.Key.Key_Return)
    assert window.model.state.elements[index].objective.numerical_aperture == 0.5

    choose(panel.kind_box, "Front aperture")
    type_in(panel.front_diameter_box, "0.4")
    assert panel.sketch.objective.field_limit.diameter_mm == 0.4
    type_in(panel.pupil_distance_box, "33")
    assert panel.sketch.objective.pupil_distance_mm == 33.0
    window.close()


def test_a_refused_value_is_explained_and_applied_once_it_can_be(application):
    """The diagram and the objective stay as they were; NA 1.0 and then Water is a water
    immersion objective."""
    window = new_window(application)
    index = place_objective(window)
    panel = window.objective_panel
    before = window.model.state.elements[index].objective

    type_in(panel.na_box, "1.0")
    assert "numerical aperture must be" in panel.message.text()
    assert panel.sketch.objective == before
    QTest.keyClick(panel.na_box.lineEdit(), Qt.Key.Key_Return)
    window.recompute_and_redraw()  # a redraw does not take it out of the box
    assert panel.na_box.value() == 1.0 and "numerical aperture must be" in panel.message.text()
    assert window.model.state.elements[index].objective == panel.sketch.objective == before

    choose(panel.medium_box, "Water")
    placed = window.model.state.elements[index].objective
    assert (placed.numerical_aperture, placed.object_index) == (1.0, 1.333)
    assert not panel.message.text() and panel.sketch.objective == placed

    # Selecting it again shows it as it is.
    panel.working_distance_box.setValue(400.0)
    assert "working distance" in panel.message.text()
    window.side_view.set_selected_element(None)
    window.side_view.set_selected_element(index)
    assert panel.working_distance_box.value() == 0.6 and not panel.message.text()

    # The same for the one to be placed: the tool's values stay as they were.
    window.tool_palette.tool_actions[Tool.ADD_OBJECTIVE].trigger()
    panel.na_box.setValue(1.2)
    assert "numerical aperture must be" in panel.message.text()
    assert window.tools.objectives.next_objective.numerical_aperture == 0.8
    assert window.side_view.placement.elements[0].objective.numerical_aperture == 0.8
    window.close()


def test_the_limits_are_set_in_the_drawer(application):
    window = new_window(application)
    index = place_objective(window)
    panel = window.objective_panel

    def placed() -> AplanaticObjective:
        return window.model.state.elements[index].objective

    panel.pupil_distance_box.setValue(12.0)
    assert placed().pupil_distance_mm == 12.0
    panel.pupil_distance_box.setValue(0.0)
    assert placed().pupil_distance_mm is None and panel.pupil_distance_box.text() == "f"

    # A new objective's limit is automatic: the front aperture's boxes show it, and follow f.
    assert panel.kind_box.currentText() == "Automatic"
    automatic_mm = 2 * (0.6 * 0.8 / 0.6 + 9.0 * 11 / 180)  # cone radius + field radius
    assert panel.front_diameter_box.value() == pytest.approx(automatic_mm, abs=1e-3)
    panel.focal_length_box.setValue(18.0)
    assert panel.front_diameter_box.value() == pytest.approx(automatic_mm + 1.1, abs=1e-3)
    panel.focal_length_box.setValue(9.0)

    # Chosen as the user's own, the front aperture starts from the same numbers.
    choose(panel.kind_box, "Front aperture")
    offered = placed().field_limit
    assert offered.distance_mm == 0.6
    assert offered.diameter_mm == pytest.approx(automatic_mm)
    assert panel.sketch.curve.shares[0] == pytest.approx(1.0)
    panel.front_diameter_box.setValue(1.2)
    panel.front_distance_box.setValue(0.5)
    assert placed().field_limit == FrontAperture(1.2, 0.5)
    panel.front_distance_box.setValue(100.0)
    assert "front aperture must lie in front" in panel.message.text()
    assert placed().field_limit == FrontAperture(1.2, 0.5)

    choose(panel.kind_box, "Fall-off table")
    assert placed().field_limit == FieldFalloff((0.0, 0.8), (1.0, 0.0))
    panel.falloff_edit.setPlainText("0 1\n0.5, 0.9\n1 0")
    table = FieldFalloff((0.0, 0.5, 1.0), (1.0, 0.9, 0.0))
    assert placed().field_limit == table and not panel.message.text()
    for text, problem in (
        ("0 1\n1 1.5", "never rise"),
        ("0 1\nx", 'not "x"'),
        ("0 1", "two rows"),
        ("0 1\n1 a", "not two numbers"),
        ("0.1 1\n1 0", "The table's heights must start at 0"),
    ):
        panel.falloff_edit.setPlainText(text)
        assert problem in panel.message.text() and "Falloff" not in panel.message.text()
        assert placed().field_limit == panel.sketch.objective.field_limit == table
    panel.na_box.setValue(0.7)  # another value is still applied, and the table still wrong
    assert placed().numerical_aperture == 0.7 and "The table's" in panel.message.text()

    # Selected again, the drawer shows the table the objective has.
    window.side_view.set_selected_element(None)
    window.side_view.set_selected_element(index)
    assert panel.kind_box.currentText() == "Fall-off table" and not panel.message.text()
    assert falloff_from_text(panel.falloff_edit.toPlainText()) == table
    assert falloff_text(FieldFalloff((0.0, 1.0), (1.0, 0.0))) == "0  1\n1  0"
    choose(panel.kind_box, "No field limit")
    assert placed().field_limit is None and panel.sketch.curve is None
    window.close()


def test_the_objective_is_drawn_as_a_labelled_body_not_as_a_thin_lens(application):
    window = new_window(application)
    index = place_objective(window)
    lens = window.model.state.elements[index]
    graphics = window.side_view.element_graphics[index]
    assert isinstance(graphics.shape, LensShape) and not graphics.shape.paraxial
    assert graphics.shape.stamp is not None
    assert element_stamp(lens).text == "f 9 mm  NA 0.8"

    shape = objective_shape(lens)
    # A lens stands in front of it on this bench, so it was put down with its front to the right
    assert lens.is_objective_to_sample
    assert drawn_extent_z(lens) == (shape.back_z, shape.front_z)
    assert shape.back_z < lens.z < shape.front_z
    # The grab region is the body, and dragging it by the front moves the principal plane.
    assert graphics.region.getRegion() == pytest.approx((shape.back_z, shape.front_z))
    assert graphics.requested_front_z() == pytest.approx(lens.z)
    window.close()


def test_the_pointer_picks_the_objective_anywhere_over_its_body(application):
    window = new_window(application)
    index = place_objective(window)
    lens = window.model.state.elements[index]
    shape = objective_shape(lens)
    side_view = window.side_view
    middle = 0.5 * (shape.shoulder_z + shape.back_z)
    assert side_view.element_index_at(QPointF(middle, 0.0)) == index
    assert side_view.element_index_at(QPointF(middle, 0.5 * shape.barrel_radius)) == index
    assert side_view.element_index_at(QPointF(middle, 1.5 * shape.barrel_radius)) is None
    assert side_view.element_index_at(QPointF(shape.front_z + 5.0, 0.0)) != index
    window.close()


def test_selecting_an_objective_does_not_open_the_aberrations_and_its_menu_is_short(
    application,
):
    window = new_window(application)
    index = place_objective(window)
    assert window.aberrations.lens is None  # no ideal thin lens to give aberrations to
    texts = menu_texts(window, index)
    assert not any(text.startswith("Aberrations") for text in texts)
    assert not any(text.startswith(("Replace", "Swap", "Make Plossl", "Save as")) for text in texts)
    assert "Aperture stop" not in texts
    assert "Name…" in texts and "Back aperture" in texts
    window.close()


def test_flipped_it_is_drawn_and_described_the_other_way_round(application):
    window = new_window(application)
    index = place_objective(window)
    panel = window.tools.objectives.panel
    there = objective_shape(window.model.state.elements[index])
    was_to_sample = panel.sketch.to_sample
    action = element_menu_action(window, index, "Flip\tF")
    assert action.isEnabled()
    action.trigger()
    window.finish_pending_redraw()
    lens = window.model.state.elements[index]
    back = objective_shape(lens)
    assert lens.flipped is not was_to_sample
    assert back.front_z - lens.z == pytest.approx(lens.z - there.front_z)
    assert panel.sketch.to_sample is lens.flipped
    region = window.side_view.element_graphics[index].region.getRegion()
    assert region == pytest.approx((back.start_z, back.end_z))
    window.model.undo()
    window.close()


def test_the_hover_text_names_the_provenance_with_option_held(application, monkeypatch):
    window = new_window(application)
    index = place_objective(window)
    monkeypatch.setattr("raycrafter.gui.side_view_hover.option_key_held", lambda: True)
    window.side_view.hovered_index = index
    window.side_view._place_hover_tag()
    assert "datasheet-only" in window.side_view.name_tag.textItem.toPlainText()
    window.close()


def test_the_bench_list_says_what_the_objective_is(application):
    window = new_window(application)
    index = place_objective(window)
    rows = element_rows(window.model.state, {})
    assert "datasheet objective (datasheet-only)" in rows[index][2][3]
    window.close()


@pytest.mark.parametrize("size", [(NARROW_SCREEN_PX, 650), (1440, 900)])
def test_the_drawer_fits_the_window_and_its_form_is_never_squeezed(application, size):
    window = MainWindow(act508_model())
    window.show()
    window.resize(*size)
    place_objective(window, 150.0)
    drawer, panel = window.objective_drawer, window.objective_panel
    drawer.slide.stop()
    drawer.slide.setCurrentTime(drawer.slide.duration())  # fully in
    for _ in range(3):
        application.processEvents()
    assert window.width() == size[0]
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    assert drawer.geometry().right() < window.width()
    assert panel.width() < drawer.width()  # some of the plots stay in view, to click on
    assert panel.sketch.width() > panel.form_scroll.width()
    form = panel.form_scroll.widget()
    assert form.sizeHint().width() <= panel.form_scroll.viewport().width()
    window.close()


def test_the_front_apertures_boxes_line_up_with_the_back_apertures(application):
    window = new_window(application)
    place_objective(window)
    panel = window.objective_panel
    choose(panel.kind_box, "Front aperture")
    for _ in range(3):
        application.processEvents()
    for front, back in (
        (panel.front_diameter_box, panel.pupil_diameter_box),
        (panel.front_distance_box, panel.pupil_distance_box),
    ):
        assert abs(front.mapTo(panel, QPoint()).x() - back.mapTo(panel, QPoint()).x()) <= 1


def test_nothing_in_the_drawer_moves_when_a_setting_changes(application):
    """Another medium, a kind of field limit or a message moves no other control."""
    window = new_window(application)
    place_objective(window)
    panel = window.objective_panel
    boxes = [
        panel.focal_length_box,
        panel.na_box,
        panel.medium_box,
        panel.index_box,
        panel.working_distance_box,
        panel.pupil_diameter_box,
        panel.pupil_distance_box,
        panel.kind_box,
        panel.form_scroll,
        panel.sketch,
    ]
    QTest.qWait(600)  # the drawer slides out, and gets its width on the way
    before = [box.geometry() for box in boxes]
    for change in (
        lambda: choose(panel.medium_box, "Oil"),
        lambda: panel.working_distance_box.setValue(0.0),
        lambda: choose(panel.kind_box, "Front aperture"),
        lambda: choose(panel.kind_box, "Fall-off table"),
        lambda: panel.na_box.setValue(2.0),  # refused, with a message
    ):
        change()
        application.processEvents()
        assert [box.geometry() for box in boxes] == before
    window.close()


def test_an_objective_survives_save_and_load_through_the_gui_model(application, tmp_path):
    window = new_window(application)
    index = place_objective(window)
    window.model.set_objective(
        index, AplanaticObjective(9.0, 0.8, 1.0, 0.6, 15.0, 10.0, FrontAperture(1.0, 0.5))
    )
    path = tmp_path / "bench.raycrafter"
    window.model.save_project(path)
    loaded = new_window(application)
    loaded.model.load_project(path)
    loaded.recompute_and_redraw()
    lens = loaded.model.state.elements[index]
    assert lens.is_objective and lens.objective.field_limit == FrontAperture(1.0, 0.5)
    window.close()
    loaded.close()
