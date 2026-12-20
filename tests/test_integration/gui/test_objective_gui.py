"""GUI tests: the datasheet objective (#355): its tool, its settings in the context bar, how it
is drawn and picked, and the menus that must not offer it what it cannot do."""

import pytest
from PyQt6.QtCore import QPointF

from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.objective_field_limit import FieldFalloff, FrontAperture
from raycrafter.core.plot_geometry import element_stamp, objective_shape
from raycrafter.gui.bench_viewer import element_rows
from raycrafter.gui.lens_shapes import LensShape, drawn_extent_z
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.objective_settings import (
    ObjectiveLimitsDialog,
    falloff_from_text,
    falloff_text,
    medium_name,
)
from raycrafter.gui.tool_palette import CUSTOM_FAMILY, Tool
from tests.act508 import act508_model

from .helpers import FakeClick, element_menu_action

NARROW_SCREEN_PX = 1150  # as in test_window.py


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


def test_the_objective_tool_is_in_the_custom_buttons_menu(application):
    window = new_window(application)
    palette = window.tool_palette
    assert Tool.ADD_OBJECTIVE in CUSTOM_FAMILY
    texts = [action.text() for action in palette.custom_family_menu.actions()]
    assert "Add objective (datasheet) (O)" in texts

    palette.custom_family_menu.actions()[texts.index("Add objective (datasheet) (O)")].trigger()
    assert window.tools.tool == Tool.ADD_OBJECTIVE
    shown = [tool for tool in CUSTOM_FAMILY if palette.tool_actions[tool].isVisible()]
    assert shown == [Tool.ADD_OBJECTIVE]
    # Its settings are in the custom parts drawer, with no list of parts (#368).
    panel = window.custom_parts_panel
    assert not window.custom_drawer.isHidden() and not panel.list_section.isVisible()
    assert panel.shown_form() is window.drawer_objective_settings
    assert window.context_bar.pages.currentWidget() is not (
        window.context_bar.objective_page.parentWidget()
    )
    placement = window.side_view.placement
    point = window.side_view.getPlotItem().vb.mapViewToScene(QPointF(200.0, 0.0))
    window.side_view.move_ghost(placement, point)  # drawn once the pointer is over the plot
    assert placement.elements[0].is_objective and placement.ghosts[0].stamp is not None
    window.close()


def test_the_tool_places_an_objective_with_the_drawers_values_and_selects_it(application):
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_OBJECTIVE].trigger()
    window.drawer_objective_settings.na_box.setValue(0.5)  # the next objective's
    settings = window.context_bar.objective_settings
    index = place_objective_after_values(window)

    placed = window.model.state.elements[index]
    assert placed.is_objective and placed.objective.numerical_aperture == 0.5
    assert placed.provenance == "datasheet-only"
    assert window.tools.tool == Tool.MOVE
    assert window.context_bar.pages.currentWidget() is (
        window.context_bar.objective_page.parentWidget()
    )
    assert settings.na_box.value() == 0.5  # the bar shows the one placed
    assert window.custom_drawer.isHidden()
    window.close()


def place_objective_after_values(window: MainWindow) -> int:
    click_at(window, 200.0)
    return window.side_view.selected_index


def test_the_bar_edits_the_selected_objective_and_each_run_is_one_undo_step(application):
    window = new_window(application)
    # A frozen clock: on a slow machine a redraw between two edits of a run could take longer
    # than the history's merge window, which would split the run into two undo steps.
    window.model.history._clock = lambda: 0.0
    index = place_objective(window)
    settings = window.context_bar.objective_settings
    placed = window.model.state.elements[index]
    assert settings.focal_length_box.value() == 9.0
    assert medium_name(placed.objective.object_index) == "Air"

    settings.focal_length_box.setValue(10.0)
    application.processEvents()
    settings.focal_length_box.setValue(12.0)  # a run in one box: one undo step
    application.processEvents()
    assert placed.objective.focal_length_mm == 12.0
    assert placed.semi_aperture == pytest.approx(0.8 * 12.0)  # back aperture 2 f NA / 2
    assert "f=12 mm" in placed.name

    water = settings.medium_box.findText("Water")
    settings.medium_box.setCurrentIndex(water)
    settings.medium_box.activated.emit(water)
    assert placed.objective.object_index == pytest.approx(1.333)
    assert settings.index_box.value() == pytest.approx(1.333)
    application.processEvents()

    settings.working_distance_box.setValue(0.0)  # "not stated"
    assert placed.objective.working_distance_mm is None
    application.processEvents()
    settings.pupil_diameter_box.setValue(15.0)
    application.processEvents()
    assert placed.objective.pupil_diameter_mm == 15.0

    objective = lambda: window.model.state.elements[index].objective  # noqa: E731
    window.undo()  # the back aperture
    assert objective().pupil_diameter_mm is None
    window.undo()  # the working distance
    assert objective().working_distance_mm == 0.6
    window.undo()  # the medium
    assert objective().object_index == 1.0
    window.undo()  # the whole run of focal lengths
    assert window.model.state.elements[index].objective.focal_length_mm == 9.0
    window.redo()
    assert window.model.state.elements[index].objective.focal_length_mm == 12.0
    window.close()


def test_editing_marks_the_design_unsaved(application, discard_unsaved_changes):
    window = new_window(application)
    index = place_objective(window)
    window.model.mark_saved()
    assert not window.model.has_unsaved_changes()
    window.context_bar.objective_settings.na_box.setValue(0.6)
    assert window.model.has_unsaved_changes()
    assert window.model.state.elements[index].objective.numerical_aperture == 0.6
    window.close()


def test_a_refused_value_is_explained_and_the_bar_shows_the_objective_as_it_is(application):
    window = new_window(application)
    index = place_objective(window)
    settings = window.context_bar.objective_settings
    before = window.model.state.elements[index].objective

    settings.na_box.setValue(1.2)  # above the index of air
    assert window.model.state.elements[index].objective == before
    assert settings.na_box.value() == before.numerical_aperture
    assert "numerical aperture" in window.statusBar().currentMessage().lower()

    # The same in the ghost: the tool's next values stay as they were.
    window.tool_palette.tool_actions[Tool.ADD_OBJECTIVE].trigger()
    settings = window.drawer_objective_settings
    settings.na_box.setValue(1.2)
    assert window.tools.next_objective.numerical_aperture == before.numerical_aperture
    assert settings.na_box.value() == before.numerical_aperture
    window.close()


def test_the_limits_dialog_gives_the_pupil_distance_and_the_field_limit(application):
    window = new_window(application)
    index = place_objective(window)
    objective = window.model.state.elements[index].objective
    dialog = ObjectiveLimitsDialog(None, objective)
    assert dialog.settings() == {"pupil_distance_mm": None, "field_limit": None}

    dialog.pupil_distance_box.setValue(12.0)
    dialog.kind_box.setCurrentIndex(dialog.kind_box.findData("front aperture"))
    dialog.diameter_box.setValue(1.2)
    dialog.distance_box.setValue(0.5)
    assert dialog.settings() == {
        "pupil_distance_mm": 12.0,
        "field_limit": FrontAperture(1.2, 0.5),
    }

    dialog.kind_box.setCurrentIndex(dialog.kind_box.findData("fall-off"))
    dialog.falloff_edit.setPlainText("0 1\n0.5, 0.9\n1 0")
    assert dialog.field_limit() == FieldFalloff((0.0, 0.5, 1.0), (1.0, 0.9, 0.0))
    dialog.falloff_edit.setPlainText("0 1\n1 1.5")
    with pytest.raises(ValueError, match="never rise|0..1"):
        dialog.field_limit()
    dialog.falloff_edit.setPlainText("0 1\nx")
    dialog._accept_if_valid()  # stays open, saying what is wrong
    assert 'not "x"' in dialog.message.text() and dialog.result() == 0

    dialog.falloff_edit.setPlainText("0 1\n1 0")
    window.context_bar.objective_settings.settings_changed.emit(dialog.settings())
    placed = window.model.state.elements[index].objective
    assert placed.pupil_distance_mm == 12.0
    assert placed.field_limit == FieldFalloff((0.0, 1.0), (1.0, 0.0))
    # ... and the dialog opens again with what the objective has.
    again = ObjectiveLimitsDialog(None, placed)
    assert again.kind_box.currentData() == "fall-off"
    assert falloff_from_text(again.falloff_edit.toPlainText()) == placed.field_limit
    assert falloff_text(placed.field_limit) == "0  1\n1  0"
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
    assert drawn_extent_z(lens) == (shape.front_z, shape.back_z)
    assert shape.front_z < lens.z < shape.back_z
    # The grab region is the body, and dragging it by the front moves the principal plane.
    assert graphics.region.getRegion() == pytest.approx((shape.front_z, shape.back_z))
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
    assert side_view.element_index_at(QPointF(shape.back_z + 5.0, 0.0)) != index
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
    assert not element_menu_action(window, index, "Flip\tF").isEnabled()

    window.flip_lens(index)  # the F key: said, not done
    assert "one way round" in window.statusBar().currentMessage()
    window.close()


def test_the_hover_text_names_the_provenance_with_option_held(application, monkeypatch):
    window = new_window(application)
    index = place_objective(window)
    monkeypatch.setattr("raycrafter.gui.side_view.option_key_held", lambda: True)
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


@pytest.mark.parametrize("width", [NARROW_SCREEN_PX, 1300])
def test_a_narrow_window_keeps_the_objective_settings_and_focus_lock(application, width):
    window = MainWindow(act508_model())
    window.show()
    bar = window.context_bar
    window.resize(width, 800)
    place_objective(window, 150.0)  # selected: the bar shows its settings
    bar.set_document_title("a_rather_long_design_file_name.raycrafter", True)
    for _ in range(3):
        application.processEvents()
    kept = [bar.pages, window.design_bar, bar.objective_settings]
    assert all(widget.isVisible() for widget in kept)
    assert window.width() == width
    assert bar.objective_settings.limits_button.geometry().right() <= bar.pages.width()
    assert window.minimumSizeHint().width() <= NARROW_SCREEN_PX
    window.close()


def test_the_settings_never_move_when_the_object_medium_changes(application):
    """The index box is always there: choosing another medium moves no other control."""
    window = new_window(application)
    place_objective(window)
    settings = window.context_bar.objective_settings
    boxes = [
        settings.focal_length_box,
        settings.na_box,
        settings.medium_box,
        settings.index_box,
        settings.working_distance_box,
        settings.pupil_diameter_box,
        settings.limits_button,
    ]
    application.processEvents()
    before = [box.geometry() for box in boxes]
    settings.medium_box.activated.emit(settings.medium_box.findText("Oil"))
    settings.working_distance_box.setValue(0.0)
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
