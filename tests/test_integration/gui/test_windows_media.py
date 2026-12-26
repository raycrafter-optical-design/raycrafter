"""GUI tests: the Window tool and the Immersion tool (#187)."""

import pytest
from PyQt6.QtCore import QPointF

from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.materials import GLYCEROL, ISO_OIL, WATER
from raycrafter.core.windows import is_window
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.material_choice import CUSTOM
from raycrafter.gui.tool_palette import Tool

from .helpers import FakeClick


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


def current_page(window: MainWindow):
    return window.context_bar.pages.currentWidget()


# ----------------------------------------------------------------------- windows


def test_the_window_tool_places_a_window_and_selects_it(application):
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_WINDOW].trigger()
    assert current_page(window) is window.context_bar.window_page.parentWidget()
    window.context_bar.window_settings.thickness_box.setValue(4.0)  # the next window's
    click_at(window, 200.0)

    placed = window.model.state.elements[1]
    assert is_window(placed) and placed.window.thickness_mm == 4.0
    assert window.tools.tool == Tool.MOVE
    assert window.side_view.selected_index == 1
    assert current_page(window) is window.context_bar.window_page.parentWidget()


def test_the_context_bar_edits_the_selected_window(application):
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_WINDOW].trigger()
    click_at(window, 200.0)
    settings = window.context_bar.window_settings

    material_box = settings.material_choice.material_box
    material_box.setCurrentIndex(material_box.findData("SAPPHIRE"))
    material_box.activated.emit(material_box.currentIndex())
    settings.diameter_box.setValue(12.7)
    assert window.model.state.elements[1].window.material == "SAPPHIRE"
    assert window.model.state.elements[1].semi_aperture == pytest.approx(6.35)

    material_box.setCurrentIndex(material_box.findData(CUSTOM))
    material_box.activated.emit(material_box.currentIndex())
    settings.material_choice.index_box.setValue(1.6)
    assert window.model.state.elements[1].window.material == "MODEL nd=1.6 Vd=50"


def test_a_window_too_thick_for_its_gap_makes_room_and_keeps_the_locked_gap(application):
    """Free gaps grow to make room (d56545c); only a locked gap is left as it is."""
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_WINDOW].trigger()
    click_at(window, 200.0)
    window.model.set_gap_locked(1, True)  # its back face is held, so it grows forwards
    state = window.model.state
    locked_gap_mm = state.image_z - state.elements[1].back_z
    thickness_box = window.context_bar.window_settings.thickness_box

    thickness_box.setValue(150.0)  # more than the free gap in front of it
    state = window.model.state
    lens, plate = state.elements[:2]
    assert plate.window.thickness_mm == 150.0
    assert thickness_box.value() == 150.0
    assert plate.z >= lens.back_z - 1e-9  # no overlap with the lens in front
    assert state.image_z - plate.back_z == pytest.approx(locked_gap_mm)


# ----------------------------------------------------------------------- immersion media


def test_the_immersion_tool_fills_each_gap_clicked_and_stays_active(application):
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_MEDIUM].trigger()
    assert current_page(window) is window.context_bar.medium_page.parentWidget()
    click_at(window, 250.0)  # behind the lens: the gap to the image plane
    assert window.model.state.elements[0].medium_after == WATER
    assert window.tools.tool == Tool.ADD_MEDIUM
    assert len([wash for wash in window.side_view.media.washes if wash.isVisible()]) == 1

    window.undo()
    assert window.model.state.elements[0].medium_after == "air"


def test_a_filled_gap_is_selected_with_move_and_its_medium_changed_in_the_bar(application):
    window = new_window(application)
    window.model.set_gap_medium(0, WATER)
    window.recompute_and_redraw()
    click_at(window, 250.0)
    assert window.side_view.media.selected_gap == 0
    assert current_page(window) is window.context_bar.medium_page.parentWidget()

    choice = window.context_bar.medium_settings.material_choice.material_box
    choice.setCurrentIndex(choice.findData(GLYCEROL))
    choice.activated.emit(choice.currentIndex())
    assert window.model.state.elements[0].medium_after == GLYCEROL

    assert choice.findData("air") < 0  # a medium is removed with Delete, not by choosing air

    window.delete_under_pointer()  # nothing under the pointer: the selected gap is emptied
    window.recompute_and_redraw()
    assert window.model.state.elements[0].medium_after == "air"
    assert window.side_view.media.selected_gap is None  # nothing left to select
    assert window.model.state.elements  # the lens is still there


def test_a_gap_of_a_catalogue_glass_is_shown_by_name_and_survives_editing(application):
    """#200: a medium the drop-down does not offer is added to it, not shown as another."""
    window = new_window(application)
    window.model.set_gap_medium(0, "N-SF6")
    window.recompute_and_redraw()
    click_at(window, 250.0)
    settings = window.context_bar.medium_settings
    box = settings.material_choice.material_box
    offered = box.count() - 1

    assert settings.medium() == "N-SF6" and box.currentText() == "N-SF6"
    assert box.itemData(box.count() - 1) == CUSTOM  # the rest keep their order
    window.model.move_element(0, 90.0)
    window.recompute_and_redraw()
    assert window.model.state.elements[0].medium_after == "N-SF6"

    # The user can change it, and go back to it.
    for medium in (WATER, "N-SF6"):
        box.setCurrentIndex(box.findData(medium))
        box.activated.emit(box.currentIndex())
        assert window.model.state.elements[0].medium_after == medium
    settings.show_medium("N-LAK22")  # another gap's: it takes the first one's place
    assert settings.medium() == "N-LAK22" and box.findData("N-SF6") < 0
    assert box.count() == offered + 1
    settings.show_medium("MODEL nd=1.4 Vd=50")
    assert settings.medium() == "MODEL nd=1.4 Vd=50"


def test_clicking_a_lens_clears_the_selected_gap(application):
    window = new_window(application)
    window.model.set_gap_medium(0, WATER)
    window.recompute_and_redraw()
    click_at(window, 250.0)
    lens = window.model.state.elements[0]
    click_at(window, (lens.z + lens.back_z) / 2.0)
    assert window.side_view.selected_index == 0
    assert window.side_view.media.selected_gap is None


def test_the_gap_menu_offers_the_media(application):
    window = new_window(application)
    menu = window.build_gap_menu(0)
    medium_menu = next(action.menu() for action in menu.actions() if action.text() == "Medium")
    entry = next(
        action for action in medium_menu.actions() if action.text().startswith("Immersion oil")
    )
    entry.trigger()
    assert window.model.state.elements[0].medium_after == ISO_OIL


def test_nothing_far_beyond_the_image_plane_is_a_gap(application):
    window = new_window(application)
    window.model.set_gap_medium(0, WATER)
    window.recompute_and_redraw()
    media = window.side_view.media
    image_z = window.model.state.image_z
    assert media.gap_at(QPointF(image_z + 1.0, 0.0)) == 0
    assert media.gap_at(QPointF(image_z + 50.0, 0.0)) is None


# ------------------------------------------------------------- rectangular windows (#23)


def choose_shape(settings, shape: str) -> None:
    """Pick a shape in the drop-down, as the mouse does."""
    settings.shape_box.setCurrentIndex(settings.shape_box.findData(shape))
    settings.shape_box.activated.emit(settings.shape_box.currentIndex())


def test_a_window_is_placed_rectangular(application):
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_WINDOW].trigger()
    settings = window.context_bar.window_settings
    choose_shape(settings, "rectangle")
    assert settings.size_slot.currentIndex() == 1
    settings.height_box.setValue(10.0)
    click_at(window, 200.0)
    placed = window.model.state.elements[1]
    assert placed.rectangle_mm == (25.4, 10.0)
    window.close()


def test_the_shape_of_a_selected_window_is_changed_and_moves_nothing_else(application):
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_WINDOW].trigger()
    click_at(window, 200.0)
    settings = window.context_bar.window_settings
    application.processEvents()

    def places():
        others = (settings.thickness_box, settings.coating_box, settings.tilt)
        return [box.mapTo(settings, box.rect().topLeft()) for box in others]

    before = places()
    choose_shape(settings, "rectangle")
    application.processEvents()
    assert window.model.state.elements[1].rectangle_mm == (25.4, 25.4)
    assert places() == before
    settings.width_box.setValue(30.0)
    settings.thickness_box.setValue(3.0)  # the sides are kept
    settings.tilt.tilt_changed.emit(20.0, "x")
    element = window.model.state.elements[1]
    assert (element.rectangle_mm, element.thickness, element.tilt_x_deg) == (
        (30.0, 25.4),
        3.0,
        20.0,
    )
    choose_shape(settings, "round")
    assert window.model.state.elements[1].rectangle_mm is None
    assert window.model.state.elements[1].semi_aperture == pytest.approx(12.7)
    assert settings.diameter_box.value() == 25.4
    window.close()


def test_choosing_the_shape_a_window_already_has_keeps_its_size(application):
    """Qt reports a choice in a drop-down also when it is the one already chosen."""
    window = new_window(application)
    window.tool_palette.tool_actions[Tool.ADD_WINDOW].trigger()
    click_at(window, 200.0)
    settings = window.context_bar.window_settings
    choose_shape(settings, "round")
    assert window.model.state.elements[1].semi_aperture == pytest.approx(12.7)

    choose_shape(settings, "rectangle")
    settings.width_box.setValue(30.0)
    choose_shape(settings, "rectangle")
    assert window.model.state.elements[1].rectangle_mm == (30.0, 25.4)
    window.close()


def test_the_coatings_list_shows_every_name_whole(application):
    window = new_window(application)
    box = window.context_bar.window_settings.coating_box
    box.showPopup()
    assert box.view().minimumWidth() >= box.view().sizeHintForColumn(0) > box.width()
    box.hidePopup()
    window.close()


@pytest.mark.parametrize("way", ["tool", "paste"])
def test_water_left_on_a_bench_emptied_stays_in_front_of_the_next_element(application, way):
    window = new_window(application)
    window.model.set_gap_medium(SOURCE_GAP_INDEX, WATER)
    window.clipboard.copy_element(0)
    window.model.delete_element(0)
    window.recompute_and_redraw()
    state = window.model.state
    assert state.elements == [] and state.source_medium == WATER

    if way == "paste":
        window.clipboard.paste_action.trigger()
    else:
        window.tool_palette.tool_actions[Tool.ADD_WINDOW].trigger()
    click_at(window, 80.0)
    assert [element.medium_after for element in window.model.state.elements] == ["air"]
    assert window.model.state.source_medium == WATER

    window.model.move_element(0, 100.0)  # as a drag does
    window.recompute_and_redraw()
    window.undo()
    window.undo()
    assert window.model.state.elements == [] and window.model.state.source_medium == WATER
    window.redo()
    assert window.model.state.elements[0].medium_after == "air"
