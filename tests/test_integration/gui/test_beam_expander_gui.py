"""GUI tests: the Beam expander tool, which puts a bought one on the bench like a lens (#628)."""

import pytest

from raycrafter.core.beam_expander_parts import PARTS
from raycrafter.core.instruments import instrument_of
from raycrafter.gui.element_menu import build_element_menu
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis


@pytest.fixture
def window(application):
    window = MainWindow(act508_model())
    window.resize(1400, 900)
    window.show()
    application.processEvents()
    yield window
    window.close()


def choose_the_tool(window: MainWindow, wavelength_nm: float) -> None:
    window.model.set_field_value(0, "wavelength_nm", wavelength_nm)
    window.tool_palette.tool_actions[Tool.ADD_BEAM_EXPANDER].trigger()


def place(window: MainWindow) -> None:
    """Put the chosen expander 60 mm behind the bench's lens."""
    choose_the_tool(window, 780.0)
    side_view = window.side_view
    z_mm = window.model.state.elements[0].back_z + 60.0
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()


def test_the_tool_lists_the_expanders_and_a_click_adds_one_to_the_bench(window):
    lens, before = window.model.state.elements[0], len(window.model.state.elements)
    choose_the_tool(window, 780.0)
    panel = window.custom_parts_panel
    assert panel.title_label.text() == "Beam expanders"
    assert "GBE02-B  2x  620\u20131070 nm" in [row.text(0) for row in panel.rows()]
    assert panel.rename_button.isHidden() and panel.delete_button.isHidden()  # not the user's
    assert len(window.model.state.elements) == before  # it follows the pointer

    place(window)
    state = window.model.state
    assert len(state.elements) == before + 2
    assert state.elements[0] is lens and state.fields[0].wavelength_nm == 780.0
    assert instrument_of(state, 1).inputs["part"] == "GBE02-B"
    assert window.tools.tool == Tool.MOVE

    window.tool_palette.tool_actions[Tool.ADD_ASSEMBLY].trigger()
    assert not panel.rename_button.isHidden() and not panel.delete_button.isHidden()


def test_it_is_nested_under_the_lens_button(window):
    palette = window.tool_palette
    texts = [action.text() for action in palette.lens_family_menu.actions()]
    assert texts == ["Add catalogue lens (L)", "Add beam expander"]
    palette.lens_family_menu.actions()[1].trigger()
    assert window.tools.tool == Tool.ADD_BEAM_EXPANDER
    assert palette.tool_actions[Tool.ADD_BEAM_EXPANDER].isVisible()
    assert not palette.tool_actions[Tool.ADD_CATALOGUE_LENS].isVisible()


def test_only_its_focus_is_on_the_bar_and_applies_at_once(window):
    place(window)
    settings = window.instruments.settings
    assert window.instruments.selected_index() == 1
    assert list(settings.boxes) == ["focus_mm"]
    assert settings.rebuild_button.isHidden() and settings.detach_button.isHidden()
    assert window.optomech_drawer.isHidden()  # that is for cage cubes

    front, back = window.model.state.elements[1:3]
    gap_mm = back.z - front.back_z
    settings.boxes["focus_mm"].stepUp()
    front, back = window.model.state.elements[1:3]
    assert back.z - front.back_z == pytest.approx(gap_mm + 0.01)


def test_it_is_placed_focused_for_the_beam_and_collimate_does_it_again(window):
    window.model.delete_element(0)  # parallel light
    window.model.insert_element(window.model.make_paraxial_lens(1e9, z=5.0))
    choose_the_tool(window, 980.0)
    side_view = window.side_view
    z_mm = window.model.state.elements[0].back_z + 60.0
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()

    def focus_mm() -> float:
        return instrument_of(window.model.state, 1).inputs["focus_mm"]

    settings = window.instruments.settings
    assert focus_mm() == settings.boxes["focus_mm"].value() == pytest.approx(0.112)

    window.model.set_field_value(0, "wavelength_nm", 780.0)
    window.recompute_and_redraw()
    assert focus_mm() == pytest.approx(0.112)  # as a real ring, it stays where it is
    settings.collimate_button.click()
    assert focus_mm() == pytest.approx(0.0, abs=0.001)
    assert settings.boxes["focus_mm"].value() == focus_mm()
    window.model.undo()
    assert focus_mm() == pytest.approx(0.112)


def test_it_is_focused_for_a_beam_that_converges(window):
    """Rob put a long lens in front, and the button did nothing: it took the light as parallel."""
    window.model.delete_element(0)
    window.model.insert_element(window.model.make_paraxial_lens(4000.0, z=5.0))
    choose_the_tool(window, 780.0)
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 60.0)))
    window.recompute_and_redraw()
    placed_mm = instrument_of(window.model.state, 1).inputs["focus_mm"]
    assert -0.35 < placed_mm < -0.25  # f1^2 / the distance to the focus

    settings = window.instruments.settings
    settings.boxes["focus_mm"].setValue(0.0)
    window.recompute_and_redraw()
    settings.collimate_button.click()
    window.recompute_and_redraw()
    assert instrument_of(window.model.state, 1).inputs["focus_mm"] == pytest.approx(placed_mm)

    window.model.undo()
    window.model.undo()
    assert instrument_of(window.model.state, 1).inputs["focus_mm"] == pytest.approx(placed_mm)
    window.model.undo()  # the placing and its focus are one step
    assert len(window.model.state.elements) == 1


def test_a_beam_it_cannot_make_parallel_is_said_in_the_status_bar(window):
    window.model.delete_element(0)
    window.model.insert_element(window.model.make_paraxial_lens(150.0, z=5.0))
    choose_the_tool(window, 780.0)
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 60.0)))
    assert "to leave parallel" in window.statusBar().currentMessage()
    window.recompute_and_redraw()
    window.statusBar().clearMessage()
    window.instruments.settings.collimate_button.click()
    assert "to leave parallel" in window.statusBar().currentMessage()


def test_collimate_goes_by_the_selected_beam(window):
    window.model.delete_element(0)  # parallel light
    window.model.insert_element(window.model.make_paraxial_lens(1e9, z=5.0))
    place(window)
    window.model.add_field()
    window.model.set_field_value(1, "wavelength_nm", 980.0)
    window.model.select_field(1)
    window.instruments.settings.collimate_button.click()
    assert instrument_of(window.model.state, 1).inputs["focus_mm"] == pytest.approx(0.112)


def test_it_is_deleted_as_one_part_and_is_not_in_the_instruments_menu(window):
    place(window)
    texts = [action.text() for action in build_element_menu(window, 1).actions()]
    assert "Delete\tDel" in texts
    assert not any("instrument" in text for text in texts)
    window.model.delete_element(2)
    assert len(window.model.state.elements) == 1

    menu = next(each.menu() for each in window.menuBar().actions() if each.text() == "Instruments")
    assert not any("expander" in action.text() for action in menu.actions())


def test_the_list_opens_on_one_that_suits_the_beam(window):
    panel = window.custom_parts_panel
    for wavelength_nm, part in ((555.0, "GBE02-A"), (780.0, "GBE02-B"), (1300.0, "GBE02-C")):
        choose_the_tool(window, wavelength_nm)
        assert panel.chosen_part() == part
        assert panel.refusal_label.isHidden() and window.side_view.placement is not None
        window.tool_palette.tool_actions[Tool.MOVE].trigger()

    choose_the_tool(window, 1300.0)
    assert panel.choose("GBE20-C")
    window.tool_palette.tool_actions[Tool.MOVE].trigger()
    choose_the_tool(window, 1300.0)
    assert panel.chosen_part() == "GBE20-C"  # the last choice is kept while it suits


def test_the_focus_box_has_the_limits_of_the_part(window):
    choose_the_tool(window, 1064.0)
    assert window.custom_parts_panel.choose("GBE20-C")
    side_view = window.side_view
    z_mm = window.model.state.elements[0].back_z + 60.0
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()
    box = window.instruments.settings.boxes["focus_mm"]
    assert (box.minimum(), box.maximum()) == PARTS["GBE20-C"].focus_limits_mm
    assert box.maximum() > PARTS["GBE02-B"].focus_limits_mm[1]


def test_the_drawer_says_why_a_beam_cannot_go_through_it(window):
    choose_the_tool(window, 555.0)
    assert window.custom_parts_panel.choose("GBE02-B")
    refusal = window.custom_parts_panel.refusal_label
    assert not refusal.isHidden()
    assert "GBE02-B is known only from 620 to 1070 nm, and a beam is at 555 nm" in refusal.text()
    assert window.side_view.placement is None
    window.tool_palette.tool_actions[Tool.ADD_ASSEMBLY].trigger()
    assert refusal.isHidden()
