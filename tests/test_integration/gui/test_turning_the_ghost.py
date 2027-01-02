"""GUI tests: "F" turns round what is being placed, before it is put down."""

import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest

from raycrafter.core.model import OpticalModel
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool

from .helpers import wait_until_laid_out

LEFT = Qt.MouseButton.LeftButton
OBJECTIVE = "NIKON-CFI75-LWD16XW-JP2005189732-EX1"


@pytest.fixture
def window(application):
    window = MainWindow(OpticalModel(empty=True))
    window.resize(1440, 900)
    window.show()
    window.finish_pending_redraw()
    wait_until_laid_out(window)
    yield window
    window.close()


def move_to(window, z_mm: float):
    """Move the mouse over the bench; where it is in the window."""
    view = window.side_view
    scene = view.getPlotItem().vb.mapViewToScene(QPointF(z_mm, 0.0))
    place = view.viewport().mapTo(window, view.mapFromScene(scene))
    QTest.mouseMove(window.windowHandle(), place)
    QTest.qWait(30)  # the plot takes in a hundred movements a second at most
    return place


def choose_part(window, part_number: str) -> None:
    """Choose a catalogue part with a click on its row."""
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    browser = window.lens_browser
    browser.search_box.setText(part_number)
    assert browser.select_part_number(part_number)
    tree = browser.tree
    row = tree.visualItemRect(tree.currentItem())
    QTest.mouseClick(tree.viewport(), LEFT, pos=row.center())


def press_f(window) -> None:
    QTest.keyClick(window.windowHandle(), Qt.Key.Key_F)


def test_f_turns_a_catalogue_lens_before_it_is_put_down(window):
    choose_part(window, OBJECTIVE)
    move_to(window, 150.0)
    placement = window.side_view.placement
    assert placement.is_visible() and not placement.elements[0].flipped
    assert "F turns it round" in window.statusBar().currentMessage()
    front_z = placement.elements[0].z
    blades_z = placement.ghosts[0].blades.getData()[0][0]
    press_f(window)
    assert placement.elements[0].flipped
    assert placement.elements[0].z == pytest.approx(front_z)  # it turns where it is
    assert placement.ghosts[0].blades.getData()[0][0] != pytest.approx(blades_z)  # and shows it
    assert window.model.state.elements == []
    place = move_to(window, 155.0)
    QTest.mouseClick(window.windowHandle(), LEFT, pos=place)
    (lens,) = window.model.state.elements
    assert lens.flipped and lens.part_number == OBJECTIVE
    window.finish_pending_redraw()

    # It stays so for the next one with this tool, and twice is back as it came
    choose_part_again = window.lens_browser.select_part_number
    assert choose_part_again(OBJECTIVE)
    assert window.side_view.placement.elements[0].flipped
    press_f(window)
    assert not window.side_view.placement.elements[0].flipped
    press_f(window)
    window.tools.escape()
    choose_part(window, OBJECTIVE)  # the tool was put away
    assert not window.side_view.placement.elements[0].flipped


def test_f_in_the_search_box_is_a_letter(window):
    choose_part(window, OBJECTIVE)
    box = window.lens_browser.search_box
    box.setFocus()
    box.end(False)
    QTest.keyClick(window.windowHandle(), Qt.Key.Key_F)
    assert box.text().lower() == f"{OBJECTIVE}f".lower()
    assert not window.side_view.ghosts_turned


def test_an_assembly_is_turned_as_a_whole(window):
    model = window.model
    first = model.make_catalogue_part("AC254-050-A")[0][0]
    second = model.make_catalogue_part("AC254-100-A")[0][0]
    second.z = first.back_z + 10.0
    window.start_element_placement([first, second], "Pair")
    move_to(window, 150.0)
    placement = window.side_view.placement
    front_z, back_z = placement.elements[0].z, placement.elements[-1].back_z
    press_f(window)
    assert [each.part_number for each in placement.elements] == ["AC254-100-A", "AC254-050-A"]
    assert all(each.flipped for each in placement.elements)
    assert placement.elements[0].z == pytest.approx(front_z)
    assert placement.elements[-1].back_z == pytest.approx(back_z)
    QTest.mouseClick(window.windowHandle(), LEFT, pos=move_to(window, 150.0))
    placed = [(each.part_number, each.flipped) for each in model.state.elements]
    assert placed == [("AC254-100-A", True), ("AC254-050-A", True)]
    # As the assembly turned on the bench, and back again
    model.flip_assembly(0)
    assert [each.flipped for each in model.state.elements] == [False, False]


@pytest.mark.parametrize(
    ("tool", "reason"),
    [
        (Tool.ADD_BEAM_SPLITTER_CUBE, "cannot be turned round"),
        (Tool.ADD_PARAXIAL_LENS, "Click on the axis"),  # the same both ways round
        (Tool.ADD_MIRROR, "Click on the axis"),
        (Tool.ADD_APERTURE, "Click on the axis"),
    ],
)
def test_what_has_one_way_round_stays_and_says_why(window, tool, reason):
    window.tool_palette.tool_actions[tool].trigger()
    move_to(window, 150.0)
    before = window.side_view.placement.elements
    assert "F turns" not in window.statusBar().currentMessage()
    press_f(window)
    assert window.side_view.placement.elements is before
    assert not window.side_view.ghosts_turned
    assert reason in window.statusBar().currentMessage()


def test_new_settings_keep_a_window_turned(window):
    window.tool_palette.tool_actions[Tool.ADD_WINDOW].trigger()
    move_to(window, 150.0)
    press_f(window)
    assert window.side_view.placement.elements[0].flipped
    window.tools.on_window_changed({"thickness_mm": 7.0})
    ghost = window.side_view.placement.elements[0]
    assert ghost.flipped and ghost.thickness == pytest.approx(7.0)


def test_f_over_a_lens_still_turns_it_with_nothing_being_placed(window):
    window.model.add_lens("AC254-100-A")
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    window.finish_pending_redraw()
    lens = window.model.state.elements[0]
    move_to(window, 0.5 * (lens.z + lens.back_z))
    press_f(window)
    assert lens.flipped


@pytest.mark.parametrize("over_the_lens", [True, False])
def test_f_while_choosing_a_replacement_turns_the_lens_and_what_replaces_it(window, over_the_lens):
    model = window.model
    model.add_lens("AC254-100-A")
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    window.finish_pending_redraw()
    lens = model.state.elements[0]
    window.replacer.replace_with_catalogue_lens(0, same_focal_length=False)
    browser = window.lens_browser
    browser.search_box.setText("AC254-150-A")
    assert browser.select_part_number("AC254-150-A")
    row = browser.tree.visualItemRect(browser.tree.currentItem())
    QTest.mouseClick(browser.tree.viewport(), LEFT, pos=row.center())
    if over_the_lens:
        move_to(window, lens.z - 20.0)
        move_to(window, 0.5 * (lens.z + lens.back_z))
        assert window.side_view.hovered_index == 0
    press_f(window)
    window.finish_pending_redraw()
    assert model.state.elements[0] is lens and lens.flipped and browser.replacing
    browser.replace_button.click()
    (new_lens,) = model.state.elements
    assert new_lens.part_number == "AC254-150-A" and new_lens.flipped


def test_a_datasheet_objective_faces_the_way_the_light_goes(window):
    """To the sample once the beam has met something; F turns it the other way from there (#648)."""
    window.model.insert_lens("AC254-050-A", 100.0)
    window.finish_pending_redraw()
    window.tool_palette.tool_actions[Tool.ADD_OBJECTIVE].trigger()
    placement, panel = window.side_view.placement, window.tools.objectives.panel
    move_to(window, 60.0)
    assert not placement.elements[0].flipped and not panel.sketch.to_sample
    move_to(window, 150.0)
    assert placement.elements[0].flipped and panel.sketch.to_sample
    assert "F turns it round" in window.statusBar().currentMessage()
    press_f(window)
    assert not placement.elements[0].flipped and not panel.sketch.to_sample
    press_f(window)
    place = move_to(window, 155.0)
    QTest.mouseClick(window.windowHandle(), LEFT, pos=place)
    lens = window.model.state.elements[-1]
    assert lens.is_objective_to_sample and lens.z == pytest.approx(155.0, abs=3.0)
