"""GUI tests: the optomechanics drawer and cage cubes on the bench (#450). A cube is chosen,
held and turned in the drawer, placed with a click, and is then one part to the user."""

import pytest

from raycrafter.core.cage_cubes import DICHROIC_PASSES, KIND_NAME, MIRROR, NOTHING
from raycrafter.core.footprint_diagram import footprint_surfaces
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedCubeSection
from raycrafter.gui.bench_viewer import element_rows
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.optomech_browser import OptomechBrowser
from raycrafter.gui.tool_palette import Tool
from raycrafter.optomech import part_numbers

from .helpers import FakeClick, element_menu_action, scene_point_on_axis

CUBE_Z_MM = 130.0


def window_with_a_lens(application) -> MainWindow:
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    window = MainWindow(model)
    window.show()
    application.processEvents()
    return window


def place_cube(window: MainWindow, application, **choices) -> None:
    """Choose the cube tool, make the drawer's choices, and click on the axis."""
    window.tool_palette.tool_actions[Tool.ADD_CAGE_CUBE].trigger()
    browser = window.optomech_browser
    if "part" in choices:
        browser.select_part(choices["part"])
    if "insert" in choices:
        browser.holds.setCurrentIndex(browser.holds.findData(choices["insert"]))
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, CUBE_Z_MM)))
    window.recompute_and_redraw()
    application.processEvents()


def cube_indices(window: MainWindow) -> list[int]:
    return [
        index
        for index, element in enumerate(window.model.state.elements)
        if element.assembly_id is not None and index > 0
    ]


def test_the_cube_tool_opens_the_drawer_and_a_ghost(application):
    window = window_with_a_lens(application)
    window.tool_palette.tool_actions[Tool.ADD_CAGE_CUBE].trigger()
    application.processEvents()
    assert window.optomech_drawer.isVisible()
    assert not window.catalogue_drawer.isVisible()
    assert window.side_view.placement is not None
    assert window.side_view.placement.name == "DFM1/M"
    window.tools.choose_tool(Tool.MOVE)
    application.processEvents()
    assert not window.optomech_drawer.isVisible()
    window.close()


def test_a_click_places_the_cube_as_one_live_instrument(application):
    window = window_with_a_lens(application)
    place_cube(window, application, insert=DICHROIC_PASSES)
    (instrument,) = window.model.state.instruments.values()
    assert instrument.kind == KIND_NAME
    assert instrument.inputs["insert"] == DICHROIC_PASSES
    assert window.tools.tool == Tool.MOVE
    window.close()


def test_the_cube_is_one_part_in_the_window(application):
    window = window_with_a_lens(application)
    place_cube(window, application)
    state = window.model.state
    members = cube_indices(window)
    assert len(members) == 3  # its openings either side of the mirror

    rows = [row for row in element_rows(state, {}) if row[1] in members]
    front_z = state.elements[members[0]].z
    assert [row[2][1:] for row in rows] == [
        ["DFM1/M", f"{front_z:.1f} – {front_z + 50.8:.1f}", "mirror, turns the light to +y"]
    ]
    shown_gaps = window.side_view.gap_dimensions
    assert all(
        gap.element_index not in members[:-1] for gap in shown_gaps.gaps
    )  # no "0.00 mm" inside the cube
    assert not any(
        isinstance(state.elements[s.element_index], PlacedCubeSection)
        for s in footprint_surfaces(state)
        if s.element_index is not None
    )

    window.side_view.hovered_index = members[0]
    window.side_view.place_name_tag()
    assert window.side_view.name_tag.toPlainText() == "DFM1/M · mirror, turns the light to +y"

    texts = [action.text() for action in window.build_element_menu(members[1]).actions()]
    assert "Detach instrument" not in texts and "Delete\tDel" in texts
    element_menu_action(window, members[1], "Delete\tDel").trigger()
    application.processEvents()
    assert len(window.model.state.elements) == 1 and not window.model.state.instruments
    window.close()


def test_holding_a_dichroic_shows_its_thickness_without_moving_the_other_controls(application):
    browser = OptomechBrowser()
    browser.resize(760, 360)
    browser.show()
    application.processEvents()
    assert not browser.thickness_group.isVisible()
    before = [
        widget.geometry() for widget in (browser.holds, browser.turn_beam, browser.turn_vertical)
    ]
    browser.holds.setCurrentIndex(browser.holds.findData(DICHROIC_PASSES))
    application.processEvents()
    assert browser.thickness_group.isVisible()
    after = [
        widget.geometry() for widget in (browser.holds, browser.turn_beam, browser.turn_vertical)
    ]
    assert after == before


def test_every_cube_can_hold_nothing(application):
    browser = OptomechBrowser()
    nothing = browser.holds.findData(NOTHING)
    for part in part_numbers():
        browser.select_part(part)
        assert browser.holds.model().item(nothing).isEnabled()
        browser.holds.setCurrentIndex(nothing)
        assert browser.insert == NOTHING
        assert browser.inputs()["part"] == part


@pytest.mark.parametrize("about", ["beam", "vertical"])
def test_the_turn_buttons_turn_the_cube_and_tell_the_tool(application, about):
    browser = OptomechBrowser()
    chosen = []
    browser.cube_chosen.connect(chosen.append)
    before = (browser.entry_face, browser.roll)
    button = browser.turn_beam if about == "beam" else browser.turn_vertical
    button.click()
    assert (browser.entry_face, browser.roll) != before
    assert chosen[-1]["entry_face"] == browser.entry_face
    assert browser.cube_picture.inputs == chosen[-1]


def test_a_selected_cube_is_changed_in_the_drawer(application):
    window = window_with_a_lens(application)
    place_cube(window, application)
    members = cube_indices(window)
    window.side_view.set_selected_element(members[0])
    application.processEvents()
    assert not window.optomech_drawer.isHidden()
    browser = window.optomech_browser
    assert browser.part_number == "DFM1/M" and browser.insert == MIRROR

    browser.turn_beam.click()  # the fold now turns the light another way
    application.processEvents()
    (instrument,) = window.model.state.instruments.values()
    assert instrument.inputs["roll"] == "180"
    assert window.side_view.selected_index is not None  # still selected, still in the drawer
    assert not window.optomech_drawer.isHidden()

    window.side_view.set_selected_element(0)  # the lens
    application.processEvents()
    assert window.optomech_drawer.isHidden()
    window.close()


def test_turning_a_selected_cube_leaves_its_drawer_open_throughout(application):
    window = window_with_a_lens(application)
    place_cube(window, application)
    window.side_view.set_selected_element(cube_indices(window)[0])
    application.processEvents()
    assert not window.optomech_drawer.isHidden()
    calls = []
    original = window.optomech_drawer.set_open
    window.optomech_drawer.set_open = lambda opened: (calls.append(opened), original(opened))
    window.optomech_browser.turn_beam.click()
    window.optomech_browser.holds.setCurrentIndex(
        window.optomech_browser.holds.findData(DICHROIC_PASSES)
    )
    application.processEvents()
    # Closing and opening it again would slide it out and back in.
    assert False not in calls
    assert not window.optomech_drawer.isHidden()
    window.close()


def test_thickness_steps_undo_together_and_a_turn_keeps_the_exact_thickness(application):
    window = window_with_a_lens(application)
    place_cube(window, application, insert=DICHROIC_PASSES)
    members = cube_indices(window)
    browser = window.optomech_browser

    def thickness_mm() -> float:
        (instrument,) = window.model.state.instruments.values()
        return instrument.inputs["dichroic_thickness_mm"]

    # A file's thickness with more decimals than the box shows survives a turn.
    window.model.set_instrument_inputs(members[0], {"dichroic_thickness_mm": 1.234})
    window.recompute_and_redraw()
    window.side_view.set_selected_element(None)
    window.side_view.set_selected_element(members[0])
    application.processEvents()
    browser.turn_beam.click()
    application.processEvents()
    window.recompute_and_redraw()
    assert thickness_mm() == pytest.approx(1.234)

    before = thickness_mm()
    for value in (2.0, 2.5, 3.0):  # three steps of the arrows
        browser.thickness.setValue(value)
        application.processEvents()
        window.recompute_and_redraw()
    assert thickness_mm() == pytest.approx(3.0)
    window.model.undo()
    assert thickness_mm() == pytest.approx(before)
    window.close()
