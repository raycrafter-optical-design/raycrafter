"""The window says why a black box cannot go beside an immersion medium, and changes nothing
(#270): before, the bench accepted it and every trace then failed with no word."""

from __future__ import annotations

from raycrafter.core.materials import WATER
from raycrafter.core.state import BeamField
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis

PART = "Thorlabs LSM54-850"
NEEDS_AIR = "needs air on both sides"


def window_with_water_behind_the_lens(application) -> MainWindow:
    window = MainWindow(act508_model())
    window.show()
    window.model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    window.model.set_gap_medium(0, WATER)
    application.processEvents()
    return window


def test_clicking_a_box_into_a_filled_gap_says_why_and_places_nothing(application):
    window = window_with_water_behind_the_lens(application)
    side_view = window.side_view
    count = len(window.model.state.elements)
    box = window.model.make_lens(PART, front_z=window.model.state.elements[0].back_z + 20.0)
    window.start_element_placement([box])
    assert side_view.placement is not None
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, box.z + 10.0)))
    assert NEEDS_AIR in window.statusBar().currentMessage()
    assert len(window.model.state.elements) == count
    window.close()


def test_filling_the_gap_beside_a_box_says_why_and_changes_nothing(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    window.model.insert_elements([window.model.make_lens(PART, front_z=200.0)])
    box_index = next(i for i, lens in enumerate(window.model.state.elements) if lens.is_black_box)
    window.tools.fill_gap(box_index, WATER)
    assert NEEDS_AIR in window.statusBar().currentMessage()
    assert {element.medium_after for element in window.model.state.elements} == {"air"}
    window.close()


def test_dragging_a_box_into_a_filled_gap_says_why_and_leaves_it_in_front(application):
    window = MainWindow(act508_model())
    window.show()
    model = window.model
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.state.elements.clear()
    model.insert_elements([model.make_lens(PART, front_z=30.0)])
    model.insert_elements([model.make_lens("AC254-050-A", front_z=200.0)])
    model.set_gap_medium(1, WATER)  # behind the lens, so the box is not beside it
    window.side_view.rebuild_element_graphics()
    before = [lens.part_number for lens in model.state.elements]
    graphics = window.side_view.element_graphics[0]
    # Drag the box behind the lens: it would swap, and the water would then be beside it
    graphics.requested_front_z = lambda: model.state.elements[1].back_z + 20.0
    window.side_view.on_element_dragged(graphics)
    assert [lens.part_number for lens in model.state.elements] == before
    assert NEEDS_AIR in window.statusBar().currentMessage()
    window.close()


def test_deleting_the_lens_between_water_and_a_box_says_why_and_keeps_it(application):
    window = MainWindow(act508_model())
    window.show()
    model = window.model
    model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    model.state.elements.clear()
    model.insert_elements([model.make_lens("AC254-050-A", front_z=30.0)])
    model.insert_elements([model.make_lens("AC254-050-A", front_z=80.0)])
    model.insert_elements([model.make_lens(PART, front_z=150.0)])
    model.set_gap_medium(0, WATER)  # between the lenses: deleting the second puts it by the box
    window.side_view.rebuild_element_graphics()
    count = len(model.state.elements)
    window.delete_element(1)
    assert NEEDS_AIR in window.statusBar().currentMessage()
    assert len(model.state.elements) == count
    window.close()
