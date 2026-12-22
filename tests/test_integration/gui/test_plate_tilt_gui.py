"""GUI tests for tilted plates (#425): the context bar tilts a selected window or flat plate,
its tilt box keeps its room while hidden, and the side view draws the far rims faint."""

import math

import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.state import BeamField, PlacedLens
from raycrafter.gui.main_window import MainWindow

WAVELENGTH_NM = 587.6


def plate_model(as_window: bool) -> OpticalModel:
    """A 25 mm N-BK7 plate 2 mm thick alone on the bench: a window, or a bare flat plate (as an
    imported dichroic is)."""
    model = OpticalModel(empty=True)
    if as_window:
        plate = model.make_window(diameter_mm=25.0, thickness_mm=2.0)
    else:
        surfaces = [LensSurface(math.inf, 2.0, "N-BK7"), LensSurface(math.inf, 0.0, "air")]
        plate = PlacedLens("Imported lens 1", surfaces, 0.0, 12.5)
    plate.z = 20.0
    state = lenses_alone([plate], WAVELENGTH_NM)
    state.image_z = plate.back_z + 50.0
    state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)]
    model.state = state
    return model


@pytest.mark.parametrize("as_window", [True, False])
def test_a_selected_plate_is_tilted_from_the_context_bar(application, as_window):
    window = MainWindow(plate_model(as_window))
    window.show()
    window.tools.select_element(window.model.state.elements[0])
    application.processEvents()
    bar = window.context_bar
    settings = bar.window_settings.tilt if as_window else bar.plate_tilt_settings
    assert settings.isVisible()

    settings.axis_box.setCurrentIndex(settings.axis_box.findData("y"))
    settings.axis_box.activated.emit(settings.axis_box.currentIndex())
    settings.tilt_box.setValue(30.0)
    application.processEvents()
    plate = window.model.state.elements[0]
    assert (plate.tilt_x_deg, plate.tilt_y_deg) == (0.0, 30.0)

    settings.tilt_box.setValue(70.0)  # beyond the limit: the box stops at 60
    application.processEvents()
    assert window.model.state.elements[0].tilt_y_deg == 60.0

    window.undo()  # one run of changes, one undo step
    application.processEvents()
    assert window.model.state.elements[0].tilt_y_deg == 0.0
    window.close()


def test_the_window_page_keeps_the_tilt_box_room_while_placing(application):
    window = MainWindow(plate_model(as_window=True))
    window.show()
    window.tools.select_element(window.model.state.elements[0])
    application.processEvents()
    settings = window.context_bar.window_settings
    shown = [box.geometry() for box in (settings.diameter_box, settings.coating_box)]
    settings.tilt.setVisible(False)  # as while a new window is placed
    application.processEvents()
    assert [box.geometry() for box in (settings.diameter_box, settings.coating_box)] == shown
    window.close()


def test_changing_a_tilted_window_keeps_its_tilt_shown(application):
    window = MainWindow(plate_model(as_window=True))
    window.show()
    window.tools.select_element(window.model.state.elements[0])
    application.processEvents()
    settings = window.context_bar.window_settings
    settings.tilt.tilt_box.setValue(20.0)
    settings.thickness_box.setValue(3.0)
    application.processEvents()
    assert window.model.state.elements[0].tilt_x_deg == 20.0
    assert settings.tilt.tilt_box.value() == 20.0
    window.close()


def test_a_tilt_that_reaches_a_neighbour_is_refused(application):
    model = plate_model(as_window=True)
    neighbour = model.make_window(diameter_mm=25.0, thickness_mm=2.0)
    neighbour.z = model.state.elements[0].back_z + 1.0  # 1 mm behind
    model.state.elements.append(neighbour)
    window = MainWindow(model)
    window.show()
    window.tools.select_element(window.model.state.elements[0])
    application.processEvents()
    settings = window.context_bar.window_settings.tilt
    settings.tilt_box.setValue(45.0)
    application.processEvents()
    assert window.model.state.elements[0].tilt_x_deg == 0.0
    assert settings.tilt_box.value() == 0.0
    assert "no room" in window.statusBar().currentMessage()
    window.close()


def test_a_rectangular_plate_is_turned_and_tilted_from_one_page(application):
    model = plate_model(as_window=False)
    model.state.elements[0].rectangle_mm = (20.0, 10.0)
    model.state.elements[0].semi_aperture = 5.0
    window = MainWindow(model)
    window.show()
    window.tools.select_element(window.model.state.elements[0])
    application.processEvents()
    bar = window.context_bar
    assert bar.lens_turn_settings.isVisible() and bar.rectangle_tilt_settings.isVisible()

    bar.rectangle_tilt_settings.tilt_box.setValue(20.0)
    application.processEvents()
    assert window.model.state.elements[0].tilt_x_deg == 20.0
    turn_box = bar.lens_turn_settings.turn_box
    turn_box.setCurrentIndex(turn_box.findData(90.0))
    application.processEvents()
    plate = window.model.state.elements[0]
    assert (plate.rotation_deg, plate.tilt_x_deg) == (90.0, 20.0)
    window.close()
