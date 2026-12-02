"""GUI tests: a curved image surface in the window (#191)."""

import math

import pytest

from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool


@pytest.fixture
def window(application):
    window = MainWindow()
    window.show()
    application.processEvents()
    yield window
    window.close()


def test_the_radius_box_is_there_with_every_tool(window, application):
    box = window.context_bar.image_radius.box
    for tool in (Tool.ADD_PARAXIAL_LENS, Tool.ADD_DETECTOR):
        window.tool_palette.tool_actions[tool].trigger()
        application.processEvents()
        assert box.isVisible() and box.text() == "flat"


def test_the_box_curves_the_image_and_the_side_view_draws_it(window):
    box = window.context_bar.image_radius.box
    curve = window.side_view.image_surface.curve

    box.lineEdit().setText("-90")
    box.interpretText()
    window.recompute_and_redraw()

    z, _y = curve.getData()
    image_z = window.model.state.image_z
    assert window.model.state.image_radius_mm == -90.0 and box.text() == "-90 mm"
    assert curve.isVisible() and z.max() == pytest.approx(image_z) and z.min() < image_z - 0.5
    assert window.side_view.image_line.pen.width() == 1

    box.lineEdit().setText("flat")
    box.interpretText()
    window.recompute_and_redraw()

    assert math.isinf(window.model.state.image_radius_mm)
    assert not curve.isVisible()
    assert window.side_view.image_line.pen.width() == 3


def test_the_arrows_step_the_curvature_through_flat(window):
    box = window.context_bar.image_radius.box
    radii = []
    for steps in (1, 1, -1, -1, -1):
        box.stepBy(steps)
        radii.append(window.model.state.image_radius_mm)

    assert radii == pytest.approx([2000.0, 1000.0, 2000.0, math.inf, -2000.0])
    box.setValue(3000.0)
    box.stepBy(-1)  # past flat: it stops there on the way
    assert math.isinf(window.model.state.image_radius_mm)


def test_a_radius_set_elsewhere_is_shown_and_a_tiny_one_refused(window):
    box = window.context_bar.image_radius.box
    window.model.set_image_radius(-113.236)
    window.recompute_and_redraw()
    assert box.text() == "-113.236 mm"

    box.setValue(0.5)

    assert window.model.state.image_radius_mm == -113.236
    assert box.value() == -113.236
    assert "radius" in window.statusBar().currentMessage()
