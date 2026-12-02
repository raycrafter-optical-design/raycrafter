"""GUI tests: a curved image surface in the window (#191)."""

import math

import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QInputDialog

from raycrafter.gui.main_window import MainWindow


@pytest.fixture
def window(application):
    window = MainWindow()
    window.show()
    application.processEvents()
    yield window
    window.close()


def action(menu, text):
    return next(each for each in menu.actions() if each.text().startswith(text))


def test_the_menu_curves_the_image_and_the_side_view_draws_it(window, monkeypatch):
    curve = window.side_view.image_surface.curve
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *args, **kwargs: (-90.0, True))

    action(window.build_image_menu(), "Image surface radius").trigger()
    window.recompute_and_redraw()

    z, _y = curve.getData()
    image_z = window.model.state.image_z
    assert window.model.state.image_radius_mm == -90.0
    assert curve.isVisible() and z.max() == pytest.approx(image_z) and z.min() < image_z - 0.5
    assert window.side_view.image_line.pen.width() == 1

    action(window.build_image_menu(), "Make the image flat").trigger()
    window.recompute_and_redraw()

    assert math.isinf(window.model.state.image_radius_mm)
    assert not curve.isVisible()
    assert window.side_view.image_line.pen.width() == 3


def test_a_click_on_the_curve_away_from_its_vertex_is_on_the_image(window):
    window.model.set_image_radius(-60.0)
    window.recompute_and_redraw()
    view = window.side_view
    z, y = view.image_surface.curve.getData()
    on_curve = view.getPlotItem().vb.mapViewToScene(QPointF(float(z[10]), float(y[10])))
    far_off = view.getPlotItem().vb.mapViewToScene(QPointF(float(z[10]) - 15.0, float(y[10])))

    assert view.image_surface.is_at(on_curve)
    assert not view.image_surface.is_at(far_off)
