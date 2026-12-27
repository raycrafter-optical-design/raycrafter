"""GUI tests: an objective's back aperture is drawn 2 pixels wide, on every screen."""

from xml.etree import ElementTree

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtGui import QColor, QImage, QPainter

from raycrafter import palette
from raycrafter.core.element_drawing import OPENING_LINE_WIDTH_PX, lens_outline
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.model import OpticalModel
from raycrafter.gui.main_window import MainWindow
from raycrafter.lenscatalog import cousa

OBJECTIVE = "NIKON-CFI75-LWD16XW-JP2005189732-EX1"


@pytest.fixture
def window(application):
    window = MainWindow(OpticalModel(empty=True))
    window.resize(1440, 900)
    window.show()
    window.model.add_lens(OBJECTIVE)
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    window.finish_pending_redraw()
    application.processEvents()
    yield window
    window.close()


@pytest.mark.parametrize("screen_ratio", [1, 2])
def test_it_is_two_pixels_wide_on_a_screen_of_any_density(window, screen_ratio):
    view = window.side_view
    (z, y), _below = lens_outline(window.model.state.elements[0]).blades
    middle = view.getPlotItem().vb.mapViewToScene(QPointF(z[0], float(np.mean(y))))
    image = QImage(view.size() * screen_ratio, QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(screen_ratio)
    image.fill(QColor("white"))
    painter = QPainter(image)
    view.render(painter, QRectF(view.rect()), view.rect())
    painter.end()
    row, centre = round(middle.y() * screen_ratio), round(middle.x() * screen_ratio)
    darkness = [
        1.0 - image.pixelColor(column, row).lightnessF()
        for column in range(centre - 6 * screen_ratio, centre + 6 * screen_ratio)
    ]
    # Ink over paper: how many whole pixels of ink there are, whatever they are shared out as
    ink = (np.array(darkness) - min(darkness)).sum() / 0.75
    assert ink / screen_ratio == pytest.approx(OPENING_LINE_WIDTH_PX, abs=0.5)


def test_the_svg_and_the_folded_view_have_it_too(window, tmp_path):
    model = window.model
    path = model.save_svg(tmp_path / "bench.svg")
    root = ElementTree.parse(path).getroot()
    ink = [
        float(each.get("stroke-width"))
        for each in root.iter()
        if (each.get("stroke") or "").lower() == palette.LENS.lower()
    ]
    unit = min(ink) / 1.8  # a lens's other lines are 1.8 px wide
    assert [width / unit for width in ink if width > 1.05 * min(ink)] == pytest.approx(
        [OPENING_LINE_WIDTH_PX] * 2, abs=0.01
    )
    model.insert_element(model.make_mirror(40.0, turn_deg=90.0))
    trace = model.trace_fast()
    drawing = folded_drawing(model.state, trace.paths, trace.aperture_open_diameters_mm)
    _mirror, lens = drawing.elements
    assert len(lens.blades) == 2
    for _horizontal, vertical in lens.blades:  # across the leg that goes up
        assert np.ptp(vertical) == pytest.approx(0.0, abs=1e-9)


def test_a_housing_with_its_lenses_in_it_shows_the_stop_too(window):
    """The published Cousa: the pupil stop inside its first glass has blades of its own."""
    model = window.model
    model.delete_element(0)
    model.append_element(model.make_catalogue_part(cousa.PART_NUMBER, vendor="Other")[0][0])
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    (objective,) = model.state.elements
    blades = lens_outline(objective).blades
    assert len(blades) == 4  # and a surface with an opening smaller than the glass
    drawn_z, _drawn_y = window.side_view.element_graphics[0].shape.blades.getData()
    assert np.nanmin(drawn_z) == pytest.approx(min(z[0] for z, _y in blades))
