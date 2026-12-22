"""GUI test: a polygon or free-ellipse mirror (a scanner's plate, #451) shows its shape in the
mirror page read-only, and the shape drop-down never offers it."""

from PyQt6.QtWidgets import QApplication

from raycrafter.core.state import MirrorShape, PlacedMirror
from raycrafter.gui.mirror_settings import READ_ONLY_SHAPES

from .test_curved_mirror import window_with_a_placed_mirror

CORNERS = ((1.9, -5.0), (3.4, -2.0), (3.4, 2.0), (1.9, 5.0), (-1.6, 5.0), (-4.6, 2.0))


def test_a_polygon_mirror_shows_its_shape_and_the_drop_down_does_not_offer_it(application):
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    mirror = window.model.state.elements[1]
    assert isinstance(mirror, PlacedMirror)
    offered = [settings.shape_box.itemData(row) for row in range(settings.shape_box.count())]
    assert not set(READ_ONLY_SHAPES) & set(offered)
    assert settings.shape_slot.currentWidget() is settings.shape_box

    slot_before = settings.shape_slot.geometry()
    window.model.set_mirror(1, shape="polygon", outline_mm=CORNERS)
    settings.show_mirror(mirror)
    QApplication.processEvents()
    assert settings.shape_slot.currentWidget() is settings.outline_label
    assert settings.outline_label.text() == "polygon 8 x 10 mm"
    assert not any(box.isVisibleTo(settings) for box in settings.size_groups.values())
    assert settings.shape_slot.geometry() == slot_before  # the shape keeps its room

    window.model.set_mirror(1, shape="ellipse_free", width_mm=24.0, length_mm=9.0)
    settings.show_mirror(mirror)
    assert settings.outline_label.text() == "24 x 9 mm ellipse"
    window.model.set_mirror(1, shape="round")
    settings.show_mirror(mirror)
    assert settings.shape_slot.currentWidget() is settings.shape_box
    assert mirror.shape == MirrorShape.ROUND
