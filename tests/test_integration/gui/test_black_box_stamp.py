"""The side view stamps a black box's short name across it, faint, and it follows the box and
the zoom; a bench with no black box has no stamp."""

from __future__ import annotations

import pytest

from raycrafter.core.element_drawing import STAMP_ALPHA, black_box_stamp
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.state import BeamField
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model

PART = "Thorlabs SL50-2P2"


def window_with_a_box(application) -> MainWindow:
    window = MainWindow(act508_model())
    window.show()
    window.model.state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=850.0)]
    window.model.state.elements.clear()
    window.model.insert_elements([window.model.make_lens(PART, front_z=100.0)])
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    application.processEvents()
    return window


def test_the_stamp_is_centred_inside_the_box_and_follows_a_move(application):
    window = window_with_a_box(application)
    side_view = window.side_view
    stamp_label = side_view.element_graphics[0].shape.stamp
    box = window.model.state.elements[0]
    assert stamp_label is not None and stamp_label.isVisible()
    assert stamp_label.toPlainText() == "SL50-2P2"
    assert stamp_label.textItem.defaultTextColor().alphaF() == pytest.approx(STAMP_ALPHA, abs=0.01)
    assert abs(stamp_label.pos().x() - 0.5 * (box.z + box.back_z)) < 1e-6
    assert stamp_label.pos().y() == 0.0
    assert stamp_label.stamp is not None
    assert stamp_label.stamp.text == black_box_stamp(box).text

    # It fits the box as drawn
    pixel_z = side_view.getPlotItem().vb.viewPixelSize()[0]
    assert stamp_label.boundingRect().width() <= (box.back_z - box.z) / pixel_z

    window.model.move_element(0, box.z + 30.0)
    window.recompute_and_redraw()
    application.processEvents()
    moved = window.model.state.elements[0]
    assert abs(stamp_label.pos().x() - 0.5 * (moved.z + moved.back_z)) < 1e-6
    window.close()


def test_the_stamp_is_left_out_when_the_box_is_drawn_too_small_to_read(application):
    window = window_with_a_box(application)
    side_view = window.side_view
    stamp_label = side_view.element_graphics[0].shape.stamp
    side_view.getPlotItem().vb.setXRange(0.0, 1.0e6, padding=0)  # zoomed far out
    application.processEvents()
    assert not stamp_label.isVisible()
    side_view.getPlotItem().vb.setXRange(80.0, 200.0, padding=0)
    application.processEvents()
    assert stamp_label.isVisible()
    window.close()


def test_the_engraved_trace_turns_round_with_the_lens_and_goes_with_the_stamp(application):
    window = window_with_a_box(application)
    stamp_label = window.side_view.element_graphics[0].shape.stamp
    window.side_view.getPlotItem().vb.setXRange(80.0, 200.0, padding=0)
    application.processEvents()
    assert stamp_label.engraving.isVisible()
    focus_z = stamp_label.engraving.getData()[0][-2]  # the last is a gap
    assert focus_z > stamp_label.pos().x()

    window.model.flip_lens(0)
    window.recompute_and_redraw()
    application.processEvents()
    assert stamp_label.engraving.getData()[0][-2] < stamp_label.pos().x()

    window.side_view.getPlotItem().vb.setXRange(0.0, 1.0e6, padding=0)
    application.processEvents()
    assert not stamp_label.engraving.isVisible()
    window.close()


def test_redrawing_the_folded_view_leaves_no_stale_stamps(application):
    """Each redraw makes new stamps; the old ones leave the plot item, not only its view box."""
    window = window_with_a_box(application)
    plot = window.folded.view.getPlotItem()
    counts = []
    for _ in range(3):
        window.folded.view.show_drawing(
            folded_drawing(window.model.state, *_paths(window)), window.side_view, fit=False
        )
        counts.append(len(plot.items))
    assert counts[0] == counts[1] == counts[2]
    window.close()


def _paths(window: MainWindow):
    fast = window.model.trace_fast()
    return fast.paths, fast.aperture_open_diameters_mm


def test_a_bench_with_no_black_box_has_no_stamp(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    assert all(graphics.shape.stamp is None for graphics in window.side_view.element_graphics)
    window.close()
