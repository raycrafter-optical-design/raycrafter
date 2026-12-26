"""Nothing in an analysis plot is cut off by the panel's edge: legend text, last tick label (#297)."""

import numpy as np
import pytest
from PyQt6.QtGui import QFont

from raycrafter.core.focus_curves import FieldCurvatureResult
from raycrafter.core.mtf import MtfResult
from raycrafter.gui.analysis_panels import FieldCurvaturePanel, MtfPanel

HALF_TICK_LABEL_PX = 10
SIZES = [(400, 300), (280, 260)]  # typical, and the smallest the plots may be


def mtf(reason: str = "") -> MtfResult:
    frequency = np.linspace(0.0, 100.0, 50)
    curve = np.exp(-frequency / 60.0)
    return MtfResult(frequency, curve, curve, curve, curve, unavailable_reason=reason)


def shown(panel, size, application):
    panel.resize(*size)
    panel.show()
    application.processEvents()
    return panel


def scene_right_edge(item) -> float:
    return item.sceneBoundingRect().right()


@pytest.mark.parametrize("size", SIZES)
def test_mtf_legend_text_is_inside_the_panel_even_after_an_unavailable_result(application, size):
    panel = shown(MtfPanel(), size, application)
    long_reason = "No diffraction image: the image plane is far from any focus, so the wavefront"
    panel.show_result(mtf(long_reason), "+3.0 deg")
    application.processEvents()
    panel.show_result(mtf(), "+3.0 deg")
    application.processEvents()
    legend = panel.getPlotItem().legend
    names = [label.text for _sample, label in legend.items]
    assert names == ["diffraction limit", "tangential", "sagittal"]
    assert all(label.width() > 0 for _sample, label in legend.items)
    assert scene_right_edge(legend) <= panel.viewport().width()
    assert scene_right_edge(panel.getPlotItem().vb) <= panel.viewport().width()


@pytest.mark.parametrize("size", SIZES)
def test_the_plot_area_leaves_room_for_a_tick_label_on_its_right_edge(application, size):
    panel = shown(FieldCurvaturePanel(), size, application)
    angles = np.linspace(0.0, 10.0, 11)
    panel.show_result(FieldCurvatureResult(angles, 0.008 * angles, -0.008 * angles), 5.0)
    application.processEvents()
    right = scene_right_edge(panel.getPlotItem().vb)
    # Half a three-digit tick label sticks out past the axis.
    assert right <= panel.viewport().width() - HALF_TICK_LABEL_PX


@pytest.mark.parametrize("size", SIZES)
def test_a_long_title_does_not_make_the_plot_wider_than_its_panel(application, size):
    panel = shown(FieldCurvaturePanel(), size, application)
    plot = panel.getPlotItem()
    plot.setTitle("No field curvature: " + "a long reason why there is none, " * 4, size="12pt")
    panel.resize(size[0] + 1, size[1])  # as when the window is resized
    application.processEvents()
    assert scene_right_edge(plot.vb) <= panel.viewport().width()


@pytest.mark.parametrize("size", SIZES)
def test_a_long_title_goes_on_to_another_line_and_none_of_it_is_cut_off(application, size):
    panel = shown(FieldCurvaturePanel(), size, application)
    plot = panel.getPlotItem()
    label = plot.titleLabel
    plot.setTitle("Short", size="10pt")
    application.processEvents()
    one_line_px = label.maximumHeight()
    plot.setTitle(
        "16 × 0 mm, ±5° · Max distortion -2.197% (f-tan θ, output angles) " * 2, size="10pt"
    )
    application.processEvents()
    text = label.item.mapRectToScene(label.item.boundingRect())
    assert text.left() >= 0 and text.right() <= panel.viewport().width() and text.top() >= 0
    assert text.bottom() <= plot.vb.mapRectToScene(plot.vb.boundingRect()).top() + 1
    plot.setTitle("Short", size="10pt")  # and the plot gets its height back
    application.processEvents()
    assert label.maximumHeight() == one_line_px


@pytest.mark.parametrize("size", SIZES)
def test_wide_lettering_does_not_push_the_plot_past_its_panel(application, size):
    """The title plus the y axis, whose width follows the tick labels, must fit the panel:
    Linux's default font is wider than macOS's, and at the smallest size they did not (#304)."""
    normal_font = application.font()
    wide_font = QFont(normal_font)
    wide_font.setPointSizeF(normal_font.pointSizeF() * 1.4)
    application.setFont(wide_font)
    try:
        panel = shown(FieldCurvaturePanel(), size, application)
        angles = np.linspace(0.0, 10.0, 11)
        panel.show_result(FieldCurvatureResult(angles, 0.008 * angles, -0.008 * angles), 5.0)
        application.processEvents()
        assert scene_right_edge(panel.getPlotItem().vb) <= panel.viewport().width() - 10
    finally:
        application.setFont(normal_font)


def test_capping_the_title_of_a_plot_being_torn_down_does_nothing(application):
    """#388 review: the y axis's geometryChanged reaches ``TitleWidthCap.cap_title`` also
    while the plot is torn down, after Qt has deleted the axis; it must not raise then."""
    from PyQt6 import sip

    from raycrafter.gui.style import TitleWidthCap

    panel = FieldCurvaturePanel()
    cap = panel.findChild(TitleWidthCap)
    assert cap is not None
    sip.delete(panel.getPlotItem().getAxis("left"))
    cap.cap_title()  # no RuntimeError
