"""The PSF tab for light that leaves the design parallel: angles, and saying so (#596)."""

import pyqtgraph as pg

from raycrafter.core import examples
from raycrafter.core.model import OpticalModel
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.wavefront_panels import FAR_FIELD_LINE


def picture_lines(panel) -> list[str]:
    items = panel.plot_widget.getPlotItem().items
    return [item.toPlainText() for item in items if isinstance(item, pg.TextItem)]


def beam_expander(gap_error_mm: float = 0.0) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.state = examples.galilean_beam_expander()
    model.state.fields[0].diameter_mm = 4.0
    model.state.elements[1].z += gap_error_mm
    return model


def test_parallel_light_is_drawn_against_the_angle_and_an_image_in_micrometres(application):
    window = MainWindow(beam_expander(0.5))
    window.show()
    window.show_tab(window.psf_panel)
    window.update_slow_plots()
    panel = window.psf_panel
    tabs = window.tabs_holding(panel)
    assert tabs.isTabEnabled(tabs.indexOf(panel))
    assert [name.toPlainText() for name in panel.axis_names] == ["x angle (µrad)", "y angle (µrad)"]
    # The beam expander's laser is Gaussian, so its circle is not the plain Airy circle.
    assert picture_lines(panel) == [f"{FAR_FIELD_LINE}\nEquivalent Airy circle"]
    title = panel.plot_widget.getPlotItem().titleLabel.text
    assert "refocused)" in title
    assert "Airy angle" in panel.toolTip() and "far field" in panel.toolTip()
    shown_x, _shown_y = panel.plot_widget.getPlotItem().getViewBox().viewRange()
    assert shown_x[1] > 0.9 * panel.result.far_field.x_urad[-1]

    # The next design has an image: micrometres again, and no such line.
    focused = OpticalModel()
    focused.autofocus()
    panel.refresh(focused)
    assert [name.toPlainText() for name in panel.axis_names] == ["x (µm)", "y (µm)"]
    assert picture_lines(panel) == ["Equivalent Airy circle"]
    window.close()


def test_the_line_and_the_axis_name_do_not_meet_in_a_small_window(application):
    window = MainWindow(beam_expander())
    window.resize(1150, 750)
    window.show()
    window.set_analysis_mode(Mode.WAVEFRONT)
    window.show_tab(window.psf_panel)
    window.update_slow_plots()
    for _ in range(3):
        application.processEvents()
    panel = window.psf_panel
    plot = panel.plot_widget.getPlotItem()
    (line,) = [item for item in plot.items if isinstance(item, pg.TextItem)]
    line_edge = line.mapRectToScene(line.boundingRect()).right()
    name = panel.axis_names[0]
    assert line_edge < name.mapRectToScene(name.boundingRect()).left()
    window.close()
