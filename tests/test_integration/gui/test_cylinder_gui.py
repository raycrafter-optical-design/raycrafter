"""GUI tests for cylindrical and rectangular lenses (#365): the singlet form makes one, the
context bar turns a selected one, the status line gives both sections' focal lengths, and the
MTF panel says where a curve stops short (#400)."""

import math

from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.state import BeamField, PlacedLens
from raycrafter.gui.analysis_panels import MtfPanel
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.singlet_form import SingletForm
from raycrafter.gui.status_readouts import StatusReadouts

WAVELENGTH_NM = 587.6


def cylinder_model() -> OpticalModel:
    """A plano-convex N-BK7 cylinder, 30 x 20 mm, power in y, alone on the bench."""
    surfaces = [
        LensSurface(25.84, 5.0, "N-BK7", is_cylinder=True),
        LensSurface(math.inf, 0.0, "air"),
    ]
    lens = PlacedLens("CYL", surfaces, 10.0, 10.0, rectangle_mm=(30.0, 20.0))
    model = OpticalModel(empty=True)
    state = lenses_alone([lens], WAVELENGTH_NM)
    state.image_z = lens.back_z + 46.7
    state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)]
    model.state = state
    return model


def test_the_form_makes_a_rectangular_cylinder(application):
    form = SingletForm(WAVELENGTH_NM, lambda spec, name: None)
    assert form.width_box.text() == "Round" and not form.spec().cylinder
    form.focal_length_box.setValue(50.0)
    form.diameter_box.setValue(20.0)
    form.width_box.setValue(30.0)
    form.cylinder_box.setChecked(True)
    spec = form.spec()
    assert spec.cylinder and spec.width_mm == 30.0
    assert form.name_box.placeholderText().endswith("30x20 best form cylinder")
    assert "no power in x" in form.result_label.text()


def test_the_status_line_gives_both_sections(application):
    model = cylinder_model()
    readouts = StatusReadouts()
    readouts.show_trace(model, model.trace_fast(), dragging=False)
    text = readouts.text()
    assert "EFL y=" in text and "x=∞" in text
    assert "(y)" in text and "(x)" not in text  # no f-number in x: no power there

    model.set_lens_rotation(0, 90.0)
    readouts.forget()
    readouts.show_trace(model, model.trace_fast(), dragging=False)
    text = readouts.text()
    assert "EFL y=∞" in text and "(x)" in text and "(y)" not in text


def test_the_report_gives_the_sections(application):
    from raycrafter.report.html_report import build_report_html

    model = cylinder_model()
    page = build_report_html(model)
    assert "EFL (y section)" in page and "BFL (x section)" in page
    assert "f-number (y section)" in page and "f-number (x section)" not in page


def test_a_selected_cylinder_is_turned_from_the_context_bar(application):
    window = MainWindow(cylinder_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    window.tools.select_element(window.model.state.elements[0])
    application.processEvents()
    settings = window.context_bar.lens_turn_settings
    assert settings.isVisible() and settings.power_label.text() == "power in y"
    assert [settings.turn_box.itemData(row) for row in range(2)] == [0.0, 90.0]
    geometry_before = settings.turn_box.geometry()

    settings.turn_box.setCurrentIndex(settings.turn_box.findData(90.0))
    application.processEvents()
    assert window.model.state.elements[0].rotation_deg == 90.0
    assert settings.power_label.text() == "power in x"
    assert settings.turn_box.geometry() == geometry_before  # the label's text moves nothing

    window.undo()  # one choice, one undo step
    application.processEvents()
    assert window.model.state.elements[0].rotation_deg == 0.0
    window.close()


def test_a_turned_rectangle_is_as_tall_in_the_side_view_as_its_section(application):
    from raycrafter.gui.lens_shapes import drawn_half_height_mm

    lens = cylinder_model().state.lenses[0]
    assert drawn_half_height_mm(lens) == 10.0
    lens.rotation_deg = 90.0
    assert drawn_half_height_mm(lens) == 15.0  # half its width now


def test_the_mtf_panel_says_in_its_legend_which_curve_stops(application):
    """At a line focus the sagittal MTF stops short (#400): its name in the legend says so, not a
    note over the curves, and the tooltip stays empty (tooltips are labels)."""
    model = cylinder_model()
    panel = MtfPanel()
    legend = panel.getPlotItem().legend
    mtf = model.compute_mtf()
    assert not mtf.unavailable_reason and mtf.notes
    panel.show_result(mtf, "0 deg")
    assert legend.getLabel(panel.sagittal_curve).text == "sagittal (stops short)"
    assert legend.getLabel(panel.tangential_curve).text == "tangential"
    assert panel.toolTip() == ""

    model.set_lens_rotation(0, 90.0)  # still a line focus, the other way round
    panel.show_result(model.compute_mtf(), "0 deg")
    assert legend.getLabel(panel.tangential_curve).text == "tangential (stops short)"
    assert legend.getLabel(panel.sagittal_curve).text == "sagittal"


# ------------------------------------------------------------ the bench seen from above (#449)


def test_the_bench_turns_to_its_x_z_section_and_back(application):
    import numpy as np

    from raycrafter.core.plot_geometry import ray_polylines
    from raycrafter.core.section_view import X_SECTION, Y_SECTION

    model = cylinder_model()  # 30 mm wide along x, 20 mm high along y, power in y
    window = MainWindow(model)
    window.show()
    application.processEvents()
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    view = window.side_view
    switch = view.section_switch
    assert switch.button.isEnabled() and switch.button.text() == "y/z"
    assert view.drawn_half_height_mm(0) == 10.0  # half its height
    pills = [widget.geometry() for widget in (view, window.field_editor)]

    switch.button.click()
    application.processEvents()

    assert view.section == X_SECTION and switch.button.text() == "x/z"
    assert view.drawn_half_height_mm(0) == 15.0  # half its width
    fast = window.drawn_traces[0]
    rays = ray_polylines(fast.paths[0], "x")
    across = np.concatenate([x for _, x in rays])
    assert np.nanmax(np.abs(across)) > 1.0  # a fan along x, spread across the beam
    # the cylinder has no power in x: the fan runs straight on, as wide as it came in
    last = np.array([x[np.isfinite(x)][-1] for _, x in rays])
    first = np.array([x[np.isfinite(x)][0] for _, x in rays])
    assert np.allclose(last, first, atol=1e-9)
    assert [widget.geometry() for widget in (view, window.field_editor)] == pills

    switch.button.click()
    assert view.section == Y_SECTION and switch.button.text() == "y/z"
    window.close()


def test_the_x_z_section_stays_when_a_mirror_is_added(application):
    """#576: it used to go back to y-z, which was the only section drawn with mirrors."""
    from raycrafter.core.section_view import X_SECTION

    model = cylinder_model()
    window = MainWindow(model)
    window.show()
    application.processEvents()
    window.recompute_and_redraw()
    window.side_view.section_switch.button.click()
    model.add_mirror()
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()

    switch = window.side_view.section_switch
    assert window.side_view.section == X_SECTION and switch.button.isEnabled()
    window.close()


# ------------------------------------------------------------ the light sheet (#439)


def test_the_psf_tab_shows_the_light_sheet_at_a_line_focus(application):
    from tests.act508 import act508_model

    window = MainWindow(cylinder_model())
    window.show()
    application.processEvents()
    panel = window.psf_panel
    panel.refresh(window.model)
    # Worked out on a thread of its own: the title says so until it is drawn.
    assert panel.pictures.currentWidget() is panel.light_sheet_plot
    assert not panel.heading_controls.isEnabled()
    assert "Working out" in panel.light_sheet_plot.getPlotItem().titleLabel.text
    panel.wait_for_light_sheet()
    assert "thick (FWHM)" in panel.light_sheet_plot.getPlotItem().titleLabel.text
    window.close()

    window = MainWindow(act508_model())  # round lenses: the PSF
    window.show()
    application.processEvents()
    window.psf_panel.refresh(window.model)
    assert window.psf_panel.pictures.currentWidget() is window.psf_panel.plot_widget
    assert window.psf_panel.heading_controls.isEnabled()
    window.close()


def test_a_light_sheet_still_being_worked_out_is_stopped_by_a_change_or_closing(application):
    window = MainWindow(cylinder_model())
    window.show()
    application.processEvents()
    panel = window.psf_panel
    panel.refresh(window.model)
    first = panel._worker
    panel.refresh(window.model)  # a change before it is done: the first is stopped
    assert first.isFinished() and panel._worker is not first
    application.processEvents()  # the first's late "finished" draws nothing
    assert "Working out" in panel.light_sheet_plot.getPlotItem().titleLabel.text
    window.close()  # stops the second, so no thread outlives the window
    assert panel._worker is None
