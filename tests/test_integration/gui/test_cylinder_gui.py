"""GUI tests for cylindrical and rectangular lenses (#365): the singlet dialog makes one, the
context bar turns a selected one, and the status line gives both sections' focal lengths."""

import math

from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.state import BeamField, PlacedLens
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.singlet_dialog import SingletDialog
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


def test_the_dialog_makes_a_rectangular_cylinder(application):
    dialog = SingletDialog(None, WAVELENGTH_NM, lambda spec, name: None)
    assert dialog.width_box.text() == "Round" and not dialog.spec().cylinder
    dialog.focal_length_box.setValue(50.0)
    dialog.diameter_box.setValue(20.0)
    dialog.width_box.setValue(30.0)
    dialog.cylinder_box.setChecked(True)
    spec = dialog.spec()
    assert spec.cylinder and spec.width_mm == 30.0
    assert dialog.name_box.placeholderText().endswith("30x20 best form cylinder")
    assert "no power in x" in dialog.result_label.text()


def test_the_status_line_gives_both_sections(application):
    model = cylinder_model()
    readouts = StatusReadouts()
    readouts.show_trace(model, model.trace_fast(), dragging=False)
    assert "EFL y=" in readouts.text() and "x=∞" in readouts.text()


def test_a_turned_cylinder_shows_no_focal_length_and_no_f_number(application):
    """At 45 degrees the y section's "EFL" was 100 mm in both sections, so it was shown plain,
    as a spherical lens's, with the line focus at 46.7 mm (review of #365)."""
    model = cylinder_model()
    model.set_lens_rotation(0, 45.0)
    readouts = StatusReadouts()
    readouts.show_trace(model, model.trace_fast(), dragging=False)
    text = readouts.text()
    assert "EFL: n/a (turned cylinders)" in text
    assert "EFL=" not in text and "BFL" not in text and "f/" not in text


def test_the_report_gives_the_sections_or_why_there_are_none(application):
    from raycrafter.report.html_report import build_report_html

    model = cylinder_model()
    page = build_report_html(model)
    assert "EFL (y section)" in page and "BFL (x section)" in page
    model.set_lens_rotation(0, 45.0)
    page = build_report_html(model)
    assert "n/a (turned cylinders)" in page and "EFL (y section)" not in page


def test_a_selected_cylinder_is_turned_from_the_context_bar(application):
    window = MainWindow(cylinder_model())
    window.show()
    window.tools.select_element(window.model.state.elements[0])
    application.processEvents()
    settings = window.context_bar.lens_turn_settings
    assert settings.isVisible() and settings.power_label.text() == "power along 90°"
    geometry_before = settings.turn_box.geometry()

    settings.turn_box.setValue(90.0)
    application.processEvents()
    assert window.model.state.elements[0].rotation_deg == 90.0
    assert settings.power_label.text() == "power along 0°"
    assert settings.turn_box.geometry() == geometry_before  # the label's text moves nothing
    window.close()


def test_a_turned_rectangle_is_as_tall_in_the_side_view_as_its_section(application):
    from raycrafter.gui.lens_shapes import drawn_half_height_mm

    lens = cylinder_model().state.lenses[0]
    assert drawn_half_height_mm(lens) == 10.0
    lens.rotation_deg = 90.0
    assert drawn_half_height_mm(lens) == 15.0  # half its width now
