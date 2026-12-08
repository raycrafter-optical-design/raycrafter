"""GUI tests: the aberrations of a paraxial lens, set from the context bar (#323)."""

import pytest

from raycrafter.core.aberrated_lens import waves
from raycrafter.core.seidel import compute_seidel
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis


def test_a_paraxial_lens_is_given_aberrations_from_the_context_bar(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, bar = window.side_view, window.context_bar
    panel = bar.aberration_settings
    wavelength_nm = window.model.state.selected_field.wavelength_nm

    # The next lens: tick the box and dial spherical aberration; the ghost has it.
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    assert panel.aberrations() is None and not panel.sliders["W040"].isEnabled()
    panel.enabled_box.setChecked(True)
    panel.sliders["W040"].box.setValue(1.5)
    ghost = side_view.placement.elements[0]
    assert ghost.part_number == "Aberrated f=+100 mm"
    assert waves(ghost.aberrations.w040_um, wavelength_nm) == pytest.approx(1.5)
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 400.0)))
    window.tools.escape()  # back to Move with the new lens selected
    window.recompute_and_redraw()  # records the placing as an undo step
    index = side_view.selected_index
    lens = window.model.state.elements[index]
    assert lens.aberrations is not None and lens.aberrations.w040_um > 0.0
    assert lens.is_stop and window.model.state.fields_fill_stop  # the beams were fitted to it

    # Selected, the same panel edits it: W222 and W220 show the Petzval part beside W220.
    panel.sliders["W222"].box.setValue(2.0)
    panel.sliders["W220"].box.setValue(1.5)
    assert waves(lens.aberrations.w222_um, wavelength_nm) == pytest.approx(2.0)
    assert panel.petzval_label.text() == "Petzval +0.50 λ"  # W220 - W222 / 2
    assert "SIV +" in panel.sums_label.text()
    panel.full_field.setValue(10.0)
    assert lens.aberrations.full_field_deg == 10.0
    assert bar.is_dragging() is False

    # Unticking makes it a plain paraxial lens again. The edits were one undo step: undo goes
    # back to the lens as placed.
    panel.enabled_box.setChecked(False)
    assert lens.aberrations is None and lens.part_number == "Paraxial f=+100 mm"
    window.recompute_and_redraw()
    window.undo()
    restored = window.model.state.elements[index].aberrations
    assert restored is not None and restored.w222_um == 0.0 and restored.w040_um > 0.0
    window.close()


def place_plain_paraxial_lens(window, application):
    """A plain paraxial lens placed with the tool and left selected."""
    side_view = window.side_view
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 400.0)))
    window.tools.escape()
    window.recompute_and_redraw()
    application.processEvents()
    return side_view.selected_index


def test_ticking_aberrations_fits_the_beams_to_the_lens_and_fill_this_lens_does_it_again(
    application,
):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    model, panel = window.model, window.context_bar.aberration_settings
    index = place_plain_paraxial_lens(window, application)
    lens = model.state.elements[index]
    assert lens.aberrations is None and not model.state.fields_fill_stop

    # Ticking makes the lens the stop that the beams fill, as the Seidel analysis reads it.
    panel.enabled_box.setChecked(True)
    window.recompute_and_redraw()
    assert lens.is_stop and model.state.fields_fill_stop
    assert model.state.stop_fill_fraction == 1.0
    assert panel.full_field.value() == pytest.approx(lens.aberrations.full_field_deg, abs=0.05)
    panel.sliders["W040"].box.setValue(1.0)
    result = compute_seidel(model.state)
    assert result.lens_notes == {} and panel.scale_label.isHidden()
    wavelength_nm = model.state.selected_field.wavelength_nm
    assert result.waves_by_surface[-1, 0] == pytest.approx(
        waves(lens.aberrations.w040_um, wavelength_nm), abs=1e-6
    )
    assert panel.fill_button.isEnabled()

    # Nothing is locked: narrower beams are allowed, and the panel says how much of the lens
    # they fill. "Fill this lens" fits them again; one undo step brings the narrow beams back.
    model.set_fields_fill_stop(False)
    for light in model.state.fields:
        light.diameter_mm = 0.5 * 2.0 * lens.semi_aperture
    window.recompute_and_redraw()
    window.tools.show_paraxial_aberrations()
    # (the achromat in front of the lens narrows them, so not exactly half)
    assert "the beam fills" in panel.scale_label.text() and not panel.scale_label.isHidden()
    panel.fill_button.click()
    window.recompute_and_redraw()
    assert model.state.fields_fill_stop and panel.scale_label.text() == ""
    window.undo()
    assert not model.state.fields_fill_stop
    window.close()
