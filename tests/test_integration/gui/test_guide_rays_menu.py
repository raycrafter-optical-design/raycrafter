"""GUI test: the light guide's Fibre rays choice in the source's right-click menu (#96)."""

from raycrafter.core import examples
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.gui.main_window import MainWindow


def kohler_window() -> MainWindow:
    window = MainWindow()
    window.model.state = examples.paraxial_kohler_illumination()
    window.show_new_design()
    window.show()
    window.update_timer.stop()
    window.recompute_and_redraw()
    return window


def rays_actions(window: MainWindow):
    menu = window.build_gap_menu(SOURCE_GAP_INDEX)
    (fibre,) = [each for each in menu.actions() if each.text() == "Fibre rays"]
    return fibre.menu().actions()


def test_the_source_menu_chooses_what_the_light_guide_draws(application):
    window = kohler_window()
    cones, beams = rays_actions(window)
    assert cones.isChecked() and not beams.isChecked()

    beams.trigger()
    assert window.model.state.light_guide.rays == "directions"
    assert window.field_editor.guide_rays_box.currentData() == "directions"
    cones, beams = rays_actions(window)
    assert beams.isChecked() and not cones.isChecked()

    window.undo()
    assert window.model.state.light_guide.rays == "points"
    window.close()


def test_there_is_no_fibre_rays_entry_without_a_light_guide(application):
    window = MainWindow()
    menu = window.build_gap_menu(SOURCE_GAP_INDEX)
    assert "Fibre rays" not in [each.text() for each in menu.actions()]
    window.close()


def test_the_context_bar_chooses_what_the_light_guide_draws(application):
    window = kohler_window()
    settings = window.context_bar.field_settings
    assert not settings.rays_box.isHidden()
    assert settings.rays_box.currentData() == "points"

    settings.rays_box.activated.emit(1)  # the user chose Beams
    assert window.model.state.light_guide.rays == "directions"
    assert window.field_editor.guide_rays_box.currentData() == "directions"
    window.undo()
    window.recompute_and_redraw()
    assert window.model.state.light_guide.rays == "points"
    assert settings.rays_box.currentData() == "points"
    window.close()
