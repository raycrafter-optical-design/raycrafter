"""GUI tests: the aperture tool, its diameter slider and how apertures are shown."""

import pytest

from raycrafter.core.state import PlacedAperture
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.report import build_report_html

from .helpers import FakeClick, element_menu_action, scene_point_on_axis


def window_with_a_placed_aperture(application, z_mm: float = 60.0) -> MainWindow:
    """A window on whose bench an aperture was placed with the tool, then selected with V."""
    window = MainWindow()
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_APERTURE].trigger()
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()
    window.tool_palette.tool_actions[Tool.MOVE].trigger()
    window.recompute_and_redraw()
    return window


def aperture_of(window: MainWindow) -> PlacedAperture:
    element = window.model.state.elements[0]
    assert isinstance(element, PlacedAperture)
    return element


def test_the_aperture_tool_places_open_apertures_until_another_tool_is_chosen(application):
    window = MainWindow()
    window.show()
    application.processEvents()
    side_view = window.side_view
    window.tool_palette.tool_actions[Tool.ADD_APERTURE].trigger()
    assert side_view.placement is not None
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 60.0)))
    assert side_view.placement is not None  # the tool stays on
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 200.0)))
    apertures = [e for e in window.model.state.elements if isinstance(e, PlacedAperture)]
    assert [aperture.z for aperture in apertures] == pytest.approx([60.0, 200.0], abs=1.0)
    assert all(aperture.is_open for aperture in apertures)
    assert window.model.state.source_z == 100.0  # still at the first lens
    window.tools.escape()
    assert side_view.placement is None
    window.close()


def test_a_selected_aperture_shows_its_diameter_slider(application):
    window = window_with_a_placed_aperture(application)
    bar = window.context_bar
    assert bar.pages.currentWidget() is bar.aperture_page.parentWidget()
    slider = bar.aperture_slider
    assert slider.value() == pytest.approx(11.0)  # 10 % wider than the 10 mm beam
    assert slider.box.suffix() == " mm (open)"
    assert slider.slider.value() == slider.slider.maximum()

    window.side_view.set_selected_element(None)
    assert bar.pages.currentWidget() is bar.empty_page.parentWidget()
    window.close()


def test_dragging_the_aperture_slider_sets_and_opens_it_as_one_undo_step(application):
    window = window_with_a_placed_aperture(application)
    slider = window.context_bar.aperture_slider
    window.model.clear_undo_history()

    slider.slider.setSliderDown(True)
    for step in (700, 400, 0):
        slider.slider.setValue(step)
        window.recompute_and_redraw()
        assert window.is_dragging()
    assert aperture_of(window).diameter_mm == 0.0
    assert "no light" in window.status_label.text()
    assert not window.model.history.can_undo
    slider.slider.setValue(500)
    slider.slider.setSliderDown(False)
    window.recompute_and_redraw()
    assert aperture_of(window).diameter_mm == pytest.approx(5.5)
    assert slider.box.suffix() == " mm"
    window.undo()
    assert aperture_of(window).is_open and not window.model.history.can_undo

    window.recompute_and_redraw()
    window.side_view.set_selected_element(0)
    slider.box.setValue(4.0)  # typed
    assert aperture_of(window).diameter_mm == 4.0
    slider.slider.setValue(slider.slider.maximum())  # the right end opens it
    assert aperture_of(window).is_open
    window.close()


def test_an_aperture_is_drawn_named_and_dragged_like_an_element(application):
    window = window_with_a_placed_aperture(application)
    side_view = window.side_view
    side_view.set_hovered_element(0)
    assert side_view.name_tag.toPlainText() == "Aperture (open)"
    blades_z, blades_y = side_view.element_graphics[0].shape.outline.getData()
    assert blades_z[0] == pytest.approx(60.0, abs=1.0)
    assert blades_y[0] == pytest.approx(5.5)  # the opening's edge

    lens_z = window.model.state.lenses[0].z
    region = side_view.element_graphics[0].region
    margin = side_view.element_graphics[0].grab_margin_mm
    region.setRegion((150.0 - margin, 150.0 + margin))  # dragged past the lens
    window.recompute_and_redraw()
    state = window.model.state
    assert isinstance(state.elements[1], PlacedAperture)
    assert state.elements[1].z == pytest.approx(150.0, abs=0.1)
    assert state.lenses[0].z == lens_z
    assert side_view.element_graphics[1].shape.outline.getData()[0][0] == pytest.approx(
        150.0, abs=0.1
    )
    window.close()


def test_the_menu_of_an_aperture_offers_only_what_applies(application):
    window = window_with_a_placed_aperture(application)
    texts = [action.text() for action in window.build_element_menu(0).actions()]
    assert "Delete\tDel" in texts and "Make assembly" in texts
    assert not any("Plossl" in text or "Replace" in text or "Swap" in text for text in texts)
    assert not element_menu_action(window, 0, "Flip\tF").isEnabled()
    window.flip_lens(0)  # the F key: nothing happens
    window.delete_element(0)
    window.recompute_and_redraw()
    assert len(window.side_view.element_graphics) == 1
    window.close()


def test_apertures_appear_in_the_bench_viewer_report_and_3d_scene(application):
    window = window_with_a_placed_aperture(application)
    window.open_bench_viewer()
    row = window.bench_viewer.element_section.child(0)
    assert (row.text(1), row.text(3)) == ("Aperture", "open")
    window.model.set_aperture_diameter(0, 6.0)
    window.recompute_and_redraw()
    assert row.text(3).startswith("Ø6 mm")

    assert "Aperture Ø6 mm" in build_report_html(window.model)
    scene = window.model.build_scene()
    assert [item.kind for item in scene.objects][:2] == ["aperture", "lens"]
    window.show_3d_view()
    application.processEvents()
    window.close()
