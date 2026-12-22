"""GUI tests: the aperture stop: choosing it, filling it, and what the window shows."""

import pytest

from raycrafter.core.state import PlacedAperture
from raycrafter.core.stop import stop_index
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tag_labels import TAG_TRIM_PX
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, element_menu_action, scene_point_on_axis


@pytest.fixture
def window(application):
    """The default lens (z = 100) with a 6 mm iris behind it."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.model.insert_element(window.model.make_aperture(150.0, 6.0))
    window.side_view.rebuild_element_graphics()
    redraw(window)
    yield window
    window.close()


def redraw(window: MainWindow) -> None:
    window.recompute_and_redraw()
    window.update_slow_plots()


def choose_stop(window: MainWindow, element_index: int) -> None:
    element_menu_action(window, element_index, "Aperture stop").trigger()
    redraw(window)


def tick_fill(window: MainWindow, fill: bool = True) -> None:
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    window.field_editor.fill_stop_box.setChecked(fill)
    redraw(window)


def test_the_menu_makes_an_element_the_stop_and_tags_it(window):
    tag = window.side_view.role_markers.stop_tag
    assert not tag.isVisible()
    choose_stop(window, 1)
    assert stop_index(window.model.state) == 1
    assert tag.isVisible() and tag.toPlainText() == "stop"
    assert element_menu_action(window, 1, "Aperture stop").isChecked()
    assert "tick" in window.statusBar().currentMessage()

    choose_stop(window, 0)  # the role moves; there is only one
    assert [element.is_stop for element in window.model.state.elements] == [True, False]
    choose_stop(window, 0)  # choosing it again clears it
    assert stop_index(window.model.state) is None
    assert not tag.isVisible()


def test_the_stop_tag_never_covers_a_planes_caption(application):
    # A 2-inch lens fills the plot's height, so its tag is at the top of the plot, where the
    # "source" caption is when the source plane is at the lens (the default bench).
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.model.state.source_z = window.model.state.elements[0].z
    choose_stop(window, 0)
    application.processEvents()
    side_view = window.side_view
    tag, caption = side_view.role_markers.stop_tag, side_view.source_label
    assert tag.isVisible() and caption.isVisible()
    boxes = [  # the drawn boxes, inside their text items' margins
        label.sceneBoundingRect().adjusted(0, TAG_TRIM_PX, 0, -TAG_TRIM_PX)
        for label in (tag, caption)
    ]
    assert not boxes[0].intersects(boxes[1])
    window.close()


def test_hovering_the_stop_names_it_in_place_of_its_tag(window):
    choose_stop(window, 1)
    side_view = window.side_view
    side_view.on_hover(scene_point_on_axis(side_view, 150.0))
    assert side_view.name_tag.toPlainText().endswith("· stop")
    assert not side_view.role_markers.stop_tag.isVisible()
    side_view.set_hovered_element(None)
    assert side_view.role_markers.stop_tag.isVisible()


def test_filling_the_stop_greys_the_sliders_it_sets_and_shows_their_values(window):
    editor = window.field_editor
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    redraw(window)
    assert not editor.fill_stop_box.isEnabled()  # no stop yet

    choose_stop(window, 1)
    tick_fill(window)
    width, offset = editor.value_sliders["diameter_mm"], editor.value_sliders["offset_mm"]
    assert editor.fill_stop_box.isChecked()
    assert not width.isEnabled() and not offset.isEnabled()
    assert editor.value_sliders["angle_deg"].isEnabled()
    # 6 mm at 50 mm behind the 200 mm lens needs a wider beam at the lens.
    assert 7.0 < width.value() < 9.0
    assert window.model.state.fields[0].diameter_mm == 10.0  # the typed value is kept

    tick_fill(window, False)
    assert width.isEnabled() and width.value() == 10.0
    window.undo()
    redraw(window)
    assert window.model.state.fields_fill_stop and not width.isEnabled()


def test_the_status_bar_says_what_stops_the_stop_from_being_filled(window):
    choose_stop(window, 1)
    tick_fill(window)
    assert "before the stop" not in window.status_label.text()
    window.model.set_aperture_diameter(1, 80.0)  # wider than the lens can pass
    redraw(window)
    assert "ACT508-200-A (element 0) clips the light before the stop" in window.status_label.text()


def test_a_field_that_cannot_fill_the_stop_is_said_so_and_keeps_its_sliders(window):
    # A collimated beam focuses on a stop at a paraxial lens's focal plane.
    window.delete_element(1)
    window.delete_element(0)
    window.model.insert_element(window.model.make_paraxial_lens(100.0, 100.0))
    window.model.insert_element(window.model.make_aperture(200.0, 5.0))
    window.side_view.rebuild_element_graphics()
    choose_stop(window, 1)
    tick_fill(window)
    assert "Field 0 cannot fill the stop" in window.status_label.text()
    assert window.field_editor.value_sliders["diameter_mm"].isEnabled()


def test_a_stop_apertures_slider_does_not_open_it(window):
    choose_stop(window, 1)
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 150.0)))
    slider = window.context_bar.aperture_slider
    assert side_view.selected_index == 1 and not slider.can_open
    slider.slider.setValue(slider.slider.maximum())
    aperture = window.model.state.elements[1]
    assert isinstance(aperture, PlacedAperture) and aperture.diameter_mm is not None
    assert aperture.diameter_mm > 6.0
    assert "open" not in slider.box.suffix()


def test_an_open_aperture_takes_a_size_when_chosen_as_the_stop(window):
    window.model.set_aperture_diameter(1, None)
    redraw(window)
    choose_stop(window, 1)
    assert window.model.state.elements[1].diameter_mm > 0.0


def test_the_bench_list_says_which_is_the_stop(window):
    choose_stop(window, 1)
    window.docked.show_view(DockedView.BENCH)
    row = window.docked.bench_viewer.element_section.child(1)
    assert "aperture stop" in row.text(3)
    window.docked.show_view(DockedView.PLOTS)
