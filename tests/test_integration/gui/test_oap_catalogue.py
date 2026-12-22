"""GUI tests: the catalogue's off-axis parabolas in the lens drawer (#481)."""

from raycrafter.core import OpticalModel
from raycrafter.core.state import OapPart, PlacedMirror
from raycrafter.gui.lens_browser import ALL_COATINGS
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.lenscatalog.catalog import OFF_AXIS_PARABOLAS

from .helpers import FakeClick, scene_point_on_axis


def test_the_drawer_lists_the_off_axis_parabolas_and_places_one(application):
    window = MainWindow(OpticalModel(empty=True))
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    browser = window.lens_browser
    browser.search_box.setText("MPD129")
    categories = [
        browser.tree.topLevelItem(row).text(0) for row in range(browser.tree.topLevelItemCount())
    ]
    assert any(OFF_AXIS_PARABOLAS in text for text in categories)

    assert browser.select_part_number("MPD129-P01", "Thorlabs")
    ghost = window.side_view.placement.elements[0]
    assert isinstance(ghost, PlacedMirror) and ghost.oap_part == OapPart("Thorlabs", "MPD129-P01")
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 30.0)))

    (mirror,) = window.model.state.elements
    assert isinstance(mirror, PlacedMirror) and mirror.is_off_axis
    assert mirror.focal_length_mm == 50.8 and mirror.diameter_mm == 25.4
    assert mirror.name == "Thorlabs MPD129-P01"
    window.close()


def test_the_vendor_filter_and_the_size_groups_work_for_them(application):
    window = MainWindow(OpticalModel(empty=True))
    browser = window.lens_browser
    controls = browser.filter_controls
    controls.coating_combo.setCurrentIndex(controls.coating_combo.findText(ALL_COATINGS))
    browser.search_box.setText("oap")
    shown = {entry.vendor for entry in browser.shown_entries}
    assert shown == {"Thorlabs", "Edmund Optics"}
    controls.vendor_combo.setCurrentIndex(controls.vendor_combo.findText("Edmund Optics"))
    assert {entry.vendor for entry in browser.shown_entries} == {"Edmund Optics"}
    assert all(entry.is_mirror for entry in browser.shown_entries)
    window.close()


def test_replacing_a_lens_does_not_offer_mirrors(application):
    window = MainWindow(OpticalModel())
    browser = window.lens_browser
    browser.search_box.setText("oap")
    assert browser.shown_entries
    browser.start_replacement("ACT508-200-A", None)
    assert not any(entry.is_mirror for entry in browser.shown_entries)
    browser.end_replacement()
    window.close()


def test_an_on_axis_mirror_is_placed_from_the_drawer_and_shown_read_only(application):
    """#534: the context bar names the part, with its size and curvature greyed out, and gives
    them back for a mirror made by hand."""
    window = MainWindow(OpticalModel(empty=True))
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    browser = window.lens_browser
    browser.search_box.setText("concave spherical")
    assert browser.select_part_number("43466", "Edmund Optics")
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 60.0)))
    (mirror,) = window.model.state.elements
    assert (mirror.radius_mm, mirror.diameter_mm) == (100.0, 25.0)
    assert mirror.name == "Edmund Optics 43466"

    settings = window.context_bar.mirror_settings
    boxes = (settings.radius_box, settings.conic_box, settings.size_boxes["diameter_mm"])
    settings.show_mirror(mirror)
    assert settings.shape_slot.currentWidget() is settings.outline_label
    assert settings.outline_label.text() == "43466"
    assert settings.radius_box.value() == 100.0
    assert not any(box.isEnabled() for box in boxes)
    settings.show_mirror(window.model.make_mirror(0.0, radius_mm=100.0))
    assert settings.shape_slot.currentWidget() is settings.shape_box
    assert all(box.isEnabled() for box in boxes)
    window.close()
