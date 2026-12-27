"""GUI tests: the main window: style, Help and About, the bench viewer and the agent link."""

import gc
import math
import time
import webbrowser
from pathlib import Path

import pytest
from PyQt6.QtCore import QPoint, QRect, Qt
from PyQt6.QtGui import QContextMenuEvent, QDesktopServices, QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractSpinBox, QInputDialog, QLineEdit

import raycrafter
from raycrafter import codex_connect
from raycrafter.core.key_planes import all_focal_planes
from raycrafter.core.model import OpticalModel
from raycrafter.gui.about_dialog import DOCS_URL, EVALUATION_URL, PROJECT_URL, AboutDialog
from raycrafter.gui.app import fit_to_screen
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, RIGHT_ALIGNED
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.field_controls import PHANTOM_LIGHT
from raycrafter.gui.lens_browser import OVERHANG_PX
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.palette_frame import FOOTER_SLIVER_PX
from raycrafter.gui.side_readouts import analysis_top
from raycrafter.gui.style import TOOL_PALETTE_RISE_PX
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import NARROW_SCREEN_PX, WIDEST_MINIMUM_PX, element_menu_action


def test_shortcuts_for_the_bench_and_image_simulation(application):
    window = MainWindow(act508_model())
    assert window.web_report_action.shortcut().isEmpty()  # Rob: the web report needs none
    assert window.docked.buttons.buttons[DockedView.BENCH].shortcut() == QKeySequence("Ctrl+B")
    assert window.image_simulation_action.shortcut() == QKeySequence("Ctrl+I")


def test_bench_viewer_lists_highlights_follows_and_deletes(application):
    from raycrafter import palette
    from raycrafter.gui.ray_curves import HIGHLIGHTED_RAY_WIDTH_PX

    window = MainWindow(act508_model())
    window.model.add_lens("LA1509-A")
    window.model.add_field()
    window.side_view.rebuild_element_graphics()
    window.show()
    window.recompute_and_redraw()
    window.docked.buttons.buttons[DockedView.BENCH].click()
    viewer = window.docked.bench_viewer
    assert viewer.isVisible()

    # One row per lens and field, numbered as the Python API numbers them.
    lens_rows = [
        viewer.element_section.child(row) for row in range(viewer.element_section.childCount())
    ]
    assert [(row.text(0), row.text(1)) for row in lens_rows] == [
        ("0", "ACT508-200-A"),
        ("1", "LA1509-A"),
    ]
    assert lens_rows[0].text(3) == "Thorlabs, Ø50.8 mm, f=200 mm"
    assert lens_rows[1].text(3) == "Thorlabs, Ø25.4 mm, f=99.4 mm"
    assert viewer.field_section.childCount() == 2
    assert viewer.image_row.text(2) == f"{window.model.state.image_z:.1f}"

    # Clicking a lens row highlights the lens; clicking a field row thickens its rays.
    viewer.tree.setCurrentItem(lens_rows[1])
    assert window.side_view.highlighted_element_index == 1
    assert window.side_view.element_colour(1) == palette.LENS_HOVER
    viewer.tree.setCurrentItem(viewer.field_section.child(1))
    assert window.side_view.highlighted_field_index == 1
    assert window.side_view.ray_curves[1].opts["pen"].widthF() == HIGHLIGHTED_RAY_WIDTH_PX

    # Moving a lens updates its position in the list.
    viewer.tree.setCurrentItem(lens_rows[1])
    window.model.move_element(1, window.model.state.elements[1].z + 20.0)
    window.recompute_and_redraw()
    assert lens_rows[1].text(2).startswith(f"{window.model.state.elements[1].z:.1f}")
    assert lens_rows[1].isSelected()  # the selection survives the update

    # The last field cannot be deleted; a lens and other fields can.
    viewer.tree.setCurrentItem(viewer.field_section.child(0))
    viewer.field_section.child(1).setSelected(True)
    assert not viewer.delete_button.isEnabled()
    viewer.field_section.child(1).setSelected(False)
    viewer.delete_button.click()
    window.recompute_and_redraw()
    assert len(window.model.state.fields) == 1 and viewer.field_section.childCount() == 1

    viewer.tree.setCurrentItem(viewer.element_section.child(0))
    QTest.keyClick(viewer.tree, Qt.Key.Key_Delete)
    window.recompute_and_redraw()
    assert [lens.part_number for lens in window.model.state.elements] == ["LA1509-A"]
    assert viewer.element_section.childCount() == 1

    # Closing the viewer removes the highlight.
    viewer.tree.setCurrentItem(viewer.element_section.child(0))
    assert window.side_view.highlighted_element_index == 0
    window.docked.buttons.buttons[DockedView.BENCH].click()  # clicked again: the plots come back
    assert window.side_view.highlighted_element_index is None
    window.close()


LEFT_ALIGNED = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


def test_the_context_bar_boxes_are_one_slim_height_with_their_text_on_the_right(application):
    """Every number box and drop-down on every page of the context bar, as Rob chose."""
    window = MainWindow(act508_model())
    bar = window.context_bar
    boxes = bar.findChildren(QAbstractSpinBox) + bar.findChildren(CurrentFirstComboBox)
    assert len(boxes) > 20  # all the pages, shown or not
    for box in boxes:
        name = f"{type(box).__name__} {box.toolTip()[:40]!r}"
        assert box.height() == BOX_HEIGHT_PX, name
        alignment = box.alignment() if isinstance(box, QAbstractSpinBox) else box.text_alignment
        if box.objectName() == "fieldSelector":
            # Rob, 261221: the Fields drop-down is left-aligned, its first letter under the
            # side view's y axis.
            assert alignment == LEFT_ALIGNED, name
            continue
        assert alignment == RIGHT_ALIGNED, name


def test_help_menu_opens_the_documentation(application, monkeypatch):
    window = MainWindow(act508_model())
    opened_urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_urls.append(url.toString()))
    help_menu = window.menuBar().actions()[-1].menu()
    documentation = next(
        action for action in help_menu.actions() if action.text() == "RayCrafter Documentation"
    )
    documentation.trigger()
    assert opened_urls == [DOCS_URL]
    window.close()


def test_help_menu_opens_the_zemax_comparison_page(application, monkeypatch):
    """#291: the evaluation web page is one click from Help."""
    window = MainWindow(act508_model())
    opened_urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_urls.append(url.toString()))
    help_menu = window.menuBar().actions()[-1].menu()
    comparison = next(
        action for action in help_menu.actions() if action.text() == "Comparison with Zemax (web)"
    )
    comparison.trigger()
    assert opened_urls == [EVALUATION_URL]
    window.close()


def test_help_menu_offers_codex_after_claude(application, monkeypatch, tmp_path):
    """#512: the Codex entry sits right after the Claude one and opens its page."""
    window = MainWindow(act508_model())
    opened_urls = []
    monkeypatch.setattr(webbrowser, "open", opened_urls.append)
    monkeypatch.setattr(codex_connect, "write_page", lambda: tmp_path / "codex.html")
    actions = window.menuBar().actions()[-1].menu().actions()
    names = [action.text() for action in actions]
    codex = actions[names.index("Connect to Claude...") + 1]
    assert codex.text() == "Connect to Codex..."
    codex.trigger()
    assert opened_urls == [(tmp_path / "codex.html").as_uri()]
    window.close()


def test_about_box_shows_the_project_link(application):
    about = AboutDialog()
    assert "RayCrafter" in about.text_label.text()
    assert PROJECT_URL in about.text_label.text()
    assert f"Version {raycrafter.__version__}" in about.text_label.text()
    about.close()


def call_agent_tool_from_another_thread(application, client, tool_name, arguments):
    """Make an agent tool call from a thread, as the MCP server does, while Qt runs events."""
    import threading
    import time

    outcome = {}

    def call():
        try:
            outcome["result"] = client.call(tool_name, arguments)
        except Exception as error:  # handed back to the test
            outcome["error"] = error

    thread = threading.Thread(target=call)
    thread.start()
    while thread.is_alive():
        application.processEvents()
        time.sleep(0.005)
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def test_an_agent_edits_the_open_window_and_it_redraws(application, tmp_path):
    from raycrafter.control.link import LinkClient
    from raycrafter.gui.agent_link import AgentLink

    window = MainWindow(act508_model())
    window.show()
    endpoint_path = tmp_path / "agent_link.json"
    agent_link = AgentLink(window, endpoint_path)
    agent_link.start()
    try:
        client = LinkClient(endpoint_path)
        assert len(window.side_view.element_graphics) == 1

        design = call_agent_tool_from_another_thread(
            application, client, "add_lens", {"part_number": "AC254-050-A"}
        )
        assert len(design["elements"]) == 2
        assert len(window.model.state.elements) == 2
        assert len(window.side_view.element_graphics) == 2  # the picture followed the model

        summary = call_agent_tool_from_another_thread(application, client, "get_summary", {})
        assert summary["effective_focal_length_mm"] is not None

        # The call the Python API (Bench.connect) uses to copy the design is answered too.
        state = call_agent_tool_from_another_thread(application, client, "get_state", {})
        assert [lens["part_number"] for lens in state["elements"]][1] == "AC254-050-A"

        with pytest.raises(ValueError, match="There is no element 9"):
            call_agent_tool_from_another_thread(
                application, client, "delete_element", {"element": 9}
            )
        with pytest.raises(ValueError, match="Unknown tool"):
            call_agent_tool_from_another_thread(application, client, "__import__", {})
    finally:
        agent_link.stop()
        window.close()
    assert not endpoint_path.exists()


def test_an_agent_adds_a_fold_mirror_to_the_open_window_and_it_can_be_undone(application, tmp_path):
    from raycrafter.control.link import LinkClient
    from raycrafter.gui.agent_link import AgentLink

    window = MainWindow(act508_model())
    window.show()
    endpoint_path = tmp_path / "agent_link.json"
    agent_link = AgentLink(window, endpoint_path)
    agent_link.start()
    try:
        client = LinkClient(endpoint_path)
        design = call_agent_tool_from_another_thread(
            application, client, "insert_mirror", {"z_mm": 400.0, "turn_deg": 270.0}
        )
        assert design["elements"][1]["type"] == "fold_mirror"
        assert len(window.side_view.element_graphics) == 2  # the picture followed the model

        call_agent_tool_from_another_thread(
            application, client, "set_mirror", {"element": 1, "incidence_deg": 30.0}
        )
        assert window.model.state.elements[1].incidence_deg == 30.0
        where = call_agent_tool_from_another_thread(
            application, client, "get_position_in_space", {"z_mm": 400.0}
        )
        assert where["leg"] == 1

        window.undo()
        assert window.model.state.elements[1].incidence_deg == 45.0
        window.undo()
        assert len(window.model.state.elements) == 1
    finally:
        agent_link.stop()
        window.close()


def test_gaps_an_agent_sets_together_are_one_undo_step(application, tmp_path):
    from raycrafter.control.link import LinkClient
    from raycrafter.core.design_fingerprint import design_fingerprint
    from raycrafter.gui.agent_link import AgentLink

    model = OpticalModel(empty=True)
    for front_z in (100.0, 180.0, 330.0):
        model.insert_element(model.make_paraxial_lens(50.0, front_z))
    window = MainWindow(model)
    window.show()
    window.recompute_and_redraw()
    endpoint_path = tmp_path / "agent_link.json"
    agent_link = AgentLink(window, endpoint_path)
    agent_link.start()
    gaps = [
        {"element": 0, "before_mm": 80.0, "after_mm": 90.0},
        {"element": 1, "before_mm": 150.0, "after_mm": 120.0},
    ]
    try:
        call_agent_tool_from_another_thread(
            application,
            LinkClient(endpoint_path),
            "apply_optimised_gaps",
            {"task": "collimate", "gaps": gaps, "design": design_fingerprint(model.state)},
        )
        widths_mm = [gap.width_mm for gap in window.model.air_gaps()]
        assert widths_mm[:2] == pytest.approx([90.0, 120.0])
        window.undo()
        widths_mm = [gap.width_mm for gap in window.model.air_gaps()]
        assert widths_mm[:2] == pytest.approx([80.0, 150.0])
    finally:
        agent_link.stop()
        window.close()


def test_a_lens_swapped_by_an_agent_is_one_undo_step(application, tmp_path):
    """The lens, its way round and the gaps together (#593); the name of the lens stays."""
    from raycrafter.control.link import LinkClient
    from raycrafter.core.design_fingerprint import design_fingerprint
    from raycrafter.gui.agent_link import AgentLink

    model = OpticalModel(empty=True)
    for part_number, z in (("AC254-050-A", 100.0), ("AC254-100-A", 200.0)):
        model.insert_element(model.make_lens(part_number, z))
    model.state.elements[1].label = "Second"
    window = MainWindow(model)
    window.show()
    window.recompute_and_redraw()
    endpoint_path = tmp_path / "agent_link.json"
    agent_link = AgentLink(window, endpoint_path)
    agent_link.start()
    found = {
        "part_number": "LA1509-A",
        "supplier": "Thorlabs",
        "flipped": True,
        "is_present_lens": False,
        "gaps": [{"element": 0, "before_mm": 80.0, "after_mm": 140.0}],
    }
    before_mm = window.model.air_gaps()[0].width_mm
    try:
        call_agent_tool_from_another_thread(
            application,
            LinkClient(endpoint_path),
            "apply_lens_swap",
            {
                "element": 1,
                "found_design": found,
                "task": "expand",
                "design": design_fingerprint(model.state),
            },
        )
        lens = window.model.state.elements[1]
        assert (lens.part_number, lens.flipped, lens.name) == ("LA1509-A", True, "Second")
        assert window.model.air_gaps()[0].width_mm == pytest.approx(140.0)
        window.undo()
        lens = window.model.state.elements[1]
        assert (lens.part_number, lens.flipped, lens.name) == ("AC254-100-A", False, "Second")
        assert window.model.air_gaps()[0].width_mm == pytest.approx(before_mm)
    finally:
        agent_link.stop()
        window.close()


def test_the_window_can_be_made_narrow_enough_for_a_small_laptop(application):
    window = MainWindow(act508_model())
    window.show()
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX

    # A long warning in the status bar must not widen it.
    window.status_label.setText("a very long warning " * 100)
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    window.close()


def test_the_footer_with_a_tissue_phantom_fits_a_small_laptop(application):
    """#454: the longest footer (focus controls and the phantom's readouts) must not widen
    the window."""
    window = MainWindow(act508_model())
    window.resize(NARROW_SCREEN_PX, 700)
    window.show()
    choose_light(window, PHANTOM_LIGHT)
    application.processEvents()
    assert window.source_button.button.text() == "Phantom"
    window.recompute_and_redraw()
    window.update_slow_plots()
    end = time.monotonic() + 60.0  # the phantom's light: its share is wider than "computing"
    while window.phantom_results.is_computing and time.monotonic() < end:
        application.processEvents()
    application.processEvents()
    assert window.footer_row.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    assert window.width() == NARROW_SCREEN_PX
    window.close()


@pytest.mark.parametrize("keep_a_design", [False, True])
def test_a_narrow_context_bar_keeps_the_tool_settings_and_designs(application, keep_a_design):
    """Issue #128: nothing the user needs drops into the toolbar's overflow menu."""
    window = MainWindow(act508_model())
    window.show()
    if keep_a_design:
        window.model.add_named_design("A design with a fairly long name", "")
        window.design_bar.refresh()
    bar = window.context_bar
    for width in (NARROW_SCREEN_PX, 1300, 1450, NARROW_SCREEN_PX):
        window.resize(width, 800)
        for tool, action in window.tool_palette.tool_actions.items():
            action.trigger()
            for _ in range(3):
                application.processEvents()
            kept = [bar.pages, window.design_bar]
            assert all(widget.isVisible() for widget in kept), (width, tool)
            assert window.width() == width
    window.close()


def test_the_documents_name_stays_in_the_plots_top_right_corner(application):
    window = MainWindow(act508_model())
    window.show()
    window.resize(1200, 800)
    side_view = window.side_view
    readout = side_view.document_name
    readout.set_name("my_design")
    application.processEvents()

    def corner_px():
        scene_box = readout.item.mapRectToScene(readout.item.boundingRect())
        data_area = side_view.getPlotItem().vb.sceneBoundingRect()
        return data_area.right() - scene_box.right(), data_area.top() - scene_box.bottom()

    before = corner_px()
    assert readout.item.textItem.toPlainText() == "my_design"
    assert readout.item.textItem.font().italic()
    assert corner_px()[1] >= 0  # above the data area, never over an element
    side_view.getPlotItem().setXRange(-500, 3000, padding=0)  # other axis limits
    side_view.getPlotItem().setYRange(-7, 90, padding=0)
    application.processEvents()
    assert corner_px() == pytest.approx(before, abs=1)
    window.close()


def test_the_title_in_the_plot_has_no_extension(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.project_path = Path("a_design.raycrafter")
    window.files.update_title()
    assert window.side_view.document_name.full_name.startswith("a_design")
    assert ".raycrafter" not in window.side_view.document_name.full_name
    window.close()


def test_the_window_opens_no_larger_than_the_screen(application):
    window = MainWindow(
        act508_model()
    )  # already fitted to the test screen, so given a size to fit again
    window.resize(1450, 900)
    fit_to_screen(window, QRect(0, 25, 1280, 700))
    assert window.width() == 1280 and window.height() < 700
    # Inside the screen, with room above for the title bar: at (0, 0) macOS put the title bar
    # above the screen and Qt warned "outside any known screen".
    assert window.x() == 0 and window.y() > 25
    assert window.y() + window.height() <= 25 + 700

    window.resize(1200, 600)
    fit_to_screen(window, QRect(0, 0, 3000, 2000))  # a large screen changes nothing
    assert (window.width(), window.height()) == (1200, 600)
    window.close()


def test_a_held_paraxial_slider_counts_as_dragging(application, discard_unsaved_changes):
    window = MainWindow(act508_model())
    window.show()

    window.context_bar.focal_length.slider.setSliderDown(True)
    assert window.is_dragging()

    window.context_bar.focal_length.slider.setSliderDown(False)
    assert not window.is_dragging()
    window.close()


def test_the_focus_button_and_lock_focus_go_by_the_chosen_criterion(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.delete_element(0)
    window.model.add_lens("LA1509-A")  # spherical aberration: the two criteria differ
    window.model.state.fields[0].diameter_mm = 12.0
    window.run_autofocus()
    spot_z = window.model.state.image_z

    window.tools.palette.focus_criterion_actions["wavefront"].trigger()
    wavefront_z = window.model.state.image_z
    assert abs(wavefront_z - spot_z) > 0.01
    assert window.model.focus_criterion == "wavefront"

    window.lock_focus_button.setChecked(True)
    window.model.state.image_z += 5.0
    window.recompute_and_redraw()
    assert window.model.state.image_z == pytest.approx(wavefront_z, abs=1e-3)

    window.tools.palette.focus_criterion_actions["spot"].trigger()
    window.recompute_and_redraw()
    assert window.model.state.image_z == pytest.approx(spot_z, abs=1e-3)
    window.close()


def test_right_clicking_the_focus_button_opens_its_menu(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    palette = window.tools.palette
    gc.collect()  # it once cleared what the right-click was connected to, which then crashed

    button = window.focus_button
    assert button.parentWidget() is window.footer_row
    assert button.menu() is palette.focus_criteria_menu
    assert window.tool_palette.widgetForAction(palette.autofocus_action) is None
    place = QPoint(10, 10)
    reason = QContextMenuEvent.Reason.Mouse
    event = QContextMenuEvent(reason, place, button.mapToGlobal(place))
    application.sendEvent(button, event)
    application.processEvents()

    assert palette.focus_criteria_menu.isVisible()
    assert len(palette.focus_criteria_menu.actions()) == 2
    palette.focus_criteria_menu.close()
    window.close()


def test_a_lens_is_named_from_its_menu_and_the_name_is_shown_and_undone(application, monkeypatch):
    """#109: the hover tag gives the name and the part; focal points use the name."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    part_number = window.model.state.elements[0].part_number
    asked = []

    def name_it(_parent, _title, label, text=""):
        asked.append((label, text))
        return "Scan lens", True

    monkeypatch.setattr(QInputDialog, "getText", name_it)
    element_menu_action(window, 0, "Name…").trigger()
    window.recompute_and_redraw()
    assert asked == [(f"Name (blank: {part_number}):", "")]
    window.side_view.set_hovered_element(0)
    assert window.side_view.name_tag.toPlainText() == f"Scan lens · {part_number}"
    assert {plane.owner for plane in all_focal_planes(window.model.state)} == {"Scan lens"}

    window.undo()
    assert window.model.state.elements[0].name == part_number
    window.close()


def test_an_element_is_named_by_double_clicking_its_name_in_the_bench_viewer(application):
    window = MainWindow(act508_model())
    window.model.add_aperture(5.0)
    window.request_update()
    window.docked.show_view(DockedView.BENCH)
    application.processEvents()
    viewer = window.docked.bench_viewer
    row = viewer.element_section.child(1)
    assert row.text(1) == "Aperture"

    viewer.on_double_click(row, 1)  # opens the name for editing
    application.processEvents()
    editor = viewer.tree.focusWidget()
    assert isinstance(editor, QLineEdit)
    assert editor.text() == "" and editor.placeholderText() == "Aperture"
    editor.setText("Field iris")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    application.processEvents()
    window.recompute_and_redraw()
    assert window.model.state.elements[1].name == "Field iris"
    assert row.text(1) == "Field iris"

    viewer.on_double_click(row, 3)  # the details are not edited
    application.processEvents()
    assert not isinstance(viewer.tree.focusWidget(), QLineEdit)
    window.close()


def test_focus_lock_sits_left_of_the_footer_readouts(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    lock = window.lock_focus_button
    assert lock.isVisible() and lock.parentWidget() is window.footer_row
    label_x = window.status_label.mapTo(window.footer_row, QPoint()).x()
    assert lock.geometry().right() < label_x
    assert lock.iconSize().height() <= 20
    window.close()


@pytest.mark.parametrize("width,height", [(1150, 760), (1450, 900), (2560, 1440)])
def test_graph_paper_shares_optical_origin_across_window(application, width, height):
    window = MainWindow(act508_model())
    window.resize(width, height)
    window.show()
    application.processEvents()
    side = window.side_view
    viewport = side.viewport()
    origin = viewport.mapTo(window, side.grid_origin(viewport))
    for surface in (window.context_bar, window.centralWidget()):
        assert surface.mapTo(window, side.grid_origin(surface)) == origin
    footer = window.footer_row
    toolbar = window.tool_palette
    # The footer runs under the floating palette, which stops a sliver above the bottom.
    assert footer.mapTo(window, QPoint()).x() == 0
    assert footer.mapTo(window, footer.rect().bottomLeft()).y() > toolbar.geometry().bottom()
    assert window.centralWidget().mapTo(window, QPoint()).x() == 0
    assert side.mapTo(window, QPoint()).x() > toolbar.geometry().right()
    assert side.height() > 0
    assert window.left_tabs.width() > 0
    assert window.middle_tabs.geometry().right() < window.bottom_right.x()
    assert window.bottom_right.geometry().right() < window.centralWidget().width()


@pytest.mark.parametrize("width,height", [(1150, 760), (2560, 1440)])
def test_the_source_button_opens_the_editor_over_the_right_plot_only(application, width, height):
    window = MainWindow(act508_model())
    window.resize(width, height)
    window.show()
    application.processEvents()
    button = window.source_button.button
    plots = [window.left_tabs, window.middle_tabs]
    before = [plot.geometry() for plot in plots]
    shown = [pane.currentWidget() for pane in window.panes.panes]
    assert button.text() == "Field" and not button.isChecked()
    assert 8 <= window.width() - button.mapTo(window, button.rect().topRight()).x() <= 16
    button.click()
    application.processEvents()
    assert window.field_editor.isVisible() and button.isChecked()
    assert [plot.geometry() for plot in plots] == before
    left_edge, wide = button.x(), button.width()
    choose_light(window, True)
    application.processEvents()
    assert button.text() == "Object"
    assert (button.x(), button.width()) == (left_edge, wide)  # nothing moves
    button.click()
    application.processEvents()
    assert not window.field_editor.isVisible() and not button.isChecked()
    assert window.model.state.has_finite_object
    assert [plot.geometry() for plot in plots] == before
    assert [pane.currentWidget() for pane in window.panes.panes] == shown


def test_the_source_button_works_from_the_keyboard(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    button = window.source_button.button
    for opened in (True, False):
        button.setFocus()
        QTest.keyClick(button, Qt.Key.Key_Space)
        application.processEvents()
        assert window.field_editor.isVisible() == opened
    window.close()


def choose_light(window: MainWindow, kind: object) -> None:
    """Change the source as the editor's "Light" switch does."""
    box = window.field_editor.light_kind_box
    box.setCurrentIndex(box.findData(kind))


def test_switching_to_object_points_and_back_keeps_the_beam(application):
    """#454: the beam's width and offset, and the point's NA, survive the round trip."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    beam = window.model.state.selected_field
    beam.diameter_mm, beam.offset_mm = 7.0, 1.0
    choose_light(window, True)
    window.model.state.selected_field.numerical_aperture = 0.2
    choose_light(window, False)
    beam = window.model.state.selected_field
    assert (beam.diameter_mm, beam.offset_mm) == (7.0, 1.0)
    choose_light(window, True)
    assert window.model.state.selected_field.numerical_aperture == 0.2
    window.close()


def test_opening_the_catalogue_or_the_light_editor_closes_the_other(application):
    """#454: only one of the two is open at a time."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    button = window.source_button.button
    catalogue = window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS]
    catalogue.trigger()
    button.click()
    application.processEvents()
    assert window.field_editor.isVisible() and window.catalogue_drawer.isHidden()
    catalogue.trigger()
    application.processEvents()
    assert not window.catalogue_drawer.isHidden()
    assert not window.field_editor.isVisible() and not button.isChecked()
    window.close()


def test_the_bench_grid_lines_fall_on_round_values(application):
    window = MainWindow()
    window.show()
    application.processEvents()
    side = window.side_view
    box = side.getPlotItem().vb
    for cell_px, mm_per_px in zip(side.grid_cell_px(), box.viewPixelSize(), strict=True):
        cell_mm = cell_px * mm_per_px
        mantissa = cell_mm / 10 ** math.floor(math.log10(cell_mm) + 1e-9)
        assert round(mantissa, 6) in (1, 2, 5)
    window.close()


def test_the_focus_button_and_lock_stay_while_the_footer_shows_a_message(application):
    """#454: a status bar hides what it holds while it shows a temporary message."""
    window = MainWindow(act508_model())
    window.show()
    window.statusBar().showMessage("Click on the axis to place the lens")
    application.processEvents()
    assert window.focus_button.isVisible()
    assert window.lock_focus_button.isVisible()
    window.close()


def test_the_tool_palette_floats_from_the_context_bar_to_just_above_the_bottom(application):
    window = MainWindow(act508_model())
    window.resize(1200, 800)
    window.show()
    application.processEvents()
    toolbar = window.tool_palette.geometry()
    bar = window.context_bar.geometry()
    assert toolbar.left() == 0
    assert toolbar.top() == bar.bottom() + 1 - TOOL_PALETTE_RISE_PX
    assert toolbar.bottom() == window.height() - 1 - FOOTER_SLIVER_PX
    # Above the context bar where they overlap, and its Focus button is clear of it.
    raised = window.childAt(toolbar.center().x(), toolbar.top() + 2)
    assert raised is window.tool_palette or window.tool_palette.isAncestorOf(raised)
    assert window.focus_button.mapTo(window, QPoint()).x() > toolbar.right()
    window.resize(1000, 700)  # it follows the window
    application.processEvents()
    assert window.tool_palette.geometry().bottom() == window.height() - 1 - FOOTER_SLIVER_PX
    window.close()


def test_the_smallest_window_shows_every_tool(application):
    """#592: with one button more, a short window would have put the last tools in an overflow menu."""
    window = MainWindow(act508_model())
    window.show()
    window.resize(1150, 100)
    application.processEvents()
    palette = window.tool_palette
    buttons = [
        palette.widgetForAction(action)
        for action in palette.tool_actions.values()
        if action.isVisible() and palette.widgetForAction(action) is not None
    ]
    assert len(buttons) == 13 and all(button.isVisible() for button in buttons)
    assert max(button.geometry().bottom() for button in buttons) < palette.height()
    assert window.height() < 640  # and it still fits a small laptop's screen
    window.close()


def test_the_lens_drawer_continues_the_palette_with_round_corners_and_a_shadow(application):
    window = MainWindow(act508_model())
    window.resize(1200, 800)
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    drawer = window.catalogue_drawer
    drawer.slide.setCurrentTime(drawer.slide.duration())  # fully out
    application.processEvents()
    body = drawer.browser.geometry()
    picture = drawer.grab().toImage()

    def lightness(x, y):
        return picture.pixelColor(x, y).lightness()

    # It joins the palette: its left edge is under the palette's right-hand border.
    assert drawer.mapTo(window, QPoint()).x() == window.tool_palette.geometry().right()
    middle = body.center().y()
    # A shadow just right of it, fading out further away; and above and below it.
    assert lightness(body.right() + 3, middle) < lightness(body.right() + 30, middle)
    assert lightness(body.center().x(), body.top() - 2) < lightness(body.center().x(), 0)
    assert lightness(body.center().x(), body.bottom() + 2) < lightness(
        body.center().x(), drawer.height() - 1
    )
    # It overhangs the analysis row, so its edges do not sit on the rules above and below.
    row_top = drawer.workspace.mapTo(window, QPoint(0, analysis_top(drawer.modes))).y()
    assert drawer.browser.mapTo(window, QPoint()).y() == row_top - OVERHANG_PX
    footer_top = window.footer_row.mapTo(window, QPoint()).y()
    assert drawer.browser.mapTo(window, body.bottomLeft() - body.topLeft()).y() > footer_top
    # A click on the strip that holds the shadow does not close the drawer.
    closed = []
    drawer.dismissed.connect(lambda: closed.append(True))
    QTest.mouseClick(drawer, Qt.MouseButton.LeftButton, pos=QPoint(body.right() + 40, 1))
    assert not closed
    # The top right-hand corner is rounded: its very corner is not the drawer's colour.
    assert (
        picture.pixelColor(body.right(), body.top()).name()
        != picture.pixelColor(body.right() - 20, body.top() + 20).name()
    )
    window.close()
