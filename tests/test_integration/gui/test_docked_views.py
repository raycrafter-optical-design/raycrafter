"""The bench and 3D views docked in place of the middle and right plots (#499)."""

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QColor, QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QWidget

from raycrafter import palette
from raycrafter.gui.docked_views import SHOWN_KEY, DockedView
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model


def shown_window(application) -> MainWindow:
    window = MainWindow(act508_model())
    window.resize(1300, 850)
    window.show()
    application.processEvents()
    return window


def test_a_docked_view_takes_the_place_of_the_middle_and_right_plots(application):
    window = shown_window(application)
    docked = window.docked
    left_before = window.left_tabs.geometry()
    middle, right = window.middle_tabs.geometry(), window.bottom_right.geometry()

    docked.buttons.buttons[DockedView.BENCH].click()
    application.processEvents()
    assert docked.area.isVisible() and docked.bench_viewer.isVisible()
    assert not window.middle_tabs.isVisible() and not window.bottom_right.isVisible()
    # It covers both panes, and the left pane (the spot) neither moves nor changes size.
    assert docked.area.geometry().left() == middle.left()
    assert docked.area.geometry().right() == right.right()
    assert window.left_tabs.geometry() == left_before
    # The panes it covers are not computed.
    assert not window.is_in_front(window.middle_tabs.currentWidget())
    assert not window.is_in_front(window.right_tabs.currentWidget())

    # One button is lit at a time.
    assert docked.buttons.buttons[DockedView.BENCH].isChecked()
    docked.buttons.buttons[DockedView.VIEW_3D].click()
    assert docked.shown is DockedView.VIEW_3D
    assert docked.buttons.buttons[DockedView.VIEW_3D].isChecked()
    assert not docked.buttons.buttons[DockedView.BENCH].isChecked()
    assert not docked.buttons.buttons[DockedView.BENCH].isChecked()

    # Clicking the lit button brings the plots back as they were.
    docked.buttons.buttons[DockedView.VIEW_3D].click()
    application.processEvents()
    assert docked.shown is DockedView.PLOTS and not docked.area.isVisible()
    assert not any(button.isChecked() for button in docked.buttons.buttons.values())
    assert window.middle_tabs.isVisible() and window.bottom_right.isVisible()
    assert window.middle_tabs.geometry() == middle and window.bottom_right.geometry() == right
    assert window.left_tabs.geometry() == left_before
    assert window.is_in_front(window.middle_tabs.currentWidget())
    window.close()


def test_the_view_buttons_are_dark_blue_and_have_no_menu_items(application):
    """Rob 261222: Bench and 3D stand out from the analysis modes beside them, in dark blue
    lettering, and dark blue behind the lit one; the View menu no longer lists them."""
    window = shown_window(application)
    ink = QColor(palette.VIEW_BUTTON_INK)
    bench = window.docked.buttons.buttons[DockedView.BENCH]
    bench.click()
    application.processEvents()
    three_d = window.docked.buttons.buttons[DockedView.VIEW_3D]
    assert three_d.geometry().left() - bench.geometry().right() > 3  # apart, not joined (#514)
    lit = bench.grab().toImage()
    assert lit.pixelColor(lit.width() // 2, 2) == ink  # the ground, above the lettering

    other = window.docked.buttons.buttons[DockedView.VIEW_3D].grab().toImage()
    colours = {
        other.pixelColor(x, y).name() for x in range(other.width()) for y in range(other.height())
    }
    assert ink.name() in colours  # the lettering

    view_menu = next(
        action.menu() for action in window.menuBar().actions() if action.text() == "View"
    )
    texts = [action.text() for action in view_menu.actions()]
    assert "Bench view" not in texts and "3D view" not in texts
    window.close()


def test_the_buttons_move_nothing_and_the_choice_is_remembered(
    application, private_window_settings
):
    window = shown_window(application)
    row = [window.mode_buttons, window.evaluation_bar, window.side_view, window.left_tabs]
    before = [widget.geometry() for widget in row]
    window.docked.show_view(DockedView.BENCH)
    application.processEvents()
    assert [widget.geometry() for widget in row] == before
    settings = QSettings(str(private_window_settings), QSettings.Format.IniFormat)
    assert settings.value(SHOWN_KEY) == "bench"
    window.close()

    again = shown_window(application)  # the next session starts with the bench shown
    assert again.docked.shown is DockedView.BENCH
    assert again.docked.buttons.buttons[DockedView.BENCH].isChecked()
    # The view restored at start-up sits over the middle and right panes, not elsewhere.
    area, middle, right = again.docked.area, again.middle_tabs, again.bottom_right
    assert area.geometry().left() == middle.geometry().left()
    assert area.geometry().right() == right.geometry().right()
    assert area.geometry().top() == middle.geometry().top()
    again.close()


def test_a_hidden_view_costs_nothing_and_the_3d_view_waits_for_the_slow_path(
    application, monkeypatch
):
    window = shown_window(application)
    scenes = []
    build_scene = window.model.build_scene
    monkeypatch.setattr(
        window.model, "build_scene", lambda *shown: scenes.append(1) or build_scene(*shown)
    )

    window.docked.show_view(DockedView.BENCH)
    viewer = window.docked.bench_viewer
    refreshes = []
    monkeypatch.setattr(viewer, "refresh", lambda *_args: refreshes.append(1))
    window.recompute_and_redraw()
    assert refreshes == [1]  # shown: on every change

    window.docked.show_view(DockedView.VIEW_3D)  # shown: brought up to date once
    assert window.docked.view_3d is not None and len(scenes) == 1
    refreshes.clear()
    window.recompute_and_redraw()
    assert refreshes == []  # the hidden bench list is left alone
    assert len(scenes) == 1  # no new scene on the fast path...
    window.update_slow_plots()
    assert len(scenes) == 2  # ...only on the slow path

    window.docked.show_view(DockedView.PLOTS)
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert len(scenes) == 2 and refreshes == []  # hidden: nothing
    window.close()


def test_the_illumination_editor_keeps_the_right_column(application):
    window = shown_window(application)
    window.docked.show_view(DockedView.BENCH)
    window.tools.choose_tool(Tool.ADD_FIELD)
    application.processEvents()
    assert window.bottom_right.isVisible()
    assert window.bottom_right.currentWidget() is window.editor_scroll
    area = window.docked.area.geometry()
    assert area.right() < window.bottom_right.geometry().left()
    window.tools.choose_tool(Tool.MOVE)
    application.processEvents()
    assert not window.bottom_right.isVisible()
    assert window.docked.area.geometry().right() > area.right()
    window.close()


def test_showing_a_covered_plot_brings_the_plots_back(application):
    window = shown_window(application)
    window.docked.show_view(DockedView.VIEW_3D)
    middle_panel = window.middle_tabs.widget(0)
    window.show_tab(middle_panel)
    assert window.docked.shown is DockedView.PLOTS
    assert window.is_in_front(middle_panel)
    window.close()


def test_delete_in_the_docked_bench_list_deletes_its_selection(application):
    """The window's own Delete shortcut (what is under the pointer) must not take the key from
    the list, now that the list is in the window. Keys are sent to the window, as a real key
    press is, so that the shortcuts are tried."""
    window = shown_window(application)
    window.model.add_field()
    window.recompute_and_redraw()
    window.docked.show_view(DockedView.BENCH)
    viewer = window.docked.bench_viewer
    window.activateWindow()
    viewer.tree.setFocus()
    viewer.tree.setCurrentItem(viewer.field_section.child(1))
    application.processEvents()
    QTest.keyClick(window.windowHandle(), Qt.Key.Key_Delete)
    application.processEvents()
    assert len(window.model.state.fields) == 1
    window.close()


def test_the_bench_list_comes_back_after_the_plots(application):
    # Bench, then the plots, then Bench again: the list was left hidden, a blank area.
    window = shown_window(application)

    window.docked.show_view(DockedView.BENCH)
    window.docked.show_view(DockedView.PLOTS)
    window.docked.show_view(DockedView.BENCH)
    application.processEvents()

    assert window.docked.area.isVisible()
    assert window.docked.bench_viewer.isVisible()
    window.close()


def test_the_3d_view_opens_fitted_and_shift_drag_pans(application):
    from PyQt6.QtCore import QPoint, QPointF
    from PyQt6.QtGui import QMouseEvent, QVector3D

    window = shown_window(application)
    window.docked.show_view(DockedView.VIEW_3D)
    application.processEvents()
    view = window.docked.view_3d
    azimuth, elevation = view.gl_view.opts["azimuth"], view.gl_view.opts["elevation"]
    assert elevation >= 15.0 and abs(azimuth + 90.0) >= 20.0  # oblique, never edge-on
    centre = QVector3D(view.gl_view.opts["center"])

    def mouse(kind, position, modifiers):
        return QMouseEvent(
            kind, QPointF(position), QPointF(position), Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton, modifiers,
        )  # fmt: skip

    shift = Qt.KeyboardModifier.ShiftModifier
    view.gl_view.mouseMoveEvent(mouse(QMouseEvent.Type.MouseMove, QPoint(10, 10), shift))
    view.gl_view.mouseMoveEvent(mouse(QMouseEvent.Type.MouseMove, QPoint(40, 30), shift))
    assert view.gl_view.opts["center"] != centre  # panned
    assert view.gl_view.opts["azimuth"] == azimuth  # not rotated
    window.close()


def test_the_3d_view_is_fitted_to_the_drawing_area_it_ends_up_with(application):
    import itertools

    import numpy as np

    from raycrafter.core.scene_camera import FIT_MARGIN, fitting_distance, to_view

    window = shown_window(application)
    window.docked.show_view(DockedView.VIEW_3D)
    application.processEvents()
    window.resize(900, 1000)  # a different shape: the view refits until the user moves it
    application.processEvents()
    view = window.docked.view_3d
    low, high = (to_view(corner, view.lying) for corner in view.scene.bounds())
    corners = np.array(list(itertools.product(*zip(low, high)))) - 0.5 * (low + high)
    aspect = view.gl_view.width() / view.gl_view.height()
    options = view.gl_view.opts
    expected = fitting_distance(corners, options["azimuth"], options["elevation"], aspect)
    assert abs(options["distance"] - expected) < 1e-6 * expected
    assert FIT_MARGIN > 1.0
    window.close()


def test_a_new_design_gets_the_opening_3d_view_wherever_the_camera_was_left(application):
    from raycrafter.core.examples import EXAMPLES

    window = shown_window(application)
    window.docked.show_view(DockedView.VIEW_3D)
    application.processEvents()
    view = window.docked.view_3d
    view.gl_view.interacted.emit()  # the user turns the camera for this design...
    view.gl_view.setCameraPosition(distance=1.0, azimuth=10.0, elevation=80.0)
    assert not view.fit_on_resize

    window.files.new_from_example(next(iter(EXAMPLES)))  # ...then opens another
    window.docked.show_view(DockedView.VIEW_3D)  # that example shows the plots
    window.update_slow_plots()  # where the 3D view gets its new scene
    application.processEvents()
    assert view.gl_view.opts["distance"] > 1.0  # fitted again to the new design
    assert view.gl_view.opts["elevation"] != 80.0
    window.close()


def detached_window(application) -> MainWindow:
    """A window whose 3D view has been detached with the view's own button."""
    window = shown_window(application)
    window.docked.show_view(DockedView.VIEW_3D)
    application.processEvents()
    window.docked.view_3d.detach_button.click()
    application.processEvents()
    return window


def test_the_3d_views_buttons_are_shaped_as_bench_and_3d(application):
    window = shown_window(application)
    window.docked.show_view(DockedView.VIEW_3D)
    application.processEvents()
    view = window.docked.view_3d
    bench = window.docked.buttons.buttons[DockedView.BENCH]
    for button in (*view.view_buttons.values(), view.detach_button):
        assert button.height() == bench.height()
        assert button.objectName() == bench.objectName()
        assert button.property("position") == bench.property("position")
        assert not button.property("docked")  # uncoloured
    detach = view.detach_button
    assert detach.mapTo(view, detach.rect().topRight()).x() >= view.width() - 3
    assert detach.mapTo(view, detach.rect().topRight()).y() <= 3
    window.close()


def test_detaching_uncovers_the_plots_and_keeps_the_same_view(application, private_window_settings):
    window = shown_window(application)
    docked = window.docked
    docked.show_view(DockedView.VIEW_3D)
    application.processEvents()
    view = docked.view_3d
    view.gl_view.interacted.emit()  # the camera placed by hand
    view.gl_view.setCameraPosition(distance=321.0, azimuth=-60.0, elevation=25.0)
    camera = ("distance", "azimuth", "elevation")

    view.detach_button.click()
    application.processEvents()
    assert docked.detached and docked.view_3d is view
    assert docked.view_window.isVisible() and view.window() is docked.view_window
    assert not docked.view_window.isModal()
    assert docked.view_window.windowTitle() == "3D view"
    assert view.detach_button.accessibleName().startswith("Attach:")
    assert docked.shown is DockedView.PLOTS and not docked.area.isVisible()
    assert window.middle_tabs.isVisible() and window.bottom_right.isVisible()
    assert not docked.covers(window.middle_tabs)
    assert window.is_in_front(window.middle_tabs.currentWidget())
    assert not docked.buttons.buttons[DockedView.VIEW_3D].isChecked()
    assert [view.gl_view.opts[key] for key in camera] == [321.0, -60.0, 25.0]
    # Detaching is not remembered: the next session starts with the view docked.
    settings = QSettings(str(private_window_settings), QSettings.Format.IniFormat)
    assert settings.value(SHOWN_KEY) == "3d"

    view.detach_button.click()  # attach
    application.processEvents()
    assert not docked.detached and docked.shown is DockedView.VIEW_3D
    assert not docked.view_window.isVisible()
    assert view.window() is window and view.isVisible() and docked.area.isVisible()
    assert view.detach_button.accessibleName().startswith("Detach:")
    assert [view.gl_view.opts[key] for key in camera] == [321.0, -60.0, 25.0]
    window.close()


def test_closing_the_detached_window_attaches_the_view_again(application):
    window = detached_window(application)
    docked, view = window.docked, window.docked.view_3d

    def press_escape() -> None:  # sent to the window, as a real key press is
        docked.view_window.activateWindow()
        application.processEvents()
        QTest.keyClick(docked.view_window.windowHandle(), Qt.Key.Key_Escape)

    for close in (docked.view_window.close, press_escape):
        if not docked.detached:
            view.detach_button.click()
        close()
        application.processEvents()
        assert not docked.detached and docked.view_3d is view
        assert view.window() is window and view.isVisible()
        assert not docked.view_window.isVisible()
    window.close()


def test_a_detached_view_follows_edits_and_leaves_bench_to_the_main_window(
    application, monkeypatch
):
    window = detached_window(application)
    docked = window.docked
    scenes = []
    monkeypatch.setattr(docked.view_3d, "show_scene", scenes.append)
    window.model.add_field()
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert scenes

    docked.buttons.buttons[DockedView.BENCH].click()
    application.processEvents()
    assert docked.shown is DockedView.BENCH and docked.bench_viewer.isVisible()
    assert docked.detached and docked.view_window.isVisible()

    # The 3D button brings the window forward, without a second view or lighting up.
    three_d = docked.buttons.buttons[DockedView.VIEW_3D]
    view = docked.view_3d
    three_d.click()
    assert docked.view_3d is view and docked.detached
    assert docked.shown is DockedView.BENCH and not three_d.isChecked()
    window.close()


def test_closing_the_main_window_closes_the_detached_view(application):
    window = detached_window(application)
    window.close()
    application.processEvents()
    assert not window.isVisible()
    assert not window.docked.view_window.isVisible()


def test_the_detached_view_undoes_the_design(application):
    window = detached_window(application)
    fields = len(window.model.state.fields)
    window.model.add_field()
    window.recompute_and_redraw()
    window.docked.view_window.activateWindow()
    QTest.keySequence(window.docked.view_window.windowHandle(), QKeySequence.StandardKey.Undo)
    application.processEvents()
    assert len(window.model.state.fields) == fields
    window.close()


def test_escape_attaches_the_view_again_once_its_picture_was_clicked(application):
    """The picture then has the keys, and pyqtgraph kept every one to itself."""
    window = detached_window(application)
    docked, picture = window.docked, window.docked.view_3d.gl_view
    picture.setFocus()
    QTest.keyClick(picture, Qt.Key.Key_Escape)
    application.processEvents()
    assert not docked.detached and docked.shown is DockedView.VIEW_3D
    window.close()


def test_the_3d_views_buttons_are_whole_or_left_out(application):
    """Beside an instrument's panel in a window 911 px wide the view had 95 px, and four blank
    buttons."""
    from raycrafter.gui.style import style_sheet
    from raycrafter.gui.view_3d import View3D

    holder = QWidget()  # by itself the view would not get narrower than its buttons
    holder.setStyleSheet(style_sheet())
    holder.resize(500, 300)
    view = View3D(holder)
    holder.show()
    buttons, counts = list(view.view_buttons.values()), []
    for width in (400, 95, 180, 400):
        view.setGeometry(0, 0, width, 200)
        application.processEvents()
        shown = [button for button in buttons if button.isVisible()]
        assert shown == buttons[: len(shown)]
        assert all(button.width() >= button.sizeHint().width() for button in shown)
        assert view.detach_button.isVisible()
        assert view.detach_button.geometry().right() < width
        counts.append(len(shown))
    assert counts[0] == counts[3] == 4 and counts[1] < counts[2] < 4
    holder.close()
