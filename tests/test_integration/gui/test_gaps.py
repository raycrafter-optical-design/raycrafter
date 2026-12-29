"""GUI tests: typing, locking and collimating the gaps, and the source plane."""

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from raycrafter.core.focal_links import GapNote
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.instruments import remote_focusing
from raycrafter.core.model import OpticalModel
from raycrafter.gui.gap_dimensions import (
    LABEL_SPACE_PX,
    fit_in_lowest_row,
    place_above,
    place_labels,
)
from raycrafter.gui.gap_optimiser import Choice
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model
from tests.return_pass_benches import double_pass_bench

from .helpers import click_gap_label, scene_point_on_axis
from .test_bench_zoom import zoom_in


def test_clicking_a_gap_and_typing_sets_it(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.add_lens("ACT508-200-A")
    window.side_view.rebuild_element_graphics()
    window.request_update()
    application.processEvents()
    side_view = window.side_view
    image_gap_before = window.model.air_gaps()[1].width_mm

    click_gap_label(window, 0)
    editor = side_view.gap_editor
    assert editor is not None and editor.value() == pytest.approx(10.0)
    editor.selectAll()
    QTest.keyClicks(editor, "42.5")  # includes no key that deletes or flips a lens
    QTest.keyClick(editor, Qt.Key.Key_Return)
    application.processEvents()
    assert side_view.gap_editor is None
    assert window.model.air_gaps()[0].width_mm == pytest.approx(42.5)
    assert window.model.air_gaps()[1].width_mm == pytest.approx(image_gap_before)
    assert side_view.gap_dimensions.labels[0].toPlainText() == "42.50 mm"

    window.undo()
    application.processEvents()
    assert window.model.air_gaps()[0].width_mm == pytest.approx(10.0)
    window.close()


def test_escape_abandons_a_typed_gap_and_backspace_edits_the_text(application):
    window = MainWindow(act508_model())
    window.show()
    window.activateWindow()
    application.processEvents()
    before = window.model.air_gaps()[0].width_mm

    click_gap_label(window, 0)
    editor = window.side_view.gap_editor
    window.side_view.hovered_index = 0  # Backspace would delete this lens if it reached it
    QTest.keyClick(editor, Qt.Key.Key_Backspace)
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    application.processEvents()
    assert window.side_view.gap_editor is None
    assert len(window.model.state.elements) == 1
    assert window.model.air_gaps()[0].width_mm == before
    window.close()


def test_accepting_an_untouched_gap_moves_nothing(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    before = window.model.state.image_z  # from autofocus, so it has many decimals

    click_gap_label(window, 0)
    window.side_view.gap_editor.accept_value()
    assert window.model.state.image_z == before
    window.close()


def test_fixed_and_impossible_gaps_say_why(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()

    window.side_view.set_gap(0, 0.0)  # the image plane cannot touch the lens
    assert "at least" in window.statusBar().currentMessage()

    window.lock_focus_button.setChecked(True)
    application.processEvents()
    click_gap_label(window, 0)
    assert window.side_view.gap_editor is None
    assert "Lock focus" in window.statusBar().currentMessage()
    window.close()


def test_real_mouse_clicks_open_a_gap_and_clicking_away_accepts_it(application):
    window = MainWindow(act508_model())
    window.show()
    window.activateWindow()
    application.processEvents()
    side_view = window.side_view
    label_centre = side_view.gap_dimensions.label_scene_centre(0)
    on_label = side_view.mapFromScene(label_centre)

    QTest.mouseClick(side_view.viewport(), Qt.MouseButton.LeftButton, pos=on_label)
    application.processEvents()
    editor = side_view.gap_editor
    assert editor is not None and editor.hasFocus()
    editor.selectAll()
    QTest.keyClicks(editor, "150")

    elsewhere = side_view.mapFromScene(scene_point_on_axis(side_view, 30.0))
    QTest.mouseClick(side_view.viewport(), Qt.MouseButton.LeftButton, pos=elsewhere)
    application.processEvents()
    assert side_view.gap_editor is None
    assert window.model.air_gaps()[0].width_mm == pytest.approx(150.0)
    window.close()


def test_a_gap_is_locked_from_its_menu_and_then_refuses_typing(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()

    menu = window.build_gap_menu(0)  # the gap to the image plane
    assert [action.text() for action in menu.actions()] == [
        "Lock gap",
        "Medium",
        "",  # a separator
        "Optimise several gaps…",
    ]
    menu.actions()[0].trigger()
    application.processEvents()
    assert window.model.air_gaps()[0].locked
    assert window.side_view.gap_dimensions.labels[0].shown_as[1] == "locked"

    click_gap_label(window, 0)
    assert window.side_view.gap_editor is None
    assert "locked" in window.statusBar().currentMessage()

    # The image plane now follows the lens, so "Lock focus" and dragging it are off.
    assert not window.lock_focus_button.isEnabled()
    assert not window.side_view.image_line.movable
    window.run_autofocus()
    assert "locked" in window.statusBar().currentMessage()

    window.build_gap_menu(0).actions()[0].trigger()  # now "Unlock gap"
    application.processEvents()
    assert not window.model.air_gaps()[0].locked
    assert window.lock_focus_button.isEnabled() and window.side_view.image_line.movable
    window.close()


def test_the_image_gap_cannot_be_locked_while_lock_focus_is_on(application):
    window = MainWindow(act508_model())
    window.show()
    window.lock_focus_button.setChecked(True)
    application.processEvents()
    assert not window.build_gap_menu(0).actions()[0].isEnabled()

    # A design opened with the image gap locked turns "Lock focus" off.
    window.model.set_gap_locked(0, True)
    window.show_replaced_design()
    application.processEvents()
    assert not window.lock_focus_button.isChecked()
    assert not window.side_view.image_line.movable
    window.close()


def test_the_source_plane_is_unlocked_from_its_caption_then_dragged_and_typed(application):
    from raycrafter.core.gaps import SOURCE_GAP_INDEX

    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view
    lens_z = window.model.state.elements[0].z
    assert side_view.source_line.value() == lens_z and not side_view.source_line.movable
    # Locked at 0 mm, its dimension is left out.
    assert all(not gap.from_source for gap in side_view.gap_dimensions.gaps)

    menu = window.build_gap_menu(SOURCE_GAP_INDEX)
    texts = [action.text() for action in menu.actions() if not action.isSeparator()]
    assert texts == [
        "Unlock gap",
        "Medium",
        "Collimate output…",
        "Focus on image plane…",
        "Optimise several gaps…",
    ]
    # The last one opens a window of all the gaps, where this one is grey with its reason.
    optimise_actions = [action for action in menu.actions()[2:-1] if not action.isSeparator()]
    assert not any(action.isEnabled() for action in optimise_actions)  # locked: unlock first
    menu.actions()[0].trigger()
    application.processEvents()
    assert side_view.source_line.movable
    assert side_view.gap_dimensions.gaps[0].from_source

    side_view.source_line.setValue(lens_z - 30.0)  # as a drag does
    application.processEvents()
    assert window.model.source_gap().width_mm == pytest.approx(30.0)

    click_gap_label(window, SOURCE_GAP_INDEX)
    editor = side_view.gap_editor
    editor.selectAll()
    QTest.keyClicks(editor, "45")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    application.processEvents()
    assert window.model.source_gap().width_mm == pytest.approx(45.0)
    window.close()


def test_collimating_from_the_gap_menu(application, monkeypatch):
    """Issue #38: the gap menu finds the gap that collimates the output, and locks it."""
    window = MainWindow(act508_model())
    model = window.model
    model.delete_element(0)
    for focal_length_mm, front_z in ((100.0, 100.0), (50.0, 180.0)):
        model.insert_element(model.make_paraxial_lens(focal_length_mm, front_z))
    model.state.image_z = 400.0
    window.show_new_design()

    texts = [action.text() for action in window.build_gap_menu(0).actions()]
    assert "Collimate output…" in texts and "Focus on image plane…" in texts
    image_gap_texts = [action.text() for action in window.build_gap_menu(1).actions()]
    assert "Collimate output…" not in image_gap_texts  # autofocus does the image gap

    window.lock_focus_button.setChecked(True)
    focus_action = next(
        action
        for action in window.build_gap_menu(0).actions()
        if action.text() == "Focus on image plane…"
    )
    assert not focus_action.isEnabled() and "Lock focus" in focus_action.toolTip()
    window.lock_focus_button.setChecked(False)

    shown = []
    monkeypatch.setattr(
        window.gap_optimiser,
        "ask_to_apply",
        lambda result: (
            shown.append(window.gap_optimiser.describe(result)) or Choice(flip=False, lock=True)
        ),
    )
    window.gap_optimiser.optimise(0, "collimate")
    assert model.air_gaps()[0].width_mm == pytest.approx(150.0, abs=1e-3)
    assert model.air_gaps()[0].locked
    assert "80.000 mm  →  150.000 mm" in shown[0]
    window.close()


def test_collimating_after_an_element_from_the_gap_menu(application, monkeypatch):
    """Issue #66: with lenses behind it, the element behind the gap can be collimated alone."""
    window = MainWindow(act508_model())
    model = window.model
    model.delete_element(0)
    for focal_length_mm, front_z in ((100.0, 100.0), (50.0, 180.0), (80.0, 400.0)):
        model.insert_element(model.make_paraxial_lens(focal_length_mm, front_z))
    model.state.image_z = 500.0
    window.show_new_design()

    def entry(element_index: int, text: str):
        actions = window.build_gap_menu(element_index).actions()
        return next(action for action in actions if action.text() == text)

    entry(0, "Collimate system output…")  # both choices are offered
    last_texts = [action.text() for action in window.build_gap_menu(1).actions()]
    assert "Collimate output…" in last_texts  # the element behind is the last: one entry
    assert "Collimate system output…" not in last_texts

    shown = []
    monkeypatch.setattr(
        window.gap_optimiser,
        "ask_to_apply",
        lambda result: (
            shown.append(window.gap_optimiser.describe(result)) or Choice(flip=False, lock=False)
        ),
    )
    entry(0, "Collimate after Paraxial f=+50 mm…").trigger()
    assert model.air_gaps()[0].width_mm == pytest.approx(150.0, abs=1e-3)
    assert "RMS angle of the rays leaving Paraxial f=+50 mm" in shown[0]
    window.close()


def test_the_gap_dialog_suggests_flipping_a_lens(application, monkeypatch):
    """Issue #56: AC254-050-A the wrong way round is reported, and flipped only on request."""
    window = MainWindow(act508_model())
    model = window.model
    model.delete_element(0)
    for part_number, front_z in (("AC254-100-A", 100.0), ("AC254-050-A", 220.0)):
        model.insert_element(model.make_lens(part_number, front_z))
    model.state.selected_field.diameter_mm = 20.0
    model.state.image_z = 500.0
    window.show_new_design()

    shown = []
    monkeypatch.setattr(
        window.gap_optimiser,
        "ask_to_apply",
        lambda result: (
            shown.append(window.gap_optimiser.describe(result)) or Choice(flip=True, lock=False)
        ),
    )
    window.gap_optimiser.optimise(0, "collimate")
    assert "AC254-050-A turned round does clearly better" in shown[0]
    assert model.state.elements[1].flipped
    assert model.air_gaps()[0].width_mm == pytest.approx(140.374, abs=0.01)
    assert not model.air_gaps()[0].locked
    window.close()


def two_paraxial_lenses(window: MainWindow) -> None:
    """f = 50 mm at z = 100, then f = 200 mm at z = 350: an afocal pair, as in a 4f system."""
    window.model.new_design()
    for focal_length_mm, front_z in ((50.0, 100.0), (200.0, 350.0)):
        window.model.insert_element(window.model.make_paraxial_lens(focal_length_mm, front_z))


def test_lock_focus_moves_only_the_image_plane_of_a_beam_expander(application):
    window = MainWindow(act508_model())
    window.show()
    two_paraxial_lenses(window)  # 250 mm apart: collimated light leaves them
    window.model.set_source_gap_locked(False)
    window.model.set_source_z(80.0)
    window.show_replaced_design()
    application.processEvents()

    window.lock_focus_button.setChecked(True)
    application.processEvents()
    assert window.model.state.image_z == pytest.approx(351.0)
    assert window.model.state.source_z == 80.0
    assert "EFL" not in window.status_label.text()

    window.lock_focus_button.setChecked(False)
    window.run_autofocus()
    assert window.model.state.source_z == pytest.approx(100.0)
    assert "just behind the last element" in window.statusBar().currentMessage()
    window.close()


def test_autofocus_on_a_4f_system_says_where_the_image_plane_went(application):
    window = MainWindow(act508_model())
    window.show()
    two_paraxial_lenses(window)
    window.model.set_source_gap_locked(False)
    window.model.set_source_z(50.0)  # the front focal plane of the first lens
    window.model.add_field().angle_deg = 2.0  # a second angle: the beams cross somewhere
    window.show_replaced_design()
    application.processEvents()

    window.run_autofocus()
    application.processEvents()
    assert window.model.state.image_z == pytest.approx(350.0 + 200.0)
    assert "image of the source plane" in window.statusBar().currentMessage()
    window.close()


def _settle(application, times: int = 5) -> None:
    """Run the queued redraws and the gap box opened just after them."""
    for _ in range(times):
        application.processEvents()


def _shown_window(application, model) -> MainWindow:
    window = MainWindow(model)
    window.show()
    window.side_view.rebuild_element_graphics()
    window.request_update()
    _settle(application)
    return window


def test_labels_are_placed_inside_the_view_and_beside_each_other_when_rows_run_out():
    view_left_px, view_right_px = 0.0, 500.0
    # One gap far off the left edge, one whose middle is just inside it, one off the right.
    places = place_labels([-100.0, 3.0, 640.0], [60.0, 60.0, 60.0], view_left_px, view_right_px)
    for centre_px, _row in places:
        assert view_left_px <= centre_px - 30.0 and centre_px + 30.0 <= view_right_px

    # Five tiny gaps together: three rows, then each further label moved along beside one.
    places = place_labels([50.0 + gap for gap in range(5)], [40.0] * 5, 0.0, 500.0)
    spans = {}
    for centre_px, row in places:
        spans.setdefault(row, []).append((centre_px - 20.0, centre_px + 20.0))
    for row_spans in spans.values():
        for (_, right), (left, _) in zip(sorted(row_spans), sorted(row_spans)[1:]):
            assert left >= right  # no two labels in a row on top of each other


def test_a_gap_label_by_the_edge_of_the_view_stays_inside_it(application):
    # #303: a 1 mm gap from the source plane at z = 0 and a 0.5 mm gap behind the first lens.
    model = act508_model()
    model.add_lens("ACT508-200-A")
    model.set_source_gap_locked(False)
    model.set_source_z(0.0)
    model.move_element(0, 1.0)
    model.set_gap(0, 0.5)
    window = MainWindow(model)
    window.resize(1200, 800)
    window.show()
    window.side_view.rebuild_element_graphics()
    window.request_update()
    _settle(application)

    side_view = window.side_view
    view_box = side_view.getPlotItem().vb
    view_rect = view_box.sceneBoundingRect()
    dimensions = side_view.gap_dimensions
    assert dimensions.gaps[0].from_source
    assert dimensions.gaps[0].start_z - view_box.viewRange()[0][0] < 2.0  # at the left edge
    labels = [label for label in dimensions.labels[: len(dimensions.gaps)]]
    for label in labels:
        rect = label.sceneBoundingRect()
        assert view_rect.left() <= rect.left() and rect.right() <= view_rect.right()
    first, second = (label.sceneBoundingRect() for label in labels[:2])
    assert not first.intersects(second)
    # The moved label can still be clicked to type its gap.
    click_gap_label(window, SOURCE_GAP_INDEX)
    assert side_view.gap_editor is not None
    assert side_view.gap_editor.element_index == SOURCE_GAP_INDEX
    side_view.close_gap_editor()
    window.close()


def test_tab_and_shift_tab_step_through_the_gaps_along_the_axis(application):
    model = act508_model()
    model.add_lens("ACT508-200-A")
    model.set_source_gap_locked(False)
    model.set_source_z(80.0)
    window = MainWindow(model)
    window.show()
    window.activateWindow()
    window.side_view.rebuild_element_graphics()
    window.request_update()
    _settle(application)
    side_view = window.side_view
    order = [gap.element_index for gap in side_view.gap_dimensions.gaps]
    assert order == [SOURCE_GAP_INDEX, 0, 1]  # source gap, between the lenses, to the image

    click_gap_label(window, SOURCE_GAP_INDEX)
    editor = side_view.gap_editor
    editor.selectAll()
    QTest.keyClicks(editor, "15")
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    _settle(application)
    assert window.model.source_gap().width_mm == pytest.approx(15.0)  # Tab accepts the value
    assert side_view.gap_editor is not None and side_view.gap_editor.element_index == 0

    editor = side_view.gap_editor
    editor.selectAll()
    QTest.keyClicks(editor, "30")
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    _settle(application)
    assert window.model.air_gaps()[0].width_mm == pytest.approx(30.0)
    assert side_view.gap_editor is not None and side_view.gap_editor.element_index == 1

    QTest.keyClick(side_view.gap_editor, Qt.Key.Key_Backtab)  # Shift+Tab: back along the axis
    _settle(application)
    assert side_view.gap_editor is not None and side_view.gap_editor.element_index == 0
    QTest.keyClick(side_view.gap_editor, Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
    _settle(application)
    assert side_view.gap_editor.element_index == SOURCE_GAP_INDEX
    QTest.keyClick(side_view.gap_editor, Qt.Key.Key_Backtab)  # before the first: the box goes
    _settle(application)
    assert side_view.gap_editor is None
    assert window.model.air_gaps()[0].width_mm == pytest.approx(30.0)
    window.close()


def test_tab_skips_a_gap_that_cannot_be_typed(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.add_lens("ACT508-200-A")
    window.model.set_gap_locked(1, True)  # the gap to the image plane
    window.side_view.rebuild_element_graphics()
    window.request_update()
    _settle(application)

    click_gap_label(window, 0)
    QTest.keyClick(window.side_view.gap_editor, Qt.Key.Key_Tab)
    _settle(application)
    assert window.side_view.gap_editor is None  # gap 1 is locked and is the last
    window.close()


# ------------------------------------------------------- fewer labels: assemblies, double passes


def test_the_longest_of_the_fixed_gaps_that_overlap_is_the_one_shown():
    def fit(middles, lengths, taken=(), clear_right=500.0, was_hidden=None):
        hidden = was_hidden or [False] * len(middles)
        widths = [40.0] * len(middles)
        return fit_in_lowest_row(middles, widths, lengths, hidden, 0.0, 500.0, clear_right, taken)

    assert fit([100.0, 110.0, 120.0], [1.0, 7.0, 3.0]) == [None, 110.0, None]
    # The two ends of a run stand clear of each other once the middle one is out.
    assert fit([100.0, 130.0, 160.0], [7.0, 1.0, 3.0]) == [100.0, None, 160.0]
    assert fit([100.0, 110.0], [2.0, 2.0 + 1e-12]) == [100.0, None]  # equal: the first
    # A label that is always shown is never moved over, and the buttons are kept clear of.
    assert fit([100.0], [5.0], taken=[(110.0, 150.0)]) == [None]
    assert fit([480.0], [5.0], clear_right=400.0) == [380.0]
    # One left out before needs a little more room, so that it does not flicker.
    taken = [(0.0, 100.0 - 20.0 - LABEL_SPACE_PX - 1.0)]
    assert fit([100.0], [5.0], taken) == [100.0]
    assert fit([100.0], [5.0], taken, was_hidden=[True]) == [None]


def test_a_label_asked_for_goes_above_the_others_without_moving_them():
    rows = [[(80.0, 120.0)], [(80.0, 120.0)]]
    assert place_above(100.0, 40.0, 0.0, 500.0, [np.inf] * 3, rows) == (100.0, 2)
    assert place_above(100.0, 40.0, 0.0, 500.0, [np.inf] * 3, rows) == (100.0, 3)
    assert rows[0] == [(80.0, 120.0)]


def test_a_bench_without_assemblies_or_a_return_pass_places_its_labels_as_before(application):
    model = act508_model()
    for _ in range(4):
        model.add_lens("ACT508-200-A")
    for index in range(4):
        model.set_gap(index, 0.5)
    window = _shown_window(application, model)
    dimensions = window.side_view.gap_dimensions
    view_box = window.side_view.getPlotItem().vb
    mm_per_px = view_box.viewPixelSize()[0]
    (left_z, right_z), _ = view_box.viewRange()
    labels = dimensions.labels[: len(dimensions.gaps)]
    buttons_width_px, buttons_height_px = dimensions.buttons_px()
    expected = place_labels(
        [0.5 * (gap.start_z + gap.end_z) / mm_per_px for gap in dimensions.gaps],
        [label.boundingRect().width() for label in labels],
        left_z / mm_per_px,
        right_z / mm_per_px,
        [
            right_z / mm_per_px - buttons_width_px if 4 + row * 16 < buttons_height_px else np.inf
            for row in range(3)
        ],
    )
    assert not dimensions.may_hide and all(label.isVisible() for label in labels)
    assert [label.pos().x() / mm_per_px for label in labels] == pytest.approx(
        [centre for centre, _row in expected]
    )
    window.close()


def test_no_gap_is_dimensioned_on_the_way_back(application):
    window = _shown_window(application, double_pass_bench().model)
    shown = [gap.element_index for gap in window.side_view.gap_dimensions.gaps]
    # 0 iris, 1 and 2 lenses, 3 the mirror, 4 and 5 the lenses again, 6 a lens: the gaps behind
    # 3 and 4 repeat the way there; behind 5 and 6 are the lens behind and the image.
    assert [index for index in shown if index >= 0] == [0, 1, 2, 5, 6]
    window.close()


def _crowded_window(application):
    """The matched pair of *Remote focusing*, whose fixed gaps are too many for one row."""
    model = OpticalModel(empty=True)
    model.add_instrument(remote_focusing.KIND.name, dict(remote_focusing.KIND.presets[3].inputs))
    window = _shown_window(application, model)
    window.resize(1440, 860)
    _settle(application)
    return window


def _visible_labels(dimensions):
    return {
        gap.element_index: label
        for gap, label in zip(dimensions.gaps, dimensions.labels)
        if label.isVisible()
    }


def test_fixed_gaps_without_room_are_left_out_until_asked_for(application):
    window = _crowded_window(application)
    view = window.side_view
    dimensions = view.gap_dimensions
    visible = _visible_labels(dimensions)
    hidden = set(dimensions.crowded_out)
    assert hidden and hidden == {gap.element_index for gap in dimensions.gaps} - set(visible)
    rects = [label.sceneBoundingRect() for label in visible.values()]
    assert not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1 :])
    fixed = [visible[i] for i in visible if i in dimensions.may_hide]
    assert len({round(label.pos().y(), 6) for label in fixed}) == 1  # fixed ones: one row
    places = {index: label.pos() for index, label in visible.items()}

    index = min(i for i in hidden if i >= 0)
    gap = next(gap for gap in dimensions.gaps if gap.element_index == index)
    hit = dimensions.gap_at(dimensions.label_scene_centre(index))
    assert hit is None or hit.element_index != index  # not to be hit

    view.set_selected_element(index)
    assert index in _visible_labels(dimensions)
    assert all(_visible_labels(dimensions)[i].pos() == place for i, place in places.items())
    view.set_selected_element(None)
    assert index not in _visible_labels(dimensions)

    # The pointer between the two vertices, low on the bench.
    view_box = view.getPlotItem().vb
    bottom_y = view_box.viewRange()[1][0]
    low = bottom_y + 10 * view_box.viewPixelSize()[1]
    pointer = view_box.mapViewToScene(QPointF(0.5 * (gap.start_z + gap.end_z), low))
    view.on_hover(pointer)
    asked = dimensions.hovered_gap
    assert asked in hidden and asked in _visible_labels(dimensions)
    assert all(_visible_labels(dimensions)[i].pos() == place for i, place in places.items())
    view.on_hover(dimensions.label_scene_centre(asked))  # on to its label: it stays
    assert dimensions.hovered_gap == asked
    QApplication.sendEvent(view.viewport(), QEvent(QEvent.Type.Leave))
    assert set(_visible_labels(dimensions)) == set(visible)
    window.close()


def test_zooming_in_brings_a_fixed_gap_back(application):
    window = _crowded_window(application)
    view = window.side_view
    dimensions = view.gap_dimensions
    index = min(i for i in dimensions.crowded_out if i >= 0)
    gap = next(gap for gap in dimensions.gaps if gap.element_index == index)
    zoom_in(window, 0.5 * (gap.start_z + gap.end_z), notches=20)
    assert index in _visible_labels(dimensions)
    window.close()


def test_a_fixed_gap_with_a_warning_is_always_shown(application):
    window = _crowded_window(application)
    dimensions = window.side_view.gap_dimensions
    index = min(i for i in dimensions.crowded_out if i >= 0)
    notes = {index: GapNote("9.2 off F", True, "")}
    dimensions.update(dimensions.gaps, window.side_view.gap_label_style, notes)
    assert index in _visible_labels(dimensions)
    window.close()
