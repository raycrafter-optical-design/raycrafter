"""GUI tests: Optimise several gaps… (#593): the form, a search, Stop, Apply and a changed bench."""

import time

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from raycrafter.core.design_request import (
    COLLIMATE_SOURCE,
    EXPAND,
    FOCUS_TO_SPOT,
    RELAY,
)
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import ObjectPoint, OpticalState
from raycrafter.gui import gaps_window
from raycrafter.gui.gaps_window import (
    MENU_ENTRY,
    MUCH_LONGER_HINT,
    NO_LENS,
    STALE,
    STOPPED_EARLY,
    GapsWindow,
)
from raycrafter.gui.main_window import MainWindow

SEARCH_TIMEOUT_S = 180.0


def expander(gap_mm: float = 180.0) -> OpticalModel:
    """Ideal lenses of f = 50 and 150 mm: a 3x expander with 200 mm between them."""
    model = OpticalModel(empty=True)
    for focal_length_mm, z in ((50.0, 100.0), (150.0, 100.0 + gap_mm)):
        model.insert_element(model.make_paraxial_lens(focal_length_mm, z))
    return model


def three_lens_relay() -> OpticalModel:
    """Ideal lenses with four gaps to set: long enough a search to stop."""
    model = OpticalModel(empty=True)
    model.state = OpticalState(
        elements=[
            make_paraxial_lens(focal_mm, z)
            for focal_mm, z in ((50.0, 50.0), (100.0, 160.0), (200.0, 230.0))
        ],
        fields=[ObjectPoint(height_y_mm=y, numerical_aperture=0.05) for y in (0.0, 2.0, 4.0)],
        source_z=0.0,
        image_z=390.0,
        source_gap_locked=False,
    )
    return model


def opened(application, model: OpticalModel) -> tuple[MainWindow, GapsWindow]:
    window = MainWindow(model, focus_on_start=False)
    window.show()
    settle(window)
    window.optimise_gaps_action.trigger()
    application.processEvents()
    assert window.gaps_window is not None and window.gaps_window.isVisible()
    return window, window.gaps_window


def settle(window: MainWindow) -> None:
    """Let the redraw that is due, and the slow plots after it, run."""
    QTest.qWait(50)
    wait_until(lambda: not window.update_timer.isActive() and not window.slow_timer.isActive())


def wait_until(condition) -> None:
    deadline = time.monotonic() + SEARCH_TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "it took too long"
        QApplication.processEvents()
        time.sleep(0.01)


def search(dialog: GapsWindow) -> None:
    dialog.optimise_button.click()
    assert dialog.is_running
    wait_until(lambda: not dialog.is_running)


def worker_of(dialog: GapsWindow):
    """The worker process of the search under way, once it has started."""
    worker = dialog.jobs._jobs[dialog.job_id].worker
    wait_until(lambda: worker._process is not None)
    return worker._process


def test_the_form_opens_on_what_the_bench_is_for(application):
    window, dialog = opened(application, expander())
    assert dialog.task == EXPAND
    # It is 20 mm from adjusted, so the magnification it has now is nobody's wish.
    assert dialog.magnification_box.text() == "any" and dialog.now["magnification"] > 0.0
    assert dialog.longest_box.text() == "no limit" and dialog.request().longest_mm is None
    assert dialog.smallest_box.value() == 0.5
    source, between, image = dialog.rows
    assert between.tick.isChecked() and between.now.text() == "180.000 mm"
    assert not source.tick.isEnabled() and "locked" in source.choice.problem
    assert not image.tick.isEnabled() and "autofocus" in image.choice.problem
    assert dialog.optimise_button.isEnabled()
    assert not dialog.apply_button.isEnabled() and not dialog.stop_button.isEnabled()
    # A gap's menu has it too, below the one-gap optimiser's entries.
    texts = [action.text() for action in window.build_gap_menu(0).actions()]
    assert texts.index(MENU_ENTRY) > texts.index("Focus on image plane…")
    assert MENU_ENTRY in [action.text() for action in window.build_gap_menu(1).actions()]
    window.close()


def test_a_task_without_a_magnification_hides_it_and_moves_nothing(application):
    window, dialog = opened(application, expander())

    def geometry() -> list:
        return [
            (widget, widget.geometry())
            for widget in dialog.findChildren(QWidget)
            if widget.isVisible() and dialog.table not in (widget, widget.parent())
            if not dialog.table.isAncestorOf(widget)
            if widget not in (dialog.magnification_box, dialog.magnification_label)
            if not dialog.magnification_box.isAncestorOf(widget)
        ]

    dialog.magnification_box.setValue(3.0)  # it is still there when this task is chosen again
    placed, size = geometry(), dialog.size()
    for task in (FOCUS_TO_SPOT, COLLIMATE_SOURCE):
        dialog.task_box.setCurrentIndex(dialog.task_box.findData(task))
        application.processEvents()
        assert not dialog.magnification_box.isVisible()
        assert dialog.request().magnification is None
        assert geometry() == placed and dialog.size() == size
    assert dialog.rows[2].choice.problem is not None  # collimating: the image gap is no use
    dialog.task_box.setCurrentIndex(dialog.task_box.findData(EXPAND))
    assert dialog.magnification_box.isVisible() and dialog.magnification_box.value() == 3.0
    relay = dialog.task_box.model().item(dialog.task_box.findData(RELAY))
    assert not relay.isEnabled() and "Only object points" in relay.toolTip()
    window.close()


def test_a_search_changes_nothing_until_apply_which_is_one_undo_step(application):
    window, dialog = opened(application, expander())
    dialog.magnification_box.setValue(3.0)
    before = window.model.air_gaps()[0].width_mm
    search(dialog)
    assert window.model.air_gaps()[0].width_mm == before
    assert dialog.rows[1].now.text() == "180.000 mm"
    assert dialog.rows[1].found.text() == "200.000 mm"
    assert dialog.design_values["magnification"][1].text() == "3x"
    assert dialog.design_values["light"][1].text() == "100 %"
    assert "Every target is met" in dialog.message.text()
    assert not dialog.progress.isVisible()

    dialog.apply_button.click()
    settle(window)
    assert window.model.air_gaps()[0].width_mm == pytest.approx(200.0, abs=1e-3)
    assert "The gaps are set" in dialog.message.text()
    assert dialog.rows[1].now.text() == "200.000 mm" and not dialog.apply_button.isEnabled()
    dialog.activateWindow()
    QTest.keyClick(dialog, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    settle(window)
    assert window.model.air_gaps()[0].width_mm == pytest.approx(180.0)
    assert not window.model.history.can_undo
    # What the window says follows the bench.
    assert "The gaps are set" not in dialog.message.text()
    assert dialog.rows[1].now.text() == "180.000 mm"
    window.redo()
    assert window.model.air_gaps()[0].width_mm == pytest.approx(200.0, abs=1e-3)
    window.close()


def test_a_result_for_a_bench_that_has_changed_is_not_applied(application):
    window, dialog = opened(application, expander())
    search(dialog)
    assert dialog.apply_button.isEnabled()
    window.model.state.fields[0].diameter_mm += 1.0
    dialog.apply()  # pressed before the change has settled
    assert window.model.air_gaps()[0].width_mm == pytest.approx(180.0)
    assert "changed since" in dialog.message.text()
    window.request_update()
    settle(window)
    assert not dialog.apply_button.isEnabled()
    assert STALE in dialog.message.text()
    assert dialog.optimise_button.isEnabled()
    assert dialog.optimise_button.text() == "Optimise again"
    search(dialog)
    assert dialog.apply_button.isEnabled() and STALE not in dialog.message.text()
    window.model.state.elements[0].label = "Lens 1"  # a name changes no light
    window.request_update()
    settle(window)
    assert dialog.apply_button.isEnabled()
    window.close()


def test_a_bench_that_changes_during_a_search_makes_its_result_stale(application):
    window, dialog = opened(application, expander())
    dialog.optimise_button.click()
    window.model.state.elements[1].z += 5.0
    window.request_update()
    wait_until(lambda: not dialog.is_running)
    assert STALE in dialog.message.text() and not dialog.apply_button.isEnabled()
    window.undo()
    settle(window)
    assert dialog.apply_button.isEnabled()  # the bench is again the one it was found for
    window.close()


def test_a_target_that_is_missed_is_said_and_marked(application):
    window, dialog = opened(application, expander())
    dialog.magnification_box.setValue(4.0)
    search(dialog)
    assert "Target not met: magnification" in dialog.message.text()
    assert "Every target is met" not in dialog.message.text()
    assert dialog.design_values["magnification"][1].styleSheet() != ""
    assert dialog.design_values["total length"][1].styleSheet() == ""
    dialog.magnification_box.setValue(3.0)  # another request: the result does not answer it
    assert dialog.rows[1].found.text() == gaps_window.NOTHING
    assert not dialog.apply_button.isEnabled()
    window.close()


def test_focusing_turns_lock_focus_off_and_names_gaps_as_the_bench_does(application):
    model = three_lens_relay()
    model.state.elements[0].label = "Objective"
    window, dialog = opened(application, model)
    assert dialog.task == RELAY and all(row.tick.isChecked() for row in dialog.rows)
    window.lock_focus_button.setChecked(True)
    settle(window)
    for row in dialog.rows:
        row.tick.setChecked(row.choice.index in (1, 2))
    dialog.magnification_box.setValue(0.0)
    assert dialog.magnification_box.text() == "any" and dialog.request().magnification is None
    dialog.magnification_box.setValue(3.0)
    search(dialog)
    assert "Lock focus" in dialog.message.text()
    found = [row.found.text() for row in dialog.rows]
    assert found[:2] == [gaps_window.NOTHING] * 2
    dialog.apply_button.click()
    settle(window)
    assert not window.lock_focus_button.isChecked()
    assert [f"{gap.width_mm:.3f} mm" for gap in window.model.air_gaps()[1:]] == found[2:]
    window.close()


def test_stop_ends_the_search_with_the_best_so_far(application):
    window, dialog = opened(application, three_lens_relay())
    dialog.magnification_box.setValue(2.0)
    dialog.longest_box.setValue(120.0)  # it cannot be met, so every starting point is searched
    dialog.optimise_button.click()
    process = worker_of(dialog)
    assert not dialog.form.isEnabled() and not dialog.rows[0].tick.isEnabled()
    assert dialog.progress.isVisible()
    wait_until(lambda: dialog.progress.value() > 350)
    dialog.stop_button.click()
    assert not dialog.stop_button.isEnabled()
    wait_until(lambda: not dialog.is_running)
    assert "It was stopped before it was done" in dialog.message.text()
    assert dialog.apply_button.isEnabled()
    assert ready_process(dialog) is process  # it stands by for the next search
    # At the very start there is nothing to give.
    dialog.optimise_button.click()
    process = worker_of(dialog)
    dialog.stop_button.click()
    assert not dialog.is_running and STOPPED_EARLY in dialog.message.text()
    assert process.poll() is not None
    window.close()


@pytest.mark.parametrize("what", ["dialog", "main window"])
def test_closing_during_a_search_ends_its_process(application, what):
    window, dialog = opened(application, three_lens_relay())
    dialog.optimise_button.click()
    process = worker_of(dialog)
    assert process.poll() is None
    if what == "dialog":
        dialog.close()
        assert not dialog.isVisible()
    else:
        window.close()
    assert process.poll() is not None and not dialog.is_running
    assert not dialog.poll_timer.isActive()
    if what == "dialog":  # it can be used again
        window.show_gaps_window()
        assert dialog.optimise_button.isEnabled()
        window.close()


def test_a_bench_with_no_gap_that_can_move_says_so(application):
    model = expander()
    model.set_gap_locked(0, True)
    window, dialog = opened(application, model)
    assert not dialog.optimise_button.isEnabled()
    assert "No gap can be moved" in dialog.message.text()
    window.model.set_gap_locked(0, False)  # and once one can, the form follows
    window.request_update()
    settle(window)
    assert dialog.rows[1].tick.isEnabled()
    dialog.rows[1].tick.setChecked(True)
    assert dialog.optimise_button.isEnabled()
    dialog.rows[1].tick.setChecked(False)
    assert not dialog.optimise_button.isEnabled()
    assert "which gaps may change" in dialog.message.text()

    window.model.state.elements.clear()
    window.side_view.rebuild_element_graphics()
    window.request_update()
    settle(window)
    assert dialog.rows == [] and NO_LENS in dialog.message.text()
    window.close()


def test_nothing_is_worked_out_while_the_window_is_closed_or_a_part_is_dragged(
    application, monkeypatch
):
    window, dialog = opened(application, expander())
    measured = []
    real = gaps_window.design_now
    monkeypatch.setattr(
        gaps_window, "design_now", lambda *args: measured.append(args) or real(*args)
    )
    monkeypatch.setattr(window, "is_dragging", lambda: True)
    window.model.state.elements[1].z += 1.0
    window.request_update()
    settle(window)
    assert measured == []
    monkeypatch.setattr(window, "is_dragging", lambda: False)
    window.request_update()
    settle(window)
    assert len(measured) == 1 and dialog.rows[1].now.text() == "181.000 mm"
    dialog.close()
    window.model.state.elements[1].z += 1.0
    window.request_update()
    settle(window)
    assert len(measured) == 1
    window.close()


def test_the_window_keeps_what_was_typed_for_a_bench_and_starts_anew_for_another(application):
    window, dialog = opened(application, expander())
    dialog.longest_box.setValue(250.0)
    dialog.magnification_box.setValue(3.0)
    dialog.close()
    window.show_gaps_window()
    assert dialog.longest_box.value() == 250.0 and dialog.magnification_box.value() == 3.0
    dialog.close()
    window.model.state.elements[1].z += 5.0
    window.show_gaps_window()
    assert dialog.longest_box.value() == 0.0 and dialog.magnification_box.value() != 3.0
    window.close()


def test_a_much_longer_design_suggests_a_longest_length(application):
    window, dialog = opened(application, expander(gap_mm=90.0))
    search(dialog)
    assert dialog.design_values["total length"][0].text() == "90.00 mm"
    assert dialog.design_values["total length"][1].text() == "200.00 mm"
    assert MUCH_LONGER_HINT in dialog.message.text()
    dialog.longest_box.setValue(250.0)  # it has one now
    search(dialog)
    assert dialog.design_values["total length"][1].text() == "200.00 mm"
    assert MUCH_LONGER_HINT not in dialog.message.text()
    window.close()

    window, dialog = opened(application, expander(gap_mm=110.0))  # 1.8 times as long
    search(dialog)
    assert dialog.design_values["total length"][1].text() == "200.00 mm"
    assert MUCH_LONGER_HINT not in dialog.message.text()
    window.close()


def test_the_source_gap_can_be_one_of_them(application):
    window, dialog = opened(application, three_lens_relay())
    assert dialog.request().gap_indices == (SOURCE_GAP_INDEX, 0, 1, 2)
    window.close()


def ready_process(dialog: GapsWindow):
    """The worker process that stands by for the next search, or None."""
    ready = dialog.jobs._ready
    return None if ready is None else ready._process


@pytest.mark.parametrize("what", ["dialog", "main window"])
def test_a_process_stands_by_while_the_window_is_open(application, what):
    """Loading the optics takes some 10 s, so it begins when the window opens, and happens once."""
    window, dialog = opened(application, expander())
    process = ready_process(dialog)
    assert process is not None and process.poll() is None
    for _search in range(2):
        search(dialog)
        assert dialog.result is not None and ready_process(dialog) is process
    dialog.optimise_button.click()  # one stopped at once ends its process, and another stands by
    assert worker_of(dialog) is process
    dialog.stop_button.click()
    second = ready_process(dialog)
    assert process.poll() is not None and second is not process and second.poll() is None
    (dialog if what == "dialog" else window).close()
    assert second.poll() is not None and ready_process(dialog) is None
    window.close()


def test_the_keyboard_goes_through_the_window_in_order_and_applies_nothing_by_accident(application):
    window, dialog = opened(application, expander())
    dialog.activateWindow()
    dialog.task_box.setFocus()
    reached = []
    for _step in range(9):
        reached.append(application.focusWidget())
        QTest.keyClick(application.focusWidget(), Qt.Key.Key_Tab)
    expected = [dialog.task_box, dialog.magnification_box, dialog.longest_box, dialog.smallest_box]
    expected += [dialog.table, dialog.rows[1].tick, dialog.message_area]
    expected += [dialog.optimise_button, dialog.close_button]
    assert reached == expected

    dialog.optimise_button.setFocus()
    QTest.keyClick(dialog.optimise_button, Qt.Key.Key_Space)
    assert dialog.is_running and application.focusWidget() is dialog.stop_button
    wait_until(lambda: not dialog.is_running)
    # Not on Close, which Stop would hand it to as it is greyed out: the result would be lost.
    assert application.focusWidget() is dialog.optimise_button
    dialog.magnification_box.setFocus()
    QTest.keyClick(dialog.magnification_box, Qt.Key.Key_Return)
    assert dialog.result is not None and dialog.apply_button.isEnabled()
    assert window.model.air_gaps()[0].width_mm == 180.0
    QTest.keyClick(dialog.magnification_box, Qt.Key.Key_Escape)
    assert not dialog.isVisible()
    window.close()


def test_a_number_still_being_typed_counts(application):
    """On a Mac a click on a button does not take the keyboard from the box."""
    window, dialog = opened(application, expander())
    dialog.magnification_box.selectAll()
    QTest.keyClicks(dialog.magnification_box, "3")
    assert dialog.magnification_box.value() != 3.0
    dialog.optimise()
    assert dialog.asked.magnification == 3.0
    wait_until(lambda: not dialog.is_running)
    dialog.magnification_box.selectAll()
    QTest.keyClicks(dialog.magnification_box, "2")
    dialog.apply()  # the result is for 3x, and 2x is asked now
    assert window.model.air_gaps()[0].width_mm == 180.0 and dialog.result is None
    window.close()


def test_the_redo_keys_of_the_edit_menu_work_in_it(application):
    window, dialog = opened(application, expander())
    window.model.set_gap(0, 190.0)
    window.request_update()
    settle(window)
    for keys in window.redo_action.shortcuts():
        window.undo()
        settle(window)
        assert window.model.air_gaps()[0].width_mm == pytest.approx(180.0)
        dialog.activateWindow()
        QTest.keySequence(dialog, keys)
        settle(window)
        assert window.model.air_gaps()[0].width_mm == pytest.approx(190.0), keys.toString()
    window.close()


@pytest.mark.parametrize("during_the_search", [False, True])
def test_another_file_starts_the_form_anew(application, during_the_search):
    """What was typed for one bench was asked of the next, and searched for."""
    window, dialog = opened(application, expander())
    dialog.magnification_box.setValue(3.0)
    dialog.longest_box.setValue(250.0)
    if during_the_search:
        dialog.optimise_button.click()
    else:
        search(dialog)
        assert dialog.result is not None
    window.model.state = three_lens_relay().state
    window.side_view.rebuild_element_graphics()
    window.request_update()
    settle(window)
    wait_until(lambda: not dialog.is_running)
    assert dialog.task == RELAY and len(dialog.rows) == 4 and dialog.result is None
    assert dialog.longest_box.value() == 0.0
    assert dialog.magnification_box.text() == "any"  # this relay is out of focus
    window.close()


@pytest.mark.parametrize("stretch_percent", [100, 115])
def test_long_names_and_wide_fonts_cut_nothing_off(application, stretch_percent):
    """Linux and macOS draw the text wider than Windows. With a scroll bar beside it, the table was
    wider than its room, and the values found were cut off at the right."""
    usual = application.font()
    wide = application.font()
    wide.setStretch(stretch_percent)
    application.setFont(wide)
    try:
        model = expander()
        for element in model.state.elements:
            element.label = "A lens with a very long name that somebody gave it"
        model.state.elements += [
            make_paraxial_lens(1000.0 + number, 300.0 + 20.0 * number) for number in range(6)
        ]
        window, dialog = opened(application, model)
        assert dialog.table.verticalScrollBar().isVisible()
        content = dialog.table.widget()
        assert content.width() <= dialog.table.viewport().width()
        labels = [label for row in dialog.rows for label in (row.now, row.found)]
        labels += [label for pair in dialog.design_values.values() for label in pair]
        for label in labels:
            assert label.width() >= label.sizeHint().width()
        for row in dialog.rows:
            assert row.tick.width() >= row.tick.sizeHint().width()
        for button in (dialog.optimise_button, dialog.stop_button, dialog.apply_button):
            assert button.width() >= button.sizeHint().width()
        window.close()
    finally:
        application.setFont(usual)


def test_it_acts_on_the_design_that_is_on_the_bench(application):
    """Of two named designs, a result is for the one it was found for, and is there again with it."""
    window, dialog = opened(application, expander())
    window.model.add_named_design("near", "")
    window.model.set_gap(0, 170.0)
    window.model.add_named_design("nearer", "")
    window.request_update()
    settle(window)
    search(dialog)
    assert dialog.rows[1].now.text() == "170.000 mm" and dialog.apply_button.isEnabled()
    assert dialog.now_heading.text() == "Now"
    window.design_bar.choose("near")
    settle(window)
    assert STALE in dialog.message.text() and not dialog.apply_button.isEnabled()
    assert dialog.now_heading.text() == "Before"  # 170 mm is not what this bench has
    assert dialog.now_heading.width() >= dialog.now_heading.sizeHint().width()
    window.design_bar.choose("nearer")
    settle(window)
    assert dialog.apply_button.isEnabled()
    dialog.apply_button.click()
    settle(window)
    window.design_bar.choose("near")
    settle(window)
    assert window.model.air_gaps()[0].width_mm == pytest.approx(180.0)
    assert dialog.rows[1].now.text() == "180.000 mm"
    window.close()


@pytest.mark.parametrize("task", [EXPAND, RELAY])
def test_the_magnification_follows_the_bench_until_one_is_typed(application, task):
    """The present one where the bench is adjusted, "any" where it is not: also beside a result,
    and back again; what the user typed stays, be it the number that was there."""
    if task == EXPAND:
        model, adjusted_mm, times = expander(), 200.0, 3.0
    else:
        model, adjusted_mm, times = OpticalModel(empty=True), 150.0, 2.0
        model.state = OpticalState(
            elements=[make_paraxial_lens(50.0, 50.0), make_paraxial_lens(100.0, 180.0)],
            fields=[ObjectPoint(numerical_aperture=0.05)],
            source_z=0.0,
            image_z=280.0,
        )
    window, dialog = opened(application, model)
    box = dialog.magnification_box
    first_mm = window.model.air_gaps()[0].width_mm

    def set_gap(length_mm: float) -> None:
        window.model.set_gap(0, length_mm)
        if task == RELAY:  # the image plane in the back focus of the second lens
            window.model.state.image_z = window.model.state.elements[1].z + (
                100.0 if length_mm == adjusted_mm else 60.0
            )
        window.request_update()
        settle(window)

    set_gap(first_mm - 10.0)
    assert dialog.task == task and box.text() == "any"
    set_gap(adjusted_mm)
    assert box.value() == pytest.approx(times, abs=1e-3)
    set_gap(first_mm - 10.0)
    assert box.text() == "any" and dialog.request().magnification is None
    search(dialog)
    assert dialog.result is not None and box.text() == "any"
    set_gap(adjusted_mm)  # the result stays, for the bench it was found for
    assert dialog.result is not None and box.value() == pytest.approx(times, abs=1e-3)

    box.selectAll()
    QTest.keyClicks(box, f"{times:.3f}")  # the number that is there already
    set_gap(first_mm - 10.0)
    assert box.value() == times
    window.close()
