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
    assert dialog.magnification_box.value() == pytest.approx(
        window.model.optimise_gaps(dialog.request(), stop=lambda: True).before.magnification,
        abs=1e-3,
    )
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

    placed, size = geometry(), dialog.size()
    for task in (FOCUS_TO_SPOT, COLLIMATE_SOURCE):
        dialog.task_box.setCurrentIndex(dialog.task_box.findData(task))
        application.processEvents()
        assert not dialog.magnification_box.isVisible()
        assert dialog.request().magnification is None
        assert geometry() == placed and dialog.size() == size
    assert dialog.rows[2].choice.problem is not None  # collimating: the image gap is no use
    dialog.task_box.setCurrentIndex(dialog.task_box.findData(EXPAND))
    assert dialog.magnification_box.isVisible() and dialog.magnification_box.value() > 0.0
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
    process.wait(10.0)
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
