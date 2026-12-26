"""Edit > Find lenses (#593): the search window joined to the main one, with example searches in
place of the real ones, whose designs are benches of ideal lenses."""

import pytest
from PyQt6.QtCore import QEvent

from raycrafter.control import lens_search_jobs
from raycrafter.core import search_forms as forms
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import OpticalState
from raycrafter.gui import search_actions
from raycrafter.gui.main_window import MainWindow

from .search_examples import example_searches

FOUND = OpticalState(
    elements=[make_paraxial_lens(80.0, 40.0)], source_z=0.0, image_z=125.0, image_gap_locked=False
)


class FakeJobs:
    """In place of the worker processes: notes what is asked of it."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def keep_ready(self) -> None:
        self.asked.append("keep ready")

    def let_go(self) -> None:
        self.asked.append("let go")

    def close(self) -> None:
        self.asked.append("close")


@pytest.fixture
def opened(application, monkeypatch):
    """The main window with one lens on its bench, its search window, and the tube lens search."""
    searches = example_searches()
    for search in searches:
        search.design = lambda _key: FOUND
    monkeypatch.setattr(lens_search_jobs, "LensSearchJobs", FakeJobs)
    monkeypatch.setattr(lens_search_jobs, "joined_searches", lambda _jobs: searches)
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(50.0, 100.0))
    window = MainWindow(model, focus_on_start=False)
    window.show()
    window.find_lenses_action.trigger()
    application.processEvents()
    yield window, window.lens_searches.search_window, searches[0]
    window.close()
    window.deleteLater()
    application.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def search_and_open(window, search_window) -> None:
    search_window.choose(forms.TUBE_LENS)
    search_window.start()
    search_window.finish_now()
    search_window.compare_page.pane.open_button.click()
    window.finish_pending_redraw()  # which makes it a step, as Qt does next


def places(model) -> list[float]:
    return [element.z for element in model.state.elements]


def test_a_design_found_is_opened_as_one_undo_step(opened):
    window, search_window, _search = opened
    model = window.model
    model.state.elements[0].z = 111.0  # changed while the search ran, and not yet a step
    window.request_update()
    search_and_open(window, search_window)
    assert places(model) == [40.0] and model.state.image_z == 125.0
    assert model.has_unsaved_changes()
    assert model.undo()
    assert places(model) == [111.0]
    assert model.undo()
    assert places(model) == [100.0]
    assert model.redo() and model.redo()
    assert places(model) == [40.0]


def test_a_named_design_keeps_the_changes_made_to_it(opened):
    window, search_window, _search = opened
    model = window.model
    model.add_named_design("mine")
    model.state.elements[0].z = 120.0
    window.request_update()
    search_and_open(window, search_window)
    assert model.current_design() is None
    window.design_bar.choose("mine")
    assert places(model) == [120.0]


def test_lock_focus_does_not_move_the_image_of_the_design(opened):
    window, search_window, _search = opened
    window.lock_focus_button.setChecked(True)
    window.finish_pending_redraw()
    image_z = window.model.state.image_z
    search_and_open(window, search_window)
    assert window.model.state.image_z == 125.0  # its focus is at 120 mm
    assert not window.lock_focus_button.isChecked()
    window.undo_action.trigger()
    window.finish_pending_redraw()
    assert window.model.state.image_z == pytest.approx(image_z)
    assert window.lock_focus_button.isChecked()  # as the user had it


def test_a_worker_stands_by_only_while_the_window_is_open(opened):
    window, search_window, _search = opened
    jobs = window.lens_searches.jobs
    assert jobs.asked == ["keep ready"]
    search_window.close()
    assert jobs.asked == ["keep ready", "let go"]
    window.find_lenses_action.trigger()
    assert window.lens_searches.search_window is search_window and search_window.isVisible()


def test_the_main_window_says_when_a_search_out_of_sight_has_ended(opened):
    window, search_window, search = opened
    search_window.choose(forms.TUBE_LENS)
    search_window.start()
    search_window.close()
    search.run.fraction = 1.0
    search_window.poll()
    assert window.statusBar().currentMessage() == search_actions.ENDED
    window.find_lenses_action.trigger()
    assert search_window.page is search_window.compare_page


def test_closing_raycrafter_ends_the_search_and_its_window(opened):
    window, search_window, search = opened
    jobs = window.lens_searches.jobs
    search_window.choose(forms.TUBE_LENS)
    search_window.start()
    assert window.close()
    assert search.run.ended == "cancelled" and "close" in jobs.asked
    assert not search_window.isVisible() and window.lens_searches.search_window is None


def test_a_search_that_cannot_start_says_why(opened):
    _window, search_window, search = opened

    def refuse(_values):
        raise ValueError("2 lens searches are running already")

    search.start = refuse
    search_window.choose(forms.TUBE_LENS)
    search_window.start()
    assert search_window.page is search_window.values_page
    assert "are running already" in search_window.message.text()
