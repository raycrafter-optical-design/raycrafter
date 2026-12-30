"""Optimise > A new design (#593): the search window joined to the main one, with example searches in
place of the real ones, whose designs are benches of ideal lenses."""

import copy

import pytest
from PyQt6.QtCore import QEvent

from raycrafter.control import lens_search_jobs
from raycrafter.core import search_forms as forms
from raycrafter.core.model import OpticalModel
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.placement import make_ideal_objective, make_paraxial_lens
from raycrafter.core.state import OpticalState, state_to_dict
from raycrafter.gui import search_actions
from raycrafter.gui.element_menu import build_element_menu
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.search_actions import BETTER_LENS_ENTRY
from tests.test_unit.test_lens_swap import expander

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
    monkeypatch.setattr(lens_search_jobs, "joined_searches", lambda _jobs, _bench: searches)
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


def test_what_changes_the_design_stands_in_the_optimise_menu(opened):
    window, search_window, _search = opened
    menus = {action.text(): action.menu() for action in window.menuBar().actions()}
    names = [each.text() for each in menus["Optimise"].actions()]
    assert names == ["Gaps\u2026", "A better lens", "A new design\u2026"]
    assert window.find_lenses_action not in menus["Analyse"].actions()
    assert search_window.windowTitle() == "Lens optimiser"
    edit = next(menu for title, menu in menus.items() if title.startswith("Edit"))
    assert window.find_lenses_action not in edit.actions()
    assert window.optimise_gaps_action not in edit.actions()
    # Neither is ever greyed, as before.
    assert window.find_lenses_action.isEnabled() and window.optimise_gaps_action.isEnabled()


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


def test_a_design_that_is_not_opened_is_not_said_to_be(opened, monkeypatch):
    window, search_window, _search = opened
    monkeypatch.setattr(window.lessons, "leave_lesson", lambda _action: False)  # chose to stay
    before = places(window.model)
    search_and_open(window, search_window)
    assert places(window.model) == before
    assert search_window.message.text() == search_actions.NOT_OPENED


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


def better_lens_entry(window, index):
    menu = build_element_menu(window, index)
    return next(each for each in menu.actions() if each.text() == BETTER_LENS_ENTRY), menu


def test_a_better_lens_is_asked_for_in_the_lens_s_own_menu(opened):
    window, search_window, _search = opened
    window.model.replace_bench(expander())
    window.show_new_design()
    entry, _menu = better_lens_entry(window, 1)
    entry.trigger()
    assert search_window.search.form.key == forms.BETTER_LENS
    assert search_window.values_page.values()["lens"] == 1
    first = search_window.search
    entry.trigger()  # again: a form for the bench as it is now, in place of the last one
    assert search_window.search is not first
    assert search_window.pages.currentWidget() is search_window.values_page


def test_a_better_lens_is_not_offered_where_it_cannot_be_searched_for(opened):
    window, *_ = opened
    bench = expander()
    bench.elements[1].assembly_id = "a pair"
    window.model.replace_bench(bench)
    assert not better_lens_entry(window, 1)[0].isEnabled()
    entry, menu = better_lens_entry(window, 1)
    assert "split the assembly" in entry.toolTip() and menu.toolTipsVisible()


def test_the_optimise_menu_lists_the_lenses_on_the_bench(opened, monkeypatch):
    window, *_ = opened
    window.model.replace_bench(expander())
    asked = []
    monkeypatch.setattr(window.lens_searches, "show_better_lens", asked.append)
    menu = window.better_lens_menu
    window.lens_searches.fill_better_lens_menu(menu)
    names = [element.name for element in window.model.state.elements]
    assert [each.text() for each in menu.actions()] == [
        f"{number}. {name}" for number, name in enumerate(names, start=1)
    ]
    menu.actions()[1].trigger()
    assert asked == [1]
    window.model.new_design()
    window.lens_searches.fill_better_lens_menu(menu)
    (nothing,) = menu.actions()
    assert not nothing.isEnabled()


def test_a_design_for_a_bench_that_has_changed_is_not_opened(opened):
    window, search_window, search = opened
    before = places(window.model)

    def refuse(_key):
        raise ValueError("The design on the bench has changed.")

    search.design = refuse
    search_and_open(window, search_window)
    assert places(window.model) == before
    assert search_window.message.text() == "The design on the bench has changed."


def test_a_better_lens_search_under_way_is_shown_rather_than_a_second_form(opened):
    window, search_window, _search = opened
    better = next(each for each in example_searches() if each.form.key == forms.BETTER_LENS)
    search_window.offer(better)
    search_window.start()
    search_window.go_to_step(0)
    search_window.offer(
        next(each for each in example_searches() if each.form.key == forms.BETTER_LENS)
    )
    assert search_window.running_search is better and search_window.running is not None
    assert "still going on" in search_window.message.text()


def test_comparing_designs_leaves_the_bench_its_undo_and_its_designs_alone(opened, monkeypatch):
    window, search_window, _search = opened
    model = window.model
    model.add_named_design("mine")
    model.state.elements[0].z = 120.0
    window.request_update()
    window.finish_pending_redraw()
    asked = []
    monkeypatch.setattr(search_window.comparison, "open", lambda *given: asked.append(given))
    bench = state_to_dict(model.state)
    kept = copy.deepcopy(model.named_designs)
    history = copy.deepcopy(model.history)
    search_window.choose(forms.TUBE_LENS)
    search_window.start()
    search_window.finish_now()
    designs = search_window.compare_page.designs
    for design in designs.report.everything[:2]:
        designs.tick_boxes[design.key].click()
    search_window.compare_page.compare_button.click()
    window.finish_pending_redraw()
    ((compared, _searched_for, _scene),) = asked
    assert [each.state for each in compared] == [FOUND, FOUND]
    assert state_to_dict(model.state) == bench and model.named_designs == kept
    assert (model.history.can_undo, model.history.can_redo) == (history.can_undo, history.can_redo)
    assert model.undo() and places(model) == [100.0]  # the change before it, not a comparison


def test_the_version_with_the_scanner_is_opened_and_the_other_kept_beside_it(opened):
    window, search_window, search = opened
    model = window.model
    fixed = copy.deepcopy(FOUND)
    fixed.image_z = 126.0
    note = "One colour at a time."
    pair = [NamedDesign("With it (found 1)", note, FOUND), NamedDesign("Fixed", "", fixed)]
    search.versions = lambda _key: copy.deepcopy(pair)
    search_and_open(window, search_window)
    assert note in search_window.message.text() and note in window.statusBar().currentMessage()
    assert model.current_design() == "With it (found 1)" and model.state.image_z == 125.0
    assert [each.name for each in model.named_designs] == ["With it (found 1)", "Fixed"]
    window.undo_action.trigger()  # one step
    window.finish_pending_redraw()
    assert places(model) == [100.0] and model.current_design() is None
    search_and_open(window, search_window)  # again: they are in the list already
    assert len(model.named_designs) == 2
    window.design_bar.choose("Fixed")
    assert model.state.image_z == 126.0


def test_the_bar_says_what_an_ideal_objective_is(opened):
    window, _search_window, _search = opened
    bar = window.context_bar
    window.side_view.set_selected_element(0)
    assert bar.sine_words.isHidden() and bar.sign_button.isEnabled()
    window.model.insert_element(make_ideal_objective(15.0, 150.0, 20.0))
    window.request_update()
    window.finish_pending_redraw()
    window.side_view.set_selected_element(1)
    assert not bar.sine_words.isHidden() and not bar.sign_button.isEnabled()
    window.side_view.set_selected_element(0)
    assert bar.sine_words.isHidden() and bar.sign_button.isEnabled()
