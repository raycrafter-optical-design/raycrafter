"""Random use of the window on designs whose light is sent back (#588): menus, drags, copies, undo and
gap menus, on either pass. After each step the way back is the mirror image of the first pass, and
what is drawn is what is on the bench. The edits themselves are tested by
``test_return_pass_random_edits``; this is for what the window makes of an index."""

import random

import pytest
from PyQt6.QtWidgets import QMenu, QMessageBox

from raycrafter.gui.main_window import MainWindow
from tests.return_pass_benches import check_exact, random_double_pass

from .helpers import FakeClick, scene_point_on_axis
from .test_return_pass_gui import drag_by, window_of

SEQUENCES = 4
STEPS = 25
# Entries that open a window of their own, or may ask a question
ASKS = ("Save as", "Swap", "Name", "Replace with", "Aberrations")


def choose_any(rng: random.Random, menu: QMenu) -> str:
    """Choose one of a menu's own entries that ask nothing; its text."""
    entries = [
        action
        for action in menu.actions()
        if action.isEnabled()
        and not action.isSeparator()
        and action.menu() is None
        and "\u2026" not in action.text()
        and not action.text().startswith(ASKS)
    ]
    if not entries:
        return ""
    chosen = rng.choice(entries)
    chosen.trigger()
    return chosen.text()


def paste_at(window: MainWindow, index: int, z_mm: float) -> None:
    """Copy an element and put the copy down where it is pointed at, if it fits."""
    window.clipboard.copy_element(index)
    window.clipboard.paste()
    view = window.side_view
    if view.placement is None:
        return
    point = scene_point_on_axis(view, z_mm)
    view.move_ghost(view.placement, point)
    view.on_scene_clicked(FakeClick(point))
    if view.placement is not None:
        view.cancel_placement()


def random_step(rng: random.Random, window: MainWindow) -> tuple:
    """One thing a user might do; what it was, for the message of a failure."""
    view, state = window.side_view, window.model.state
    index = rng.randrange(len(state.elements))
    kind = rng.choice(["drag", "drag", "menu", "menu", "paste", "undo", "redo", "point", "gap"])
    if kind == "drag":
        distance_mm = rng.uniform(-60.0, 60.0)
        drag_by(window, index, distance_mm)
        view.on_element_drag_finished()
        return kind, index, distance_mm
    if kind == "menu":
        return kind, index, choose_any(rng, window.build_element_menu(index))
    if kind == "paste":
        z_mm = rng.uniform(5.0, state.image_z)
        paste_at(window, index, z_mm)
        return kind, index, z_mm
    if kind == "undo":
        window.undo_action.trigger()
    elif kind == "redo":
        window.redo_action.trigger()
    elif kind == "point":
        view.set_hovered_element(index)
        view.set_selected_element(rng.randrange(len(state.elements)))
    elif index < len(state.elements) - 1:
        return kind, index, choose_any(rng, window.build_gap_menu(index))
    return kind, index


@pytest.mark.parametrize("seed", range(SEQUENCES))
def test_whatever_is_done_in_the_window_the_way_back_follows(application, monkeypatch, seed):
    for box in ("information", "warning", "question", "critical"):
        monkeypatch.setattr(QMessageBox, box, lambda *_a, **_k: QMessageBox.StandardButton.Yes)
    rng = random.Random(seed)
    window = window_of(application, random_double_pass(rng))
    for _ in range(STEPS):
        if not window.model.state.elements:
            break
        step = random_step(rng, window)
        window.recompute_and_redraw()
        application.processEvents()
        elements = window.model.state.elements
        check_exact(window.model.state)
        drawn = [graphics.drawn_element.z for graphics in window.side_view.element_graphics]
        assert drawn == [element.z for element in elements], step
