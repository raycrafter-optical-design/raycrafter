"""A lesson being played: putting each step's design on the bench, and the student's own
design back at the end (#92).

When a lesson starts, everything the student had (the bench, their named designs, the
project file, what counts as saved, and the undo history) is set aside. Each step then puts
its intended design on the bench, whatever the student changed in the step before, and the
steps' designs become the named designs, so that they can be compared (#81). Ending the
lesson puts the student's own things back exactly as they were. It has no Qt code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

from raycrafter.core.history import UndoHistory, same_design
from raycrafter.core.model import OpticalModel
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.state import OpticalState
from raycrafter.lessons.lesson import Lesson, load_lesson, step_designs


@dataclass
class _SetAside:
    """What the student had before the lesson."""

    state: OpticalState
    named_designs: list[NamedDesign]
    saved_state: OpticalState
    saved_named_designs: list[NamedDesign]
    project_path: Path | None
    chosen_design: str | None
    history: UndoHistory


class LessonSession:
    """The lesson the app is playing, if any (``active``)."""

    def __init__(self) -> None:
        self.lesson: Lesson | None = None
        self.step_number: int | None = None
        self._designs: list[NamedDesign] = []
        self._aside: _SetAside | None = None

    @property
    def active(self) -> bool:
        """True while a lesson is being played."""
        return self._aside is not None

    def is_showing(self, model: OpticalModel, name: str, number: int) -> bool:
        """True if step ``number`` of lesson ``name`` is the one on the bench, as given or
        with the student's changes; not if they have since chosen another step's design."""
        if self.lesson is None or self.lesson.name != name or self.step_number != number:
            return False
        return model.current_design() == self._designs[number - 1].name

    def show_step(self, model: OpticalModel, name: str, number: int) -> None:
        """Put step ``number`` of lesson ``name`` on the model's bench, as the lesson
        intends; the first step shown sets the student's own design aside.

        Raises
        ------
        ValueError
            If there is no such lesson.
        IndexError
            If it has no such step.
        """
        if self.lesson is None or self.lesson.name != name:
            lesson = load_lesson(name)
            if not 1 <= number <= len(lesson.steps):
                raise IndexError(f"Lesson {name!r} has no step {number}")
            self.lesson, self._designs = lesson, step_designs(lesson)
        elif not 1 <= number <= len(self.lesson.steps):
            raise IndexError(f"Lesson {name!r} has no step {number}")
        if self._aside is None:
            self._aside = _SetAside(
                state=model.state,
                named_designs=model.named_designs,
                saved_state=model.saved_state,
                saved_named_designs=model.saved_named_designs,
                project_path=model.project_path,
                chosen_design=model.chosen_design,
                history=model.history,
            )
            model.history = UndoHistory(model.state)
        self.step_number = number
        chosen = self._designs[number - 1]
        model.named_designs = copy.deepcopy(self._designs)
        model.state = copy.deepcopy(chosen.state)
        model.chosen_design = chosen.name
        model.project_path = None  # Save must not write the lesson over the student's file
        model.mark_saved()  # a step as the lesson gives it has nothing unsaved
        model.clear_undo_history()

    def set_aside_has_unsaved_changes(self) -> bool:
        """True if a lesson is on and the student's own design had unsaved changes."""
        aside = self._aside
        if aside is None:
            return False
        named_changed = aside.named_designs != aside.saved_named_designs
        return named_changed or not same_design(aside.state, aside.saved_state)

    def end(self, model: OpticalModel, bring_back_design: bool = True) -> None:
        """Put the student's own design back as it was, unless ``bring_back_design`` is False:
        another design has replaced it. Nothing happens if no lesson is on."""
        aside = self._aside
        if aside is None:
            return
        if bring_back_design:
            model.state = aside.state
            model.named_designs = aside.named_designs
            model.saved_state = aside.saved_state
            model.saved_named_designs = aside.saved_named_designs
            model.project_path = aside.project_path
            model.chosen_design = aside.chosen_design
            model.history = aside.history
        self._aside = None
        self.lesson = self.step_number = None
        self._designs = []
