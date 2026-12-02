"""Loading a lesson, building its steps' designs, and checking its numbers (#93).

See ``raycrafter.lessons`` for how a lesson is written. It has no Qt code.
"""

from __future__ import annotations

import copy
import importlib
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources

from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.overlays import GROUPS
from raycrafter.core.state import OpticalState
from raycrafter.lessons.rayman import RAYMAN_ADDRESS, diagram_problem

LESSONS_PACKAGE = "raycrafter.lessons"
UNORDERED = 1000  # a lesson with no "order" in its header comes after those with one
NUMBER_PATTERN = re.compile(r"[-+]?\d+(?:\.(\d+))?")
# The address of a picture in a lesson's text: the step, or the steps to compare, and the kind.
PICTURE_ADDRESS = r"step:(\d+(?:,\d+)*)/(\w+)"


@dataclass(frozen=True)
class Check:
    """A number the lesson's text quotes, and how to compute it from the step's design.

    Attributes
    ----------
    measure : callable
        Given the step's ``Bench``, returns the value in the units the text uses.
    text : str
        Exactly as it appears in the step's text, e.g. ``"1.746 mm"``. The value must round
        to its number, to as many decimals as it is written with.
    """

    measure: Callable
    text: str

    def problem(self, bench, step_text: str) -> str | None:
        """What is wrong with this check on a built step, or None if nothing is."""
        # Not as part of a longer number: "15 µm" is not said by "115 µm".
        if not re.search(r"(?<![\d.])" + re.escape(self.text), step_text):
            return f"the text does not say {self.text!r}"
        found = NUMBER_PATTERN.search(self.text)
        if found is None:
            return f"{self.text!r} holds no number"
        decimals = len(found.group(1) or "")
        value = float(self.measure(bench))
        if f"{value:.{decimals}f}" != found.group(0).lstrip("+"):
            return f"the text says {self.text!r}, but the design gives {value:.{decimals + 2}f}"
        return None


@dataclass(frozen=True)
class Step:
    """One step of a lesson, as ``steps.py`` defines it.

    Attributes
    ----------
    build : callable
        Given an empty ``Bench``, puts the step's design on it.
    plots : tuple of str
        The plots the step asks the student to look at (``figures.PLOT_KINDS``), first first:
        the app brings their tabs to the front.
    overlays : tuple of str
        The teaching overlays to switch on (``raycrafter.core.overlays.GROUPS``).
    checks : tuple of Check
        The numbers its text quotes.
    diagram : bool
        Whether the page shows the design's ray diagram under the heading. Not for a step the
        student is to work out first, such as one drawn by hand in RayMan.
    """

    build: Callable
    plots: tuple[str, ...] = ("ray_diagram",)
    overlays: tuple[str, ...] = ()
    checks: tuple[Check, ...] = ()
    diagram: bool = True


@dataclass
class LessonStep:
    """A step as the lesson has it: its heading and text, and its definition."""

    title: str
    text: str  # Markdown
    step: Step


@dataclass
class Lesson:
    """A whole lesson, loaded from its folder."""

    name: str  # the folder's name, e.g. "camera_lenses"
    title: str
    summary: str
    introduction: str  # Markdown
    steps: list[LessonStep] = field(default_factory=list)


def available_lessons() -> list[str]:
    """The names of the lessons, in the order they are meant to be taken: by the ``order``
    number in each ``lesson.md``, then by name."""
    folder = resources.files(LESSONS_PACKAGE)
    found = []
    for entry in folder.iterdir():
        if entry.is_dir() and entry.joinpath("lesson.md").is_file():
            header, _body = _split_header(
                entry.joinpath("lesson.md").read_text("utf-8"), entry.name
            )
            found.append((int(header.get("order", UNORDERED)), entry.name))
    return [name for _order, name in sorted(found)]


def load_lesson(name: str) -> Lesson:
    """Read a lesson's text and steps.

    Raises
    ------
    ValueError
        If there is no such lesson, or its text and steps do not match.
    """
    if name not in available_lessons():
        raise ValueError(f"There is no lesson called {name!r}")
    text = resources.files(LESSONS_PACKAGE).joinpath(name, "lesson.md").read_text("utf-8")
    header, body = _split_header(text, name)
    steps = importlib.import_module(f"{LESSONS_PACKAGE}.{name}.steps").STEPS
    parts = re.split(r"^## +(.+)$", body, flags=re.MULTILINE)
    introduction, headed = parts[0], parts[1:]
    titles, texts = headed[0::2], headed[1::2]
    if len(titles) != len(steps):
        raise ValueError(
            f"Lesson {name!r} has {len(titles)} step heading(s) but {len(steps)} step(s)"
        )
    for number, step in enumerate(steps, start=1):
        unknown = [group for group in step.overlays if group not in GROUPS]
        if unknown:
            raise ValueError(f"Lesson {name!r}, step {number}: unknown overlays {unknown}")
    return Lesson(
        name=name,
        title=header.get("title", name),
        summary=header.get("summary", ""),
        introduction=introduction.strip(),
        steps=[
            LessonStep(title.strip(), text.strip(), step)
            for title, text, step in zip(titles, texts, steps)
        ],
    )


def _split_header(text: str, name: str) -> tuple[dict[str, str], str]:
    """The ``key: value`` lines between the opening ``---`` lines, and the rest."""
    lines = [line.strip() for line in text.splitlines()]
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError(f"Lesson {name!r} must start with a header between two '---' lines")
    end = 1 + lines[1:].index("---")
    header = {}
    for line in lines[1:end]:
        key, _, value = line.partition(":")
        header[key.strip()] = value.strip()
    return header, "\n".join(text.splitlines()[end + 1 :])


def built_bench(step: Step):
    """A headless ``Bench`` with the step's design on it."""
    from raycrafter.api import Bench  # here: importing it loads the whole of RayCrafter

    bench = Bench(empty=True)
    step.build(bench)
    return bench


# Each step's design is built once and kept. Building a lesson's designs takes seconds on a slow
# machine, and the lesson server's thread has already done it for the page by the time the window
# asks for them (#131). The lock makes whichever thread comes second wait rather than build too.
_built_designs: dict[Step, OpticalState] = {}
_building = threading.Lock()


def step_design(lesson: Lesson, number: int) -> OpticalState:
    """The design of step ``number`` (from 1): a copy of its own, built only the first time.

    Raises
    ------
    IndexError
        If there is no such step.
    """
    if not 1 <= number <= len(lesson.steps):
        raise IndexError(f"Lesson {lesson.name!r} has no step {number}")
    step = lesson.steps[number - 1].step
    with _building:
        if step not in _built_designs:
            _built_designs[step] = built_bench(step).state()
        return copy.deepcopy(_built_designs[step])


def step_designs(lesson: Lesson) -> list[NamedDesign]:
    """Every step's design, named "Step N: title", as named designs (#81)."""
    return [
        NamedDesign(f"Step {number}: {each.title}", "", step_design(lesson, number))
        for number, each in enumerate(lesson.steps, start=1)
    ]


def check_lesson(lesson: Lesson) -> list[str]:
    """Everything wrong with a lesson's numbers and pictures; empty if it is sound.

    Each step is built, and each of its checks compared with its text. Each picture must
    name an existing step and plot, and each RayMan diagram files that the lesson holds.
    """
    # here: drawing imports matplotlib, which loading a lesson does not need
    from raycrafter.lessons.pictures import PICTURE_KINDS
    from raycrafter.report.figures import PLOT_KINDS

    problems = []
    texts = [lesson.introduction] + [each.text for each in lesson.steps]
    for diagram in re.finditer(r"\((rayman:[^)]*)\)", "\n".join(texts)):
        found = re.fullmatch(RAYMAN_ADDRESS, diagram.group(1))
        problem = (
            diagram_problem(lesson.name, found.group(1)) if found else "it names no .json file"
        )
        if problem is not None:
            problems.append(f"diagram {diagram.group(1)}: {problem}")
    for picture in re.finditer(r"\(step:([^/)]*)/([^)]*)\)", "\n".join(texts)):
        address = picture.group(0)[1:-1]
        found = re.fullmatch(PICTURE_ADDRESS, address)
        numbers = [int(number) for number in found.group(1).split(",")] if found else []
        known_steps = all(1 <= number <= len(lesson.steps) for number in numbers)
        if found is None or not known_steps or found.group(2) not in PICTURE_KINDS:
            problems.append(f"picture {address} names no step or plot")
    for number, each in enumerate(lesson.steps, start=1):
        unknown = [kind for kind in each.step.plots if kind not in PLOT_KINDS]
        if unknown:
            problems.append(f"step {number}: unknown plots {unknown}")
        bench = built_bench(each.step)
        for check in each.step.checks:
            problem = check.problem(bench, each.text)
            if problem is not None:
                problems.append(f"step {number}: {problem}")
    return problems
