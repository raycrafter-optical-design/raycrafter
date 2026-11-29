"""Lessons (#93): every lesson loads, its numbers match its designs, and it makes a page."""

import pytest

from raycrafter.lessons import lesson as lessons
from raycrafter.lessons.lesson import (
    Check,
    Lesson,
    LessonStep,
    Step,
    available_lessons,
    check_lesson,
    load_lesson,
    step_design,
    step_designs,
)
from raycrafter.lessons.pages import lesson_page_html, lessons_index_html, render_text


@pytest.mark.parametrize("name", available_lessons())
def test_every_lesson_is_sound(name):
    """The numbers each lesson quotes are what its designs give (CLAUDE.md: tests catch a
    lesson that no longer shows what it says)."""
    lesson = load_lesson(name)
    assert lesson.title and lesson.steps
    assert check_lesson(lesson) == []


def test_the_example_lesson_is_there():
    assert "camera_lenses" in available_lessons()
    lesson = load_lesson("camera_lenses")
    assert [each.title for each in lesson.steps][:2] == ["A 50 mm lens", "A 250 mm lens"]
    designs = step_designs(lesson)
    assert designs[1].name == "Step 2: A 250 mm lens"
    assert designs[1].state.elements[0].paraxial_focal_length_mm == 250.0


def flat_lens_lesson(text: str, checks: tuple[Check, ...]) -> Lesson:
    def build(bench):
        bench.add_paraxial_lens(50.0, 100.0)

    return Lesson("trial", "Trial", "", "", [LessonStep("One", text, Step(build, checks=checks))])


def focal_length_mm(bench) -> float:
    return bench.summary().effective_focal_length_mm


@pytest.mark.parametrize(
    "text, quoted, problem",
    [
        ("f is 50.0 mm here", "50.0 mm", None),
        ("f is 49.9 mm here", "49.9 mm", "the design gives"),
        ("f is 50 mm here", "50.0 mm", "does not say"),
    ],
)
def test_a_check_compares_the_text_with_the_design(text, quoted, problem):
    found = check_lesson(flat_lens_lesson(text, (Check(focal_length_mm, quoted),)))
    if problem is None:
        assert found == []
    else:
        assert len(found) == 1 and problem in found[0]


def test_a_picture_must_name_a_step_and_a_plot():
    problems = check_lesson(flat_lens_lesson("![x](step:2/footprint) ![y](step:1/pie)", ()))
    assert len(problems) == 2


def test_pictures_are_drawn_from_the_steps_designs():
    lesson = load_lesson("camera_lenses")
    html = render_text("Look: ![The image](step:1/footprint)", [step_design(lesson, 1)])
    assert "<svg" in html and "<figcaption>The image</figcaption>" in html
    assert "step:1" not in html


def test_the_pages():
    page = lesson_page_html(load_lesson("camera_lenses"))
    assert page.startswith("<!DOCTYPE html>") and "Step 3." in page
    assert "<strong>1.746 mm</strong>" in page and "step:" not in page
    assert 'href="camera_lenses.html"' in lessons_index_html(["camera_lenses"])


def test_a_lesson_whose_headings_and_steps_differ_is_refused(monkeypatch):
    real_text = (
        lessons.resources.files(lessons.LESSONS_PACKAGE)
        .joinpath("camera_lenses", "lesson.md")
        .read_text("utf-8")
    )

    class Folder:
        def joinpath(self, *_parts):
            return self

        def read_text(self, _encoding):
            return real_text + "\n## An extra heading\n"

    monkeypatch.setattr(lessons.resources, "files", lambda _package: Folder())
    monkeypatch.setattr(lessons, "available_lessons", lambda: ["camera_lenses"])
    with pytest.raises(ValueError, match="4 step heading"):
        load_lesson("camera_lenses")


def test_errors_are_explained():
    with pytest.raises(ValueError, match="no lesson"):
        load_lesson("nonsense")
    with pytest.raises(IndexError):
        step_design(load_lesson("camera_lenses"), 9)
    with pytest.raises(ValueError, match="header"):
        lessons._split_header("No header", "trial")
