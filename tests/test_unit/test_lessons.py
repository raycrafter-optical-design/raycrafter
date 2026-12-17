"""Lessons (#93): every lesson loads, its numbers match its designs, and it makes a page."""

import json

import pytest

from raycrafter.core import analysis
from raycrafter.lessons import lesson as lessons
from raycrafter.lessons import pictures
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
from raycrafter.lessons.pages import (
    lesson_page_html,
    lesson_player_html,
    lessons_index_html,
    render_text,
)


@pytest.mark.parametrize("name", available_lessons())
def test_every_lesson_is_sound(name):
    """The numbers each lesson quotes are what its designs give (CLAUDE.md: tests catch a
    lesson that no longer shows what it says)."""
    lesson = load_lesson(name)
    assert lesson.title and lesson.steps
    assert check_lesson(lesson) == []


def test_the_lessons_come_in_the_order_they_are_taken():
    assert available_lessons() == [
        "camera_lenses",
        "real_lenses",
        "telescopes",
        "scan_relay",
        "microscope",
    ]


def test_the_example_lesson_is_there():
    assert "camera_lenses" in available_lessons()
    lesson = load_lesson("camera_lenses")
    titles = [each.title for each in lesson.steps]
    assert titles[:3] == ["Draw it by hand", "A 50 mm lens", "A 250 mm lens"]
    designs = step_designs(lesson)
    assert designs[0].state.elements == []  # nothing on the bench to give the answer away
    assert designs[2].name == "Step 3: A 250 mm lens"
    assert designs[2].state.elements[0].paraxial_focal_length_mm == 250.0


def test_the_real_lenses_lesson_compares_four_lenses():
    designs = step_designs(load_lesson("real_lenses"))
    names = [[lens.name for lens in each.state.lenses] for each in designs]
    assert names[1:4] == [["LB1471"], ["AC254-050-A"], ["AC254-100-A", "AC254-100-A"]]
    assert designs[0].state.elements[0].paraxial_focal_length_mm == 50.0
    assert [light.angle_deg for light in designs[0].state.fields] == [0.0, 0.0, 0.0, 5.0, 10.0]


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
    text = "![x](step:2/footprint) ![y](step:1/pie) ![z](step:1,2/spots) ![w](step:1;1/spots)"
    problems = check_lesson(flat_lens_lesson(text, ()))
    assert len(problems) == 4
    assert check_lesson(flat_lens_lesson("![x](step:1,1/spots) ![y](step:1/image_plane)", ())) == []


def test_pictures_are_drawn_from_the_steps_designs():
    lesson = load_lesson("camera_lenses")
    html = render_text("Look: ![The image](step:1/footprint)", [step_design(lesson, 2)])
    assert "<svg" in html and "<figcaption>The image</figcaption>" in html
    assert "step:1" not in html


@pytest.mark.parametrize("kind", ["ray_diagram", "focal_rays", "spots", "ray_fans", "image_plane"])
def test_steps_can_be_compared_in_one_picture(kind):
    lesson = load_lesson("camera_lenses")
    designs = [step_design(lesson, number) for number in (2, 3)]
    page = render_text(f"![Both](step:1,2/{kind})", designs, ["Short", "Long"])
    assert page.count("<svg") == (1 if kind in ("spots", "ray_fans") else 2)
    assert "Short" in page and "Long" in page and "<figcaption>Both</figcaption>" in page


def test_a_lessons_diagram_shows_a_source_plane_far_in_front():
    """The scanner of the scan lesson stands 300 mm in front of the first element."""
    state = step_design(load_lesson("scan_relay"), 1)
    z_range, _y_range = pictures.diagram_ranges(state, analysis.trace_fast(state))
    assert z_range[0] < state.source_z


def test_compared_pictures_share_their_scales():
    lesson = load_lesson("camera_lenses")
    designs = [step_design(lesson, number) for number in (2, 3)]
    figures_drawn = pictures._drawn_alike(designs, "ray_diagram")
    first, second = (figure.axes[0] for figure in figures_drawn)
    assert first.get_xlim() == second.get_xlim() and first.get_ylim() == second.get_ylim()
    assert first.get_xlim()[1] > 350.0  # room for the longer design


def test_an_unknown_picture_is_refused():
    with pytest.raises(ValueError, match="Unknown picture"):
        pictures.picture_html([], [], "pie")


def test_pictures_in_one_paragraph_stand_side_by_side_and_tables_are_drawn():
    designs = [step_design(load_lesson("camera_lenses"), 2)]
    page = render_text(
        "![a](step:1/image_plane)\n![b](step:1/spots)\n\n| a |\n|---|\n| 1 |", designs
    )
    assert page.startswith('<div class="pictures"><figure') and "<table>" in page


@pytest.mark.parametrize("name", available_lessons())
def test_every_step_of_a_page_has_its_ray_diagram(name):
    lesson = load_lesson(name)
    page = lesson_player_html(lesson)
    steps = page.split('<article class="step" hidden>')[1:]
    assert len(steps) == len(lesson.steps)
    for each, step in zip(lesson.steps, steps):
        assert ('<figure class="picture stacked">' in step) == each.step.diagram
    assert 'id="switch"' in page and "step:" not in page.split("<script>")[0]


def test_the_pages():
    page = lesson_page_html(load_lesson("camera_lenses"))
    assert page.startswith("<!DOCTYPE html>") and "Step 4." in page
    assert "<strong>1.746 mm</strong>" in page and "step:" not in page
    assert 'href="camera_lenses.html"' in lessons_index_html(["camera_lenses"])


def test_only_the_online_pages_have_the_sites_theme_and_top_bar():
    lesson = load_lesson("camera_lenses")
    for online in (lesson_page_html(lesson), lessons_index_html(["camera_lenses"])):
        assert 'href="../theme/theme.css"' in online and 'src="../theme/topbar.js"' in online
    for player in (
        lesson_player_html(lesson),
        lessons_index_html(["camera_lenses"], link_suffix="/"),
    ):
        assert "theme/" not in player


def test_a_rayman_diagram_shows_a_still_picture_and_opens_rayman_in_a_frame():
    page = lesson_player_html(load_lesson("camera_lenses"))
    figure = page.split('<figure class="picture stacked rayman"')[1].split("</figure>")[0]
    assert 'src="data:image/png;base64,' in figure and "rayman-open" in figure
    assert 'data-embed="https://swcmicroscopy.com/RayMan/embed.js"' in figure
    scene = figure.split('<script type="application/json">')[1].split("</script>")[0]
    assert [e["f"] for e in json.loads(scene)["elements"] if e["type"] == "lens"] == [50, 250]
    # The page holds the token that drives RayCrafter: none of RayMan's code runs in it.
    assert 'frame.referrerPolicy = "no-referrer"' in page
    assert '<script src="http' not in page  # only inside the frames the page makes
    assert "figure.dataset.address" not in lesson_page_html(load_lesson("telescopes"))


@pytest.mark.parametrize(
    "address, problem",
    [("rayman:missing.json", "no file missing.json"), ("rayman:scene.txt", "no .json file")],
)
def test_a_rayman_diagram_must_name_files_of_the_lesson(address, problem):
    found = check_lesson(flat_lens_lesson(f"![x]({address})", ()))
    assert len(found) == 1 and problem in found[0]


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
    with pytest.raises(ValueError, match="5 step heading"):
        load_lesson("camera_lenses")


def test_errors_are_explained():
    with pytest.raises(ValueError, match="no lesson"):
        load_lesson("nonsense")
    with pytest.raises(IndexError):
        step_design(load_lesson("camera_lenses"), 9)
    with pytest.raises(ValueError, match="header"):
        lessons._split_header("No header", "trial")
