"""Lessons as web pages: the read-only copy published online, and the player's (#92, #93).

``lesson_page_html`` gives one self-contained page with every step, its text, its design drawn
as a ray diagram (with the step's teaching overlays) and the pictures the text asks for
(``![caption](step:N/KIND)``, drawn by ``pictures``). They are drawn from the designs the
steps build, never from screenshots, so they cannot fall out of date.
A diagram to draw on by hand in RayMan is ``![caption](rayman:NAME.json)`` (``rayman``).
``scripts/make_lesson_pages.py`` writes the pages for the documentation site.
``lesson_player_html`` gives the same steps one at a time, with the buttons that drive the
app. It has no Qt code.
"""

from __future__ import annotations

import html
import re
from importlib import resources

import markdown

from raycrafter.core.state import OpticalState
from raycrafter.lessons.lesson import PICTURE_ADDRESS, Lesson, load_lesson, step_design
from raycrafter.lessons.pictures import picture_html, step_diagram_html
from raycrafter.lessons.rayman import RAYMAN_ADDRESS, diagram_html
from raycrafter.report.theme import report_css

PICTURE_PATTERN = re.compile(rf'<img alt="([^"]*)" src="{PICTURE_ADDRESS}"\s*/?>')
RAYMAN_PATTERN = re.compile(rf'<img alt="([^"]*)" src="{RAYMAN_ADDRESS}"\s*/?>')
# A paragraph holding pictures and nothing else: they are shown as a row.
PICTURE_PARAGRAPH = re.compile(r"<p>((?:\s*<img [^>]*>)+\s*)</p>")


def render_text(
    text: str,
    designs: list[OpticalState],
    titles: list[str] | None = None,
    lesson_name: str = "",
) -> str:
    """A lesson's Markdown as HTML, with its step pictures drawn from ``designs`` (one per
    step, in order); ``titles`` names the steps in comparisons. RayMan diagrams are read from
    the folder of the lesson ``lesson_name``."""
    if titles is None:
        titles = [f"Step {number}" for number in range(1, len(designs) + 1)]
    rendered = markdown.markdown(text, extensions=["tables"])
    rendered = PICTURE_PARAGRAPH.sub(r'<div class="pictures">\1</div>', rendered)

    def picture(found: re.Match) -> str:
        caption, numbers, kind = html.unescape(found.group(1)), found.group(2), found.group(3)
        steps = [int(number) for number in numbers.split(",")]
        return picture_html(
            [designs[number - 1] for number in steps],
            [titles[number - 1] for number in steps],
            kind,
            caption,
        )

    rendered = RAYMAN_PATTERN.sub(
        lambda found: diagram_html(lesson_name, found.group(2), html.unescape(found.group(1))),
        rendered,
    )
    return PICTURE_PATTERN.sub(picture, rendered)


def _designs_and_titles(lesson: Lesson) -> tuple[list[OpticalState], list[str]]:
    """Every step's design and its short name."""
    designs = [step_design(lesson, number) for number in range(1, len(lesson.steps) + 1)]
    titles = [f"{number}. {each.title}" for number, each in enumerate(lesson.steps, start=1)]
    return designs, titles


def _step_articles(lesson: Lesson, attributes: str) -> tuple[str, list[str]]:
    """The introduction and each step as HTML articles (``attributes`` on each step's)."""
    designs, titles = _designs_and_titles(lesson)
    introduction = (
        '<article class="introduction">'
        f"{render_text(lesson.introduction, designs, titles, lesson.name)}</article>"
    )
    steps = [
        f"<article {attributes}>"
        f'<h2><span class="step-number">Step {number}.</span> {html.escape(each.title)}</h2>'
        f"{step_diagram_html(design, each.step.overlays) if each.step.diagram else ''}"
        f"{render_text(each.text, designs, titles, lesson.name)}"
        "</article>"
        for number, (each, design) in enumerate(zip(lesson.steps, designs), start=1)
    ]
    return introduction, steps


def lesson_page_html(lesson: Lesson) -> str:
    """The whole lesson as one web page, for the documentation site."""
    introduction, steps = _step_articles(lesson, 'class="step"')
    note = (
        '<p class="play">To build these designs as you read, play this lesson in '
        "RayCrafter: <strong>Teaching ▸ Optics tutorials</strong>. "
        '<a href="index.html">All lessons</a></p>'
    )
    return _page(lesson.title, lesson.summary, note + introduction + "".join(steps), online=True)


def lesson_player_html(lesson: Lesson) -> str:
    """The lesson for the player (#92): one step at a time, with buttons that move between
    steps, reload a step, switch to RayCrafter and end the lesson (``assets/player.js``,
    ``server``)."""
    introduction, steps = _step_articles(lesson, 'class="step" hidden')
    controls = (
        '<nav class="player">'
        '<button id="previous">← Previous</button><span id="step-count"></span>'
        '<button id="next">Next →</button>'
        '<button id="reset" title="Put this step\'s design back on the bench">Reset step</button>'
        '<span class="spacer"></span>'
        '<button id="switch" class="primary" title="Bring the RayCrafter window to the front">'
        "Switch to RayCrafter</button>"
        '<button id="end" title="Put your own design back on the bench">End lesson</button>'
        '<p id="player-status"></p></nav>'
    )
    below = '<p class="below"><button id="next-below">Next step →</button></p>'
    script = f"<script>{_read_asset('player.js')}</script>"
    body = controls + introduction + "".join(steps) + below + script
    return _page(lesson.title, lesson.summary, body)


def _read_asset(file_name: str) -> str:
    """Text of one of the lessons' packaged asset files."""
    return resources.files("raycrafter.lessons").joinpath("assets", file_name).read_text("utf-8")


def lessons_index_html(names: list[str], link_suffix: str = ".html") -> str:
    """A page listing the lessons, each linking to ``NAME`` and ``link_suffix`` (".html" for
    the files of the online copy, which has the site's top bar, "/" for the player's server)."""
    entries = []
    for name in names:
        lesson = load_lesson(name)
        entries.append(
            f'<li><a href="{html.escape(name)}{link_suffix}">{html.escape(lesson.title)}</a>'
            f"<p>{html.escape(lesson.summary)}</p></li>"
        )
    body = f'<article><ul class="lesson-list">{"".join(entries)}</ul></article>'
    online = link_suffix == ".html"
    return _page("RayCrafter lessons", "Optics tutorials, step by step", body, online=online)


# The documentation site's shared theme and top bar (theme/ there), for the pages published in its
# lessons/ folder. The theme's serif lettering replaces the report's.
SITE_HEAD = (
    '<link rel="stylesheet" href="../theme/theme.css">\n'
    "<style>body, h1, h2, h3 { font-family: var(--serif); }</style>\n"
)
SITE_TOP_BAR = '<script src="../theme/topbar.js" data-section="teaching"></script>\n'


def _page(title: str, subtitle: str, body: str, online: bool = False) -> str:
    """A whole page; ``online`` gives it the documentation site's theme and top bar."""
    if 'class="rayman-buttons"' in body:
        body += f"<script>{_read_asset('rayman.js')}</script>"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{report_css()}{_read_asset("lesson.css")}</style>
{SITE_HEAD if online else ""}</head>
<body>
{SITE_TOP_BAR if online else ""}<main class="lesson">
  <header><h1>{html.escape(title)}</h1><p class="when">{html.escape(subtitle)}</p></header>
  {body}
</main>
</body>
</html>
"""
