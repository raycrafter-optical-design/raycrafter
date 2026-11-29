"""Lessons as web pages: the read-only copy published online, and later the player's (#93).

``lesson_page_html`` gives one self-contained page with every step, its text and pictures,
and the design of the step drawn as a ray diagram (with the step's teaching overlays). The
pictures a lesson asks for (``![caption](step:N/KIND)``) are drawn from the designs the steps
build, never from screenshots, so they cannot fall out of date. ``scripts/make_lesson_pages.py``
writes the pages for the documentation site. It has no Qt code.
"""

from __future__ import annotations

import html
import re
from importlib import resources

import markdown

from raycrafter.core.analysis import trace_fast
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.state import OpticalState
from raycrafter.lessons.lesson import Lesson, load_lesson, step_design
from raycrafter.report import figures
from raycrafter.report.viewer_3d import read_asset

PICTURE_PATTERN = re.compile(r'<img alt="([^"]*)" src="step:(\d+)/(\w+)"\s*/?>')

PAGE_STYLE = """
main.lesson { max-width: 900px; }
.lesson article { background: var(--card); border: 1px solid var(--faint); border-radius: 14px;
  padding: 8px 28px 20px; margin: 20px 0; }
.lesson article h2 { font-size: 20px; margin: 18px 0 6px; }
.lesson .step-number { color: var(--muted); font-weight: 500; }
.lesson p, .lesson li { font-size: 16px; }
.lesson figure { margin: 14px 0; }
.lesson figure svg { width: 100%; height: auto; }
.lesson figure.picture svg { max-width: 460px; display: block; margin: 0 auto; }
.lesson figcaption { font-size: 13px; color: var(--muted); text-align: center; }
.lesson .lesson-list a { font-size: 18px; font-weight: 600; }
nav.player { position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap; gap: 8px;
  align-items: center; background: var(--bg); padding: 10px 0; }
nav.player button { font: inherit; font-size: 14px; padding: 5px 12px; border-radius: 8px;
  border: 1px solid #adb5bd; background: white; cursor: pointer; }
nav.player button:disabled { opacity: 0.4; cursor: default; }
nav.player #step-count { font-weight: 600; min-width: 90px; text-align: center; }
nav.player #player-status { flex-basis: 100%; margin: 0; font-size: 13px; color: var(--muted); }
"""


def render_text(text: str, designs: list[OpticalState]) -> str:
    """A lesson's Markdown as HTML, with its step pictures drawn from ``designs`` (one per
    step, in order)."""
    rendered = markdown.markdown(text)

    def picture(found: re.Match) -> str:
        caption, number, kind = found.group(1), int(found.group(2)), found.group(3)
        figure = figures.draw_named_plot(designs[number - 1], kind)
        return (
            f'<figure class="picture">{figures.figure_to_inline_svg(figure)}'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        )

    return PICTURE_PATTERN.sub(picture, rendered)


def step_diagram_html(state: OpticalState, overlays: tuple[str, ...]) -> str:
    """The step's design as a ray diagram, with its teaching overlays if it has any."""
    annotations = compute_annotations(state).only(overlays) if overlays else None
    figure = figures.draw_ray_diagram(state, trace_fast(state), annotations)
    return f"<figure>{figures.figure_to_inline_svg(figure)}</figure>"


def lesson_page_html(lesson: Lesson) -> str:
    """The whole lesson as one self-contained web page."""
    designs = [step_design(lesson, number) for number in range(1, len(lesson.steps) + 1)]
    articles = [f"<article>{render_text(lesson.introduction, designs)}</article>"]
    for number, (each, design) in enumerate(zip(lesson.steps, designs), start=1):
        articles.append(
            "<article>"
            f'<h2><span class="step-number">Step {number}.</span> {html.escape(each.title)}</h2>'
            f"{step_diagram_html(design, each.step.overlays)}"
            f"{render_text(each.text, designs)}"
            "</article>"
        )
    return _page(lesson.title, lesson.summary, "".join(articles))


def lesson_player_html(lesson: Lesson) -> str:
    """The lesson for the player (#92): one step at a time, with buttons that move between
    steps, reload a step, and end the lesson (``assets/player.js``, ``server``)."""
    designs = [step_design(lesson, number) for number in range(1, len(lesson.steps) + 1)]
    articles = [f"<article>{render_text(lesson.introduction, designs)}</article>"]
    for number, (each, design) in enumerate(zip(lesson.steps, designs), start=1):
        articles.append(
            '<article class="step" hidden>'
            f'<h2><span class="step-number">Step {number}.</span> {html.escape(each.title)}</h2>'
            f"{render_text(each.text, designs)}"
            "</article>"
        )
    controls = (
        '<nav class="player">'
        '<button id="previous">← Previous</button><span id="step-count"></span>'
        '<button id="next">Next →</button>'
        '<button id="reset" title="Put this step\'s design back on the bench">Reset step</button>'
        '<button id="end" title="Put your own design back on the bench">End lesson</button>'
        '<p id="player-status"></p></nav>'
    )
    script = f"<script>{_read_asset('player.js')}</script>"
    return _page(lesson.title, lesson.summary, controls + "".join(articles) + script)


def _read_asset(file_name: str) -> str:
    """Text of one of the lessons' packaged asset files."""
    return resources.files("raycrafter.lessons").joinpath("assets", file_name).read_text("utf-8")


def lessons_index_html(names: list[str], link_suffix: str = ".html") -> str:
    """A page listing the lessons, each linking to ``NAME`` and ``link_suffix`` (".html" for
    the files of the online copy, "/" for the player's server)."""
    entries = []
    for name in names:
        lesson = load_lesson(name)
        entries.append(
            f'<li><a href="{html.escape(name)}{link_suffix}">{html.escape(lesson.title)}</a>'
            f"<p>{html.escape(lesson.summary)}</p></li>"
        )
    body = f'<article><ul class="lesson-list">{"".join(entries)}</ul></article>'
    return _page("RayCrafter lessons", "Guided examples, step by step", body)


def _page(title: str, subtitle: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{read_asset("report.css")}{PAGE_STYLE}</style>
</head>
<body>
<main class="lesson">
  <header><h1>{html.escape(title)}</h1><p class="when">{html.escape(subtitle)}</p></header>
  {body}
</main>
</body>
</html>
"""
