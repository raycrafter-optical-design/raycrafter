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


def lessons_index_html(names: list[str]) -> str:
    """A page listing the lessons, each linking to ``NAME.html``."""
    entries = []
    for name in names:
        lesson = load_lesson(name)
        entries.append(
            f'<li><a href="{html.escape(name)}.html">{html.escape(lesson.title)}</a>'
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
