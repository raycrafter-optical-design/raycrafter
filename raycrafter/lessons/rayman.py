"""RayMan diagrams in a lesson: rays the student draws by hand (#94).

`RayMan <https://swcmicroscopy.com/RayMan/>`_ is a web app for tracing rays by hand. A lesson
keeps a scene saved from it (a ``.json`` file) in its folder, beside a still picture of that
scene of the same name (``.png``, made by ``scripts/make_rayman_pictures.py``), and shows it
in its text with ``![caption](rayman:NAME.json)``.

The page shows the still picture, so the lesson reads without a connection, and a button that
opens RayMan over the page with the scene on its bench (``assets/rayman.js``). Back in the
lesson, the student's drawing takes the still picture's place, drawn by RayMan's embed script.

Both RayMan and its embed script run in frames of their own, so none of their code runs in the
lesson's page, which holds the token that drives RayCrafter. The page and RayMan talk only by
the messages RayMan's workbooks use.

This module has no Qt code.
"""

from __future__ import annotations

import base64
import html
import json
from importlib import resources

# The address of a RayMan diagram in a lesson's text: the scene file in the lesson's folder.
RAYMAN_ADDRESS = r"rayman:([\w-]+)\.json"
RAYMAN_URL = "https://swcmicroscopy.com/RayMan/index.html?workbook"
# RayMan's script that draws a scene, read-only, in a web page.
RAYMAN_EMBED_URL = "https://swcmicroscopy.com/RayMan/embed.js"


def _lesson_file(lesson_name: str, file_name: str):
    return resources.files("raycrafter.lessons").joinpath(lesson_name, file_name)


def diagram_problem(lesson_name: str, scene_name: str) -> str | None:
    """What is wrong with a diagram a lesson's text asks for, or None if nothing is."""
    for suffix in (".json", ".png"):
        if not _lesson_file(lesson_name, scene_name + suffix).is_file():
            return f"there is no file {scene_name}{suffix} in the lesson's folder"
    try:
        scene = json.loads(_lesson_file(lesson_name, f"{scene_name}.json").read_text("utf-8"))
    except json.JSONDecodeError:
        return f"{scene_name}.json is not a scene saved from RayMan"
    if not isinstance(scene, dict) or "elements" not in scene:
        return f"{scene_name}.json is not a scene saved from RayMan"
    return None


def diagram_html(lesson_name: str, scene_name: str, caption: str) -> str:
    """The still picture, the scene and the button that opens RayMan, as one figure."""
    scene = _lesson_file(lesson_name, f"{scene_name}.json").read_text("utf-8")
    picture = base64.b64encode(_lesson_file(lesson_name, f"{scene_name}.png").read_bytes())
    # "<" is escaped so that no text in the scene can end the script element early.
    scene = scene.replace("<", "\\u003c")
    return (
        f'<figure class="picture stacked rayman" data-address="{html.escape(RAYMAN_URL)}"'
        f' data-embed="{html.escape(RAYMAN_EMBED_URL)}">'
        '<div class="rayman-view">'
        f'<img src="data:image/png;base64,{picture.decode("ascii")}"'
        f' alt="{html.escape(caption)}">'
        "</div>"
        f'<script type="application/json">{scene}</script>'
        f"<figcaption>{html.escape(caption)}</figcaption>"
        '<p class="rayman-buttons"><button class="primary rayman-open">'
        "Draw the rays in RayMan</button></p>"
        "</figure>"
    )
