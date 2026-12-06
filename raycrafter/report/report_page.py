"""The frame of the design report's page (stage 2 of the report redesign): the head with its theme,
the title and the bar of section names, the sections, and the scripts at the end."""

from __future__ import annotations

import html

import raycrafter
from raycrafter.report import report_sections
from raycrafter.report.theme import report_css
from raycrafter.report.viewer_3d import read_asset

# Runs in the head, so that a theme the reader chose does not flash the other one first.
THEME_SCRIPT = (
    "try{var t=localStorage.getItem('raycrafter-theme');"
    "if(t)document.documentElement.dataset.theme=t}catch(e){}"
)


def page_html(
    title: str,
    generated: str,
    chips: str,
    notes: str,
    sections: str,
    section_names: list[tuple[str, str]],
    explanation_json: str,
    scene_scripts: str,
) -> str:
    """The whole page. ``chips``, ``notes``, ``sections`` and ``scene_scripts`` are HTML;
    ``explanation_json`` is script-safe JSON."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script>{THEME_SCRIPT}</script>
<style>{report_css()}</style>
</head>
<body>
{report_sections.nav_html(section_names)}
<main>
  <header>
    <h1>{html.escape(title)}</h1>
    <p class="when">Generated {generated} by RayCrafter {html.escape(raycrafter.__version__.split("+")[0])}
      <label class="tutorial-switch"><input type="checkbox" id="tutorial-switch"> Tutorial</label>
    </p>
  </header>
  <div class="chips">{chips}</div>
  {notes}
  {sections}
  <footer>Click the ? beside any plot to see what it shows. Esc closes the note.</footer>
</main>

<div id="explain" role="dialog" hidden><button class="close" aria-label="Close">&times;</button>
  <h3></h3><div class="body"></div></div>
<script id="explanation-data" type="application/json">{explanation_json}</script>
<script>{read_asset("report.js")}</script>
<script>{read_asset("charts.js")}</script>
{scene_scripts}
</body>
</html>
"""
