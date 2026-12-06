"""The frame of the design report's page (stage 2 of the report redesign): the head with its theme,
the title and the bar of section names, the sections, and the scripts at the end."""

from __future__ import annotations

import html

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
    header: str,
    notes: str,
    sections: str,
    section_names: list[tuple[str, str]],
    legend: str,
    explanation_json: str,
    scene_scripts: str,
    scripts: tuple[str, ...] = ("charts.js", "linked.js"),
    head_script: str = "",
    footer: str = "Click the ? beside any plot to see what it shows. Esc closes the note.",
) -> str:
    """The whole page. ``header`` (``report_header.header_html``), ``notes``, ``sections`` and
    ``scene_scripts`` are HTML; ``explanation_json`` is script-safe JSON. ``scripts`` are the
    asset files to run after ``report.js``; ``head_script`` is more JavaScript for the head."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script>{THEME_SCRIPT}{head_script}</script>
<style>{report_css()}</style>
</head>
<body>
{report_sections.nav_html(section_names, legend)}
<main>
  {header}
  {notes}
  {sections}
  <footer>{footer}</footer>
</main>

<div id="explain" role="dialog" hidden><button class="close" aria-label="Close">&times;</button>
  <h3></h3><div class="body"></div></div>
<script id="explanation-data" type="application/json">{explanation_json}</script>
<script>{read_asset("report.js")}</script>
{"".join(f"<script>{read_asset(name)}</script>" for name in scripts)}
{scene_scripts}
</body>
</html>
"""
