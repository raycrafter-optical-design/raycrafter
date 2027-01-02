"""The frame of the design report's page (stage 2 of the report redesign): the head with its style,
the title and the bar of section names, the sections, and the scripts at the end."""

from __future__ import annotations

import base64
import html
from pathlib import Path

from raycrafter.report import report_sections
from raycrafter.report.theme import report_css
from raycrafter.report.viewer_3d import read_asset

# The RayCrafter logo as the page's icon (a data address: the page stays one file).
FAVICON = "data:image/png;base64," + base64.b64encode(
    (Path(__file__).parent / "assets" / "favicon.png").read_bytes()
).decode("ascii")

# Where a plot or picture is shown large (``assets/enlarged.js``)
ENLARGED = """<div id="enlarged" role="dialog" aria-modal="true" hidden><div class="enlarged-box">
  <button type="button" class="enlarged-close" aria-label="Close">&times;</button>
  <p class="enlarged-title"></p><div class="enlarged-plot"></div><span class="enlarged-hint"></span>
</div></div>"""


def page_html(
    title: str,
    header: str,
    notes: str,
    sections: str,
    section_names: list[tuple[str, str]],
    legend: str,
    explanation_json: str,
    scene_scripts: str,
    scripts: tuple[str, ...] = (
        "charts.js",
        "scan_map.js",
        "linked.js",
        "enlarged.js",
        "two_photon_images.js",
    ),
    head_script: str = "",
    footer: str = "Click the ? beside any plot to see what it shows. Esc closes the note. "
    "Keys: j and k between sections, / to jump to a plot.",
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
<link rel="icon" href="{FAVICON}">
{f"<script>{head_script}</script>" if head_script else ""}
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
{ENLARGED}
<script id="explanation-data" type="application/json">{explanation_json}</script>
<script>{read_asset("report.js")}</script>
{"".join(f"<script>{read_asset(name)}</script>" for name in (*scripts, "keys.js"))}
{scene_scripts}
</body>
</html>
"""
