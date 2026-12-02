"""Make the still picture of each RayMan scene kept with a lesson (#94).

A lesson shows ``NAME.png`` until the student opens ``NAME.json`` in RayMan (see
``raycrafter.lessons.rayman``). Run this after saving a new or changed scene:

    uv run python scripts/make_rayman_pictures.py

It needs Google Chrome and a connection to the internet: the pictures are drawn by RayMan's
own embed script, so they look as the diagram does in RayMan.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from raycrafter.lessons.rayman import RAYMAN_EMBED_URL

LESSONS_FOLDER = Path(__file__).resolve().parents[1] / "raycrafter" / "lessons"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
WIDTH_PX, HEIGHT_PX = 960, 480
LOAD_BUDGET_MS = 15000  # how long Chrome waits for RayMan to load and draw


def picture_page(scene: str) -> str:
    """A page that is nothing but RayMan's drawing of the scene."""
    scene = scene.replace("<", "\\u003c")
    return (
        '<!doctype html><meta charset="utf-8">'
        "<style>body{margin:0}.rayman{border-radius:0!important}.rm-bar{display:none!important}"
        "</style>"
        f'<script src="{RAYMAN_EMBED_URL}" defer></script>'
        f'<div class="rayman" data-height="{HEIGHT_PX}">'
        f'<script type="application/json">{scene}</script></div>'
    )


def main() -> None:
    chrome = sys.argv[1] if len(sys.argv) > 1 else CHROME
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "scene.html"
        for scene_path in sorted(LESSONS_FOLDER.glob("*/*.json")):
            page.write_text(picture_page(scene_path.read_text("utf-8")), encoding="utf-8")
            picture = scene_path.with_suffix(".png")
            subprocess.run(
                [
                    chrome,
                    "--headless=new",
                    "--hide-scrollbars",
                    f"--user-data-dir={Path(folder) / 'profile'}",
                    f"--window-size={WIDTH_PX},{HEIGHT_PX}",
                    f"--virtual-time-budget={LOAD_BUDGET_MS}",
                    f"--screenshot={picture}",
                    page.as_uri(),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            print(f"Wrote {picture}")


if __name__ == "__main__":
    main()
