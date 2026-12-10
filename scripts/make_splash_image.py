"""Regenerate ``raycrafter/gui/assets/splash_bench.png``: a picture of the default bench.

The start-up splash screen (``raycrafter.gui.splash``) is drawn over this picture. Run it again
when the window's look changes enough to show::

    QT_QPA_PLATFORM=offscreen uv run python scripts/make_splash_image.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

WINDOW_SIZE = (1400, 900)
PICTURE_WIDTH_PX = 1440  # twice the splash's width on screen, so that it is sharp at 2x
OUTPUT = Path(__file__).resolve().parents[1] / "raycrafter" / "gui" / "assets" / "splash_bench.png"
SETTLE_SECONDS = 6.0  # the slow plots (MTF, field curvature) are drawn after the window settles


def main() -> None:
    import raycrafter.core.model  # noqa: F401  (the slow import)
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.style import app_palette, force_light_colour_scheme

    app = QApplication(sys.argv)
    force_light_colour_scheme(app)
    app.setPalette(app_palette())
    window = MainWindow()
    window.resize(*WINDOW_SIZE)
    window.show()
    end = time.monotonic() + SETTLE_SECONDS
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)
    picture = window.grab().scaledToWidth(
        PICTURE_WIDTH_PX, Qt.TransformationMode.SmoothTransformation
    )
    picture.save(str(OUTPUT), "PNG")
    print(f"Wrote {OUTPUT} ({picture.width()}x{picture.height()})")


if __name__ == "__main__":
    main()
