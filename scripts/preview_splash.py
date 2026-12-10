"""Show the start-up splash screen on its own for a few seconds, with changing messages.

uv run python scripts/preview_splash.py [seconds]
"""

from __future__ import annotations

import sys
import time

from PyQt6.QtWidgets import QApplication


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    app = QApplication(sys.argv)
    import raycrafter
    from raycrafter.gui.splash import StartupProgress

    progress = StartupProgress(raycrafter.__version__)
    progress.show()
    steps = [
        "Loading the GUI toolkit (Qt)...",
        "Loading the optics library (Optiland)...",
        "Ready.",
    ]
    for step in steps:
        progress.message(step)
        end = time.monotonic() + seconds / len(steps)
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)
    progress.splash.close()


if __name__ == "__main__":
    main()
