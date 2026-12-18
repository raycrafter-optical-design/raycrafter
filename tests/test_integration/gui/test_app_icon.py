"""GUI tests: the app icon, set as soon as Qt starts so the macOS Dock shows it from the start."""

import subprocess
import sys

from raycrafter.gui import app_icon


def test_the_app_logo_ships_with_the_package():
    assert app_icon.APP_LOGO.is_file()


def test_the_app_icon_is_the_logo_at_full_size(application):
    icon = app_icon.make_app_icon()
    assert not icon.isNull()
    assert icon.availableSizes()[0].width() == 512


def test_the_icon_module_needs_none_of_the_slow_imports():
    """``app.main`` sets the icon before pyqtgraph and Optiland load: importing them here would
    bring back Python's plain icon in the Dock while they load."""
    check = (
        "import sys, raycrafter.gui.app_icon; "
        "print(sorted({'pyqtgraph', 'optiland', 'raycrafter.gui.style'} & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", check], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
