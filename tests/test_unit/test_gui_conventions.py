"""Rules the GUI's source code keeps (CLAUDE.md "GUI conventions"). Nothing is run."""

import re
from pathlib import Path

GUI = Path(__file__).resolve().parents[2] / "raycrafter" / "gui"


def test_every_drop_down_opens_with_the_current_choice_at_the_top():
    """So each one is a ``CurrentFirstComboBox``, never a plain ``QComboBox``."""
    plain = [
        path.name
        for path in sorted(GUI.rglob("*.py"))
        if re.search(r"\bQComboBox\(", path.read_text(encoding="utf-8"))
        and path.name != "current_first_combo.py"
    ]
    assert not plain, f"Use CurrentFirstComboBox rather than QComboBox in: {', '.join(plain)}"
