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


def test_every_legend_is_made_with_a_tight_border():
    """``style.add_legend`` trims pyqtgraph's wide padding (visual_design_templates.md)."""
    gui = Path(__file__).parents[2] / "raycrafter" / "gui"
    offenders = [
        path.name
        for path in gui.glob("*.py")
        if path.name != "style.py" and ".addLegend(" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_check_boxes_are_made_by_the_helper_that_leaves_room_for_their_text():
    """On macOS a plain ``QCheckBox`` in a layout loses its last letter (``style.check_box``)."""
    plain = [
        path.name
        for path in sorted(GUI.rglob("*.py"))
        if path.name != "style.py" and "QCheckBox(" in path.read_text(encoding="utf-8")
    ]
    assert not plain, f"Use style.check_box rather than QCheckBox in: {', '.join(plain)}"
