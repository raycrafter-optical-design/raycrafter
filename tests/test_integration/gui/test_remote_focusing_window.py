"""GUI test: moving the mirror of a remote focusing bench by typing the gap in front of it (#603)."""

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from raycrafter.core.state import PlacedMirror
from raycrafter.gui.main_window import MainWindow
from tests.remote_focus_benches import asphere_model

from .helpers import click_gap_label


def test_typing_the_gap_in_front_of_the_mirror_moves_the_focus(application):
    window = MainWindow(asphere_model())
    window.show()
    application.processEvents()
    elements = window.model.state.elements
    mirror_index = next(i for i, each in enumerate(elements) if isinstance(each, PlacedMirror))
    labels = window.side_view.gap_dimensions.labels
    assert labels[mirror_index - 1].toPlainText() == "0.70 mm"

    window.lock_focus_button.click()
    application.processEvents()
    click_gap_label(window, mirror_index - 1)
    editor = window.side_view.gap_editor
    editor.selectAll()
    QTest.keyClicks(editor, "0.6")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    application.processEvents()
    window.recompute_and_redraw()  # the redraw that the edit asked for, without the wait

    elements = window.model.state.elements
    assert elements[mirror_index].z - elements[mirror_index - 1].back_z == pytest.approx(0.6)
    assert window.model.state.image_z - elements[-1].back_z == pytest.approx(0.886, abs=0.005)
    window.close()
