"""Analyse > iPython console: the layout, the keys, and a script driving the window from the prompt."""

import time

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool

REPLY_TIMEOUT_S = 90.0  # the first command waits for the kernel to import Optiland


def process_until(application, condition, timeout_s=REPLY_TIMEOUT_S) -> bool:
    """Run the event loop until ``condition()`` is true; False if it never is."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        application.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def run_at_prompt(application, console, code: str) -> str:
    """Run ``code`` at the prompt and return the console's text once the next prompt shows."""
    prompts_before = console._prompt_pos
    console.execute(code)
    finished = process_until(
        application, lambda: not console._executing and console._prompt_pos > prompts_before
    )
    text = console._control.toPlainText()
    assert finished, text
    return text


def test_the_prompt_drives_the_window_and_leaving_restores_it(application):
    """Show the prompt, loop over a distance from it recording the Strehl ratio, plot it, then
    hide the prompt again."""
    window = MainWindow()
    window.resize(1400, 900)
    window.show()
    application.processEvents()
    side_view = window.side_view
    z_range_before, width_before = side_view.fitted_z_range, side_view.width()
    try:
        window.ipython.action.trigger()
        console = window.ipython.console
        assert console is not None, window.statusBar().currentMessage()
        application.processEvents()

        # The prompt takes about a third of the row, and the axis ends just past the image.
        share = console.width() / window.ipython.row.width()
        assert 0.33 < share < 0.37
        image_z = window.model.state.image_z
        assert image_z < side_view.fitted_z_range[1] < 1.1 * image_z

        assert process_until(application, lambda: "In [1]:" in console._control.toPlainText())
        text = run_at_prompt(
            application,
            console,
            "strehl = []\n"
            "for z_mm in (100.0, 110.0, 120.0):\n"
            "    rc.move_element(0, front_z_mm=z_mm)\n"
            "    rc.autofocus()\n"
            "    strehl.append(rc.psf().strehl)\n"
            "line, = plt.plot(strehl)\n"
            "plt.show()\n"
            "print('points', len(strehl), all(0 < value <= 1 for value in strehl))",
        )
        assert "points 3 True" in text, text
        assert "Error" not in text, text
        assert window.model.state.elements[0].z == 120.0

        # Keys typed at the prompt stay there; the shortcut still closes it.
        console.focus_prompt()
        window.activateWindow()
        tool_before = window.tool_palette.tool_actions[Tool.MOVE].isChecked()
        QTest.keyClicks(console._control, "l")
        assert window.tool_palette.tool_actions[Tool.MOVE].isChecked() == tool_before
        assert console._control.toPlainText().endswith("l")

        shortcut_modifiers = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        QTest.keyClick(console._control, Qt.Key.Key_I, shortcut_modifiers)
        application.processEvents()
        assert not window.ipython.is_shown()
        assert side_view.width() == width_before
        assert side_view.fitted_z_range == z_range_before

        # The same prompt, with its variables, comes back.
        window.ipython.action.trigger()
        assert window.ipython.console is console
        assert "again 3" in run_at_prompt(application, console, "print('again', len(strehl))")
    finally:
        window.ipython.stop()
    assert window.ipython.console is None and not side_view.fit_closely
