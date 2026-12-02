"""The note in the status bar that an agent's analysis is running (#127).

Such an analysis runs in another process (``raycrafter.control.tool_process``), so the window
stays usable and would otherwise give no sign of it.
"""

from __future__ import annotations

import time

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QWidget

SHOW_DELAY_MS = 400  # a quicker analysis is not worth a flash in the status bar
TICK_MS = 200  # how often the seconds shown are brought up to date
BUSY_BAR_WIDTH_PX = 80


class AgentActivity(QWidget):
    """A moving bar and a line naming the analysis and how long it has run. Hidden while
    nothing runs, and for the first moment of an analysis."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._running: list[tuple[str, float]] = []  # (tool name, start time), oldest first

        self.label = QLabel()
        busy_bar = QProgressBar()
        busy_bar.setObjectName("agentBusyBar")  # coloured in the style sheet
        busy_bar.setRange(0, 0)  # no end known: the bar just moves
        busy_bar.setTextVisible(False)
        busy_bar.setFixedWidth(BUSY_BAR_WIDTH_PX)
        self.setToolTip(
            "An agent or script is running an analysis on a copy of the design. You can carry "
            "on working: changes made meanwhile are not part of its result."
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.addWidget(self.label)
        layout.addWidget(busy_bar)

        self.show_delay = QTimer(self)
        self.show_delay.setSingleShot(True)
        self.show_delay.timeout.connect(self.show)
        self.tick = QTimer(self)
        self.tick.timeout.connect(self._update_text)
        self.hide()

    @property
    def is_busy(self) -> bool:
        """True while an analysis is running."""
        return bool(self._running)

    def started(self, tool_name: str) -> None:
        """Note that an analysis has begun."""
        if not self._running:
            self.show_delay.start(SHOW_DELAY_MS)
            self.tick.start(TICK_MS)
        self._running.append((tool_name, time.monotonic()))
        self._update_text()

    def finished(self, tool_name: str) -> None:
        """Note that an analysis has ended; hide once none is left."""
        for index, (name, _started) in enumerate(self._running):
            if name == tool_name:
                del self._running[index]
                break
        if self._running:
            self._update_text()
            return
        self.show_delay.stop()
        self.tick.stop()
        self.hide()

    def _update_text(self) -> None:
        tool_name, started = self._running[0]
        waiting = len(self._running) - 1
        more = f", {waiting} more waiting" if waiting else ""
        self.label.setText(
            f"Agent is running {tool_name} ({time.monotonic() - started:.0f} s{more})"
        )
