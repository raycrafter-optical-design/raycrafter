"""What stands over every page of the search window (``raycrafter.gui.search_window``, #593): the four
steps, and the bar of a search that goes on, or has ended, while another page shows."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from raycrafter import palette

STEPS = ("What to build", "Values", "Search", "Compare")
CHOOSE, VALUES, SEARCHING, COMPARE = range(4)


class StepTrail(QWidget):
    """The four steps, the one in hand in ink; one that was passed can be clicked to go back.

    Signals
    -------
    step_wanted(int)
    """

    step_wanted = pyqtSignal(int)
    DOT_PX = 20

    def __init__(self) -> None:
        super().__init__()
        self.step = CHOOSE
        self.buttons: list[QPushButton] = []
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        for number, name in enumerate(STEPS):
            if number:
                row.addWidget(_Dash())
            button = QPushButton(f"{number + 1}  {name}")
            button.setObjectName("stepButton")
            button.setAutoDefault(False)
            button.clicked.connect(lambda _checked, step=number: self.step_wanted.emit(step))
            row.addWidget(button)
            self.buttons.append(button)

    def show_step(self, step: int, open_steps: set[int]) -> None:
        """Mark the step in hand; those in ``open_steps`` can be gone to."""
        self.step = step
        for number, button in enumerate(self.buttons):
            button.setProperty("now", number == step)
            button.setEnabled(number in open_steps and number != step)
            style = button.style()
            assert style is not None
            style.unpolish(button)
            style.polish(button)


class _Dash(QWidget):
    """The short line from one step to the next."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(16, 20)

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """A fine line."""
        painter = QPainter(self)
        painter.setPen(QPen(QColor(palette.BORDER), 1.0))
        painter.drawLine(QPointF(1, 10), QPointF(15, 10))
        painter.end()


class RunningBar(QFrame):
    """A line that stands over every other page while a search goes on, and once it has ended, so
    that nobody loses it.

    Signals
    -------
    wanted()
        Its button was pressed: go to that search.
    """

    wanted = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("searchPaper")
        self.words = QLabel()
        self.button = QPushButton("Show")
        self.button.setObjectName("slimButton")
        self.button.setAutoDefault(False)
        self.button.clicked.connect(self.wanted)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 5, 6, 5)
        row.addWidget(self.words, 1)
        row.addWidget(self.button)
        self.hide()

    def say(self, name: str, words: str, button: str) -> None:
        """What the search of that name does, and what the button is called."""
        self.words.setText(f"{name}: {words}")
        self.button.setText(button)
