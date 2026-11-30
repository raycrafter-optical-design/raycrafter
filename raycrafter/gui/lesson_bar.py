"""The strip across the window while a lesson is played: which step is on the bench, and the
button that switches to the lesson's page in the web browser."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget


class LessonBar(QFrame):
    """Hidden until a lesson starts (``show_step``).

    Attributes
    ----------
    switch_button : QPushButton
        "Switch to lesson"; its ``clicked`` signal is the caller's to connect.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("lessonBar")  # styled in raycrafter.gui.style
        self.label = QLabel()
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.switch_button = QPushButton("Switch to lesson")
        self.switch_button.setObjectName("switchToLessonButton")
        self.switch_button.setToolTip("Go back to the lesson's page in your web browser")
        self.switch_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the bench
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 6, 4)
        layout.addWidget(self.label, stretch=1)
        layout.addWidget(self.switch_button)
        self.hide()

    def show_step(self, lesson_title: str, number: int, count: int, step_title: str) -> None:
        """Say which step of which lesson is on the bench, and show the bar."""
        self.label.setText(f"{lesson_title}  ·  Step {number} of {count}: {step_title}")
        self.show()
