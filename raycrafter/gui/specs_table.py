"""A table of what a maker states of a part: a muted name and its text, wrapped (the scanner drawer
and the drawer of wave plates, polarisers and cubes)."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QGridLayout, QLabel, QScrollArea, QWidget

from raycrafter import palette


class SpecsTable(QScrollArea):
    """The rows of one part, scrolled if they are many.

    Parameters
    ----------
    least_width_px : int
        The narrowest it gets.
    """

    def __init__(self, least_width_px: int) -> None:
        super().__init__()
        self.grid = QGridLayout()
        self.grid.setContentsMargins(6, 4, 6, 4)
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(5)
        self.grid.setColumnStretch(1, 1)
        holder = QWidget()
        holder_layout = QGridLayout(holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.addLayout(self.grid, 0, 0)
        holder_layout.setRowStretch(1, 1)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidget(holder)
        self.setStyleSheet(
            f"QScrollArea, QScrollArea > QWidget > QWidget {{ background: {palette.PAPER}; }}"
        )
        self.setMinimumWidth(least_width_px)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def show_rows(self, rows: list[tuple[str, str]]) -> None:
        """Show these (name, text) rows, the text in HTML, in place of the last."""
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().hide()  # it is deleted only later, and would show under the new
                item.widget().deleteLater()
        for row, (name, text) in enumerate(rows):
            name_label = QLabel(name)
            name_label.setObjectName("sliderLabel")  # the muted label beside a control
            name_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            value_label = QLabel(text)
            value_label.setWordWrap(True)
            value_label.setTextFormat(Qt.TextFormat.RichText)
            self.grid.addWidget(name_label, row, 0, Qt.AlignmentFlag.AlignTop)
            self.grid.addWidget(value_label, row, 1, Qt.AlignmentFlag.AlignTop)
