"""What a plot shows when its analysis went wrong: why, in place of the curves it had (#517).

The curves drawn last are of an earlier design, so they are covered rather than left to be read
as this one's. Used by ``AnalysisTabControl.update_panel``.
"""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import QLabel, QWidget

from raycrafter import palette
from raycrafter.gui.safety_net import reason_in_words


class FailureCover(QLabel):
    """A sheet of paper over one plot, saying why there is no result. It fills the plot and is
    in no layout, so it moves nothing."""

    def __init__(self, plot: QWidget) -> None:
        super().__init__(plot)
        self.setObjectName("failureCover")
        self.setStyleSheet(
            f"QLabel#failureCover {{ background: {palette.PAPER}; color: {palette.TEXT}; }}"
        )
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMargin(12)
        self.setGeometry(plot.rect())
        plot.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802  (Qt's name)
        """Follow the plot's size."""
        if event.type() == QEvent.Type.Resize and isinstance(watched, QWidget):
            self.setGeometry(watched.rect())
        return super().eventFilter(watched, event)


class FailureCovers:
    """The covers of the main window's plots, each made when its plot first fails."""

    def __init__(self) -> None:
        self._covers: dict[QWidget, list[FailureCover]] = {}

    def show_outcome(self, panel: QWidget, error: Exception | None) -> None:
        """Cover the plots of ``panel`` with the reason its update failed, or uncover them if
        it did not (``error`` None). The panel's own controls stay in reach."""
        covers = self._covers.get(panel, [])
        if error is None:
            for cover in covers:
                cover.hide()
            return
        if not covers:
            is_plot = isinstance(panel, pg.GraphicsView)
            plots = [panel] if is_plot else panel.findChildren(pg.GraphicsView)
            covers = self._covers[panel] = [FailureCover(plot) for plot in plots or [panel]]
        for cover in covers:
            cover.setText(f"No result: {reason_in_words(error)}")
            cover.show()
            cover.raise_()
