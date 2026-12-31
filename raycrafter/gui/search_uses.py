"""How the wavelengths of a search are used: the choice above its designs, and a map of one design (#636).

``UseChooser``: one wavelength at a time, two together or all of them. The designs are ranked for what
it says, with no new search (``core.report_in_use``). ``UsesMap``: the Strehl ratio in practice of one
design with each wavelength alone (on the diagonal) and with every two in one focus.
"""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.report_in_use import figures_of, uses_known
from raycrafter.core.search_report import ReportedDesign, SearchReport
from raycrafter.core.searched_design import GOOD_STREHL
from raycrafter.core.wavelength_uses import Use
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import colour_with_alpha

ONE, TWO, ALL = "One wavelength at a time", "Two at the same time", "All at the same time"
LEFT_PX, TOP_PX, HEAD_PX = 42, 18, 16
CELL_PX, LEAST_CELL_PX = 20, 16
GOOD_ALPHA, CHOSEN_PX = 90, 2.0
MAP_WORDS = "In practice: each wavelength alone (on the diagonal), and every two in one focus"


class UseChooser(QWidget):
    """The choice, with the two wavelengths where two are used.

    Signals
    -------
    use_changed()
    """

    use_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.way = CurrentFirstComboBox()
        self.way.setToolTip("How the wavelengths are used")
        self.pair = (CurrentFirstComboBox(), CurrentFirstComboBox())
        self.plus = QLabel("+")
        label = QLabel("Ranked for")
        label.setObjectName("sliderLabel")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        for widget in (label, self.way, self.pair[0], self.plus, self.pair[1]):
            row.addWidget(widget)
        row.addStretch(1)
        for widget in (*self.pair, self.plus):  # they come and go, and nothing else moves
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
        for box, tip in zip(self.pair, ("The one wavelength", "The other wavelength"), strict=True):
            box.setToolTip(tip)
            box.currentIndexChanged.connect(self._changed)
        self.way.currentIndexChanged.connect(self._changed)
        self.uses: list[Use] = []

    def show_report(self, report: SearchReport) -> None:
        """Offer the uses that this report has figures for, one at a time first."""
        self.uses = uses_known(report)
        wavelengths = [use[0] for use in self.uses if len(use) == 1]
        ways = [ONE, TWO, *([ALL] if len(wavelengths) > 2 else [])]
        for box, words in (
            (self.way, ways),
            *((box, [f"{each:g} nm" for each in wavelengths]) for box in self.pair),
        ):
            box.blockSignals(True)
            box.clear()
            box.addItems(words)
            box.blockSignals(False)
        if wavelengths:
            self.pair[0].setCurrentIndex(0)
            self.pair[1].setCurrentIndex(len(wavelengths) - 1)
        self._show_pair()
        self.setVisible(bool(self.uses))

    @property
    def use(self) -> Use | None:
        """The wavelengths that share a focus; None for one at a time."""
        way = self.way.currentText()
        if not self.uses or way == ONE:
            return None
        if way == ALL:
            return self.uses[-1]
        singles = [use[0] for use in self.uses if len(use) == 1]
        return tuple(sorted({singles[box.currentIndex()] for box in self.pair}))

    def _show_pair(self) -> None:
        for widget in (*self.pair, self.plus):
            widget.setVisible(self.way.currentText() == TWO)

    def _changed(self) -> None:
        self._show_pair()
        self.use_changed.emit()


class UsesMap(QWidget):
    """The map of one design. Green: sharp; the figures are written in the cells."""

    def __init__(self) -> None:
        super().__init__()
        self.design: ReportedDesign | None = None
        self.use: Use | None = None
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setToolTip(MAP_WORDS)
        self.hide()

    def show_design(self, design: ReportedDesign, use: Use | None) -> None:
        """Paint this one, with the use that is chosen marked; hidden if it has no figures."""
        self.design, self.use = design, use
        self.setVisible(bool(design.uses))
        said = "; ".join(
            f"{' + '.join(f'{each:g}' for each in figures.wavelengths_nm)} nm {figures.value:.2f}"
            for figures in design.uses
            if len(figures.wavelengths_nm) < 3
        )
        self.setAccessibleName(f"{MAP_WORDS}: {said}")
        self.updateGeometry()
        self.update()

    @property
    def wavelengths_nm(self) -> list[float]:
        """Those of its rows and columns."""
        uses = self.design.uses if self.design is not None else ()
        return [each.wavelengths_nm[0] for each in uses if len(each.wavelengths_nm) == 1]

    def sizeHint(self) -> QSize:
        """A square cell for each two."""
        count = len(self.wavelengths_nm)
        return QSize(LEFT_PX + count * (CELL_PX + 14), HEAD_PX + TOP_PX + count * CELL_PX + 2)

    def minimumSizeHint(self) -> QSize:
        """As high, but narrower."""
        width = LEFT_PX + len(self.wavelengths_nm) * LEAST_CELL_PX
        return QSize(width, self.sizeHint().height())

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """Paint the lower half: the other would say the same again."""
        design, waves = self.design, self.wavelengths_nm
        if design is None or not waves:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = self.font()
        font.setPixelSize(10)
        painter.setFont(font)
        flags = Qt.AlignmentFlag
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        painter.drawText(
            QRectF(0, 0, self.width(), HEAD_PX), flags.AlignLeft, "Strehl ratio by wavelength (nm)"
        )
        across = min((self.width() - LEFT_PX) / len(waves), CELL_PX + 14.0)
        for column, wave in enumerate(waves):
            place = QRectF(LEFT_PX + column * across, HEAD_PX, across, TOP_PX)
            painter.setPen(QColor(palette.TEXT_SECONDARY))
            painter.drawText(place, flags.AlignCenter, f"{wave:g}")
        for row, wave in enumerate(waves):
            top = HEAD_PX + TOP_PX + row * CELL_PX
            painter.setPen(QColor(palette.TEXT_SECONDARY))
            place = QRectF(0, top, LEFT_PX - 6, CELL_PX)
            painter.drawText(place, flags.AlignRight | flags.AlignVCenter, f"{wave:g}")
            for column in range(row + 1):
                use = (wave,) if column == row else (waves[column], wave)
                figures = figures_of(design, use)
                if figures is None:
                    continue
                cell = QRectF(LEFT_PX + column * across, top, across, CELL_PX).adjusted(
                    1, 1, -1, -1
                )
                good = figures.value >= GOOD_STREHL
                ground = palette.IMAGE if good else palette.TOOL_RAY
                # The farther from the limit, the stronger
                share = min(abs(figures.value - GOOD_STREHL) / (0.2 if good else 0.5), 1.0)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(colour_with_alpha(ground, int(GOOD_ALPHA * (0.35 + 0.65 * share))))
                painter.drawRect(cell)
                if self.use is not None and use == self.use:
                    painter.setPen(QPen(QColor(palette.TEXT), CHOSEN_PX))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(cell)
                painter.setPen(QColor(palette.TEXT))
                painter.drawText(cell, flags.AlignCenter, f"{figures.value:.2f}")
        painter.end()
