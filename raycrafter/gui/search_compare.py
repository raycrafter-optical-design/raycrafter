"""The page of the search window that compares the designs found (#593): the strip, the list and the one
chosen (``ComparePage``), and what was searched, folded away (``SearchedPanel``). The window
(``search_window``) goes from page to page, and opens the designs.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core.report_in_use import report_in_use
from raycrafter.core.search_report import SearchReport
from raycrafter.gui.own_designs import JudgingLine, OwnDesignButton
from raycrafter.gui.result_files import SaveButton
from raycrafter.gui.search_detail import DesignPane, words_label
from raycrafter.gui.search_list import CountStrip, DesignList, ScaleHeading
from raycrafter.gui.search_uses import UseChooser
from raycrafter.gui.style import check_box

ENDED_EARLY = "You ended the search early: there may be better designs."
COMPARE_BUTTON_PX = 120  # wide enough for what it says meanwhile, so that nothing moves
COMPARE_TIP = "Show the ticked designs side by side in the web browser"
TOO_FEW_TIP = "Tick two designs or more to compare them"


class SearchedPanel(QFrame):
    """What was searched and what was left out: folded away, it opens over the list's foot."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("searchedPanel")
        self.words = words_label()
        self.words.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        scroller = QScrollArea()
        scroller.setObjectName("searchScroller")
        scroller.setWidgetResizable(True)
        scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroller.setWidget(self.words)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 8, 12)
        layout.addWidget(scroller)
        self.hide()

    def height_for(self, width: int) -> int:
        """As high as its sentences need at this width."""
        return self.words.heightForWidth(width - 44) + 34

    def show_report(self, report: SearchReport) -> None:
        """Take the sentences of this report."""
        parts = []
        if report.stopped:
            parts.append(f"<p><b>{ENDED_EARLY}</b></p>")
        for heading, lines in (("Searched", report.searched), ("Left out", report.left_out)):
            if lines:
                items = "".join(f'<p style="margin: 3px 0px 0px 0px;">{line}</p>' for line in lines)
                parts.append(f'<p style="margin: 6px 0px 0px 0px;"><b>{heading}</b></p>{items}')
        self.words.setText("".join(parts))


class ComparePage(QWidget):
    """The designs side by side: the strip, the list, and the one chosen."""

    look_closer = pyqtSignal()
    open_wanted = pyqtSignal()
    compare_wanted = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.whole: SearchReport | None = None  # as the search gave it
        self.report: SearchReport | None = None  # for the use of the wavelengths that is chosen
        self.uses = UseChooser()
        self.summary = words_label()
        self.strip = CountStrip()
        self.designs = DesignList()
        self.heading = ScaleHeading(self.designs)
        self.only_fixed = check_box("Only designs that are as sharp with a fixed scanner")
        self.only_fixed.setToolTip("Leave out those that need the scanner centred in x and y")
        self.only_fixed.toggled.connect(self.designs.show_only_fixed)
        self.order_words = words_label("hintLabel")
        self.pane = DesignPane()
        self.compare_button = QPushButton("Compare")
        self.compare_button.setAutoDefault(False)
        self.compare_button.setFixedWidth(COMPARE_BUTTON_PX)
        self.own_button = OwnDesignButton()
        self.judging_line = JudgingLine()
        self.save_button = SaveButton()
        self.save_button.setFixedWidth(COMPARE_BUTTON_PX)
        self.comparing = ""  # what the button says while a comparison is on its way

        under = QHBoxLayout()
        under.setSpacing(10)
        under.addWidget(self.order_words, 1)
        under.addWidget(self.compare_button, 0, Qt.AlignmentFlag.AlignTop)

        left = QVBoxLayout()
        left.setSpacing(3)
        left.addWidget(self.only_fixed)
        left.addWidget(self.heading)
        left.addWidget(self.designs, 1)
        left.addLayout(under)
        own = QHBoxLayout()
        own.setSpacing(10)
        own.addWidget(self.own_button)
        own.addWidget(self.judging_line, 1)
        own.addWidget(self.save_button)
        left.addLayout(own)
        body = QHBoxLayout()
        body.setSpacing(16)
        body.addLayout(left, 12)
        body.addWidget(self.pane, 9)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self.uses)
        layout.addWidget(self.summary)
        layout.addWidget(self.strip)
        layout.addLayout(body, 1)

        self.uses.use_changed.connect(self._use_changed)
        self.strip.design_chosen.connect(self.designs.choose)
        self.designs.design_chosen.connect(self._show_design)
        self.designs.design_opened.connect(lambda _key: self.look_closer.emit())
        self.pane.look_closer.connect(self.look_closer)
        self.pane.open_wanted.connect(self.open_wanted)
        self.compare_button.clicked.connect(self.compare_wanted)
        self.designs.ticks_changed.connect(self._show_compare_button)
        self._show_compare_button()

    def set_comparing(self, button_text: str | None) -> None:
        """Say on the button how far the comparison is; None once it is over."""
        self.comparing = button_text or ""
        self._show_compare_button()

    def _show_compare_button(self) -> None:
        enough = len(self.designs.ticked_keys) >= 2
        self.compare_button.setText(self.comparing or "Compare")
        self.compare_button.setEnabled(enough and not self.comparing)
        self.compare_button.setToolTip(COMPARE_TIP if enough else TOO_FEW_TIP)
        self.save_button.ticked.setEnabled(bool(self.designs.ticked_keys))

    def show_report(self, report: SearchReport) -> None:
        """Compare the designs of this report."""
        self.whole = report
        self.uses.show_report(report)
        self._show(report)

    def _use_changed(self) -> None:
        """Rank the designs for the use that is chosen now; the same one stays chosen, and so do the
        ticks."""
        if self.whole is None:
            return
        chosen, ticked = self.designs.chosen_key, self.designs.ticked_keys
        self._show(report_in_use(self.whole, self.uses.use))
        self.designs.tick(ticked)
        if chosen:
            self.designs.choose(chosen)

    def _show(self, report: SearchReport) -> None:
        self.report = report
        self.heading.show_measure(report.measure)
        summary = report.summary if report.designs else report.why_nothing
        self.summary.setText(summary)
        self.summary.setVisible(bool(summary))
        self.strip.show_report(report)
        measure = report.measure
        mark = (
            ""
            if measure.limit is None
            else f"Best possible collection result: {measure.text(measure.limit)} (the dotted line)."
        )
        early = ENDED_EARLY if report.stopped else ""
        self.order_words.setText(
            " ".join(words for words in (early, mark, report.order_words) if words)
        )
        self._show_filter(report)
        self.designs.show_report(report)
        self._show_compare_button()

    def update_report(self, report: SearchReport) -> None:
        """Take the report with one more design of the user's: nothing else changes."""
        self.whole = report
        if not self.uses.uses:  # its designs may be the first with figures for each use
            self.uses.show_report(report)
        report = report_in_use(report, self.uses.use)
        self.report = report
        self._show_filter(report)
        self.designs.update_report(report)
        self._show_compare_button()

    def _show_filter(self, report: SearchReport) -> None:
        """Offer to leave out the designs that need a movable scanner, where some do and some do not."""
        needs = {each.scanner.needs_centring for each in report.everything if each.scanner}
        self.only_fixed.setVisible(len(needs) == 2)
        if len(needs) < 2:
            self.only_fixed.setChecked(False)

    def _show_design(self, key: str) -> None:
        design = self.report.find(key) if self.report is not None else None
        if self.report is not None and design is not None:
            self.pane.show_design(self.report, design)
            self.pane.uses.show_design(design, self.uses.use)
            self.strip.mark(key)
