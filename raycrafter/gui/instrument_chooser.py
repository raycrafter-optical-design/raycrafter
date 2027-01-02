"""The window that lists the instruments a kind offers (``InstrumentKind.presets``, #605): their
names on the left, and on the right what the chosen one shows, a drawing of it, a few numbers
and the paper it comes from.

It has the look of ``published_instrument_dialog``. OK puts the chosen one on the bench
(``gui.instrument_actions``); Cancel changes nothing.
"""

from __future__ import annotations

from html import escape

from PyQt6.QtCore import QPointF, QRectF, Qt, QUrl
from PyQt6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.instrument_kinds import InstrumentKind, InstrumentPreset
from raycrafter.gui.published_instrument_dialog import TITLE_SIZE_PX, link_text
from raycrafter.gui.scrolling_dialog import ScrollingDialog
from raycrafter.gui.style import section_label, serif_family

DETAIL_WIDTH_PX = 500
LIST_WIDTH_PX = 236
CAPTION_GAP_PX = 6.0  # between the names of two parts side by side
SKETCH_HEIGHT_PX = 122
SHOWS_LINES, PAPER_LINES, CHECK_LINES = 4, 7, 3
CAPTIONS = {
    "mirror": "moving\nmirror",
    "cube": "polarising\ncube",
    "scanners": "scanners",
    "sample": "sample",
    "objective": "objective",
}


class InstrumentSketch(QWidget):
    """An instrument in a row, from its moving mirror to the sample (``InstrumentPreset.sketch``):
    not to scale."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: tuple[str, ...] = ()
        self.setFixedSize(DETAIL_WIDTH_PX, SKETCH_HEIGHT_PX)

    def show_parts(self, parts: tuple[str, ...]) -> None:
        """Draw these."""
        self.parts = parts
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt's name)
        """The light first, then the parts over it, then their names."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(palette.BORDER), 1))
        painter.setBrush(QColor(palette.PAPER))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 7, 7)
        if len(self.parts) < 2:
            return
        middle_y, side = 0.42 * self.height(), 30.0
        step = (self.width() - 2 * side) / (len(self.parts) - 1)
        places = [QPointF(side + step * number, middle_y) for number in range(len(self.parts))]
        self._draw_light(painter, places)
        for part, place in zip(self.parts, places, strict=True):
            self._draw_part(painter, part, place)
        font = QFont(serif_family())
        font.setPixelSize(12)
        painter.setFont(font)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        flags = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
        last_right = 0.0
        for part, place in zip(self.parts, places, strict=True):
            room = QRectF(place.x() - 40, middle_y + 27, 80, 34)
            words = CAPTIONS.get(part, "")
            taken = painter.boundingRect(room, flags, words)
            if words:  # beside a neighbour's words, not against them
                moved = max(last_right + CAPTION_GAP_PX - taken.left(), 0.0)
                last_right = taken.right() + moved
                painter.drawText(room.translated(moved, 0.0), flags, words)

    def _half_width(self, part: str) -> float:
        """How wide the light is at a part: nothing where it is in focus."""
        return {"mirror": 0.0, "sample": 0.0, "cube": 5.0, "scanners": 5.0}.get(part, 9.0)

    def _draw_light(self, painter: QPainter, places: list[QPointF]) -> None:
        upper = [
            QPointF(place.x(), place.y() - self._half_width(part))
            for part, place in zip(self.parts, places, strict=True)
        ]
        lower = [
            QPointF(place.x(), place.y() + self._half_width(part))
            for part, place in zip(self.parts, places, strict=True)
        ]
        light = QColor(palette.RAY)
        light.setAlpha(90)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(light)
        painter.drawPolygon(QPolygonF([*upper, *reversed(lower)]))

    def _draw_part(self, painter: QPainter, part: str, place: QPointF) -> None:
        x, y = place.x(), place.y()
        glass = QColor(palette.LENS)
        glass.setAlpha(70)
        painter.setPen(QPen(QColor(palette.LENS), 1.3))
        painter.setBrush(glass)
        if part == "lens":
            shape = QPainterPath(QPointF(x, y - 20))
            shape.quadTo(QPointF(x + 8, y), QPointF(x, y + 20))
            shape.quadTo(QPointF(x - 8, y), QPointF(x, y - 20))
            painter.drawPath(shape)
        elif part == "cube":
            painter.drawRect(QRectF(x - 11, y - 11, 22, 22))
            painter.drawLine(QPointF(x - 11, y + 11), QPointF(x + 11, y - 11))
        elif part == "objective":
            painter.setPen(QPen(QColor(palette.TEXT_SECONDARY), 1.2))
            painter.setBrush(QColor(palette.PANEL))
            # Its narrow end is towards the focus, which is on the side of the nearer end of the row
            out = -1.0 if x < 0.5 * self.width() else 1.0
            outline = ((-9, -17), (5, -17), (11, -8), (11, 8), (5, 17), (-9, 17))
            painter.drawPolygon(QPolygonF([QPointF(x + out * u, y + v) for u, v in outline]))
        elif part in ("mirror", "sample"):
            colour = palette.FOLD_MIRROR if part == "mirror" else palette.IMAGE
            painter.setPen(QPen(QColor(colour), 3.0))
            painter.drawLine(QPointF(x, y - 14), QPointF(x, y + 14))
            if part == "mirror":  # which way it moves
                painter.setPen(QPen(QColor(palette.KEY_PLANE), 1.3))
                painter.drawLine(QPointF(x - 9, y - 22), QPointF(x + 9, y - 22))
                for end in (-1.0, 1.0):
                    for wing in (-3.0, 3.0):
                        tip = QPointF(x + 9 * end, y - 22)
                        painter.drawLine(tip, QPointF(x + 5 * end, y - 22 + wing))
        elif part == "scanners":
            painter.setPen(QPen(QColor(palette.FOLD_MIRROR), 2.4))
            for shift in (-5.0, 5.0):
                painter.drawLine(QPointF(x + shift - 5, y + 10), QPointF(x + shift + 5, y - 10))


class InstrumentChooser(ScrollingDialog):
    """The list, with OK and Cancel.

    Parameters
    ----------
    parent : QWidget or None
        The window it belongs to.
    kind : InstrumentKind
        A kind with ``presets``.
    chosen : int
        Which is chosen at first.
    """

    def __init__(self, parent: QWidget | None, kind: InstrumentKind, chosen: int = 0) -> None:
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle(kind.title)
        self.list = QListWidget()
        self.list.setFixedWidth(LIST_WIDTH_PX)
        self.list.setSpacing(3)
        for preset in kind.presets:
            self.list.addItem(preset.title)
        self.name_label = section_label("", TITLE_SIZE_PX)
        # Large print: with wide text the longest name is wider than the column (#640)
        self.name_label.setFixedWidth(self._widest_name_px())
        self.sketch = InstrumentSketch()
        self.shows_label = self._text(SHOWS_LINES)
        self.facts_label = self._text(max(len(preset.facts) for preset in kind.presets))
        self.paper_label = self._text(PAPER_LINES)
        self.check_heading = section_label("Checked against Zemax")
        self.check_label = self._text(CHECK_LINES)
        for label in (self.paper_label, self.check_label):
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            label.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        details = QVBoxLayout()
        details.setSpacing(8)
        details.addWidget(self.name_label)
        details.addWidget(self.sketch)
        details.addWidget(self.shows_label)
        details.addWidget(self.facts_label)
        details.addWidget(section_label("Paper"))
        details.addWidget(self.paper_label)
        details.addWidget(self.check_heading)
        details.addWidget(self.check_label)
        details.addStretch()
        columns = QHBoxLayout()
        columns.setSpacing(22)
        columns.addWidget(self.list)
        columns.addLayout(details)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.lay_out(columns, self.buttons, (22, 18, 22, 16), spacing=12)
        self.list.currentRowChanged.connect(self._show)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        self.list.setCurrentRow(chosen)

    def _widest_name_px(self) -> int:
        """Room for any name, so that choosing one never changes the dialog's width."""
        self.name_label.ensurePolished()  # its own font
        widest_px = DETAIL_WIDTH_PX
        for preset in self.kind.presets:
            self.name_label.setText(preset.title)
            widest_px = max(widest_px, self.name_label.sizeHint().width())
        return widest_px

    def _text(self, lines: int) -> QLabel:
        """A paragraph with room for so many lines, so that nothing moves with the choice."""
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        label.setFixedWidth(DETAIL_WIDTH_PX)
        label.setFixedHeight(lines * (label.fontMetrics().lineSpacing() + 1) + 4)
        return label

    @property
    def preset(self) -> InstrumentPreset:
        """The one chosen."""
        return self.kind.presets[self.list.currentRow()]

    def _show(self, _row: int) -> None:
        preset = self.preset
        self.name_label.setText(preset.title)
        self.sketch.show_parts(preset.sketch)
        self.shows_label.setText(escape(preset.shows))
        rows = "".join(
            f'<tr><td style="padding-right: 14px; color: {palette.TEXT_SECONDARY};">{escape(name)}'
            f"</td><td>{escape(value)}</td></tr>"
            for name, value in preset.facts
        )
        self.facts_label.setText(f'<table cellspacing="0" cellpadding="0">{rows}</table>')
        paper = preset.publication
        checked = paper is not None and bool(paper.validation)
        self.check_heading.setText("Checked against Zemax" if checked else "")
        self.check_label.setText("")
        if paper is None:
            self.paper_label.setText("")
            return
        if checked:
            link = link_text(paper.validation_url, "See the comparison")
            self.check_label.setText(f"{escape(paper.validation_text)} {link}")
        title, authors, journal = map(escape, (paper.paper_title, paper.authors, paper.journal))
        address = link_text(paper.url, paper.url.removeprefix("https://"))
        self.paper_label.setText(f"<i>{title}</i><br>{authors}<br>{journal}<br>{address}")
