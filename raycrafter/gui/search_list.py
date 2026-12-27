"""The designs a search found, one under the other, to be compared by eye (#593).

``DesignList`` shows a ``core.search_report.SearchReport``: each design has a row with its drawing,
all at one scale and starting at one line, its parts, and the report's one figure, as a dot on a
scale with the range it is likely to be in. Where that is what tolerancing suggests in practice, the
figures of the design itself stand before it, as rings on the scale. Designs that cannot be told
apart stand together under one heading and have no numbers, so that no order is pretended. What they
are compared with comes last.
``CountStrip`` above it gives the best with one lens, two, three and bought whole, on the same
scale.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QEvent, QModelIndex, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QEnterEvent,
    QFont,
    QFontMetrics,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
)
from PyQt6.QtWidgets import (
    QAbstractButton,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.search_report import (
    Measure,
    ReportedDesign,
    SearchReport,
    design_figures,
    practice_words,
)
from raycrafter.gui.design_drawing import common_scale, drawing_extent, paint_design
from raycrafter.gui.style import colour_with_alpha, serif_family

HEADING_PX = 25
SHORTEST_ROW_PX, TALLEST_ROW_PX = 40, 72
MARGIN_PX = 10
VALUE_PX = 64  # the figure itself, right of its scale
TWO_FIGURES_PX = 196  # the design's own, over what tolerancing suggests
RING_PX = 3.4
RING_KEY, DOT_KEY = "design", "in practice"
KEY_ROLE = Qt.ItemDataRole.UserRole
DRAWING_SHARE = 0.30
NARROW_PX = 560
SHORTEST_DRAWING_PX = 90
DOT = " \u00b7 "
CLOSE_SHARE = 0.25  # of the scale: designs within this much of the best are close behind it
CLOSE_IF_SURE = 0.1  # of the best figure, where the figures have no range
CLOSE_BEHIND, FURTHER_BEHIND = "Close behind", "Further behind"
NOT_JUDGED = "Not judged: the search was ended first"


def small_font(font: QFont) -> QFont:
    """A font for what stands second: two pixels smaller."""
    smaller = QFont(font)
    if font.pixelSize() > 0:
        smaller.setPixelSize(font.pixelSize() - 2)
    else:
        smaller.setPointSizeF(0.85 * font.pointSizeF())
    return smaller


def bold_font(font: QFont) -> QFont:
    """The font in bold."""
    bold = QFont(font)
    bold.setBold(True)
    return bold


def two_lines(design: ReportedDesign, width_px: float, metrics: QFontMetrics) -> tuple[str, str]:
    """A design in two lines: its part numbers, over both where they need it, then how long it is.
    Where one lens was swapped, that one and what it is."""
    length = next((fact.value for fact in design.facts if fact.name == "Length"), "")
    swapped = design.swapped
    if swapped is not None:
        turned = " (turned round)" if swapped.turned else ""
        words = (design.title, swapped.what, "" if design.title else swapped.maker)
        return swapped.part_number + turned, DOT.join(word for word in words if word)
    first, rest = [design.parts[0].part_number], [part.part_number for part in design.parts[1:]]
    while rest and metrics.horizontalAdvance(" + ".join([*first, rest[0]])) <= width_px:
        first.append(rest.pop(0))
    count = f"{design.lens_count} lens{'' if design.lens_count == 1 else 'es'}"
    if rest:
        second = [f"+ {' + '.join(rest)}", length]
    else:
        second = [design.title or count, length, "" if design.title else design.makers]
    return " + ".join(first), DOT.join(word for word in second if word)


def heading_of(design: ReportedDesign, report: SearchReport) -> str:
    """What a design stands under: the best ones, those close behind them, and the others."""
    if not design.tie_group:
        return "To compare with"
    if design.value is None:
        return NOT_JUDGED
    if design.tie_group == 1:
        count = sum(each.tie_group == 1 for each in report.designs)
        return "The best" if count == 1 else f"The best {count}: equally good"
    best, measure = report.designs[0].value, report.measure
    behind = math.inf if best is None else abs(design.value - best)
    if design.low is None:  # every figure is sure: those next to the best by their own size
        is_close = best is not None and behind <= CLOSE_IF_SURE * abs(best)
        return CLOSE_BEHIND if is_close else FURTHER_BEHIND
    is_close = behind <= CLOSE_SHARE * (measure.highest - measure.lowest)
    return CLOSE_BEHIND if design.tie_group == 2 and is_close else FURTHER_BEHIND


def paint_scale(
    painter: QPainter, box: QRectF, measure: Measure, design: ReportedDesign, strong: bool = True
) -> None:
    """A design's figure as a dot on the measure's scale, in the bar of its likely range. One off
    the scale's end is shown by an arrow there."""
    middle = box.center().y()
    span = measure.highest - measure.lowest

    def across(value: float) -> float:
        share = min(max((value - measure.lowest) / span, 0.0), 1.0)
        return box.left() + share * box.width()

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(palette.FAINT), 1.0))
    painter.drawLine(QPointF(box.left(), middle), QPointF(box.right(), middle))
    if measure.mark is not None:
        painter.setPen(QPen(QColor(palette.IMAGE), 1.2, Qt.PenStyle.DotLine))
        x = across(measure.mark)
        painter.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))
    colour = palette.ACCENT if strong else palette.TEXT_MUTED
    value = design.value
    if measure.in_practice:
        painter.setPen(QPen(QColor(colour), 1.3))
        painter.setBrush(QColor(palette.PAPER))
        for _where, figure in design.places:
            if measure.lowest <= figure <= measure.highest:
                painter.drawEllipse(QPointF(across(figure), middle), RING_PX, RING_PX)
    if value is None or not math.isfinite(value):
        painter.restore()
        return
    painter.setPen(Qt.PenStyle.NoPen)
    if value < measure.lowest or value > measure.highest:
        x, way = (box.left(), 1.0) if value < measure.lowest else (box.right(), -1.0)
        painter.setPen(
            QPen(QColor(colour), 2.0, cap=Qt.PenCapStyle.RoundCap, join=Qt.PenJoinStyle.RoundJoin)
        )
        painter.drawPolyline(
            [
                QPointF(x + 6 * way, middle - 4),
                QPointF(x + way, middle),
                QPointF(x + 6 * way, middle + 4),
            ]
        )
        painter.restore()
        return
    if design.low is not None and design.high is not None:
        painter.setBrush(colour_with_alpha(colour, 85))
        low, high = across(design.low), across(design.high)
        painter.drawRoundedRect(QRectF(low, middle - 4, max(high - low, 2.0), 8), 4, 4)
    painter.setBrush(QColor(colour))
    painter.drawEllipse(QPointF(across(value), middle), 4.2, 4.2)
    painter.restore()


class _Columns:
    """Where the columns of a row are. The drawings have at most ``DRAWING_SHARE`` of its width, and
    no more than the widest of them needs."""

    def __init__(self, row: QRectF, widest_px: float = math.inf, two_figures: bool = False) -> None:
        inside = row.adjusted(MARGIN_PX, 0, -MARGIN_PX, 0)
        is_narrow = inside.width() < NARROW_PX  # the part numbers then need more of it
        drawing = min((0.25 if is_narrow else DRAWING_SHARE) * inside.width(), widest_px)
        scale = (0.16 if is_narrow else 0.20) * inside.width()
        self.drawing = QRectF(inside.left(), row.top() + 4, drawing, row.height() - 8)
        value = VALUE_PX
        if two_figures:
            value, scale = TWO_FIGURES_PX, min(scale, 0.14 * inside.width())
        self.value = QRectF(inside.right() - value, row.top(), value, row.height())
        self.scale = QRectF(self.value.left() - scale - 4, row.top(), scale, row.height())
        left = self.drawing.right() + 14
        self.text = QRectF(left, row.top(), self.scale.left() - 14 - left, row.height())


class _Rows(QStyledItemDelegate):
    """Paints the rows of a ``DesignList``."""

    def __init__(self, designs: DesignList) -> None:
        super().__init__(designs)
        self.designs = designs

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        """A heading's height, or a design's."""
        height = self.designs.row_height if index.data(KEY_ROLE) else HEADING_PX
        return QSize(100, height)

    def paint(
        self, painter: QPainter | None, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """A heading in serif, or a design: drawing, parts, scale and figure."""
        assert painter is not None
        row = QRectF(option.rect)
        painter.save()
        key = index.data(KEY_ROLE)
        if not key:
            font = QFont(serif_family())
            font.setPixelSize(14)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor(palette.TEXT_SECONDARY))
            if index.row() > 0:
                painter.fillRect(
                    QRectF(row.left(), row.top(), row.width(), 1), QColor(palette.BORDER_SOFT)
                )
            painter.drawText(
                row.adjusted(MARGIN_PX, 4, -MARGIN_PX, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                index.data(Qt.ItemDataRole.DisplayRole),
            )
            painter.restore()
            return
        report = self.designs.report
        design = report.find(key) if report is not None else None
        if report is None or design is None:
            painter.restore()
            return
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        under_pointer = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if chosen:
            painter.fillRect(row, QColor(palette.TOOL_CHOSEN))
            painter.fillRect(
                QRectF(row.left(), row.top(), 4, row.height()), QColor(palette.TOOL_MARKER)
            )
        elif under_pointer:
            painter.fillRect(row, QColor(palette.ACCENT_TINT))
        columns = self.designs.columns(row)
        paint_design(
            painter, design.drawing, columns.drawing, self.designs.pixels_per_mm, centred=False
        )
        font = QFont(option.font)
        small = small_font(font)
        first, second = two_lines(design, columns.text.width(), QFontMetrics(font))
        above = columns.text.adjusted(0, 0.5 * row.height() - 17, 0, 0)
        above.setHeight(17)
        below = above.translated(0, 17)
        painter.setPen(QColor(palette.TEXT))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        name = metrics.elidedText(first, Qt.TextElideMode.ElideRight, int(columns.text.width()))
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        painter.drawText(above, left, name)
        painter.setFont(small)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        words = painter.fontMetrics().elidedText(
            second, Qt.TextElideMode.ElideRight, int(columns.text.width())
        )
        painter.drawText(below, left, words)
        paint_scale(
            painter,
            columns.scale.adjusted(0, 3, 0, -3),
            report.measure,
            design,
            bool(design.tie_group),
        )
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        practice = practice_words(report.measure, design)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        if practice:
            under = QRectF(columns.value.left(), below.top(), columns.value.width(), 17)
            painter.drawText(under, right, practice)
        painter.setFont(bold_font(font))
        painter.setPen(QColor(palette.TEXT))
        over = QRectF(columns.value.left(), above.top(), columns.value.width(), 17)
        painter.drawText(
            over if practice else columns.value,
            right,
            design_figures(report.measure, design, brief=True),
        )
        painter.restore()


class DesignList(QListWidget):
    """The rows (see the module docstring).

    Signals
    -------
    design_chosen(str)
        The key of the design now selected.
    design_opened(str)
        One was double-clicked, or Enter was pressed on it.
    laid_out()
        The columns may have moved.
    """

    laid_out = pyqtSignal()
    design_chosen = pyqtSignal(str)
    design_opened = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("designList")
        self.report: SearchReport | None = None
        self.row_height = SHORTEST_ROW_PX
        self.pixels_per_mm = 1.0
        self.widest_px = math.inf  # of the drawings, at that scale
        self.setItemDelegate(_Rows(self))
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.currentItemChanged.connect(self._current_changed)
        self.itemActivated.connect(self._activated)

    def columns(self, row: QRectF) -> _Columns:
        """Where the columns of this row are."""
        two_figures = self.report is not None and any(d.places for d in self.report.everything)
        return _Columns(row, self.widest_px, two_figures)

    def show_report(self, report: SearchReport) -> None:
        """List this report's designs, and select the first."""
        self.report = report
        self.clear()
        heading = ""
        for design in report.everything:
            if heading_of(design, report) != heading:
                heading = heading_of(design, report)
                self._add_heading(heading)
            item = QListWidgetItem()
            item.setData(KEY_ROLE, design.key)
            item.setData(
                Qt.ItemDataRole.AccessibleTextRole,
                ", ".join(
                    words
                    for words in (
                        design.name,
                        f"{report.measure.name} {design_figures(report.measure, design)}",
                        practice_words(report.measure, design),
                    )
                    if words
                ),
            )
            item.setToolTip(f"{design.name}\n{design.makers}")
            self.addItem(item)
        self._fit()
        if report.designs:
            self.choose(report.designs[0].key)
            self.scrollToTop()

    def _add_heading(self, text: str) -> None:
        heading = QListWidgetItem(text)
        heading.setFlags(Qt.ItemFlag.NoItemFlags)
        self.addItem(heading)

    def choose(self, key: str) -> None:
        """Select the design of that key."""
        for number in range(self.count()):
            item = self.item(number)
            if item is not None and item.data(KEY_ROLE) == key:
                self.setCurrentItem(item)
                if number == 1:
                    self.scrollToTop()  # with its heading
                else:
                    self.scrollToItem(item)
                return

    @property
    def chosen_key(self) -> str:
        """The key of the design selected; empty if there is none."""
        item = self.currentItem()
        return (item.data(KEY_ROLE) or "") if item is not None else ""

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """Share the height among the rows, and the width between drawings and words."""
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        """The rows as tall as fills the list, within reason, and one scale for every drawing. Where
        designs are nearly as high as long, as round a cube, the rows are taller for it."""
        if self.report is None or not self.count():
            return
        designs = self.report.everything
        viewport = self.viewport()
        assert viewport is not None
        room = viewport.height() - HEADING_PX * (self.count() - len(designs)) - 2
        extents = [drawing_extent(design.drawing) for design in designs]
        width = _Columns(QRectF(0, 0, viewport.width(), SHORTEST_ROW_PX)).drawing.width()
        widest = max(right - left for left, right, _bottom, _top in extents)
        tallest = max(top - bottom for _left, _right, bottom, top in extents)
        wanted = max(room // len(designs), SHORTEST_ROW_PX)
        if tallest > 0.5 * widest:
            wanted = max(wanted, int(width * tallest / widest) + 8)
        self.row_height = min(wanted, TALLEST_ROW_PX)
        columns = _Columns(QRectF(0, 0, viewport.width(), self.row_height))
        self.pixels_per_mm = common_scale(
            extents, columns.drawing.width(), columns.drawing.height()
        )
        self.widest_px = max(self.pixels_per_mm * widest, SHORTEST_DRAWING_PX)
        self.scheduleDelayedItemsLayout()
        viewport.update()
        self.laid_out.emit()

    def _current_changed(self, item: QListWidgetItem | None) -> None:
        if item is not None and item.data(KEY_ROLE):
            self.design_chosen.emit(item.data(KEY_ROLE))

    def _activated(self, item: QListWidgetItem) -> None:
        if item.data(KEY_ROLE):
            self.design_opened.emit(item.data(KEY_ROLE))


class ScaleHeading(QWidget):
    """The line over a ``DesignList``: what its scale is, over the scale itself."""

    def __init__(self, designs: DesignList) -> None:
        super().__init__()
        self.designs = designs
        self.measure: Measure | None = None
        self.setFixedHeight(34)
        designs.laid_out.connect(self.update)

    def show_measure(self, measure: Measure) -> None:
        """Name this measure and its ends."""
        self.measure = measure
        self.setToolTip(measure.explanation)
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """The measure's name at the right, its ends and its mark under it."""
        if self.measure is None:
            return
        measure = self.measure
        painter = QPainter(self)
        viewport = self.designs.viewport()
        assert viewport is not None
        row = QRectF(viewport.x(), 0, viewport.width(), self.height())
        columns = self.designs.columns(row)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        painter.setFont(bold_font(self.font()))
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        top = QRectF(columns.text.left(), 0, columns.value.right() - columns.text.left(), 17)
        painter.drawText(top, right, measure.name)
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        painter.drawText(QRectF(columns.drawing.left(), 0, 300, 17), left, "Design, to scale")
        painter.setFont(small_font(self.font()))
        painter.setPen(QColor(palette.TEXT_MUTED))
        ends = columns.scale.adjusted(-20, 18, 20, 0)
        ends.setHeight(15)
        middle = Qt.AlignmentFlag.AlignVCenter
        painter.drawText(ends, Qt.AlignmentFlag.AlignLeft | middle, measure.text(measure.lowest))
        painter.drawText(ends, Qt.AlignmentFlag.AlignRight | middle, measure.text(measure.highest))
        if measure.in_practice:
            self._paint_key(painter, columns.value.right(), ends.center().y())
        painter.end()

    def _paint_key(self, painter: QPainter, right: float, middle: float) -> None:
        """What a ring and a dot on the scale are, ending at ``right``."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        metrics = painter.fontMetrics()
        for words, is_ring in ((DOT_KEY, False), (RING_KEY, True)):
            width = metrics.horizontalAdvance(words)
            painter.setPen(QColor(palette.TEXT_MUTED))
            box = QRectF(right - width, middle - 8, width + 1, 16)
            painter.drawText(box, Qt.AlignmentFlag.AlignVCenter, words)
            painter.setPen(QPen(QColor(palette.ACCENT), 1.3))
            painter.setBrush(QColor(palette.PAPER if is_ring else palette.ACCENT))
            painter.drawEllipse(QPointF(right - width - 9, middle), RING_PX, RING_PX)
            right -= width + 26


class _Tile(QAbstractButton):
    """One number of lenses: the best design with it, on the scale, and how good it is in a word."""

    def __init__(
        self, name: str, measure: Measure, design: ReportedDesign | None, words: str
    ) -> None:
        super().__init__()
        self.name, self.measure, self.design, self.words = name, measure, design, words
        self.setText(name)
        self.setCheckable(design is not None)
        self.setEnabled(design is not None)
        figures = "" if design is None else design_figures(measure, design)
        practice = "" if design is None else practice_words(measure, design)
        self.setAccessibleName(", ".join(each for each in (name, figures, practice) if each))
        self.setToolTip("\n".join(each for each in (design.name if design else "", words) if each))
        self.setMinimumWidth(150)
        self.setFixedHeight(76 if measure.in_practice else 58)

    def enterEvent(self, event: QEnterEvent | None) -> None:
        """Show that it can be clicked."""
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event: QEvent | None) -> None:
        """As before the pointer came."""
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """Name and figure above, the scale below."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self.isChecked():
            painter.setBrush(QColor(palette.TOOL_CHOSEN))
        elif self.underMouse() and self.isEnabled():
            painter.setBrush(QColor(palette.ACCENT_TINT))
        else:
            painter.setBrush(QColor(palette.PAPER))
        edge = palette.ACCENT if self.hasFocus() else palette.BORDER
        painter.setPen(QPen(QColor(edge), 1.0))
        painter.drawRoundedRect(box, 6, 6)
        inside = box.adjusted(11, 5, -11, -5)
        top = QRectF(inside.left(), inside.top(), inside.width(), 22)
        foot = QRectF(inside.left(), inside.bottom() - 21, inside.width(), 20)
        serif = QFont(serif_family())
        serif.setPixelSize(15)
        serif.setBold(True)
        painter.setFont(serif)
        painter.setPen(QColor(palette.TEXT if self.isEnabled() else palette.TEXT_DISABLED))
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        painter.drawText(top, left, self.name)
        if self.design is None:
            painter.setFont(small_font(self.font()))
            painter.drawText(foot, left, self.words)
            painter.end()
            return
        painter.setFont(bold_font(self.font()))
        value = design_figures(self.measure, self.design, brief=True)
        if self.measure.in_practice:
            painter.drawText(top.translated(0, 21), left, value)
            word = f"in practice {self.measure.text(self.design.value)}"
        else:
            painter.drawText(top, right, value)
            word = self.measure.word(self.design.value)
        painter.setFont(small_font(self.font()))
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        word_width = 0
        if word:
            word_width = painter.fontMetrics().horizontalAdvance(word) + 12
            painter.drawText(foot, right, word)
        paint_scale(
            painter, foot.adjusted(0, 3, -word_width, -3), self.measure, self.design,
            bool(self.design.tie_group),
        )  # fmt: skip
        painter.end()


class CountStrip(QWidget):
    """The best with each number of lenses, and what they are compared with, side by side.

    Signals
    -------
    design_chosen(str)
        The key of the design whose tile was clicked.
    """

    design_chosen = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.tiles: dict[str, _Tile] = {}
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(8)

    def show_report(self, report: SearchReport) -> None:
        """Make the tiles of this report."""
        while (item := self.row.takeAt(0)) is not None:
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.tiles = {}
        for count in report.lens_counts:
            name = f"{count.lenses} lens{'' if count.lenses == 1 else 'es'}"
            self._add(name, report.measure, report.find(count.key), count.words)
        if not report.lens_counts and report.designs:
            self._add("Best found", report.measure, report.designs[0], "")
        for design in report.beside:
            if design.key not in self.tiles:
                self._add(design.title, report.measure, design, "")

    def _add(self, name: str, measure: Measure, design: ReportedDesign | None, words: str) -> None:
        tile = _Tile(name, measure, design, words)
        self.row.addWidget(tile, 1)
        if design is not None:
            key = design.key
            self.tiles[key] = tile
            tile.clicked.connect(lambda: self.design_chosen.emit(key))

    def mark(self, key: str) -> None:
        """Show the tile of the design now selected, if it has one, as chosen."""
        for each, tile in self.tiles.items():
            tile.setChecked(each == key)
