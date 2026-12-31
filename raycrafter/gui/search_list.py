"""The designs a search found, one under the other, to be compared by eye (#593).

``DesignList`` shows a ``core.search_report.SearchReport``: each design has a row with its drawing,
all at one scale and starting at one line, its parts, and the report's one figure, as a dot on a
scale with the range it is likely to be in. Where that is what tolerancing suggests in practice, the
figures of the design itself stand before it, as rings on the scale. Where the simulated builds of the
designs were kept, they are a small histogram there instead, with a dashed line for perfect alignment.
Designs that cannot be told apart stand together under one heading and have no numbers, so that no
order is pretended. What they are compared with comes last. Each row has a tick box, for the
designs to be compared on the comparison page (``DesignList.ticked_keys``, ``compared_names``).
``CountStrip`` above it gives the best with one lens, two, three and bought whole, on the same
scale.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from PyQt6.QtCore import QEvent, QModelIndex, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QEnterEvent,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
)
from PyQt6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.scan_relay_form import LIST_ONLY_KEYS
from raycrafter.core.search_report import (
    LIGHT_NAMES,
    OWN,
    Measure,
    ReportedDesign,
    SearchReport,
    design_figures,
    nine_in_ten_words,
    practice_words,
)
from raycrafter.gui.design_drawing import common_scale, drawing_extent, paint_design
from raycrafter.gui.own_designs import OTHER_VERSION_STARTS
from raycrafter.gui.style import check_box, colour_with_alpha, serif_family
from raycrafter.report.comparison_metrics import SearchFigures

HEADING_PX = 25
SHORTEST_ROW_PX, TALLEST_ROW_PX = 40, 72
MARGIN_PX = 10
LEAST_TEXT_PX = 132  # for what a design is
MOST_TEXT_PX = 190
THREE_LINES_PX = 56  # a row with a warning
SHORT_TEXT_PX = 90  # for them where the row is narrow
SHORTEST_SCALE_PX, LEAST_DRAWING_PX = 44, 60
TINY_SCALE_PX, TINY_DRAWING_PX = 30, 42  # where the part numbers would have too little room even so
BETWEEN_COLUMNS_PX = 38  # the gaps between the four columns of a row
VALUE_PX = 64  # the least room for the figures, right of their scale
RING_PX = 3.4
BUILD_BAR_PX = 3.0  # about how wide a bar of the simulated builds is
RING_KEY, DOT_KEY = "design", "in practice"
PERFECT_KEY, BUILDS_KEY = "perfect alignment", "simulated builds"
KEY_ROLE = Qt.ItemDataRole.UserRole
DRAWING_SHARE, DRAWING_SHARE_NARROW = 0.36, 0.24
NARROW_PX = 560
SHORTEST_DRAWING_PX = 90
DOT = " \u00b7 "
CLOSE_SHARE = 0.25  # of the scale: designs within this much of the best are close behind it
CLOSE_IF_SURE = 0.1  # of the best figure, where the figures have no range
CLOSE_BEHIND, FURTHER_BEHIND = "Close behind", "Further behind"
YOUR_DESIGNS = "Your designs"
NOT_JUDGED = "Not judged: the search was ended first"
TICK_PX = 22  # the column of the tick boxes, at the left of each row
MOST_COMPARED = 4  # the comparison page reads well with so many columns: more, and labels collide
TICK_TIP = "Compare this design (Space)"
FULL_TIP = f"At most {MOST_COMPARED} designs are compared: untick one first"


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


def count_words(design: ReportedDesign) -> str:
    """How many parts it has: "6 lenses", or "2 parabolas"."""
    are_mirrors = bool(design.parts) and all(
        "parabola" in part.what.lower() for part in design.parts
    )
    what = "parabola" if are_mirrors else "lens"
    plural = "parabolas" if are_mirrors else "lenses"
    return f"{design.lens_count} {what if design.lens_count == 1 else plural}"


def two_lines(
    design: ReportedDesign, width_px: float = math.inf, metrics: QFontMetrics | None = None
) -> tuple[str, str]:
    """A design in two short lines: what sets it apart or how many lenses it has, then how long it is.
    The part numbers stand beside the list once it is chosen, and leave the drawing the room here
    (#636). One lens is named, and so is one that was swapped, with what it is. A title that is
    wider than ``width_px`` in the font of ``metrics`` runs on in the second line."""
    length = next((fact.value for fact in design.facts if fact.name == "Length"), "")
    swapped = design.swapped
    if swapped is not None:
        turned = " (turned round)" if swapped.turned else ""
        # The warning before the rest, as the last words go where there is no room (``fitted``)
        about = (design.title, design.warning, swapped.what, "" if design.title else swapped.maker)
        return swapped.part_number + turned, DOT.join(word for word in about if word)
    rest = [length, *scanner_words(design)]
    if design.title:
        first, _comma, more = design.title.partition(", ")  # "Symmetric, 3 different lenses"
        if more:
            return DOT.join(word for word in (first, length) if word), DOT.join([more, *rest[1:]])
        words, over = first.split(), list[str]()
        while metrics and len(words) > 1 and metrics.horizontalAdvance(" ".join(words)) > width_px:
            over.insert(0, words.pop())
        named = design.name if design.lens_count == 1 else count_words(design)
        if over:
            first = " ".join(words)
            rest.insert(0, " ".join(over))
        elif "lens" not in first:
            rest.insert(0, named)
    elif design.lens_count == 1:
        first = design.name
        rest[1:1] = [f"or {design.also}" if design.also else "", design.makers]
    else:
        first = count_words(design)
    return first, DOT.join(word for word in rest if word)


def scanner_words(design: ReportedDesign) -> list[str]:
    """That the scanner must be centred, for the second line."""
    needs = design.scanner is not None and design.scanner.needs_centring
    return ["centre x, y"] if needs else []


def under_the_figure(measure: Measure, design: ReportedDesign) -> str:
    """What stands under a design's figure: that in practice, and the light that a relay brings, which the
    Strehl ratio does not show."""
    words = practice_words(measure, design, brief=True)
    scanner, reached = design.scanner, nine_in_ten_words(measure, design)
    if reached:  # both, as a tolerance report has them: the one figure was taken for the other
        words = f"{words.replace('in practice', 'typical')}{DOT}{reached}"
    if scanner is None or not scanner.knows_light:
        return words
    return DOT.join(each for each in (words, f"{100.0 * scanner.light:.0f} % light") if each)


def fitted(words: str, width_px: float, metrics: QFontMetrics) -> str:
    """The words, without the last of those between dots where these have no room: a length that is
    cut short would read as another one."""
    while DOT in words and metrics.horizontalAdvance(words) > width_px:
        words = words.rpartition(DOT)[0]
    return metrics.elidedText(words, Qt.TextElideMode.ElideRight, int(width_px))


def compared_names(report: SearchReport, keys: list[str]) -> list[tuple[str, str]]:
    """The name and the note of each of these designs on the comparison page: its part numbers as
    the list has them, and what it is or how long. No two names are alike."""
    named: list[tuple[str, str]] = []
    taken: set[str] = set()
    for key in keys:
        design = report.find(key)
        assert design is not None
        if design.swapped is not None:
            turned = " (turned round)" if design.swapped.turned else ""
            name = design.swapped.part_number + turned
        else:
            name = design.name
        length = next((fact.value for fact in design.facts if fact.name == "Length"), "")
        count = f"{design.lens_count} lens{'' if design.lens_count == 1 else 'es'}"
        also = f"or {design.also}" if design.also else ""
        what = [design.title, also, design.doubt] if design.title else [count, length]
        # A design judged by another version than the search says so here too
        what += [each for each in design.notes if each.startswith(OTHER_VERSION_STARTS)]
        note = DOT.join(word for word in what if word)
        # The page tells designs apart by name in its overlaid plots
        number, unique = 1, name
        while unique in taken:
            number += 1
            unique = f"{name} ({number})"
        taken.add(unique)
        named.append((unique, note))
    return named


def compared_figures(
    report: SearchReport, key: str, wavelengths_nm: Sequence[float]
) -> SearchFigures:
    """What the search knows of a design for the comparison page: the figures that its row and
    card show. ``wavelengths_nm``: those that the search judged it at."""
    design = report.find(key)
    assert design is not None
    facts = {fact.name: fact.value for fact in design.facts}
    measure = report.measure
    practice = measure.in_practice and measure.name == "Strehl ratio"

    def number(name: str, unit: str) -> float | None:
        words = facts.get(name)
        return None if words is None else float(words.removesuffix(unit))

    known = [(fact.name, fact.value, fact.detail) for fact in design.facts]
    unset, as_set = design.builds, design.builds_set
    if design.builds_unset:  # ranked by the builds with the scanner set
        unset, as_set = design.builds_unset, design.builds
    if not practice and measure.name not in LIGHT_NAMES and design.value is not None:
        shown = f"{design.value:.{measure.decimals}f}{measure.unit}"
        known.insert(0, (measure.name, shown, "what the search ranks by"))
    return SearchFigures(
        practice=design.value if practice else None,
        low=design.low if practice else None,
        high=design.high if practice else None,
        length_mm=number("Length", " mm"),
        telecentric_deg=number("Telecentric to within", "\u00b0"),
        colour_count=len(wavelengths_nm),
        light_percent=design.value if measure.name in LIGHT_NAMES else None,
        light_name=measure.name if measure.name in LIGHT_NAMES else LIGHT_NAMES[0],
        builds=tuple(filter(math.isfinite, unset)) if practice else (),
        builds_set=tuple(filter(math.isfinite, as_set)) if practice else (),
        scanner=design.scanner,
        wavelengths_nm=tuple(wavelengths_nm),
        facts=tuple(known),
    )


def heading_of(design: ReportedDesign, report: SearchReport) -> str:
    """What a design stands under: the best ones, those close behind them, and the others."""
    if design.kind == OWN:
        return YOUR_DESIGNS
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
    painter: QPainter,
    box: QRectF,
    measure: Measure,
    design: ReportedDesign,
    strong: bool = True,
    shows_builds: bool = False,
) -> None:
    """A design's figure as a dot on the measure's scale, in the bar of its likely range. One off
    the scale's end is shown by an arrow there. ``shows_builds``: its simulated builds, where there are
    any, stand on the scale as a histogram instead."""
    is_built = bool(design.builds) and design.value is not None
    shows_builds = shows_builds and is_built
    middle = box.center().y()
    span = measure.highest - measure.lowest

    def across(value: float) -> float:
        share = min(max((value - measure.lowest) / span, 0.0), 1.0)
        return box.left() + share * box.width()

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(palette.FAINT), 1.0))
    line_y = _build_line_y(box) if shows_builds else middle
    painter.drawLine(QPointF(box.left(), line_y), QPointF(box.right(), line_y))
    if measure.limit is not None:
        painter.setPen(QPen(QColor(palette.IMAGE), 1.2, Qt.PenStyle.DotLine))
        x = across(measure.limit)
        painter.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))
    colour = palette.ACCENT if strong else palette.TEXT_MUTED
    value = design.value
    if measure.in_practice and not is_built:
        painter.setPen(QPen(QColor(colour), 1.3))
        painter.setBrush(QColor(palette.PAPER))
        for _where, figure in design.places:
            if measure.lowest <= figure <= measure.highest:
                painter.drawEllipse(QPointF(across(figure), line_y), RING_PX, RING_PX)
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
    if shows_builds:
        _paint_builds(painter, box, across, design, colour)
        painter.restore()
        return
    if is_built:  # their spread, in words' height, and the same dashed line
        low, high = (across(each) for each in np.percentile(design.builds, (10.0, 90.0)))
        painter.setBrush(colour_with_alpha(colour, 120))
        painter.drawRoundedRect(QRectF(low, middle - 4, max(high - low, 2.0), 8), 4, 4)
        _paint_perfect(painter, box, across, design)
        painter.restore()
        return
    if design.low is not None and design.high is not None:
        painter.setBrush(colour_with_alpha(colour, 85))
        low, high = across(design.low), across(design.high)
        painter.drawRoundedRect(QRectF(low, middle - 4, max(high - low, 2.0), 8), 4, 4)
    painter.setBrush(QColor(colour))
    painter.drawEllipse(QPointF(across(value), middle), 4.2, 4.2)
    painter.restore()


def _build_line_y(box: QRectF) -> float:
    """The line that the bars of ``_paint_builds`` stand on."""
    return box.bottom() - RING_PX - 1.0


def _paint_builds(
    painter: QPainter,
    box: QRectF,
    across: Callable[[float], float],
    design: ReportedDesign,
    colour: str,
) -> None:
    """How many of a design's simulated builds reach what: a small histogram on the measure's scale, where
    a dashed line stands for perfect alignment. The narrower the hill and the nearer to the line, the easier the
    design is to build."""
    assert design.value is not None
    line_y = _build_line_y(box)
    count = max(int(box.width() / BUILD_BAR_PX), 1)
    width = box.width() / count
    heights = [0] * count
    for each in design.builds:
        heights[min(int((across(each) - box.left()) / width), count - 1)] += 1
    room = line_y - box.top()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(colour_with_alpha(colour, 120))
    for number, height in enumerate(heights):
        if height:
            tall = max(room * height / max(heights), 1.0)
            painter.drawRect(
                QRectF(box.left() + number * width, line_y - tall, max(width - 1.0, 1.0), tall)
            )
    _paint_perfect(painter, box, across, design)


def _perfect_figure(design: ReportedDesign) -> float | None:
    """What a design is worth with perfect alignment: where it is judged at several places, at the worst, as
    its builds are."""
    return min((figure for _where, figure in design.places), default=design.value)


def _paint_perfect(
    painter: QPainter, box: QRectF, across: Callable[[float], float], design: ReportedDesign
) -> None:
    """The design with perfect alignment, as a dashed line."""
    perfect = _perfect_figure(design)
    if perfect is not None:
        x = across(perfect)
        painter.setPen(QPen(QColor(palette.TEXT_MUTED), 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))


class _Columns:
    """Where the columns of a row are. The drawings have at most ``DRAWING_SHARE`` of its width, and
    no more than the widest of them needs (``widest_px``), or what the words leave (``text_px``: the
    longest of them); the figures have ``value_px``, which is
    what the longest of them needs."""

    def __init__(
        self,
        row: QRectF,
        widest_px: float = math.inf,
        value_px: float = VALUE_PX,
        two_figures: bool = False,
        shows_builds: bool = False,
        text_px: float = math.inf,
    ) -> None:
        inside = row.adjusted(MARGIN_PX, 0, -MARGIN_PX, 0)
        is_narrow = inside.width() < NARROW_PX  # the part numbers then need more of it
        share = DRAWING_SHARE_NARROW if is_narrow else DRAWING_SHARE
        drawing = min(share * inside.width(), widest_px)
        scale = (
            (0.18 if is_narrow else 0.24)
            if shows_builds
            else 0.12
            if two_figures
            else 0.16
            if is_narrow
            else 0.20
        ) * inside.width()
        value = value_px
        # What the words do not need is the drawing's
        spare = inside.width() - value - BETWEEN_COLUMNS_PX - scale - max(text_px, LEAST_TEXT_PX)
        drawing = min(max(drawing, spare), widest_px)
        # In a wide font the scale and then the drawing give way to the part numbers
        rest = inside.width() - value - BETWEEN_COLUMNS_PX
        for text_px, scale_px, drawing_px in (
            (LEAST_TEXT_PX, SHORTEST_SCALE_PX, LEAST_DRAWING_PX),
            (SHORT_TEXT_PX, TINY_SCALE_PX, TINY_DRAWING_PX),
        ):
            missing = max(text_px - (rest - drawing - scale), 0.0)
            for_scale = min(missing, max(scale - scale_px, 0.0))
            scale -= for_scale
            drawing = max(drawing - (missing - for_scale), min(drawing, drawing_px))
        self.drawing = QRectF(inside.left(), row.top() + 4, drawing, row.height() - 8)
        self.value = QRectF(inside.right() - value, row.top(), value, row.height())
        self.scale = QRectF(self.value.left() - scale - 10, row.top(), scale, row.height())
        left = self.drawing.right() + 14
        self.text = QRectF(left, row.top(), self.scale.left() - 14 - left, row.height())


class _Rows(QStyledItemDelegate):
    """Paints the rows of a ``DesignList``."""

    def __init__(self, designs: DesignList) -> None:
        super().__init__(designs)
        self.designs = designs

    def updateEditorGeometry(
        self, editor: QWidget | None, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """A row's tick box stands in the column at its left, and covers no more of the row."""
        if editor is not None:
            row = option.rect
            editor.setGeometry(row.left() + 6, row.top(), TICK_PX - 4, row.height())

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
        extent = drawing_extent(design.drawing)
        own_scale = common_scale([extent], columns.drawing.width(), columns.drawing.height())
        scale = min(self.designs.pixels_per_mm, own_scale)  # smaller only if it did not fit
        paint_design(painter, design.drawing, columns.drawing, scale, centred=False)
        font = QFont(option.font)
        small = small_font(font)
        first, second = two_lines(design, columns.text.width(), QFontMetrics(font))
        warning = "" if design.swapped is not None else design.warning
        top = 0.5 * row.height() - (25.5 if warning else 17)
        above = columns.text.adjusted(0, top, 0, 0)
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
        words = fitted(second, columns.text.width(), painter.fontMetrics())
        painter.drawText(below, left, words)
        if warning:
            painter.setPen(QColor(palette.TOOL_RAY))
            words = painter.fontMetrics().elidedText(
                warning, Qt.TextElideMode.ElideRight, int(columns.text.width())
            )
            painter.drawText(below.translated(0, 16), left, words)
        above.moveTop(0.5 * row.height() - 17 + row.top())
        below = above.translated(0, 17)
        paint_scale(
            painter,
            columns.scale.adjusted(0, 3, 0, -3),
            report.measure,
            design,
            bool(design.tie_group),
            shows_builds=True,
        )
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        practice = under_the_figure(report.measure, design)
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
    ticks_changed()
        A design was ticked or unticked.
    tick_refused(str)
        Space was pressed where no more can be ticked; the reason.
    laid_out()
        The columns may have moved.
    """

    laid_out = pyqtSignal()
    design_chosen = pyqtSignal(str)
    design_opened = pyqtSignal(str)
    ticks_changed = pyqtSignal()
    tick_refused = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("designList")
        self.tick_boxes: dict[str, QCheckBox] = {}  # by design
        # What is ticked in each report that was shown, so that it is there on coming back
        self._ticks: dict[int, tuple[SearchReport, set[str]]] = {}
        self.report: SearchReport | None = None
        self.only_fixed = False  # leave out those that need the scanner centred
        self.row_height = SHORTEST_ROW_PX
        self.pixels_per_mm = 1.0
        self.widest_px = math.inf  # of the drawings, at that scale
        self.value_px = float(VALUE_PX)  # of the longest figures
        self.text_px = math.inf  # of the longest words
        self.setItemDelegate(_Rows(self))
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.currentItemChanged.connect(self._current_changed)
        self.itemActivated.connect(self._activated)

    def columns(self, row: QRectF, widest_px: float | None = None) -> _Columns:
        """Where the columns of this row are, right of its tick box. ``widest_px`` is that of the
        drawings, if not the list's own."""
        widest = self.widest_px if widest_px is None else widest_px
        return _Columns(
            row.adjusted(TICK_PX, 0, 0, 0),
            widest,
            self.value_px,
            self._has_two_figures,
            self.shows_builds,
            self.text_px,
        )

    @property
    def shows_builds(self) -> bool:
        """True if the simulated builds of some design are drawn."""
        return self.report is not None and any(each.builds for each in self.report.everything)

    @property
    def _has_two_figures(self) -> bool:
        """True if the designs' own figures stand over what tolerancing suggests."""
        return self.report is not None and any(
            each.places or each.in_builds is not None for each in self.report.everything
        )

    def _longest_words_px(self) -> float:
        """The room that the longest of the words left of the scale need."""
        large, small = QFontMetrics(self.font()), QFontMetrics(small_font(self.font()))
        widths = [0.0]
        for design in self.listed:
            first, second = two_lines(design, LEAST_TEXT_PX, large)
            widths += [large.horizontalAdvance(first), small.horizontalAdvance(second)]
            widths.append(small.horizontalAdvance(design.warning))
        return min(max(widths) + 4.0, MOST_TEXT_PX)

    def _longest_figures_px(self) -> float:
        """The room that the longest of the figures needs, in the fonts they are painted in."""
        assert self.report is not None
        measure = self.report.measure
        bold, small = QFontMetrics(bold_font(self.font())), QFontMetrics(small_font(self.font()))
        widths = [float(VALUE_PX)]
        for design in self.report.everything:
            widths.append(bold.horizontalAdvance(design_figures(measure, design, brief=True)))
            words = under_the_figure(measure, design)
            widths.append(small.horizontalAdvance(words))
        return max(widths) + 2.0

    def show_report(self, report: SearchReport) -> None:
        """List this report's designs, and select the first."""
        self.report = report
        self._ticks.setdefault(id(report), (report, set()))
        self.tick_boxes = {}
        self.clear()
        heading = ""
        for design in self.listed:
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
            also = f"or {design.also}: the same optics" if design.also else ""
            lines = (design.name, also, design.makers, design.doubt, design.warning)
            item.setToolTip("\n".join(line for line in lines if line))
            self.addItem(item)
            self._add_tick_box(item, design)
        self._show_ticks()
        self._fit()
        if self.listed:
            self.choose(self.listed[0].key)
            self.scrollToTop()

    @property
    def listed(self) -> list[ReportedDesign]:
        """The report's designs, without those that the user leaves out."""
        if self.report is None:
            return []
        return [
            each
            for each in self.report.everything
            if not (self.only_fixed and each.scanner is not None and each.scanner.needs_centring)
        ]

    def show_only_fixed(self, only_fixed: bool) -> None:
        """List only the designs that are as sharp with a fixed scanner, or all again."""
        self.only_fixed = only_fixed
        if self.report is not None:
            self.update_report(self.report)
            if not self.chosen_key and self.listed:
                self.choose(self.listed[0].key)
        self.ticks_changed.emit()

    def update_report(self, report: SearchReport) -> None:
        """List this report in place of the last one, which it adds designs to: what was ticked and
        selected stays so, and the list where it was scrolled to."""
        chosen, bar = self.chosen_key, self.verticalScrollBar()
        assert bar is not None
        scrolled = bar.value()
        self._ticks[id(report)] = (report, self._ticked)
        self.show_report(report)
        self.choose(chosen)
        bar.setValue(scrolled)

    def _add_tick_box(self, item: QListWidgetItem, design: ReportedDesign) -> None:
        box = check_box("")
        box.setAccessibleName(f"Compare {design.name}")
        # A click on it must not select the row, also while it is greyed; the keyboard stays with
        # the list, where Space ticks the selected row.
        box.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        box.setChecked(design.key in self._ticked)
        box.toggled.connect(lambda ticked, key=design.key: self._tick(key, ticked))
        self.tick_boxes[design.key] = box
        self.setItemWidget(item, box)

    @property
    def _ticked(self) -> set[str]:
        return self._ticks[id(self.report)][1] if self.report is not None else set()

    @property
    def ticked_keys(self) -> list[str]:
        """The designs that are ticked, in the order of the list."""
        if self.report is None:
            return []
        return [design.key for design in self.listed if design.key in self._ticked]

    def tick(self, keys: Sequence[str]) -> None:
        """Tick these designs and no others."""
        for key, box in self.tick_boxes.items():
            box.setChecked(key in keys)

    def clear_ticks(self) -> None:
        """Untick every design of every report: a new search starts."""
        for _report, ticked in self._ticks.values():
            ticked.clear()
        self._ticks = {key: each for key, each in self._ticks.items() if each[0] is self.report}
        for box in self.tick_boxes.values():
            box.setChecked(False)
        self._show_ticks()
        self.ticks_changed.emit()

    def _tick(self, key: str, ticked: bool) -> None:
        if ticked:
            self._ticked.add(key)
        else:
            self._ticked.discard(key)
        self._show_ticks()
        self.ticks_changed.emit()

    def _show_ticks(self) -> None:
        """Grey the boxes that cannot be ticked, as many being as the page takes."""
        ticked = self._ticked
        for key, box in self.tick_boxes.items():
            available = key in ticked or len(ticked) < MOST_COMPARED
            box.setEnabled(available)
            box.setToolTip(TICK_TIP if available else FULL_TIP)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        """Space ticks the selected design, or unticks it."""
        if event is None or event.key() != Qt.Key.Key_Space:
            super().keyPressEvent(event)
            return
        box = self.tick_boxes.get(self.chosen_key)
        if box is None:
            return
        if box.isEnabled():
            box.toggle()
        else:
            self.tick_refused.emit(FULL_TIP)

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
        designs = self.listed
        viewport = self.viewport()
        assert viewport is not None
        room = viewport.height() - HEADING_PX * (self.count() - len(designs)) - 2
        # A design of the user's may be far larger, as one folded by mirrors: it is drawn smaller, not
        # all of the others with it
        found = [each for each in designs if each.kind != OWN] or designs
        extents = [drawing_extent(design.drawing) for design in found]
        self.value_px = self._longest_figures_px()
        self.text_px = self._longest_words_px()
        row = QRectF(0, 0, viewport.width(), SHORTEST_ROW_PX)
        width = self.columns(row, math.inf).drawing.width()
        widest = max(right - left for left, right, _bottom, _top in extents)
        tallest = max(top - bottom for _left, _right, bottom, top in extents)
        wanted = max(room // len(designs), SHORTEST_ROW_PX)
        if tallest > 0.5 * widest:
            wanted = max(wanted, int(width * tallest / widest) + 8)
        if any(each.warning and each.swapped is None for each in designs):
            wanted = max(wanted, THREE_LINES_PX)
        self.row_height = min(wanted, TALLEST_ROW_PX)
        columns = self.columns(QRectF(0, 0, viewport.width(), self.row_height), math.inf)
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
        if self.designs.shows_builds:
            self._paint_builds_key(painter, columns.scale.left() - 26, ends.center().y())
        elif measure.in_practice:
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

    def _paint_builds_key(self, painter: QPainter, right: float, middle: float) -> None:
        """What the bars and the dashed line are, ending at ``right``."""
        for words, is_line in ((BUILDS_KEY, False), (PERFECT_KEY, True)):
            width = _width(painter, words)
            painter.setPen(QColor(palette.TEXT_MUTED))
            box = QRectF(right - width, middle - 8, width + 1, 16)
            painter.drawText(box, Qt.AlignmentFlag.AlignVCenter, words)
            x = right - width - 9
            if is_line:
                painter.setPen(QPen(QColor(palette.TEXT_MUTED), 1.0, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(x, middle - 7), QPointF(x, middle + 7))
            else:
                bar = colour_with_alpha(palette.ACCENT, 120)
                for number, tall in enumerate((5.0, 11.0, 7.0)):
                    painter.fillRect(QRectF(x - 6 + 4 * number, middle + 6 - tall, 3, tall), bar)
            right -= width + 28


def _width(painter: QPainter, text: str) -> int:
    return painter.fontMetrics().horizontalAdvance(text)


class _Tile(QAbstractButton):
    """One number of lenses: the best design with it, on the scale, and how good it is in a word."""

    def __init__(
        self,
        name: str,
        measure: Measure,
        design: ReportedDesign | None,
        words: str,
        has_two_figures: bool = False,
    ) -> None:
        super().__init__()
        self.is_tall = measure.in_practice or has_two_figures  # the figures under the name
        self.name, self.measure, self.design, self.words = name, measure, design, words
        self.setText(name)
        self.setCheckable(design is not None)
        self.setEnabled(design is not None)
        figures = "" if design is None else design_figures(measure, design)
        practice = "" if design is None else practice_words(measure, design)
        self.setAccessibleName(", ".join(each for each in (name, figures, practice) if each))
        lines = (design.name, words, design.doubt) if design else ("", words)
        self.setToolTip("\n".join(each for each in lines if each))
        self.setMinimumWidth(150)
        self.setFixedHeight(76 if self.is_tall else 58)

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
        while serif.pixelSize() > 11 and _width(painter, self.name) > top.width():
            serif.setPixelSize(
                serif.pixelSize() - 1
            )  # with five numbers of lenses the tiles are narrow
            painter.setFont(serif)
        painter.drawText(top, left, self.name)
        if self.design is None:
            painter.setFont(small_font(self.font()))
            room = int(foot.width())
            words = painter.fontMetrics().elidedText(self.words, Qt.TextElideMode.ElideRight, room)
            painter.drawText(foot, left, words)
            painter.end()
            return
        painter.setFont(bold_font(self.font()))
        value = design_figures(self.measure, self.design, brief=True)
        if self.is_tall:
            if _width(painter, value) > top.width():
                value = value.replace(" middle", "").replace(
                    " edge", ""
                )  # as in the list, in order
            painter.drawText(top.translated(0, 21), left, value)
        else:
            painter.drawText(top, right, value)
        if self.measure.in_practice:
            word = practice_words(self.measure, self.design, brief=True)
        else:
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
    """The best with each number of lenses, and what they are compared with, side by side: what has
    no room here (``LIST_ONLY_KEYS``) is in the list alone. Behind an objective the best with each size
    of first lens is in a second row.

    Signals
    -------
    design_chosen(str)
        The key of the design whose tile was clicked.
    """

    design_chosen = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.tiles: dict[str, _Tile] = {}
        self.size_tiles: dict[str, _Tile] = {}  # a design may have a tile in each row
        self.has_two_figures = False  # "0.89 middle · 0.85 edge": no room beside a name
        rows = QVBoxLayout(self)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(8)
        self.row, self.size_row = QHBoxLayout(), QHBoxLayout()
        for row in (self.row, self.size_row):
            row.setSpacing(8)
            rows.addLayout(row)

    def show_report(self, report: SearchReport) -> None:
        """Make the tiles of this report."""
        for row in (self.row, self.size_row):
            while (item := row.takeAt(0)) is not None:
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
        self.tiles, self.size_tiles = {}, {}
        self.has_two_figures = any(each.places for each in report.everything)
        for count in report.lens_counts:
            name = f"{count.lenses} lens{'' if count.lenses == 1 else 'es'}"
            self._add(name, report.measure, report.find(count.key), count.words)
        if not report.lens_counts and report.designs:
            self._add("Best found", report.measure, report.designs[0], "")
        for design in report.beside:
            if design.key not in self.tiles and design.key not in LIST_ONLY_KEYS:
                self._add(design.title, report.measure, design, "")
        for size in report.first_sizes:
            design_of_size = report.find(size.key)
            none = "ended early" if report.stopped else "none found"
            words = "" if design_of_size else none
            self._add(f"First lens {size.size}", report.measure, design_of_size, words, True)

    def _add(
        self,
        name: str,
        measure: Measure,
        design: ReportedDesign | None,
        words: str,
        is_size: bool = False,
    ) -> None:
        tile = _Tile(name, measure, design, words, self.has_two_figures)
        (self.size_row if is_size else self.row).addWidget(tile, 1)
        if design is not None:
            key = design.key
            (self.size_tiles if is_size else self.tiles)[key] = tile
            tile.clicked.connect(lambda: self.design_chosen.emit(key))

    def mark(self, key: str) -> None:
        """Show the tile of the design now selected, if it has one, as chosen."""
        for each, tile in [*self.tiles.items(), *self.size_tiles.items()]:
            tile.setChecked(each == key)
