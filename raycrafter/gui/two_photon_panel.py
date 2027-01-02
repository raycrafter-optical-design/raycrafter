"""The "Two-photon" tab: the size of the spot in which two-photon excitation happens (#595).

Two views, chosen by the heading's buttons:

- "Spot": the spot from the side, upright, and along the light, at one scale, and its full widths
  at half maximum (FWHM) in x, y and z beside those the same light would have in perfect lenses;
- "Across the scan": the three widths and the signal against scan or field angle.

The rays are traced when the panel is brought up to date (after changes settle, and only while
it is in front); the sums over the waves, the longer part, are done on a thread of their own
(``_Worker``), so the window never waits for them. A drag stops them (``stop``), and so does
hiding the panel: they start again when it is seen.
"""

from __future__ import annotations

import itertools
import logging
import math
import re
from collections.abc import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QHideEvent,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QResizeEvent,
    QShowEvent,
)
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.field_names import with_scan_line
from raycrafter.core.model import OpticalModel
from raycrafter.core.two_photon import (
    TwoPhotonScan,
    TwoPhotonScanPlan,
    TwoPhotonSpot,
    TwoPhotonSpotPlan,
    figure_text,
    fill_text,
    finish_two_photon_scan,
    finish_two_photon_spot,
    light_text,
    missing_text,
    width_rows,
)
from raycrafter.core.two_photon_light import TwoPhotonStopped
from raycrafter.gui.style import PLOT_RIGHT_GAP_PX, add_legend, plot_choices, style_plot

logger = logging.getLogger(__name__)

VIEWS = ("Spot", "Across the scan")
TABLE_TITLE = "FWHM (µm)"
TITLE_HINT = "Full width at half maximum of the squared intensity"
COLUMN_NAMES = ("x", "y", "z (depth)")
COLUMN_HINTS = (
    "FWHM across the light",
    "FWHM across the light",
    "FWHM along the light: under an objective, the depth resolution",
)
ROW_HINTS = (
    "This beam through the lenses on the bench",
    "The same beam with no aberrations",
    "The stated NA evenly lit, no aberrations: as makers quote",
)
SCAN_HEADING = "FWHM of the two-photon spot, and its signal"
LIGHT_WORD = "light"
SIGNAL_HINT = (
    "Two-photon signal for the same laser power, 1 at the first angle: of a fluorescent object much "
    "larger than the spot, and of one much smaller (a bead, a spine)"
)
WORKING_TEXTS = {VIEWS[0]: "Working out the spot…", VIEWS[1]: "Working out the spot at each angle…"}
FAILED_TEXT = "The spot could not be worked out: {error}"
WORKING_DELAY_MS = 600  # the last result stays this long before the words take its place
VIEW_MARGIN_PX = 4
PICTURE_GAP_PX = 8  # between a picture and the text under it
COLUMN_GAP_PX = 12  # between the text and the side view
WIDEST_TEXT_PX = 380  # longer lines are tiring to read
SMALLEST_PICTURE_PX = 40  # wide: where the text leaves less, there are no pictures
SMALLEST_LETTERED_PX = 54  # wide: a narrower one has the scale bar and the arrow alone
PICTURE_INSET_PX = 6
ARROW_PX, ARROW_HEAD_PX = 18.0, 4.0
SCALE_BAR_SHARE = 0.4  # of the side view's width, at most
SMALLEST_OUTLINED_PX = 8  # a thinner spot would be hidden by its own outline
MARKER_SIZE = 5
WIDE_PX = 3.0


class _Worker(QThread):
    """Does the sums for a traced plan beside the window's own work (plain numpy, no Optiland)."""

    def __init__(self, finish: Callable, plan: object, parent: QWidget) -> None:
        super().__init__(parent)
        self.finish, self.plan = finish, plan
        self.result: TwoPhotonSpot | TwoPhotonScan | None = None  # None if stopped or it failed
        self.failure = ""  # what went wrong

    def run(self) -> None:
        """Work it out, unless asked to stop (``requestInterruption``)."""
        try:
            self.result = self.finish(self.plan, self.isInterruptionRequested)
        except TwoPhotonStopped:
            self.result = None
        except Exception as error:  # else Qt ends the program: nothing above a thread catches it
            logger.exception("The two-photon spot could not be worked out")
            self.failure = str(error) or type(error).__name__


def round_length_um(longest_um: float) -> float:
    """The largest of 1, 2 or 5 times a power of ten that is no longer than ``longest_um``."""
    power = 10.0 ** np.floor(np.log10(longest_um))
    return float(
        max(step * power for step in (1.0, 2.0, 5.0) if step * power <= longest_um * 1.001)
    )


class _Sentence(QLabel):
    """A label of as many lines as its text needs at the width it has. Qt's own asks for the height
    the text would have in a narrow column, which the window would take from the bench."""

    def __init__(self) -> None:
        super().__init__()
        self.setWordWrap(True)
        self.setMinimumWidth(1)

    def sizeHint(self) -> QSize:  # noqa: N802
        """One line: how many it needs, ``heightForWidth`` tells the layout."""
        return QSize(1, self.fontMetrics().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """As ``sizeHint``."""
        return self.sizeHint()


class SpotPictures(QWidget):
    """The spot from the side (x across, the light coming from above) and along the light (x and
    y), at one scale, with a line round the part brighter than half and a scale bar. ``SpotView``
    says where in the widget the two go (``places``)."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.result: TwoPhotonSpot | None = None
        self.places: tuple[QRectF, QRectF] | None = None  # along the light, and from the side
        self.images: list[QImage] = []
        self.outlines: list[list[np.ndarray]] = []

    def show_result(self, result: TwoPhotonSpot) -> None:
        """Take a spot's pictures."""
        self.result = result
        self.images, self.outlines = [], []
        colours = pg.colormap.get("inferno", source="matplotlib").getLookupTable(nPts=256)
        # Rows from the top down: y falls, and z grows as the light goes down
        for values in (result.face_on[::-1], result.side_on.T):
            levels = np.clip(np.rint(255.0 * values), 0, 255).astype(np.uint8)
            pixels = np.ascontiguousarray(colours[levels].astype(np.uint8))
            height, width = levels.shape
            image = QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_RGB888)
            self.images.append(image.copy())  # its own memory
            self.outlines.append(
                [np.array(line) for line in pg.isocurve(values.T, 0.5, connected=True)]
            )
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        """Draw the pictures and what is written on them."""
        if self.result is None or self.places is None:
            return
        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        font = QFont(self.font())
        font.setPointSizeF(9.0)
        painter.setFont(font)
        corner = Qt.AlignmentFlag
        for place, image, outline, up in zip(self.places, self.images, self.outlines, ("y", "z")):
            painter.drawImage(place, image)
            pixels_per_um = place.width() / (2.0 * float(self.result.across_um[-1]))
            if min(self.result.width_um) * pixels_per_um >= SMALLEST_OUTLINED_PX:
                self._draw_outline(painter, place, image, outline)
            inside = _inside(place)
            painter.setPen(QColor(palette.ON_DARK))
            if place.width() >= SMALLEST_LETTERED_PX:
                painter.drawText(inside, corner.AlignRight | corner.AlignBottom, "x")
                painter.drawText(inside, corner.AlignLeft | corner.AlignTop, up)
        self._draw_light(painter, self.places[1])
        self._draw_scale_bar(painter, self.places[1])
        painter.end()

    def _draw_outline(
        self, painter: QPainter, place: QRectF, image: QImage, lines: list[np.ndarray]
    ) -> None:
        painter.setPen(QPen(QColor(palette.ON_DARK), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        step_x, step_y = place.width() / image.width(), place.height() / image.height()
        for line in lines:
            path = QPainterPath()
            for number, (column, row) in enumerate(line):
                point = QPointF(
                    place.left() + (column + 0.5) * step_x, place.top() + (row + 0.5) * step_y
                )
                path.lineTo(point) if number else path.moveTo(point)
            painter.drawPath(path)

    def _draw_light(self, painter: QPainter, place: QRectF) -> None:
        """An arrow down at the top right, with the word where there is room beside the "z"."""
        inside = _inside(place)
        x, top, bottom = inside.right() - ARROW_HEAD_PX, inside.top(), inside.top() + ARROW_PX
        painter.setPen(QPen(QColor(palette.ON_DARK), 1.2))
        painter.drawLine(QPointF(x, top), QPointF(x, bottom))
        for side in (-ARROW_HEAD_PX, ARROW_HEAD_PX):
            painter.drawLine(QPointF(x + side, bottom - ARROW_HEAD_PX), QPointF(x, bottom))
        metrics = painter.fontMetrics()
        word_px = metrics.horizontalAdvance(LIGHT_WORD)
        left = x - ARROW_HEAD_PX - 3.0 - word_px
        if left > inside.left() + 2.0 * metrics.horizontalAdvance("z"):
            painter.drawText(QPointF(left, top + metrics.ascent()), LIGHT_WORD)

    def _draw_scale_bar(self, painter: QPainter, place: QRectF) -> None:
        assert self.result is not None
        per_um = place.width() / (2.0 * float(self.result.across_um[-1]))
        length_um = round_length_um(SCALE_BAR_SHARE * place.width() / per_um)
        left, bottom = _inside(place).left(), _inside(place).bottom() - 1
        painter.setPen(QPen(QColor(palette.ON_DARK), 2.0, cap=Qt.PenCapStyle.FlatCap))
        painter.drawLine(QPointF(left, bottom), QPointF(left + length_um * per_um, bottom))
        painter.setPen(QColor(palette.ON_DARK))
        words = f"{length_um / 1000.0:g} mm" if length_um >= 1000.0 else f"{length_um:g} µm"
        painter.drawText(QPointF(left, bottom - 5), words)


def _inside(place: QRectF) -> QRectF:
    """Where on a picture its lettering goes."""
    inset = PICTURE_INSET_PX
    return place.adjusted(inset, inset, -inset, -inset)


class SpotText(QWidget):
    """The spot's numbers, headed FWHM, then what light makes it, what is counted, and what to put
    right."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[QLabel] = []
        self.numbers: list[list[QLabel]] = []
        table = QGridLayout()
        table.setContentsMargins(0, 0, 0, 3)
        table.setHorizontalSpacing(8)
        table.setVerticalSpacing(1)
        title = _label(TABLE_TITLE, palette.TEXT, 10, bold=True)
        title.setToolTip(TITLE_HINT)
        table.addWidget(title, 0, 0)
        self.headings = [title]
        for column, (name, hint) in enumerate(zip(COLUMN_NAMES, COLUMN_HINTS), start=1):
            heading = _label(name, palette.TEXT_MUTED, 9, right=True)
            heading.setToolTip(hint)
            table.addWidget(heading, 0, column)
            self.headings.append(heading)
        for row, hint in enumerate(ROW_HINTS, start=1):
            is_spot = row == 1
            colour = palette.TEXT if is_spot else palette.TEXT_SECONDARY
            size_pt = 11 if is_spot else 9
            # Its name is on two lines where that leaves the pictures more room
            name_label = _label("", colour, size_pt, bold=is_spot, wrap=True)
            name_label.setToolTip(hint)
            table.addWidget(name_label, row, 0)
            self.names.append(name_label)
            labels = [_label("", colour, size_pt, bold=is_spot, right=True) for _each in range(3)]
            for column, label in enumerate(labels, start=1):
                label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
                table.addWidget(label, row, column)
            self.numbers.append(labels)
        table.setColumnStretch(0, 1)
        self.table = table
        self.light = _label("", palette.TEXT_SECONDARY, 9, wrap=True)
        self.fill = _label("", palette.TEXT, 9, wrap=True)
        self.included = _label("", palette.TEXT_MUTED, 9, wrap=True)
        self.notes = _notice()  # what to put right, so it stands out
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addLayout(table)
        for label in (self.light, self.fill, self.included, self.notes):
            layout.addWidget(label)
        layout.addStretch(1)

    def show_result(self, result: TwoPhotonSpot) -> None:
        """Write what there is to say of a spot."""
        rows = width_rows(result)
        for number, (name_label, labels) in enumerate(zip(self.names, self.numbers)):
            name, widths = rows[number] if number < len(rows) else ("", ())
            name_label.setText(_unbroken(name))
            for label, width in zip(labels, widths):
                label.setText(figure_text(width))
            for label in (name_label, *labels):
                label.setVisible(bool(name))
        self.light.setText(_unbroken(light_text(result)))
        fill = fill_text(result)
        self.fill.setText(_unbroken(fill))
        self.fill.setVisible(bool(fill))
        self.included.setText(_unbroken(result.included))
        _show_notice(self.notes, ". ".join(result.notes))

    def narrowest_px(self) -> int:
        """The narrowest it can be with every number in full, and a row's name on two lines."""
        for label in self.findChildren(QLabel):
            label.ensurePolished()  # its font is the style sheet's from then on
        for label in (*self.headings, *itertools.chain(*self.numbers)):
            label.setMinimumWidth(label.sizeHint().width())
        for label in self.names:
            words = label.text().split(" to ")  # "Filled evenly", "NA 0.5"
            label.setMinimumWidth(max(map(label.fontMetrics().horizontalAdvance, words)) + 2)
        return self.table.minimumSize().width()

    def height_at_px(self, width_px: int) -> int:
        """The height it needs at a width."""
        layout = self.layout()
        assert layout is not None
        return layout.heightForWidth(width_px)


class SpotView(QWidget):
    """The spot's pictures and numbers: the side view upright at the right, as tall as the panel;
    at its left the picture along the light, and under that the text. The text takes the room it
    needs and the pictures, at one scale, are as large as that leaves them."""

    def __init__(self) -> None:
        super().__init__()
        self.pictures = SpotPictures(self)
        self.text = SpotText()
        self.scroll = QScrollArea(self)  # it scrolls only in a panel too small for the text alone
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # The panel's paper shows through it, not a scroll area's own colour
        self.scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self.scroll.setWidget(self.text)
        self.setMinimumSize(1, 40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:  # noqa: N802
        """No more than its least: the workspace gives it its room."""
        return self.minimumSize()

    def show_result(self, result: TwoPhotonSpot) -> None:
        """Show a spot there is."""
        self.text.show_result(result)
        self.pictures.show_result(result)
        self.arrange()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Share the room out again."""
        super().resizeEvent(event)
        self.arrange()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Again now that the labels have their fonts, which a style sheet sets when first seen."""
        super().showEvent(event)
        self.arrange()

    def arrange(self) -> None:
        """Put the pictures and the text in their places."""
        result = self.pictures.result
        if result is None:
            return
        room = self.rect().adjusted(VIEW_MARGIN_PX, 2, -VIEW_MARGIN_PX, -VIEW_MARGIN_PX)
        shape = float(result.across_um[-1] / result.along_um[-1])  # width over height
        self.pictures.setGeometry(self.rect())
        narrowest = self.text.narrowest_px()
        for tall in range(room.height(), math.ceil(SMALLEST_PICTURE_PX / shape), -2):
            wide = round(shape * tall)
            column = min(room.width() - wide - COLUMN_GAP_PX, WIDEST_TEXT_PX)
            under = room.height() - wide - PICTURE_GAP_PX
            if column >= max(narrowest, wide) and self.text.height_at_px(column) <= under:
                break
        else:  # no room for pictures worth looking at
            self.pictures.places = None
            self._put_text(room)
            self.pictures.update()
            return
        # In a panel wider than they need, the two columns stay together in its middle
        left = room.left() + (room.width() - column - COLUMN_GAP_PX - wide) // 2
        self.pictures.places = (
            QRectF(left, room.top(), wide, wide),
            QRectF(left + column + COLUMN_GAP_PX, room.top(), wide, tall),
        )
        self._put_text(QRect(left, room.top() + wide + PICTURE_GAP_PX, column, under))
        self.pictures.update()

    def _put_text(self, place: QRect) -> None:
        """Lay the text out in a place, narrower by a scroll bar where it is too high for it."""
        width_px = place.width()
        if self.text.height_at_px(width_px) > place.height():
            width_px -= self.scroll.verticalScrollBar().sizeHint().width()
        self.scroll.setGeometry(place)
        self.text.resize(width_px, max(self.text.height_at_px(width_px), place.height()))


class ScanView(QWidget):
    """The spot's widths and the signal against angle, in three plots that share the angle axis."""

    def __init__(self) -> None:
        super().__init__()
        self.plots = [pg.PlotWidget() for _plot in range(3)]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        heading = _label(SCAN_HEADING, palette.TEXT_SECONDARY, 9)
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(heading)
        for number, (plot_widget, name) in enumerate(
            zip(self.plots, ("x, y (µm)", "z (µm)", "signal"))
        ):
            style_plot(plot_widget, "", name)
            # Three plots would each ask for 480 px, and the window took them from the bench
            plot_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
            plot = plot_widget.getPlotItem()
            plot.getAxis("left").setWidth(48)
            if number < 2:
                plot.getAxis("bottom").setStyle(showValues=False)
                plot.layout.setContentsMargins(0, 2, PLOT_RIGHT_GAP_PX, 0)
            layout.addWidget(plot_widget, stretch=4 if number == 2 else 3)
        self.plots[2].setToolTip(SIGNAL_HINT)
        self.missing = _notice()  # why the curves have no points at some angles
        layout.addWidget(self.missing)
        self.legends = [
            add_legend(plot_widget.getPlotItem(), offset=(-5, 4)) for plot_widget in self.plots
        ]
        for legend in self.legends:
            legend.setColumnCount(2)  # one line, above the curves

    def show_result(self, result: TwoPhotonScan) -> None:
        """Draw the curves."""
        size_plot, length_plot, signal_plot = (each.getPlotItem() for each in self.plots)
        for plot, legend in zip((size_plot, length_plot, signal_plot), self.legends):
            plot.clear()
            legend.clear()
        for axis, plot, colour, name in (
            (1, size_plot, palette.TANGENTIAL, "y"),
            (0, size_plot, palette.SAGITTAL, "x"),
            (2, length_plot, palette.TANGENTIAL, "z"),
        ):
            # The first of two is the wider, so that it shows under the other where they agree
            _curve(plot, result.angles_deg, result.width_um[axis], colour, name, wide=axis == 1)
            _curve(plot, result.angles_deg, result.best_width_um[axis], colour, "", dashed=True)
        length_plot.plot(
            [],
            [],
            pen=pg.mkPen(palette.TEXT_MUTED, style=Qt.PenStyle.DashLine),
            name="perfect lens",
        )
        _curve(
            signal_plot,
            result.angles_deg,
            result.signal,
            palette.TANGENTIAL,
            "large object",
            wide=True,
        )
        _curve(signal_plot, result.angles_deg, result.peak_signal, palette.SAGITTAL, "tiny object")
        for plot, values in (
            (size_plot, [result.width_um[:2], result.best_width_um[:2]]),
            (length_plot, [result.width_um[2], result.best_width_um[2]]),
            (signal_plot, [result.signal, result.peak_signal]),
        ):
            plot.setYRange(0.0, 1.45 * max(float(np.nanmax(each)) for each in values), padding=0)
            plot.setXRange(0.0, float(result.angles_deg[-1]), padding=0.02)
        signal_plot.setLabel("bottom", with_scan_line(result.angle_label, result.scan_line))
        _show_notice(self.missing, missing_text(result))


class TwoPhotonPanel(QWidget):
    """The tab (see the module docstring). ``settings_changed`` asks the window for ``refresh``,
    when the view chosen is out of date."""

    settings_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.buttons = QButtonGroup(self)
        self.heading_controls = plot_choices(self.buttons, VIEWS)
        self.spot_view, self.scan_view = SpotView(), ScanView()
        self.message = _label("", palette.TEXT_SECONDARY, 11, wrap=True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setContentsMargins(24, 0, 24, 0)
        self.pages = QStackedWidget()
        for page in (self.message, self.spot_view, self.scan_view):
            self.pages.addWidget(page)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.heading_controls)
        layout.addWidget(self.pages, stretch=1)
        self.results: dict[str, TwoPhotonSpot | TwoPhotonScan | None] = dict.fromkeys(VIEWS)
        self.stale = dict.fromkeys(VIEWS, True)
        self._worker: _Worker | None = None
        self._choosing = False  # while a view is asked for: the design is the same
        self._stopped_hidden = False
        self.buttons.idToggled.connect(self._on_toggled)

    @property
    def view(self) -> str:
        """The view chosen, one of ``VIEWS``."""
        return VIEWS[self.buttons.checkedId()]

    def choose(self, view: str) -> None:
        """Show one of ``VIEWS``, as if its button were clicked."""
        self.buttons.button(VIEWS.index(view)).setChecked(True)

    def _on_toggled(self, _number: int, chosen: bool) -> None:
        if not chosen:
            return
        if self.stale[self.view]:
            self._choosing = True
            self.settings_changed.emit()
            self._choosing = False
        else:
            self.stop()  # the other view: chosen again, it starts anew
            self.show_result(self.results[self.view])

    def refresh(self, model: OpticalModel) -> None:
        """Trace the light of the view chosen and start working it out. The other view is then
        out of date, unless it was only the view that changed."""
        self.stop()
        self._stopped_hidden = False
        if self._choosing:
            self.stale[self.view] = True
        else:
            self.stale = dict.fromkeys(VIEWS, True)
        plan: TwoPhotonSpotPlan | TwoPhotonScanPlan
        finish: Callable
        if self.view == VIEWS[0]:
            plan, finish = model.prepare_two_photon_spot(), finish_two_photon_spot
        else:
            plan, finish = model.prepare_two_photon_scan(), finish_two_photon_scan
        if plan.result.unavailable_reason:
            self._keep(plan.result)
            return
        worker = _Worker(finish, plan, self)
        worker.finished.connect(lambda: self._on_finished(worker))
        self._worker = worker
        worker.start()
        QTimer.singleShot(WORKING_DELAY_MS, lambda: self._say_working(worker))

    def _say_working(self, worker: _Worker) -> None:
        """Say so while a slow result is worked out, rather than show the one before it."""
        if worker is self._worker:
            self.message.setText(WORKING_TEXTS[self.view])
            self.pages.setCurrentWidget(self.message)

    def _on_finished(self, worker: _Worker) -> None:
        # Its "finished" signal can arrive after another has replaced it: only the latest is drawn
        if worker is not self._worker:
            return
        self._worker = None
        worker.deleteLater()
        if worker.result is not None:
            self._keep(worker.result)
        elif worker.failure:
            self.message.setText(FAILED_TEXT.format(error=worker.failure))
            self.pages.setCurrentWidget(self.message)

    def _keep(self, result: TwoPhotonSpot | TwoPhotonScan) -> None:
        view = VIEWS[0] if isinstance(result, TwoPhotonSpot) else VIEWS[1]
        self.results[view], self.stale[view] = result, False
        if view == self.view:
            self.show_result(result)

    def show_result(self, result: TwoPhotonSpot | TwoPhotonScan | None) -> None:
        """Draw a result, or the sentence that says why there is none."""
        if result is None:
            return
        if result.unavailable_reason:
            self.message.setText(f"{result.unavailable_reason.rstrip('.')}.")
            self.pages.setCurrentWidget(self.message)
            return
        if isinstance(result, TwoPhotonSpot):
            self.spot_view.show_result(result)
            self.pages.setCurrentWidget(self.spot_view)
        else:
            self.scan_view.show_result(result)
            self.pages.setCurrentWidget(self.scan_view)

    def stop(self) -> None:
        """Stop working anything out (a change, a drag, or the window closing), waiting for it: a
        fraction of a second at most."""
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.requestInterruption()
            worker.wait()
            worker.deleteLater()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        """Stop working out what nobody sees."""
        super().hideEvent(event)
        if self._worker is not None:
            self.stop()
            self._stopped_hidden = True

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Start again what hiding it stopped."""
        super().showEvent(event)
        if self._stopped_hidden:
            self.settings_changed.emit()

    def wait(self) -> None:
        """Wait until what is being worked out is drawn (for tests and scripts)."""
        worker = self._worker
        if worker is not None:
            worker.wait()
            self._on_finished(worker)


def _label(
    text: str,
    colour: str,
    size_pt: int,
    bold: bool = False,
    right: bool = False,
    wrap: bool = False,
) -> QLabel:
    label = _Sentence() if wrap else QLabel()
    label.setText(text)
    weight = "bold " if bold else ""
    label.setStyleSheet(f"color: {colour}; font: {weight}{size_pt}pt;")
    label.setMinimumWidth(1)  # a long text never widens the panel
    if right:
        label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return label


def _unbroken(text: str) -> str:
    """A text whose lines do not end between "NA" and its number, or a number and its unit."""
    return re.sub(r"(?<=\bNA) (?=\d)|(?<=\d) (?=(?:µm|mm|deg)\b)", "\N{NO-BREAK SPACE}", text)


def _notice() -> QLabel:
    """A label for a sentence the user should not miss, hidden while there is none."""
    label = _Sentence()
    label.setStyleSheet(
        f"color: {palette.TEXT}; background: {palette.LOCK_TINT}; font: 9pt; padding: 3px 6px;"
    )
    label.hide()
    return label


def _show_notice(label: QLabel, text: str) -> None:
    label.setText(text)
    label.setVisible(bool(text))


def _curve(
    plot: pg.PlotItem,
    x: np.ndarray,
    y: np.ndarray,
    colour: str,
    name: str,
    dashed: bool = False,
    wide: bool = False,
) -> None:
    """A curve with its points marked, or a plain dashed one."""
    if not np.isfinite(y).any():
        return  # pyqtgraph cannot find the bounds of NaN alone
    if dashed:
        plot.plot(x, y, pen=pg.mkPen(colour, width=1, style=Qt.PenStyle.DashLine), connect="finite")
        return
    plot.plot(
        x,
        y,
        pen=pg.mkPen(colour, width=WIDE_PX if wide else 1.5),
        symbol="o",
        symbolSize=MARKER_SIZE + (2 if wide else 0),
        symbolBrush=pg.mkBrush(colour),
        symbolPen=pg.mkPen(None),
        name=name,
        connect="finite",
    )
