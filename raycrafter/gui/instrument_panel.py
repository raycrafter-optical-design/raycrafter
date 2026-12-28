"""The panel of an instrument to be played with (#605): a slider or a list for each of its inputs,
which change the bench at once, what it gives, and a curve of it.

It slides over the plots, as the cage cubes' drawer does, while such an instrument is selected
(``InstrumentKind.explorer``); ``gui.instrument_actions`` opens it and rebuilds the instrument. All
that it says comes from the kind, so another instrument needs only an ``InstrumentExplorer``.

**Nothing waits for it.** A change is told once the mouse events that came with it are dealt with
(``CHANGE_DELAY_MS``), so a quick drag gives fewer steps and no queue. The numbers are worked out in the
rebuild, tens of milliseconds; the curve on a thread, and one that is no longer wanted is stopped.

**Before and after.** When the user starts to change another input, or comes back to one after
``PAUSE_S``, the curve then shown is kept, dashed, to compare with.

Every number stands in a room of its own, so none moves as it changes.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

import pyqtgraph as pg
from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentCurve,
    InstrumentKind,
    InstrumentResult,
)
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.instrument_settings import box_value, input_box, set_box_value
from raycrafter.gui.phantom_density import PhantomJob
from raycrafter.gui.scrolling_dialog import ContentScroller, Shrinkable
from raycrafter.gui.steady_text import draw_steady, steady_width
from raycrafter.gui.style import add_legend, section_label, serif_family, style_plot

DRAWER_SHARE = 0.62  # of the analysis width
CHANGE_DELAY_MS = 15
PAUSE_S = 1.5
SLIDER_STEPS = 400
SLIDER_MIN_WIDTH_PX = 80
INPUT_BOX_WIDTH_PX = 92
CHOICE_WIDTH_PX = 168
PLOT_MIN_HEIGHT_PX = 120
VERDICT_LINES = 3
WORKING = "working it out\u2026"


class ReadingRow(QWidget):
    """The results side by side, each a number under its name."""

    NAME_PX, VALUE_PX = 12, 19

    def __init__(self) -> None:
        super().__init__()
        self.readings: list[tuple[str, str]] = []
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _font(self, size_px: int) -> QFont:
        font = QFont(serif_family())
        font.setPixelSize(size_px)
        return font

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt's name)
        heights = (
            QFontMetrics(self._font(size)).height() for size in (self.NAME_PX, self.VALUE_PX)
        )
        return QSize(360, sum(heights) + 4)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    def show_readings(self, results: list[InstrumentResult]) -> None:
        """Show these results; what each says after its name is its value."""
        self.readings = [
            (result.label, result.text().removeprefix(f"{result.label} = ")) for result in results
        ]
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        """Each reading has a share of the width by its name, so none moves as they change."""
        if not self.readings:
            return
        painter = QPainter(self)
        name_font, value_font = self._font(self.NAME_PX), self._font(self.VALUE_PX)
        name_metrics, value_metrics = QFontMetrics(name_font), QFontMetrics(value_font)
        needed = [
            max(name_metrics.horizontalAdvance(name), steady_width(_widest(value), value_metrics))
            for name, value in self.readings
        ]
        gap = max(4.0, (self.width() - sum(needed)) / max(len(needed) - 1, 1))
        x = 0.0
        for (name, value), width in zip(self.readings, needed, strict=True):
            painter.setFont(name_font)
            painter.setPen(QColor(palette.TEXT_SECONDARY))
            painter.drawText(round(x), name_metrics.ascent(), name)
            font, metrics = value_font, value_metrics
            if steady_width(value, metrics) > width + gap:  # words in place of a number
                font, metrics = name_font, name_metrics
            painter.setFont(font)
            painter.setPen(QColor(palette.TEXT))
            baseline = name_metrics.height() + 2 + value_metrics.ascent()
            draw_steady(painter, round(x), baseline, value, metrics)
            x += width + gap


class InputRow:
    """One input: its name, a slider and a number box, or a list."""

    def __init__(self, spec: InputSpec, changed: Callable[[str], None]) -> None:
        self.spec = spec
        self.label = QLabel(spec.label)
        self.label.setToolTip(spec.description)
        self.box = input_box(spec)
        self.slider: QSlider | None = None
        self.limits = (0.0, 1.0)
        if isinstance(self.box, CurrentFirstComboBox):
            self.box.setFixedWidth(max(CHOICE_WIDTH_PX, self.box.width()))
            self.box.currentIndexChanged.connect(lambda _index: changed(spec.name))
            return
        self.box.setFixedWidth(INPUT_BOX_WIDTH_PX)
        self.box.setSingleStep(max(10.0**-spec.decimals, 0.01))
        self.box.valueChanged.connect(lambda _value: self._box_changed(changed))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, SLIDER_STEPS)
        self.slider.setMinimumWidth(SLIDER_MIN_WIDTH_PX)
        self.slider.setToolTip(spec.description)
        self.slider.valueChanged.connect(lambda step: self._slid(step, changed))

    def widgets(self) -> list[QWidget]:
        """Its label, slider (if any) and box."""
        return [self.label, *([] if self.slider is None else [self.slider]), self.box]

    def _slid(self, step: int, changed: Callable[[str], None]) -> None:
        low, high = self.limits
        value = low + (high - low) * step / SLIDER_STEPS
        near_zero = 0.6 * (high - low) / SLIDER_STEPS
        set_box_value(self.box, 0.0 if low < 0.0 < high and abs(value) < near_zero else value)
        changed(self.spec.name)

    def _box_changed(self, changed: Callable[[str], None]) -> None:
        self._place_slider()
        changed(self.spec.name)

    def _place_slider(self) -> None:
        if self.slider is None:
            return
        low, high = self.limits
        share = (float(box_value(self.box)) - low) / (high - low)
        self.slider.blockSignals(True)
        self.slider.setValue(round(min(max(share, 0.0), 1.0) * SLIDER_STEPS))
        self.slider.blockSignals(False)

    def show_value(self, value: InstrumentInput, limits: tuple[float, float] | None) -> None:
        """Show a value, and the range the slider goes over, without telling of a change."""
        set_box_value(self.box, value)
        if limits is not None and self.slider is not None and not self.slider.isSliderDown():
            self.limits = limits
        self._place_slider()

    def set_enabled(self, enabled: bool) -> None:
        """Grey it out where it changes nothing."""
        for widget in self.widgets():
            widget.setEnabled(enabled)


class InstrumentPanel(QWidget):
    """The panel (module docstring).

    Signals
    -------
    changed(dict, str)
        The user changed an input: every input by name, and which it was.
    systems_requested
        "Systems\u2026" was pressed: the list of instruments of this family.
    closed
        The panel's own Close.
    """

    changed = pyqtSignal(dict, str)
    systems_requested = pyqtSignal()
    closed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.kind: InstrumentKind | None = None
        self.inputs: dict[str, InstrumentInput] = {}
        self.rows: dict[str, InputRow] = {}
        self.curve: InstrumentCurve | None = None  # the one shown, and what it is of
        self.curve_inputs: dict[str, InstrumentInput] = {}
        self.before: InstrumentCurve | None = None
        self.before_text = ""
        self.gesture: tuple[str, float] = ("", 0.0)  # the input last changed, and when
        self.pending_name = ""
        self.refused = False  # the last change was, and the reason stands until the next
        self.job = PhantomJob(self)
        self.job.finished.connect(self._show_curve)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(CHANGE_DELAY_MS)
        self.timer.timeout.connect(self._tell)

        self.title_label = section_label("")
        self.systems_button = QPushButton("Systems\u2026")
        self.systems_button.setToolTip("Choose another one")
        self.reset_button = QPushButton("Reset")
        self.reset_button.setToolTip("Every setting as it was at first")
        self.close_button = QPushButton("Close")
        self.close_button.setToolTip("Back to the plots")
        heading = QHBoxLayout()
        heading.setSpacing(6)
        heading.addWidget(self.title_label)
        heading.addStretch()
        for button in (self.systems_button, self.reset_button, self.close_button):
            heading.addWidget(button)
        self.systems_button.clicked.connect(lambda _checked: self.systems_requested.emit())
        self.reset_button.clicked.connect(lambda _checked: self._reset())
        self.close_button.clicked.connect(lambda _checked: self.closed.emit())

        self.inputs_holder = QWidget()
        self.readings = ReadingRow()
        self.verdict_label = QLabel()
        self.verdict_label.setWordWrap(True)
        self.verdict_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._make_plot()

        self.right = QVBoxLayout()
        self.right.setSpacing(6)
        self.right.addWidget(self.readings)
        self.right.addWidget(self.verdict_label)
        self.right.addWidget(self.plot, stretch=1)
        self.right.addWidget(self.range_label)
        self.body = QHBoxLayout()
        self.body.setSpacing(18)
        self.body.addWidget(self.inputs_holder, stretch=4)
        self.body.addLayout(self.right, stretch=5)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 12, 10)
        layout.setSpacing(8)
        layout.addLayout(heading)
        self.scroller = ContentScroller(Shrinkable(self.body))  # in a low window
        layout.addWidget(self.scroller, stretch=1)

    # ------------------------------------------------------------------------- its parts

    def _make_plot(self) -> None:
        self.plot = pg.PlotWidget()
        style_plot(self.plot)
        self.plot.setMinimumHeight(PLOT_MIN_HEIGHT_PX)
        self.legend = add_legend(self.plot.getPlotItem(), offset=(12, -8))
        self.band = pg.LinearRegionItem(
            movable=False, brush=pg.mkBrush(_faint(palette.IMAGE, 34)), pen=pg.mkPen(None)
        )
        self.band.setZValue(-10)
        self.threshold_line = pg.InfiniteLine(
            angle=0, pen=pg.mkPen(palette.IMAGE, width=1, style=Qt.PenStyle.DotLine)
        )
        self.before_line = pg.PlotDataItem(
            pen=pg.mkPen(palette.TEXT_MUTED, width=1.6, style=Qt.PenStyle.DashLine)
        )
        self.line = pg.PlotDataItem(pen=pg.mkPen(palette.ACCENT, width=2.4))
        self.point = pg.ScatterPlotItem(
            size=11, pen=pg.mkPen(palette.PAPER, width=1.5), brush=pg.mkBrush(palette.KEY_PLANE)
        )
        for item in (self.band, self.threshold_line, self.before_line, self.line, self.point):
            self.plot.addItem(item)
        self.band.hide()
        self.range_label = QLabel()
        self.range_label.setFixedHeight(self.range_label.fontMetrics().height() + 2)
        self.range_label.setMinimumWidth(1)

    def _make_rows(self, kind: InstrumentKind) -> None:
        """A row for each input of this kind, in place of those of the one before."""
        old = self.inputs_holder
        self.inputs_holder = QWidget()
        grid = QGridLayout(self.inputs_holder)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)
        grid.setColumnStretch(1, 1)
        self.rows = {}
        for number, spec in enumerate(kind.inputs):
            row = InputRow(spec, self._input_changed)
            self.rows[spec.name] = row
            grid.addWidget(row.label, number, 0)
            if row.slider is None:
                grid.addWidget(row.box, number, 1, 1, 2, Qt.AlignmentFlag.AlignRight)
            else:
                grid.addWidget(row.slider, number, 1)
                grid.addWidget(row.box, number, 2)
        grid.setRowStretch(len(kind.inputs), 1)
        self.body.replaceWidget(old, self.inputs_holder)
        self.inputs_holder.show()  # Qt would show it later, and until then it has no width
        self.scroller.scroll_past_boxes()
        old.hide()
        old.deleteLater()

    # -------------------------------------------------------------------- what it is told

    def show_instrument(
        self,
        name: str,
        kind: InstrumentKind,
        inputs: Mapping[str, InstrumentInput],
        results: list[InstrumentResult],
    ) -> None:
        """Show an instrument as it is on the bench."""
        explorer = kind.explorer
        assert explorer is not None
        is_another_kind = self.kind is not kind
        if is_another_kind:
            self.kind = kind
            self.timer.stop()  # a change of the one before is not one of this
            self._make_rows(kind)
            self.curve = self.before = None
            self.gesture = ("", 0.0)
            self.job.forget()
            x_from, x_to, y_from, y_to = explorer.curve_limits
            self.plot.setXRange(x_from, x_to, padding=0.0)
            self.plot.setYRange(y_from, y_to, padding=0.0)
            self.plot.setLabel("bottom", explorer.curve_labels[0])
            self.plot.setLabel("left", explorer.curve_labels[1])
        self.title_label.setText(name)
        self.refused = self.refused and self.inputs == dict(inputs)
        self.inputs = dict(inputs)
        limits = explorer.slider_limits(inputs)
        for input_name, row in self.rows.items():
            # A change made a moment ago, which has not been told of yet, stands
            if not (self.timer.isActive() and input_name == self.pending_name):
                row.show_value(inputs[input_name], limits.get(input_name))
            row.set_enabled(explorer.is_used(input_name, inputs))
        shown = {result.name: result for result in results}
        self.readings.show_readings([shown[each] for each in explorer.readings])
        if not self.refused:
            verdict = explorer.verdict(inputs)
            self._say(verdict.text, palette.IMAGE if verdict.is_good else palette.TEXT)
        self.point.setData([explorer.here(results)[0]], [explorer.here(results)[1]])
        # Not at every step of a slider: it lays out the whole panel again
        if is_another_kind or self.scroller.is_too_narrow():
            self.scroller.keep_whole_width()
        self._ask_for_curve()

    def show_refusal(self, reason: str) -> None:
        """Say why the inputs just given make no instrument, and show those of the bench again."""
        assert self.kind is not None
        for name, row in self.rows.items():
            row.show_value(self.inputs[name], None)
        self.refused = True
        self._say(reason, palette.WARNING_TEXT)

    def _say(self, text: str, colour: str) -> None:
        # Room for the longest verdict, so that the curve below stays still. Asked of the label itself,
        # in its final font: a line may be higher there than its font's line spacing.
        self.verdict_label.ensurePolished()
        self.verdict_label.setText("\n".join("M" * VERDICT_LINES))
        self.verdict_label.setFixedHeight(self.verdict_label.sizeHint().height())
        self.verdict_label.setText(text)
        self.verdict_label.setStyleSheet(f"color: {colour};")

    # ------------------------------------------------------------------------- the changes

    def input_values(self) -> dict[str, InstrumentInput]:
        """Every input as the panel shows it; one that the user has not touched keeps the digits
        that its box does not show."""
        values = {}
        for name, row in self.rows.items():
            shown, held = box_value(row.box), self.inputs[name]
            if (
                not isinstance(held, str)
                and abs(float(shown) - held) < 0.51 * 10.0**-row.spec.decimals
            ):
                shown = held
            values[name] = shown
        return values

    def _input_changed(self, name: str) -> None:
        self.pending_name = name
        if not self.timer.isActive():
            self.timer.start()

    def _tell(self) -> None:
        """Tell of the change, and keep the curve as it was if it is the start of a new one."""
        assert self.kind is not None and self.kind.explorer is not None
        name, values = self.pending_name, self.input_values()
        if values == self.inputs:
            return
        self.refused = False
        now = time.monotonic()
        if name != self.kind.explorer.swept_input:
            last_name, last_time = self.gesture
            if (name != last_name or now - last_time > PAUSE_S) and self.curve is not None:
                self.before = self.curve
                self.before_text = self._setting_text(name, self.curve_inputs)
            self.gesture = (name, now)
        self.changed.emit(values, name)

    def _setting_text(self, name: str, inputs: Mapping[str, InstrumentInput]) -> str:
        assert self.kind is not None
        spec = self.kind.input_spec(name)
        return spec.text(inputs[name]).replace(" = ", " ")

    def _reset(self) -> None:
        """Every input at its default, but for which system it is."""
        assert self.kind is not None
        values = self.kind.default_inputs()
        if self.kind.presets:  # the choice of a system is not a setting of it
            chosen = {name for preset in self.kind.presets for name in preset.inputs}
            values.update({name: self.inputs[name] for name in chosen if name in values})
        if values != self.inputs:
            if self.curve is not None:
                self.before, self.before_text = self.curve, "Before the reset"
            self.gesture = ("", 0.0)
            self.refused = False
            self.changed.emit(values, "reset")

    # --------------------------------------------------------------------------- the curve

    def _curve_key(self) -> str:
        assert self.kind is not None and self.kind.explorer is not None
        swept = self.kind.explorer.swept_input
        settings = {name: value for name, value in self.inputs.items() if name != swept}
        return repr((self.kind.name, sorted(settings.items())))

    def _ask_for_curve(self) -> None:
        assert self.kind is not None and self.kind.explorer is not None
        explorer, inputs, key = self.kind.explorer, dict(self.inputs), self._curve_key()

        def work() -> tuple[InstrumentCurve | None, dict[str, InstrumentInput]]:
            return explorer.curve(inputs, lambda: self.job.latest_key != key), inputs

        if self.job.request(key, work):
            self.range_label.setText(f"{explorer.curve_title}: {WORKING}")

    def _show_curve(self, result: object) -> None:
        """Draw the curve that has been worked out."""
        if isinstance(result, Exception):
            self.curve = None
            self.line.setData([], [])
            self.band.hide()
            self.range_label.setText(str(result))
            return
        assert isinstance(result, tuple)
        curve, inputs = result
        if curve is None:  # stopped, and wanted after all
            self.job.shown_key = None
            self._ask_for_curve()
            return
        self.curve, self.curve_inputs = curve, inputs
        self.line.setData(curve.x, curve.y)
        self.threshold_line.setValue(curve.threshold)
        self.band.setVisible(curve.marked is not None)
        if curve.marked is not None:
            self.band.setRegion(curve.marked)
        self.legend.clear()
        if self.before is not None:
            self.before_line.setData(self.before.x, self.before.y)
            self.legend.addItem(self.line, "Now")
            self.legend.addItem(self.before_line, f"Before: {self.before_text}")
        else:
            self.before_line.setData([], [])
        self.legend.setVisible(self.before is not None)
        self.range_label.setText(curve.text)


def _widest(value: str) -> str:
    """What a reading is given room for: a length may gain a sign and digits, a ratio not."""
    return "+888 \u00b5m" if value.endswith("\u00b5m") or " " in value else "8.88"


def _faint(colour: str, alpha: int) -> QColor:
    faint = QColor(colour)
    faint.setAlpha(alpha)
    return faint
