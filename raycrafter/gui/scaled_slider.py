"""A slider with a number box beside it, for setting one value.

The context bar uses it for the focal length and the diameter of a paraxial lens, and the
field editor for a field's values. The slider covers the common values; the box beside it
takes any value in its (wider) range, and the handle then waits at the slider's end.

The scale is a power law from a minimum to a maximum: with an exponent of 1 it is linear,
and above 1 it gives small values more room, e.g. with an exponent of 1.5, 0 to 250 mm takes
40% of a 1000 mm slider, rather than 25%.

A signed slider (the focal length) moves the size of the value and keeps its sign; the
sign is changed in the box or with the context bar's sign button. A ``CentredSlider`` (e.g.
a beam's angle) has zero in its middle, which it snaps to.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QSizePolicy, QSlider, QWidget

from raycrafter.gui.undo_keys import leave_undo_keys_to_window

SLIDER_STEPS = 1000  # resolution of the slider
SLIDER_WIDTH_PX = 140
STRETCHING_SLIDER_MIN_WIDTH_PX = 80  # a slider that fills its space is never narrower
BOX_WIDTH_PX = 96  # room for "-9999.9 mm" and the arrows
ZERO_SNAP_STEPS = 12  # a centred slider this close to its middle is at zero


def value_at_position(
    position: float, slider_maximum: float, exponent: float, slider_minimum: float = 0.0
) -> float:
    """The value at a slider position from 0 (left end) to 1 (right end)."""
    return slider_minimum + (slider_maximum - slider_minimum) * position**exponent


def position_of_value(
    value: float, slider_maximum: float, exponent: float, slider_minimum: float = 0.0
) -> float:
    """The slider position (0 to 1) of a value's size; values beyond an end sit at that end."""
    fraction = (abs(value) - slider_minimum) / (slider_maximum - slider_minimum)
    return min(max(fraction, 0.0), 1.0) ** (1.0 / exponent)


class ScaledSlider(QWidget):
    """A power-law slider and a number box that show one value.

    Parameters
    ----------
    slider_maximum : float
        The value at the slider's right end.
    exponent : float
        Of the power law; above 1 gives small values more room.
    box_range : (float, float)
        What the box accepts.
    suffix : str
        Shown after the number in the box, e.g. " mm".
    signed : bool
        If True, the slider sets the size of the value and keeps its sign.
    minimum_size : float
        The smallest size the slider sets (e.g. where its left end would give 0).
    slider_minimum : float
        The value at the slider's left end.
    decimals : int
        Decimal places shown, and kept, by the box.
    slider_width_px : int or None
        A fixed width for the slider, or None for it to fill the space it is given.
    box_width_px : int
        The width of the box.

    Signals
    -------
    value_changed(float)
        The user moved the slider or changed the box. Not emitted by ``set_value``.
    drag_finished
        The slider's handle was released after being dragged.
    """

    value_changed = pyqtSignal(float)
    drag_finished = pyqtSignal()

    def __init__(
        self,
        slider_maximum: float,
        exponent: float,
        box_range: tuple[float, float],
        suffix: str = " mm",
        signed: bool = False,
        minimum_size: float = 0.1,
        slider_minimum: float = 0.0,
        decimals: int = 1,
        slider_width_px: int | None = SLIDER_WIDTH_PX,
        box_width_px: int = BOX_WIDTH_PX,
    ) -> None:
        super().__init__()
        self.slider_maximum = slider_maximum
        self.slider_minimum = slider_minimum
        self.exponent = exponent
        self.signed = signed
        self.minimum_size = minimum_size

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, SLIDER_STEPS)
        self.box = QDoubleSpinBox()
        self.box.setRange(*box_range)
        self.box.setDecimals(decimals)
        self.box.setSuffix(suffix)
        self.box.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.box.setFixedWidth(box_width_px)
        leave_undo_keys_to_window(self.box)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.slider)
        layout.addWidget(self.box)
        if slider_width_px is None:
            self.slider.setMinimumWidth(STRETCHING_SLIDER_MIN_WIDTH_PX)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        else:
            self.slider.setFixedWidth(slider_width_px)
            # Only as wide as the slider and box: spare width would open a gap between them.
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.slider.valueChanged.connect(self._on_slider_moved)
        self.slider.sliderReleased.connect(self.drag_finished.emit)
        self.box.valueChanged.connect(self._on_box_changed)

    def value(self) -> float:
        """The value shown in the box."""
        return self.box.value()

    def set_value(self, value: float) -> None:
        """Show a value (e.g. the selected lens's) without emitting ``value_changed``."""
        self.box.blockSignals(True)
        self.box.setValue(value)
        self.box.blockSignals(False)
        self._place_handle(value)

    def is_dragging(self) -> bool:
        """True while the mouse holds the slider's handle."""
        return self.slider.isSliderDown()

    def end_drag(self) -> None:
        """Let go of the handle, as a release of the mouse does."""
        self.slider.setSliderDown(False)  # reports sliderReleased if it was held

    def setToolTip(self, text: str) -> None:  # noqa: N802 (Qt's name)
        """The same tooltip on the slider and the box."""
        self.slider.setToolTip(text)
        self.box.setToolTip(text)

    def value_of_step(self, step: int) -> float:
        """The value that the slider at ``step`` (0 to SLIDER_STEPS) stands for."""
        size = value_at_position(
            step / SLIDER_STEPS, self.slider_maximum, self.exponent, self.slider_minimum
        )
        size = max(size, self.minimum_size)
        return -size if (self.signed and self.box.value() < 0) else size

    def step_of_value(self, value: float) -> int:
        """Where the handle goes for a value: a step from 0 to SLIDER_STEPS."""
        position = position_of_value(value, self.slider_maximum, self.exponent, self.slider_minimum)
        return round(position * SLIDER_STEPS)

    def _place_handle(self, value: float) -> None:
        self._set_step(self.step_of_value(value))

    def _set_step(self, step: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(step)
        self.slider.blockSignals(False)

    def _on_slider_moved(self, step: int) -> None:
        """Turn the slider position into a value, show it and report it."""
        self.box.blockSignals(True)  # the box's own signal would move the handle back
        self.box.setValue(self.value_of_step(step))
        self.box.blockSignals(False)
        self.value_changed.emit(self.box.value())

    def _on_box_changed(self, value: float) -> None:
        self._place_handle(value)
        self.value_changed.emit(value)


class CentredSlider(ScaledSlider):
    """A linear slider from -``slider_maximum`` to +``slider_maximum``, snapping to zero.

    Parameters
    ----------
    slider_maximum : float
        The value at the right end; the left end is its negative.
    box_range : (float, float)
        What the box accepts.
    **settings
        As for ``ScaledSlider`` (suffix, decimals and widths).
    """

    def __init__(self, slider_maximum: float, box_range: tuple[float, float], **settings) -> None:
        super().__init__(slider_maximum, 1.0, box_range, **settings)

    def value_of_step(self, step: int) -> float:
        """The value at ``step``; zero near the middle."""
        from_middle = step - SLIDER_STEPS // 2
        if abs(from_middle) <= ZERO_SNAP_STEPS:
            return 0.0
        return self.slider_maximum * from_middle / (SLIDER_STEPS // 2)

    def step_of_value(self, value: float) -> int:
        """The handle's step for a value; values beyond an end sit at that end."""
        fraction = min(max(value / self.slider_maximum, -1.0), 1.0)
        return round((1.0 + fraction) * (SLIDER_STEPS // 2))

    def _on_slider_moved(self, step: int) -> None:
        if self.value_of_step(step) == 0.0:
            self._set_step(SLIDER_STEPS // 2)  # the handle jumps to the middle: it has snapped
        super()._on_slider_moved(step)
