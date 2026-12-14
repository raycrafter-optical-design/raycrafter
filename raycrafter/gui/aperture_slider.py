"""The context bar's slider for an aperture's diameter: closed at the left, open at the right.

An open aperture follows the rays, so the slider's right end stands for the diameter it
would have then (``FastTrace.aperture_open_diameters_mm``), and dragging the handle there
opens it. The box shows the diameter, marked "open" while it is; a diameter typed in it, even
a larger one, sets the aperture.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal

from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.gui.scaled_slider import SLIDER_STEPS, ScaledSlider

LARGEST_DIAMETER_MM = 9999.9  # the box takes any diameter up to this
BOX_WIDTH_PX = 158  # "9999.99 mm (open)" and the arrows, in Linux's wider serif too
SET_SUFFIX = " mm"
OPEN_SUFFIX = " mm (open)"


class ApertureSlider(ScaledSlider):
    """A slider and box for one aperture's diameter.

    Signals
    -------
    diameter_changed(object)
        The user set a diameter in mm, or opened the aperture (None).
    """

    diameter_changed = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__(
            DEFAULT_OPEN_DIAMETER_MM,
            1.0,
            (0.0, LARGEST_DIAMETER_MM),
            suffix=SET_SUFFIX,
            minimum_size=0.0,
            decimals=2,
            box_width_px=BOX_WIDTH_PX,
        )
        self.can_open = True  # False while the aperture shown is the stop
        self.setToolTip(
            "Diameter of the aperture: 0 is closed; the slider's right end is open, which\n"
            "follows the rays and blocks none of them"
        )

    def show_aperture(
        self,
        diameter_mm: float | None,
        open_diameter_mm: float,
        can_open: bool = True,
        no_size: bool = False,
    ) -> None:
        """Show an aperture's diameter (None: open), without emitting ``diameter_changed``.

        With ``can_open`` False (the aperture is the stop), the slider's right end is just
        the diameter ``open_diameter_mm``. With ``no_size`` (a back aperture that only marks
        a plane) the box says so instead of giving the diameter that follows the rays. Nothing
        moves while the handle is held: it is where the user has it.
        """
        if self.is_dragging():
            return
        self.can_open = can_open
        self.slider_maximum = open_diameter_mm
        self._show_open(diameter_mm is None)
        # A spin box shows its special text in place of its lowest value.
        self.box.setSpecialValueText("no size set" if no_size else "")
        if no_size:
            self.set_value(0.0)
            self._set_step(SLIDER_STEPS)
        elif diameter_mm is None:
            self.set_value(open_diameter_mm)
            self._set_step(SLIDER_STEPS)
        else:
            self.set_value(diameter_mm)

    def _show_open(self, is_open: bool) -> None:
        self.box.setSuffix(OPEN_SUFFIX if is_open else SET_SUFFIX)

    def _on_slider_moved(self, step: int) -> None:
        """The handle moved: set that diameter, or open the aperture at the right end."""
        is_open = self.can_open and step >= SLIDER_STEPS
        self._show_open(is_open)
        self.box.blockSignals(True)
        self.box.setValue(self.value_of_step(step))
        self.box.blockSignals(False)
        self.diameter_changed.emit(None if is_open else self.box.value())

    def _on_box_changed(self, value: float) -> None:
        """A diameter was typed or stepped to: the aperture is set to it."""
        self._show_open(False)
        self._place_handle(value)
        self.diameter_changed.emit(value)
