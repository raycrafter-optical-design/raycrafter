"""The context bar's focal length box of a lens whose power is tuned (a custom ETL): it shows a
power in dioptres as a focal length, "\u221e" for none, and says which power a typed focal length
is. It has no arrows, as focal lengths jump from one infinity to the other where the power passes
through 0: the power box beside it steps."""

from __future__ import annotations

from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import QDoubleSpinBox

INFINITY = "\u221e"
INFINITY_WORDS = {INFINITY, "inf", "infinity"}
LONGEST_MM = 1e6  # of the box; a longer focal length is shown as none


class FocalLengthBox(QDoubleSpinBox):
    """A focal length in mm; its value 0 stands for infinity."""

    def __init__(self) -> None:
        super().__init__()
        # No arrows, by the style sheet: setButtonSymbols(NoButtons) leaves a styled box a text
        # field 1 px wide.
        self.setObjectName("focalLengthBox")
        self.setToolTip("Focal length now")

    def show_power(self, power_dpt: float) -> None:
        """Show the focal length of a power, without emitting its change signals."""
        focal_mm = 0.0 if power_dpt == 0.0 else 1000.0 / power_dpt
        self.blockSignals(True)
        self.setValue(0.0 if abs(focal_mm) > LONGEST_MM else focal_mm)
        self.blockSignals(False)

    def stepBy(self, _steps: int) -> None:
        """No steps, by key or wheel either (module docstring)."""

    def textFromValue(self, value: float) -> str:
        """The number, or the sign of infinity."""
        return INFINITY if value == 0.0 else super().textFromValue(value)

    def valueFromText(self, text: str | None) -> float:
        """The number typed, or 0 for infinity."""
        return 0.0 if self._is_infinity(text) else super().valueFromText(text)

    def validate(self, text: str | None, position: int) -> tuple[QValidator.State, str, int]:
        """Accept infinity, as its sign or a word, beside the numbers."""
        typed = self._bare(text)
        if typed in INFINITY_WORDS:
            return QValidator.State.Acceptable, text or "", position
        if typed and any(word.startswith(typed) for word in INFINITY_WORDS):
            return QValidator.State.Intermediate, text or "", position
        state, fixed, position = super().validate(text, position)
        if state == QValidator.State.Acceptable and self.valueFromText(fixed) == 0.0:
            state = QValidator.State.Intermediate  # no lens has a focal length of 0
        return state, fixed, position

    def _bare(self, text: str | None) -> str:
        return (text or "").removesuffix(self.suffix()).strip().lower()

    def _is_infinity(self, text: str | None) -> bool:
        return self._bare(text) in INFINITY_WORDS
