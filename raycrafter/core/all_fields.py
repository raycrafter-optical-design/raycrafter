"""Changing one value of every field at once, for the context bar's "All fields".

What the one value shown means depends on the value:

- an angle or an object point's height y: the value of the outermost field (the largest
  size), and the others scale with it, so the fields keep their spread;
- an offset: that of the first field, and the others shift with it by the same amount;
- anything else (width, NA): every field gets the value.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from raycrafter.core import fields
from raycrafter.core.state import OpticalState

SCALED_ATTRIBUTES = ("angle_deg", "height_y_mm")
SHIFTED_ATTRIBUTES = ("offset_mm",)


@dataclass(frozen=True)
class FieldSpread:
    """How the fields' values are spread: each field's as a share of the reference field's."""

    reference: int  # the outermost field, whose value stands for them all
    ratios: tuple[float, ...]

    def fits(self, values: list[float]) -> bool:
        """True if ``values`` are still spread this way."""
        if len(values) != len(self.ratios):
            return False
        top = values[self.reference]
        return all(
            math.isclose(value, ratio * top, rel_tol=1e-9, abs_tol=1e-9)
            for value, ratio in zip(values, self.ratios)
        )


def field_spread(values: list[float], previous: FieldSpread | None = None) -> FieldSpread:
    """The spread of the fields' values: ``previous`` while the values still have it, so that
    passing through zero (a slider dragged across the axis) keeps the spread.

    With every field at zero and no spread to remember, each takes the value chosen.
    """
    if previous is not None and previous.fits(values):
        return previous
    reference = max(range(len(values)), key=lambda each: (abs(values[each]), values[each]))
    top = values[reference]
    if top == 0.0:
        return FieldSpread(0, (1.0,) * len(values))
    return FieldSpread(reference, tuple(value / top for value in values))


def shown_value(state: OpticalState, attribute: str, spread: FieldSpread | None = None) -> float:
    """The one value that stands for all the fields' ``attribute``."""
    values = [getattr(light, attribute) for light in state.fields]
    if attribute in SCALED_ATTRIBUTES:
        return values[(spread or field_spread(values)).reference]
    return values[0]


def set_all_fields(
    state: OpticalState, attribute: str, value: float, spread: FieldSpread | None = None
) -> None:
    """Change ``attribute`` of every field so that the value standing for them is ``value``.

    Raises
    ------
    ValueError
        If any field refuses its new value (``fields.set_field_value``); no field is changed.
    """
    values = [getattr(light, attribute) for light in state.fields]
    if attribute in SCALED_ATTRIBUTES:
        spread = spread or field_spread(values)
        new_values = [ratio * value for ratio in spread.ratios]
    elif attribute in SHIFTED_ATTRIBUTES:
        new_values = [each + value - values[0] for each in values]
    else:
        new_values = [value] * len(values)

    before = copy.deepcopy(state.fields)
    try:
        for index, new_value in enumerate(new_values):
            fields.set_field_value(state, index, attribute, new_value)
    except ValueError:
        state.fields[:] = before
        raise
