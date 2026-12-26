"""The power of the beams, if the user gives it (``OpticalState.source_power_mw``, #592).

It changes no ray and no share: it only lets the light that lands on the detector be given in mW too
(``light_on_target``). It is that of each beam as it leaves the source plane. It has no Qt code.
"""

from __future__ import annotations

import math

from raycrafter.core.state import OpticalState

LARGEST_POWER_MW = 1e6


def check_power(power_mw: float) -> float:
    """The power, if it is one a beam can have; ValueError otherwise."""
    if not math.isfinite(power_mw) or not 0.0 < power_mw <= LARGEST_POWER_MW:
        raise ValueError(
            f"The power must be more than 0 and at most {LARGEST_POWER_MW:g} mW, not {power_mw:g}"
        )
    return float(power_mw)


def set_source_power(state: OpticalState, power_mw: float | None) -> None:
    """Set the power of each beam in mW; None for a design that says nothing of it."""
    state.source_power_mw = None if power_mw is None else check_power(power_mw)


def power_text(power_mw: float) -> str:
    """A power to three figures in the unit that suits it, e.g. "38.4 mW" or "120 \N{MICRO SIGN}W"."""
    if power_mw <= 0.0:
        return "0 mW"
    for unit, factor in (("W", 1e-3), ("mW", 1.0), ("\N{MICRO SIGN}W", 1e3)):
        value = power_mw * factor
        if value >= 0.9995:
            break
    else:
        unit, value = "nW", power_mw * 1e6
    decimals = max(0, 2 - math.floor(math.log10(value)))
    rounded = round(value, decimals)
    decimals = max(0, 2 - math.floor(math.log10(rounded))) if rounded > 0.0 else 2
    return f"{rounded:.{min(decimals, 2)}f} {unit}"
