"""What setting the scanner does for a found design (#625): plain figures that a saved search keeps. They
are worked out in ``scanner_setting``. It has no Qt code."""

from __future__ import annotations

import math
from dataclasses import dataclass

from raycrafter.core.build_limits import FIXED_THERE, IN_XY, IN_XYZ

NEEDS, FIXED = "Needs x and y centring", "As sharp with a fixed scanner"


@dataclass(frozen=True)
class ScannerFigures:
    """What setting the scanner does for one design. Shares are 0 to 1, NaN where not known.

    Attributes
    ----------
    moves : str
        How it can be moved (``build_limits.MOVES``).
    gain : float
        What setting it adds to the median Strehl ratio; for a scanner that cannot be moved, what centring
        it in x and y would add.
    needs_centring : bool
        True if that is worth it.
    light, light_low : float
        The light into the aperture at the worst angle, as the scanner can be set: the middle build, and
        what nine in ten reach.
    light_unset : float
        The same of the middle build with the scanner where it was put.
    travel_xy_mm, travel_z_mm : float
        How far it has to go, either way, in nine builds of ten.
    distance_mm : float
        From the scanner to the first lens, in the design.
    """

    moves: str
    gain: float
    needs_centring: bool
    light: float = math.nan
    light_low: float = math.nan
    light_unset: float = math.nan
    travel_xy_mm: float = math.nan
    travel_z_mm: float = math.nan
    distance_mm: float = math.nan

    @property
    def label(self) -> str:
        """Whether the design needs it, in a few words."""
        return NEEDS if self.needs_centring else FIXED

    @property
    def is_moved(self) -> bool:
        """True if the user can move it, so that the design is judged with it set."""
        return self.moves != FIXED_THERE

    @property
    def knows_light(self) -> bool:
        return math.isfinite(self.light)


def setting_steps(figures: ScannerFigures, onto: str) -> list[tuple[str, float]]:
    """How the scanner is set on the bench, step by step, each with the travel it needs (mm, either way).

    ``onto``: where a relay brings the light, "the back aperture"; empty behind a scan lens alone."""
    steps = []
    if figures.moves in (IN_XY, IN_XYZ):
        target = onto or "a target in the scan lens\u2019s mount"
        steps.append(
            (
                f"Park the scanner at its centre and move it in x and y until the beam is centred on {target}",
                _travel(figures.travel_xy_mm),
            )
        )
    if figures.moves == IN_XYZ:
        steps.append(
            (
                f"Let it scan and move it in z until the beam stands still on {onto}"
                if onto
                else f"Move it in z until it is {figures.distance_mm:.1f} mm from the first lens",
                _travel(figures.travel_z_mm),
            )
        )
    return steps


def _travel(needed_mm: float) -> float:
    """The next half millimetre up, but for a hair."""
    return 0.5 * math.ceil(2.0 * (needed_mm - 0.05)) if math.isfinite(needed_mm) else 1.0
