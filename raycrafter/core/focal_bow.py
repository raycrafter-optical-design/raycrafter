"""How large the bow or the tilt of a focal plane is at the sample of a scanning microscope (#646).

Where field curvature does not count as blur (``own_focus``), a design may still image a strongly
curved sheet: its edge then lies in another layer of the tissue than its middle. So the bow is always
said, and called large over ``LARGE_BOW_UM``.

A lens of focal length f and an objective of focal length F behind it bring a shift of the focus d at
the lens to the sample as n d (F / f)^2, n being the index there. For the image of a scan lens, f is
the tube lens's; for light judged behind an ideal lens, that lens's. What is not on the bench or in the
form is assumed: ``OBJECTIVE_MM``, ``TUBE_LENS_MM``, ``SCAN_LENS_MM`` and water. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core.pupil_wave import PERFECT_LENS_FOCAL_LENGTH_MM
from raycrafter.core.scanners import has_scanners
from raycrafter.core.state import EvaluatedState, OpticalState
from raycrafter.core.transmission import objective_elements

OBJECTIVE_MM = 15.0
TUBE_LENS_MM = 200.0
SCAN_LENS_MM = 50.0  # behind a relay from one scan mirror to the next
WATER_INDEX = 1.33
LARGE_BOW_UM = 10.0
TOO_CURVED = "the focal plane is more curved than allowed"
# The search goes by fewer rays than the check
BOW_SLACK = 1.03


def at_sample_um(
    shift_mm: float, focal_mm: float = TUBE_LENS_MM, objective_mm: float = OBJECTIVE_MM
) -> float:
    """How far the focus moves in the sample (um) for a shift of it in the focus of a lens of
    ``focal_mm``, the objective's partner."""
    return 1000.0 * WATER_INDEX * abs(shift_mm) * (objective_mm / focal_mm) ** 2


def parallel_at_sample_um(
    curving_per_mm: float, objective_mm: float | None = None, to_mirror: bool = False
) -> float:
    """The bow in the sample (um) of light that leaves nearly parallel, from how much the curvature
    of its wavefronts differs over the scan (1/mm). ``objective_mm``: of the objective it goes into,
    None for the assumed one. ``to_mirror``: it goes to a next scan mirror, and from there through an
    assumed scan lens and tube lens."""
    if to_mirror:
        return at_sample_um(curving_per_mm * SCAN_LENS_MM**2)
    focal_mm = OBJECTIVE_MM if objective_mm is None else objective_mm
    return 1000.0 * WATER_INDEX * abs(curving_per_mm) * focal_mm**2


def is_large(bow_um: float) -> bool:
    """Whether a bow should be pointed out even to those who do not mind a curved focal plane."""
    return bow_um > LARGE_BOW_UM


def is_over(bow_um: float | None, largest_um: float | None) -> bool:
    """Whether a bow breaks the limit asked for, if there is one; one that is not known does."""
    if largest_um is None:
        return False
    return bow_um is None or not bow_um <= BOW_SLACK * largest_um


def bow_words(bow_um: float, objective_mm: float = OBJECTIVE_MM, assumed: bool = True) -> str:
    """The bow in words, with the objective it goes by."""
    lens = f"an {'assumed ' if assumed else ''}objective of {objective_mm:g} mm"
    if not assumed:
        lens = f"your objective of {objective_mm:g} mm"
    large = "LARGE: " if is_large(bow_um) else ""
    return f"{large}about {bow_um:.1f} \u00b5m at the sample in water, with {lens}"


@dataclass(frozen=True)
class FocalSheet:
    """The curved or tilted sheet that a design's foci lie on, where each point is judged at its own.

    Attributes
    ----------
    bow_mm : float
        From the nearest focus to the farthest, along the axis at the image; NaN for light that
        leaves parallel, which has none.
    at_sample_um : float
        The same at the sample; NaN where no mirror scans, as the image may be anything's.
    text : str
        Both in a sentence, with what was assumed.
    """

    bow_mm: float
    at_sample_um: float
    text: str

    @property
    def is_large(self) -> bool:
        """Whether to point it out even to those who do not mind a curved focal plane."""
        return is_large(self.at_sample_um)


def focal_sheet(
    state: OpticalState, shifts_mm: np.ndarray, collimated: bool = False
) -> FocalSheet | None:
    """The sheet through the best foci of several fields, None with fewer than two.

    Parameters
    ----------
    state : OpticalState
        The bench: with an objective on it the image is the sample itself.
    shifts_mm : numpy.ndarray
        Each field's own focus from the image plane (``FocusedPoint.shift_mm``); NaN for none.
    collimated : bool
        True if the light leaves parallel and was judged behind a perfect lens. It is then taken to
        go straight into an objective.
    """
    found = np.asarray(shifts_mm, dtype=float)
    found = found[np.isfinite(found)]
    if found.size < 2:
        return None
    bow_mm = float(np.ptp(found))
    start = "Field curvature and tilt not counted: each point is judged at its own best focus"
    whole = (state.whole_design if isinstance(state, EvaluatedState) else None) or state
    if not has_scanners(whole):
        if collimated:
            return FocalSheet(float("nan"), float("nan"), start)
        return FocalSheet(
            bow_mm, float("nan"), f"{start}. These span {bow_mm:.3g} mm along the axis"
        )
    if collimated:
        at_sample = at_sample_um(bow_mm, PERFECT_LENS_FOCAL_LENGTH_MM)
        text = f"{start}. These span {bow_words(at_sample)}"
        return FocalSheet(float("nan"), at_sample, text)
    if objective_elements(state):
        at_sample = 1000.0 * bow_mm
        large = "LARGE: " if is_large(at_sample) else ""
        return FocalSheet(bow_mm, at_sample, f"{start}. These span {large}{at_sample:.1f} \u00b5m")
    at_sample = at_sample_um(bow_mm)
    text = (
        f"{start}. These span {bow_mm:.3g} mm at the image, {bow_words(at_sample)} "
        f"and a tube lens of {TUBE_LENS_MM:g} mm"
    )
    return FocalSheet(bow_mm, at_sample, text)
