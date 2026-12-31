"""Which wavelengths of a range are used at the same time, and so share one focus (#636).

A search for laser scanning is asked for a range of wavelengths. Mostly one of them is used at a time
and the focus is set again for it; now and then two are used at once, and then one focus must serve
both. A design can be very good at every wavelength by itself and poor for two together. So each
simulated build is judged for every ``Use``: each wavelength alone, each two together, and all of
them. That takes no more rays: what the focus does to each wavefront is known
(``build_model.BuildModel.strehl_in_groups``). It has no Qt code.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

Use = tuple[float, ...]  # the wavelengths (nm) that share one focus, shortest first

# A range is judged at its ends and at the multiples of a step between them. With 40 nm these have the
# usual laser lines 800, 920 and 1040 nm.
STEP_NM = 40.0
MOST_WAVELENGTHS = 9
NEAR_AN_END = 0.25  # of a step: a multiple nearer to an end than this is left out


def judged_wavelengths(wavelengths_nm: Sequence[float]) -> list[float]:
    """The wavelengths that the builds are judged at: of a range (its two ends and their middle) the
    ends and the round numbers between; any others as they were asked for."""
    asked = sorted(float(each) for each in wavelengths_nm)
    if len(asked) != 3 or not math.isclose(asked[1], (asked[0] + asked[2]) / 2.0, abs_tol=0.51):
        return asked
    low, high = asked[0], asked[2]
    step = STEP_NM * max(1, math.ceil((high - low) / STEP_NM / (MOST_WAVELENGTHS - 2)))
    first, last = math.ceil(low / step), math.floor(high / step)
    between = [step * number for number in range(first, last + 1)]
    far = NEAR_AN_END * step
    between = [each for each in between if low + far <= each <= high - far]
    return [low, *between, high] if between else asked


def uses_of(wavelengths_nm: Sequence[float]) -> list[Use]:
    """Each wavelength alone, then every two, then all of them if there are more than two."""
    each = [float(wavelength) for wavelength in wavelengths_nm]
    uses: list[Use] = [(one,) for one in each]
    uses += itertools.combinations(each, 2)
    if len(each) > 2:
        uses.append(tuple(each))
    return uses


def use_words(use: Use) -> str:
    """Such as "920 nm", "920 + 1040 nm", "780 to 1040 nm"."""
    if len(use) > 2:
        return f"{use[0]:g} to {use[-1]:g} nm"
    return " + ".join(f"{each:g}" for each in use) + " nm"


def lights_of(use: Use, wavelengths_nm: Sequence[float], points: int) -> np.ndarray:
    """The places of a use's lights in a list that has all points at the first wavelength, then all
    at the next (``tolerancing.FieldGrid.lights``)."""
    places = [list(wavelengths_nm).index(each) for each in use]
    return np.concatenate([np.arange(points) + place * points for place in places])
