"""How large the Strehl ratio can be where the aberrations are too large to work it out (#551).

Where the wavefront changes by more than ``pupil_wave.LARGEST_PHASE_STEP_WAVES`` from ray to ray,
the PSF's sum over the rays would be aliased, so no PSF or Strehl ratio is worked out. The
aberrations are then many waves, and the image is nearly the geometric spot blurred by
diffraction. Its peak is then about the light the rays bring within an Airy radius of the
brightest place, over the 0.838 of its light a perfect image puts within that radius
(``PERFECT_SHARE_WITHIN_AIRY``). The light within any circle of one Airy radius lies within the 3 x 3
squares of a grid of squares one Airy radius wide around it, so the most light in any 3 x 3
squares of that grid is at least the most in any such circle. That, over 0.838, is the estimate;
``STREHL_SAFETY`` times it is the bound given.

This is an estimate, not a theorem: a caustic (spherical aberration, a line focus) concentrates
light where the rays cross, and the true peak there depends on how the waves add. It was
checked against the peak of a finely sampled Fourier transform of the pupil for seven
aberrations (defocus, spherical aberration with and without the balancing defocus, coma,
astigmatism at its best focus and at a line focus) from 0.5 to 16 waves RMS, with an open
pupil and with obstructions of 0.5 and 0.7 of its radius: the estimate was 0.87 to 60 times
the true Strehl ratio wherever that was over 0.001, so twice it was always above it. (One far
smaller peak was above twice its estimate: 1.6e-4, the bright spot on the axis of an annulus
defocused by 16 waves RMS.)

The RMS wavefront error alone gives no such bound. Marechal's exp(-(2 pi sigma)^2) is far below
0.01 with a few waves of error, but the true Strehl ratio falls only as 1 / sigma at a caustic:
0.013 with 4 waves RMS at a line focus, 0.010 with spherical aberration (the same checks); and a
pupil half of which is perfect has a Strehl ratio of a quarter, however large the error on the
other half.

It has no Qt code.
"""

from __future__ import annotations

import math

import numpy as np

from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.tangent_plane import on_plane_mm

# The share of a perfect image's light within one Airy radius of its peak (an evenly lit circular
# pupil: 1 - J0(3.832)^2 - J1(3.832)^2).
PERFECT_SHARE_WITHIN_AIRY = 0.838
# The bound is this many times the estimate (see the module docstring).
STREHL_SAFETY = 2.0
# A bound this low is reported as a Strehl ratio of about 0.
ABOUT_ZERO = 0.01
# A bound this high says nothing worth saying (no Strehl ratio is then given at all).
NOTHING_KNOWN = 1.0


def strehl_upper_bound(wave: PupilWave) -> float:
    """The most the Strehl ratio of a wave too aberrated to work it out can be (see the module
    docstring): ``STREHL_SAFETY`` times the most light its rays bring into any 3 x 3 squares of
    a grid one (equivalent) Airy radius wide, as a share of their light, over
    ``PERFECT_SHARE_WITHIN_AIRY``; no more than 1. NaN with no light or no Airy radius."""
    light = wave.ray_light
    radius_mm = wave.shown_airy_radius_mm
    if not light.size or light.sum() <= 0.0 or not radius_mm > 0.0:
        return math.nan
    # Where the rays land, on a curved image along its tangent plane, as the PSF is (#570).
    landed_mm = on_plane_mm(wave.image_mm, wave.tangent, wave.chief_point_mm)
    squares = np.floor(landed_mm / radius_mm).astype(np.int64)
    squares -= squares.min(axis=0) - 1  # a free row and column on every side
    width = int(squares[:, 0].max()) + 2
    keys, place = np.unique(squares[:, 1] * width + squares[:, 0], return_inverse=True)
    square_light = np.bincount(place.ravel(), weights=light)
    around = np.zeros_like(square_light)
    for step in (-width - 1, -width, -width + 1, -1, 0, 1, width - 1, width, width + 1):
        found = np.searchsorted(keys, keys + step)
        present = found < keys.size
        present[present] = keys[found[present]] == keys[present] + step
        around[present] += square_light[found[present]]
    estimate = float(around.max() / light.sum()) / PERFECT_SHARE_WITHIN_AIRY
    return min(NOTHING_KNOWN, STREHL_SAFETY * estimate)


def is_known(bound: float) -> bool:
    """True if ``bound`` says something: a number below ``NOTHING_KNOWN``."""
    return bool(bound < NOTHING_KNOWN)


def reported_strehl(bound: float) -> float:
    """The Strehl ratio to report where only ``bound`` is known: 0 if it is at most
    ``ABOUT_ZERO`` (so that a plot of it keeps its point), else NaN."""
    return 0.0 if bound <= ABOUT_ZERO else math.nan


def bound_text(bound: float) -> str:
    """A bound as readouts show it: "≈ 0 (< 0.01)", or e.g. "< 0.03" (rounded up); "-" for NaN or
    a bound that says nothing."""
    if not bound < NOTHING_KNOWN:
        return "-"
    if bound <= ABOUT_ZERO:
        return f"≈ 0 (< {ABOUT_ZERO:g})"
    return f"< {rounded_up(bound):g}"


def rounded_up(value: float) -> float:
    """``value`` rounded up to one significant figure, e.g. 0.023 to 0.03."""
    scale = 10.0 ** math.floor(math.log10(value))
    return math.ceil(round(value / scale, 9)) * scale


def bound_note(bounds: np.ndarray) -> str:
    """What to say of the Strehl ratios that are too aberrated to work out, given their bounds
    (NaN where not needed); "" for none, or where they say nothing (``NOTHING_KNOWN``)."""
    bounds = bounds[bounds < NOTHING_KNOWN]
    if not bounds.size:
        return ""
    if bounds.max() <= ABOUT_ZERO:
        return (
            f"Strehl ratio ≈ 0 (below {ABOUT_ZERO:g}) where the aberrations are too large to "
            "work it out: estimated from the rays' light within an Airy radius"
        )
    return (
        "No Strehl ratio where the aberrations are too large to work it out; from the rays' "
        f"light within an Airy radius it is below {rounded_up(float(bounds.max())):g}"
    )
