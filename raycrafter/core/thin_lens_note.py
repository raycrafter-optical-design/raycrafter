"""Says where an ideal thin lens makes an aberrated beam look better than an objective would.

A paraxial lens bends its rays by the tangent law. Behind it each step of the wavefront error is cos^3 of
what it was in front (``sine_lens``), where an objective, which obeys the sine condition, keeps it as it
was. So at a strong thin lens the RMS wavefront error comes out too small and the Strehl ratio too high:
0.34 for 0.26 in the corner of a scan that fills an f = 12 mm lens with 9 mm of light. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.state import BeamField, OpticalState, PlacedLens, PlacedMirror

KEPT_ENOUGH = 0.97  # of the wavefront error: what an f = 50 mm lens keeps of that beam is 0.99
SMALL_RMS_WAVES = 0.03  # a Strehl ratio of 0.96: no matter how much of it is hidden
THIN_LENS_SHORT = "Strehl reads high"
THIN_LENS_NOTE = (
    "The Strehl ratio reads too high here, and the RMS wavefront too low: a paraxial lens this strong "
    "hides part of the aberrations, which an objective would not. Put a datasheet objective in its "
    "place, or judge the light in front of it, with the evaluation plane"
)


def thin_lens_note(state: OpticalState, waves: Sequence[PupilWave]) -> str:
    """``THIN_LENS_NOTE`` if the last lens of the bench is an ideal thin one that hides more than
    ``KEPT_ENOUGH`` allows of the error of some of these ``waves``, which it focuses; else ""."""
    if not isinstance(state.selected_field, BeamField) or not _ends_in_thin_lens(state):
        return ""
    hides = any(
        wave.has_image and wave.rms_waves > SMALL_RMS_WAVES and share_kept(wave) < KEPT_ENOUGH
        for wave in waves
        if not wave.unavailable_reason
    )
    return THIN_LENS_NOTE if hides else ""


def share_kept(wave: PupilWave) -> float:
    """The mean of cos^3 over the rays of a wave, each by its brightness."""
    sine_squared = (wave.cosine_l**2 + wave.cosine_m**2) / wave.image_index**2
    cosine = np.sqrt(np.clip(1.0 - sine_squared, 0.0, 1.0))
    return float(np.average(cosine**3, weights=wave.amplitude))


def _ends_in_thin_lens(state: OpticalState) -> bool:
    for element in reversed(state.elements):
        if isinstance(element, PlacedMirror) and element.radius_mm is not None:
            return False
        if isinstance(element, PlacedLens) and element.window is None:
            return element.is_ideal_thin_lens and not element.sine_condition
    return False
