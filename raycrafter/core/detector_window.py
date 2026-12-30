"""The window that a detector has of its own, in the searches for light on it (#593).

Some detectors have a flat window in their housing (``detector_parts``: ``DetectorPart.window``).
In the searches, in the simulated builds and on the page that compares collection paths it is part of
the detector: ``window_data`` gives ``collection_trace`` its thickness, index and what it passes at
each angle. So every design is measured behind the same one. On the bench of a design found it is an
ordinary window (``add_window``), which the bench's own analyses follow like any other.

``without_window`` takes it off a bench again, before such a bench is measured: also the one that a user
put in front of a detector by hand, so that it does not count twice. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from raycrafter.core.collection_trace import COSINE_STEPS
from raycrafter.core.detector_parts import DetectorPart, is_own_window, own_window_label
from raycrafter.core.face_reflection import VARIANTS, face_reflectance
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.ray_losses import design_faces
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.windows import make_window

SMALLEST_COSINE = 1.0e-6


def make_own_window(part: DetectorPart, image_z_mm: float) -> PlacedLens:
    """A detector's window as an element, where it is with the active area at ``image_z_mm``."""
    window = part.window
    assert window is not None
    front_z = image_z_mm - part.active_depth_mm + window.from_mm
    made = make_window(
        window.diameter_mm, window.thickness_mm, window.material, window.coating, front_z
    )
    return replace(made, label=own_window_label(part))


def add_window(state: OpticalState, part: DetectorPart | None) -> None:
    """Put a detector's own window on the bench; nothing if it has none."""
    if part is not None and part.window is not None:
        state.elements.append(make_own_window(part, state.image_z))


def without_window(
    state: OpticalState, part: DetectorPart | None
) -> tuple[OpticalState, PlacedLens | None]:
    """The bench without the detector's own window, and that window; the same bench and None if it
    has none."""
    if part is None or not state.elements:
        return state, None
    last = state.elements[-1]
    if not isinstance(last, PlacedLens) or not is_own_window(last, part, state.image_z):
        return state, None
    return replace(state, elements=state.elements[:-1]), last


def window_data(part: DetectorPart | None, wavelengths_nm: Sequence[float]) -> list[float]:
    """The window as ``collection_trace.PathData.detector`` has it: thickness, distance of its back in
    front of the active area, index, then for each variant what both faces pass, by the cosine of the
    light's angle in air. Index and share are means over the wavelengths. No window: thickness 0."""
    passes = np.ones((VARIANTS, COSINE_STEPS + 1))
    window = None if part is None else part.window
    if part is None or window is None:
        return [0.0, 0.0, 1.0, *passes.ravel()]
    alone = OpticalState(elements=[make_own_window(part, 100.0)], image_z=100.0)
    outside = np.maximum(np.linspace(0.0, 1.0, COSINE_STEPS + 1), SMALLEST_COSINE)
    index = float(np.mean(refractive_index(window.material, np.asarray(wavelengths_nm, float))))
    shares = []
    for wavelength_nm in wavelengths_nm:
        front, back = design_faces(alone, float(wavelength_nm))
        inside = np.sqrt(1.0 - (1.0 - outside**2) / front.index_after**2)
        shares.append(
            (1.0 - face_reflectance(front, outside, inside))
            * (1.0 - face_reflectance(back, inside, outside))
        )
    behind_mm = part.active_depth_mm - window.from_mm - window.thickness_mm
    return [window.thickness_mm, behind_mm, index, *np.mean(shares, axis=0).ravel()]
