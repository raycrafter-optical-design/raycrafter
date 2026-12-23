"""The side view from above: the design's x-z section (#449).

The side view shows the y-z section: the outline of each element cut by the y-z plane and the
rays of a fan across the pupil along y. Switched to the x-z section, it shows the bench from
above: each element cut by the x-z plane, and a fan along x drawn by its x (``analysis.trace_fast``
with ``fan_along="x"``). A round lens looks the same; a rectangular aperture and a cylindrical or
rectangular lens show their other section, which is that of the same lens turned by a further quarter turn
(``cylinders.x_section_state``); the image surface its sagittal curve, the detector its width.
The fields are not turned: a beam leaning in y is seen from above as it is, not leaning.

Only the drawing changes: ``x_section_view`` is a copy of the design to draw, never one to edit
or trace. It is refused for what is drawn in y-z only (``x_section_refusal``): mirrors (they fold
the light in the y-z plane), scanning, obstructions with their vanes, cage cubes and tilted plates.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core import scanners
from raycrafter.core.cylinders import x_section_state
from raycrafter.core.state import (
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

Y_SECTION = "y"
X_SECTION = "x"


def x_section_refusal(state: OpticalState) -> str:
    """Why the side view cannot show the design's x-z section, in a few words; "" if it can."""
    elements = state.elements
    if any(isinstance(element, PlacedMirror) for element in elements):
        return "Not with mirrors"
    if scanners.has_scanners(state):
        return "Not with scanning"
    if any(isinstance(element, PlacedObstruction) for element in elements):
        return "Not with obstructions"
    if any(isinstance(element, PlacedCubeSection) for element in elements):
        return "Not with cage cubes"
    if any(isinstance(element, PlacedLens) and element.is_tilted for element in elements):
        return "Not with tilted plates"
    return ""


def x_section_view(state: OpticalState) -> OpticalState:
    """A copy of the design that, drawn as the side view draws a design, shows its x-z section:
    every cylindrical or rectangular lens and rectangular aperture turned by a further quarter
    turn, the image surface's two radii and the detector's two sides swapped. For drawing only."""
    turned = x_section_state(state)
    detector = state.detector
    if detector is not None:
        detector = replace(detector, width_mm=detector.height_mm, height_mm=detector.width_mm)
    return replace(
        turned,
        image_tangential_radius_mm=state.image_sagittal_radius_mm,
        image_sagittal_radius_mm=state.image_tangential_radius_mm,
        detector=detector,
    )


def drawn_state(state: OpticalState, section: str) -> OpticalState:
    """The design as the side view draws it in ``section`` (Y_SECTION: itself)."""
    return x_section_view(state) if section == X_SECTION else state
