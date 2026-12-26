"""The side view from above: the design's x-z section (#449, #576).

The side view shows the y-z section: the outline of each element cut by the y-z plane and the
rays of a fan across the pupil along y. Switched to the x-z section, it shows the bench from
above: each element cut by the x-z plane, and a fan along x drawn by its x (``analysis.trace_fast``
with ``fan_along="x"``).

**How.** Every element is turned about the axis by the same quarter turn, from +x towards +y
(``x_section_element``), on a copy made for drawing. What was at (x, y) is then at (-y, x), so the
code that draws the y-z section draws the design's x upwards, seen from +y (from above), as the y-z
section is seen from -x. As the bench is turned as one rigid body, nothing can be drawn turning in a
plane it does not turn in: a scanner that turns the beam about y swings in x-z and is seen from
above in y-z, and one that turns it about x the other way round. A round lens looks the same.

The rays are never turned before they are traced: they are the design's own, drawn by their x. A
beam leaning or scanned in y only therefore lies along the axis.

**Folded.** The folded side view (``folded_drawing``) draws a section only if every fold stays in
it (``folded_refusal``): y-z for folds up and down, x-z for folds to the sides.

Only the drawing changes: ``x_section_view`` is a copy of the design to draw, never one to edit
or trace. Texts that name a direction (a mirror's tag) are written from the design itself.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core import fold_path
from raycrafter.core.analysis import RayPaths
from raycrafter.core.cylinders import quarter_turned
from raycrafter.core.state import (
    AnyElement,
    Detector,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

Y_SECTION = "y"
X_SECTION = "x"

QUARTER_TURN_DEG = 90.0
CUBE_ROLLS = 4  # a cage cube's roll counts quarter turns


def other_section(section: str) -> str:
    """The section that is not ``section``."""
    return X_SECTION if section == Y_SECTION else Y_SECTION


def x_section_element(element: AnyElement) -> AnyElement:
    """The element turned about the axis by a quarter turn from +x towards +y, so that its y-z
    section is its x-z section where it was; itself if it looks the same turned. For drawing
    only."""
    if isinstance(element, PlacedMirror):
        return replace(element, turn_deg=(element.turn_deg + QUARTER_TURN_DEG) % 360.0)
    if isinstance(element, PlacedObstruction):
        return replace(
            element,
            width_mm=element.height_mm,
            height_mm=element.width_mm,
            centre_x_mm=0.0 - element.centre_y_mm,  # not -0.0
            centre_y_mm=element.centre_x_mm,
            vane_angle_deg=element.vane_angle_deg + QUARTER_TURN_DEG,
        )
    if isinstance(element, PlacedCubeSection):
        return replace(element, roll=(element.roll + 1) % CUBE_ROLLS)
    if isinstance(element, PlacedLens) and element.cube is not None:  # square: only its diagonal
        turn_deg = (element.cube.turn_deg + QUARTER_TURN_DEG) % 360.0
        return replace(element, cube=replace(element.cube, turn_deg=turn_deg))
    if isinstance(element, PlacedLens) and element.is_tilted:
        # A plate tilts about x or about y, never both (``plate_tilt``): the tilt's axis is
        # turned with it, x to y and y to -x.
        element = replace(
            element, tilt_x_deg=0.0 - element.tilt_y_deg, tilt_y_deg=element.tilt_x_deg
        )
    return quarter_turned(element)


def drawn_element(element: AnyElement, section: str) -> AnyElement:
    """An element, on the bench or about to be put there, as the side view draws it in
    ``section`` (Y_SECTION: itself)."""
    return x_section_element(element) if section == X_SECTION else element


def drawn_detector(detector: Detector, section: str) -> Detector:
    """The detector as the side view draws it: in the x-z section its two sides are swapped."""
    if section == Y_SECTION:
        return detector
    return replace(detector, width_mm=detector.height_mm, height_mm=detector.width_mm)


def x_section_view(state: OpticalState) -> OpticalState:
    """A copy of the design that, drawn as the side view draws a design, shows its x-z section:
    every element turned by a quarter turn (``x_section_element``), the image surface's two
    radii and the detector's two sides swapped. For drawing only."""
    detector = state.detector
    return replace(
        state,
        elements=[x_section_element(element) for element in state.elements],
        image_tangential_radius_mm=state.image_sagittal_radius_mm,
        image_sagittal_radius_mm=state.image_tangential_radius_mm,
        detector=None if detector is None else drawn_detector(detector, X_SECTION),
    )


def drawn_state(state: OpticalState, section: str) -> OpticalState:
    """The design as the side view draws it in ``section`` (Y_SECTION: itself)."""
    return x_section_view(state) if section == X_SECTION else state


def drawn_paths(field_paths: list[RayPaths], section: str) -> list[RayPaths]:
    """The fields' traced rays turned with ``drawn_state``, for a drawing that needs both their
    coordinates (the folded one)."""
    if section == Y_SECTION:
        return field_paths
    return [RayPaths(z=paths.z, y=paths.x, x=-paths.y) for paths in field_paths]


def folded_refusal(state: OpticalState, section: str) -> str:
    """Why the folded side view cannot draw the design in ``section``, in a few words; "" if it
    can: every fold must stay in the section's plane."""
    if fold_path.is_in_side_plane(drawn_state(state, section)):
        return ""
    return "Folds out of x/z" if section == X_SECTION else "Folds out of y/z"
