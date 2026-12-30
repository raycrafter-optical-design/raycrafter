"""Detectors chosen by name (#593): a maker's active area, and the housing in front of it.

A named detector (``Detector.part_number``) is one of the packaged list, ``detector_parts.json``,
which gives the source of every number and says which are derived and not stated. Its shape and
size are the part's. A custom one may have a housing of the user's own (``Detector.housing``),
which counts in all of this as a named one's does (``part_of``). The openings belong to the
detector: they are not elements of the bench, so they cannot be moved or lost, and go where the
image plane goes.

**The openings clip the light.** An opening is a round hole about the axis, from one depth to
another, depths being measured along the light from the housing's front. The active area lies on
the image plane, so an opening is in front of that plane by the active area's depth less its own.
A ray reaches the active area only if it is inside every opening at both ends (a straight ray
inside both ends of a cylinder is inside all of it). The light is straight between the last
element that bends it and the image, so where a ray was at an opening is found by going back along
it from where it meets the image surface (``clears_housing``). The front of the housing is taken to
block everything outside its first opening.

An element standing inside the housing gets a warning (``housing_warnings``). An opening in front
of the back of the last element that bends the light is then left out, as the ray was not straight
from there on: that never happens without the warning.

What is counted this way is the light *on the detector* (``analysis.compute_detector``,
``collection``, ``phantom_footprint``, ``scattered_collection``; in the last three, light that the
housing stops does not reach the image plane either). The analyses of the image itself (spots,
MTF, the footprint of the fields' own rays) do not know the housing. A window counts only as an
opening: the light has no loss or shift there. The searches for light on a detector do count its
own window (``DetectorPart.window``, ``detector_window``), and put it on the bench of what they find.

It has no Qt code.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import asdict, astuple, dataclass, replace
from pathlib import Path

import numpy as np

from raycrafter.core.element_drawing import lens_outline
from raycrafter.core.image_surface import image_sag_mm, image_shape
from raycrafter.core.state import (
    AnyElement,
    Detector,
    DetectorHousing,
    DetectorShape,
    HousingOpening,
    HousingWindow,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    bends_nothing,
)

CUSTOM = "custom"  # in place of a part number: a detector whose shape and sizes are free
PARTS_FILE = Path(__file__).with_name("detector_parts.json")
# A ray exactly on an opening's edge passes, as at every rim (``optic_builder``).
RIM_TOLERANCE_MM = 1e-9
NEAR_ITS_SEAT_MM = 5.0  # a window like the detector's own and further off is another


@dataclass(frozen=True)
class DetectorPart:
    """A maker's detector, as the packaged list has it, or the user's own with its housing.

    Attributes
    ----------
    maker, part_number, description : str
        Who makes it, its name, and what it is in a few words.
    shape : DetectorShape
        Of its active area.
    diameter_mm : float or None
        Of a round active area.
    width_mm, height_mm : float or None
        Of a rectangular one.
    active_depth_mm : float
        How far behind the housing's front the active area is.
    active_depth_is_known : bool
        False if the maker does not state that depth and it was worked out from other numbers
        (``notes`` and ``sources`` say how).
    acceptance_angle_deg : float or None
        The full angle the maker states, for information: the openings give it. Light within
        half of it of the axis reaches every part of the active area.
    front_width_mm : float
        How wide the front is drawn; it plays no part in what light gets through.
    openings : tuple of HousingOpening
        From the front to the active area.
    wavelength_range_nm : tuple of float or None
        The shortest and longest wavelength the maker gives; None for the user's own.
    notes : tuple of str
        What is not known, in sentences for the user.
    sources : dict of str to str
        Where each number is from.
    window : HousingWindow or None
        Its own window, which the searches for light on it count (``detector_window``).
    """

    maker: str
    part_number: str
    description: str
    shape: DetectorShape
    diameter_mm: float | None
    width_mm: float | None
    height_mm: float | None
    active_depth_mm: float
    active_depth_is_known: bool
    acceptance_angle_deg: float | None
    front_width_mm: float
    openings: tuple[HousingOpening, ...]
    wavelength_range_nm: tuple[float, float] | None
    notes: tuple[str, ...]
    sources: dict[str, str]
    window: HousingWindow | None = None

    @property
    def sizes_mm(self) -> dict[str, float]:
        """The sizes of its shape, by the names of ``Detector``'s."""
        sizes = {
            "diameter_mm": self.diameter_mm,
            "width_mm": self.width_mm,
            "height_mm": self.height_mm,
        }
        return {name: value for name, value in sizes.items() if value is not None}


@functools.cache
def detector_parts() -> dict[str, DetectorPart]:
    """The packaged detectors by part number, in the order they are offered."""
    entries = json.loads(PARTS_FILE.read_text(encoding="utf-8"))["detectors"]
    return {entry["part_number"]: _part_from_dict(entry) for entry in entries}


def _part_from_dict(entry: dict) -> DetectorPart:
    lowest_nm, highest_nm = entry["wavelength_range_nm"]
    return DetectorPart(
        maker=entry["maker"],
        part_number=entry["part_number"],
        description=entry["description"],
        shape=DetectorShape(entry["shape"]),
        diameter_mm=entry.get("diameter_mm"),
        width_mm=entry.get("width_mm"),
        height_mm=entry.get("height_mm"),
        active_depth_mm=entry["active_depth_mm"],
        active_depth_is_known=entry["active_depth_is_known"],
        acceptance_angle_deg=entry["acceptance_angle_deg"],
        front_width_mm=entry["front_width_mm"],
        openings=tuple(HousingOpening(**opening) for opening in entry["openings"]),
        wavelength_range_nm=(lowest_nm, highest_nm),
        notes=tuple(entry["notes"]),
        sources=dict(entry["sources"]),
        window=HousingWindow(**entry["window"]) if "window" in entry else None,
    )


def find_part(part_number: str) -> DetectorPart:
    """The packaged detector of this part number (case ignored).

    Raises
    ------
    ValueError
        If there is none; the message lists those there are.
    """
    wanted = part_number.strip().lower()
    for part in detector_parts().values():
        if part.part_number.lower() == wanted:
            return part
    known = ", ".join(detector_parts())
    raise ValueError(
        f"There is no detector called {part_number!r}. The known ones are {known}; "
        f'"{CUSTOM}" is one of any shape and size'
    )


def part_of(detector: Detector | None) -> DetectorPart | None:
    """What is known of a detector with a housing: the packaged part it is, or the user's own; None
    for one without a housing, or no detector."""
    if detector is None:
        return None
    if detector.part_number is not None:
        return find_part(detector.part_number)
    if detector.housing is None:
        return None
    is_round = detector.shape == DetectorShape.ROUND
    return DetectorPart(
        maker="",
        part_number=detector.name,
        description="custom detector",
        shape=detector.shape,
        diameter_mm=detector.diameter_mm if is_round else None,
        width_mm=None if is_round else detector.width_mm,
        height_mm=None if is_round else detector.height_mm,
        active_depth_mm=detector.housing.active_depth_mm,
        active_depth_is_known=True,
        acceptance_angle_deg=None,
        front_width_mm=detector.housing.front_width_mm,
        openings=detector.housing.openings,
        wavelength_range_nm=None,
        notes=(),
        sources={},
        window=detector.housing.window,
    )


def own_detector(detector: Detector) -> Detector:
    """A detector with a housing as the user's own, its sizes free to change: the same shape, sizes
    and housing without the part number."""
    part = part_of(detector)
    if part is None or detector.part_number is None:
        return detector
    housing = DetectorHousing(part.active_depth_mm, part.front_width_mm, part.openings, part.window)
    return replace(detector, part_number=None, housing=housing)


def own_plain(detector: Detector) -> dict:
    """``own_detector`` as plain data; ``state.detector_from_dict`` reads it."""
    return {**asdict(own_detector(detector)), "shape": str(detector.shape)}


def check_housing(housing: DetectorHousing) -> None:
    """Refuse a housing that cannot be.

    Raises
    ------
    ValueError
        With the reason, in words for the user.
    """
    sizes = [housing.active_depth_mm, housing.front_width_mm]
    sizes += [size for each in housing.openings for size in astuple(each)]
    if not all(math.isfinite(size) for size in sizes):
        raise ValueError("Every size of a detector's housing must be a number")
    if housing.active_depth_mm < 0.0 or housing.front_width_mm <= 0.0:
        raise ValueError("A detector's housing needs a width, and an active area behind its front")
    behind_mm = 0.0
    for number, opening in enumerate(housing.openings, start=1):
        if not 0.0 < opening.diameter_mm <= housing.front_width_mm:
            raise ValueError(f"Opening {number} must be wider than 0 and no wider than the front")
        if not behind_mm <= opening.from_mm <= opening.to_mm:
            raise ValueError(
                f"Opening {number} must begin at or behind {behind_mm:g} mm, and end behind that"
            )
        if opening.to_mm > housing.active_depth_mm:
            raise ValueError(f"Opening {number} reaches behind the active area")
        behind_mm = opening.to_mm
    window = housing.window
    if window is not None:
        sizes = [window.from_mm, window.thickness_mm, window.diameter_mm]
        if not all(math.isfinite(size) for size in sizes) or min(sizes[1:]) <= 0.0:
            raise ValueError("A detector's window needs a thickness and a diameter")
        if not 0.0 <= window.from_mm <= housing.active_depth_mm - window.thickness_mm:
            raise ValueError("A detector's window must be between its front and its active area")


def housing_from_plain(plain: object) -> DetectorHousing:
    """A housing from plain data, as ``dataclasses.asdict`` makes it, checked.

    Raises
    ------
    ValueError
        If something is missing or is no number, or the housing cannot be.
    """
    try:
        assert isinstance(plain, dict)
        openings = tuple(
            HousingOpening(*(float(each[name]) for name in ("from_mm", "to_mm", "diameter_mm")))
            for each in plain["openings"]
        )
        housing = DetectorHousing(
            float(plain["active_depth_mm"]),
            float(plain["front_width_mm"]),
            openings,
            None if plain.get("window") is None else HousingWindow(**plain["window"]),
        )
    except (AssertionError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "A detector's housing needs active_depth_mm, front_width_mm and openings, each with "
            "from_mm, to_mm and diameter_mm"
        ) from error
    check_housing(housing)
    return housing


def short_depth_note(detector: Detector | None) -> str:
    """For a label that names the detector: that its depth in the housing is derived; "" if it is
    known, or there is no housing."""
    part = part_of(detector)
    return "" if part is None or part.active_depth_is_known else " (depth derived, not stated)"


# ------------------------------------------------------------------ the light


def _straight_from_z(state: OpticalState) -> float:
    """z behind which the light runs straight to the image: the back of the last element that
    bends it. Apertures, obstructions, cage cubes and flat mirrors do not (the bench is traced
    unfolded), but a tilted mirror that sends the light back does."""
    for element in reversed(state.elements):
        turns_it = isinstance(element, PlacedMirror) and element.is_tilted
        if turns_it or not (bends_nothing(element) or isinstance(element, PlacedAperture)):
            return element.back_z
    return -np.inf


def clears_housing(
    state: OpticalState,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    directions: np.ndarray,
) -> np.ndarray:
    """Boolean mask of the rays that get through the openings of the detector's housing: all
    of them with no detector or one without a housing.

    Parameters
    ----------
    state : OpticalState
        The design.
    x_mm, y_mm : np.ndarray
        Where each ray meets the image surface.
    directions : np.ndarray
        Its direction cosines (L, M, N) there, shape (3, rays). Rays not going forward
        (N <= 0) do not get through.
    """
    x, y = np.asarray(x_mm, dtype=float), np.asarray(y_mm, dtype=float)
    through = np.ones(x.shape, dtype=bool)
    part = part_of(state.detector)
    if part is None:
        return through
    front_z = state.image_z - part.active_depth_mm
    straight_from_z = _straight_from_z(state)
    along_x, along_y, along_z = np.asarray(directions, dtype=float)
    landing_z = state.image_z + image_sag_mm(image_shape(state), x, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        through &= along_z > 0.0
        for opening in part.openings:
            for depth_mm in (opening.from_mm, opening.to_mm):
                plane_z = front_z + depth_mm
                if plane_z < straight_from_z:
                    continue
                # Never on past where it lands: a curved image may lie in front of an opening.
                travel = np.minimum(plane_z - landing_z, 0.0) / along_z
                distance = np.hypot(x + travel * along_x, y + travel * along_y)
                through &= distance <= 0.5 * opening.diameter_mm + RIM_TOLERANCE_MM
    return through


# ------------------------------------------------------------------ its own window


def own_window_label(part: DetectorPart) -> str:
    """What the element is called that stands for a detector's own window."""
    return f"window of the {part.part_number}"


def is_own_window(element: AnyElement, part: DetectorPart | None, image_z_mm: float) -> bool:
    """True for a window on the bench that is the detector's own: the one that came with it
    (``own_window_label``), one of about its size that stands about where it belongs, or one inside its
    housing."""
    if part is None or part.window is None:
        return False
    if not isinstance(element, PlacedLens) or element.window is None:
        return False
    if element.rectangle_mm is not None:
        return False
    if element.label == own_window_label(part):
        return True  # also where the image plane was moved since
    own = part.window
    seat_z = image_z_mm - part.active_depth_mm + own.from_mm
    is_like_it = (
        abs(element.z - seat_z) < NEAR_ITS_SEAT_MM
        and abs(2.0 * element.semi_aperture - own.diameter_mm) < 1.0
        and abs(element.window.thickness_mm - own.thickness_mm) < 0.5
    )
    return is_like_it or element.z > image_z_mm - part.active_depth_mm - RIM_TOLERANCE_MM


# ------------------------------------------------------------------ warnings


def elements_in_housing(state: OpticalState) -> list[int]:
    """The elements, by index, that reach beyond the front of the detector's housing."""
    part = part_of(state.detector)
    if part is None:
        return []
    front_z = state.image_z - part.active_depth_mm
    return [
        index
        for index, element in enumerate(state.elements)
        if not (isinstance(element, PlacedAperture) and element.is_open)
        and not is_own_window(element, part, state.image_z)
        and _furthest_back_z(element) > front_z + RIM_TOLERANCE_MM
    ]


def _furthest_back_z(element: AnyElement) -> float:
    """Where an element ends: a lens hollow at the back ends at its rim, not its vertex."""
    if isinstance(element, PlacedLens) and not element.is_paraxial:
        bodies = lens_outline(element).bodies
        return max([element.back_z, *(float(np.nanmax(z)) for z, _ in bodies)])
    return element.back_z


def housing_warnings(state: OpticalState) -> list[str]:
    """A sentence for each element that stands inside the detector's housing."""
    part = part_of(state.detector)
    if part is None:
        return []
    front_z = state.image_z - part.active_depth_mm
    is_it = "is" if part.active_depth_is_known else "is taken to be"
    straight_from_z = _straight_from_z(state)

    def left_out(index: int) -> str:
        """That openings are not counted, for the element whose glass they stand around."""
        is_last_glass = state.elements[index].back_z == straight_from_z > front_z
        return ". The openings in front of its back stop no light here" if is_last_glass else ""

    return [
        f"{state.elements[index].name} (element {index}) stands "
        f"{_furthest_back_z(state.elements[index]) - front_z:.1f} mm inside the housing of the "
        f"{part.part_number}, whose front {is_it} {part.active_depth_mm:.1f} mm in front of the "
        f"image plane: check that it fits{left_out(index)}"
        for index in elements_in_housing(state)
    ]


def short_housing_warning(indices: list[int]) -> str:
    """``elements_in_housing`` in a few words, for the status bar; "" for none."""
    if not indices:
        return ""
    if len(indices) == 1:
        return f"Element {indices[0]} is inside the detector's housing"
    return f"Elements {', '.join(map(str, indices))} are inside the detector's housing"


# ------------------------------------------------------------------ drawing


def housing_profile_mm(part: DetectorPart) -> tuple[np.ndarray, np.ndarray]:
    """The upper half of the housing's cut, for drawing: distances in front of (-) the active
    area along the axis, and heights. From the outside of the front, in along it and back
    through the openings to the depth of the active area."""
    depths, heights = [0.0], [0.5 * part.front_width_mm]
    for number, opening in enumerate(part.openings):
        if number:  # the walls between two openings (a thread, a rounded edge) are drawn as a step
            depths.append(opening.from_mm)
            heights.append(heights[-1])
        depths += [opening.from_mm, opening.to_mm]
        heights += [0.5 * opening.diameter_mm] * 2
    if depths[-1] < part.active_depth_mm:
        depths.append(part.active_depth_mm)
        heights.append(heights[-1])
    return np.array(depths) - part.active_depth_mm, np.array(heights)


def housing_lines(state: OpticalState) -> list[tuple[np.ndarray, np.ndarray]]:
    """The detector's housing as the side view draws it: (z, y) of a line above the axis and
    one below; none for a detector without a housing or no detector."""
    return housing_lines_at(state.detector, state.image_z)


def housing_lines_at(
    detector: Detector | None, image_z_mm: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``housing_lines`` of a detector with its active area at ``image_z_mm``."""
    part = part_of(detector)
    if part is None:
        return []
    offsets, heights = housing_profile_mm(part)
    z = image_z_mm + offsets
    return [(z, heights), (z, -heights)]


def housing_text(part: DetectorPart) -> str:
    """A sentence or two about the housing, for the report."""
    is_it = "is" if part.active_depth_is_known else "is taken to be"
    narrowest = min(part.openings, key=lambda opening: opening.diameter_mm)
    angle = (
        ""
        if part.acceptance_angle_deg is None
        else f" The maker's acceptance angle is {part.acceptance_angle_deg:g}° in full (NA "
        f"{math.sin(math.radians(part.acceptance_angle_deg / 2)):.3f}): steeper light reaches only "
        "a part of the active area."
    )
    return (
        f"The active area {is_it} {part.active_depth_mm:.1f} mm behind the front of the "
        f"housing, whose narrowest opening is {narrowest.diameter_mm:g} mm wide; light that "
        f"meets the housing is counted as lost.{angle}"
    )
