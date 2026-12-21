"""The alignment card (#448): the beam as it would look on a target card held in its path.

What someone aligning a system on the bench sees is the light on an alignment card: the
beam's shape and size on a plane, with its Gaussian profile, and how it changes as the card
moves. For an afocal system (a pupil relay, a PMT collection path, a beam expander) the spot
diagram says little, as the light comes to no focus; for a focusing one the card shows the
spot pattern, and the beam closing to a focus and opening again as the plane is moved. The
window draws that on a dark card with a crosshair and rings (``gui.alignment_card_panel``);
this module works out the picture.

The plane is chosen from ``card_planes``: the image plane, the evaluation plane (while it is
separate), or any surface the footprint diagram can look at (``footprint_diagram``). Rays are
traced to it as for the footprint diagram (``field_sweep.trace_to_surface``): ``CARD_RAYS``
rays spread evenly over each field's pupil, each weighed by the beam profile
(``beam_profile.ray_weights``), so a Gaussian beam is drawn Gaussian.

The irradiance is geometric: each ray carries an equal share of the pupil's area times its
weight, the rays are shared out over a grid of pixels and smoothed by about a ray spacing so
that the picture is smooth, not speckled (``_irradiance``). There is no diffraction: near a focus the picture
is the geometric spot, smaller than the light's true spot where that is diffraction-limited
(the PSF tab shows that); away from a focus, and for the collimated beams of an afocal
system, it is what a card shows.

The beam's size is given as its D4-sigma diameter (ISO 11146, four times the standard
deviation of the light across it): the 1/e^2 diameter of a Gaussian beam and the full diameter
of an evenly lit disc.

Every field is drawn, each at its own wavelength; the light of fields of one wavelength adds.
The card is offered for every design.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from raycrafter.core.evaluation_plane import evaluated_state, evaluation_z
from raycrafter.core.field_sweep import PlaneFootprint, trace_to_surface
from raycrafter.core.footprint_diagram import (
    IMAGE_PLANE,
    IMAGE_PLANE_LABEL,
    FootprintSurface,
    footprint_surfaces,
    vertex_z_mm,
)
from raycrafter.core.state import OpticalState

EVALUATION_PLANE = "evaluation"  # the key of the evaluation plane
EVALUATION_PLANE_LABEL = "Evaluation plane"
CARD_RAYS = 3000  # over each field's pupil, at most
# Rays over all the fields together: once changes settle, and while something is dragged (the
# window's fast path, where the card follows the drag). Each field gets an equal share, from
# MIN_FIELD_RAYS to CARD_RAYS (``rays_per_field``).
SETTLED_TOTAL_RAYS = 30000
DRAG_TOTAL_RAYS = 4000
MIN_FIELD_RAYS = 200
PIXELS = 201  # across the card's picture, odd so that the axis is a pixel's centre
RING_COUNT = 5  # rings from the centre to the edge of the card's picture
# The rings are never closer than this, so that a geometric point (a perfect lens's focus)
# is a dot on a card 0.1 mm across, not a card zoomed without end.
MIN_RING_SPACING_MM = 0.01
# The beam (its farthest ray from the centre) reaches no further than this share of the card,
# so that its edge is seen against the card.
BEAM_SHARE_OF_CARD = 0.8
# Of its D4-sigma diameter, how far from its centroid a beam is seen to reach: 1.5 times the
# 1/e^2 radius of a Gaussian beam, past which there is 1 % of its peak.
VISIBLE_SHARE_OF_D4_SIGMA = 0.75
# The picture is smoothed by this many times the spacing between rays, and at least this many
# pixels (``_irradiance``).
SMOOTHING_SPACINGS = 1.5
MIN_SMOOTHING_PX = 1.0
SMOOTHING_REACH = 4.0  # sigmas: scipy's gaussian_filter reaches as far (its "truncate")
NO_LIGHT_REASON = "No light reaches {}"


@dataclass(frozen=True)
class CardPlane:
    """One plane the card can be held at."""

    label: str  # for a list: "Image plane", "Evaluation plane", "AC254-100-A (back)"
    key: str  # what names it across edits: "image", "evaluation" or "<element id>:<surface>"
    surface: FootprintSurface | None  # None: the evaluation plane

    @property
    def is_evaluation_plane(self) -> bool:
        """True for the evaluation plane."""
        return self.surface is None


@dataclass
class CardLight:
    """The light of one wavelength on the card."""

    wavelength_nm: float
    irradiance: np.ndarray  # PIXELS x PIXELS, rows along y (first row at -half width), 0 to 1


@dataclass
class AlignmentCardResult:
    """The light on the card; with none, ``unavailable_reason`` says why.

    The irradiance of every wavelength is on one scale, its brightest pixel 1.
    """

    plane: CardPlane
    z_mm: float  # where the plane is along the axis (its vertex)
    half_width_mm: float  # from the centre of the picture to its edge, in x and y
    ring_spacing_mm: float  # between the card's rings
    lights: list[CardLight] = field(default_factory=list)  # shortest wavelength first
    diameter_x_mm: float = float("nan")  # D4-sigma of the selected field's light, along x
    diameter_y_mm: float = float("nan")
    centre_mm: tuple[float, float] = (float("nan"), float("nan"))  # of the selected field's light
    unavailable_reason: str = ""


def card_planes(state: OpticalState) -> list[CardPlane]:
    """Every plane the card can be held at: the image plane, the evaluation plane while it is
    separate, then every surface the footprint diagram can look at, from the source on."""
    planes = [
        CardPlane(IMAGE_PLANE_LABEL, IMAGE_PLANE, FootprintSurface(IMAGE_PLANE_LABEL, None, 0))
    ]
    if evaluation_z(state) is not None:
        planes.append(CardPlane(EVALUATION_PLANE_LABEL, EVALUATION_PLANE, None))
    for surface in footprint_surfaces(state):
        if surface.element_index is None:  # the image plane, listed first
            continue
        element = state.elements[surface.element_index]
        planes.append(
            CardPlane(surface.label, f"{element.element_id}:{surface.surface_number}", surface)
        )
    return planes


def default_card_plane(state: OpticalState) -> CardPlane:
    """The plane shown until the user picks one: the evaluation plane while it is separate,
    else the image plane."""
    planes = card_planes(state)
    return planes[1] if evaluation_z(state) is not None else planes[0]


def compute_alignment_card(
    state: OpticalState, plane: CardPlane | str | None = None, rays: int = CARD_RAYS
) -> AlignmentCardResult:
    """The light of every field on a card held at ``plane``.

    Parameters
    ----------
    state : OpticalState
        The bench (the whole design; the evaluation plane is cut off here when it is chosen).
    plane : CardPlane or str, optional
        The plane, or its key (``CardPlane.key``); the default (``default_card_plane``) if
        left out.
    rays : int
        Rays over each field's pupil.

    Raises
    ------
    ValueError
        If there is no plane with that key.
    """
    target = _resolve_plane(state, plane)
    surface = target.surface
    if surface is None:  # the evaluation plane: the image plane of the design cut off there
        traced_state = evaluated_state(state)
        element_index, surface_number = None, 0
        z_mm = traced_state.image_z
    else:
        traced_state = state
        element_index, surface_number = surface.element_index, surface.surface_number
        z_mm = vertex_z_mm(state, surface)
    footprints, _unaimable = trace_to_surface(
        traced_state, element_index, list(traced_state.fields), surface_number, area_rays=rays
    )
    lit = [
        (light, footprint)
        for light, footprint in zip(traced_state.fields, footprints)
        if footprint.x.size
    ]
    if not lit:
        return AlignmentCardResult(
            target, z_mm, 1.0, 0.2, unavailable_reason=NO_LIGHT_REASON.format(target.label)
        )

    reach_mm = max(_reach_mm(footprint) for _light, footprint in lit)
    ring_spacing_mm = ring_spacing_for(reach_mm)
    half_width_mm = RING_COUNT * ring_spacing_mm
    by_wavelength: dict[float, np.ndarray] = {}
    for light, footprint in lit:
        picture = _irradiance(footprint, half_width_mm, rays)
        wavelength = float(light.wavelength_nm)
        by_wavelength[wavelength] = by_wavelength.get(wavelength, 0.0) + picture
    peak = max(float(picture.max()) for picture in by_wavelength.values())
    lights = [
        CardLight(wavelength, picture / peak if peak > 0 else picture)
        for wavelength, picture in sorted(by_wavelength.items())
    ]
    result = AlignmentCardResult(target, z_mm, half_width_mm, ring_spacing_mm, lights)
    selected = footprints[traced_state.selected_field_index]
    if selected.x.size:
        result.diameter_x_mm, result.diameter_y_mm = d4_sigma_mm(selected)
        result.centre_mm = selected.centre
    return result


def rays_per_field(field_count: int, total_rays: int) -> int:
    """Rays over each field's pupil when ``total_rays`` are shared between ``field_count``
    fields: an equal share, no fewer than ``MIN_FIELD_RAYS`` nor more than ``CARD_RAYS``."""
    share = total_rays // max(field_count, 1)
    return int(min(max(share, MIN_FIELD_RAYS), CARD_RAYS))


def ring_spacing_for(reach_mm: float) -> float:
    """The spacing (mm) of the card's rings for a beam that reaches ``reach_mm`` from the
    centre: 1, 2 or 5 times a power of ten, the least for which ``RING_COUNT`` rings hold the
    beam within ``BEAM_SHARE_OF_CARD`` of the card, and no less than ``MIN_RING_SPACING_MM``.
    Steps, not a smooth scale, so that the card
    stays put while the beam changes a little."""
    needed_mm = max(reach_mm / (BEAM_SHARE_OF_CARD * RING_COUNT), MIN_RING_SPACING_MM)
    power = 10.0 ** math.floor(math.log10(needed_mm))
    for step in (1.0, 2.0, 5.0, 10.0):
        if step * power >= needed_mm * (1 - 1e-9):
            return step * power
    return 10.0 * power  # not reached: 10 times the power is always enough


def _reach_mm(plane: PlaneFootprint) -> float:
    """How far from the centre of the card a field's light is seen to reach: its farthest
    ray, or for a beam whose edge is faint (an overfilled Gaussian) its centroid's distance
    plus ``VISIBLE_SHARE_OF_D4_SIGMA`` of its D4-sigma diameter, whichever is less."""
    farthest_mm = float(np.hypot(plane.x, plane.y).max())
    centre_x, centre_y = plane.centre
    visible_mm = math.hypot(centre_x, centre_y) + VISIBLE_SHARE_OF_D4_SIGMA * max(
        d4_sigma_mm(plane)
    )
    return min(farthest_mm, visible_mm)


def d4_sigma_mm(plane: PlaneFootprint) -> tuple[float, float]:
    """The D4-sigma diameters (mm) of a field's light on a plane, along x and y: four times
    the weighted standard deviation of its rays about their centroid."""
    weights = plane.weight
    diameters = []
    for positions in (plane.x, plane.y):
        mean = np.average(positions, weights=weights)
        variance = np.average((positions - mean) ** 2, weights=weights)
        diameters.append(4.0 * math.sqrt(max(float(variance), 0.0)))
    return diameters[0], diameters[1]


def _irradiance(plane: PlaneFootprint, half_width_mm: float, rays: int) -> np.ndarray:
    """One field's light on the card's pixels, in the units of its rays' weights per pixel.

    Each ray stands for the same share of the pupil (they are spread evenly over it), so the
    weight of the rays falling on a pixel is the light falling there. Each ray's weight is
    shared between the four pixels round it in proportion to how near it is to each
    (``_spread_over_pixels``): counting it whole in one pixel made a moire of the rays' spiral
    against the pixels, some 10 % deep. The picture is then smoothed by ``SMOOTHING_SPACINGS``
    times the spacing between the rays on the plane, which the area they cover and their number
    give (an even disc of radius R has a standard deviation R/2 along x and y, area
    4 pi sx sy). On a Gaussian beam of 3000 rays it is then within 1 % of the true profile.

    Only the patch of pixels round the field's light is smoothed (the smoothing's reach,
    ``SMOOTHING_REACH`` sigmas, past its farthest ray): with many small beams on the card,
    smoothing the whole picture for each was most of the time taken.
    """
    pixel_mm = 2.0 * half_width_mm / PIXELS
    picture = _spread_over_pixels(plane.x, plane.y, plane.weight, half_width_mm)
    covered_mm2 = 4.0 * math.pi * float(np.std(plane.x)) * float(np.std(plane.y))
    spacing_mm = math.sqrt(covered_mm2 / max(rays, 1))
    sigma_px = max(SMOOTHING_SPACINGS * spacing_mm / pixel_mm, MIN_SMOOTHING_PX)
    reach_px = int(math.ceil(SMOOTHING_REACH * sigma_px)) + 2  # and the pixels round each ray
    rows, columns = np.nonzero(picture)
    if rows.size == 0:
        return picture
    patch = (
        slice(max(rows.min() - reach_px, 0), min(rows.max() + reach_px + 1, PIXELS)),
        slice(max(columns.min() - reach_px, 0), min(columns.max() + reach_px + 1, PIXELS)),
    )
    picture[patch] = gaussian_filter(picture[patch], sigma=sigma_px, mode="constant")
    return picture


def _spread_over_pixels(
    x_mm: np.ndarray, y_mm: np.ndarray, weights: np.ndarray, half_width_mm: float
) -> np.ndarray:
    """The rays' weights on the card's pixels, each shared between the four pixel centres
    round it (bilinearly); rows along y. Rays off the card are left out."""
    pixel_mm = 2.0 * half_width_mm / PIXELS
    # Positions in pixels, 0 at the first pixel's centre.
    column = (x_mm + half_width_mm) / pixel_mm - 0.5
    row = (y_mm + half_width_mm) / pixel_mm - 0.5
    first_column, first_row = np.floor(column).astype(int), np.floor(row).astype(int)
    column_share, row_share = column - first_column, row - first_row
    picture = np.zeros((PIXELS, PIXELS))
    for column_step, across in ((0, 1.0 - column_share), (1, column_share)):
        for row_step, along in ((0, 1.0 - row_share), (1, row_share)):
            columns, rows = first_column + column_step, first_row + row_step
            on_card = (columns >= 0) & (columns < PIXELS) & (rows >= 0) & (rows < PIXELS)
            np.add.at(
                picture,
                (rows[on_card], columns[on_card]),
                (weights * across * along)[on_card],
            )
    return picture


def _resolve_plane(state: OpticalState, plane: CardPlane | str | None) -> CardPlane:
    """The plane asked for, by itself or its key; the default if none."""
    if plane is None:
        return default_card_plane(state)
    if isinstance(plane, CardPlane):
        return plane
    planes = card_planes(state)
    for candidate in planes:
        if candidate.key == plane:
            return candidate
    keys = ", ".join(repr(each.key) for each in planes)
    raise ValueError(f"There is no card plane {plane!r}; the planes are {keys}")
