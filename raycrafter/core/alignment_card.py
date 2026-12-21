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
that the picture is smooth, not speckled (``_irradiance``). There is no diffraction: near a
focus the picture is the geometric spot, smaller than the light's true spot where that is diffraction-limited
(the PSF tab shows that); away from a focus, and for the collimated beams of an afocal
system, it is what a card shows.

The card has a fixed size, as a real one does (Rob, 261221): ``CARD_HALF_WIDTH_MM`` from its
centre to its edges, with rings ``RING_DIAMETERS_MM`` across. A beam wider than the card
spills off it; a focus is a dot.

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

from raycrafter.core.collection import disc_points
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_z
from raycrafter.core.field_sweep import PlaneFootprint, trace_to_surface
from raycrafter.core.footprint_diagram import (
    IMAGE_PLANE,
    IMAGE_PLANE_LABEL,
    FootprintSurface,
    footprint_surfaces,
    vertex_z_mm,
)
from raycrafter.core.state import AnyField, ObjectPoint, OpticalState

EVALUATION_PLANE = "evaluation"  # the key of the evaluation plane
EVALUATION_PLANE_LABEL = "Evaluation plane"
CARD_RAYS = 3000  # over each field's pupil, at most
# Rays over all the fields together: once changes settle, and while something is dragged (the
# window's fast path, where the card follows the drag). Each field gets an equal share, from
# MIN_FIELD_RAYS to CARD_RAYS (``rays_per_field``).
SETTLED_TOTAL_RAYS = 30000
DRAG_TOTAL_RAYS = 4000
MIN_FIELD_RAYS = 200
# A light guide's core is drawn from GUIDE_POINTS points spread evenly over it, at each
# wavelength, the rays shared between them (``guide_point_rays``): its own points (the centre
# and two on the rim, along y) would draw it as a line along y. Every point has the same
# pattern of rays over its pupil, so too few rays leave that pattern's asymmetry in the
# width: 40 each gave x and y 2 % apart, 400 each 0.1 %.
GUIDE_POINTS = 100
MIN_GUIDE_POINT_RAYS = 40
MAX_GUIDE_POINT_RAYS = 400
# The card: a fixed size, its rings every 5 mm across to 25 mm (Rob, 261221), the picture of the
# light covering the whole card in pixels of 0.1 mm.
RING_DIAMETERS_MM = (5.0, 10.0, 15.0, 20.0, 25.0)
CARD_HALF_WIDTH_MM = 16.0  # from the card's centre to its edges
PIXELS = 321  # across the card, odd so that the axis is a pixel's centre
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
    state: OpticalState,
    plane: CardPlane | str | None = None,
    total_rays: int = SETTLED_TOTAL_RAYS,
) -> AlignmentCardResult:
    """The light of every field on a card held at ``plane``.

    Parameters
    ----------
    state : OpticalState
        The bench (the whole design; the evaluation plane is cut off here when it is chosen).
    plane : CardPlane or str, optional
        The plane, or its key (``CardPlane.key``); the default (``default_card_plane``) if
        left out.
    total_rays : int
        Rays over all the fields together (``rays_per_field``), or over a light guide's core
        (``guide_point_rays``).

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
    sources = _sources(traced_state, total_rays)
    lights = [light for source in sources for light in source.lights]
    footprints, _unaimable = trace_to_surface(
        traced_state, element_index, lights, surface_number, area_rays=sources[0].rays
    )
    by_wavelength: dict[float, np.ndarray] = {}
    measured: list[PlaneFootprint | None] = []
    start = 0
    for source in sources:
        own = footprints[start : start + len(source.lights)]
        start += len(source.lights)
        light, spacing_mm = _merged(own)
        measured.append(light)
        if light is None:
            continue
        picture = _irradiance(light, light.x.size, spacing_mm)
        by_wavelength[source.wavelength_nm] = by_wavelength.get(source.wavelength_nm, 0.0) + picture
    if not by_wavelength:
        return AlignmentCardResult(
            target, z_mm, unavailable_reason=NO_LIGHT_REASON.format(target.label)
        )

    peak = max(float(picture.max()) for picture in by_wavelength.values())
    result = AlignmentCardResult(
        target,
        z_mm,
        [
            CardLight(wavelength, picture / peak if peak > 0 else picture)
            for wavelength, picture in sorted(by_wavelength.items())
        ],
    )
    selected = measured[_selected_source(traced_state, sources)]
    if selected is not None:
        result.diameter_x_mm, result.diameter_y_mm = d4_sigma_mm(selected)
        result.centre_mm = selected.centre
    return result


@dataclass
class _Source:
    """What is traced and drawn as one light: a field, or a light guide's core at one
    wavelength (points over it, ``rays`` rays each)."""

    lights: list[AnyField]
    wavelength_nm: float
    rays: int


def _sources(state: OpticalState, total_rays: int) -> list[_Source]:
    """The lights drawn on the card: each field, or with a light guide its core at each
    wavelength. All have the same rays over each pupil (``trace_to_surface`` takes one count)."""
    guide = state.light_guide
    if guide is None:
        rays = rays_per_field(len(state.fields), total_rays)
        return [_Source([light], float(light.wavelength_nm), rays) for light in state.fields]
    wavelengths = list(dict.fromkeys(float(light.wavelength_nm) for light in state.fields))
    x_mm, y_mm = disc_points(guide.diameter_mm / 2.0, GUIDE_POINTS, 0.0)
    return [
        _Source(
            [
                ObjectPoint(
                    height_x_mm=float(x),
                    height_y_mm=float(y),
                    numerical_aperture=guide.numerical_aperture,
                    wavelength_nm=wavelength,
                )
                for x, y in zip(x_mm, y_mm, strict=True)
            ],
            wavelength,
            guide_point_rays(len(wavelengths), total_rays),
        )
        for wavelength in wavelengths
    ]


def _selected_source(state: OpticalState, sources: list[_Source]) -> int:
    """Which source is measured for the readout: the selected field, or with a light guide its
    core at the selected field's wavelength."""
    if state.light_guide is None:
        return state.selected_field_index
    wavelength = float(state.selected_field.wavelength_nm)
    return next(
        (number for number, source in enumerate(sources) if source.wavelength_nm == wavelength), 0
    )


def guide_point_rays(wavelength_count: int, total_rays: int) -> int:
    """Rays over each pupil of a light guide's core points: ``total_rays`` shared between its
    ``GUIDE_POINTS`` points at each wavelength, from ``MIN_GUIDE_POINT_RAYS`` to
    ``MAX_GUIDE_POINT_RAYS``."""
    share = total_rays // (max(wavelength_count, 1) * GUIDE_POINTS)
    return int(min(max(share, MIN_GUIDE_POINT_RAYS), MAX_GUIDE_POINT_RAYS))


def _merged(footprints: list[PlaneFootprint]) -> tuple[PlaneFootprint | None, float]:
    """The rays of one source's footprints as one light (None if none reaches the plane), and
    the spacing (mm) between its points' light on the plane, 0 for a single point.

    The points of a light guide's core each stand for the same share of it, so their rays add
    as they are. Where the core is imaged, each point's rays land together, so the picture is
    smoothed by at least the spacing between the points' centroids (``_irradiance``), or it
    would be a sunflower of dots, not the core's disc.
    """
    lit = [each for each in footprints if each.x.size]
    if not lit:
        return None, 0.0
    if len(footprints) == 1:
        return lit[0], 0.0
    light = PlaneFootprint(
        x=np.concatenate([each.x for each in lit]),
        y=np.concatenate([each.y for each in lit]),
        rim_x=np.empty(0),
        rim_y=np.empty(0),
        chief_ray_point=(float("nan"), float("nan")),
        fraction_inside=float(np.mean([each.fraction_inside for each in footprints])),
        weight=np.concatenate([each.weight for each in lit]),
    )
    centres = np.array([each.centre for each in lit])
    covered_mm2 = 4.0 * math.pi * float(np.std(centres[:, 0])) * float(np.std(centres[:, 1]))
    return light, math.sqrt(covered_mm2 / len(lit))


def rays_per_field(field_count: int, total_rays: int) -> int:
    """Rays over each field's pupil when ``total_rays`` are shared between ``field_count``
    fields: an equal share, no fewer than ``MIN_FIELD_RAYS`` nor more than ``CARD_RAYS``."""
    share = total_rays // max(field_count, 1)
    return int(min(max(share, MIN_FIELD_RAYS), CARD_RAYS))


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


def _irradiance(plane: PlaneFootprint, rays: int, min_spacing_mm: float = 0.0) -> np.ndarray:
    """One field's light on the card's pixels, in the units of its rays' weights per pixel.

    Each ray stands for the same share of the pupil (they are spread evenly over it), so the
    weight of the rays falling on a pixel is the light falling there. Each ray's weight is
    shared between the four pixels round it in proportion to how near it is to each
    (``_spread_over_pixels``): counting it whole in one pixel made a moire of the rays' spiral
    against the pixels, some 10 % deep. The picture is then smoothed by ``SMOOTHING_SPACINGS``
    times the spacing between the rays on the plane, which the area they cover and their number
    give (an even disc of radius R has a standard deviation R/2 along x and y, area
    4 pi sx sy), or by ``min_spacing_mm`` if more (a light guide's points, ``_merged``). On a
    Gaussian beam of 3000 rays it is then within 1 % of the true profile.

    Only the patch of pixels round the field's light is smoothed (the smoothing's reach,
    ``SMOOTHING_REACH`` sigmas, past its farthest ray): with many small beams on the card,
    smoothing the whole picture for each was most of the time taken. The rays are spread over
    a canvas wider than the card by that reach and the card cut out of it after smoothing, so
    that a beam wider than the card stays bright to the card's edge (smoothing only the card
    took the dark beyond it for no light, and dimmed its edge by half).
    """
    pixel_mm = 2.0 * CARD_HALF_WIDTH_MM / PIXELS
    covered_mm2 = 4.0 * math.pi * float(np.std(plane.x)) * float(np.std(plane.y))
    spacing_mm = max(math.sqrt(covered_mm2 / max(rays, 1)), min_spacing_mm)
    sigma_px = max(SMOOTHING_SPACINGS * spacing_mm / pixel_mm, MIN_SMOOTHING_PX)
    reach_px = int(math.ceil(SMOOTHING_REACH * sigma_px)) + 2  # and the pixels round each ray
    canvas = _spread_over_pixels(plane.x, plane.y, plane.weight, reach_px)
    card = (slice(reach_px, reach_px + PIXELS),) * 2
    rows, columns = np.nonzero(canvas)
    if rows.size == 0:
        return canvas[card]
    size = canvas.shape[0]
    patch = (
        slice(max(rows.min() - reach_px, 0), min(rows.max() + reach_px + 1, size)),
        slice(max(columns.min() - reach_px, 0), min(columns.max() + reach_px + 1, size)),
    )
    canvas[patch] = gaussian_filter(canvas[patch], sigma=sigma_px, mode="constant")
    return canvas[card]


def _spread_over_pixels(
    x_mm: np.ndarray, y_mm: np.ndarray, weights: np.ndarray, border_px: int
) -> np.ndarray:
    """The rays' weights on a canvas of the card's pixels and ``border_px`` more round it,
    each shared between the four pixel centres round it (bilinearly); rows along y. Rays off
    the canvas are left out."""
    pixel_mm = 2.0 * CARD_HALF_WIDTH_MM / PIXELS
    size = PIXELS + 2 * border_px
    # Positions in pixels, 0 at the canvas's first pixel's centre.
    column = (x_mm + CARD_HALF_WIDTH_MM) / pixel_mm - 0.5 + border_px
    row = (y_mm + CARD_HALF_WIDTH_MM) / pixel_mm - 0.5 + border_px
    first_column, first_row = np.floor(column).astype(int), np.floor(row).astype(int)
    column_share, row_share = column - first_column, row - first_row
    canvas = np.zeros((size, size))
    for column_step, across in ((0, 1.0 - column_share), (1, column_share)):
        for row_step, along in ((0, 1.0 - row_share), (1, row_share)):
            columns, rows = first_column + column_step, first_row + row_step
            on_canvas = (columns >= 0) & (columns < size) & (rows >= 0) & (rows < size)
            np.add.at(
                canvas,
                (rows[on_canvas], columns[on_canvas]),
                (weights * across * along)[on_canvas],
            )
    return canvas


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
