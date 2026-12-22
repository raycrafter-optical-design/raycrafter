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

The irradiance starts from the rays: each ray carries an equal share of the pupil's area
times its weight, the rays are shared out over a grid of pixels and smoothed by about a ray
spacing so that the picture is smooth, not speckled (``_irradiance``). Two things the rays
leave out are then added (#448), each worked out from "pencils", thin beams traced from the
source a little moved or tilted, which say how a shift (``A``, mm per mm) or a tilt (``B``,
mm per radian) at the source moves the light on the card (``_source_maps``):

- A light guide's core. Every point of the core makes nearly the same spot on the card,
  moved over by ``A`` times its place on the core. So the core's centre alone is traced,
  and its spot spread over the image of the core's disc (a convolution). Tracing many
  points over the core instead drew each point's same pattern of rays on top of the others,
  a sunflower spiral where the core is small. The assumption, that points off the axis make
  the same spot as the centre, holds well for fibres; less so for a wide light guide
  through strongly aberrated optics.
- Diffraction, as for an ideal Gaussian beam. A laser beam is a waist at the source, its
  rays parallel, but its light spreads in angle by lambda / (4 pi sigma) (sigma its standard
  deviation across, D/4): on the card that is a blur of standard deviation |B| times that.
  A point source (or the core's centre) has a waist lambda / (4 pi sigma_theta) across,
  sigma_theta its rays' spread in angle: on the card, |A| times that. Through paraxial optics
  this is exact for a Gaussian beam at every plane, its waist at a focus included, and the
  rays keep the aberrations. An evenly lit beam gets the same blur, right in size at a focus
  but without the rings round it (the PSF tab shows those).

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

import copy
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from raycrafter.core.evaluation_plane import evaluated_state, evaluation_z
from raycrafter.core.field_sweep import PlaneFootprint, trace_to_surface
from raycrafter.core.footprint_diagram import (
    IMAGE_PLANE,
    IMAGE_PLANE_LABEL,
    FootprintSurface,
    footprint_surfaces,
    vertex_z_mm,
)
from raycrafter.core.media import medium_index
from raycrafter.core.state import AnyField, BeamField, ObjectPoint, OpticalState

EVALUATION_PLANE = "evaluation"  # the key of the evaluation plane
EVALUATION_PLANE_LABEL = "Evaluation plane"
CARD_RAYS = 3000  # over each field's pupil, at most
# Rays over all the fields together: once changes settle, and while something is dragged (the
# window's fast path, where the card follows the drag). Each field gets an equal share, from
# MIN_FIELD_RAYS to CARD_RAYS (``rays_per_field``).
SETTLED_TOTAL_RAYS = 30000
DRAG_TOTAL_RAYS = 4000
MIN_FIELD_RAYS = 200
# The pencils (``_source_maps``): thin beams moved this far, or tilted by this much (radians
# of slope), from a light's chief ray at the source, to see how far they move on the card.
NUDGE_MM = 0.01
NUDGE_RADIANS = 1e-4
PENCIL_DIAMETER_MM = 0.001
PENCIL_RAYS = 2  # over each pencil's pupil; only its chief ray is used
KERNEL_SAMPLES = 4  # across each pixel of a light guide's core image (``_core_kernel``)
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
    lights = [source.light for source in sources]
    footprints, _unaimable = trace_to_surface(
        traced_state, element_index, lights, surface_number, area_rays=sources[0].rays, rim_rays=0
    )
    maps = _source_maps(traced_state, sources, footprints, element_index, surface_number)
    by_wavelength: dict[float, np.ndarray] = {}
    measured: list[tuple[PlaneFootprint, CardSpread] | None] = []
    for source, light, source_map in zip(sources, footprints, maps, strict=True):
        if not light.x.size:
            measured.append(None)
            continue
        source_index = medium_index(traced_state.source_medium, source.wavelength_nm)
        spread = card_spread(source, light, source_map, source_index)
        measured.append((light, spread))
        picture = _irradiance(light, light.x.size, spread)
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
        light, spread = selected
        result.diameter_x_mm, result.diameter_y_mm = d4_sigma_mm(light, spread)
        result.centre_mm = light.centre
    return result


@dataclass
class _Source:
    """What is traced and drawn as one light: a field, or a light guide's core at one
    wavelength (its centre, spread over the core's image, ``core_radius_mm``)."""

    light: AnyField
    wavelength_nm: float
    rays: int
    core_radius_mm: float = 0.0


def _sources(state: OpticalState, total_rays: int) -> list[_Source]:
    """The lights drawn on the card: each field, or with a light guide the centre of its core
    at each wavelength. All have the same rays over each pupil (``trace_to_surface`` takes one
    count)."""
    guide = state.light_guide
    if guide is None:
        rays = rays_per_field(len(state.fields), total_rays)
        return [_Source(light, float(light.wavelength_nm), rays) for light in state.fields]
    wavelengths = list(dict.fromkeys(float(light.wavelength_nm) for light in state.fields))
    rays = rays_per_field(len(wavelengths), total_rays)
    return [
        _Source(
            ObjectPoint(numerical_aperture=guide.numerical_aperture, wavelength_nm=wavelength),
            wavelength,
            rays,
            core_radius_mm=guide.diameter_mm / 2.0,
        )
        for wavelength in wavelengths
    ]


@dataclass(frozen=True)
class SourceMap:
    """How the light on the card moves when it is moved or tilted at the source (the
    paraxial A and B of its path, about its chief ray), from the pencils.

    ``shift[i][j]``: mm on the card along i (x, y) per mm at the source along j.
    ``tilt[i][j]``: mm on the card along i per radian of slope at the source along j.
    """

    shift: np.ndarray  # 2 x 2
    tilt: np.ndarray  # 2 x 2


@dataclass(frozen=True)
class CardSpread:
    """What is added to a light's rays on the card: the spread over a light guide's core
    image, and the diffraction blur (variances along x and y, mm^2); ``core`` maps the core's
    disc onto the card (None for no core)."""

    core_variance_mm2: tuple[float, float] = (0.0, 0.0)
    blur_variance_mm2: tuple[float, float] = (0.0, 0.0)
    core_shift: np.ndarray | None = None  # SourceMap.shift, with a core
    core_radius_mm: float = 0.0


def _source_maps(
    state: OpticalState,
    sources: list[_Source],
    footprints: list[PlaneFootprint],
    element_index: int | None,
    surface_number: int,
) -> list[SourceMap | None]:
    """Each source's ``SourceMap``, from one trace of thin beams (pencils): one along its
    chief ray as launched, then that one moved by ``NUDGE_MM`` in x and in y, and tilted by
    ``NUDGE_RADIANS`` in x and in y. None for a source whose chief ray was not launched or
    whose pencils do not all reach the plane.

    The pencils are traced as plain beams launched as described (none fills the stop), so
    that each starts exactly where it is put.
    """
    pencils: list[AnyField] = []
    owners: list[int] = []
    for number, (source, light) in enumerate(zip(sources, footprints, strict=True)):
        chief = light.source_chief
        if chief is None or not all(math.isfinite(value) for value in chief):
            continue
        x_mm, y_mm, direction_x, direction_y = chief
        along = math.sqrt(max(1.0 - direction_x**2 - direction_y**2, 1e-12))
        slope_x, slope_y = direction_x / along, direction_y / along
        scan_angles = getattr(source.light, "scan_angles_deg", ())
        for dx, dy, tilt_x, tilt_y in (
            (0.0, 0.0, 0.0, 0.0),
            (NUDGE_MM, 0.0, 0.0, 0.0),
            (0.0, NUDGE_MM, 0.0, 0.0),
            (0.0, 0.0, NUDGE_RADIANS, 0.0),
            (0.0, 0.0, 0.0, NUDGE_RADIANS),
        ):
            pencils.append(
                BeamField(
                    diameter_mm=PENCIL_DIAMETER_MM,
                    offset_x_mm=x_mm + dx,
                    offset_mm=y_mm + dy,
                    angle_x_deg=math.degrees(math.atan(slope_x + tilt_x)),
                    angle_deg=math.degrees(math.atan(slope_y + tilt_y)),
                    wavelength_nm=source.wavelength_nm,
                    scan_angles_deg=scan_angles,
                )
            )
        owners.append(number)
    maps: list[SourceMap | None] = [None] * len(sources)
    if not pencils:
        return maps
    pencil_state = copy.copy(state)
    pencil_state.fields = pencils
    pencil_state.fields_fill_stop = False
    pencil_state.light_guide = None
    traced, _unaimable = trace_to_surface(
        pencil_state, element_index, pencils, surface_number, area_rays=PENCIL_RAYS, rim_rays=0
    )
    for order, number in enumerate(owners):
        points = np.array([each.chief_ray_point for each in traced[5 * order : 5 * order + 5]])
        if not np.isfinite(points).all():
            continue
        base = points[0]
        shift = np.column_stack([points[1] - base, points[2] - base]) / NUDGE_MM
        tilt = np.column_stack([points[3] - base, points[4] - base]) / NUDGE_RADIANS
        maps[number] = SourceMap(shift, tilt)
    return maps


def card_spread(
    source: _Source,
    light: PlaneFootprint,
    source_map: SourceMap | None,
    source_index: float = 1.0,
) -> CardSpread:
    """What the rays of ``source`` leave out on the card (see the module docstring): the spread
    over a light guide's core image and the diffraction blur. Nothing without a map.

    ``source_index`` is the refractive index of the medium the light starts in: the launched
    rays' angles are in it, where the wavelength is lambda / n.
    """
    if source_map is None or light.source_spread is None:
        return CardSpread()
    wavelength_mm = source.wavelength_nm * 1e-6 / source_index
    across_x, across_y, angle_x, angle_y = light.source_spread
    if isinstance(source.light, BeamField):
        # A beam: a waist at the source, spread in angle by diffraction.
        matrix = source_map.tilt
        spreads = (
            _diffraction_spread(wavelength_mm, across_x),
            _diffraction_spread(wavelength_mm, across_y),
        )
    else:
        # A point: spread in angle by its rays, its waist across set by diffraction.
        matrix = source_map.shift
        spreads = (
            _diffraction_spread(wavelength_mm, angle_x),
            _diffraction_spread(wavelength_mm, angle_y),
        )
    blur = _variances(matrix, spreads)
    if source.core_radius_mm <= 0.0:
        return CardSpread(blur_variance_mm2=blur)
    # An evenly lit disc of radius r has a standard deviation r / 2 along each axis.
    half_radius = source.core_radius_mm / 2.0
    return CardSpread(
        core_variance_mm2=_variances(source_map.shift, (half_radius, half_radius)),
        blur_variance_mm2=blur,
        core_shift=source_map.shift,
        core_radius_mm=source.core_radius_mm,
    )


def _diffraction_spread(wavelength_mm: float, spread: float) -> float:
    """The spread diffraction gives the light of an ideal Gaussian beam whose other spread
    (across, mm, or in angle, radians) is ``spread``: lambda / (4 pi spread); 0 if that is 0
    (nothing to spread, such as a beam's angle in a design with no beam)."""
    if spread <= 0.0:
        return 0.0
    return wavelength_mm / (4.0 * math.pi * spread)


def _variances(matrix: np.ndarray, spreads: tuple[float, float]) -> tuple[float, float]:
    """Variances (mm^2) along x and y on the card of a spread at the source of standard
    deviations ``spreads`` along x and y, carried by ``matrix``."""
    carried = matrix**2 @ np.array(spreads) ** 2
    return float(carried[0]), float(carried[1])


def _selected_source(state: OpticalState, sources: list[_Source]) -> int:
    """Which source is measured for the readout: the selected field, or with a light guide its
    core at the selected field's wavelength."""
    if state.light_guide is None:
        return state.selected_field_index
    wavelength = float(state.selected_field.wavelength_nm)
    return next(
        (number for number, source in enumerate(sources) if source.wavelength_nm == wavelength), 0
    )


def rays_per_field(field_count: int, total_rays: int) -> int:
    """Rays over each field's pupil when ``total_rays`` are shared between ``field_count``
    fields: an equal share, no fewer than ``MIN_FIELD_RAYS`` nor more than ``CARD_RAYS``."""
    share = total_rays // max(field_count, 1)
    return int(min(max(share, MIN_FIELD_RAYS), CARD_RAYS))


def d4_sigma_mm(plane: PlaneFootprint, spread: CardSpread | None = None) -> tuple[float, float]:
    """The D4-sigma diameters (mm) of a field's light on a plane, along x and y: four times
    the weighted standard deviation of its rays about their centroid, with what ``spread``
    adds (a light guide's core and diffraction) in quadrature."""
    spread = spread or CardSpread()
    weights = plane.weight
    diameters = []
    for axis, positions in enumerate((plane.x, plane.y)):
        mean = np.average(positions, weights=weights)
        variance = float(np.average((positions - mean) ** 2, weights=weights))
        variance += spread.core_variance_mm2[axis] + spread.blur_variance_mm2[axis]
        diameters.append(4.0 * math.sqrt(max(variance, 0.0)))
    return diameters[0], diameters[1]


def _irradiance(plane: PlaneFootprint, rays: int, spread: CardSpread | None = None) -> np.ndarray:
    """One field's light on the card's pixels, in the units of its rays' weights per pixel.

    Each ray stands for the same share of the pupil (they are spread evenly over it), so the
    weight of the rays falling on a pixel is the light falling there. Each ray's weight is
    shared between the four pixels round it in proportion to how near it is to each
    (``_spread_over_pixels``): counting it whole in one pixel made a moire of the rays' spiral
    against the pixels, some 10 % deep. The picture is then smoothed by ``SMOOTHING_SPACINGS``
    times the spacing between the rays on the plane, which the area they cover and their number
    give (an even disc of radius R has a standard deviation R/2 along x and y, area
    4 pi sx sy). On a Gaussian beam of 3000 rays it is then within 1 % of the true profile.
    ``spread`` adds a light guide's core (a convolution with the core's image) and the
    diffraction blur (in quadrature with the smoothing).

    Only the patch of pixels round the field's light is smoothed (the smoothing's reach,
    ``SMOOTHING_REACH`` sigmas, past its farthest ray): with many small beams on the card,
    smoothing the whole picture for each was most of the time taken. The rays are spread over
    a canvas wider than the card by that reach and the card cut out of it after smoothing, so
    that a beam wider than the card stays bright to the card's edge (smoothing only the card
    took the dark beyond it for no light, and dimmed its edge by half).
    """
    spread = spread or CardSpread()
    pixel_mm = 2.0 * CARD_HALF_WIDTH_MM / PIXELS
    covered_mm2 = 4.0 * math.pi * float(np.std(plane.x)) * float(np.std(plane.y))
    spacing_mm = math.sqrt(covered_mm2 / max(rays, 1))
    smoothing_px = max(SMOOTHING_SPACINGS * spacing_mm / pixel_mm, MIN_SMOOTHING_PX)
    sigma_px = tuple(  # along y (rows), then x (columns)
        math.sqrt(smoothing_px**2 + spread.blur_variance_mm2[axis] / pixel_mm**2) for axis in (1, 0)
    )
    kernel = _core_kernel(spread, pixel_mm)
    kernel_half_px = (max(kernel.shape) // 2) if kernel is not None else 0
    reach_px = int(math.ceil(SMOOTHING_REACH * max(sigma_px))) + kernel_half_px + 2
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
    smoothed = gaussian_filter(canvas[patch], sigma=sigma_px, mode="constant")
    if kernel is not None:
        smoothed = np.clip(fftconvolve(smoothed, kernel, mode="same"), 0.0, None)
    canvas[patch] = smoothed
    return canvas[card]


def _core_kernel(spread: CardSpread, pixel_mm: float) -> np.ndarray | None:
    """The image of a light guide's core on the card's pixels, an evenly lit disc carried by
    ``spread.core_shift``, its sum 1 (rows along y); None with no core, or one smaller than a
    pixel (the smoothing covers it)."""
    shift = spread.core_shift
    if shift is None or spread.core_radius_mm <= 0.0:
        return None
    radius = spread.core_radius_mm
    half_x_mm = radius * math.hypot(shift[0, 0], shift[0, 1])
    half_y_mm = radius * math.hypot(shift[1, 0], shift[1, 1])
    if max(half_x_mm, half_y_mm) < pixel_mm or abs(np.linalg.det(shift)) < 1e-12:
        return None
    half_columns = int(math.ceil(half_x_mm / pixel_mm)) + 1
    half_rows = int(math.ceil(half_y_mm / pixel_mm)) + 1
    # Each pixel is sampled at KERNEL_SAMPLES x KERNEL_SAMPLES points and lit by the share of
    # them inside the disc, so that the disc's edge is smooth, not a staircase of whole pixels.
    steps = (np.arange(KERNEL_SAMPLES) + 0.5) / KERNEL_SAMPLES - 0.5
    columns, rows = np.meshgrid(
        (np.arange(-half_columns, half_columns + 1)[:, None] + steps).ravel() * pixel_mm,
        (np.arange(-half_rows, half_rows + 1)[:, None] + steps).ravel() * pixel_mm,
    )
    # Back to the core: the points of the card whose place on the core is within the disc.
    on_core = np.linalg.solve(shift, np.vstack([columns.ravel(), rows.ravel()]))
    inside = (np.hypot(on_core[0], on_core[1]) <= radius).reshape(columns.shape)
    kernel = inside.reshape(
        2 * half_rows + 1, KERNEL_SAMPLES, 2 * half_columns + 1, KERNEL_SAMPLES
    ).mean(axis=(1, 3))
    total = kernel.sum()
    if total == 0.0:
        return None
    return kernel / total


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
