"""A synthetic field of stars as the design images them (#379): coma, vignetting and colour.

The stars are points at infinity, spread over a square patch of sky in front of the design,
with a fixed seed so that the same design always shows the same sky (``synthetic_stars``):
one in the middle, one near each corner and each edge, so that the edge of the field is
always seen, and the rest at random, more of them faint than bright.

Each star is traced by itself, as a beam filling the aperture at its own angle in x and y,
with ``RAYS_PER_STAR`` rays at each of three wavelengths (red, green and blue: those of the
image simulation, ``image_simulation.default_wavelengths_nm``). Unlike the image simulation,
which traces one radius of the scene and turns it round the axis, nothing is assumed about
symmetry: spider vanes, an obstruction or a diagonal off the axis, folds that cut the light
and cylindrical lenses all count as they are. The light is lit as the image simulation lights
a scene (``image_simulation.scene_lighting``): centred, filling the aperture that limits it,
and pivoting where the design's beams do.

A star's light is the area of its beam across its direction that gets through, so the field
dims where it is vignetted (and by the cosine of the angle for a stop across the axis). Its
image is **geometric**: there is no diffraction (the star test, ``star_test``, has it), so a
perfect lens images each star to a point. Real stars are much smaller than the field, so
their blur would be a pixel or two in a picture of the whole field: each star's image is
therefore drawn enlarged about its own centre (``magnification``; chosen so that the largest
blur is a few hundredths of the picture, unless given), and the picture says so.

The image is in light (it adds up), softened by a Gaussian of ``SOFTENING_PIXELS`` so that a
perfect star is a dot, not one pixel. ``shown`` gives the screen's values with an arcsinh
stretch (``STRETCH``), as astronomers show stars: faint ones and the outer parts of a blur
stay visible beside the brightest.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from optiland.optic import Optic
from scipy.ndimage import gaussian_filter

from raycrafter.core import scanners
from raycrafter.core.analysis import transmitted
from raycrafter.core.detector import pupil_points
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_plane_text
from raycrafter.core.fields import chief_ray_angle_deg, pivoted
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.glass_path import formula_range_notes
from raycrafter.core.image_simulation import (
    add_light,
    default_wavelengths_nm,
    scene_lighting,
    to_srgb,
)
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.state import AnyField, BeamField, OpticalState
from raycrafter.core.stop import with_stop_filled
from raycrafter.core.vignetting import covered_area, light_from_scene
from raycrafter.core.wavefront import output_is_collimated

STAR_COUNT = 60  # in the default sky, the nine placed ones included
STAR_SEED = 379  # of the default sky: the same stars every time
FAINTEST_MAGNITUDE = 5.0  # below the brightest
EDGE_FRACTION = 0.92  # of the half-width: where the placed stars near the edge are
RAYS_PER_STAR = 800  # at each wavelength
DEFAULT_PIXELS = 500  # across the picture
PIXEL_RANGE = (100, 1500)
LARGEST_WIDTH_DEG = 60.0
# With every field on the axis, the default field reaches the angle at which half the light
# is lost to vignetting, at most this far (degrees).
LARGEST_DEFAULT_CORNER_DEG = 10.0
HALF_LIGHT_ANGLES = 41  # angles tried, from 0 to LARGEST_DEFAULT_CORNER_DEG
FRAME_MARGIN = 1.04  # the picture reaches this much beyond the furthest star's light
# The enlargements offered, and what the automatic one aims for: the largest star's blur (its
# radius holding 95 % of its rays) this share of the picture's half-width.
MAGNIFICATIONS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
AUTOMATIC_BLUR_SHARE = 0.05
BLUR_PERCENTILE = 95.0
STRETCH = 100.0  # of the arcsinh stretch of ``shown``: light 1 / STRETCH is shown a fifth white
SOFTENING_PIXELS = 0.8  # the standard deviation of the softening of the picture
NOT_AT_INFINITY_REASON = (
    "Stars are at infinity, and this design images an object at a finite distance"
)
COLLIMATED_REASON = (
    "The output is collimated, so there is no image: add a lens (for a telescope, a paraxial "
    "lens as the eye)"
)
GEOMETRIC_NOTE = "geometric: no diffraction"


def drawing_note(magnification: float) -> str:
    """The one line that says how the picture is drawn: each star's image enlarged (if it is),
    the arcsinh stretch of the brightness, and no diffraction."""
    enlarged = (
        f"Each star's image enlarged \u00d7{magnification:g} about its centre; "
        if magnification > 1.0
        else ""
    )
    text = f"{enlarged}arcsinh brightness; {GEOMETRIC_NOTE}"
    return text[0].upper() + text[1:]


@dataclass
class Stars:
    """Points of light at infinity: their directions and how bright each is.

    The direction of a star is given by its angles in x and y (degrees): its light comes in
    along (tan x, tan y, 1), reversed, so a star at +y sends light downwards. ``brightness``
    is relative, the brightest 1.
    """

    angle_x_deg: np.ndarray
    angle_y_deg: np.ndarray
    brightness: np.ndarray

    def __len__(self) -> int:
        return int(np.size(self.angle_x_deg))


@dataclass
class StarFieldResult:
    """A field of stars on the image plane.

    ``image`` has shape (rows, columns, 3), the first row at the top (+y) and the first column
    at the left (-x), centred on the axis; it is light, the brightest pixel 1. With nothing
    to show it is empty and ``unavailable_reason`` says why.
    """

    image: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 3)))
    half_width_mm: float = float("nan")  # of the square picture on the image plane
    width_deg: float = float("nan")  # of the square patch of sky
    magnification: float = 1.0  # each star's image is drawn this much enlarged about its centre
    wavelengths_nm: tuple[float, ...] = ()
    stars: Stars | None = None
    # For each star: the centre of its light on the image plane (x, y in mm; NaN if none
    # arrives), the radius holding BLUR_PERCENTILE % of its rays (um, true size) and the share
    # of its light that arrives, relative to a star on the axis with no vignetting.
    centres_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    blur_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    light: np.ndarray = field(default_factory=lambda: np.empty(0))
    notes: list[str] = field(default_factory=list)
    image_orientation: str = ""  # said if the folds make the real image a mirror image
    evaluation_plane: str = ""  # "at the evaluation plane, z = .. mm" while it is separate
    unavailable_reason: str = ""

    @property
    def shown(self) -> np.ndarray:
        """The picture as a screen shows it (sRGB, 0 to 1), stretched by arcsinh (``STRETCH``)."""
        return to_srgb(np.arcsinh(STRETCH * self.image) / np.arcsinh(STRETCH))

    def summary(self) -> dict:
        """The numbers of the result, for agents and scripts (no picture); None for none."""
        return {
            "width_deg": _plain(self.width_deg),
            "half_width_mm": _plain(self.half_width_mm),
            "magnification": _plain(self.magnification),
            "wavelengths_nm": list(self.wavelengths_nm),
            "star_count": 0 if self.stars is None else len(self.stars),
            "stars_with_no_light": int(np.sum(~np.isfinite(self.centres_mm[:, 0]))),
            "largest_blur_um": _plain(_largest(self.blur_um)),
            "least_light": _plain(_smallest(self.light)),
            "notes": list(self.notes),
            "image_orientation": self.image_orientation,
            "evaluation_plane": self.evaluation_plane,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass
class StarRays:
    """Where each star's rays land: arrays of shape (wavelengths, stars, rays)."""

    arrived: np.ndarray  # boolean
    x_mm: np.ndarray  # NaN where a ray does not arrive
    y_mm: np.ndarray
    launched_area: np.ndarray  # (stars,): the area of each star's beam across its direction


# ----------------------------------------------------------------------------- the sky


def synthetic_stars(half_width_deg: float, count: int = STAR_COUNT, seed: int = STAR_SEED) -> Stars:
    """A square patch of sky ``2 half_width_deg`` across, with ``count`` stars.

    The first nine are placed: one in the middle, then near each corner and the middle of
    each edge (``EDGE_FRACTION`` of the way out), so that the edge of the field is always seen.
    The rest are at random (``seed``), evenly over the square in the tangents of their angles,
    as a flat picture of the sky; their magnitudes run to ``FAINTEST_MAGNITUDE`` below the
    brightest, more of them faint than bright.
    """
    if count < 1:
        raise ValueError("There must be at least one star")
    edge = EDGE_FRACTION
    placed_x = np.array([0.0, -edge, edge, -edge, edge, 0.0, 0.0, -edge, edge])
    placed_y = np.array([0.0, -edge, -edge, edge, edge, -edge, edge, 0.0, 0.0])
    placed_magnitude = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0])
    random = np.random.default_rng(seed)
    others = max(0, count - placed_x.size)
    fraction_x = np.concatenate([placed_x, random.uniform(-1.0, 1.0, others)])[:count]
    fraction_y = np.concatenate([placed_y, random.uniform(-1.0, 1.0, others)])[:count]
    # The square root leans towards the faint end, as real star counts do.
    magnitude = np.concatenate(
        [placed_magnitude, FAINTEST_MAGNITUDE * np.sqrt(random.uniform(0.0, 1.0, others))]
    )[:count]
    half_tangent = np.tan(np.radians(half_width_deg))
    return Stars(
        angle_x_deg=np.degrees(np.arctan(fraction_x * half_tangent)),
        angle_y_deg=np.degrees(np.arctan(fraction_y * half_tangent)),
        brightness=10.0 ** (-0.4 * magnitude),
    )


def default_width_deg(state: OpticalState) -> float:
    """The width of the default patch of sky (degrees): its corners at the design's farthest
    field, or, with every field on the axis, at the angle at which vignetting has taken half
    the light (``half_light_angle_deg``)."""
    corner = max(abs(chief_ray_angle_deg(state, light)) for light in state.fields)
    if corner == 0.0:
        lit, _notes = scene_lighting(evaluated_state(state))
        corner = half_light_angle_deg(lit)
    corner = min(corner, 0.5 * LARGEST_WIDTH_DEG)
    width = 2.0 * float(np.degrees(np.arctan(np.tan(np.radians(corner)) / np.sqrt(2.0))))
    return float(f"{width:.3g}")


def half_light_angle_deg(lit: OpticalState) -> float:
    """The field angle (degrees) at which vignetting leaves half the light of the axis, for a
    distant scene filling the aperture; ``LARGEST_DEFAULT_CORNER_DEG`` if it never does by
    then."""
    filled = with_stop_filled(lit)
    angles = np.linspace(0.0, LARGEST_DEFAULT_CORNER_DEG, HALF_LIGHT_ANGLES)
    light = light_from_scene(filled, build_optic(filled), angles)
    if not (np.isfinite(light[0]) and light[0] > 0.0):
        return LARGEST_DEFAULT_CORNER_DEG
    relative = np.where(np.isfinite(light), light / light[0], 0.0)
    dark = np.flatnonzero(relative < 0.5)
    if not dark.size:
        return LARGEST_DEFAULT_CORNER_DEG
    after = int(dark[0])
    before = after - 1
    share = (relative[before] - 0.5) / (relative[before] - relative[after])
    return float(angles[before] + share * (angles[after] - angles[before]))


# ----------------------------------------------------------------------------- the picture


def star_field_reason(state: OpticalState) -> str:
    """Why there is no star field for this design ("" if there may be one): checks that need
    no trace. A collimated output is found by ``compute_star_field``."""
    reason = light_guide_reason(state, "star_field")
    if reason:
        return reason
    if not state.focusing_elements:
        return "No lens on the bench"
    if state.has_finite_object:
        return NOT_AT_INFINITY_REASON
    if scanners.has_scanners(state):
        return scanners.IMAGE_SIMULATION_REASON
    return ""


def compute_star_field(
    state: OpticalState,
    width_deg: float | None = None,
    magnification: float | None = None,
    stars: Stars | None = None,
    wavelengths_nm: tuple[float, ...] | None = None,
    pixels: int = DEFAULT_PIXELS,
) -> StarFieldResult:
    """The design's image of a field of stars, on the image plane (or the evaluation plane
    while it is separate). See the module docstring.

    Parameters
    ----------
    state : OpticalState
        The bench.
    width_deg : float, optional
        Of the square patch of sky (degrees); the default is ``default_width_deg``.
    magnification : float, optional
        How much each star's image is enlarged about its centre; by default the one of
        ``MAGNIFICATIONS`` that makes the largest blur about ``AUTOMATIC_BLUR_SHARE`` of the
        picture's half-width (1 if that is less).
    stars : Stars, optional
        The stars; by default ``synthetic_stars`` over the patch.
    wavelengths_nm : tuple of float, optional
        Red, green and blue, or one shown in grey; ``default_wavelengths_nm`` by default.
    pixels : int
        Across the square picture.

    Raises
    ------
    ValueError
        If the width, magnification, wavelengths or number of pixels is no good.
    """
    state = evaluated_state(state)
    if width_deg is not None and not 0.0 < width_deg <= LARGEST_WIDTH_DEG:
        raise ValueError(
            f"The field's width must be above 0 and at most {LARGEST_WIDTH_DEG:g} degrees, "
            f"not {width_deg!r}"
        )
    if magnification is not None and not 1.0 <= magnification <= MAGNIFICATIONS[-1]:
        raise ValueError(f"The magnification must be 1 to {MAGNIFICATIONS[-1]}")
    if not PIXEL_RANGE[0] <= pixels <= PIXEL_RANGE[1]:
        raise ValueError(f"The picture must be {PIXEL_RANGE[0]} to {PIXEL_RANGE[1]} pixels across")
    wavelengths = _checked_wavelengths(state, wavelengths_nm)
    result = StarFieldResult(
        wavelengths_nm=wavelengths, evaluation_plane=evaluation_plane_text(state)
    )
    reason = star_field_reason(state)
    if reason:
        return replace(result, unavailable_reason=reason)

    lit, notes = scene_lighting(state)
    light = lit.selected_field
    if output_is_collimated(lit, light) and output_is_collimated(with_stop_filled(lit), light):
        return replace(result, unavailable_reason=COLLIMATED_REASON)
    if width_deg is None:
        width_deg = default_width_deg(state)
    if stars is None:
        stars = synthetic_stars(0.5 * width_deg)
    result.width_deg = float(width_deg)
    result.stars = stars
    result.notes = [*notes, *formula_range_notes(state, list(wavelengths))]
    result.image_orientation = image_orientation_text(state)

    traced = trace_stars(lit, build_optic(lit), stars, wavelengths, RAYS_PER_STAR)
    middle = len(wavelengths) // 2
    on_axis_area = _on_axis_area(lit, wavelengths[middle])
    result.light = (
        traced.launched_area * traced.arrived[middle].mean(axis=1) / on_axis_area
        if on_axis_area > 0.0
        else np.full(len(stars), np.nan)
    )
    result.centres_mm, result.blur_um = _centres_and_blur(traced)
    lit_stars = np.isfinite(result.centres_mm[:, 0])
    if not lit_stars.any():
        return replace(result, unavailable_reason="No light from any star reaches the image")

    blur_mm = np.nan_to_num(result.blur_um) * 1e-3
    reach_mm = np.abs(result.centres_mm[lit_stars]).max()
    if magnification is None:
        magnification = _automatic_magnification(float(blur_mm.max()), reach_mm)
    result.magnification = float(magnification)
    result.notes.insert(0, drawing_note(result.magnification))
    half_width_mm = FRAME_MARGIN * float(
        np.max(np.abs(result.centres_mm[lit_stars]) + magnification * blur_mm[lit_stars, None])
    )
    if not half_width_mm > 1e-9:
        return replace(result, unavailable_reason="The whole field is imaged to a point")
    result.half_width_mm = half_width_mm
    result.image = _render(traced, stars, result, wavelengths, pixels)
    return result


def trace_stars(
    lit: OpticalState,
    optic: Optic,
    stars: Stars,
    wavelengths: tuple[float, ...],
    rays_per_star: int,
    pupil: tuple[np.ndarray, np.ndarray] | None = None,
) -> StarRays:
    """Trace every star at every wavelength, from ``rays_per_star`` places spread evenly over
    the aperture (``lit`` from ``scene_lighting``, whose field fills it), or from the places
    ``pupil`` (x, y in the unit pupil) if given."""
    base = lit.selected_field
    assert isinstance(base, BeamField)
    # Each star's beam keeps the pivot the scene's beam has (``fields.pivoted``, #582), as the
    # image simulation's and the star test's do.
    lights: list[AnyField] = [
        pivoted(
            lit,
            replace(
                base,
                angle_deg=float(-angle_y),
                angle_x_deg=float(-angle_x),
                wavelength_nm=wavelength,
            ),
        )
        for wavelength in wavelengths
        for angle_x, angle_y in zip(stars.angle_x_deg, stars.angle_y_deg)
    ]
    pupil_x, pupil_y = pupil_points(rays_per_star) if pupil is None else pupil
    rays_per_star = pupil_x.size
    launched, unaimable = launch_fields_reporting(lit, lights, optic, pupil_x, pupil_y)
    rays = join_rays(launched)
    shape = (len(wavelengths), len(stars), rays_per_star)
    # The beam's area across its direction, read before the trace moves the rays on: the
    # light a star sends in (``vignetting.light_from_scene``), at the middle wavelength.
    start_x, start_y, along = (
        np.array(getattr(rays, name), dtype=float).reshape(shape)[len(wavelengths) // 2]
        for name in ("x", "y", "N")
    )
    launched_area = np.array(
        [
            along[number].mean()
            * covered_area(
                pupil_x,
                pupil_y,
                start_x[number],
                start_y[number],
                np.ones(rays_per_star, dtype=bool),
            )
            for number in range(len(stars))
        ]
    )
    rays = trace_rays(optic, rays)
    arrived = transmitted(rays).reshape(shape)
    for number in unaimable:
        arrived[np.unravel_index(number, shape[:2])] = False
    x_mm, y_mm = (
        np.where(arrived, np.asarray(getattr(rays, name), dtype=float).reshape(shape), np.nan)
        for name in "xy"
    )
    return StarRays(arrived, x_mm, y_mm, launched_area)


def _checked_wavelengths(
    state: OpticalState, wavelengths_nm: tuple[float, ...] | None
) -> tuple[float, ...]:
    if wavelengths_nm is None:
        return default_wavelengths_nm(state)
    wavelengths = tuple(float(value) for value in wavelengths_nm)
    if len(wavelengths) not in (1, 3) or not all(value > 0.0 for value in wavelengths):
        raise ValueError("Give three wavelengths (red, green, blue) in nm, or one")
    return wavelengths


def _on_axis_area(lit: OpticalState, wavelength_nm: float) -> float:
    """The area across its direction of the beam of a star on the axis (mm^2)."""
    filled = replace(lit.selected_field, wavelength_nm=wavelength_nm)
    star = Stars(np.zeros(1), np.zeros(1), np.ones(1))
    lit = replace(lit, fields=[filled])
    return float(trace_stars(lit, build_optic(lit), star, (wavelength_nm,), 200).launched_area[0])


def _centres_and_blur(traced: StarRays) -> tuple[np.ndarray, np.ndarray]:
    """Each star's centre (the mean of its rays at the middle wavelength, or at all of them if
    none arrives there; NaN if none arrives at all) and the radius about it holding
    BLUR_PERCENTILE % of its rays at every wavelength (um)."""
    middle = traced.x_mm.shape[0] // 2
    star_count = traced.x_mm.shape[1]
    centres = np.full((star_count, 2), np.nan)
    blur = np.full(star_count, np.nan)
    for number in range(star_count):
        x, y = traced.x_mm[:, number], traced.y_mm[:, number]
        reference = middle if traced.arrived[middle, number].any() else slice(None)
        if not traced.arrived[reference, number].any():
            continue
        centres[number] = np.nanmean(x[reference]), np.nanmean(y[reference])
        distance = np.hypot(x - centres[number, 0], y - centres[number, 1])
        blur[number] = 1e3 * float(np.nanpercentile(distance, BLUR_PERCENTILE))
    return centres, blur


def _automatic_magnification(largest_blur_mm: float, reach_mm: float) -> float:
    """The largest of ``MAGNIFICATIONS`` that keeps the largest blur within
    ``AUTOMATIC_BLUR_SHARE`` of how far the stars reach from the axis."""
    if not (largest_blur_mm > 0.0 and reach_mm > 0.0):
        return 1.0
    wanted = AUTOMATIC_BLUR_SHARE * reach_mm / largest_blur_mm
    fitting = [value for value in MAGNIFICATIONS if value <= wanted]
    return float(fitting[-1]) if fitting else 1.0


def _render(
    traced: StarRays,
    stars: Stars,
    result: StarFieldResult,
    wavelengths: tuple[float, ...],
    pixels: int,
) -> np.ndarray:
    """Add up each star's light on the picture, each ray carrying its share, every star's
    image enlarged about its centre; softened (``SOFTENING_PIXELS``), the brightest pixel 1."""
    channels = len(wavelengths)
    image = np.zeros((pixels, pixels, channels))
    pixel_mm = 2.0 * result.half_width_mm / pixels
    rays = traced.x_mm.shape[2]
    centres = result.centres_mm
    for channel in range(channels):
        x = centres[:, 0, None] + result.magnification * (
            traced.x_mm[channel] - centres[:, 0, None]
        )
        y = centres[:, 1, None] + result.magnification * (
            traced.y_mm[channel] - centres[:, 1, None]
        )
        weight = (stars.brightness * traced.launched_area)[:, None] / rays
        weight = np.where(traced.arrived[channel] & np.isfinite(x), weight, 0.0)
        add_light(image[:, :, channel], np.nan_to_num(x), np.nan_to_num(y), weight, pixel_mm)
    image = gaussian_filter(image, sigma=(SOFTENING_PIXELS, SOFTENING_PIXELS, 0.0))
    if channels == 1:
        image = np.repeat(image, 3, axis=2)
    brightest = image.max()
    return image / brightest if brightest > 0.0 else image


def _largest(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else float("nan")


def _smallest(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.min()) if finite.size else float("nan")


def _plain(value: float) -> float | None:
    """A number for a summary: a plain float, or None where there is none (NaN)."""
    return float(value) if np.isfinite(value) else None
