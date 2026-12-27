"""A spot at the image plane (``SpotResult``) and how it is measured.

A spot is built from traced rays (``spot_from_rays``); where rims or obstructions cut the beam so
that few of its rays get through, its numbers come from rays laid over the light that is left
(``refit_sparse_spots``, #410, #412). The rays are straight lines after the last surface, so the
RMS radius at other planes needs no new trace (``rms_through_focus``). ``airy_ring`` gives the
Airy radius the spot is compared with.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from optiland.optic import Optic

from raycrafter.core import (
    aiming,
    grid_trace,
    light_cut_policy,
    obstructions,
    pupil_fit,
    scanners,
    shadow_quadrature,
)
from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.beam_profile import (
    airy_scale,
    light_fill_factor,
    root_of_mean_square,
    weighted_mean,
)
from raycrafter.core.compiled_trace import trace_to_image
from raycrafter.core.cylinders import has_cylinders, has_shaped_openings
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.image_surface import (
    FLAT_IMAGE,
    ImageShape,
    on_shifted_image,
)
from raycrafter.core.pupil_quadrature import polar_nodes
from raycrafter.core.ray_launch import launch_rays
from raycrafter.core.spot_pupil import SPOT_RINGS, quadrature_pupil, spot_pupil
from raycrafter.core.state import (
    AnyField,
    OpticalState,
)

# Where something cuts the beam so heavily that fewer of a spot's drawn rays than this get
# through, a gap optimisation (``gap_optimisation``) counts the light by the fitted pattern
# (``pupil_fit``). Two rings' worth. A spot, and the collimation, fit their pattern to the light
# at any cut that leaves a round opening (``pattern_is_cut``, ``fit_is_better``).
MIN_SPOT_RAYS = 19
# Of the drawn rays of a pattern fitted to a cut beam, the share that must get through for the
# fit to be of a round opening (``fit_is_better``).
FIT_FILLS_OPENING = 0.99


# ``SpotResult.measured_by``: which rays a spot's numbers come from.
PATTERN = "pattern"
LIT_PUPIL = shadow_quadrature.LIT_PUPIL
FITTED_PATTERN = "fitted pattern"
PLAIN_GRID = "plain grid"
POLAR_GRID = "polar grid"
# Rays across the box of the light (``_plain_grid_spot``) where the shadow rays cannot measure a
# spot, and how much wider than the box the grid is laid (a share of its size on each side).
PLAIN_GRID_SAMPLES, PLAIN_GRID_MARGIN = 65, 0.02
# How much larger the measured RMS radius may be than that of the drawn rays, if so many get through
WIDER_THAN_DRAWN, DRAWN_TO_COMPARE = 1.4, 30
REACHES_BEYOND_DRAWN = 2.0  # the same, of how far apart their outermost rays land
POINT_MM = 1e-6  # a spot smaller than this is a point, but for rounding
# The same while something is dragged: a quarter of the rays, laid over the light's box itself, whose
# sides a rectangle's light fills (with the margin its edges fall within cells: up to 4 % small).
DRAGGED_GRID_SAMPLES, DRAGGED_GRID_MARGIN = 33, 0.0
# Rings (Gauss-Legendre in r^2) and spokes of the polar rule over the whole pupil
# (``_polar_grid_spot``) that measures a spot a rim cuts only a sliver of (#568): 1728 rays, as
# converged as 48 x 144 to 1e-5 of the RMS radius on the design that showed it.
POLAR_GRID_RINGS, POLAR_GRID_SPOKES = 24, 72


@dataclass
class SpotResult:
    """Spot diagram data at the image plane.

    A spot has two sets of rays (``spot_pupil``): those drawn, and those its numbers come
    from. ``x`` and ``y`` are the drawn rays only, relative to the spot centroid, for plotting.
    The ``position_*`` and ``slope_*`` arrays are those of all the rays, ``drawn`` marking the
    drawn ones: their absolute transverse positions and slopes (dx/dz, dy/dz) at the image
    plane. With them the rays can be propagated to other planes, which is how
    autofocus and the through-focus plot work without re-tracing. ``numerical_aperture`` is
    n' sin(theta'), the index of the medium the image is in (``image_index``) times the sine
    of the half-angle of the converging cone: the larger of its two sections' (0 for a parallel
    beam), as for a wavefront (``PupilWave.numerical_aperture``). ``wavelength_um`` is
    the wavelength the rays were traced at, in vacuum (as everywhere in RayCrafter).

    Each ray counts by the light it stands for (``weight``, see ``SpotPupil.weights``) in the
    centroid, the RMS radius and the best focus; a drawn ray counts for nothing. Where rims or
    obstructions cut the light, the rays that count are those of ``shadow_quadrature`` (#410,
    #412); the weights of those that take spider vanes' shadows off are negative (#414).
    ``measured_by`` says which rays: ``PATTERN`` (``spot_pupil``'s), ``LIT_PUPIL``
    (``shadow_quadrature``'s), ``PLAIN_GRID`` (a grid over the light, where those cannot be laid
    out or their weights are not those of light: wide vanes), ``POLAR_GRID`` (a fine polar rule
    over the whole pupil, where a rim cuts only a sliver of it, #568) or ``FITTED_PATTERN``
    (``pupil_fit``'s, where the plain grid finds no light either).

    Only rays that reach the image plane are included. If none do, the arrays are empty and
    ``rms_radius`` is NaN.

    Where the measuring rays of a cut beam cannot be laid out over its light, they are those of
    a plain grid over it (``refit_sparse_spots``). ``pattern_rays_through`` still counts
    those of the pattern over the whole beam: its drawn rays that get through. Use it to ask
    how much is cut off.
    """

    x: np.ndarray
    y: np.ndarray
    rms_radius: float
    centroid_y: float
    position_x: np.ndarray
    position_y: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray
    numerical_aperture: float
    wavelength_um: float
    weight: np.ndarray
    drawn: np.ndarray  # of bool, one per ray: True for those of the spot diagram
    image_index: float = 1.0  # of the medium at the image plane (#188)
    image_shape: ImageShape = FLAT_IMAGE  # of the image surface (#191)
    pattern_rays_through: int = 0  # drawn rays of the pattern over the whole beam
    # The normalised pupil radius of each ray in ``x`` and ``y`` in its spot pattern (for a
    # refitted spot, before the pattern was fitted to the light), which tells its ring; known
    # for ``trace_fast``'s spots, None for others (#360).
    drawn_pupil_radius: np.ndarray | None = None
    measured_by: str = PATTERN  # or LIT_PUPIL, PLAIN_GRID, POLAR_GRID or FITTED_PATTERN (above)
    # The NA of each section: n' times half the spread of the direction cosines across x (y)
    # of the light that gets through (#546). A cylinder's two sections differ (``airy_ring``, #477).
    numerical_aperture_x: float = 0.0
    numerical_aperture_y: float = 0.0
    # Of Gaussian light: the beam's 1/e^2 radius over the radius of the light that gets through
    # (``beam_profile.light_fill_factor``, #506), which sets its equivalent Airy radius. None for
    # uniform light.
    light_fill_factor: float | None = None
    # The box (low x, high x, low y, high y) of the launch points in the pupil of the rays it was
    # built from that got through (``spot_from_rays``' ``pupil_points``), whose spread
    # ``_apertures_out_to`` scales its NA by (#546); None where not given. Left as it is when
    # other rays measure the spot.
    pupil_extent: tuple[float, float, float, float] | None = None

    @property
    def depth_of_focus_mm(self) -> float:
        """n' lambda / NA^2 (mm): the scale over which the focus blurs; inf for parallel rays."""
        if self.numerical_aperture <= 0.0:
            return float("inf")
        wavelength_mm = self.wavelength_um * 1e-3
        return self.image_index * wavelength_mm / self.numerical_aperture**2

    @property
    def has_light(self) -> bool:
        """True if at least one ray reaches the image plane."""
        return self.position_x.size > 0

    @property
    def drawn_position_x(self) -> np.ndarray:
        """The absolute x (mm) of the drawn rays on the image plane."""
        return self.position_x[self.drawn]

    @property
    def drawn_position_y(self) -> np.ndarray:
        """The absolute y (mm) of the drawn rays on the image plane."""
        return self.position_y[self.drawn]

    @property
    def measuring_ray_count(self) -> int:
        """The number of rays that count in the centroid, RMS radius and focus (not drawn)."""
        return int(np.count_nonzero(self.weight))


def spot_from_rays(
    rays,
    wavelength_um: float,
    which: slice = slice(None),
    *,
    weights: np.ndarray,
    drawn: np.ndarray,
    gaussian_radii: np.ndarray | None,
    image_index: float = 1.0,
    image_shape: ImageShape = FLAT_IMAGE,
    pupil_radius: np.ndarray | None = None,
    pupil_points: tuple[np.ndarray, np.ndarray] | None = None,
) -> SpotResult:
    """Build a SpotResult from the transmitted Optiland rays traced to the image plane.

    ``which`` picks the spot's rays out of a trace that holds others too, ``weights`` is the
    light each of those stands for (``SpotPupil.weights``) and ``drawn`` marks those of the
    spot diagram (``SpotPupil.drawn``). ``gaussian_radii`` (``SpotPupil.gaussian_radii``) is where
    each of them lies in a Gaussian beam, None for uniform light; it has no default, so that no
    caller's Airy radius is taken as a uniform beam's by mistake. ``image_index`` is the
    index of the medium the image is in (``media.image_index``), which the NA includes, and
    ``image_shape`` the shape of the image surface (``image_surface``). ``pupil_radius``, if
    given, is the normalised pupil radius each of the spot's rays was launched at; the drawn
    ones' are kept (``SpotResult.drawn_pupil_radius``). ``pupil_points``, if given, are
    the pupil x and y each was launched at, whose box over those through is kept
    (``SpotResult.pupil_extent``).
    """
    keep = np.zeros(np.size(rays.x), dtype=bool)
    keep[which] = transmitted(rays)[which]
    if not keep.any():
        no_rays = np.empty(0)
        return SpotResult(
            x=no_rays,
            y=no_rays,
            rms_radius=float("nan"),
            centroid_y=0.0,
            position_x=no_rays,
            position_y=no_rays,
            slope_x=no_rays,
            slope_y=no_rays,
            numerical_aperture=0.0,
            wavelength_um=wavelength_um,
            weight=no_rays,
            drawn=np.empty(0, dtype=bool),
            image_index=image_index,
            image_shape=image_shape,
        )

    x, y = np.asarray(rays.x, dtype=float)[keep], np.asarray(rays.y, dtype=float)[keep]
    direction_x = np.asarray(rays.L, dtype=float)[keep]
    direction_y = np.asarray(rays.M, dtype=float)[keep]
    direction_z = np.asarray(rays.N, dtype=float)[keep]

    arrived_among_them = keep[which]
    weight = np.asarray(weights, dtype=float)[arrived_among_them]
    is_drawn = np.asarray(drawn, dtype=bool)[arrived_among_them]
    if not weight.any():
        # Only drawn rays get through (a sliver of the beam between the quadrature's rings):
        # count those alike rather than have no spot.
        weight = is_drawn.astype(float)
    centroid_x, centroid_y = weighted_mean(x, weight), weighted_mean(y, weight)
    squared = (x - centroid_x) ** 2 + (y - centroid_y) ** 2
    rms_radius = float(root_of_mean_square(weighted_mean(squared, weight)))

    # Numerical aperture of each section: half the spread of the direction cosines across x (y),
    # as for a wavefront (``PupilWave.numerical_aperture``), which handles tilted beams. Half the
    # spread, not the largest angle from the mean direction: that is larger where the light is
    # lopsided (a scanner's face, a beam cut off-centre), which spot and PSF then disagreed on
    # (#546). A parallel beam gives zero.
    aperture_x = image_index * 0.5 * float(np.ptp(direction_x))
    aperture_y = image_index * 0.5 * float(np.ptp(direction_y))

    fill_factor = None
    if gaussian_radii is not None:  # the light's radius, measured as the NA is (and the wave's)
        radii = np.asarray(gaussian_radii, dtype=float)[:, arrived_among_them]
        fill_factor = light_fill_factor(0.5 * float(np.ptp(radii, axis=1).max()))

    pupil_extent = None
    if pupil_points is not None:
        through_x, through_y = (
            np.asarray(points, dtype=float)[arrived_among_them] for points in pupil_points
        )
        pupil_extent = (
            float(through_x.min()),
            float(through_x.max()),
            float(through_y.min()),
            float(through_y.max()),
        )

    return SpotResult(
        x=x[is_drawn] - centroid_x,
        y=y[is_drawn] - centroid_y,
        rms_radius=rms_radius,
        centroid_y=float(centroid_y),
        position_x=x,
        position_y=y,
        slope_x=direction_x / direction_z,
        slope_y=direction_y / direction_z,
        numerical_aperture=max(aperture_x, aperture_y),
        numerical_aperture_x=aperture_x,
        numerical_aperture_y=aperture_y,
        light_fill_factor=fill_factor,
        pupil_extent=pupil_extent,
        wavelength_um=wavelength_um,
        weight=weight,
        drawn=is_drawn,
        image_index=image_index,
        image_shape=image_shape,
        pattern_rays_through=int(is_drawn.sum()),
        drawn_pupil_radius=(
            None
            if pupil_radius is None
            else np.asarray(pupil_radius, dtype=float)[arrived_among_them][is_drawn]
        ),
    )


def pattern_is_cut(drawn_rays_through: int, rings: int = SPOT_RINGS) -> bool:
    """Whether something stops some of a spot pattern's drawn rays, so that its rays may no
    longer sample the light that gets through well (#4).

    The numbers of a spot are averages over rays spread evenly over the pupil. A round cut in
    the pupil leaves the rim of the light between two rings of the pattern, and the rings that
    the cut passes whole make those averages too small or too big: a negative lens that clips
    the back of a wide beam (37 of 127 drawn rays through) gave an RMS spot 8% too small and a
    radius 8% too small, as the outermost ring through was at 0.50 of the pupil's radius and
    the edge at 0.54. The pattern is then fitted to the light (``pupil_fit``), if that helps:
    see ``fit_is_better``.
    """
    return drawn_rays_through < int(spot_pupil(rings).drawn.sum())


def drawn_rays_launched(state: OpticalState, light: AnyField, rings: int = SPOT_RINGS) -> int:
    """How many of a spot pattern's drawn rays are part of the beam: all, but for those launched
    beside a scanner's face that cuts the beam to its outline (``scanners.on_first_face``, #507). Fewer than these
    getting through means that something cuts the light on its way."""
    pattern = spot_pupil(rings)
    drawn_x, drawn_y = pattern.x[pattern.drawn], pattern.y[pattern.drawn]
    on_face = scanners.on_first_face(state, light, drawn_x, drawn_y)
    return drawn_x.size if on_face is None else int(on_face.sum())


def cut_only_by_first_face(
    state: OpticalState, light: AnyField, spot: SpotResult, rings: int = SPOT_RINGS
) -> bool:
    """Whether the only rays missing from a spot's pattern are those launched beside a scanner's
    face with corners (``drawn_rays_launched``). The pattern is then clipped to the shape of the
    face, which it fills: an ellipse fitted to that (``pupil_fit``) would leave out its corners."""
    if not pattern_is_cut(spot.pattern_rays_through, rings) or not spot.has_light:
        return False
    return spot.pattern_rays_through >= drawn_rays_launched(state, light, rings)


FACE_RIM_POINTS = 360  # round the edge of a scanner's face (``_with_face_apertures``)


def _with_face_apertures(
    state: OpticalState, light: AnyField, spot: SpotResult, rings: int
) -> SpotResult:
    """A spot that is ``cut_only_by_first_face`` with the numerical apertures of the whole
    face (``_apertures_out_to`` its edge), and the light fill factor of a Gaussian beam's
    there."""
    pattern = spot_pupil(rings)
    on_face = scanners.on_first_face(state, light, pattern.x, pattern.y)
    angle = np.linspace(0.0, 2.0 * np.pi, FACE_RIM_POINTS, endpoint=False)
    edge = scanners.pupil_drawn_in_to_face(state, light, np.cos(angle), np.sin(angle))
    edge_radii = pattern.gaussian_radii(state, light, *edge)
    return _apertures_out_to(
        spot,
        (float(np.ptp(pattern.x[on_face])), float(np.ptp(pattern.y[on_face]))),
        (float(np.ptp(edge[0])), float(np.ptp(edge[1]))),
        None if edge_radii is None else 0.5 * float(np.ptp(edge_radii, axis=1).max()),
    )


def _with_obstructed_apertures(
    state: OpticalState,
    light: AnyField,
    spot: SpotResult,
    rings: int,
    light_extent: tuple[float, float, float, float] | None = None,
    found: pupil_fit.FoundLight | None = None,
) -> SpotResult:
    """A spot of the pattern over the whole pupil that only obstructions cut (no rim), with the
    NA (and Gaussian light radius) of the light that gets through (#546).

    Each side of each section (low and high x, low and high y) is taken on its own. Where the
    pattern's rays through reach the outer ring's next point round from the pupil's extreme
    (``pupil_fit.REACHES_RIM``, 10 degrees for 6 rings), the light reaches the rim there, and
    its edge is the rim's: spider vanes along x and y stop the outermost rays at 0, 90, 180 and
    270 degrees, which set the spread, but leave the rim lit beside them (the rays through fell
    1.5 % short). Elsewhere an obstruction keeps the light off the rim (a plate over part of the
    pupil), and the edge is where the shadow rays found it (``light_extent``,
    ``ShadowRays.light_extent``: no trace more). Without that, the light box (``found``) is
    searched for only where the section could set the NA; with neither (while dragging, no
    search), the edge is taken at the outermost ray through, up to a ring short (a few % of
    that section's NA). Left as it is where its rays' box is not known
    (``SpotResult.pupil_extent``)."""
    if spot.pupil_extent is None:
        return spot
    low_x, high_x, low_y, high_y = spot.pupil_extent
    low, high = np.array([low_x, low_y]), np.array([high_x, high_y])
    step_rad = 2.0 * math.pi / (6 * rings)  # between the outer ring's points
    reach = min(pupil_fit.REACHES_RIM, math.cos(step_rad)) - 1e-9
    low_at_rim, high_at_rim = low <= -reach, high >= reach
    light_low, light_high = low.copy(), high.copy()
    light_low[low_at_rim], light_high[high_at_rim] = -1.0, 1.0
    short = ~(low_at_rim & high_at_rim)  # the sections with a side off the rim
    if short.any() and light_extent is not None:
        known_low = np.array([light_extent[0], light_extent[2]])
        known_high = np.array([light_extent[1], light_extent[3]])
        light_low = np.where(low_at_rim, -1.0, np.minimum(known_low, low))
        light_high = np.where(high_at_rim, 1.0, np.maximum(known_high, high))
    elif short.any() and found is not None and _could_set_aperture(spot, low, high, short):
        box = found.box()
        if box is not None:
            light_low = np.where(low_at_rim, -1.0, np.minimum(box.low, low))
            light_high = np.where(high_at_rim, 1.0, np.maximum(box.high, high))
    width = light_high - light_low
    return _apertures_out_to(
        spot,
        (float(high[0] - low[0]), float(high[1] - low[1])),
        (float(width[0]), float(width[1])),
        _gaussian_light_radius(state, light, light_low, light_high),
    )


def _could_set_aperture(
    spot: SpotResult, low: np.ndarray, high: np.ndarray, short: np.ndarray
) -> bool:
    """Whether a section with a side off the rim (``short``) could be the spot's larger: its NA
    with that side out at the rim (as far as it could reach) above the other's least (its rays'
    own spread). Pupil points ``low`` to ``high`` (x, y) are those of its rays through."""
    least = np.array([spot.numerical_aperture_x, spot.numerical_aperture_y])
    spread = high - low
    most = np.where(spread > 0.0, least * 2.0 / np.where(spread > 0.0, spread, 1.0), least)
    return any(short[axis] and most[axis] > least[1 - axis] for axis in (0, 1))


def _gaussian_light_radius(
    state: OpticalState, light: AnyField, low: np.ndarray, high: np.ndarray
) -> float | None:
    """The radius (in 1/e^2 radii) of Gaussian light filling the box from ``low`` to ``high``
    (pupil x, y), half its larger width: exact where the pupil's axes are the beam's (a scanner
    turning the light by a multiple of 90 degrees, or none). None for uniform light."""
    corners = spot_pupil().gaussian_radii(
        state, light, np.array([low[0], high[0]]), np.array([low[1], high[1]])
    )
    return None if corners is None else 0.5 * float(np.abs(np.diff(corners, axis=1)).max())


def _apertures_out_to(
    spot: SpotResult,
    rays_spread: tuple[float, float] | None,
    light_width: tuple[float, float],
    light_radius: float | None,
) -> SpotResult:
    """``spot`` with the NA of each section scaled out to the edge of the light (#546), and
    with Gaussian light the fill factor of light of radius ``light_radius`` (in 1/e^2 radii).

    The spot's rays got through at pupil points whose spread (x, y; ``rays_spread``) is up
    to a ring of the pattern short of the light's width across the pupil (``light_width``): a
    face's polygon, an opening's corners or a vane's shadow on the rim lie between the rings, or
    beyond the ellipse a pattern is fitted into. The spread of their direction cosines is scaled
    by the light's width over theirs, as the cosines change nearly in proportion across so
    small a step. A section with no spread of pupil points (or None) is left as it is. The
    larger section is the spot's NA, as for a wavefront (``PupilWave.numerical_aperture``):
    not the distance to a corner."""
    apertures = [spot.numerical_aperture_x, spot.numerical_aperture_y]
    if rays_spread is not None:
        for axis, (spread, width) in enumerate(zip(rays_spread, light_width, strict=True)):
            if spread > 0.0:
                apertures[axis] *= width / spread
    aperture_x, aperture_y = apertures
    fill_factor = spot.light_fill_factor
    if fill_factor is not None and light_radius is not None:
        fill_factor = light_fill_factor(light_radius)
    return replace(
        spot,
        numerical_aperture=max(aperture_x, aperture_y),
        numerical_aperture_x=aperture_x,
        numerical_aperture_y=aperture_y,
        light_fill_factor=fill_factor,
    )


def _apertures_of(spot: SpotResult, source: SpotResult) -> SpotResult:
    """``spot`` with the NAs and the Gaussian light's fill factor of ``source``, a spot of the
    same light measured by other rays."""
    return replace(
        spot,
        numerical_aperture=source.numerical_aperture,
        numerical_aperture_x=source.numerical_aperture_x,
        numerical_aperture_y=source.numerical_aperture_y,
        light_fill_factor=source.light_fill_factor,
    )


def fit_is_better(
    drawn_rays_through: int, fitted_drawn_rays_through: int, rings: int = SPOT_RINGS
) -> bool:
    """Whether the pattern fitted to the light (``pupil_fit``) should replace the pattern
    over the whole beam, of which ``drawn_rays_through`` drawn rays get through, given that
    ``fitted_drawn_rays_through`` of the fitted pattern's do.

    The fit is an ellipse in the box about the light: exact for a round opening, which every
    drawn ray of it then gets through. Where the light is not an ellipse (a fold mirror's
    straight edge on a round beam: 75 to 86% of the fitted rays get through) the fit leaves
    out the corners of the light and is worse than the plain pattern, as long as the plain one
    still has MIN_SPOT_RAYS drawn rays through. Below that the fit is used if it has more.
    """
    drawn = int(spot_pupil(rings).drawn.sum())
    if fitted_drawn_rays_through <= drawn_rays_through:
        return False
    if drawn_rays_through < min(MIN_SPOT_RAYS, drawn):
        return True
    return fitted_drawn_rays_through >= FIT_FILLS_OPENING * drawn


def refit_sparse_spots(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    spots: list[SpotResult],
    rings: int = SPOT_RINGS,
    grids: Sequence[grid_trace.GridTrace | None] | None = None,
    memory: AimMemory | None = None,
    only_obstructed: Sequence[bool] | None = None,
) -> list[SpotResult]:
    """The spots, drawn and measured again where rims or obstructions cut their light.

    ``spots`` are the lights' spots (``spot_pupil``), drawn with ``rings`` hexapolar rings.

    - Drawn: one with any of its drawn rays stopped (``pattern_is_cut``) is replaced by that
      of the pattern fitted to the part of the pupil that gets through (``pupil_fit``, #129),
      where that is better (``fit_is_better``): so that a beam cut to a small part of itself
      still shows its spot. A spot with no light that the fit finds none for stays as it is,
      and one that only a scanner's face cuts keeps the clipped pattern
      (``cut_only_by_first_face``, #507).
    - Measured: the measuring rays of a cut spot, or of any in a design with obstructions
      (#374), are then those laid out over the part of the pupil that gets through
      (``shadow_quadrature``, #410, #412): the edge of the light falls between the rings of
      ``spot_pupil``, and the fitted pattern is an ellipse in the box about the light. Where
      they cannot be, those of a plain grid over the light (#365, #474), or failing that
      those of the fitted pattern (``SpotResult.measured_by``).

    Either way the new spot's weights add up to the share of the light that gets through, so
    spots can still be added together. ``grids`` are the lights'
    ``grid_trace.GridTrace``, if the caller has traced them already (None for a light
    that needs none); else they are traced here. ``memory`` speeds up aiming their fields at
    the stop (``aim_memory.AimMemory``).

    ``only_obstructed`` says of each light whether only obstructions cut its spot, no rim
    (``trace_fast`` finds it as for ``quickly_refit_spots``, so that both decide alike);
    without it, whether its shadow rays find no rim. Such a spot's NA is that of the light
    through, out to the rim where it reaches it (``_with_obstructed_apertures``, #546),
    whatever rays measure it.

    This traces again, which overwrites what ``optic`` holds of its last trace.
    """
    pattern = spot_pupil(rings)
    drawn_rays = int(pattern.drawn.sum())
    # A light cut keeps its pattern within ``light_cut_policy.quick_light_cuts`` (the window).
    cut = [
        pattern_is_cut(spot.pattern_rays_through, rings)
        and not light_cut_policy.keeps_pattern(spot.pattern_rays_through, drawn_rays)
        for spot in spots
    ]
    if grids is None:
        needed = [
            number
            for number, is_cut in enumerate(cut)
            if is_cut or obstructions.has_obstructions(state)
        ]
        traced_grids: list[grid_trace.GridTrace | None] = [None] * len(lights)
        if needed:
            needed_lights = [lights[number] for number in needed]
            traced = grid_trace.trace_grids(state, optic, needed_lights, memory=memory)
            for number, traced_grid in zip(needed, traced, strict=True):
                traced_grids[number] = traced_grid
        grids = traced_grids
    complete = grid_trace.complete_grids(state, optic, lights, grids, memory)
    drawn_x, drawn_y = pattern.x[pattern.drawn], pattern.y[pattern.drawn]
    shaped = has_shaped_openings(state)
    obstructed = obstructions.has_obstructions(state)
    quadrature_size = quadrature_pupil().size
    refitted = []
    decided: Sequence[bool | None] = (
        [None] * len(spots) if only_obstructed is None else only_obstructed
    )
    for light, spot, is_cut, grid, decision in zip(
        lights, spots, cut, complete, decided, strict=True
    ):
        found = pupil_fit.FoundLight(state, optic, light, memory)  # searched for once at most
        # A rim that stops a drawn ray but none of the quadrature's: it cuts a sliver of the
        # pupil, thinner than the lit-pupil grid can see (#568).
        sliver = is_cut and not obstructed and int((~spot.drawn).sum()) == quadrature_size
        shadow = None
        if grid is not None:
            shadow = shadow_quadrature.shadow_rays(
                state, optic, light, grid, drawn_x, drawn_y, spot.pattern_rays_through, memory
            )
        # A spot a rim cuts is refitted, so the drawn pattern fills its lit pupil; a spot
        # only obstructions cut keeps the pattern, whose light spans the whole pupil.
        clipped = cut_only_by_first_face(state, light, spot, rings)
        if clipped:
            spot = _with_face_apertures(state, light, spot, rings)
        obstructed_only = (
            shadow is not None and not shadow.cut_by_rims if decision is None else decision
        )
        obstructed_only = obstructed_only and not clipped
        fitted = (
            is_cut
            and not clipped
            and not obstructed_only
            and (shadow is None or shadow.cut_by_rims)
        )
        if fitted:
            spot = _fitted_spot(state, optic, light, spot, rings, memory, found=found)
        between_obstructions = None  # its NA where only obstructions cut it
        if obstructed_only:
            between_obstructions = _with_obstructed_apertures(
                state,
                light,
                spot,
                rings,
                None if shadow is None else shadow.light_extent,
                found,
            )
            spot = between_obstructions
        measured = None
        if shadow is not None:
            measured = shadow_quadrature.measured_spot(state, light, spot, shadow)
            if measured is not None and _wider_than_drawn(measured):
                measured = None
        if measured is None and shadow is not None:
            # The shadow rays' weights are not those of light (``measured_spot``; wide vanes,
            # #423 review), or some are not of the light drawn: measured by a plain grid over
            # the light instead.
            measured = _plain_grid_spot(state, optic, light, spot, found)
        if measured is None and is_cut and not fitted and not clipped:
            spot = _fitted_spot(state, optic, light, spot, rings, memory, found=found)
        if measured is None and is_cut and (shaped or not obstructed):
            # No shadow rays: the light's edge is not where a rim stops rays (total internal
            # reflection at a steep face, a cylinder's slab, which the shadow rays' disc may not
            # cover), or they could not be laid out. The fitted pattern (an ellipse in the box
            # about the light) measures such a spot small: 2 % for a cone overfilling a steep
            # plano-convex, 6 % for a light guide's NA 0.59 cone on a curved face, 17 % for a
            # rectangular cylinder (#365, #474). A plain grid over the light measures them to
            # 0.2 % (1 % off axis) of a grid 6 times finer. Off the drag path only
            # (``exact_lit_pupil``): a grid's trace more per such spot per settled change
            # (0.3 s on an Olympus objective, where the fitted pattern takes 1.5 s). With
            # obstructions the pattern stays (vanes narrower than the grid's cells, #413).
            # A sliver is cut off the edge of the pupil: its polar rule sums that to 0.01 %,
            # where the grid's staircase reads the RMS 0.4 % low (#568).
            if sliver:
                measured = _polar_grid_spot(state, optic, light, spot, found)
            if measured is None:
                measured = _plain_grid_spot(state, optic, light, spot, found)
        spot = spot if measured is None else measured
        if between_obstructions is not None:  # whichever rays measured it
            spot = _apertures_of(spot, between_obstructions)
        refitted.append(spot)
    return refitted


def has_kept_patterns(spots: list[SpotResult], rings: int = SPOT_RINGS) -> bool:
    """Whether a rim cuts a spot that is still measured by its pattern although it is
    ``light_cut_policy.lightly_cut``: one that ``quick_light_cuts`` kept, which an exact
    pass measures better. A spot cut more than that, or with no light, is left out: the exact
    pass would give it nothing better."""
    drawn_rays = int(spot_pupil(rings).drawn.sum())
    return any(
        spot.measured_by == PATTERN
        and pattern_is_cut(spot.pattern_rays_through, rings)
        and light_cut_policy.lightly_cut(spot.pattern_rays_through, drawn_rays)
        for spot in spots
    )


def quickly_refit_spots(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    spots: list[SpotResult],
    rings: int,
    keep_pattern: list[bool],
    memory: AimMemory | None = None,
    only_obstructed: list[bool] | None = None,
) -> list[SpotResult]:
    """The spots as ``refit_sparse_spots`` gives them, but quicker and less exactly: for while
    something is dragged (``trace_fast``'s ``exact_lit_pupil``), as before #410 and #412.

    The selected field's spot, if cut, is drawn and measured by the pattern fitted to its light
    (``pupil_fit``), to within about 1 % on its RMS radius. That pattern is an ellipse, and
    measured the light through a rectangle, without its corners, 12 to 19 % small (#23): with a
    cylinder or a rectangle on the bench a coarse grid over the light measures the spot instead
    (``DRAGGED_GRID_SAMPLES``), to about 1 % too. The other fields' cut spots keep
    their pattern (a few per cent off, more if little light gets through) until the bench
    settles: fitting takes several traces of each field, most of a drag's time with nine scan
    points through black boxes, and only the selected field's numbers are shown (Rob, 261224).
    The selected one keeps its pattern too if ``keep_pattern`` says that only obstructions
    cut it (#374), or only the rim of an off-axis parabola's filled stop, inside its disc
    (``pupil_fit.cut_only_inside_oap_stop``, #406): its light then spans (most of) the whole
    pupil, and it is measured by the rings of ``spot_pupil``, which may be about 1 % off as
    well (#410). The same goes for one that only a scanner's face with corners cuts (#507),
    out of the ellipse round it. No grid is traced. The rays that will not aim are given up on sooner
    (``aiming.WHILE_DRAGGING``, #447). ``only_obstructed`` says of each that only obstructions
    cut it (no rim): its NA is then that of the light through (``_with_obstructed_apertures``,
    #546), as ``refit_sparse_spots`` gives it.

    ``memory`` speeds up aiming their fields at the stop (``aim_memory.AimMemory``). This
    traces again, which overwrites what ``optic`` holds of its last trace.
    """
    if only_obstructed is None:
        only_obstructed = [False] * len(spots)
    refitted = []
    for number, (light, spot, keep, obstructed_only) in enumerate(
        zip(lights, spots, keep_pattern, only_obstructed, strict=True)
    ):
        is_selected = number == state.selected_field_index
        if cut_only_by_first_face(state, light, spot, rings):
            spot = _with_face_apertures(state, light, spot, rings)
        elif obstructed_only:  # no search while dragging: up to a ring short off the rim
            spot = _with_obstructed_apertures(state, light, spot, rings)
        elif is_selected and pattern_is_cut(spot.pattern_rays_through, rings) and not keep:
            effort = aiming.WHILE_DRAGGING
            found = pupil_fit.FoundLight(state, optic, light, memory, effort)
            spot = _fitted_spot(state, optic, light, spot, rings, memory, effort, found)
            if has_shaped_openings(state):
                grid = (DRAGGED_GRID_SAMPLES, DRAGGED_GRID_MARGIN)
                spot = _plain_grid_spot(state, optic, light, spot, found, *grid) or spot
        refitted.append(spot)
    return refitted


def _wider_than_drawn(measured: SpotResult) -> bool:
    """Whether the measuring rays spread far wider than the drawn ones, so that some of them are not
    of the same light. Where a pupil folds over, two rays cross the stop at one place, and aiming
    from the last redraw's solutions can find the other one for a few of them: the RMS radius of a
    reversed eyepiece's field was 14.0 um after an edit and 9.0 um opened anew. A thin ring of
    such rays shows better in how far out they land than in the RMS radius: 211 um, not 183 um,
    for a reversed objective whose measuring rays reached 0.88 mm out and its drawn ones 0.31 mm."""
    if measured.x.size < DRAWN_TO_COMPARE:
        return False
    drawn_mm = float(np.sqrt(np.var(measured.x) + np.var(measured.y)))
    if measured.rms_radius > WIDER_THAN_DRAWN * max(drawn_mm, POINT_MM):
        return True
    lit = ~measured.drawn & (measured.weight != 0.0)
    return any(
        np.ptp(positions[lit]) > REACHES_BEYOND_DRAWN * max(float(np.ptp(drawn)), POINT_MM)
        for positions, drawn in (
            (measured.position_x, measured.x),
            (measured.position_y, measured.y),
        )
        if lit.any()
    )


def _plain_grid_spot(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    spot: SpotResult,
    found: pupil_fit.FoundLight | None = None,
    samples: int = PLAIN_GRID_SAMPLES,
    margin_share: float = PLAIN_GRID_MARGIN,
) -> SpotResult | None:
    """``spot`` with its measuring rays those of a plain square grid over the box of the pupil
    its light gets through (``pupil_fit.find_light_box``, widened by ``margin_share``),
    ``samples`` across, each through it standing for its cell: no negative weights,
    so a sound measure, if coarser than the shadow rays (the grid's staircase at the edges of
    the light). None if no light is found. ``found``: the field's light box, if the fitted
    pattern searched for it already, and its chief ray (searched for again, the box took an
    objective's spot 1 s more, #474 review)."""
    if found is None:
        found = pupil_fit.FoundLight(state, optic, light)
    box = found.box()
    if box is None:
        return None
    margin = margin_share * (box.high - box.low)
    low, high = np.maximum(box.low - margin, -1.0), np.minimum(box.high + margin, 1.0)
    step = (high - low) / samples
    middles = (np.arange(samples) + 0.5) / samples
    pupil_x, pupil_y = (
        each.ravel()
        for each in np.meshgrid(
            low[0] + middles * (high[0] - low[0]), low[1] + middles * (high[1] - low[1])
        )
    )
    inside = np.hypot(pupil_x, pupil_y) <= 1.0
    pupil_x, pupil_y = pupil_x[inside], pupil_y[inside]
    share = np.full(pupil_x.size, float(np.prod(step)) / np.pi)
    measured = _measured_by_traced(state, optic, light, spot, pupil_x, pupil_y, share, found)
    return None if measured is None else replace(measured, measured_by=PLAIN_GRID)


def _polar_grid_spot(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    spot: SpotResult,
    found: pupil_fit.FoundLight,
) -> SpotResult | None:
    """``spot`` with its measuring rays those of a polar Gauss-Legendre rule over the whole
    pupil (``pupil_quadrature.polar_nodes``, ``POLAR_GRID_RINGS`` by ``POLAR_GRID_SPOKES``), each
    that gets through counting for its share: for a spot whose beam a rim cuts only a sliver of,
    off the edge of the pupil (#568). The rule has no staircase round the pupil's edge, where a
    plain grid loses 0.16 % of the area, and its outermost rays lie within 0.0012 of the rim.
    None if no light is found. ``found``: as for ``_plain_grid_spot``."""
    pupil_x, pupil_y, share = polar_nodes(POLAR_GRID_RINGS, POLAR_GRID_SPOKES)
    measured = _measured_by_traced(state, optic, light, spot, pupil_x, pupil_y, share, found)
    return None if measured is None else replace(measured, measured_by=POLAR_GRID)


def _measured_by_traced(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    spot: SpotResult,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    share: np.ndarray,
    found: pupil_fit.FoundLight,
) -> SpotResult | None:
    """``spot`` measured by rays traced from these pupil points, each that gets through standing
    for its ``share`` of the pupil's area (``shadow_quadrature.measured_spot``); None if none
    does, or their moments are not those of light."""
    launched = launch_rays(state, light, optic, pupil_x, pupil_y, found.chiefs)
    rays = trace_to_image(optic, launched, light.wavelength_um)
    through = transmitted(rays)
    if not through.any():
        return None
    direction_z = np.asarray(rays.N, dtype=float)[through]
    traced = shadow_quadrature.ShadowRays(
        pupil_x=pupil_x[through],
        pupil_y=pupil_y[through],
        share=share[through],
        position_x=np.asarray(rays.x, dtype=float)[through],
        position_y=np.asarray(rays.y, dtype=float)[through],
        slope_x=np.asarray(rays.L, dtype=float)[through] / direction_z,
        slope_y=np.asarray(rays.M, dtype=float)[through] / direction_z,
        cut_by_rims=True,
    )
    return shadow_quadrature.measured_spot(state, light, spot, traced)


def _fitted_spot(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    spot: SpotResult,
    rings: int,
    memory: AimMemory | None = None,
    effort: aiming.AimingEffort = aiming.EXACT,
    found: pupil_fit.FoundLight | None = None,
) -> SpotResult:
    """A cut ``spot`` measured by the pattern fitted to its light (``pupil_fit``), where that
    is better (``fit_is_better``); else the spot as it is, but for its NA, which is the fitted
    rays' either way (``_apertures_out_to`` the light's box). ``memory``: a start for aiming
    the field, and ``effort`` how hard to try for rays that will not aim, or ``found`` its
    light box already searched for (``pupil_fit.trace_fitted``)."""
    pattern = spot_pupil(rings)
    fit = pupil_fit.trace_fitted(state, optic, light, pattern.x, pattern.y, memory, effort, found)
    if fit is None:
        return spot
    new = spot_from_rays(
        fit.rays,
        spot.wavelength_um,
        weights=pattern.weights(state, light, fit.pupil_x, fit.pupil_y),
        gaussian_radii=pattern.gaussian_radii(state, light, fit.pupil_x, fit.pupil_y),
        drawn=pattern.drawn,
        image_index=spot.image_index,
        image_shape=spot.image_shape,
        pupil_radius=None if spot.drawn_pupil_radius is None else np.hypot(pattern.x, pattern.y),
        pupil_points=(fit.pupil_x, fit.pupil_y),
    )
    # The fitted rays span the light better than the pattern over the whole beam, kept or not:
    # its NA (and Gaussian light radius) is theirs, out to the light's box (#546).
    box_width = fit.box.high - fit.box.low
    reaching = new
    if new.pupil_extent is not None:
        low_x, high_x, low_y, high_y = new.pupil_extent
        reaching = _apertures_out_to(
            new,
            (high_x - low_x, high_y - low_y),
            (float(box_width[0]), float(box_width[1])),
            _gaussian_light_radius(state, light, fit.box.low, fit.box.high),
        )
    if not fit_is_better(spot.pattern_rays_through, new.x.size, rings):
        return _apertures_of(spot, reaching) if new.has_light else spot
    new = reaching
    whole = pattern.weights(state, light).sum()
    new.weight = new.weight * (fit.light_share * whole / new.weight.sum())
    new.pattern_rays_through = spot.pattern_rays_through
    new.measured_by = FITTED_PATTERN
    return new


def rms_through_focus(spot: SpotResult, offsets) -> np.ndarray:
    """RMS spot radius (mm) if the image plane were moved by each of ``offsets`` (mm).

    Each ray is a straight line after the last surface, so where it meets the moved image
    follows without tracing (``image_surface.on_shifted_image``). This is vectorised over
    offsets (rows) and rays (columns).
    All NaN if no light reaches the image plane.
    """
    if not spot.has_light:
        return np.full(len(offsets), np.nan)
    offsets = np.asarray(offsets, dtype=float)[:, None]
    xs, ys, _rate_x, _rate_y = on_shifted_image(
        spot.image_shape,
        spot.position_x[None, :],
        spot.position_y[None, :],
        spot.slope_x[None, :],
        spot.slope_y[None, :],
        offsets,
    )
    share_of_light = spot.weight / spot.weight.sum()
    spread = (xs - (xs @ share_of_light)[:, None]) ** 2
    spread += (ys - (ys @ share_of_light)[:, None]) ** 2
    return root_of_mean_square(spread @ share_of_light)


def airy_radius(spot: SpotResult) -> float | None:
    """Radius (mm) of the first dark ring of the spot's Airy pattern, 0.61 lambda / NA, were its
    light uniform (``single_airy_radius`` for the radius to show).

    Returns None if the numerical aperture is effectively zero (a parallel beam).
    """
    if spot.numerical_aperture < 1e-6:
        return None
    return 0.61 * spot.wavelength_um * 1e-3 / spot.numerical_aperture


@dataclass(frozen=True)
class AiryRing:
    """The first dark ring of a spot's diffraction pattern: its half widths (mm) along x and y.

    A circle for a design of revolution (``x_mm == y_mm``). With a cylindrical lens the two
    sections have their own NA, the round pupil is squeezed into an ellipse of directions, and
    the pattern is an Airy pattern stretched the same way: its first dark ring is the ellipse of
    half widths 0.61 lambda / NA of each section (#477).
    """

    x_mm: float
    y_mm: float

    @property
    def mean_radius_mm(self) -> float:
        """The radius of the circle of the same area, sqrt(x y): the scale a spot's RMS radius is
        judged against (the Airy radius for a circle)."""
        return math.sqrt(self.x_mm * self.y_mm)

    @property
    def is_circle(self) -> bool:
        """True if the ring is a circle (the design is one of revolution)."""
        return self.x_mm == self.y_mm

    def text_um(self, digits: int = 1) -> str:
        """The radius, or both half widths, in µm: "2.3 µm" or "x 2.3, y 4.6 µm"."""
        if self.is_circle:
            return f"{self.x_mm * 1000:.{digits}f} µm"
        return f"x {self.x_mm * 1000:.{digits}f}, y {self.y_mm * 1000:.{digits}f} µm"


def airy_ring(state: OpticalState, spot: SpotResult) -> AiryRing | None:
    """The first dark ring of ``spot``: a circle of ``airy_radius`` for a design of revolution,
    or each section's 0.61 lambda / NA with a cylindrical lens (``AiryRing``). None if a
    section's light is parallel (its NA is effectively zero: no ring).

    With Gaussian light it is the *equivalent* Airy ring, ``beam_profile.airy_scale`` times
    larger (#139): not a dark ring but the size of an evenly lit pupil's with the same FWHM.
    The scale is that of the spot's own light (``SpotResult.light_fill_factor``, #506).
    """
    return airy_ring_of(spot, has_cylinders(state))


def airy_ring_of(spot: SpotResult, anamorphic: bool) -> AiryRing | None:
    """``airy_ring`` where whether the design has a cylindrical lens (``anamorphic``) is
    already known."""
    scale = airy_scale(spot.light_fill_factor)
    if not anamorphic:
        radius = airy_radius(spot)
        return None if radius is None else AiryRing(scale * radius, scale * radius)
    apertures = (spot.numerical_aperture_x, spot.numerical_aperture_y)
    if min(apertures) < 1e-6:
        return None
    width_x, width_y = (0.61 * spot.wavelength_um * 1e-3 / aperture for aperture in apertures)
    return AiryRing(scale * width_x, scale * width_y)


def single_airy_radius(state: OpticalState, spot: SpotResult) -> float | None:
    """``airy_radius`` (the equivalent one with Gaussian light, as ``airy_ring``), where one
    radius describes the ring: None with a cylindrical lens, whose ring is an ellipse
    (``airy_ring``, #477), as for a parallel beam."""
    radius = None if has_cylinders(state) else airy_radius(spot)
    return None if radius is None else airy_scale(spot.light_fill_factor) * radius
