"""The field limit of an objective: how much of the NA cone an off-axis point can send in (#355).

A pupil-only (aplanatic) model accepts the whole NA cone from every object point. A real
objective does not: its small front lens and its rear group cut the cone more and more as the
point moves off the axis. For scattered light, which leaves the sample far off axis, this
matters as much as the NA. Two forms of limit are provided, both and a third that
is the default of a new objective: ``AutomaticFieldLimit``, a front aperture estimated from the
objective's values. An ``AplanaticObjective`` made with no ``field_limit`` has none, the pure
model.

``FrontAperture`` (the geometric form)
    A circular opening of diameter ``diameter_mm`` in the plane ``distance_mm`` in front of the
    object plane (towards the objective), centred on the axis, in object space (the immersion
    medium, where rays are straight). A ray is accepted if it crosses that plane inside the
    circle. Rays leaving a point at height y fill a cone whose footprint on the plane is a circle
    shifted by y, so the circle clips the outward side of the cone first, as a real front lens
    does. Two numbers (the diameter, the position) fix the whole curve of acceptance against
    height. They cannot follow a real objective's curve from its real working distance (the
    Olympus 20x: rms 0.29 on shares between 0 and 1), so a fitted one is *calibrated*, not
    independent (``calibrate_front_aperture``).

``FieldFalloff`` (the tabulated form)
    A table of the accepted share of the NA cone against object height (a "fall-off curve"). It
    is the calibration, kept as measured: the share is interpolated between the heights (PCHIP,
    so a falling table stays falling) and is 0 beyond the last height (the field radius).
    A ray from a point at height y is accepted if the component of its direction along the
    point's own radial direction, ``u_radial = (L, M) . (X, Y) / |(X, Y)|``, is at most a cutoff
    c(y), that is, the cone is cut by one chord on its outward side. c(y) is chosen so that
    the cut leaves exactly the tabulated share of the cone's solid angle. (A real aperture cuts
    the cone with an arc, not a chord; the share is exact, the shape of the cut is a model.)

What a "share" is. An isotropic emitter at height y radiates into the cone of half-angle
asin(NA / n) about the axis. The share is the fraction of that solid angle the field limit lets
through (1 on axis, by definition: the table is relative to the on-axis value). The objective's
NA and back aperture (at the back focal plane, by default) cut the same cone, so they add
nothing: ``raycrafter.core.objective.acceptance_share`` traces the whole objective and gives the
same share.

Calibration from a list (object height, accepted share): ``FieldFalloff(heights_mm, shares)``
is the list itself, reproduced exactly at its heights; ``calibrate_front_aperture`` is the best
diameter of a front aperture at a stated position, by least squares, and returns the residual
because two numbers cannot follow any curve. Zinter and Levene's reciprocity measurement gives
such a list directly: send a collimated beam into the back aperture at an angle, and the
transmittance against angle is the acceptance against object height.

Ported from the prototype of 2p_tissue_phantom ``virtual_objective`` (issues #6, #7 there).
It has no Qt code.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

# Quadrature of the NA cone: Gauss-Legendre in cos(theta), uniform in azimuth. Equal weights in
# cos(theta) and azimuth are equal solid angles.
_CONE_POLAR_NODES = 160
_CONE_AZIMUTH_NODES = 360
# A ray's field height is computed from its line and carries rounding: the field radius itself
# is inside the field.
_EDGE_TOLERANCE = 1e-9
# The table of the chord cutoff against the share, from which c is read for any share.
_CUTOFF_TABLE_POINTS = 801
_CUTOFF_QUADRATURE_NODES = 400


class FieldLimit(Protocol):
    """What the objective needs of a field limit."""

    def accepts(
        self, focal_plane_xy_mm: np.ndarray, directions: np.ndarray, sin_theta_max: float
    ) -> np.ndarray:
        """Boolean array: whether each ray (a line through the focal plane at ``focal_plane_xy_mm``
        with the unit ``directions``, both (N, 2) and (N, 3)) passes the limit."""
        ...


@dataclass(frozen=True)
class AutomaticFieldLimit:
    """The default limit of a new objective: a front aperture worked out from the objective's
    own values each time it is used, so it follows any change to them
    (``AplanaticObjective.applied_field_limit``)."""

    def to_dict(self) -> dict:
        """Plain-data form, for ``AplanaticObjective.to_dict``."""
        return {"type": "Automatic"}


@dataclass(frozen=True)
class FrontAperture:
    """A circular opening in object space, centred on the axis (the objective's front aperture).

    Parameters
    ----------
    diameter_mm : float
        Clear diameter of the opening.
    distance_mm : float
        Distance of its plane from the object (focal) plane, towards the objective. The
        working distance is the natural value for a front lens; it must lie in front of the
        objective's principal sphere (checked by ``AplanaticObjective``).
    """

    diameter_mm: float
    distance_mm: float

    def __post_init__(self) -> None:
        if not (0 < self.diameter_mm < np.inf):
            raise ValueError("FrontAperture diameter_mm must be positive")
        if not (0 < self.distance_mm < np.inf):
            raise ValueError("FrontAperture distance_mm must be positive")

    def accepts(
        self, focal_plane_xy_mm: np.ndarray, directions: np.ndarray, sin_theta_max: float
    ) -> np.ndarray:
        """Whether each ray crosses the plane of the opening inside it."""
        slope = directions[:, :2] / directions[:, 2:3]
        at_plane = focal_plane_xy_mm + slope * self.distance_mm
        return np.hypot(at_plane[:, 0], at_plane[:, 1]) <= self.diameter_mm / 2.0

    def to_dict(self) -> dict:
        """Plain-data form, for ``AplanaticObjective.to_dict``."""
        return {
            "type": "FrontAperture",
            "diameter_mm": self.diameter_mm,
            "distance_mm": self.distance_mm,
        }


@dataclass(frozen=True)
class FieldFalloff:
    """The accepted share of the NA cone against object height, as a table.

    Parameters
    ----------
    heights_mm : sequence of float
        Object heights (distance from the axis, mm), strictly increasing, starting at 0.
    shares : sequence of float
        The accepted share of the NA cone at each height: 1.0 at height 0, never rising, between
        0 and 1. Relative to the on-axis value (divide by it first if it is not 1; see
        ``read_collected_share``). The table is exact at its own heights. Beyond the last height
        nothing is accepted: the last height is the field radius, so end the table at 0 share if
        the fall-off is to be smooth.
    """

    heights_mm: tuple[float, ...]
    shares: tuple[float, ...]

    def __post_init__(self) -> None:
        heights = np.asarray(self.heights_mm, dtype=float)
        shares = np.asarray(self.shares, dtype=float)
        if not (np.all(np.isfinite(heights)) and np.all(np.isfinite(shares))):
            raise ValueError("FieldFalloff heights_mm and shares must be numbers")
        if heights.ndim != 1 or heights.size < 2 or heights.shape != shares.shape:
            raise ValueError("FieldFalloff needs matching 1-D heights_mm and shares, 2 or more")
        if heights[0] != 0.0 or np.any(np.diff(heights) <= 0):
            raise ValueError("FieldFalloff heights_mm must start at 0 and increase strictly")
        if abs(shares[0] - 1.0) > 1e-9:
            raise ValueError(
                "FieldFalloff shares must be 1.0 on axis (relative to the on-axis value)"
            )
        if np.any(shares < 0) or np.any(shares > 1 + 1e-9) or np.any(np.diff(shares) > 1e-12):
            raise ValueError("FieldFalloff shares must lie in 0..1 and never rise with height")
        object.__setattr__(self, "heights_mm", tuple(float(value) for value in heights))
        object.__setattr__(self, "shares", tuple(float(value) for value in shares))

    @property
    def field_radius_mm(self) -> float:
        """The last tabulated height: nothing is accepted from further out."""
        return self.heights_mm[-1]

    def share(self, height_mm: np.ndarray | float) -> np.ndarray:
        """The accepted share at ``height_mm`` (interpolated; 0 beyond the field radius)."""
        height = np.asarray(height_mm, dtype=float)
        interpolated = PchipInterpolator(self.heights_mm, self.shares)(
            np.minimum(height, self.field_radius_mm)
        )
        return np.where(height > self.field_radius_mm * (1 + _EDGE_TOLERANCE), 0.0, interpolated)

    def accepts(
        self, focal_plane_xy_mm: np.ndarray, directions: np.ndarray, sin_theta_max: float
    ) -> np.ndarray:
        """Whether each ray lies on the accepted side of the chord that cuts its cone."""
        height = np.hypot(focal_plane_xy_mm[:, 0], focal_plane_xy_mm[:, 1])
        on_axis = height < 1e-12  # rounding of a line's crossing point
        safe_height = np.where(on_axis, 1.0, height)
        radial = (
            directions[:, 0] * focal_plane_xy_mm[:, 0] + directions[:, 1] * focal_plane_xy_mm[:, 1]
        ) / safe_height
        share = self.share(height)
        cutoff = _cutoff_for_share(share, sin_theta_max)
        accepted = radial <= cutoff
        accepted = np.where(on_axis, True, accepted)
        return np.where(height > self.field_radius_mm * (1 + _EDGE_TOLERANCE), False, accepted)

    def to_dict(self) -> dict:
        """Plain-data form, for ``AplanaticObjective.to_dict``."""
        return {
            "type": "FieldFalloff",
            "heights_mm": list(self.heights_mm),
            "shares": list(self.shares),
        }


def field_limit_from_dict(
    data: dict | None,
) -> AutomaticFieldLimit | FrontAperture | FieldFalloff | None:
    """Rebuild a field limit from ``to_dict`` output (None stays None).

    The kind is its "type", or, for the plain ``dataclasses.asdict`` form of the design's state
    (``raycrafter.core.state.state_to_dict``), the keys it has (none: the automatic limit).
    The type "none" asks for no limit.

    Raises
    ------
    ValueError
        For a kind or keys that are not a field limit.
    """
    if data is None:
        return None
    if not data:  # ``asdict`` of a limit with no values
        return AutomaticFieldLimit()
    kind = data.get("type")
    if kind == "none":
        return None
    if kind == "Automatic":
        return AutomaticFieldLimit()
    if kind is None:
        kind = "FieldFalloff" if "heights_mm" in data else "FrontAperture"
    if kind == "FrontAperture":
        return FrontAperture(data["diameter_mm"], data["distance_mm"])
    if kind == "FieldFalloff":
        return FieldFalloff(tuple(data["heights_mm"]), tuple(data["shares"]))
    raise ValueError(f"unknown field limit type {kind!r}")


def _cone_fraction_below(cutoff: np.ndarray, sin_theta_max: float) -> np.ndarray:
    """The fraction of the solid angle of a cone (half-angle asin(sin_theta_max)) whose direction
    component along one transverse axis, u, is at most ``cutoff``.

    For a polar angle theta the part of the circle (azimuth) with sin(theta) cos(phi) <= c is 1
    if c >= sin(theta), 0 if c <= -sin(theta) and 1 - arccos(c / sin(theta)) / pi between, so the
    fraction is an integral over theta of sin(theta) times that. The arccos has a square-root
    start at sin(theta) = |c|, which the substitution theta = theta_c + (theta_max - theta_c) t^2
    removes. Negative c uses the symmetry g(-c) = 1 - g(c).
    """
    cutoff = np.atleast_1d(np.asarray(cutoff, dtype=float))
    theta_max = np.arcsin(sin_theta_max)
    solid_angle_scale = 1.0 - np.cos(theta_max)
    nodes, weights = np.polynomial.legendre.leggauss(_CUTOFF_QUADRATURE_NODES)
    nodes, weights = (nodes + 1) / 2, weights / 2  # on 0..1
    fractions = np.empty(cutoff.shape)
    for index, value in enumerate(cutoff):
        magnitude = abs(value)
        if magnitude >= sin_theta_max:
            below = 1.0
        else:
            theta_c = np.arcsin(magnitude)
            theta = theta_c + (theta_max - theta_c) * nodes**2
            jacobian = 2.0 * (theta_max - theta_c) * nodes
            ratio = np.clip(magnitude / np.sin(theta), -1.0, 1.0)
            azimuth_share = 1.0 - np.arccos(ratio) / np.pi
            full_part = 1.0 - np.cos(theta_c)  # sin(theta) <= |c|: the whole circle counts
            rest = np.sum(weights * jacobian * np.sin(theta) * azimuth_share)
            below = (full_part + rest) / solid_angle_scale
        fractions[index] = below if value >= 0 else 1.0 - below
    return fractions


@lru_cache(maxsize=16)
def _cutoff_table(sin_theta_max: float) -> PchipInterpolator:
    """Chord cutoff c as a function of the accepted share, for a cone of this size."""
    cutoffs = np.linspace(-sin_theta_max, sin_theta_max, _CUTOFF_TABLE_POINTS)
    shares = _cone_fraction_below(cutoffs, sin_theta_max)
    shares[0], shares[-1] = 0.0, 1.0
    return PchipInterpolator(shares, cutoffs)


def _cutoff_for_share(share: np.ndarray, sin_theta_max: float) -> np.ndarray:
    """The chord cutoff on u_radial that leaves ``share`` of the cone (1 -> no cut)."""
    clipped = np.clip(np.asarray(share, dtype=float), 0.0, 1.0)
    return np.where(clipped >= 1.0, np.inf, _cutoff_table(float(sin_theta_max))(clipped))


@lru_cache(maxsize=8)
def cone_directions(
    sin_theta_max: float,
    polar_nodes: int = _CONE_POLAR_NODES,
    azimuth_nodes: int = _CONE_AZIMUTH_NODES,
) -> tuple[np.ndarray, np.ndarray]:
    """Unit directions filling the cone about +z of half-angle asin(sin_theta_max), and the
    weights (summing to 1) that make a sum over them an average over solid angle.

    Returns
    -------
    directions : numpy.ndarray
        (N, 3) unit vectors (the arrays are cached: do not change them).
    weights : numpy.ndarray
        (N,) solid-angle weights.
    """
    nodes, polar_weights = np.polynomial.legendre.leggauss(polar_nodes)
    cos_max = np.sqrt(1.0 - sin_theta_max**2)
    cosine = (
        cos_max + (1.0 - cos_max) * (nodes + 1) / 2
    )  # uniform in cos(theta) = uniform in solid angle
    polar_weights = polar_weights / 2
    azimuth = (np.arange(azimuth_nodes) + 0.5) * 2 * np.pi / azimuth_nodes
    cosine_grid, azimuth_grid = np.meshgrid(cosine, azimuth, indexing="ij")
    sine_grid = np.sqrt(1.0 - cosine_grid**2)
    directions = np.stack(
        [sine_grid * np.cos(azimuth_grid), sine_grid * np.sin(azimuth_grid), cosine_grid], axis=-1
    ).reshape(-1, 3)
    weights = np.repeat(polar_weights, azimuth_nodes) / azimuth_nodes
    return directions, weights


def cone_share(
    limit: FieldLimit,
    height_mm: float,
    sin_theta_max: float,
    *,
    polar_nodes: int = _CONE_POLAR_NODES,
    azimuth_nodes: int = _CONE_AZIMUTH_NODES,
) -> float:
    """The share of the NA cone of an isotropic emitter at ``height_mm`` that ``limit`` accepts
    (the quadrature of ``cone_directions``; coarser grids are faster and less exact)."""
    directions, weights = cone_directions(sin_theta_max, polar_nodes, azimuth_nodes)
    focal_plane_xy = np.tile([height_mm, 0.0], (directions.shape[0], 1))
    return float(np.sum(weights * limit.accepts(focal_plane_xy, directions, sin_theta_max)))


def calibrate_front_aperture(
    heights_mm: np.ndarray,
    shares: np.ndarray,
    *,
    numerical_aperture: float,
    object_index: float,
    distance_mm: float | None = None,
    distance_range_mm: tuple[float, float] | None = None,
) -> tuple[FrontAperture, float]:
    """Fit a front aperture to a list of (object height, accepted share of the NA cone).

    Least squares on the shares. The diameter is always fitted. The position is either stated
    (``distance_mm``) or fitted within ``distance_range_mm``. The list is relative to the
    on-axis value, so the aperture must pass the whole cone on the axis: its diameter is at
    least the cone's footprint on its plane, which is the constraint here.

    Parameters
    ----------
    heights_mm, shares : array-like
        Object height and accepted share of the NA cone (relative to the on-axis value).
    numerical_aperture, object_index : float
        Of the objective: the cone is asin(NA / n).
    distance_mm : float, optional
        Where the aperture is, from the object plane (e.g. the working distance).
    distance_range_mm : (float, float), optional
        Search range for the position when ``distance_mm`` is not given.

    Returns
    -------
    (FrontAperture, float)
        The fitted aperture and the rms of (model share - listed share). Two numbers cannot
        follow any curve: check the residual (a warning is raised above 0.1). For the Olympus 20x
        list a front aperture at the working distance has an rms of 0.2; the best position is
        much nearer the focus.
    """
    if distance_mm is None:
        if distance_range_mm is None:
            raise ValueError("give exactly one of distance_mm and distance_range_mm")
        search_range = distance_range_mm
    elif distance_range_mm is not None:
        raise ValueError("give exactly one of distance_mm and distance_range_mm")
    heights = np.asarray(heights_mm, dtype=float)
    wanted = np.asarray(shares, dtype=float)
    sin_theta_max = numerical_aperture / object_index
    tangent_max = sin_theta_max / np.sqrt(1.0 - sin_theta_max**2)

    def residual_rms(distance: float, widening: float, polar: int, azimuth: int) -> float:
        # Diameter = the cone's footprint diameter on the plane, widened by a factor 1 + widening.
        aperture = FrontAperture(2.0 * distance * tangent_max * (1.0 + widening), distance)
        model = np.array(
            [
                cone_share(aperture, h, sin_theta_max, polar_nodes=polar, azimuth_nodes=azimuth)
                for h in heights
            ]
        )
        return float(np.sqrt(np.mean((model - wanted) ** 2)))

    distances = (
        np.array([distance_mm])
        if distance_mm is not None
        else np.linspace(search_range[0], search_range[1], 12)
    )
    widenings = np.concatenate([[0.0], np.geomspace(0.005, 8.0, 36)])
    # The residual is flat where the aperture takes everything or nothing, so scan first, then
    # refine around the best scan point (coarse quadrature to scan, finer to refine).
    scan = [(residual_rms(d, w, 40, 90), d, w) for d in distances for w in widenings]
    _, best_distance, best_widening = min(scan)

    def clipped(parameters: np.ndarray) -> tuple[float, float]:
        distance = distance_mm
        if distance is None:
            distance = float(np.clip(parameters[0], *search_range))
        return distance, max(float(parameters[1]), 0.0)

    def refine(parameters: np.ndarray) -> float:
        return residual_rms(*clipped(parameters), 100, 240)

    fit = minimize(
        refine,
        x0=[best_distance, best_widening + 0.01],
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-7},
    )
    distance, widening = clipped(fit.x)
    aperture = FrontAperture(float(2.0 * distance * tangent_max * (1.0 + widening)), distance)
    residual = float(residual_rms(distance, widening, 100, 240))
    if residual > 0.1:
        warnings.warn(
            f"the front aperture follows the list poorly (rms {residual:.2f}); a table "
            "(FieldFalloff) is the faithful form",
            stacklevel=2,
        )
    return aperture, residual
