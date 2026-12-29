"""How much of the light the objective collects reaches the detector (#301).

A collection path (the optics behind a microscope objective that carry fluorescence to a
detector) is judged by one number: of the light the objective takes in from the object field,
the share that arrives on the detector, or on the image plane where there is none. Rob
(#301): "I am only interested in counting rays that were within the collection angle of the
objective ... The question is whether the optics downstream of the objective are able to
funnel the collected light onto the detector."

- **The object field** is a disc on the source plane whose radius is that of the design's
  farthest object point from the axis. It is sampled evenly by area (a sunflower,
  ``disc_points``), not at the drawn points, which may be uneven.
- **The light** of each point is that of an isotropic emitter (a fluorophore): equal power
  in equal solid angle. Each point's rays are spread evenly in solid angle (a Fibonacci
  pattern on a cap about the axis) over a cone wider than any ray the objective takes in
  (``acceptance_cap_deg``), so every point sends the same power, and counting rays counts
  power. A light guide's (``raycrafter.core.light_guide``, #330) is not isotropic: the cap is
  its cone, and each ray counts with the guide's weight in its direction
  (``light_guide.emission_weights``).
- **The objective** is the elements up to and including the back aperture where one is
  marked (``back_aperture``: the objective's own, e.g. an iris on it), and otherwise the
  first element. A ray is *collected* if it is still going (not stopped by a rim, an
  aperture, or a black box's clipping or input stop) after the objective's last surface.
- **Delivered**: a collected ray that reaches the image plane inside its clear opening
  (``image_surface.inside_image_aperture``) and lands on the detector's active area, if there
  is a detector, within its acceptance NA if it has one (``detector.accepted``: a fibre's
  face at the image) and past the housing of a named one (``detector_parts``). Every rim,
  aperture, fold mirror and black box on the way counts.
- **Glass and coatings** behind the objective take their share of every ray on its own way
  (``ray_losses``, #540): at each face by the ray's own angle of incidence, in the glass by the
  length of its own path. So the delivered light is the sum of what the rays still carry. Black
  boxes and polarising parts are as ``transmission`` works them out along the central ray of the
  field nearest the axis at that wavelength. How a maker's broadband coating does at an angle
  is not known, so the share comes with the least and the most it can plausibly be
  (``WavelengthCollection.transmission_range``). Where a loss is not known (a black box without
  measured data) the share is the geometric one and ``transmission_included`` is False.
- **What the share is of** (``is_of_all_light``): the light the objective lets through, as it is
  the optics behind it that are judged; so its own glass and coating losses are left out too
  (``uncounted_elements``). A light guide has no objective: its first lens is one of the lenses
  that carry its light, and one that misses half of it must not look good. There the share is
  of **all the light the guide sends**, the first lens's rim, glass and coatings count, and the
  light that misses it is lost at it. With a back aperture marked, a guide's light is judged as
  any other's.

The share is the light delivered over that light, both summed over the whole field
(a point that collects more light counts for more, as it gives more). It is worked out at each
wavelength of the fields; ``delivered`` is their mean (equal light at each). The sampling is
repeated with ``REPLICATES`` independent turns and shifts of both patterns (randomised
quasi-Monte Carlo), so the spread of their results gives the sampling uncertainty
(``standard_error``). ``collected_of_all`` (the
collected share of all the light the field emits, 4 pi) falls out on the way.

The rays are traced through the objective alone first (``objective_only``) and then on through
the rest of the design. The rays leaving the objective are kept (``_kept_result``), so a change
behind it, the usual edit of a collection path, traces only the rest.

The detector and the image plane are the whole design's (the evaluation plane plays no part).
It has no Qt code.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import detector as detector_module
from raycrafter.core import light_guide, scanners
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.beam_profile import is_gaussian
from raycrafter.core.detector_parts import clears_housing
from raycrafter.core.face_reflection import ASSUMED, VARIANTS
from raycrafter.core.field_launch import (
    local_z,
    transmitted,
)
from raycrafter.core.image_surface import inside_image_aperture
from raycrafter.core.materials import material_label
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.polarisation import NO_LIGHT, compute_polarisation, is_followed
from raycrafter.core.ray_losses import DesignLosses, RayLosses, design_losses
from raycrafter.core.state import ObjectPoint, OpticalState, state_to_dict
from raycrafter.core.transmission import (
    TransmissionResult,
    compute_transmission,
    objective_losses_note,
    objectives_not_known,
)
from raycrafter.lenscatalog.catalog import LensCatalog

OBJECT_POINTS = 64  # points on the object disc, per replicate
DIRECTIONS = 256  # rays from each point, per replicate
REPLICATES = 4  # independent turns of the patterns: their spread is the uncertainty
SEED = 301  # the turns are random, but the same every time
# The cone the objective accepts is found by probing (``acceptance_cap_deg``): rays every
# PROBE_STEP_DEG up to MAX_CAP_DEG, in PROBE_AZIMUTHS directions round the axis, from the axis
# and PROBE_RIM_POINTS points round the rim of the field. The cap sampled is CAP_MARGIN_DEG
# wider than the widest ray collected. Should the sampling find a ray collected within
# CAP_MARGIN_DEG / 2 of its edge, the cap is widened by CAP_WIDENING_DEG and sampled again.
PROBE_STEP_DEG = 1.0
PROBE_AZIMUTHS = 16
PROBE_RIM_POINTS = 6
CAP_MARGIN_DEG = 2.0
CAP_WIDENING_DEG = 5.0
MAX_CAP_DEG = 89.9  # rays square to the axis never reach a lens
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))  # radians
# Where a collected ray that is not delivered is lost, besides a surface of an element
OUTSIDE_IMAGE_OPENING = "outside the image surface's clear opening"
BESIDE_DETECTOR = "beside the detector"
DETECTOR_HOUSING = "the detector's housing"  # of a named one (``detector_parts``)
OUTSIDE_DETECTOR_NA = "outside the detector's acceptance (NA or angle)"
MISSED_IMAGE = "missed the image surface"
# Beside a black box's name: rays outside the beam its surrogate was fitted to, which it can say
# nothing about (``black_box_notes``), lost there but not known to be stopped by the lens
OUTSIDE_FIT = "outside the beam it was fitted to"
# The rays leaving the objective, and the probe's cone, are kept for this many objectives and
# wavelengths (``_kept_result``). A black box turned round costs about 70 us a ray, so this
# matters there.
KEPT_RESULTS = 8
RAY_NAMES = ("x", "y", "z", "L", "M", "N", "i", "w")
# The least and most the light delivered can be, by how the coatings do at an angle, are shown
# beside it where they are at least this far apart (a share)
RANGE_SHOWN = 0.01


@dataclass
class WavelengthCollection:
    """The light collected and delivered at one wavelength (shares from 0 to 1).

    "The light counted" is what the shares are of: the light the objective collects, or all that
    a light guide sends (``CollectionResult.is_of_all_light``).
    """

    wavelength_nm: float
    geometric: float  # of the light counted, the share that reaches the target (no losses)
    standard_error: float  # of ``geometric``, from the spread of the replicates
    # What the glass and coatings that count pass of the light delivered, each ray at its own
    # angles and along its own path; NaN: unknown
    transmission: float
    transmission_reason: str  # why it is unknown ("" if known)
    # Of all the light the field emits (4 pi; a light guide's cone), the share collected
    collected_of_all: float
    cap_deg: float  # the half-angle of the cone sampled about the axis
    rays: int  # traced, all replicates together
    collected_rays: int
    # Of the light counted, the share lost at each place (an element's name, or one of
    # OUTSIDE_IMAGE_OPENING, BESIDE_DETECTOR, DETECTOR_HOUSING, MISSED_IMAGE), largest first
    losses: dict[str, float] = field(default_factory=dict)
    # The light outside the beam a black box in the objective was fitted to, over the light
    # collected: counted as not collected, though the surrogate cannot say whether it would be
    outside_fit: float = 0.0

    # What each lens, black box and filled gap behind the objective passes; None: unknown
    glass_behind: TransmissionResult | None = None
    # ``transmission`` with the least and the most that coatings known only at normal
    # incidence can plausibly pass at an angle; both are it with no such coating
    transmission_range: tuple[float, float] = (math.nan, math.nan)
    has_unknown_coating: bool = False  # a maker's broadband coating is among the faces
    # Of what the central ray keeps with every face met head-on, what the rays keep by meeting
    # them at their own angles, and by their own paths in the glass (above 1 where these are
    # shorter); ``transmission`` is ``glass_behind.total`` times both. NaN: unknown
    angle_share: float = math.nan
    path_share: float = math.nan

    @property
    def delivered(self) -> float:
        """The share delivered, with the losses behind the objective where they are known."""
        if math.isnan(self.transmission):
            return self.geometric
        return self.geometric * self.transmission

    @property
    def delivered_range(self) -> tuple[float, float]:
        """The least and the most ``delivered`` can be, by how the coatings do at an angle."""
        if math.isnan(self.transmission):
            return self.geometric, self.geometric
        return self.geometric * self.transmission_range[0], self.geometric * (
            self.transmission_range[1]
        )


@dataclass
class CollectionResult:
    """Of the light the objective collects from the object field, or of all that a light guide
    sends (``is_of_all_light``), the share that reaches the detector (or the image plane); see the
    module's description.

    With nothing to give, ``wavelengths`` is empty and ``unavailable_reason`` says why.
    """

    object_radius_mm: float  # the field: a disc of this radius on the source plane
    objective: str  # the name of the objective's last element
    target: str  # "the detector" or "the image plane"
    wavelengths: list[WavelengthCollection] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""
    # True for a light guide with no back aperture marked: the shares are of all it sends
    is_of_all_light: bool = False
    # Per object point of the first wavelength's sampling (all replicates): where it is (mm)
    # and the share of its light that counts that is delivered (NaN if none does)
    point_x_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    point_y_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    point_delivered: np.ndarray = field(default_factory=lambda: np.empty(0))

    def _mean(self, values: list[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    @property
    def light_counted(self) -> str:
        """What the shares are of, in words that follow "of"."""
        if self.is_of_all_light:
            return "the light the guide sends"
        return f"the light {self.objective} collects"

    @property
    def transmission_included(self) -> bool:
        """True if the losses in glass and coatings are counted at every wavelength."""
        return bool(self.wavelengths) and all(
            not math.isnan(each.transmission) for each in self.wavelengths
        )

    @property
    def delivered(self) -> float:
        """The headline share, the mean over the wavelengths; NaN with nothing to give."""
        return self._mean([each.delivered for each in self.wavelengths])

    @property
    def delivered_range(self) -> tuple[float, float]:
        """The least and the most ``delivered`` can be, by how coatings known only at normal
        incidence do at an angle (mean over the wavelengths)."""
        return (
            self._mean([each.delivered_range[0] for each in self.wavelengths]),
            self._mean([each.delivered_range[1] for each in self.wavelengths]),
        )

    @property
    def range_matters(self) -> bool:
        """True if that range is wide enough to be shown beside the share (``RANGE_SHOWN``)."""
        low, high = self.delivered_range
        return bool(high - low >= RANGE_SHOWN)

    @property
    def geometric(self) -> float:
        """The share delivered with no glass or coating losses, mean over the wavelengths."""
        return self._mean([each.geometric for each in self.wavelengths])

    @property
    def standard_error(self) -> float:
        """The sampling uncertainty of ``delivered`` (one standard error)."""
        errors = [
            each.standard_error * (1.0 if math.isnan(each.transmission) else each.transmission)
            for each in self.wavelengths
        ]
        if not errors:
            return float("nan")
        return math.sqrt(sum(error**2 for error in errors)) / len(errors)

    @property
    def collected_of_all(self) -> float:
        """Of all the light the field emits (4 pi), the share the objective collects (mean
        over the wavelengths)."""
        return self._mean([each.collected_of_all for each in self.wavelengths])


@dataclass
class _ObjectiveRays:
    """One replicate's rays from the object, as they leave the objective's last surface (in the
    frame of the objective's own optical system, ``objective_only``)."""

    point_x_mm: np.ndarray  # the object points
    point_y_mm: np.ndarray
    rays: dict[str, np.ndarray]  # RAY_NAMES, every ray of every point, point by point
    collected: np.ndarray  # which rays the objective lets through
    angle_deg: np.ndarray  # each ray's angle to the axis as it left the object
    # Rays outside the beam a black box in the objective was fitted to (``_outside_fit``)
    outside_fit: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    # What the objective's own glass and faces took from each ray, where its losses count
    # (``uncounted_elements``); None where they do not
    losses: RayLosses | None = None


@dataclass
class _Traced:
    """The rays traced on to the target: which are delivered, and where each collected ray
    that is not is lost ("" for the others)."""

    delivered: np.ndarray
    lost_at: np.ndarray
    # Where the rays that reached the image plane (inside its opening) are there: x, y (mm),
    # L, M, N; and which rays those are. For the phantom report's focus comparison.
    at_image: np.ndarray | None = None  # shape (5, rays)
    reached_image: np.ndarray | None = None
    # The share of each ray that all the glass and faces left (``RayLosses.passed``), and the
    # faces alone (``RayLosses.faces_passed``); None if the losses were not given
    passed: np.ndarray | None = None
    faces_passed: np.ndarray | None = None
    # And the share each element behind the objective left (``RayLosses.by_element``)
    passed_by_element: dict[int, np.ndarray] = field(default_factory=dict)


def unavailable_reason(state: OpticalState) -> str:
    """Why the light delivered means nothing for this design ("" if it does)."""
    if not state.focusing_elements:
        return "No lens on the bench"
    if not state.fields or not state.has_finite_object:
        return "Needs an object (object points as the fields): a beam comes from no emitter"
    if state.source_z >= state.first_surface_z():
        return "The object is not in front of the first element"
    if scanners.has_scanners(state):
        return scanners.COLLECTION_REASON
    return ""


def objective_element_index(state: OpticalState) -> int:
    """The index of the objective's last element: the back aperture if one is marked, else
    the first element that has a surface."""
    marked = back_aperture_index(state)
    first = next(index for index, element in enumerate(state.elements) if element.surface_count)
    return first if marked is None else max(marked, first)


def is_of_all_light(state: OpticalState) -> bool:
    """True if the light delivered is a share of all the light sent, not of what an objective
    collects: with a light guide and no back aperture marked. A guide has no objective, and its
    first lens is one of the lenses that carry its light."""
    return state.light_guide is not None and back_aperture_index(state) is None


def uncounted_elements(state: OpticalState) -> range:
    """The elements whose glass and coating losses the light delivered leaves out: the
    objective's, as the light collected is what it lets through. None where the share is of all
    the light (``is_of_all_light``)."""
    return range(0) if is_of_all_light(state) else range(objective_element_index(state) + 1)


def objective_last_surface(state: OpticalState) -> int:
    """The number of the objective's last surface in the optical system (an open aperture
    marked as the back aperture has none: the surface in front of it)."""
    return max(state.surface_range(objective_element_index(state))[1], 1)


def objective_only(state: OpticalState) -> OpticalState:
    """The design cut off behind the objective, with the image plane just behind it. Its
    optical system has the objective's surfaces, numbered as in the whole design's."""
    last_index = objective_element_index(state)
    return replace(
        state,
        elements=state.elements[: last_index + 1],
        image_z=state.elements[last_index].back_z + 1.0,
        image_tangential_radius_mm=math.inf,
        image_sagittal_radius_mm=math.inf,
        image_conic=0.0,
        image_aspheric_coefficients=(),
        image_semi_aperture_mm=None,
        detector=None,
        fields_fill_stop=False,
        evaluation_plane_separate=False,
    )


def object_radius_mm(state: OpticalState) -> float:
    """The radius of the object field: the distance of the farthest object point from the
    axis."""
    return max(
        math.hypot(light.height_x_mm, light.height_y_mm)
        for light in state.fields
        if isinstance(light, ObjectPoint)
    )


def disc_points(
    radius_mm: float, count: int, turn_rad: float, shift: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """``count`` points spread evenly by area over a disc (a sunflower), turned by
    ``turn_rad``; one point at the centre for a disc of no size.

    Point ``k`` is at the radius that holds ``(k + shift) / count`` of the area (``shift`` from
    0 to 1; 0.5, the middle of its ring, as ``detector.pupil_points``). A random ``shift``, as
    well as a random turn, makes each sampling an independent one, so that the spread of
    several gives the sampling's uncertainty: a turn alone leaves every radius the same.
    """
    if radius_mm == 0.0:
        return np.zeros(1), np.zeros(1)
    index = np.arange(count)
    radius = np.sqrt((index + shift) / count)
    angle = index * GOLDEN_ANGLE + turn_rad
    return radius_mm * radius * np.cos(angle), radius_mm * radius * np.sin(angle)


def cap_directions(
    cap_deg: float, count: int, turns_rad: np.ndarray, shifts: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direction cosines, each (len(turns_rad), count), spread evenly in solid angle over a
    cap of half-angle ``cap_deg`` about +z: a Fibonacci pattern (even steps in cos(theta), the
    golden angle round the axis), turned round the axis by each of ``turns_rad``.

    Direction ``k`` of row ``j`` is at ``(k + shifts[j]) / count`` of the cap's solid angle
    (``shifts`` from 0 to 1; 0.5 each if left out): as for ``disc_points``, a random shift
    makes the rows independent samplings, which a turn alone does not."""
    turns_rad = np.asarray(turns_rad, dtype=float)
    shifts = np.full(turns_rad.shape, 0.5) if shifts is None else np.asarray(shifts, dtype=float)
    index = np.arange(count)
    lowest_cosine = math.cos(math.radians(cap_deg))
    cosine = 1.0 - (1.0 - lowest_cosine) * (index + shifts[:, None]) / count
    sine = np.sqrt(1.0 - cosine**2)
    azimuth = index * GOLDEN_ANGLE + turns_rad[:, None]
    return sine * np.cos(azimuth), sine * np.sin(azimuth), cosine


def _launched(
    state: OpticalState,
    optic: Optic,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    directions: tuple[np.ndarray, np.ndarray, np.ndarray],
    wavelength_um: float,
) -> RealRays:
    """Rays from the points (x, y) on the source plane, each point with its own row of
    ``directions``."""
    L, M, N = (np.asarray(each, dtype=float).ravel() for each in directions)
    per_point = L.size // x_mm.size
    return RealRays(
        x=np.repeat(x_mm, per_point),
        y=np.repeat(y_mm, per_point),
        z=np.full(L.size, local_z(state, optic, state.source_z)),
        L=L,
        M=M,
        N=N,
        intensity=np.ones(L.size),
        wavelength=np.full(L.size, wavelength_um),
    )


def _going(rays: RealRays) -> np.ndarray:
    """Which rays are still going: Optiland zeroes the intensity of a ray an aperture stops,
    and one that misses a surface becomes NaN. Total internal reflection leaves NaN direction
    cosines while the position is still finite, so the direction counts too (#314)."""
    with np.errstate(invalid="ignore"):
        return transmitted(rays)


def _outside_fit(surface: Any, count: int) -> np.ndarray:
    """Which of the ``count`` rays the surface has just traced fell outside the beam a black box
    on it was fitted to (``black_box.BlackBoxInteraction.outside_fit``); none for any other
    surface. The surrogate cannot say what the lens does with them."""
    marked = getattr(getattr(surface, "interaction_model", None), "outside_fit", None)
    if marked is None or len(marked) != count:
        return np.zeros(count, bool)
    return np.asarray(marked, dtype=bool)


def _through_objective(
    objective: OpticalState, optic: Optic, rays: RealRays, losses: RayLosses | None = None
) -> tuple[RealRays, np.ndarray, np.ndarray]:
    """Trace rays from the object through the objective's surfaces (``optic`` is
    ``objective``'s system); return them, which it lets through, and which fell outside the
    beam a black box in it was fitted to (``_outside_fit``). ``losses``, if given, takes off
    what the objective's glass and faces do."""
    surfaces = optic.surfaces.surfaces[: objective_last_surface(objective) + 1]
    outside_fit = np.zeros(np.size(rays.x), bool)
    losses = RayLosses(DesignLosses(), 0) if losses is None else losses
    going = _going(rays)
    for _number, surface in losses.trace_in_turn(surfaces, rays):
        outside_fit |= going & _outside_fit(surface, outside_fit.size)
        going = _going(rays)
    return rays, going, outside_fit


def acceptance_cap_deg(objective: OpticalState, optic: Optic, wavelength_um: float) -> float:
    """The half-angle (degrees) of a cone about the axis that holds every ray the objective
    collects from the field, with a margin; 0 if it collects none of the probe's rays.

    ``objective`` is the design cut off behind it (``objective_only``) and ``optic`` its
    optical system."""
    radius_mm = object_radius_mm(objective)
    rim = np.arange(PROBE_RIM_POINTS) * 2.0 * math.pi / PROBE_RIM_POINTS
    x_mm = np.concatenate([[0.0], radius_mm * np.cos(rim)]) if radius_mm else np.zeros(1)
    y_mm = np.concatenate([[0.0], radius_mm * np.sin(rim)]) if radius_mm else np.zeros(1)
    theta = np.radians(np.arange(0.0, MAX_CAP_DEG, PROBE_STEP_DEG))
    azimuth = np.arange(PROBE_AZIMUTHS) * 2.0 * math.pi / PROBE_AZIMUTHS
    theta_grid, azimuth_grid = (each.ravel() for each in np.meshgrid(theta, azimuth))
    one_point = (
        np.sin(theta_grid) * np.cos(azimuth_grid),
        np.sin(theta_grid) * np.sin(azimuth_grid),
        np.cos(theta_grid),
    )
    directions = tuple(np.tile(each, x_mm.size) for each in one_point)
    launched = _launched(objective, optic, x_mm, y_mm, directions, wavelength_um)
    _rays, collected, _outside = _through_objective(objective, optic, launched)
    if not collected.any():
        return 0.0
    widest = float(np.degrees(np.tile(theta_grid, x_mm.size)[collected].max()))
    return min(widest + CAP_MARGIN_DEG, MAX_CAP_DEG)


def _sampled_objective(
    objective: OpticalState,
    wavelength_um: float,
    cap_deg: float,
    replicates: int,
    of_rays: DesignLosses | None = None,
) -> list[_ObjectiveRays]:
    """Every replicate's rays leaving the objective, each sampling turned and shifted at random
    (from SEED), for a cap of ``cap_deg``. With ``of_rays`` (the objective's losses, where they
    count), what it takes from each ray is kept too."""
    optic = build_optic(objective)
    generator = np.random.default_rng(SEED)
    radius_mm = object_radius_mm(objective)
    sampled = []
    for _replicate in range(replicates):
        # Turned and shifted at random (``disc_points``, ``cap_directions``): independent
        # samplings, whose spread is the uncertainty
        x_mm, y_mm = disc_points(
            radius_mm,
            OBJECT_POINTS,
            generator.uniform(0.0, 2.0 * math.pi),
            generator.uniform(0.0, 1.0),
        )
        directions = cap_directions(
            cap_deg,
            DIRECTIONS,
            generator.uniform(0.0, 2.0 * math.pi, x_mm.size),
            generator.uniform(0.0, 1.0, x_mm.size),
        )
        launched = _launched(objective, optic, x_mm, y_mm, directions, wavelength_um)
        losses = None if of_rays is None else RayLosses(of_rays, np.size(launched.x))
        rays, collected, outside_fit = _through_objective(objective, optic, launched, losses)
        # In the frame of the whole design, whose first surfaces are the objective's
        rays.z = rays.z - local_z(objective, optic, 0.0)
        sampled.append(
            _ObjectiveRays(
                x_mm,
                y_mm,
                {name: np.array(getattr(rays, name), dtype=float) for name in RAY_NAMES},
                collected,
                np.degrees(np.arccos(np.ravel(directions[2]))),
                outside_fit,
                losses,
            )
        )
    return sampled


# The kept probes and rays, by what they depend on, the latest used last
_kept: dict[tuple, Any] = {}
_kept_lock = threading.Lock()  # an agent's tool may run beside the window


def _kept_result(key: tuple, work: Callable[[], Any]) -> Any:
    """``work()``, kept by ``key`` for the KEPT_RESULTS keys used last."""
    with _kept_lock:
        if key in _kept:
            _kept[key] = _kept.pop(key)  # now the latest used
            return _kept[key]
    result = work()
    with _kept_lock:
        _kept[key] = result
        while len(_kept) > KEPT_RESULTS:
            del _kept[next(iter(_kept))]
    return result


def _objective_key(state: OpticalState) -> str:
    """What the light leaving the objective depends on: the design cut off behind it."""
    return repr(state_to_dict(objective_only(state)))


def _objective_rays(
    state: OpticalState,
    wavelength_um: float,
    cap_deg: float,
    replicates: int,
    catalog: LensCatalog | None = None,
) -> list[_ObjectiveRays]:
    """``_sampled_objective`` for the design's objective, kept (``_kept_result``); with what
    it takes from each where its losses count (``uncounted_elements``)."""
    objective = objective_only(state)
    of_rays = None
    if is_of_all_light(state):
        of_rays = design_losses(objective, 1000.0 * wavelength_um, catalog)
    key = (
        _objective_key(state),
        wavelength_um,
        cap_deg,
        replicates,
        OBJECT_POINTS,
        DIRECTIONS,
        of_rays,
    )
    return _kept_result(
        key, lambda: _sampled_objective(objective, wavelength_um, cap_deg, replicates, of_rays)
    )


def surface_owners(state: OpticalState) -> dict[int, str]:
    """The name of the element each surface of the optical system belongs to, by number."""
    owners = {}
    for index, element in enumerate(state.elements):
        first, last = state.surface_range(index)
        owners.update({number: element.name for number in range(first, last + 1)})
    return owners


def _behind_objective(
    state: OpticalState,
    optic: Optic,
    leaving: _ObjectiveRays,
    of_rays: DesignLosses | None = None,
    first: int | None = None,
) -> _Traced:
    """Trace the rays leaving the objective on to the target (``optic`` is ``state``'s
    system); say which are delivered and where the others the objective let through are
    lost. With ``of_rays`` (the design's losses that count, ``ray_losses``), also the share of
    each ray that they left, the objective's (``_ObjectiveRays.losses``) among them.
    ``first``: the number of the first surface they meet, if it is not the one behind the objective."""
    shift_mm = local_z(state, optic, 0.0)
    values = dict(leaving.rays, z=leaving.rays["z"] + shift_mm)
    rays = RealRays(
        x=values["x"],
        y=values["y"],
        z=values["z"],
        L=values["L"],
        M=values["M"],
        N=values["N"],
        intensity=values["i"],
        wavelength=values["w"],
    )
    owners = surface_owners(state)
    surfaces = optic.surfaces.surfaces
    lost_at = np.full(leaving.collected.shape, "", dtype=object)
    going = leaving.collected.copy()
    losses = RayLosses(DesignLosses() if of_rays is None else of_rays, lost_at.size)
    behind = objective_last_surface(state) + 1 if first is None else first
    for number, _surface in losses.trace_in_turn(surfaces, rays, first=behind):
        still = going & _going(rays)
        is_image = number == len(surfaces) - 1
        lost = going & ~still
        lost_at[lost] = MISSED_IMAGE if is_image else owners.get(number, "")
        # Not the lens's doing: the surrogate has no rays there (``black_box_notes``)
        unknown = lost & _outside_fit(surfaces[number], lost.size)
        lost_at[unknown] = f"{owners.get(number, '')} ({OUTSIDE_FIT})"
        going = still
    x, y = np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)
    reached = going & transmitted(rays)
    # What the housing of a named detector stops never reaches the image plane
    past_housing = clears_housing(state, x, y, np.array([rays.L, rays.M, rays.N], dtype=float))
    lost_at[reached & ~past_housing] = DETECTOR_HOUSING
    reached &= past_housing
    inside_opening = inside_image_aperture(state, x, y)
    on_detector = np.ones(x.shape, dtype=bool)
    within_na = np.ones(x.shape, dtype=bool)
    if state.detector is not None:
        on_detector = detector_module.contains(state.detector, x, y)
        wavelength_nm = 1000.0 * float(values["w"][0]) if values["w"].size else 0.0
        within_na = detector_module.within_acceptance(
            state.detector, np.asarray(rays.N, dtype=float), image_index(state, wavelength_nm)
        )
    lost_at[reached & ~inside_opening] = OUTSIDE_IMAGE_OPENING
    at_detector = reached & inside_opening
    lost_at[at_detector & ~on_detector] = BESIDE_DETECTOR
    lost_at[at_detector & on_detector & ~within_na] = OUTSIDE_DETECTOR_NA
    at_image = np.array(
        [np.asarray(getattr(rays, name), dtype=float) for name in ("x", "y", "L", "M", "N")]
    )
    traced = _Traced(at_detector & on_detector & within_na, lost_at, at_image, at_detector)
    if of_rays is not None:
        traced.passed, traced.faces_passed = losses.passed, losses.faces_passed
        traced.passed_by_element = losses.by_element
        if leaving.losses is not None:
            traced.passed = traced.passed * leaving.losses.passed
            traced.faces_passed = traced.faces_passed * leaving.losses.faces_passed
    return traced


def _downstream_transmission(
    state: OpticalState, wavelength_nm: float, uncounted: range, catalog: LensCatalog | None
) -> tuple[TransmissionResult | None, str]:
    """What the glass and coatings behind the objective (all but the elements ``uncounted``)
    pass at a wavelength, along the central ray of the field nearest the axis at it; (None,
    why) if it is not known."""
    nearest = min(
        (math.hypot(light.height_x_mm, light.height_y_mm), number)
        for number, light in enumerate(state.fields)
        if isinstance(light, ObjectPoint) and light.wavelength_nm == wavelength_nm
    )
    # A black box in the objective (a Cousa turned round, say) need not have a measured
    # transmission: its losses do not count
    result = compute_transmission(state, nearest[1], catalog, leave_out=uncounted)
    return (None, result.unavailable_reason) if result.unavailable_reason else (result, "")


def _sampled_cap(
    state: OpticalState, wavelength_um: float, replicates: int, catalog: LensCatalog | None
) -> tuple[float, list[_ObjectiveRays]]:
    """The cap sampled and the rays leaving the objective: the cap from the probe, widened
    while the sampling finds light at its edge (the probe missed some); a light guide's own
    cone, which holds all its light."""
    if state.light_guide is not None:
        cap_deg = light_guide.cone_half_angle_deg(state, wavelength_um * 1000.0)
        return cap_deg, _objective_rays(state, wavelength_um, cap_deg, replicates, catalog)
    objective = objective_only(state)
    cap_deg = _kept_result(
        ("probe", _objective_key(state), wavelength_um),
        lambda: acceptance_cap_deg(objective, build_optic(objective), wavelength_um),
    )
    if cap_deg == 0.0:
        return 0.0, []
    sampled = _objective_rays(state, wavelength_um, cap_deg, replicates, catalog)
    while cap_deg < MAX_CAP_DEG and any(
        each.collected.any()
        and each.angle_deg[each.collected].max() > cap_deg - 0.5 * CAP_MARGIN_DEG
        for each in sampled
    ):
        cap_deg = min(cap_deg + CAP_WIDENING_DEG, MAX_CAP_DEG)
        sampled = _objective_rays(state, wavelength_um, cap_deg, replicates, catalog)
    return cap_deg, sampled


def _wavelength_collection(
    state: OpticalState,
    optic: Optic,
    wavelength_nm: float,
    catalog: LensCatalog | None,
    replicates: int,
) -> tuple[WavelengthCollection, list[_ObjectiveRays], list[_Traced]] | None:
    """The light collected and delivered at one wavelength, with the rays it was found from;
    None if the objective collects none."""
    cap_deg, sampled = _sampled_cap(state, wavelength_nm / 1000.0, replicates, catalog)
    weights = [_ray_weights(state, each, wavelength_nm) for each in sampled]
    collected = sum(float(w[each.collected].sum()) for each, w in zip(sampled, weights))
    if not collected:
        return None
    # The light that the shares are of, in each sampling and in all
    counts = [_counted(state, each) for each in sampled]
    light = [float(w[each].sum()) for each, w in zip(counts, weights)]
    all_light = sum(light)
    uncounted = uncounted_elements(state)
    glass_behind, reason = _downstream_transmission(state, wavelength_nm, uncounted, catalog)
    # What each ray loses on its own way, where the losses are known at all
    of_rays = None
    if glass_behind is not None:
        of_rays = design_losses(state, wavelength_nm, catalog, leave_out=uncounted)
    traced = [_behind_objective(state, optic, each, of_rays) for each in sampled]
    delivered = sum(float(w[each.delivered].sum()) for each, w in zip(traced, weights))
    rays = sum(each.collected.size for each in sampled)
    shares = [
        w[each.delivered].sum() / of for each, w, of in zip(traced, weights, light) if of > 0.0
    ]
    spread = float(np.std(shares, ddof=1)) if len(shares) > 1 else math.nan
    if is_of_all_light(state):  # what the first lens does not let through is lost there
        for leaving, each in zip(sampled, traced):
            each.lost_at[~leaving.collected] = _lost_in_first_lens(state, leaving)
    lost = np.concatenate([each.lost_at for each in traced]).astype(str)
    all_weights = np.concatenate(weights)
    places = sorted(set(lost.tolist()) - {""})
    weighed = [(float(all_weights[lost == place].sum()), place) for place in places]
    losses = {
        place: weight / all_light for weight, place in sorted(weighed, reverse=True) if weight
    }
    if state.light_guide is None:  # an isotropic emitter: the cap's share of 4 pi
        cap_share = 0.5 * (1.0 - math.cos(math.radians(cap_deg)))
        collected_of_all = cap_share * collected / rays
    else:  # the guide's cone holds all its light
        collected_of_all = collected / float(all_weights.sum())
    passes = _glass_and_coatings(glass_behind, traced, weights)
    collection = WavelengthCollection(
        wavelength_nm=wavelength_nm,
        geometric=delivered / all_light,
        standard_error=spread / math.sqrt(len(shares)),
        transmission=passes.assumed,
        transmission_range=passes.limits,
        angle_share=passes.angle_share,
        path_share=passes.path_share,
        has_unknown_coating=of_rays is not None and of_rays.has_unknown_coating,
        transmission_reason=reason,
        collected_of_all=collected_of_all,
        cap_deg=cap_deg,
        rays=rays,
        collected_rays=sum(int(each.collected.sum()) for each in sampled),
        losses=losses,
        outside_fit=sum(float(w[each.outside_fit].sum()) for each, w in zip(sampled, weights))
        / collected,
        glass_behind=glass_behind,
    )
    return collection, sampled, traced


def _counted(state: OpticalState, leaving: _ObjectiveRays) -> np.ndarray:
    """Which rays make up the light that the shares are of: those the objective lets through,
    or every one (``is_of_all_light``)."""
    return np.ones_like(leaving.collected) if is_of_all_light(state) else leaving.collected


def _lost_in_first_lens(state: OpticalState, leaving: _ObjectiveRays) -> np.ndarray:
    """Where each ray that the first element does not let through is lost, for a share of all
    the light: at that element, or outside the beam it was fitted to if it is a black box."""
    name = state.elements[objective_element_index(state)].name
    outside = leaving.outside_fit[~leaving.collected]
    return np.where(outside, f"{name} ({OUTSIDE_FIT})", name)


@dataclass(frozen=True)
class _GlassPasses:
    """What the glass and coatings leave of the light delivered; NaN if it is not known. The
    values are those of ``WavelengthCollection``."""

    assumed: float = math.nan
    limits: tuple[float, float] = (math.nan, math.nan)
    angle_share: float = math.nan
    path_share: float = math.nan


def _glass_and_coatings(
    glass_behind: TransmissionResult | None, traced: list[_Traced], weights: list[np.ndarray]
) -> _GlassPasses:
    """What the glass and coatings pass of the light delivered: the mean over the delivered
    rays of what each keeps on its own way, times what the central ray's black boxes and
    polarising parts pass."""
    if glass_behind is None:
        return _GlassPasses()
    light = sum(float(w[each.delivered].sum()) for each, w in zip(traced, weights))
    if not light:  # nothing delivered: there is no ray to take the angles of
        total = glass_behind.total
        return _GlassPasses(total, (total, total), 1.0, 1.0)
    faces_pass, rays_keep = 0.0, np.zeros(VARIANTS)
    for each, w in zip(traced, weights):
        assert each.passed is not None and each.faces_passed is not None  # as the losses are known
        going = each.delivered
        rays_keep = rays_keep + (w * each.passed)[:, going].sum(axis=1) / light
        faces_pass += float((w * each.faces_passed)[going].sum()) / light
    rest = glass_behind.boxes_and_polarisation
    passes = rest * rays_keep
    head_on = float(np.prod([lens.surfaces for lens in glass_behind.lenses]))
    straight = glass_behind.absorption
    return _GlassPasses(
        assumed=float(passes[ASSUMED]),
        limits=(float(passes.min()), float(passes.max())),
        angle_share=faces_pass / head_on if head_on else math.nan,
        path_share=float(rays_keep[ASSUMED]) / faces_pass / straight if straight else math.nan,
    )


def _ray_weights(state: OpticalState, leaving: _ObjectiveRays, wavelength_nm: float) -> np.ndarray:
    """How much light each sampled ray carries: all 1 for isotropic points (the rays are even
    in solid angle), a light guide's weight in its direction otherwise."""
    if state.light_guide is None:
        return np.ones(leaving.angle_deg.size)
    return light_guide.emission_weights(state, leaving.angle_deg, wavelength_nm)


def compute_collection(
    state: OpticalState, catalog: LensCatalog | None = None, replicates: int = REPLICATES
) -> CollectionResult:
    """Of the light the objective collects from the object field, or of all that a light guide
    sends, the share that reaches the detector (or the image plane), at each wavelength of the
    fields (see the module's description).

    Parameters
    ----------
    state : OpticalState
        The design, with object points as its fields.
    catalog : LensCatalog, optional
        Where the lenses' coatings are looked up; the packaged catalogue if left out.
    replicates : int
        How many independent samplings to trace (each OBJECT_POINTS x DIRECTIONS
        rays); with one there is no uncertainty (``standard_error`` NaN).
    """
    reason = unavailable_reason(state)
    target = "the detector" if state.detector is not None else "the image plane"
    if reason:
        return CollectionResult(0.0, "", target, unavailable_reason=reason)
    objective = state.elements[objective_element_index(state)].name
    result = CollectionResult(
        object_radius_mm(state), objective, target, is_of_all_light=is_of_all_light(state)
    )
    optic = build_optic(state)
    wavelengths_nm = sorted(
        {light.wavelength_nm for light in state.fields if isinstance(light, ObjectPoint)}
    )
    for wavelength_nm in wavelengths_nm:
        found = _wavelength_collection(state, optic, wavelength_nm, catalog, replicates)
        if found is None:
            return CollectionResult(
                result.object_radius_mm,
                objective,
                target,
                unavailable_reason=(
                    f"No light from the object gets through {objective} at {wavelength_nm:g} nm"
                ),
            )
        collection, sampled, traced = found
        result.wavelengths.append(collection)
        if not result.point_x_mm.size:  # the first wavelength's
            result.point_x_mm = np.concatenate([each.point_x_mm for each in sampled])
            result.point_y_mm = np.concatenate([each.point_y_mm for each in sampled])
            weights = [_ray_weights(state, each, wavelength_nm) for each in sampled]
            per_point_light = np.concatenate(
                [
                    (_counted(state, each) * w).reshape(each.point_x_mm.size, -1).sum(1)
                    for each, w in zip(sampled, weights)
                ]
            )
            per_point_delivered = np.concatenate(
                [
                    (each.delivered * w).reshape(leaving.point_x_mm.size, -1).sum(1)
                    for leaving, each, w in zip(sampled, traced, weights)
                ]
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                result.point_delivered = np.where(
                    per_point_light > 0, per_point_delivered / per_point_light, np.nan
                )
    result.notes = _notes(result, state)
    return result


def with_polarisation(result: CollectionResult, state: OpticalState) -> CollectionResult | None:
    """The same light with the polarisation of ``state``, for a design in which nothing else has
    changed since ``result`` (#592); no ray is traced. None if it cannot be told from ``result``."""
    uncounted = uncounted_elements(state)
    changed = []
    for each in result.wavelengths:
        glass = each.glass_behind
        if glass is None:  # the glass is unknown, and polarisation is then not counted
            changed.append(each)
            continue
        now = compute_polarisation(state, each.wavelength_nm, uncounted)
        if glass.polarisation is None or glass.polarisation.share < NO_LIGHT:
            return None
        ratio = now.share / glass.polarisation.share
        low, high = each.transmission_range
        changed.append(
            replace(
                each,
                transmission=each.transmission * ratio,
                transmission_range=(low * ratio, high * ratio),
                glass_behind=replace(glass, total=glass.total * ratio, polarisation=now),
            )
        )
    return replace(result, wavelengths=changed)


def range_text(result: CollectionResult) -> str:
    """The least and most the light delivered can be, e.g. "79.9 to 82.1%"."""
    low, high = result.delivered_range
    return f"{100.0 * low:.1f} to {100.0 * high:.1f}%"


def _coating_note(result: CollectionResult) -> str:
    """What is assumed of the makers' coatings at an angle, and how much it matters."""
    return (
        "How much a maker's broadband coating reflects at an angle is assumed, not known: makers "
        "publish it at normal incidence, as an average over its band. It is taken to rise as a "
        "typical three-layer coating's does, scaled to the few curves Thorlabs publishes, which "
        "end at 45 degrees. With half to twice that rise, the light delivered is "
        f"{range_text(result)}"
    )


def _absorption_notes(result: CollectionResult) -> list[str]:
    """Which glass has no absorption data at a wavelength, or none near it: it is taken to
    absorb nothing, so the light delivered may be too high."""
    told: dict[str, dict[float, None]] = {}  # the glasses, each with the wavelengths it is so at
    for each in result.wavelengths:
        if each.glass_behind is not None:
            for piece in each.glass_behind.pieces + each.glass_behind.media:
                if not piece.has_data:
                    told.setdefault(material_label(piece.glass), {})[each.wavelength_nm] = None
    return [
        f"No absorption data for {name} at {', '.join(f'{value:g}' for value in at_nm)} nm: it is "
        "taken to absorb nothing, so the share may be too high (most below about 400 nm)"
        for name, at_nm in told.items()
    ]


def _notes(result: CollectionResult, state: OpticalState) -> list[str]:
    """What the share assumes, for this design."""
    emitting = "each point emitting equally in all directions"
    guide = state.light_guide
    if guide is not None:
        profile = "Gaussian" if is_gaussian(state) else "even"
        emitting = (
            f"a light guide's core, each point emitting into NA {guide.numerical_aperture:g} "
            f"({profile} across the cone)"
        )
    if result.is_of_all_light:
        share_of = (
            f"The share is of all the light the guide sends: what misses {result.objective}, the "
            "first element, is lost, and its glass and coatings count as the others'. (Mark a "
            "back aperture for the share of the light that gets through it)"
        )
    else:
        share_of = (
            f"Objective: up to {result.objective} (the back aperture where one is marked, else "
            "the first element); the share is of the light it lets through, and its own losses "
            "are not counted"
        )
    notes = [
        f"Object: a disc of radius {result.object_radius_mm:g} mm (the farthest field point), "
        f"sampled evenly by area, {emitting}",
        share_of,
    ]
    if unknown := objectives_not_known(state):
        notes.append(objective_losses_note(unknown))
    reasons = [each.transmission_reason for each in result.wavelengths if each.transmission_reason]
    if reasons:
        notes.append(
            "Glass and coating losses not included (unknown): " + "; ".join(dict.fromkeys(reasons))
        )
    else:
        notes.append(
            "Reflection at each glass face: for every ray at its own angle of incidence, "
            "unpolarised. Absorption in the glass: along every ray's own path"
        )
        if any(each.has_unknown_coating for each in result.wavelengths):
            notes.append(_coating_note(result))
        notes += _absorption_notes(result)
        if is_followed(state):
            notes.append(
                "The share of the light that polarisers and beam splitter cubes behind the objective "
                "leave, by its polarisation along the central ray, is counted too"
            )
    if len(result.wavelengths) > 1:
        notes.append("The mean over the fields' wavelengths, with equal light at each")
    outside = max((each.outside_fit for each in result.wavelengths), default=0.0)
    if outside > 0.0 and not result.is_of_all_light:  # there it is among the losses
        notes.append(
            "Some of the object's light falls outside the beam a black box in the objective was "
            f"fitted to ({100.0 * outside:.1f}% as much as is collected): it is counted as not "
            "collected, as the fit cannot say what the lens does with it"
        )
    if state.tissue_phantom is None:
        scattering = "No scattering (set a tissue phantom to include it)"
    else:
        scattering = (
            "No scattering, and light from the top of the tissue, not from the emitter in it (the "
            "tissue phantom's own analyses have both)"
        )
    notes.append(f"{scattering}, and no light reflected back into the path")
    return notes
