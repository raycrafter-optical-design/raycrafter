"""How good a scanned design is: the one judge of it (#627).

A scan lens, a relay or a whole scan path is good if the Strehl ratio is high at the WORST place of its
scan, and that is worth nothing if light is lost, if the beam wanders on a later mirror or on the
objective, or if a scanner has no room. ``judge_scan`` says all of that of any bench with scanners, over
every angle and the corners. A search asks it whether a change is an improvement (#650), so whatever is not
known counts as bad, never as good.

- The **Strehl ratio** and the **bow** are those of the map over the scan (``scan_map``): each place in
  its own focus or all on one plane, as the bench is judged (``own_focus``), at the evaluation plane while that is
  separate. Where the map has only a bound, the ratio counts as 0: a bound can rise as the light gets worse.
  ``worst_rms_waves`` still tells two such benches apart.
- The **light** is the least share of the BEAM that gets through, at any place: what the first scanner's face
  cuts off is lost too.
- The **beam walk** is how far the middle of the beam goes, over the scan, from where it is with every
  scanner at rest: on each later scan mirror and on the back aperture of the objective. As a share, it is of the
  beam's width there in the same direction, so that a tilted face does not count twice. The width is
  four standard deviations of the light: the diameter of an even beam, and the 1/e^2 width of a Gaussian one.
- The **room** of a scanner is the free distance along the axis from its middle to the nearest other part,
  but for the other mirror of a close-coupled pair.

Two things are left to whoever asks: the image plane is not moved, so focus first (far from any focus the
ratios drop to nothing at once); and cutting light off RAISES the Strehl ratio, so ``light_through`` must be a
limit, not a wish. One beam and wavelength is judged, the selected one.

``why_light_is_lost`` is the refusal that the searches share. What a search measures of a lens by itself stays
with it (``scan_lens_measures``, ``relay_measures``). It has no Qt code.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.evaluation_plane import evaluated_state
from raycrafter.core.field_sweep import PlaneFootprint, trace_to_surface
from raycrafter.core.focal_bow import FocalSheet, objective_lenses
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.scan_map import GRID_SIZES, map_scanners
from raycrafter.core.searched_design import DesignMeasures
from raycrafter.core.state import (
    AnyField,
    OpticalState,
    PlacedAperture,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.stop import stop_index
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts
from raycrafter.core.wavefront_results import judge_waves

ALL_LIGHT = 0.999  # of the rays: less is a loss
LEAST_AIR_SHARE = (
    0.9  # of the clearance asked for: RayCrafter's check has other rays than the search
)
NO_SCAN_REASON = "No mirror on the bench scans"
FILLS_STOP_REASON = (
    "The light is aimed at the stop, so that it stands still there whatever the lenses do: type the beam's "
    "width instead"
)
OTHER_SCANNER_PLACES = 3  # of a third scanner: both ends and the middle
WIDTH_IN_DEVIATIONS = 4.0
FEWEST_RAYS = 8  # that reach a surface, to say how wide the beam is there


@dataclass(frozen=True)
class BeamWalk:
    """How still a scanned beam stands on one part behind the first scanner.

    Attributes
    ----------
    element_index : int
    name : str
    walk_mm : float
        The furthest its middle goes from where it is with the scanners at rest; NaN if it does not arrive
        from everywhere.
    share : float
        The largest walk as a share of the beam's width in that direction; NaN if either is not known.
    """

    element_index: int
    name: str
    walk_mm: float
    share: float


@dataclass(frozen=True)
class ScannerRoom:
    """The free distance (mm) from the middle of a scan mirror to the nearest other part on the axis, either
    way; infinite with none."""

    element_index: int
    name: str
    free_mm: float


@dataclass(frozen=True)
class ScanQuality:
    """What ``judge_scan`` says of a bench.

    Attributes
    ----------
    worst_strehl : float
        At the worst place of the scan; 0 where it is too low to work out or no light arrives.
    worst_rms_waves : float
        The RMS wavefront error at the place where that is worst; infinite where no light arrives.
    light_through : float
        The least share of the beam that gets through, at any place.
    walks : tuple of BeamWalk
        On each later scan mirror, then on the objective, if there is one.
    rooms : tuple of ScannerRoom
        Of each scanner.
    length_mm : float
        From the first part to the image plane.
    sheet : FocalSheet or None
        What the best foci lie on.
    strehl, through : numpy.ndarray
        At each place, as they were asked for.
    """

    worst_strehl: float
    worst_rms_waves: float
    light_through: float
    walks: tuple[BeamWalk, ...]
    rooms: tuple[ScannerRoom, ...]
    length_mm: float
    sheet: FocalSheet | None
    strehl: np.ndarray
    through: np.ndarray

    @property
    def worst_walk(self) -> BeamWalk | None:
        """The largest as a share of the beam; one that is not known is the worst."""

        def badness(walk: BeamWalk) -> float:
            return math.inf if math.isnan(walk.share) else walk.share

        return max(self.walks, key=badness) if self.walks else None

    @property
    def least_room_mm(self) -> float:
        """The least room that any scanner has."""
        return min((each.free_mm for each in self.rooms), default=math.inf)


def places_of_scan(state: OpticalState, points: int = GRID_SIZES[0]) -> list[AnyField]:
    """The selected beam over its whole scan, every scanner that turns at every angle of the others:
    ``points`` each way for the two that a map is over (else the first), ``OTHER_SCANNER_PLACES`` for any more.
    The middle of the list has all of them at rest.

    Raises
    ------
    ValueError
        If no mirror scans the beam, or ``points`` is not an odd number from 3.
    """
    if points < 3 or points % 2 == 0:
        raise ValueError(f"The places each way must be an odd number from 3, not {points}")
    light = state.selected_field
    largest = [
        0.0 if mirror.scan is None else mirror.scan.max_angle_deg
        for mirror in scanners.scanning_mirrors(state)
    ]
    turning = [number for number, angle in enumerate(largest) if angle > 0.0]
    if not turning or not scanners.is_scanned(state, light):
        raise ValueError(NO_SCAN_REASON)
    mapped = map_scanners(state) or turning[:1]
    shares = [
        np.linspace(-1.0, 1.0, points if number in mapped else OTHER_SCANNER_PLACES)
        for number in turning
    ]
    at_rest = light
    for number in range(len(largest)):
        at_rest = scanners.with_scan_angle(at_rest, number, 0.0)
    places = []
    for each in itertools.product(*shares):
        place = at_rest
        for number, share in zip(turning, each, strict=True):
            place = scanners.with_scan_angle(place, number, float(share) * largest[number])
        places.append(place)
    return places


def judge_scan(state: OpticalState, points: int = GRID_SIZES[0]) -> ScanQuality:
    """How good the selected beam is over the whole of its scan (the module docstring).

    Parameters
    ----------
    state : OpticalState
        The bench; it is not changed. The image plane stays where it is.
    points : int
        Places each way, odd.

    Raises
    ------
    ValueError
        If nothing scans, no light reaches the image from the middle of the scan, or the light is aimed at
        the stop (``fields_fill_stop``), where its walk would be 0 whatever the lenses do.
    """
    if state.fields_fill_stop and stop_index(state) is not None:
        raise ValueError(FILLS_STOP_REASON)
    lights = places_of_scan(state, points)
    judged = evaluated_state(state)
    waves = trace_wavefronts(judged, lights, SWEEP_PUPIL_SAMPLES)
    middle = len(lights) // 2
    quality = judge_waves(judged, lights, waves, [middle])
    if quality.unavailable_reason:
        raise ValueError(quality.unavailable_reason)
    strehl = np.nan_to_num(quality.strehl)
    rms = np.where(np.isfinite(quality.rms_waves), quality.rms_waves, math.inf)
    through = _light_through(state, lights, waves)
    first_z = min(element.z for element in state.elements)
    return ScanQuality(
        worst_strehl=float(strehl.min()),
        worst_rms_waves=float(rms.max()),
        light_through=float(through.min()),
        walks=tuple(beam_walks(state, lights, middle)),
        rooms=tuple(scanner_rooms(state)),
        length_mm=float(state.image_z - first_z),
        sheet=quality.sheet(judged),
        strehl=strehl,
        through=through,
    )


def _light_through(
    state: OpticalState, lights: Sequence[AnyField], waves: Sequence[PupilWave]
) -> np.ndarray:
    """The share of each place's beam that gets through: of its rays, and of the beam that they carry."""
    shares = []
    for light, wave in zip(lights, waves, strict=True):
        launched = scanners.launched_power_share(state, light)
        passed = 0.0 if wave.unavailable_reason else float(np.nan_to_num(wave.fraction_through))
        shares.append(passed * (1.0 if launched is None else launched))
    return np.array(shares)


def beam_walks(state: OpticalState, lights: Sequence[AnyField], middle: int) -> list[BeamWalk]:
    """How far the beam goes on each later scan mirror and on the objective, from where ``lights[middle]``
    meets it."""
    mirrors = _scan_mirrors(state)
    # Scanners of a pair turn the beam one after the other, so what the first does on the second counts
    looked_at = mirrors[1:]
    objective = objective_index(state)
    if objective is not None and mirrors and objective > mirrors[0]:
        looked_at.append(objective)
    return [
        _walk_on(
            index, state.elements[index].name, trace_to_surface(state, index, [*lights])[0], middle
        )
        for index in looked_at
    ]


def objective_index(state: OpticalState) -> int | None:
    """The first element of the objective behind the last scanner (``focal_bow.objective_lenses``, which takes
    no scan lens or relay lens for one), else an open aperture there that is marked as its back aperture. None
    without one."""
    lenses = objective_lenses(state)
    if lenses:
        return next(i for i, each in enumerate(state.elements) if each is lenses[0])
    marked = back_aperture_index(state)
    last_scanner = max(_scan_mirrors(state), default=-1)
    if marked is None or marked < last_scanner:
        return None
    return marked if isinstance(state.elements[marked], PlacedAperture) else None


def _walk_on(index: int, name: str, prints: Sequence[PlaneFootprint], middle: int) -> BeamWalk:
    """The walk on one surface, from the beam's footprints there."""
    places = np.array([each.chief_ray_point for each in prints], dtype=float)
    moves = places - places[middle]
    distance = np.hypot(moves[:, 0], moves[:, 1])
    if not np.isfinite(distance).all():
        return BeamWalk(index, name, math.nan, math.nan)
    at_rest = prints[middle]
    shares = [
        far / _width_mm(at_rest, move / far)
        for move, far in zip(moves, distance, strict=True)
        if far > 0.0
    ]
    return BeamWalk(index, name, float(distance.max()), float(np.max(shares)) if shares else 0.0)


def _width_mm(footprint: PlaneFootprint, direction: np.ndarray) -> float:
    """How wide the light is in a direction; NaN where too little of it arrives to say."""
    if footprint.x.size < FEWEST_RAYS or not footprint.weight.sum() > 0.0:
        return math.nan
    along = footprint.x * direction[0] + footprint.y * direction[1]
    mean = np.average(along, weights=footprint.weight)
    spread = math.sqrt(np.average((along - mean) ** 2, weights=footprint.weight))
    return WIDTH_IN_DEVIATIONS * spread if spread > 0.0 else math.nan


def _scan_mirrors(state: OpticalState) -> list[int]:
    return [
        index
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror) and element.scan is not None
    ]


def scanner_rooms(state: OpticalState) -> list[ScannerRoom]:
    """The room that each scan mirror has."""
    found = []
    for index in _scan_mirrors(state):
        mirror = state.elements[index]
        assert isinstance(mirror, PlacedMirror)
        partner = scanners.pair_partner(state, mirror)
        free = [math.inf]
        for other in state.elements:
            if other is mirror or other is partner:
                continue
            if isinstance(
                other, (PlacedAperture, PlacedObstruction)
            ):  # thin, and often the mirror's own
                continue
            back_z = other.back_z
            free.append(max(other.z - mirror.z, mirror.z - back_z, 0.0))
        found.append(ScannerRoom(index, mirror.name, float(min(free))))
    return found


def why_light_is_lost(measures: DesignMeasures, clearance_mm: float) -> str:
    """Why RayCrafter's check refuses a design of a search for its rims or its gaps; "" if it does not."""
    if measures.light_through < ALL_LIGHT:
        return "light is lost at a rim"
    if measures.warnings:
        return "light passes outside a clear aperture"
    air_mm = measures.smallest_air_mm
    if air_mm is not None and air_mm < LEAST_AIR_SHARE * clearance_mm:
        return "two lenses come too close"
    return ""
