"""Setting the scanner in simulated builds, by what a user sees on the bench (#625).

A scanner that is up to 1 mm off is moved in each build as far as the user said it can be
(``BuildLimits.source_moves``):

- **x and y.** The scanner is parked at its centre and moved until the beam is centred on the back aperture
  of the objective, or on the next mirror. This makes up for some of the lenses' errors too.
- **z.** The scanner scans, and is moved along the axis until the beam stands still there.

Behind a scan lens by itself there is no such place: the scanner is put where the design has it, x and y by a
target in the lens's mount and z by the distance. What is left either way is ``SET_TO_MM`` at the scanner.

Sideways matters most: a relay that widens the beam 5 times moves it 5 mm for each mm. The Strehl
ratio does not show the light that then misses the aperture, so that is worked out beside it, for an evenly
lit beam. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core.build_limits import IN_XY, IN_XYZ, SET_TO_MM, BuildLimits
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors, moved_light, perturbed
from raycrafter.core.relay_measures import share_inside, without_objective
from raycrafter.core.scanner_figures import ScannerFigures
from raycrafter.core.state import AnyField, BeamField, OpticalState
from raycrafter.core.tolerancing import FieldGrid

Errors = dict[int, ElementErrors]
STEP_MM = 0.25  # of the scanner, to see how far it moves the beam
SAME_ANGLE = 1e-6


@dataclass
class ScannerSetter:
    """Sets the scanner in the builds of one design; called with the errors of each.

    Attributes
    ----------
    state : OpticalState
        The design.
    limits : BuildLimits
    moves : str
        ``IN_XY`` or ``IN_XYZ``.
    is_relay : bool
        True if its last element is the ideal lens in the objective's back aperture.
    aperture_mm, beam_mm : float or None
        Of a relay: the width of what the light goes onto, and of the light there.
    fill_factor : float or None
        Of a Gaussian beam, as ``fast_trace.Light``'s.
    """

    state: OpticalState
    limits: BuildLimits
    moves: str
    is_relay: bool = False
    aperture_mm: float | None = None
    beam_mm: float | None = None
    fill_factor: float | None = None
    travels_xy_mm: list[float] = field(default_factory=list)
    travels_z_mm: list[float] = field(default_factory=list)
    light_before: list[float] = field(default_factory=list)
    light_after: list[float] = field(default_factory=list)
    _lights: list[BeamField] = field(default_factory=list)
    _outwards: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    _across: float = 0.0  # mm of the beam on the axis for each mm of the scanner
    _still: float = 0.0  # how far they are spread in the design
    _along: float = 0.0  # mm that the scanned beams spread for each mm along the axis

    def prepare(self, grid: FieldGrid) -> None:
        """Learn from the design how the beam follows the scanner."""
        if not self.is_relay:
            return
        first_nm = grid.lights[0].wavelength_nm
        lights = [
            each
            for each in grid.lights
            if isinstance(each, BeamField) and each.wavelength_nm == first_nm
        ]
        angles = np.array([[each.angle_x_deg, each.angle_deg] for each in lights])
        sizes = np.hypot(*angles.T)
        edge = [number for number in np.flatnonzero(sizes > sizes.max() - SAME_ANGLE)]
        middle = int(np.argmin(sizes))
        self._outwards = angles[edge] / max(sizes.max(), SAME_ANGLE)
        self._lights = [lights[number] for number in (middle, *edge)]
        start = self._places({})
        sideways = self._places({SOURCE_INDEX: ElementErrors(decentre_y_mm=STEP_MM)})
        along = self._places({SOURCE_INDEX: ElementErrors(gap_mm=STEP_MM)})
        self._across = float(sideways[0, 1] - start[0, 1]) / STEP_MM
        self._along = (self._spread(along) - self._spread(start)) / STEP_MM
        self._still = self._spread(start)

    def _places(self, errors: Errors) -> np.ndarray:
        """Where the middle of each beam meets the aperture's plane (x, y), the one on the axis first."""
        from raycrafter.core.analysis import trace_fast

        source = errors.get(SOURCE_INDEX)
        lights: list[AnyField] = [
            each if source is None else moved_light(each, source) for each in self._lights
        ]
        bench = replace(self.state, fields=lights, selected_field_index=0)
        spots = trace_fast(without_objective(perturbed(bench, errors)), exact_lit_pupil=False).spots
        if any(not len(spot.position_x) for spot in spots):
            raise ValueError("The scanned light does not get through")
        return np.array([[spot.position_x[0], spot.position_y[0]] for spot in spots])

    def _spread(self, places: np.ndarray) -> float:
        """How far the scanned beams are from their middle, outwards."""
        edge = places[1:]
        return float(np.mean(np.sum((edge - edge.mean(axis=0)) * self._outwards, axis=1)))

    def _light(self, places: np.ndarray) -> float:
        if self.aperture_mm is None or self.beam_mm is None:
            return math.nan
        off = float(np.hypot(*places.T).max())
        return share_inside(self.aperture_mm, self.beam_mm, off, self.fill_factor)

    def __call__(self, errors: Errors) -> Errors:
        """The errors of a build once its scanner is set."""
        source = errors.get(SOURCE_INDEX)
        if source is None:
            return errors
        left = min(1.0, SET_TO_MM / max(self.limits.source_mm, SET_TO_MM))
        left_along = min(1.0, SET_TO_MM / max(self.limits.source_along_mm, SET_TO_MM))
        # Where it belongs, seen from where the design has it; what is left is as random as before
        x, y, z = 0.0, 0.0, 0.0
        places = None
        if self.is_relay:
            places = self._places(errors)
            x, y = np.array([source.decentre_x_mm, source.decentre_y_mm]) - (
                places[0] / self._across
            )
            z = source.gap_mm - (self._spread(places) - self._still) / (self._along or math.inf)
        changes = {
            "decentre_x_mm": float(x) + left * source.decentre_x_mm,
            "decentre_y_mm": float(y) + left * source.decentre_y_mm,
        }
        if self.moves == IN_XYZ:
            changes["gap_mm"] = float(z) + left_along * source.gap_mm
        now = replace(source, **changes)
        found = {**errors, SOURCE_INDEX: now}
        self.travels_xy_mm.append(
            math.hypot(
                now.decentre_x_mm - source.decentre_x_mm, now.decentre_y_mm - source.decentre_y_mm
            )
        )
        self.travels_z_mm.append(abs(now.gap_mm - source.gap_mm))
        if places is not None:
            self.light_before.append(self._light(places))
            self.light_after.append(self._light(self._places(found)))
        return found

    def unused(self) -> ScannerSetter:
        """The same, without what was noted of any build. (Builds are shared between processes: each
        one's notes come back with its result, ``notes``, and are put in by ``add``.)"""
        return replace(self, travels_xy_mm=[], travels_z_mm=[], light_before=[], light_after=[])

    def notes(self) -> tuple[list[float], ...]:
        """What was noted of the builds so far."""
        return self.travels_xy_mm, self.travels_z_mm, self.light_before, self.light_after

    def add(self, notes: tuple[list[float], ...]) -> None:
        for own, new in zip(self.notes(), notes, strict=True):
            own.extend(new)

    def figures(self, moves: str, unset: list[float], as_set: list[float]) -> ScannerFigures:
        """What came of it, from the Strehl ratio of the same builds without and with it."""
        from raycrafter.core.adjustments import WORTH_STREHL, _error_of_gain

        count = min(len(unset), len(as_set))
        before, after = np.array(unset[:count]), np.array(as_set[:count])
        gain = float(np.median(after) - np.median(before))
        is_set = moves in (IN_XY, IN_XYZ)
        light = self.light_after if is_set else self.light_before
        distance_mm = float(self.state.elements[0].z - self.state.source_z)
        return ScannerFigures(
            moves=moves,
            gain=gain,
            needs_centring=gain >= max(WORTH_STREHL, _error_of_gain(before, after)),
            light=_percentile(light, 50.0),
            light_low=_percentile(light, 10.0),
            light_unset=_percentile(self.light_before, 50.0),
            travel_xy_mm=_percentile(self.travels_xy_mm, 90.0),
            travel_z_mm=_percentile(self.travels_z_mm, 90.0) if moves == IN_XYZ else math.nan,
            distance_mm=distance_mm,
        )


def _percentile(values: list[float], percent: float) -> float:
    return float(np.percentile(values, percent)) if values else math.nan
