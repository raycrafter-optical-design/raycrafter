"""Aiming the rays of fields that fill the aperture stop (``raycrafter.core.stop``; ``Aim``).

When the fields fill the stop, a ray's pupil point says where it crosses the stop (for an
off-axis parabola, the plane across the path at the point the axis meets it, #406; for a
datasheet objective, its back aperture's plane behind it, #361): (px, py)
times the stop's radius, times ``OpticalState.stop_fill_fraction``; turned round (-px, -py)
where the stop is an inverted image of the entrance pupil, so that a pupil point stays at the
entrance, as in Zemax (``_pupil_signs``). The ray that does so is
found by real ray aiming (``raycrafter.core.aiming``). A beam keeps its angle and vergence:
the chief ray, aimed through the centre of the stop, gives its offset, and the vergence is
about that ray. An object point keeps its position: its rays' directions are found. Rays
that cannot be aimed (they miss a surface) count as blocked. A field that cannot be aimed at
all, e.g. because the source is imaged onto the stop, is launched as described
(``ray_launch.unaimable_fields``).
"""

from __future__ import annotations

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import aiming
from raycrafter.core.aim_maps import AimMap, fit_map
from raycrafter.core.aim_memory import AimMemory, ChiefMemory, Chiefs, OneChief, Solution
from raycrafter.core.compiled_trace import CompiledTrace
from raycrafter.core.emitter_view import lens_from_tissue_mm
from raycrafter.core.field_launch import (
    beam_slope_x,
    beam_slope_y,
    give_scan_angles,
    launch_as_described,
    local_z,
    rays_through_reference,
    shift_in_tissue,
    transmitted,
    vignetted_pupil,
)
from raycrafter.core.media import medium_index
from raycrafter.core.optic_apertures import obstructions_seen_through
from raycrafter.core.state import AnyField, BeamField, ObjectPoint, OpticalState, PlacedMirror
from raycrafter.core.stop import STOP_FILL_FRACTION, FilledStop, back_aperture_behind_mm

# A field is not aimed if filling the stop would need a beam wider than this at the source
# plane, or rays from an object point steeper than this slope (dy/dz; 5 is 79 degrees). The
# radius is more than the Hubble's 1.2 m stop (#422).
MAX_AIMED_BEAM_RADIUS_MM = 2000.0
MAX_AIMED_SLOPE = 5.0
REACHING_SCAN_SPAN_MM = 200.0  # a beam's offset is searched this far either way ...
REACHING_SCAN_POINTS = 801  # ... in this many steps, for a start that is not blocked
BEAM_PROBE_STEP_MM = 1e-3  # finite difference steps of the aiming's two unknowns
POINT_PROBE_STEP_SLOPE = 1e-5
# How near its target a ray is aimed, as a fraction of the stop's radius. Each must stay well
# inside the rim inset ``stop.STOP_FILL_FRACTION``, or rim rays are blocked.
AIM_TOLERANCE = 1e-8
WARM_AIM_TOLERANCE = 3e-8  # a little coarser when starting from the last solution ...
MIN_AIM_TOLERANCE_MM = 1e-8  # ... but no finer than this, e.g. for a closed aperture
# An entrance pupil further than this from an object point is at infinity (telecentric), as
# for the pupils drawn on the bench (``overlays.LARGEST_PUPIL_DISTANCE_MM``).
LARGEST_PUPIL_DISTANCE_MM = 1e5


def _start_from_maps(
    maps: dict[int, AimMap],
    rows: np.ndarray,
    targets: np.ndarray,
    chiefs: np.ndarray,
    start: np.ndarray,
    slopes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The first guesses and slopes of the rays (by ``rows``, their field's number), taken
    from the field's map (``aim_maps``) where it covers the target and can be inverted."""
    if not maps:
        return start, slopes
    start, slopes = start.copy(), slopes.copy()
    for number, field_map in maps.items():
        mine = np.flatnonzero((rows == number) & field_map.covers(targets))
        if mine.size == 0:
            continue
        offsets, map_slopes = field_map.guess(targets[mine])
        usable = np.isfinite(offsets).all(axis=1) & np.isfinite(map_slopes).all(axis=(1, 2))
        start[mine[usable]] = chiefs[mine[usable]] + offsets[usable]
        slopes[mine[usable]] = map_slopes[usable]
    return start, slopes


def light_key(stop: FilledStop, beams: bool, light: AnyField) -> tuple:
    """What an ``AimMemory`` keeps a field's aiming map by: the stop and the field itself."""
    return (stop.element_index, beams, repr(light))


def _pupil_signs(slopes: np.ndarray) -> np.ndarray:
    """(+1, +1), or -1 in x and/or y where the stop is an inverted image of the entrance pupil.

    A pupil point means a place in the entrance pupil, as in Zemax, where its sign is
    kept whatever the system does after. The stop is the entrance pupil's image, upright or
    inverted (a relay before the stop turns it round). An inverted stop's (px, py) is then
    at (-px, -py) of the stop. ``slopes`` holds how a ray's place on the stop follows where it
    crosses the source plane, at a fixed slope (n x 2 x 2, for some rays or fields): that is
    the magnification from the entrance pupil to the stop, whose sign is the sign of the sum of
    each diagonal. A beam's unknowns are those places (``Aim``); an object point's are its
    slopes, so its signs come from ``_point_pupil_signs``.
    """
    diagonal = np.nansum(np.diagonal(slopes, axis1=-2, axis2=-1), axis=0)
    return np.where(diagonal < 0.0, -1.0, 1.0)


def _point_pupil_signs(height_slopes: np.ndarray, slope_slopes: np.ndarray) -> np.ndarray:
    """``_pupil_signs`` for object points (#325).

    In paraxial terms a ray at height h and slope u on the source plane crosses the stop at
    A h + B u, where A is the magnification from the entrance pupil to the stop and B = A z,
    z the distance from the source to the entrance pupil. An object point's unknowns are its
    slopes, whose matrices (``slope_slopes``) give B, and the sign of B is that of the stop
    only while the entrance pupil is in front of the point (z > 0). When it is behind it, the
    ray through the pupil's +y side leaves the point going down, so the sign is taken from A
    (``height_slopes``: the place on the stop against the height on the source plane).

    With the entrance pupil at infinity (object space telecentric, A near 0), Zemax's pupil
    points are directions, which B's sign follows.
    """
    magnification = np.nansum(np.diagonal(height_slopes, axis1=-2, axis2=-1), axis=0)
    slope_term = np.nansum(np.diagonal(slope_slopes, axis1=-2, axis2=-1), axis=0)
    at_infinity = np.abs(slope_term) >= LARGEST_PUPIL_DISTANCE_MM * np.abs(magnification)
    sign_of = np.where(at_infinity, slope_term, magnification)
    return np.where(sign_of < 0.0, -1.0, 1.0)


class Aim:
    """The aiming of some fields, of one kind, at the stop.

    Each ray has two unknowns: for a beam, where it crosses the reference plane (x, y, mm);
    for an object point, its slopes (dx/dz, dy/dz). The chief ray of every field is solved
    first, then the other rays about it: from scratch (``launch``) or from an earlier
    solution (``launch_again``).

    Attributes
    ----------
    aimable : numpy.ndarray
        Boolean for each field: False if it cannot fill the stop. Set by ``find_chiefs``.
    signs : numpy.ndarray
        (+1, +1), or -1 in x and/or y where the stop is an inverted image of the entrance
        pupil, so that a pupil point keeps its place there. Set by ``find_chiefs``.
    solution : Solution or None
        After a launch in which every field was aimed, where the next one can start.
    """

    def __init__(
        self, state: OpticalState, lights: list[AnyField], optic: Optic, stop: FilledStop
    ) -> None:
        self.state, self.lights, self.optic, self.stop = state, lights, optic, stop
        self.beams = not isinstance(lights[0], ObjectPoint)
        stop_element = state.elements[stop.element_index]
        self.stop_is_plane = isinstance(stop_element, PlacedMirror) and stop_element.is_off_axis
        self.back_aperture_behind_mm = back_aperture_behind_mm(stop_element)
        self.wavelengths_um = np.array([light.wavelength_um for light in lights])
        self.step = BEAM_PROBE_STEP_MM if self.beams else POINT_PROBE_STEP_SLOPE
        self.tolerance_mm = max(AIM_TOLERANCE * stop.filled_radius_mm, MIN_AIM_TOLERANCE_MM)
        # Until a beam's centre is known, its vergence has nothing to act about, so every
        # probe is a chief ray (``centres`` is None).
        self.centres: np.ndarray | None = None
        self.aimable = np.zeros(len(lights), dtype=bool)
        self.solution: Solution | None = None
        self.maps: dict[int, AimMap] = {}  # fitted by ``launch`` (``aim_maps``)
        # Only as far as the stop: the surfaces behind it are not needed. An off-axis parabola's
        # stop is a disc across the path at P (#406), which the rays cross before they meet the
        # face: its own surface is left out. So is that of an objective whose light goes to the
        # sample (#648), as its back aperture is in front of it.
        is_in_front = self.stop_is_plane or self.back_aperture_behind_mm < 0.0
        last = stop.surface_index + (0 if is_in_front else 1)
        self.to_stop = CompiledTrace(
            optic.surfaces.surfaces[:last], self.wavelengths_um, keeps_light=False
        )

    def find_chiefs(self) -> None:
        """Solve each field's chief ray, through the centre of the stop, and see how a ray's
        place on the stop changes with its unknowns about it."""
        fields = np.arange(len(self.lights))
        start = self._first_guess()
        safe = 0.0 * start
        blocked = ~np.isfinite(self._positions(start, fields)).all(axis=1)
        if blocked.any():
            # Strong pupil aberration (a wide-angle retrofocus lens) can put the first guess
            # where a surface blocks it, and the search has nothing to start from.
            start[blocked] = self._reaching_start(np.flatnonzero(blocked), start[blocked])
            safe = np.where(blocked[:, None], start, safe)
        centre = np.zeros((len(self.lights), 2))
        self.chief_slopes = aiming.jacobians(self._positions, start, fields, self.step)
        self.chiefs, reached, _slopes = aiming.aim(
            self._positions,
            start,
            centre,
            self.chief_slopes,
            fields,
            self.tolerance_mm,
            safe=safe,
        )
        # A search started from the scan can also solve where the chief ray reaches the stop but
        # a surface behind blocks it (a sliver of offsets that reaches the stop's centre between
        # blocked ones, US005899585 at 36.4 deg). Only those fields are checked: the check
        # traces the whole system, and a field aimed from its own offset needs none.
        missed = ~reached
        scanned = np.flatnonzero(blocked & reached)
        if scanned.size:
            missed[scanned] = ~self._gets_through(self.chiefs[scanned], scanned)
        missed = np.flatnonzero(missed)
        if missed.size:
            self._aim_chiefs_again(missed, reached)
        if self.beams:
            self.centres = self.chiefs.copy()

        self.slopes = aiming.jacobians(self._positions, self.chiefs, fields, self.step)
        finite = np.isfinite(self.slopes).all(axis=(1, 2))
        smallest = np.zeros(len(self.lights))
        smallest[finite] = np.linalg.svd(self.slopes[finite], compute_uv=False)[:, -1]
        limit = MAX_AIMED_BEAM_RADIUS_MM if self.beams else MAX_AIMED_SLOPE
        # The most the unknowns must change to cross the whole stop is radius / smallest.
        self.aimable = reached & finite & (smallest * limit > self.stop.radius_mm)
        self.aimable &= smallest > 0.0
        self.signs = self._find_signs()

    def _find_signs(self) -> np.ndarray:
        """Whether the stop is an inverted image of the entrance pupil (``signs``), from the
        aimable fields' rays about their chief rays."""
        aimed = np.flatnonzero(self.aimable)
        if self.beams or aimed.size == 0:
            return _pupil_signs(self.slopes[aimed])

        # An object point's: how the place on the stop follows the height on the source plane.
        def shifted(shifts: np.ndarray, rows: np.ndarray) -> np.ndarray:
            return self._positions(self.chiefs[rows], rows, shifts)

        height_slopes = aiming.jacobians(
            shifted, np.zeros((aimed.size, 2)), aimed, BEAM_PROBE_STEP_MM
        )
        return _point_pupil_signs(height_slopes, self.slopes[aimed])

    def _aim_chiefs_again(self, missed: np.ndarray, reached: np.ndarray) -> None:
        """Solve the chief rays of the ``missed`` fields again, from the reaching ray nearest
        to the centre of the stop, and put the result in ``chiefs``, ``chief_slopes`` and
        ``reached``.

        The first search starts at the field's own offset, and where the surfaces bend rays
        steeply there (a ray that grazes a lens's rim, in a wide-angle lens), the slopes
        measured at the start can have the wrong sign or size. The search then walks off the
        way that is blocked and stops short, though a chief ray exists (US005899585 at 21 deg).
        The same goes for a chief ray solved where it reaches the stop but is blocked behind it.
        """
        fields = np.arange(len(self.lights))[missed]
        start = self._reaching_start(fields, self.chiefs[missed], through=True)
        chief_slopes = aiming.jacobians(self._positions, start, fields, self.step)
        chiefs, found, chief_slopes = aiming.aim(
            self._positions,
            start,
            np.zeros((missed.size, 2)),
            chief_slopes,
            fields,
            self.tolerance_mm,
            safe=start,
        )
        # One that is not found keeps its first result, as does one whose first result got
        # through the system while this does not.
        better = found & (self._gets_through(chiefs, fields) | ~reached[missed])
        solved, found = missed[better], better
        self.chiefs[solved] = chiefs[found]
        self.chief_slopes[solved] = chief_slopes[found]
        reached[solved] = True

    def _reaching_start(
        self, fields: np.ndarray, guesses: np.ndarray, through: bool = False
    ) -> np.ndarray:
        """For fields whose first guess is blocked, the unknowns (in the field's plane of
        incidence) that reach the stop and come nearest to its centre; the guess if none do.

        With ``through`` (a search run again), rays that go on to the image are preferred to
        those a surface behind the stop blocks: a sliver of offsets can reach the stop's centre
        and be blocked after it, while the chief ray is among the wider range of offsets that
        get through. The first search does without, as it traces the whole system."""
        span = REACHING_SCAN_SPAN_MM if self.beams else MAX_AIMED_SLOPE
        scan = np.linspace(-span, span, REACHING_SCAN_POINTS)
        found = guesses.copy()
        for row, field in enumerate(fields):
            probes = np.column_stack([np.zeros_like(scan), scan])
            rows = np.full(scan.size, field)
            positions = self._positions(probes, rows)
            distance = np.hypot(positions[:, 0], positions[:, 1])
            if np.isfinite(distance).any():
                if through:
                    gets_through = self._gets_through(probes, rows) & np.isfinite(distance)
                    if gets_through.any():
                        distance = np.where(gets_through, distance, np.nan)
                found[row] = probes[np.nanargmin(distance)]
        return found

    def _gets_through(self, unknowns: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Boolean for each ray (``_rays``): True if it reaches the image plane unblocked."""
        rays = self._rays(unknowns, rows)
        # The probes span far past the stop on purpose: a ray that misses a surface turns NaN
        # on the way, which ``transmitted`` counts as blocked, so numpy need not warn of it.
        # Obstructions do not count: aiming is about the stop (#374).
        with np.errstate(invalid="ignore"), obstructions_seen_through(self.optic):
            for surface in self.optic.surfaces.surfaces:
                surface.trace(rays, record=False)
        return transmitted(rays)

    def launch(
        self,
        pupil_x: np.ndarray,
        pupil_y: np.ndarray,
        chiefs: ChiefMemory | None = None,
        maps: dict[int, AimMap] | None = None,
    ) -> list[RealRays]:
        """Each field's rays, crossing the stop at (pupil_x, pupil_y) times its radius; the
        chief rays are taken from ``chiefs`` if it holds them, else found and kept there.

        The rays start from each field's aiming map (``aim_maps``) where there is one: from
        ``chiefs``, else from ``maps``. The maps fitted to the rays solved here are kept in
        ``maps`` (the attribute), and in ``chiefs`` for a field it has none for."""
        chiefs_memory = chiefs
        effort = aiming.EXACT if chiefs is None else chiefs.effort
        remembered = self._chiefs_on_this_system(chiefs_memory)
        if chiefs_memory is not None and chiefs_memory.found is not None:
            self._recall_chiefs(chiefs_memory.found)
        elif remembered is not None:
            self._recall_chiefs(remembered)
            if chiefs_memory is not None:
                chiefs_memory.found = remembered
        else:
            self.find_chiefs()
            self._keep_chiefs(chiefs_memory)
        aimed = np.flatnonzero(self.aimable)
        rows = np.repeat(aimed, pupil_x.size)
        targets = self._targets(pupil_x, pupil_y, aimed)

        chief_unknowns, slopes = self.chiefs[rows], self.slopes[rows]
        unknowns, on_target = chief_unknowns, np.empty(0, dtype=bool)
        if rows.size:
            # First guesses as if the stop's coordinates changed evenly with the unknowns,
            # or from a field's map of an earlier aiming where it covers the target.
            linear_start = chief_unknowns + aiming.solve_2x2(slopes, targets)
            known = self._known_maps(chiefs_memory, maps)
            start, map_slopes = _start_from_maps(
                known, rows, targets, chief_unknowns, linear_start, slopes
            )
            unknowns, on_target, solved_slopes = aiming.aim(
                self._positions,
                start,
                targets,
                map_slopes,
                rows,
                self.tolerance_mm,
                safe=chief_unknowns,
                max_steps=effort.max_steps,
            )
            # A map can be of another system (an edit that jumped, an undo): a ray its start
            # leaves off target is aimed again from the linear start, so that a map never
            # loses a ray the linear start would have found. Not while dragging (#447): the
            # rays that fail again would use every step twice.
            again = np.flatnonzero(~on_target & np.any(start != linear_start, axis=1))
            if again.size and effort.retry_from_linear_start:
                unknowns[again], on_target[again], solved_slopes[again] = aiming.aim(
                    self._positions,
                    linear_start[again],
                    targets[again],
                    slopes[again],
                    rows[again],
                    self.tolerance_mm,
                    safe=chief_unknowns[again],
                    max_steps=effort.max_steps,
                )
            slopes = solved_slopes
            # A field whose map ``chiefs`` holds keeps it: one fitted again would not be used.
            fitted_already = {} if chiefs_memory is None else chiefs_memory.maps
            unmapped = ~np.isin(rows, list(fitted_already))
            self.maps = self._fit_maps(
                rows, targets, unknowns - chief_unknowns, on_target, unmapped
            )
            if chiefs_memory is not None:
                for number, fitted in self.maps.items():
                    chiefs_memory.maps.setdefault(number, fitted)
        if aimed.size == len(self.lights):
            self._remember(pupil_x, pupil_y, unknowns, slopes, on_target)
        return self._launched(pupil_x, pupil_y, aimed, rows, unknowns, on_target)

    def _chiefs_on_this_system(self, chiefs_memory: ChiefMemory | None) -> Chiefs | None:
        """The chief rays of all these fields, as a launch on this very system found them
        (``AimMemory.chief_rays``, through ``chiefs_memory``); None if any is not there."""
        memory = None if chiefs_memory is None else chiefs_memory.memory
        if memory is None:
            return None
        found = []
        for light in self.lights:
            kept = memory.chief_rays.get(light_key(self.stop, self.beams, light))
            if kept is None or kept[0] is not self.optic:
                return None
            found.append(kept[1])
        signs = found[0].signs
        if any(not np.array_equal(each.signs, signs) for each in found):
            return None
        centres = [each.centre for each in found]
        return Chiefs(
            np.array([each.chief for each in found]),
            np.array([each.chief_slopes for each in found]),
            np.array([each.slopes for each in found]),
            np.array([each.aimable for each in found]),
            None if any(centre is None for centre in centres) else np.array(centres),
            signs.copy(),
        )

    def _keep_chiefs(
        self, chiefs_memory: ChiefMemory | None, memory: AimMemory | None = None
    ) -> None:
        """Keep the chief rays just found in ``chiefs_memory`` and, by field, in the
        ``AimMemory`` (``memory``, else that of ``chiefs_memory``), with this system."""
        found = Chiefs(
            self.chiefs.copy(),
            self.chief_slopes.copy(),
            self.slopes.copy(),
            self.aimable.copy(),
            None if self.centres is None else self.centres.copy(),
            self.signs.copy(),
        )
        if chiefs_memory is not None:
            chiefs_memory.found = found
            memory = memory or chiefs_memory.memory
        if memory is None:
            return
        # Only those of this system are of use: the others go, and the systems with them.
        memory.chief_rays = {
            key: kept for key, kept in memory.chief_rays.items() if kept[0] is self.optic
        }
        for number, light in enumerate(self.lights):
            memory.chief_rays[light_key(self.stop, self.beams, light)] = (
                self.optic,
                OneChief(
                    found.chiefs[number],
                    found.chief_slopes[number],
                    found.slopes[number],
                    bool(found.aimable[number]),
                    None if found.centres is None else found.centres[number],
                    found.signs,
                ),
            )

    def _known_maps(
        self, chiefs_memory: ChiefMemory | None, maps: dict[int, AimMap] | None
    ) -> dict[int, AimMap]:
        """The aiming maps to start from, by field number: those of ``chiefs_memory`` (fitted on
        this very system), else those its ``AimMemory`` holds for the same fields, else
        ``maps``."""
        known = dict(maps or {})
        if chiefs_memory is None:
            return known
        if chiefs_memory.memory is not None:
            for number, light in enumerate(self.lights):
                key = light_key(self.stop, self.beams, light)
                if key in chiefs_memory.memory.maps:
                    known[number] = chiefs_memory.memory.maps[key]
        known.update(chiefs_memory.maps)
        return known

    def _fit_maps(
        self,
        rows: np.ndarray,
        targets: np.ndarray,
        offsets: np.ndarray,
        on_target: np.ndarray,
        chosen: np.ndarray,
    ) -> dict[int, AimMap]:
        """The map (``aim_maps.fit_map``) of each aimed field with ``chosen`` rays, of its rays
        that got to their targets."""
        maps = {}
        for number in np.unique(rows[chosen]):
            mine = (rows == number) & on_target
            fitted = fit_map(targets[mine], offsets[mine], self.stop.filled_radius_mm)
            if fitted is not None:
                maps[int(number)] = fitted
        return maps

    def _recall_chiefs(self, found: Chiefs) -> None:
        """Take the chief rays ``find_chiefs`` found for these fields before (copies, as a
        launch keeps them in its solution)."""
        self.chiefs, self.chief_slopes = found.chiefs.copy(), found.chief_slopes.copy()
        self.slopes, self.aimable = found.slopes.copy(), found.aimable.copy()
        self.centres = None if found.centres is None else found.centres.copy()
        self.signs = found.signs.copy()

    def launch_again(
        self, last: Solution, effort: aiming.AimingEffort = aiming.EXACT
    ) -> list[RealRays] | None:
        """As ``launch``, starting from an earlier solution for the same pupil points; None
        if that start loses rays that were aimed then, so that all must be solved afresh.

        A ray that could not be aimed then has no solution to start from, only the place where
        its search ended. It is aimed as a fresh launch would aim it, so that a ray that the
        design now lets through is found, and what is launched does not depend on the edits
        before. ``effort`` says how hard to try for these."""
        self.tolerance_mm = max(
            WARM_AIM_TOLERANCE * self.stop.filled_radius_mm, MIN_AIM_TOLERANCE_MM
        )
        field_count = len(self.lights)
        fields = np.arange(field_count)
        rows = np.repeat(fields, last.pupil_x.size)
        self.signs = last.signs
        targets = self._targets(last.pupil_x, last.pupil_y, fields)
        unknowns, slopes = last.unknowns.copy(), last.slopes.copy()
        on_target = np.zeros(rows.size, dtype=bool)
        known = np.flatnonzero(last.on_target)
        lost = np.flatnonzero(~last.on_target)

        # A beam with vergence needs its new chief ray before the others can be placed about
        # it. Otherwise chief rays and the rest are solved together, which saves traces.
        together = not self.beams or all(
            light.vergence_dioptres == 0.0 for light in self.lights if isinstance(light, BeamField)
        )
        if together:
            solved, reached, solved_slopes = aiming.aim(
                self._positions,
                np.vstack([last.chiefs, last.unknowns[known]]),
                np.vstack([np.zeros((field_count, 2)), targets[known]]),
                np.concatenate([last.chief_slopes, last.slopes[known]]),
                np.concatenate([fields, rows[known]]),
                self.tolerance_mm,
                safe=np.vstack([last.chiefs, last.chiefs[rows[known]]]),
            )
            self.chiefs, unknowns[known] = solved[:field_count], solved[field_count:]
            self.chief_slopes = solved_slopes[:field_count]
            slopes[known] = solved_slopes[field_count:]
            chiefs_reached, on_target[known] = reached[:field_count], reached[field_count:]
        else:
            self.chiefs, chiefs_reached, self.chief_slopes = aiming.aim(
                self._positions,
                last.chiefs,
                np.zeros((field_count, 2)),
                last.chief_slopes,
                fields,
                self.tolerance_mm,
                safe=last.chiefs,
            )
            self.centres = self.chiefs.copy()
            # Each ray where it was about its chief ray, scaled with the stop.
            scale = self.stop.filled_radius_mm / last.radius_mm if last.radius_mm > 0.0 else 1.0
            chiefs = self.chiefs[rows[known]]
            unknowns[known], on_target[known], slopes[known] = aiming.aim(
                self._positions,
                chiefs + scale * (last.unknowns[known] - last.chiefs[rows[known]]),
                targets[known],
                last.slopes[known],
                rows[known],
                self.tolerance_mm,
                safe=chiefs,
            )
        if lost.size and chiefs_reached.all() and on_target[known].all():
            if self.beams:
                self.centres = self.chiefs.copy()
            about_chiefs = aiming.jacobians(self._positions, self.chiefs, fields, self.step)
            chiefs, linear = self.chiefs[rows[lost]], about_chiefs[rows[lost]]
            unknowns[lost], on_target[lost], slopes[lost] = aiming.aim(
                self._positions,
                chiefs + aiming.solve_2x2(linear, targets[lost]),
                targets[lost],
                linear,
                rows[lost],
                self.tolerance_mm,
                safe=chiefs,
                max_steps=effort.max_steps,
            )
        # The limits a fresh aiming applies (``find_chiefs``): filling the stop must not need
        # a vast beam or steep rays. Beyond them, aim afresh, which then says so.
        limit = MAX_AIMED_BEAM_RADIUS_MM if self.beams else MAX_AIMED_SLOPE
        spread = np.abs(unknowns - self.chiefs[rows])
        too_far = bool(np.any(spread[on_target] > limit))
        if too_far or not chiefs_reached.all() or np.any(last.on_target & ~on_target):
            self.centres = None
            return None
        if self.beams:
            self.centres = self.chiefs.copy()
        self.aimable = np.ones(field_count, dtype=bool)
        self._remember(last.pupil_x, last.pupil_y, unknowns, slopes, on_target)
        return self._launched(last.pupil_x, last.pupil_y, fields, rows, unknowns, on_target)

    def _targets(self, pupil_x: np.ndarray, pupil_y: np.ndarray, fields: np.ndarray) -> np.ndarray:
        """Where the rays of the fields numbered ``fields`` are to cross the stop (rays x 2, mm):
        each field's, one after another.

        A beam's vignetting factors choose its window of the pupil (``vignetted_pupil``).
        Where the stop is inverted, the pupil points are turned round (``signs``).
        """
        radius_mm = STOP_FILL_FRACTION * self.stop.filled_radius_mm
        signs = self.signs
        targets = []
        for number in fields:
            light = self.lights[number]
            window_x, window_y = (
                vignetted_pupil(light, pupil_x, pupil_y)
                if isinstance(light, BeamField)
                else (pupil_x, pupil_y)
            )
            targets.append(np.column_stack([window_x, window_y]) * signs)
        return radius_mm * np.concatenate(targets) if targets else np.empty((0, 2))

    def _remember(self, pupil_x, pupil_y, unknowns, slopes, on_target) -> None:
        self.solution = Solution(
            pupil_x=pupil_x.copy(),
            pupil_y=pupil_y.copy(),
            radius_mm=self.stop.filled_radius_mm,  # what the unknowns scale with
            chiefs=self.chiefs,
            chief_slopes=self.chief_slopes,
            unknowns=unknowns,
            slopes=slopes,
            on_target=on_target,
            signs=self.signs,
        )

    def _launched(
        self,
        pupil_x: np.ndarray,
        pupil_y: np.ndarray,
        aimed: np.ndarray,
        rows: np.ndarray,
        unknowns: np.ndarray,
        on_target: np.ndarray,
    ) -> list[RealRays]:
        """Each field's rays: the aimed ones as solved, any other as the field describes."""
        ray_count = pupil_x.size
        launched = []
        for number, light in enumerate(self.lights):
            if not self.aimable[number]:
                launched.append(
                    launch_as_described(self.state, light, self.optic, pupil_x, pupil_y)
                )
                continue
            first = int(np.searchsorted(aimed, number)) * ray_count
            own = slice(first, first + ray_count)
            rays = self._rays(unknowns[own], rows[own])
            rays.i = np.where(on_target[own], 1.0, 0.0)  # a ray that cannot get there
            launched.append(rays)
        return launched

    def _first_guess(self) -> np.ndarray:
        """Where the search for each field's chief ray starts."""
        if self.beams:
            beams = [light for light in self.lights if isinstance(light, BeamField)]
            return np.array([[beam.offset_x_mm, beam.offset_mm] for beam in beams])
        points = [light for light in self.lights if isinstance(light, ObjectPoint)]
        if points[0].in_tissue is not None:
            return self._first_guess_from_tissue(points)
        distance_mm = self.state.first_lens_z() - self.state.source_z
        if distance_mm <= 0.0:
            return np.zeros((len(points), 2))
        # Towards the middle of the first lens.
        return -np.array([[p.height_x_mm, p.height_y_mm] for p in points]) / distance_mm

    def _first_guess_from_tissue(self, points: list[ObjectPoint]) -> np.ndarray:
        """``_first_guess`` for points inside a tissue phantom: slopes above the tissue that go
        towards the first lens, seen through the tissue's top and any coverslip."""
        guesses = np.zeros((len(points), 2))
        for number, point in enumerate(points):
            distance_mm = lens_from_tissue_mm(self.state, point)
            if distance_mm is not None and point.in_tissue is not None:
                index_above = medium_index(self.state.medium_at_source(), point.wavelength_nm)
                height_mm = np.array([point.height_x_mm, point.height_y_mm])
                guesses[number] = -height_mm / distance_mm * point.in_tissue.index / index_above
        return guesses

    def _shifts_in_tissue(self, directions: np.ndarray, rows: np.ndarray) -> np.ndarray | float:
        """How far from their points (n x 2, mm) the rays with these direction cosines (x, y)
        cross the source plane: 0 unless the points are inside a tissue phantom."""
        light = self.lights[0]
        if not isinstance(light, ObjectPoint) or light.in_tissue is None:
            return 0.0
        shifts = np.zeros_like(directions)
        for number, point in enumerate(self.lights):
            assert isinstance(point, ObjectPoint)
            if point.in_tissue is None:
                continue
            own = rows == number
            index_above = medium_index(self.state.medium_at_source(), point.wavelength_nm)
            own_x, own_y = directions[own, 0], directions[own, 1]
            shifts[own] = np.column_stack(
                shift_in_tissue(point.in_tissue, own_x, own_y, index_above)
            )
        return shifts

    def _rays(
        self, unknowns: np.ndarray, rows: np.ndarray, height_shifts: np.ndarray | None = None
    ) -> RealRays:
        """The rays with these unknowns; ``rows`` says which field each belongs to. An object
        point's rays can start ``height_shifts`` (n x 2, mm) away from the point. They carry
        their fields' scan angles, so a scanning mirror in front of the stop turns them."""
        rays = self._rays_at_rest(unknowns, rows, height_shifts)
        give_scan_angles(rays, self.state, self.lights, rows)
        return rays

    def _rays_at_rest(
        self, unknowns: np.ndarray, rows: np.ndarray, height_shifts: np.ndarray | None = None
    ) -> RealRays:
        """``_rays`` without the scan angles."""
        wavelengths_um = self.wavelengths_um[rows]
        if not self.beams:
            heights = np.array(
                [
                    [light.height_x_mm, light.height_y_mm]
                    for light in self.lights
                    if isinstance(light, ObjectPoint)
                ]
            )[rows]
            if height_shifts is not None:
                heights = heights + height_shifts
            length = np.sqrt(unknowns[:, 0] ** 2 + unknowns[:, 1] ** 2 + 1.0)
            heights = heights + self._shifts_in_tissue(unknowns / length[:, None], rows)
            return RealRays(
                x=heights[:, 0],
                y=heights[:, 1],
                z=np.full(rows.size, local_z(self.state, self.optic, self.state.source_z)),
                L=unknowns[:, 0] / length,
                M=unknowns[:, 1] / length,
                N=1.0 / length,
                intensity=np.ones(rows.size),
                wavelength=wavelengths_um,
            )
        beams = [light for light in self.lights if isinstance(light, BeamField)]
        tangent = np.array([beam_slope_y(beam) for beam in beams])[rows]
        vergence_per_mm = np.array([beam.vergence_dioptres / 1000.0 for beam in beams])[rows]
        centres = unknowns if self.centres is None else self.centres[rows]
        tangent_x = np.array([beam_slope_x(beam) for beam in beams])[rows]
        slope_x = tangent_x - vergence_per_mm * (unknowns[:, 0] - centres[:, 0])
        slope_y = tangent - vergence_per_mm * (unknowns[:, 1] - centres[:, 1])
        return rays_through_reference(
            self.state,
            self.optic,
            unknowns[:, 0],
            unknowns[:, 1],
            slope_x,
            slope_y,
            wavelengths_um,
        )

    def _positions(
        self, unknowns: np.ndarray, rows: np.ndarray, height_shifts: np.ndarray | None = None
    ) -> np.ndarray:
        """Where the rays with these unknowns cross the stop surface (n x 2, mm); see ``_rays``
        for ``height_shifts``."""
        rays = self._rays(unknowns, rows, height_shifts)
        self.to_stop.trace(rays, rows)
        if self.stop_is_plane:
            return self._crossings_behind_stop_surface(rays, 0.0)
        if self.back_aperture_behind_mm != 0.0:
            # An objective's stop is its back aperture (#361), in the plane this far behind its
            # surface, where the rays leave it, or in front, where they come to it. Whether another
            # element stands between does not matter: the objective blocks rays by the same lines.
            return self._crossings_behind_stop_surface(rays, self.back_aperture_behind_mm)
        return np.column_stack([np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)])

    def _crossings_behind_stop_surface(self, rays: RealRays, behind_mm: float) -> np.ndarray:
        """Where the straight lines of the rays, as they are now, cross the plane ``behind_mm``
        behind the vertex of the stop's surface (n x 2, mm, in the surface's own axes)."""
        self.optic.surfaces.surfaces[self.stop.surface_index].geometry.localize(rays)
        along = (behind_mm - np.asarray(rays.z, dtype=float)) / np.asarray(rays.N, dtype=float)
        return np.column_stack(
            [
                np.asarray(rays.x, dtype=float) + along * np.asarray(rays.L, dtype=float),
                np.asarray(rays.y, dtype=float) + along * np.asarray(rays.M, dtype=float),
            ]
        )
