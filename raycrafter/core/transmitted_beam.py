"""How much of the on-axis beam gets through the bench: its width, for the f-number, and its area.

Rays are sent across the beam along straight lines through its middle, and the last one that gets
through on each side marks the edge of the light. That is short of the edge by up to the step
between the rays, so where the light is cut, more rays are sent between that ray and the first
one stopped, on every line at once, until the edge is known to ``EDGE_PRECISION`` of the beam's
radius. A beam that nothing cuts needs none of them.
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from optiland.optic import Optic

from raycrafter.core import scanners
from raycrafter.core.aim_memory import ChiefMemory
from raycrafter.core.back_aperture import clear_rectangle_half_sides_mm
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.field_launch import pupil_points, transmitted
from raycrafter.core.optic_apertures import rectangles_seen_through
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plate_tilt import has_tilted_mirror
from raycrafter.core.ray_launch import launch_fields_reporting, trace_reference_rays
from raycrafter.core.state import (
    AXIS_START_Z,
    BeamField,
    OpticalState,
    VignettingFactors,
    is_fold_mirror,
    is_plain_fold,
)

PUPIL_PROBE_RAYS = 401  # rays across the beam used to find how much of it gets through
# With an outline that clips differently in each direction (a fold mirror's or a rectangle), so
# many lines through the beam's middle, of so many rays, are used instead. The area of a square
# or of a rectangle of 4:1 is then right to 0.14 % (0.07 % in the diameter, and so in the f-number);
# with 36 lines it was 0.28 % off.
OUTLINE_PROBE_SPOKES = 72
OUTLINE_PROBE_RAYS = 101

EDGE_PRECISION = 1e-5  # how closely the edge of cut light is found, in radii of the beam
EDGE_RAYS = 12  # rays sent between the last one through and the first one stopped, at a time ...
EDGE_BATCH_RAYS = (
    100  # ... or more, up to so many in all: with few edges, fewer batches are quicker
)


class BeamProbe(NamedTuple):
    """What ``probe_transmitted_beam`` finds, as diameters at the source plane (mm)."""

    widest_diameter_mm: float  # of the smallest circle about the chief ray holding what passes
    equal_area_diameter_mm: float  # of the circle with the area of what passes
    launched_diameter_mm: float  # of the beam as launched
    is_clipped: bool  # whether any of the beam is cut off


def transmitted_beam_diameter(state: OpticalState) -> float:
    """Diameter (mm) of the smallest circle about the chief ray that holds the part of the
    selected field's beam that gets through every lens.

    The beam is taken on axis (no angle or offset), so this measures what the lens rims
    allow, not vignetting. For a round clip it is the diameter of what gets through; a fold
    mirror or a rectangle may clip more along one direction, and then it is the longest extent
    (a rectangle's diagonal, as nearly as one of the lines of rays runs along it). See
    ``probe_transmitted_beam``.
    """
    return probe_transmitted_beam(state, build_optic(state)).widest_diameter_mm


def probe_transmitted_beam(state: OpticalState, optic: Optic) -> BeamProbe:
    """How much of the on-axis beam gets through (see ``BeamProbe``).

    A dense fan of rays across the selected field's beam, put on axis, is traced, and the edge
    of what gets through sets the transmitted diameter (0 if none does). Widths are
    measured where the rays cross the source plane, from the middle (chief) ray, so they
    are right whether the beam is launched as described or to fill the stop. Only a beam
    has a diameter.

    Where every rim that cuts the beam is round, one fan along y says it all. Obstructions
    (#374) do not count: the f-number is the aperture's, as in Zemax.

    Two kinds of edge are not round, and leave light that is not round: a fold mirror's
    outline, which clips differently along and across its tilt, and a rectangular lens, window
    or aperture (#23). Whether one of them cuts some of the beam is found by tracing
    ``OUTLINE_PROBE_SPOKES`` fans through the beam's middle with and without the mirrors, or the
    rectangles. If so, the beam that gets through is described by those fans instead: by its
    farthest edge (``widest_diameter_mm``) and by the circle of equal area, the root mean square
    of the extents along them (``equal_area_diameter_mm``). Both are the same however the mirror
    or the rectangle is turned about the axis, and a beam clipped in x alone is found to be
    clipped. Where none cuts any of it, the result is that of the bench without the mirrors.

    A design with a cylindrical lens has an f-number in each of its two sections
    (``cylinder_focus.section_summaries``), so a rectangle there keeps the one fan along y: the
    width in the section asked for.

    Raises
    ------
    TypeError
        If the selected field is an object point.
    """
    beam = state.selected_field
    if not isinstance(beam, BeamField):
        raise TypeError("Only a beam has a transmitted diameter; this field is an object point")
    # The system's own clipping, not a window the file chose: no vignetting factors.
    on_axis_beam = replace(
        beam,
        angle_deg=0.0,
        angle_x_deg=0.0,
        offset_mm=0.0,
        offset_x_mm=0.0,
        vignetting=VignettingFactors(),
    )
    if any(is_fold_mirror(element) for element in state.elements):
        spokes = _Lines(state, optic, on_axis_beam, *spoke_points(), drawn_in=True)
        # A scanner's face with corners shapes the beam: its spokes are drawn in to the face (#507).
        # One that sends it back tilted (#588) puts it off the middle of the lenses it meets again.
        is_shaped = scanners.is_cut_to_outline(state, on_axis_beam) or has_tilted_mirror(state)
        if is_shaped or _is_cut_by_folds(state, on_axis_beam, spokes):
            return _probe_of_spokes(spokes)
        # No mirror cuts any of the light: as on a bench with no mirror.
    if has_rectangles(state) and not has_cylinders(state):
        spokes = _Lines(state, optic, on_axis_beam, *spoke_points(), drawn_in=True)
        with rectangles_seen_through(optic):
            uncut = _Lines(state, optic, on_axis_beam, *spoke_points(), drawn_in=True)
        if np.any(spokes.getting_through != uncut.getting_through):
            return _probe_of_spokes(spokes)

    fan = _Lines(state, optic, on_axis_beam, *pupil_points("line_y", PUPIL_PROBE_RAYS))
    across_y = fan.crossing_mm[:, 1] - fan.crossing_mm[PUPIL_PROBE_RAYS // 2, 1]
    middle_y = fan.crossing_mm[PUPIL_PROBE_RAYS // 2, 1]
    nominal = 2.0 * float(np.abs(across_y[fan.launched]).max(initial=0.0))
    edges_mm, has_light = fan.edges(_half_lines(1, PUPIL_PROBE_RAYS))
    reach = np.where(has_light, np.abs(edges_mm[:, 1] - middle_y), 0.0)
    widest = 2.0 * float(reach.max())
    return BeamProbe(widest, widest, nominal, widest < nominal * (1.0 - 1e-9))


def has_rectangles(state: OpticalState) -> bool:
    """True if a lens, window or aperture on the bench has a rectangular opening."""
    return any(clear_rectangle_half_sides_mm(element) is not None for element in state.elements)


def spoke_points() -> tuple[np.ndarray, np.ndarray]:
    """Pupil places for finding how much of the beam gets through edges that are not round: the
    middle first, then ``OUTLINE_PROBE_SPOKES`` straight lines of ``OUTLINE_PROBE_RAYS`` (an odd
    number) places each across the pupil through its middle, in directions evenly spread over
    half a turn."""
    angle = np.pi * np.arange(OUTLINE_PROBE_SPOKES) / OUTLINE_PROBE_SPOKES
    along = np.linspace(-1.0, 1.0, OUTLINE_PROBE_RAYS)
    pupil_x = np.append(0.0, np.outer(np.cos(angle), along).ravel())
    pupil_y = np.append(0.0, np.outer(np.sin(angle), along).ravel())
    return pupil_x, pupil_y


def _is_cut_by_folds(state: OpticalState, beam: BeamField, spokes: _Lines) -> bool:
    """Whether the fold mirrors stop any of the rays of ``spokes``."""
    bare_state = replace(state, elements=[e for e in state.elements if not is_plain_fold(e)])
    bare = _Lines(bare_state, build_optic(bare_state), beam, *spoke_points(), drawn_in=True)
    return bool(np.any(spokes.getting_through != bare.getting_through))


def _half_lines(lines: int, rays: int) -> np.ndarray:
    """The numbers of the rays of each half of ``lines`` lines of ``rays`` rays sent one line
    after another, from the middle one outwards: one row for each half."""
    numbers = np.arange(lines * rays).reshape(lines, rays)
    middle = rays // 2
    return np.concatenate([numbers[:, middle:], numbers[:, middle::-1]])


def _probe_of_spokes(spokes: _Lines) -> BeamProbe:
    """The transmitted beam from the traced spokes: how far along each of them (both halves
    of every line) the light gets through, as the circle holding it all and the circle of equal
    area (twice the root mean square of those reaches)."""
    chief_mm = spokes.crossing_mm[0]
    from_chief = np.hypot(*(spokes.crossing_mm - chief_mm).T)
    nominal = 2.0 * float(from_chief[spokes.launched].max(initial=0.0))
    is_clipped = bool(np.any(spokes.launched & ~spokes.getting_through))
    if not spokes.getting_through[0]:
        return BeamProbe(0.0, 0.0, nominal, is_clipped)
    # The chief ray comes before the lines.
    edges_mm, has_light = spokes.edges(1 + _half_lines(OUTLINE_PROBE_SPOKES, OUTLINE_PROBE_RAYS))
    reach = np.where(has_light, np.hypot(*(edges_mm - chief_mm).T), 0.0)
    return BeamProbe(
        2.0 * float(reach.max()), 2.0 * float(np.sqrt(np.mean(reach**2))), nominal, is_clipped
    )


class _Lines:
    """Rays of a beam sent through the system at chosen places of its pupil, on straight lines.

    Parameters
    ----------
    state : OpticalState
        The bench.
    optic : optiland.optic.Optic
        The system built from ``state``.
    beam : BeamField
        The beam.
    pupil_x, pupil_y : numpy.ndarray
        The places.
    drawn_in : bool
        Whether they are drawn in to the edge of a scanner's face with corners that cuts the
        beam (``launch_fields_reporting``).

    Attributes
    ----------
    launched, getting_through : numpy.ndarray of bool
        For each ray, whether it was launched (not all can be aimed) and whether it gets through.
    crossing_mm : numpy.ndarray, shape (rays, 2)
        Where (x, y) each crosses the source plane.
    """

    def __init__(
        self,
        state: OpticalState,
        optic: Optic,
        beam: BeamField,
        pupil_x: np.ndarray,
        pupil_y: np.ndarray,
        drawn_in: bool = False,
    ) -> None:
        self._state, self._optic, self._beam = state, optic, beam
        self._drawn_in = slice(None) if drawn_in else None
        self._chiefs = ChiefMemory()  # the chief ray is aimed once, not for every batch
        self._pupil = np.column_stack([pupil_x, pupil_y])
        self.launched, self.getting_through, self.crossing_mm = self._send(self._pupil)

    def _send(self, pupil: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Launch and trace rays at these places (x, y) of the pupil: ``launched``,
        ``getting_through`` and ``crossing_mm``, as the attributes."""
        (rays,), _ = launch_fields_reporting(
            self._state,
            [self._beam],
            self._optic,
            pupil[:, 0],
            pupil[:, 1],
            chiefs=self._chiefs,
            drawn_in=self._drawn_in,
        )
        # Where each ray crosses the source plane, read before the trace moves the rays on.
        distance_mm = self._state.beam_reference_z() - AXIS_START_Z
        crossing_x = np.asarray(rays.x + distance_mm * rays.L / rays.N, dtype=float)
        crossing_y = np.asarray(rays.y + distance_mm * rays.M / rays.N, dtype=float)
        launched = np.asarray(rays.i, dtype=float) > 0
        # The f-number is the aperture's: an obstruction in the beam does not count (#374).
        getting_through = transmitted(trace_reference_rays(self._optic, rays))
        return launched, getting_through, np.column_stack([crossing_x, crossing_y])

    def edges(self, half_lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the light ends along each half line.

        Parameters
        ----------
        half_lines : numpy.ndarray of int, shape (half lines, rays)
            The numbers of the rays of each, from the middle outwards.

        Returns
        -------
        edges_mm : numpy.ndarray, shape (half lines, 2)
            Where (x, y) the last ray that gets through crosses the source plane. If the next one
            is stopped, rays between the two have found the edge to ``EDGE_PRECISION``.
        has_light : numpy.ndarray of bool
            Whether any ray gets through; where none does the place means nothing.
        """
        through = self.getting_through[half_lines]
        has_light = through.any(axis=1)
        last = _last_true(through)
        rows = np.arange(len(half_lines))
        inside = half_lines[rows, last]
        outside = half_lines[rows, np.minimum(last + 1, half_lines.shape[1] - 1)]
        edges_mm = self.crossing_mm[inside]
        # Not where the outermost ray launched gets through: nothing cuts the light there.
        cut = np.flatnonzero(has_light & (outside != inside) & self.launched[outside])
        lit, dark = self._pupil[inside[cut]], self._pupil[outside[cut]]
        count = max(EDGE_RAYS, EDGE_BATCH_RAYS // max(cut.size, 1))
        steps = np.arange(count + 2) / (count + 1.0)  # both ends are known already
        rows = np.arange(cut.size)
        while cut.size and np.hypot(*(dark - lit).T).max() > EDGE_PRECISION:
            between = lit[:, None] + steps[None, :, None] * (dark - lit)[:, None]
            _, passes, crossing_mm = self._send(between[:, 1:-1].reshape(-1, 2))
            passes = passes.reshape(cut.size, count)
            last = _last_true(np.column_stack([np.ones(cut.size, dtype=bool), passes]))
            moved = np.flatnonzero(last > 0)
            found_mm = crossing_mm.reshape(cut.size, count, 2)
            edges_mm[cut[moved]] = found_mm[moved, last[moved] - 1]
            lit, dark = between[rows, last], between[rows, last + 1]
        return edges_mm, has_light


def _last_true(flags: np.ndarray) -> np.ndarray:
    """The number of the last True in each row (the last place of all in a row with none)."""
    return flags.shape[1] - 1 - np.argmax(flags[:, ::-1], axis=1)
