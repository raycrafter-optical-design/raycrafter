"""A ray pattern fitted to the part of the pupil whose light gets through (#129).

A spot's pattern of rays is spread over the whole beam. Where something cuts the beam down to
a small part of it, only a few of the rays get through, or one: too few to say how wide the
spot is, and a single ray looks like a collimated beam. The pattern is then traced again,
squeezed into that part of the pupil, which is found by probing:

1. a square grid over the whole pupil is traced, and the box about the rays that get through
   is taken, a grid step wider on every side;
2. a grid over that box is traced, and the box about its rays that get through is taken;
3. beyond each side of that box, where its outermost rays are, a finer patch is traced, which
   places the side to a few thousandths of the opening's radius (#194).

The pattern is stretched to the ellipse inside that box: exact for a round opening, and close
for the lens-shaped part that two rims leave of an off-axis beam. An opening too small for the
first grid to hit (narrower than 1/20 of the beam) may be missed.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import aiming
from raycrafter.core.aim_memory import (
    AimMemory,
    ChiefMemory,
)
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.compiled_trace import trace_to_image
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.ray_launch import launch_rays
from raycrafter.core.state import AnyField, OpticalState, PlacedMirror
from raycrafter.core.stop import filled_stop, stop_index

PROBE_RAYS_ACROSS = 41  # each probe grid, along x and along y (odd: one is in the middle)
# The patch that places one side of the box: rays out from the side (over one grid step), in
# each of so many rows along it.
EDGE_STEPS = 20
EDGE_ROWS = 9
# The pattern is drawn in by this share of its size, so that the rounding left in the sides does
# not put rays of its outer ring just outside the opening.
FIT_MARGIN = 0.002
# Where only obstructions cut the light, a side of it that reaches beyond this share of the
# pupil's radius is taken to reach the rim: a vane stops the rays on it, but leaves the rim lit
# beside it (``spots._with_obstructed_apertures``, ``PupilWave.numerical_aperture``, #546).
# cos 10 degrees: the next point of a spot pattern's outer ring (6 rings) from the extreme.
REACHES_RIM = math.cos(math.radians(10.0))
# A filled stop on an off-axis parabola whose own rim cuts no more than this share of a field's
# drawn rays needs no fit while dragged (``cut_only_inside_oap_stop``).
MOST_CUT_BY_OAP_RIM = 0.5
# ``edge_locator`` bisects this many times: the edge of the light to 1/64 of a grid step, which
# it places in the middle of what is left (the error is then of either sign, not always inwards).
LOCATE_STEPS = 6
LOCATE_HALF_STEP = 0.5 / 2**LOCATE_STEPS


@dataclass
class FittedTrace:
    """A pattern of rays fitted to the light that gets through, and traced."""

    rays: RealRays  # traced to the image plane
    pupil_x: np.ndarray  # where in the pupil each ray was launched
    pupil_y: np.ndarray
    light_share: float  # of the light launched, that which gets through (about)
    box: LightBox  # the pattern was squeezed into (the light's extent: ``spots``' NA, #546)


@dataclass
class _Probe:
    """The box (in pupil coordinates) about the rays of a grid that get through."""

    low: np.ndarray  # (x, y)
    high: np.ndarray
    step: np.ndarray  # between the grid's rays, along x and y
    through: np.ndarray  # (2, n): where in the pupil the rays that got through were
    light: float  # that got through: the rays' weights times the area of pupil each stands for
    launched: float  # the same for every ray of the grid


@dataclass
class LightBox:
    """The box of the pupil that the light gets through, placed to about 0.5% of its radius."""

    low: np.ndarray  # (x, y) corner, pupil coordinates
    high: np.ndarray
    step: np.ndarray  # of the probe grid that found it, along x and y
    light_share: float  # of the light launched, that which gets through (about)

    @property
    def centre(self) -> np.ndarray:
        """The middle of the box (x, y)."""
        return (self.low + self.high) / 2.0

    @property
    def half_width(self) -> np.ndarray:
        """Half the box's size (x, y), drawn in by ``FIT_MARGIN``, so that rays set out to its
        sides stay inside the opening. An opening hit at one place only along x or y is
        narrower than the patches' step there: it is given that step."""
        half = np.maximum((self.high - self.low) / 2.0, self.step / EDGE_STEPS)
        return half * (1.0 - FIT_MARGIN)

    @property
    def left_outside(self) -> np.ndarray:
        """How far (x, y) the light's edge lies beyond a side of the drawn-in box, on average: what
        ``FIT_MARGIN`` leaves out, and half the patches' step, as each side is at the last of
        their rays to get through."""
        margin = self.half_width * FIT_MARGIN / (1.0 - FIT_MARGIN)
        return margin + 0.5 * self.step / EDGE_STEPS


def cut_only_inside_oap_stop(
    state: OpticalState, optic: Optic, drawn_rays: np.ndarray
) -> list[bool]:
    """For each field, whether its drawn spot rays (a row of ``drawn_rays``, their numbers in
    the trace ``optic`` holds) are cut only by the rim of the stop they fill, an off-axis
    parabola's, at the mirror, and no more than ``MOST_CUT_BY_OAP_RIM`` of them.

    Such a stop is filled to a disc that holds its rim (``off_axis_parabola.stop_radius_mm``):
    a collimating one's rim, seen from its focus, cuts about 28% of an on-axis field's rays
    by design. Its light still spans most of the pupil, and the pattern's rings measure its
    spot to within about 0.5% (RMS radius), as close as the fitted pattern does. While
    something is dragged the fit (``find_light_box``, about 12 ms on such a bench) is then
    skipped (``spots.quickly_refit_spots``).
    """
    index = stop_index(state)
    stop = None if index is None else state.elements[index]
    field_count = drawn_rays.shape[0]
    if not (isinstance(stop, PlacedMirror) and stop.is_off_axis and filled_stop(state) is not None):
        return [False] * field_count
    surface = int(optic.surfaces.stop_index)
    intensity = np.asarray(optic.surfaces.intensity, dtype=float)[:, drawn_rays]
    reach_stop = intensity[surface - 1] > 0.0
    leave_stop = intensity[surface] > 0.0
    reach_image = intensity[-1] > 0.0
    # Every drawn ray reaches the mirror, and each one it lets through reaches the image.
    only_at_stop = reach_stop.all(axis=1) & (reach_image == leave_stop).all(axis=1)
    few_cut = (~leave_stop).mean(axis=1) <= MOST_CUT_BY_OAP_RIM
    return [bool(each) for each in only_at_stop & few_cut]


def find_light_box(
    state: OpticalState, optic: Optic, light: AnyField, chiefs: ChiefMemory | None = None
) -> LightBox | None:
    """Probe the pupil for the box that holds the light that gets through (see the module
    docstring); None if the probe finds no light.

    ``chiefs`` keeps the field's chief ray between its traces (``aim_memory.ChiefMemory``):
    give one to share it with more traces of the same field on the same system."""
    if chiefs is None:
        chiefs = ChiefMemory()
    whole = _probe(state, optic, light, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), chiefs)
    if whole is None:
        return None
    close = _probe(
        state,
        optic,
        light,
        np.maximum(whole.low - whole.step, -1.0),
        np.minimum(whole.high + whole.step, 1.0),
        chiefs,
    )
    if close is None:
        return None
    low, high = _placed_sides(state, optic, light, close, chiefs)
    return LightBox(low, high, close.step, close.light / whole.launched)


class FoundLight:
    """One field's light box (``find_light_box``), searched for once, the first time it is
    asked for, and its chief ray kept (``aim_memory.ChiefMemory``): for more than one trace
    of the same field on the same system (the fitted pattern and the plain grid of
    ``spots.refit_sparse_spots``, #474 review). ``memory`` and ``effort``: as for
    ``trace_fitted``."""

    def __init__(
        self,
        state: OpticalState,
        optic: Optic,
        light: AnyField,
        memory: AimMemory | None = None,
        effort: aiming.AimingEffort = aiming.EXACT,
    ) -> None:
        self.state, self.optic, self.light = state, optic, light
        self.chiefs = ChiefMemory(memory, effort)
        self._searched = False
        self._box: LightBox | None = None

    def box(self) -> LightBox | None:
        """The light box; None if the probe finds no light."""
        if not self._searched:
            self._box = find_light_box(self.state, self.optic, self.light, self.chiefs)
            self._searched = True
        return self._box


def trace_fitted(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    pattern_x: np.ndarray,
    pattern_y: np.ndarray,
    memory: AimMemory | None = None,
    effort: aiming.AimingEffort = aiming.EXACT,
    found: FoundLight | None = None,
) -> FittedTrace | None:
    """Trace a pattern of pupil points (within the unit disc), squeezed into the part of the
    pupil whose light gets through; None if the probe finds no light.

    A point of the squeezed pattern that falls outside the pupil is not part of the beam, and
    its ray is given no light. ``memory`` (``aim_memory.AimMemory``) may hold the field's
    aiming map from the redraw this is part of, which the first probe then starts from.
    ``effort`` is how hard the probes try for rays that will not aim (``aiming.AimingEffort``).
    ``found``: the field's light box if it has been searched for already (then ``memory`` and
    ``effort`` are those it was made with).
    """
    # The field's chief ray is solved once for all its traces (#293), and its aiming map
    # fitted once (``aim_maps``).
    if found is None:
        found = FoundLight(state, optic, light, memory, effort)
    chiefs = found.chiefs
    box = found.box()
    if box is None:
        return None
    pupil_x = box.centre[0] + box.half_width[0] * pattern_x
    pupil_y = box.centre[1] + box.half_width[1] * pattern_y
    rays = _trace_within_pupil(state, optic, light, pupil_x, pupil_y, chiefs)
    return FittedTrace(rays, pupil_x, pupil_y, box.light_share, box)


def get_through(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    chiefs: ChiefMemory | None = None,
) -> np.ndarray:
    """Whether a ray launched at each pupil point reaches the image plane with light and an
    optical path (``wavefront`` keeps only those); points outside the unit disc get none.

    ``chiefs`` keeps the field's chief ray between traces (``aim_memory.ChiefMemory``)."""
    rays = _trace_within_pupil(state, optic, light, pupil_x, pupil_y, chiefs)
    return transmitted(rays) & np.isfinite(np.asarray(rays.opd, dtype=float))


def edge_locator(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    line_x: np.ndarray,
    line_y: np.ndarray,
    chiefs: ChiefMemory | None = None,
    check_unlit: bool = False,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The ``rim_quadrature.Locate`` of a lattice whose columns are at pupil x ``line_x`` and
    rows at pupil y ``line_y``: it bisects (``LOCATE_STEPS`` rays each, all sides together)
    between a lit point and an unlit one. Returned is the middle of the interval left, and the
    last lit point found is ``LOCATE_HALF_STEP`` of the side before it. ``chiefs`` keeps the
    field's chief ray between its traces (``aim_memory.ChiefMemory``).

    With ``check_unlit`` the unlit ends are traced first, and a side whose unlit end gets light
    after all is not bisected: NaN is returned for it. The MTF's rim rays use this, traced with
    the obstructions seen through (``wavefront.trace_rim_edges``, #579): there a point is unlit
    in the lattice because an obstruction covers its cell, which is weighed in already."""
    if chiefs is None:
        chiefs = ChiefMemory()

    def locate(lit_point: np.ndarray, unlit_point: np.ndarray) -> np.ndarray:
        def pupil_points(lattice_point: np.ndarray) -> np.ndarray:
            return np.column_stack(
                [line_x[lattice_point[:, 1].astype(int)], line_y[lattice_point[:, 0].astype(int)]]
            )

        start, end = pupil_points(lit_point), pupil_points(unlit_point)
        stopped = np.ones(len(start), dtype=bool)
        if check_unlit and len(start):
            stopped = ~get_through(state, optic, light, end[:, 0], end[:, 1], chiefs)
        start, end = start[stopped], end[stopped]
        low, high = np.zeros(len(start)), np.ones(len(start))
        for _ in range(LOCATE_STEPS if len(start) else 0):
            middle = 0.5 * (low + high)
            at = start + middle[:, None] * (end - start)
            through = get_through(state, optic, light, at[:, 0], at[:, 1], chiefs)
            low, high = np.where(through, middle, low), np.where(through, high, middle)
        fraction = np.full(len(stopped), np.nan)
        fraction[stopped] = low + LOCATE_HALF_STEP
        return fraction

    return locate


def _probe(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    low: np.ndarray,
    high: np.ndarray,
    chiefs: ChiefMemory,
) -> _Probe | None:
    """Trace a square grid over a box of the pupil; None if no light gets through."""
    along_x, along_y = (np.linspace(low[axis], high[axis], PROBE_RAYS_ACROSS) for axis in (0, 1))
    grid_x, grid_y = (each.ravel() for each in np.meshgrid(along_x, along_y))
    inside = np.hypot(grid_x, grid_y) <= 1.0 + 1e-9
    grid_x, grid_y = grid_x[inside], grid_y[inside]
    through = transmitted(_trace_within_pupil(state, optic, light, grid_x, grid_y, chiefs))
    if not through.any():
        return None
    step = (high - low) / (PROBE_RAYS_ACROSS - 1)
    cell_area = float(step[0] * step[1])
    weights = ray_weights(state, light, grid_x, grid_y) * cell_area
    return _Probe(
        low=np.array([grid_x[through].min(), grid_y[through].min()]),
        high=np.array([grid_x[through].max(), grid_y[through].max()]),
        step=step,
        through=np.array([grid_x[through], grid_y[through]]),
        light=float(weights[through].sum()),
        launched=float(weights.sum()),
    )


def _placed_sides(
    state: OpticalState, optic: Optic, light: AnyField, probe: _Probe, chiefs: ChiefMemory
) -> tuple[np.ndarray, np.ndarray]:
    """The box about the light through (its low and high corners), each side moved out as far
    as a patch of finer rays beyond it finds light. The four patches are traced together."""
    patches = []
    for axis, sign in ((0, -1.0), (0, 1.0), (1, -1.0), (1, 1.0)):
        other = 1 - axis
        side = probe.low[axis] if sign < 0 else probe.high[axis]
        outermost = probe.through[other][np.abs(probe.through[axis] - side) < probe.step[axis] / 2]
        rows = np.linspace(
            outermost.min() - probe.step[other], outermost.max() + probe.step[other], EDGE_ROWS
        )
        out = side + sign * probe.step[axis] * np.arange(1, EDGE_STEPS + 1) / EDGE_STEPS
        patch = np.empty((2, out.size * rows.size))
        patch[axis], patch[other] = (each.ravel() for each in np.meshgrid(out, rows))
        patches.append((axis, sign, patch))
    grid_x, grid_y = np.concatenate([patch for _, _, patch in patches], axis=1)
    through = transmitted(_trace_within_pupil(state, optic, light, grid_x, grid_y, chiefs))

    low, high = probe.low.copy(), probe.high.copy()
    through_by_patch = np.split(through, len(patches))
    for (axis, sign, patch), found in zip(patches, through_by_patch):
        if found.any():
            if sign < 0:
                low[axis] = patch[axis][found].min()
            else:
                high[axis] = patch[axis][found].max()
    return low, high


def _trace_within_pupil(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    chiefs: ChiefMemory | None,
) -> RealRays:
    """Launch and trace one field's rays at the pupil points; those outside the unit disc are
    launched from its rim and given no light. ``chiefs``: see ``aim_memory.ChiefMemory``. Their
    optical path is not worked out (``compiled_trace``)."""
    radius = np.hypot(pupil_x, pupil_y)
    inward = 1.0 / np.maximum(radius, 1.0)
    rays = launch_rays(state, light, optic, pupil_x * inward, pupil_y * inward, chiefs)
    rays.i = np.where(radius <= 1.0 + 1e-9, rays.i, 0.0)
    return trace_to_image(optic, rays, light.wavelength_um)
