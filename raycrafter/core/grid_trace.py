"""The grid of rays traced over a field's pupil with every rim and obstruction seen through,
and where each ray crossed each of them (#410, #412): what ``shadow_quadrature`` lays its
measuring rays out from.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from optiland.optic import Optic
from optiland.physical_apertures import BaseAperture
from optiland.rays import RealRays

from raycrafter.core.aim_memory import AimMemory
from raycrafter.core.field_launch import transmitted
from raycrafter.core.optic_apertures import ObstructionAperture
from raycrafter.core.pupil_grid_map import GRID_RINGS, SPOKES, spoke_angles, unit_nodes
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting
from raycrafter.core.state import AnyField, OpticalState


@dataclass(frozen=True)
class Crossing:
    """Where each ray of a trace crossed one rim or obstruction: x and y (mm) in the
    surface's own coordinates, as its ``aperture`` tests them."""

    aperture: BaseAperture
    x: np.ndarray
    y: np.ndarray

    @property
    def is_obstruction(self) -> bool:
        """True for an obstruction (#374), False for a rim (an opening)."""
        return isinstance(self.aperture, ObstructionAperture)


@dataclass(frozen=True)
class GridTrace:
    """One field's grid rays (``grid_pupil``, times ``radius``), traced with every rim and
    obstruction seen through: where each crosses each rim and obstruction (``crossings``, in
    the order of the trace). ``through`` marks those that got through: another may have
    missed a surface, or been stopped by something else."""

    crossings: tuple[Crossing, ...]
    through: np.ndarray
    radius: float = 1.0  # of the disc of the pupil the grid covers

    @property
    def complete(self) -> bool:
        """True if every grid ray got through."""
        return bool(self.through.all())


@lru_cache(maxsize=1)
def grid_pupil() -> tuple[np.ndarray, np.ndarray]:
    """The traced grid's normalised pupil points: spoke by spoke, ``GRID_RINGS`` from the
    middle out on each. Spoke s + SPOKES / 2 is opposite spoke s."""
    radius = np.sqrt(unit_nodes(GRID_RINGS))
    angle = spoke_angles()
    x = (np.cos(angle)[:, None] * radius[None, :]).ravel()
    y = (np.sin(angle)[:, None] * radius[None, :]).ravel()
    x.flags.writeable = False
    y.flags.writeable = False
    return x, y


@contextlib.contextmanager
def apertures_seen_through(optic: Optic) -> Iterator[list[Crossing]]:
    """Within this block no rim or obstruction of ``optic`` stops a ray; each instead keeps
    where the rays of every trace crossed it (the list given, in the order they were met).

    Optiland stops a ray by its surface's ``aperture.clip``, once the ray has met the surface,
    in the surface's own coordinates; that method is replaced on each aperture for the block.
    The aperture itself stays on its surface, so that the meeting points are those of an
    ordinary trace (Optiland prefers a root of the surface's equation inside the aperture).
    """
    crossings: list[Crossing] = []
    apertures = {
        id(surface.aperture): surface.aperture
        for surface in optic.surfaces.surfaces
        if surface.aperture is not None
    }

    def recorder(aperture: BaseAperture) -> Callable[[RealRays], None]:
        def record(rays: RealRays) -> None:
            x, y = np.array(rays.x, dtype=float), np.array(rays.y, dtype=float)
            crossings.append(Crossing(aperture, x, y))

        return record

    for aperture in apertures.values():
        aperture.clip = recorder(aperture)  # on the instance, over the class's method
    try:
        yield crossings
    finally:
        for aperture in apertures.values():
            del aperture.clip


def grid_traces(
    rays: RealRays, crossings: list[Crossing], first: int, count: int, radius: float = 1.0
) -> list[GridTrace]:
    """The ``GridTrace`` of each of ``count`` fields from a trace within
    ``apertures_seen_through`` (its ``rays`` and ``crossings``) whose rays from ``first`` on
    are the fields' grids (times ``radius``), one after the other."""
    size = grid_pupil()[0].size
    through = transmitted(rays)
    traces = []
    for number in range(count):
        grid = slice(first + number * size, first + (number + 1) * size)
        crossed = tuple(
            Crossing(crossing.aperture, crossing.x[grid], crossing.y[grid])
            for crossing in crossings
        )
        traces.append(GridTrace(crossed, through[grid], radius))
    return traces


def stopped_by_rims(crossings: list[Crossing], count: int) -> np.ndarray:
    """For each of the first ``count`` rays of a trace within ``apertures_seen_through``,
    whether a rim would have stopped it, as Optiland's own ``clip`` would have found.
    Obstructions, which reference rays see through, are left out."""
    stopped = np.zeros(count, dtype=bool)
    for crossing in crossings:
        if not crossing.is_obstruction:
            inside = crossing.aperture.contains(crossing.x[:count], crossing.y[:count])
            stopped |= ~np.asarray(inside, dtype=bool)
    return stopped


def trace_grids(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    radius: float = 1.0,
    memory: AimMemory | None = None,
) -> list[GridTrace]:
    """The ``GridTrace`` of each light, over the disc of ``radius`` of its pupil, from one
    trace of all their grids. It overwrites what ``optic`` holds of its last trace.
    ``memory`` speeds up aiming the fields at the stop (``aim_memory.AimMemory``)."""
    grid_x, grid_y = grid_pupil()
    bundles, _unaimable = launch_fields_reporting(
        state, lights, optic, radius * grid_x, radius * grid_y, memory
    )
    rays = join_rays(bundles)
    with apertures_seen_through(optic) as crossings:
        optic.surfaces.trace(rays)
    return grid_traces(rays, crossings, 0, len(lights), radius)


def complete_grids(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    grids: Sequence[GridTrace | None],
    memory: AimMemory | None = None,
) -> list[GridTrace | None]:
    """The ``grids``, each one with a ray that did not get through traced again over the
    disc of the pupil inside its rings that all did (``GridTrace.radius``); None for one with
    a ray of its innermost ring that did not. It overwrites what ``optic`` holds of its last
    trace. ``memory``: as for ``trace_grids``."""
    ring_radii = np.sqrt(unit_nodes(GRID_RINGS))
    completed = list(grids)
    for number, (light, grid) in enumerate(zip(lights, grids, strict=True)):
        if grid is None or grid.complete:
            continue
        rings_through = grid.through.reshape(SPOKES, GRID_RINGS).all(axis=0)
        whole_rings = int(np.argmin(rings_through))  # the rings from the middle that all did
        if whole_rings == 0:
            completed[number] = None
            continue
        radius = grid.radius * float(ring_radii[whole_rings - 1])
        completed[number] = trace_grids(state, optic, [light], radius, memory)[0]
    return completed
