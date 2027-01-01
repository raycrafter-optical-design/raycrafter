"""Rays traced by compiled code (``trace_through`` a design; ``CompiledTrace`` where only the
places they end at are wanted).

Aiming rays at a filled stop (``stop_aiming``) traces them from the source to the stop again and
again, often some hundreds of times for one redraw where a design cuts its beam, and the search
for the light of a cut beam (``pupil_fit``) traces grids of them to the image plane. Traced
surface by surface with Optiland's own arrays, a lens of 27 surfaces costs some milliseconds each
time, nearly all of it Python's overhead: a handful of rays costs as much as a thousand. Optiland
has a compiled trace, but only for its own exact types, and RayCrafter's spheres are a subclass
of them (``optic_builder._ConicNearestVertexPlane``).

So runs of plain surfaces (planes, spheres and conics square to the axis, with a round rim or
none, that refract light between uniform media) are traced here in one compiled loop. It repeats
the arithmetic of ``Surface.trace`` with that geometry, step by step, so places and directions are
the same to the last bit (``test_compiled_trace``). An even asphere goes
through Optiland's compiled trace (``_asphere_alone``), once that is ready: it takes half a minute
to compile, so nothing waits for it (``load_asphere_trace``). Every other surface (a tilted plate,
a mirror, a black box) is traced by its own ``trace``, in its turn. Nothing is approximated.

``trace_through`` leaves on each surface what Optiland's trace does: where the rays met it, their
directions behind it, their light and their optical path. ``CompiledTrace`` alone works out no
optical path and records nothing, which is quicker for the aiming's many small traces.
The light a ray carries is what tells whether it gets through (``field_launch.transmitted``): a rim
takes it to zero, as in Optiland, and what glass absorbs is the same to rounding.
It has no Qt code.
"""

from __future__ import annotations

import copy
import itertools
import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
import numpy as np
from numba.core import event
from optiland.geometries import Plane
from optiland.interactions.refractive_reflective_model import RefractiveReflectiveModel
from optiland.materials import BaseMaterial
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.propagation.homogeneous import HomogeneousPropagation
from optiland.rays import RealRays
from optiland.surfaces.object_surface import ObjectSurface
from optiland.surfaces.standard_surface import Surface
from optiland.surfaces.surface_group import SurfaceGroup

from raycrafter.core.optic_apertures import Crossing, SeenThrough, plain_rim_radius_mm
from raycrafter.core.optic_builder import (
    is_plain_conic,
    is_quiet_asphere,
    optiland_asphere,
    use_raycrafter_geometry,
)
from raycrafter.core.work_sharing import is_worker

PLANE, CONIC = 0, 1  # the kinds of surface ``_trace_plain`` traces
NO_RIM_MM = np.inf
RECORDED = ("x", "y", "z", "L", "M", "N", "intensity", "opd")  # of each ray, on every surface
# Where rays times surfaces are fewer than twice this (about 6 ms), threads would save nothing.
RAY_SURFACES_PER_THREAD = 60_000
MAX_THREADS = 4
RECORDS_AT_ONCE = 4_000_000  # numbers (32 MB) that ``trace_in_turn`` holds, however many the rays
NOT_RECORDED = np.empty((0, len(RECORDED), 0))
ROUNDOFF = 4.0 * np.finfo(np.float64).eps  # as Optiland's ``_conic_candidates``

# What a second process runs to compile Optiland's trace of an asphere (``start_compiling_aspheres``).
COMPILE_ASPHERES = (
    "from raycrafter.core.compiled_trace import compile_asphere_trace; compile_asphere_trace()"
)
_asphere_trace_is_ready = False  # set by ``load_asphere_trace``


@dataclass
class _PlainRun:
    """Neighbouring plain surfaces: one row each in the tables that ``_trace_plain`` reads."""

    kinds: np.ndarray  # PLANE or CONIC
    shapes: np.ndarray  # x, y, z of the vertex, radius, conic constant + 1, rim radius (mm)
    before: np.ndarray  # surfaces x fields: the refractive index in front of the surface ...
    behind: np.ndarray  # ... and behind it
    absorption: np.ndarray  # surfaces x fields: of the medium in front (1/mm); 0 for clear ones
    stops: np.ndarray  # whether its rim takes a ray's light: not one that is seen through

    def trace(
        self, rays: RealRays, rows: np.ndarray, keeps_light: bool, records: np.ndarray
    ) -> None:
        """Move the rays on through these surfaces. ``records`` is filled with what each ray is
        behind each surface (surfaces x ``RECORDED`` x rays); with ``NOT_RECORDED``, neither that
        nor the optical path is worked out."""
        state = np.stack(
            [np.asarray(getattr(rays, name), dtype=np.float64) for name in "xyzLMNi"]
            + ([np.asarray(rays.opd, dtype=np.float64)] if records.size else [])
        )

        def trace_part(part: tuple[int, int]) -> None:
            _trace_plain(
                state,
                rows,
                self.kinds,
                self.shapes,
                self.before,
                self.behind,
                self.absorption,
                self.stops,
                keeps_light,
                records,
                *part,
            )

        # No ray depends on another, so many are shared out between threads: the compiled code
        # does not hold the interpreter's lock. The threads end here, so that a process that is
        # forked later has none missing.
        parts = _parts(rows.size, self.kinds.size)
        if len(parts) == 1:
            trace_part(parts[0])
        else:
            with ThreadPoolExecutor(len(parts)) as threads:
                list(threads.map(trace_part, parts))
        _set_rays(rays, state)


def _set_rays(rays: RealRays, state: np.ndarray) -> None:
    """Give the rays these places, directions and light, and optical paths if there are any."""
    for name, values in zip([*"xyzLMNi", "opd"], state):
        setattr(rays, name, values)


def _parts(rays: int, surfaces: int) -> list[tuple[int, int]]:
    """The rays shared out between threads: the first of each part and the one after its last."""
    most = 1 if is_worker() else min(MAX_THREADS, os.cpu_count() or 1)  # the others have work too
    threads = min(most, rays * surfaces // RAY_SURFACES_PER_THREAD)
    ends = np.linspace(0, rays, max(threads, 1) + 1).astype(int).tolist()
    return list(itertools.pairwise(ends))


class CompiledTrace:
    """Traces rays through a run of surfaces, the plain ones in compiled code.

    Parameters
    ----------
    surfaces : sequence of Surface
        Those to trace, in order, from the source on. The plain ones must not change while this
        is used.
    wavelengths_um : numpy.ndarray
        Of each field: a ray is given its field's number (``trace``).
    keeps_light : bool
        Whether rims and glass take a ray's light, as in Optiland. False leaves it, and is
        quicker: aiming asks where a ray crosses the stop, not whether it gets there.
    """

    def __init__(
        self, surfaces: Sequence[Surface], wavelengths_um: np.ndarray, keeps_light: bool
    ) -> None:
        self.keeps_light = keeps_light
        self.stages: list[_PlainRun | SurfaceGroup | Surface] = []
        plain: list[Surface] = []
        for surface in surfaces:
            if type(surface) is ObjectSurface:
                continue  # it does nothing to a ray
            if _is_plain(surface):
                plain.append(surface)
                continue
            if plain:
                self.stages.append(_plain_run(plain, wavelengths_um))
                plain = []
            alone = _asphere_alone(surface) if _asphere_trace_is_ready else None
            self.stages.append(alone or surface)
        if plain:
            self.stages.append(_plain_run(plain, wavelengths_um))

    def trace(self, rays: RealRays, rows: np.ndarray) -> None:
        """Move the rays on through the surfaces: their places and directions (a ray that misses
        a surface becomes NaN), and their light with ``keeps_light``. ``rows`` says which field
        each belongs to. The path length is kept only by the surfaces that are not plain."""
        for stage in self.stages:
            if isinstance(stage, _PlainRun):
                stage.trace(rays, rows, self.keeps_light, NOT_RECORDED)
            elif isinstance(stage, SurfaceGroup):
                stage.trace(rays, skip=1, record=False)  # past the surface in front of it
            else:
                stage.trace(rays, record=False)


def trace_to_image(optic: Optic, rays: RealRays, wavelength_um: float) -> RealRays:
    """Trace rays of one wavelength through the whole system, as ``ray_launch.trace_rays`` does,
    but for what this module leaves out: their optical path, and the records on the surfaces,
    which are emptied, so that none of an earlier trace can be taken for these rays'."""
    surfaces = optic.surfaces.surfaces
    for surface in surfaces:
        surface.reset()
    tracer = CompiledTrace(surfaces, np.array([wavelength_um]), keeps_light=True)
    tracer.trace(rays, np.zeros(np.size(rays.x), dtype=np.int64))
    return rays


def trace_through(optic: Optic, rays: RealRays) -> RealRays:
    """Trace rays through the whole system, with the numbers of ``optic.surfaces.trace(rays)`` on
    the rays and on every surface, but quicker: that spends 0.15 ms and more on each surface,
    however few the rays, so 20 ms and more on a bench of 120 surfaces. Only what glass absorbs
    is the same to rounding, not to the last bit.

    Rims that are seen through for a while (``grid_trace.apertures_seen_through``) keep where the
    rays crossed them, as they do in Optiland's trace.
    """
    surfaces = optic.surfaces.surfaces
    is_plain = [_is_plain(surface, or_seen_through=True) for surface in surfaces]
    if not any(is_plain):
        return optic.surfaces.trace(rays)
    for neighbours, records in _runs(surfaces, is_plain, rays):
        if records is None:
            for surface in neighbours:
                _trace_alone(surface, rays)
            continue
        for surface, record in zip(neighbours, records):
            surface.reset()
            for name, values in zip(RECORDED, record):
                setattr(surface, name, values)
            seen_through = SeenThrough.on(surface.aperture)
            if seen_through is not None:
                # In the surface's own axes, which are the system's across it (``_is_plain``)
                crossing = Crossing(surface.aperture, record[0].copy(), record[1].copy())
                seen_through.crossings.append(crossing)
    return rays


def trace_in_turn(surfaces: Sequence[Surface], rays: RealRays) -> Iterator[None]:
    """Trace rays through neighbouring surfaces of a system, one at each step of this iterator:
    ``rays`` then are what they are behind it. The numbers are those of each surface's own
    ``trace(rays, record=False)``, and nothing is left on the surfaces."""
    is_plain = [_is_plain(surface) for surface in surfaces]
    at_once = max(1, RECORDS_AT_ONCE // (len(RECORDED) * max(np.size(rays.x), 1)))
    for neighbours, records in _runs(surfaces, is_plain, rays, at_once):
        if records is None:
            for surface in neighbours:
                surface.trace(rays, record=False)
                yield
            continue
        for record in records:
            _set_rays(rays, record)
            yield


def _runs(
    surfaces: Sequence[Surface],
    is_plain: list[bool],
    rays: RealRays,
    at_once: int = sys.maxsize,
) -> Iterator[tuple[list[Surface], np.ndarray | None]]:
    """The surfaces in runs of neighbours that are all plain, or all not. The rays have been
    traced through a plain run when it comes, with what they are behind each of its surfaces
    (surfaces x ``RECORDED`` x rays); through the others the caller traces them (None). A plain
    run is no longer than ``at_once``."""
    wavelengths_um, rows = np.unique(np.asarray(rays.w, dtype=np.float64), return_inverse=True)
    for plain, group in itertools.groupby(zip(surfaces, is_plain), key=lambda each: each[1]):
        neighbours = [surface for surface, _plain in group]
        if not plain:
            yield neighbours, None
            continue
        for run in (neighbours[at:][:at_once] for at in range(0, len(neighbours), at_once)):
            records = np.empty((len(run), len(RECORDED), rows.size))
            _plain_run(run, wavelengths_um).trace(rays, rows, True, records)
            yield run, records


def _trace_alone(surface: Surface, rays: RealRays) -> None:
    """Trace rays through a surface that is not plain, and leave its records on it."""
    alone = _asphere_alone(surface) if _asphere_trace_is_ready else None
    if alone is None:
        surface.trace(rays)
        return
    alone.trace(rays, skip=1)
    surface.reset()
    for name in RECORDED:
        setattr(surface, name, getattr(alone.surfaces[1], name))


def compile_plain_trace() -> None:
    """Compile the trace of plain surfaces, or load it from the disk, before it is first needed:
    some two seconds after an install, else a moment."""
    _trace_one_ray(asphere=False)


def compile_asphere_trace() -> None:
    """Compile Optiland's trace of an asphere and keep it on the disk: half a minute or more."""
    global _asphere_trace_is_ready
    _asphere_trace_is_ready = True
    _trace_one_ray(asphere=True)


def load_asphere_trace() -> bool:
    """Take Optiland's compiled trace of an asphere into use if it is on the disk, which takes about
    a second. False if it still has to be compiled: aspheres are then traced by their own
    ``trace``, with the same numbers, as they are in every program that does not call this."""
    global _asphere_trace_is_ready
    _asphere_trace_is_ready = True
    try:
        with event.install_listener("numba:compile", _NothingIsCompiled()):
            _trace_one_ray(asphere=True)
    except _StillToCompile:
        _asphere_trace_is_ready = False
    return _asphere_trace_is_ready


def start_compiling_aspheres() -> subprocess.Popen:
    """Compile Optiland's trace of an asphere in a process of its own, for the next start of
    RayCrafter. A thread would not do: numba compiles one function at a time, so the window would
    stand still as soon as it needed another. The caller ends the process if it is still running
    when RayCrafter quits."""
    # The names of two constants of ``subprocess`` that exist only on Windows.
    flags = ("CREATE_NO_WINDOW", "BELOW_NORMAL_PRIORITY_CLASS")
    return subprocess.Popen(  # noqa: S603
        [sys.executable, "-P", "-c", COMPILE_ASPHERES],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=sum(getattr(subprocess, name, 0) for name in flags),
    )


class _StillToCompile(Exception):
    """A function has to be compiled: it is not on the disk (``load_asphere_trace``)."""


class _NothingIsCompiled(event.Listener):
    """Stops numba as it starts to compile a function; one loaded from the disk is let through."""

    def on_start(self, event_: event.Event) -> None:
        raise _StillToCompile

    def on_end(self, event_: event.Event) -> None:
        """Nothing to do."""


def _trace_one_ray(asphere: bool) -> None:
    """Trace a ray through a sphere, or through an asphere alone."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    shape = {"surface_type": "even_asphere", "coefficients": [1e-9]} if asphere else {}
    optic.surfaces.add(index=1, thickness=1.0, radius=50.0, is_stop=True, **shape)
    use_raycrafter_geometry(optic, 1)
    optic.surfaces.add(index=2)
    surfaces = optic.surfaces.surfaces[:2] if asphere else optic.surfaces.surfaces
    rays = RealRays(x=0.1, y=0.1, z=-1.0, L=0.0, M=0.0, N=1.0, intensity=1.0, wavelength=0.55)
    CompiledTrace(surfaces, np.array([0.55]), keeps_light=True).trace(
        rays, np.zeros(1, dtype=np.int64)
    )


def _is_plain(surface: Surface, or_seen_through: bool = False) -> bool:
    """Whether ``_trace_plain`` traces this surface exactly as its own ``trace`` does: with
    ``or_seen_through`` also one whose rim is seen through, if it is centred on the axis."""
    geometry, model = surface.geometry, surface.interaction_model
    axes = geometry.cs
    rim_mm = plain_rim_radius_mm(surface.aperture)
    if rim_mm is None and or_seen_through and float(axes.x) == float(axes.y) == 0.0:
        rim_mm = _seen_through_radius_mm(surface)
    return (
        type(surface) is Surface
        and (type(geometry) is Plane or is_plain_conic(geometry))
        and axes.reference_cs is None
        and float(axes.rx) == float(axes.ry) == float(axes.rz) == 0.0
        and type(model) is RefractiveReflectiveModel
        and not model.is_reflective
        and model.coating is None
        and model.bsdf is None
        and rim_mm is not None
        and type(surface.material_pre.propagation_model) is HomogeneousPropagation
        and type(surface.material_post.propagation_model) is HomogeneousPropagation
    )


def _seen_through_radius_mm(surface: Surface) -> float | None:
    """The radius of a round rim that is seen through; None for any other."""
    seen_through = SeenThrough.on(surface.aperture)
    return None if seen_through is None else seen_through.plain_radius_mm


def _asphere_alone(surface: Surface) -> SurfaceGroup | None:
    """An even asphere as Optiland's own types, behind the surface in front of it (whose medium
    it needs), so that Optiland's compiled trace takes it; None for any other surface.

    RayCrafter's asphere differs only in giving no warning for a ray that misses, and its rim in
    being named after its nominal radius. Optiland's trace gives the bits of ``Surface.trace``,
    and falls back to that itself where it cannot.
    """
    rim_mm = plain_rim_radius_mm(surface.aperture)
    if type(surface) is not Surface or not is_quiet_asphere(surface.geometry) or rim_mm is None:
        return None
    if type(surface.interaction_model) is not RefractiveReflectiveModel:
        return None
    in_front, asphere = copy.copy(surface.previous_surface), copy.copy(surface)
    asphere.geometry = optiland_asphere(surface.geometry)
    asphere.aperture = None if rim_mm == NO_RIM_MM else RadialAperture(r_max=rim_mm)
    asphere.interaction_model = copy.copy(surface.interaction_model)
    asphere.interaction_model.parent_surface = asphere
    return SurfaceGroup([in_front, asphere])


def _plain_run(surfaces: Sequence[Surface], wavelengths_um: np.ndarray) -> _PlainRun:
    """The tables of some plain surfaces (``_is_plain``)."""
    shapes, stops = [], []
    for surface in surfaces:
        rim_mm = plain_rim_radius_mm(surface.aperture)
        stops.append(rim_mm is not None)
        if rim_mm is None:  # it still says which side of a sphere a ray meets
            rim_mm = _seen_through_radius_mm(surface)
        geometry, axes = surface.geometry, surface.geometry.cs
        is_plane = type(geometry) is Plane
        shapes.append(
            [
                float(axes.x),
                float(axes.y),
                float(axes.z),
                np.inf if is_plane else float(geometry.radius),
                1.0 if is_plane else 1.0 + float(geometry.k),
                rim_mm,
            ]
        )

    # A long design has a few media, each many times over: each is asked once.
    asked: dict[tuple[int, str], np.ndarray] = {}

    def by_field(media: list[BaseMaterial], name: str) -> np.ndarray:
        """The index ("n") or extinction ("k") of each medium at each wavelength."""
        for medium in media:
            if (id(medium), name) not in asked:
                values = getattr(medium, name)(wavelengths_um)
                asked[id(medium), name] = np.broadcast_to(values, wavelengths_um.shape)
        return np.array([asked[id(medium), name] for medium in media], dtype=np.float64)

    in_front = [surface.material_pre for surface in surfaces]

    return _PlainRun(
        kinds=np.array([PLANE if type(s.geometry) is Plane else CONIC for s in surfaces]),
        shapes=np.array(shapes, dtype=np.float64),
        before=by_field(in_front, "n"),
        behind=by_field([surface.material_post for surface in surfaces], "n"),
        # Beer's law, 4 pi k / wavelength, from 1/um to 1/mm.
        absorption=4.0 * np.pi * by_field(in_front, "k") / wavelengths_um * 1e3,
        stops=np.array(stops),
    )


@numba.njit(cache=True, error_model="numpy", nogil=True)
def _trace_plain(
    state, rows, kinds, shapes, before, behind, absorption, stops, keeps_light, records, first, end
) -> None:
    """Trace the rays from ``first`` to before ``end`` (each a column of ``state``: x, y, z, L, M,
    N, its light and, only if there are ``records`` to fill, its optical path; changed in place)
    through the surfaces of a ``_PlainRun``; its light only with ``keeps_light``."""
    keeps_records = records.size > 0
    for ray in range(first, end):
        x, y, z = state[0, ray], state[1, ray], state[2, ray]
        along_x, along_y, along_z = state[3, ray], state[4, ray], state[5, ray]
        light = state[6, ray]
        path = state[7, ray] if keeps_records else 0.0
        field = rows[ray]
        for number in range(kinds.size):
            vertex_x, vertex_y, vertex_z = shapes[number, 0], shapes[number, 1], shapes[number, 2]
            x, y, z = x - vertex_x, y - vertex_y, z - vertex_z
            if kinds[number] == PLANE:
                distance = -z / along_z
            else:
                radius, conic_plus_one = shapes[number, 3], shapes[number, 4]
                distance = _distance_to_conic(
                    x, y, z, along_x, along_y, along_z, radius, conic_plus_one, shapes[number, 5]
                )
            x, y, z = x + distance * along_x, y + distance * along_y, z + distance * along_z

            if keeps_light:
                if absorption[number, field] > 0.0 and light != 0.0:
                    light *= np.exp(-absorption[number, field] * distance)
                rim = shapes[number, 5]
                if stops[number] and rim < np.inf and not _inside(x, y, rim):
                    light = 0.0
            if keeps_records:
                path = path + distance * before[number, field]

            # The surface's normal, turned to the side the light goes on to.
            normal_x, normal_y, normal_z = 0.0, 0.0, 1.0
            if kinds[number] == CONIC:
                height_squared = x * x + y * y
                slope_scale = radius * np.sqrt(
                    1.0 - conic_plus_one * height_squared / (radius * radius)
                )
                slope_x, slope_y = x / slope_scale, y / slope_scale
                length = np.sqrt(slope_x * slope_x + slope_y * slope_y + 1.0)
                normal_x, normal_y, normal_z = slope_x / length, slope_y / length, -1.0 / length
            cosine = along_x * normal_x + along_y * normal_y + along_z * normal_z
            side = np.sign(cosine)
            normal_x, normal_y, normal_z = normal_x * side, normal_y * side, normal_z * side
            cosine = abs(cosine)

            # Snell's law; the root of a negative number (total internal reflection) is NaN.
            ratio = before[number, field] / behind[number, field]
            root = np.sqrt(1.0 - ratio * ratio * (1.0 - cosine * cosine))
            along_x = ratio * along_x + normal_x * root - ratio * normal_x * cosine
            along_y = ratio * along_y + normal_y * root - ratio * normal_y * cosine
            along_z = ratio * along_z + normal_z * root - ratio * normal_z * cosine
            x, y, z = x + vertex_x, y + vertex_y, z + vertex_z
            if keeps_records:
                records[number, 0, ray], records[number, 1, ray] = x, y
                records[number, 2, ray], records[number, 3, ray] = z, along_x
                records[number, 4, ray], records[number, 5, ray] = along_y, along_z
                records[number, 6, ray], records[number, 7, ray] = light, path
        state[0, ray], state[1, ray], state[2, ray] = x, y, z
        state[3, ray], state[4, ray], state[5, ray] = along_x, along_y, along_z
        state[6, ray] = light
        if keeps_records:
            state[7, ray] = path


@numba.njit(cache=True, error_model="numpy", nogil=True)
def _distance_to_conic(x, y, z, along_x, along_y, along_z, radius, conic_plus_one, rim):
    """How far a ray travels to a sphere or conic, in the surface's own axes; NaN for a miss.

    Which of the two places where a line meets the surface is taken is Optiland's choice
    (``optiland.backend._conic``: ahead of the ray, on the half with the vertex, inside the rim
    if one is), then ``optic_builder._ConicNearestVertexPlane``'s: a short way back to the place
    nearest the vertex plane, where a surface reaches past the next one's vertex.
    """
    turned_z = conic_plus_one * z
    height_squared = x * x + y * y
    across = along_x * along_x + along_y * along_y
    quadratic = across + conic_plus_one * (along_z * along_z)
    linear = 2.0 * (along_x * x + along_y * y + along_z * (turned_z - radius))
    constant = height_squared + z * (turned_z - 2.0 * radius)
    off_surface = abs(constant) > ROUNDOFF * (
        height_squared + abs(z) * (abs(turned_z) + 2.0 * abs(radius))
    )
    discriminant = linear * linear - 4.0 * quadratic * constant
    if not discriminant >= 0.0:
        return np.nan  # it misses (or is NaN already)
    root = np.sqrt(discriminant)
    stable = -0.5 * (linear + np.copysign(root, linear))
    has_first = quadratic != 0.0 and abs(quadratic) < np.inf
    has_second = stable != 0.0 and abs(stable) < np.inf
    first = stable / quadratic if has_first else stable
    second = constant / stable if has_second else constant
    has_first = has_first and abs(first) < np.inf
    has_second = has_second and abs(second) < np.inf
    if not (has_first or has_second):
        return np.nan
    first_z, second_z = z + first * along_z, z + second * along_z
    moved = second * second * (across + along_z * along_z) > (
        ROUNDOFF * ROUNDOFF * (height_squared + z * z)
    )
    first_valid = has_first and first > 0.0 and 1.0 - conic_plus_one * first_z / radius >= 0.0
    second_valid = (
        has_second
        and (off_surface or moved)
        and second > 0.0
        and 1.0 - conic_plus_one * second_z / radius >= 0.0
    )
    takes_second = second_valid or (
        not first_valid
        and (abs(second_z) if has_second else np.inf) < (abs(first_z) if has_first else np.inf)
    )
    if rim < np.inf:
        if second_valid and _inside(x + second * along_x, y + second * along_y, rim):
            takes_second = True
        elif first_valid and _inside(x + first * along_x, y + first * along_y, rim):
            takes_second = False
    distance = second if takes_second else first

    # ``_ConicNearestVertexPlane``: only a short way back is changed.
    behind_roundoff = ROUNDOFF * (height_squared + abs(z) * (2.0 * abs(radius)))
    if not abs(constant) > behind_roundoff:
        return distance
    # Its quadratic term is multiplied in another order, which a conic's last bit shows.
    quadratic = across + conic_plus_one * along_z * along_z
    root = np.sqrt(linear * linear - 4.0 * quadratic * constant)
    lower = (-linear - root) / (2.0 * quadratic)
    upper = (-linear + root) / (2.0 * quadratic)
    lower_z, upper_z = z + lower * along_z, z + upper * along_z
    lower_far = abs(lower_z) if 1.0 - conic_plus_one * lower_z / radius >= 0.0 else np.inf
    upper_far = abs(upper_z) if 1.0 - conic_plus_one * upper_z / radius >= 0.0 else np.inf
    nearest = upper if upper_far < lower_far else lower
    if abs(nearest) < np.inf and nearest < 0.0 and nearest < distance:
        return nearest
    return distance


@numba.njit(cache=True, error_model="numpy", nogil=True)
def _inside(x, y, rim):
    """Whether a point is inside a round rim of this radius."""
    return x * x + y * y <= rim * rim
