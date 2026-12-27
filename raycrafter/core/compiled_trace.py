"""Rays traced by compiled code where only the places they end at are wanted (``CompiledTrace``).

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

What is not worked out is the optical path, and nothing is recorded on the surfaces. The light a
ray carries is what tells whether it gets through (``field_launch.transmitted``): a rim takes it
to zero, as in Optiland, and what glass absorbs is the same to rounding.
It has no Qt code.
"""

from __future__ import annotations

import copy
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numba
import numpy as np
from numba.core import event
from optiland.geometries import Plane
from optiland.interactions.refractive_reflective_model import RefractiveReflectiveModel
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.propagation.homogeneous import HomogeneousPropagation
from optiland.rays import RealRays
from optiland.surfaces.object_surface import ObjectSurface
from optiland.surfaces.standard_surface import Surface
from optiland.surfaces.surface_group import SurfaceGroup

from raycrafter.core.optic_apertures import plain_rim_radius_mm
from raycrafter.core.optic_builder import (
    is_plain_conic,
    is_quiet_asphere,
    optiland_asphere,
    use_raycrafter_geometry,
)

PLANE, CONIC = 0, 1  # the kinds of surface ``_trace_plain`` traces
NO_RIM_MM = np.inf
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
                state = np.stack(
                    [np.asarray(getattr(rays, name), dtype=np.float64) for name in "xyzLMNi"]
                )
                _trace_plain(
                    state,
                    rows,
                    stage.kinds,
                    stage.shapes,
                    stage.before,
                    stage.behind,
                    stage.absorption,
                    self.keeps_light,
                )
                for name, values in zip("xyzLMNi", state):
                    setattr(rays, name, values)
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


def _is_plain(surface: Surface) -> bool:
    """Whether ``_trace_plain`` traces this surface exactly as its own ``trace`` does."""
    geometry, model = surface.geometry, surface.interaction_model
    axes = geometry.cs
    return (
        type(surface) is Surface
        and (type(geometry) is Plane or is_plain_conic(geometry))
        and axes.reference_cs is None
        and float(axes.rx) == float(axes.ry) == float(axes.rz) == 0.0
        and type(model) is RefractiveReflectiveModel
        and not model.is_reflective
        and model.coating is None
        and model.bsdf is None
        and plain_rim_radius_mm(surface.aperture) is not None
        and type(surface.material_pre.propagation_model) is HomogeneousPropagation
        and type(surface.material_post.propagation_model) is HomogeneousPropagation
    )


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
    shapes = []
    for surface in surfaces:
        geometry, axes = surface.geometry, surface.geometry.cs
        is_plane = type(geometry) is Plane
        shapes.append(
            [
                float(axes.x),
                float(axes.y),
                float(axes.z),
                np.inf if is_plane else float(geometry.radius),
                1.0 if is_plane else 1.0 + float(geometry.k),
                plain_rim_radius_mm(surface.aperture),
            ]
        )

    def by_field(values: list) -> np.ndarray:
        return np.array(
            [np.broadcast_to(each, wavelengths_um.shape) for each in values], dtype=np.float64
        )

    in_front = [surface.material_pre for surface in surfaces]
    extinction = by_field([medium.k(wavelengths_um) for medium in in_front])

    return _PlainRun(
        kinds=np.array([PLANE if type(s.geometry) is Plane else CONIC for s in surfaces]),
        shapes=np.array(shapes, dtype=np.float64),
        before=by_field([medium.n(wavelengths_um) for medium in in_front]),
        behind=by_field([surface.material_post.n(wavelengths_um) for surface in surfaces]),
        # Beer's law, 4 pi k / wavelength, from 1/um to 1/mm.
        absorption=4.0 * np.pi * extinction / wavelengths_um * 1e3,
    )


@numba.njit(cache=True, error_model="numpy", nogil=True)
def _trace_plain(state, rows, kinds, shapes, before, behind, absorption, keeps_light) -> None:
    """Trace each ray (a column of ``state``: x, y, z, L, M, N and its light, changed in place)
    through the surfaces of a ``_PlainRun``; its light only with ``keeps_light``."""
    for ray in range(state.shape[1]):
        x, y, z = state[0, ray], state[1, ray], state[2, ray]
        along_x, along_y, along_z = state[3, ray], state[4, ray], state[5, ray]
        light = state[6, ray]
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
                if rim < np.inf and not _inside(x, y, rim):
                    light = 0.0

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
        state[0, ray], state[1, ray], state[2, ray] = x, y, z
        state[3, ray], state[4, ray], state[5, ray] = along_x, along_y, along_z
        state[6, ray] = light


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
