"""An independent trace of a written ``.zmx`` as it stands in space, rims included (#592).

It follows Zemax's documented rules in plain numpy: each surface at the end of the last one's
thickness along the local z; a coordinate break moves the axes and turns them about x, y and z (z,
y and x, before the move, with ``PARM 6`` set) and keeps the medium in front of it; a surface of
glass ``MIRROR`` reflects and leaves the light in that medium; ``CLAP``, ``SQAP`` and ``ELAP`` stop
the light outside them, in the surface's own x and y. Neither RayCrafter nor Optiland traces
anything here; only the index of each glass comes from the materials RayCrafter uses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core import fold_path
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.prescription import model_glass_of_line
from raycrafter.core.state import OpticalState

WAVELENGTH_UM = 0.85


@dataclass
class ZmxSurface:
    """One surface as the file's text gives it."""

    kind: str = "STANDARD"
    curvature: float = 0.0
    conic: float = 0.0
    thickness_mm: float = 0.0
    glass_words: list[str] | None = None
    aperture: tuple[str, float, float] | None = None
    parameters: dict[int, float] = field(default_factory=dict)

    @property
    def is_mirror(self) -> bool:
        return self.glass_words is not None and self.glass_words[1] == "MIRROR"


@dataclass
class TracedRays:
    """Rays at the image: places (mm) and directions in space, optical paths from where they were
    launched, and which got there through every rim."""

    points: np.ndarray
    directions: np.ndarray
    path_mm: np.ndarray
    arrived: np.ndarray


def read_surfaces(text: str) -> list[ZmxSurface]:
    """The file's surfaces, the object first."""
    surfaces: list[ZmxSurface] = []
    for line in text.splitlines():
        words = line.split()
        if line.startswith("SURF "):
            surfaces.append(ZmxSurface())
        if not surfaces or not words:
            continue
        surface = surfaces[-1]
        if words[0] == "TYPE":
            surface.kind = words[1]
        elif words[0] == "CURV":
            surface.curvature = float(words[1])
        elif words[0] == "CONI":
            surface.conic = float(words[1])
        elif words[0] == "DISZ":
            is_infinite = words[1].upper().startswith("INF")
            surface.thickness_mm = math.inf if is_infinite else float(words[1])
        elif words[0] == "GLAS":
            surface.glass_words = words
        elif words[0] == "PARM":
            surface.parameters[int(words[1])] = float(words[2])
        elif words[0] in ("CLAP", "SQAP", "ELAP"):
            surface.aperture = (words[0], float(words[1]), float(words[2]))
        else:
            assert words[0] not in ("OBDC", "SCBD", "PPAR", "PZUP"), line
    return surfaces


def index_of(surface: ZmxSurface, index_in_front: float) -> float:
    """The index behind a surface."""
    if surface.is_mirror:
        return index_in_front
    if surface.glass_words is None:
        return 1.0
    name = model_glass_of_line(" ".join(surface.glass_words)) or surface.glass_words[1]
    return float(np.ravel(glass(name).n(WAVELENGTH_UM))[0])


def turned_about(axis: int, angle_deg: float) -> np.ndarray:
    """The rotation about x, y or z (0, 1, 2) by the right-hand rule."""
    cosine, sine = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    first, second = (axis + 1) % 3, (axis + 2) % 3
    turn = np.eye(3)
    turn[first, first] = turn[second, second] = cosine
    turn[second, first], turn[first, second] = sine, -sine
    return turn


def places_in_space(surfaces: list[ZmxSurface], start_z_mm: float) -> list[tuple]:
    """The vertex and axes (as columns) of each surface behind the object in space, surface 1 at
    ``start_z_mm`` on the z axis; those of a coordinate break are the ones it leaves."""
    vertex, axes = np.array([0.0, 0.0, start_z_mm]), np.eye(3)
    places = []
    for surface in surfaces[1:]:
        if surface.kind == "COORDBRK":
            given = surface.parameters
            move = np.array([given.get(1, 0.0), given.get(2, 0.0), 0.0])
            turns = [turned_about(number, given.get(number + 3, 0.0)) for number in range(3)]
            if given.get(6, 0.0):
                for turn in reversed(turns):
                    axes = axes @ turn
                vertex = vertex + axes @ move
            else:
                vertex = vertex + axes @ move
                for turn in turns:
                    axes = axes @ turn
        places.append((vertex, axes))
        vertex = vertex + surface.thickness_mm * axes[:, 2]
    return places


def traced_through_file(
    text: str, points: np.ndarray, directions: np.ndarray, start_z_mm: float
) -> TracedRays:
    """Rays from ``points`` on the plane of surface 1, which is at ``start_z_mm``, to the image."""
    surfaces = read_surfaces(text)
    places = places_in_space(surfaces, start_z_mm)
    points, directions = points.copy(), directions.copy()
    path_mm, arrived = np.zeros(len(points)), np.ones(len(points), dtype=bool)
    index = index_of(surfaces[0], 1.0)
    for surface, (vertex, axes) in zip(surfaces[1:], places):
        if surface.kind == "COORDBRK":
            continue
        assert surface.kind == "STANDARD", surface.kind
        local, heading = (points - vertex) @ axes, directions @ axes
        # The surface is c (x^2 + y^2 + (1 + k) z^2) = 2 z; of the two crossings the one near its
        # vertex plane, from the root that stays finite as c goes to 0
        curvature, stretch = surface.curvature, np.array([1.0, 1.0, 1.0 + surface.conic])
        to_plane = -local[:, 2] / heading[:, 2]
        local = local + to_plane[:, None] * heading
        a = curvature * np.sum(stretch * heading**2, axis=1)
        b = curvature * np.sum(stretch * local * heading, axis=1) - heading[:, 2]
        c = curvature * np.sum(stretch * local**2, axis=1)
        with np.errstate(invalid="ignore"):  # NaN for a ray that misses the surface
            to_surface = c / (-b + np.copysign(np.sqrt(b * b - a * c), -b))
        local = local + to_surface[:, None] * heading
        path_mm = path_mm + index * (to_plane + to_surface)
        arrived &= _within(surface.aperture, local[:, 0], local[:, 1])
        normal = np.array([0.0, 0.0, 1.0]) - curvature * stretch * local
        normal = normal / np.linalg.norm(normal, axis=1)[:, None]
        cosine = np.sum(normal * heading, axis=1)
        normal, cosine = normal * np.sign(cosine)[:, None], np.abs(cosine)
        if surface is surfaces[-1]:  # the image, in the medium in front of it
            points = vertex + local @ axes.T
            break
        if surface.is_mirror:
            heading = heading - 2.0 * cosine[:, None] * normal
        else:
            behind = index_of(surface, index)
            ratio = index / behind
            with np.errstate(invalid="ignore"):  # NaN for one that is totally reflected
                bent = np.sqrt(1.0 - ratio**2 * (1.0 - cosine**2)) - ratio * cosine
            heading = ratio * heading + bent[:, None] * normal
            index = behind
        points, directions = vertex + local @ axes.T, heading @ axes.T
    return TracedRays(points, directions, path_mm, arrived & np.isfinite(path_mm))


def _within(aperture: tuple[str, float, float] | None, x: np.ndarray, y: np.ndarray):
    if aperture is None:
        return np.ones(len(x), dtype=bool)
    name, first, second = aperture
    if name == "SQAP":
        return (np.abs(x) <= first) & (np.abs(y) <= second)
    if name == "ELAP":
        return (x / first) ** 2 + (y / second) ** 2 <= 1.0
    return (np.hypot(x, y) >= first) & (np.hypot(x, y) <= second)


def traced_through_bench(
    state: OpticalState, points: np.ndarray, directions: np.ndarray, start_z_mm: float
) -> TracedRays:
    """The same rays, from the plane at ``start_z_mm``, through RayCrafter's own system with its rims, put in
    space by ``fold_path``."""
    from optiland.rays import RealRays

    def through(rims: bool):
        optic = build_optic(state)
        if not rims:
            for surface in optic.surfaces:
                surface.aperture = None
        ones = np.ones(len(points))
        start_z = float(list(optic.surfaces)[-1].geometry.cs.z) - state.image_z + start_z_mm
        rays = RealRays(*points.T[:2].copy(), start_z * ones, *directions.T.copy(), ones, ones)
        rays.w = WAVELENGTH_UM * ones
        optic.surfaces.trace(rays)
        return rays

    with_rims = through(rims=True)
    arrived = (np.asarray(with_rims.i) > 0.0) & np.isfinite(with_rims.opd)
    rays = through(rims=False)
    legs = fold_path.legs(state)
    leg = len(legs) - 1
    landed = fold_path.to_space(legs, np.asarray(rays.x), np.asarray(rays.y), state.image_z, leg)
    heading = fold_path.directions_to_space(legs, rays.L, rays.M, rays.N, leg)
    return TracedRays(
        np.column_stack(landed), np.column_stack(heading), np.asarray(rays.opd), arrived
    )
