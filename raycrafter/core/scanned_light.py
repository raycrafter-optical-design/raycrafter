"""Light drawn straight up to a scanning mirror and turned there, as it is on a bench.

A scanning mirror is traced unfolded: a ray that met the turned face at P is recorded at P', the
mirror image of P in the face at rest (``scanner_optiland``). What comes after P' is right, but a
line drawn from the point before to P' is not the way the light came: a parallel beam seemed to
spread or narrow on its way to a mirror that is swung far. In the plane the mirror swings in, the
light's real way in and its way out meet in one point near the pivot, so the drawings turn the ray
there. Both lines are the traced ones. Only drawings use this; no result is worked out from it.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from raycrafter.core.analysis import RayPaths
from raycrafter.core.fold_mirrors import rim_points
from raycrafter.core.section_view import X_SECTION
from raycrafter.core.state import OpticalState, PlacedMirror

PARALLEL_SINE = 1e-3  # lines closer than this to parallel do not turn in this section


def drawn_light(state: OpticalState, field_paths: list[RayPaths], section: str) -> list[RayPaths]:
    """The fields' rays to draw in ``section`` (``section_view``), each turned where it meets a
    scanning mirror (module docstring); the paths themselves with no scanner."""
    mirrors = [
        (state.surface_range(index)[0], element)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror) and element.scan is not None
    ]
    if not mirrors:
        return field_paths
    return [_turned_at_mirrors(paths, mirrors, section) for paths in field_paths]


def _turned_at_mirrors(
    paths: RayPaths, mirrors: list[tuple[int, PlacedMirror]], section: str
) -> RayPaths:
    points = np.stack([paths.x, paths.y, paths.z], axis=-1).astype(float)  # row, ray, xyz
    drawn = [0, 2] if section == X_SECTION else [1, 2]
    for row, mirror in mirrors:
        if not 0 < row < len(points) - 1:
            continue
        rim = rim_points(mirror)
        quarter = len(rim) // 4
        normal = np.cross(rim[quarter] - rim[0], rim[2 * quarter] - rim[0])
        length = float(np.linalg.norm(normal))
        if length == 0.0:
            continue
        normal /= length
        before, recorded, after = points[row - 1], points[row], points[row + 1]
        off_face = (recorded - rim[0]) @ normal
        met = recorded - 2.0 * off_face[:, None] * normal  # P, on the turned face
        way_in = (met - before)[:, drawn]
        way_out = (after - recorded)[:, drawn]
        apart = (recorded - before)[:, drawn]
        lengths = np.linalg.norm(way_in, axis=1) * np.linalg.norm(way_out, axis=1)
        turn = way_in[:, 0] * way_out[:, 1] - way_in[:, 1] * way_out[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (apart[:, 0] * way_out[:, 1] - apart[:, 1] * way_out[:, 0]) / turn
            corner = before[:, drawn] + along[:, None] * way_in
        # Within the face's reach along the axis, or the lines hardly turn and cross elsewhere.
        near = np.abs(corner[:, 1] - mirror.z) <= np.ptp(rim[:, 2]) + 1e-9
        turned = near & (np.abs(turn) > PARALLEL_SINE * lengths)  # False for a NaN: a ray stopped
        for place, axis in enumerate(drawn):
            points[row, turned, axis] = corner[turned, place]
        stopped = np.isfinite(met).all(axis=1) & ~np.isfinite(after).all(axis=1)
        points[row, stopped] = met[stopped]  # off the mirror's edge: drawn as far as its face
    return replace(paths, x=points[..., 0], y=points[..., 1], z=points[..., 2])
