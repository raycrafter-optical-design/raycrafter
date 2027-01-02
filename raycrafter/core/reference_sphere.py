"""The sphere a wavefront error is measured on, centred on the chief ray's image, and a wave carried
to another image plane with it.

Moved with ``PupilWave.refocused``, a wave keeps the sphere round the old image: a ray ``s`` to the side
of it is off by about ``s^2 / 2 R`` at the new one, which is nothing near the focus but grew to half
the aberrations of a doublet whose plane stood 20 mm away (#646). ``carried`` measures the phases again
on the sphere round the new image, which gives what tracing to that plane would. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from raycrafter.core.pupil_wave import ChiefRay, PupilWave


def carried(wave: PupilWave, shift_mm: float) -> PupilWave:
    """A wave as it would be traced to a flat image plane ``shift_mm`` further along the axis, for
    its wavefront error and Strehl ratio; with its quadrature points, without what is for the MTF.

    Light against a plane wave (``PupilWave.against_plane_wave``) has no such sphere, and with a
    cylindrical lens the pupil is laid out on it: those are moved with ``PupilWave.refocused``."""
    chief = wave.chief
    if wave.tilt_in_pupil or wave.laid_on_sphere or chief is None or not shift_mm:
        return wave.refocused(shift_mm)
    step_mm = shift_mm / chief.cosine  # along the chief ray, which stays the reference
    if not np.isfinite(step_mm):
        return wave.refocused(shift_mm)
    moved_chief = replace(
        chief,
        point=chief.point + step_mm * chief.direction,
        radius_mm=chief.radius_mm + step_mm,
        summed_radius_mm=chief.summed_radius_mm + step_mm,
    )
    points = wave.quadrature
    return replace(
        _carried_rays(wave, chief, moved_chief, shift_mm),
        quadrature=None if points is None else _carried_rays(points, chief, moved_chief, shift_mm),
    )


def _carried_rays(wave: PupilWave, before: ChiefRay, after: ChiefRay, shift_mm: float) -> PupilWave:
    """The rays of ``carried``, of the grid or of the quadrature points."""
    index = wave.image_index
    sideways = np.column_stack([wave.cosine_l, wave.cosine_m]) / index
    along = np.sqrt(1.0 - np.sum(sideways**2, axis=1))
    directions = np.column_stack([sideways, along])
    positions = np.column_stack([wave.image_mm, np.full(along.size, before.point[2])])
    steps = shift_mm / along
    moved = positions + steps[:, None] * directions

    def phase_added(radius_mm: float, moved_radius_mm: float) -> np.ndarray:
        """The longer path to the plane, and from it back to the new sphere, not the old one."""
        return index * (
            steps
            - shift_mm / before.cosine
            + to_reference_sphere_mm(after.point, moved, directions, moved_radius_mm)
            - to_reference_sphere_mm(before.point, positions, directions, radius_mm)
        )

    wavelets = wave.wavelet_phase_mm
    if wavelets.size:
        wavelets = wavelets + phase_added(before.summed_radius_mm, after.summed_radius_mm)
    from_sphere = directions_from_sphere(after.point, moved, directions, after.summed_radius_mm)
    return replace(
        wave,
        chief=after,
        chief_point_mm=(float(after.point[0]), float(after.point[1])),
        phase_mm=wave.phase_mm + phase_added(before.radius_mm, after.radius_mm),
        wavelet_phase_mm=wavelets,
        wavelet_l=index * from_sphere[:, 0],
        wavelet_m=index * from_sphere[:, 1],
        image_mm=moved[:, :2],
    )


def to_reference_sphere_mm(
    point: np.ndarray, positions: np.ndarray, directions: np.ndarray, radius_mm: float
) -> np.ndarray:
    """How far (mm) each ray goes from where it meets the image plane to the reference sphere
    of the exit pupil, so that its phase is the optical path difference Zemax gives (#199).

    The sphere is centred on ``point``, the chief ray's image, and has ``radius_mm``: negative
    for a virtual exit pupil, behind the image (the sphere is then crossed after the plane). A
    ray ``s`` to the side of ``point`` meets a real pupil's sphere ``R - sqrt(R^2 - s^2)``
    further back than it would a plane across the ray through ``point``, about ``s^2 / 2 R``:
    a tenth of a wave for a 50 um spot with the pupil 40 mm away. The distance to that plane is
    the first term, so an infinite radius gives the plane waves.

    A ray whose line passes further than ``radius_mm`` from ``point`` never meets the sphere,
    which happens where the exit pupil is nearer the image plane than the light is wide (a pupil
    on the image plane, as for a relay that images its stop there, or a spot as big as the
    distance to the pupil). Zemax then adds nothing: the phase is the path to the image plane
    alone (#218; its OPD is that to 0.001 waves, ray by ray, on both of those designs, and
    equals this sphere's near crossing to 0.001 waves where the rays do meet it).
    """
    offset = point - positions
    along = np.sum(offset * directions, axis=1)
    if not np.isfinite(radius_mm):
        return along
    sideways_squared = np.sum(offset**2, axis=1) - along**2
    radius = abs(radius_mm)
    inside = sideways_squared < radius**2
    root = np.sqrt(np.where(inside, radius**2 - sideways_squared, 0.0))
    return np.where(inside, along + np.sign(radius_mm) * (radius - root), 0.0)


def directions_from_sphere(
    point: np.ndarray, positions: np.ndarray, directions: np.ndarray, radius_mm: float
) -> np.ndarray:
    """The unit vector along which each ray's wavelet travels to ``point`` from where the ray
    crosses the reference sphere of ``to_reference_sphere_mm`` (#198).

    The wavelet (Huygens) from a point of the sphere reaches the image around ``point`` as a
    plane wave along the line from that point to ``point``, whatever the direction the ray has
    there: the two differ by the ray's transverse aberration over the pupil distance, 1.6 mrad
    for a 60 um spot at 39 mm, 7 % of the beam's own half angle. The ray's own direction is
    kept for an infinite radius (a plane), a pupil on the image plane itself (radius 0), and for a
    ray that misses the sphere.
    """
    if not np.isfinite(radius_mm) or radius_mm == 0.0:
        return directions
    offset = point - positions
    along = np.sum(offset * directions, axis=1)
    sideways_squared = np.sum(offset**2, axis=1) - along**2
    radius = abs(radius_mm)
    inside = sideways_squared < radius**2
    root = np.sqrt(np.where(inside, radius**2 - sideways_squared, 0.0))
    crossing = positions + (along - np.sign(radius_mm) * root)[:, None] * directions
    toward = np.sign(radius_mm) * (point - crossing) / radius
    return np.where(inside[:, None], toward, directions)
