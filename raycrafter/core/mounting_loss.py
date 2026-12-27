"""How much worse a combination of lenses gets once its lenses are mounted a little off, to third
order (#593): a search over millions of combinations cannot build each one, and quality on paper
says little about quality as built.

**The idea.** A lens off the axis or tilted shifts the aberrations of its surfaces against each
other, so that what they cancelled among themselves no longer cancels. Each surface's share
depends on the angles at which the marginal and the chief ray meet it (``A``, ``B`` below, times
the index). A small error changes ``B`` alone, by the same amount for every field: the surface's
own by its tilt, and that of all surfaces behind it by the turn it gives the chief ray. To first
order in the error that gives coma over the whole field, and astigmatism and a tilted focus that
grow with the field (Thompson's nodal aberrations, from paraxial rays).

The errors of all lenses are independent, so their squares add. ``mounting_loss_waves`` is the RMS
wavefront error at full field that the mount's tolerances add on average. Not counted: errors of
spacing (focus, which each build corrects), of the lenses' own making, and higher orders.

It has no Qt code.
"""

from __future__ import annotations

import math

import numpy as np

from raycrafter.core.fast_trace import SHAPE_COVARIANCE, Light, _stack
from raycrafter.core.mount_presets import DEFAULT_MOUNT, MountPreset
from raycrafter.core.oriented_lenses import MAX_SURFACES, OrientedLenses

# Places in ``SHAPE_COVARIANCE``, and the variances over the disc of rho^3 cos with its tilt taken
# out and of rho^2 sin cos
ASTIGMATISM, FOCUS = 2, 3
COMA_VARIANCE, OBLIQUE_ASTIGMATISM_VARIANCE = 1.0 / 72.0, 1.0 / 24.0


def mounting_loss_waves(
    lenses: OrientedLenses,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    pupil_distance_mm: np.ndarray | float,
    light: Light,
    mount: MountPreset = DEFAULT_MOUNT,
    chunk: int = 20_000,
) -> np.ndarray:
    """The RMS wavefront error [n], in waves at the middle wavelength, that lenses off by up to
    the mount's tolerances add at full field, on average over builds.

    Parameters
    ----------
    lenses, combination, gaps_mm, pupil_distance_mm, light
        As for ``fast_trace.trace``.
    mount : MountPreset
        Its ``decentre_mm`` (in x and in y) and ``tilt_deg`` are the largest errors either way,
        all sizes up to them equally likely.
    chunk : int
        Combinations at a time, which bounds the memory.
    """
    total = len(combination)
    pupil_distance = np.broadcast_to(np.asarray(pupil_distance_mm, dtype=float), (total,))
    parts = [
        _loss(
            lenses, combination[start:][:chunk], gaps_mm[start:][:chunk],
            pupil_distance[start:][:chunk], light, mount,
        )
        for start in range(0, total, chunk)
    ]  # fmt: skip
    return np.concatenate(parts) if parts else np.zeros(0)


def _loss(
    lenses: OrientedLenses,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    pupil_distance_mm: np.ndarray,
    light: Light,
    mount: MountPreset,
) -> np.ndarray:
    count, lens_count = combination.shape
    curvatures, thicknesses, indices, _ = _stack(lenses, combination, gaps_mm)
    tan_field = math.tan(math.radians(light.field_deg))
    # The marginal ray and the chief ray of the full field
    height, angle = np.full(count, light.semi_diameter_mm), np.zeros(count)
    chief_height, chief_angle = pupil_distance_mm * tan_field, np.full(count, tan_field)
    index = np.ones(count)
    # What each error, of size 1, adds to the chief ray: per lens a decentre (mm), then a tilt
    # (radians, about its centre)
    shape = (count, 2 * lens_count)
    added_height, added_angle = np.zeros(shape), np.zeros(shape)
    coma, astigmatism, focus = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    from_centre = np.zeros(count)  # of the surface, along the axis
    with np.errstate(all="ignore"):
        for slot in range(curvatures.shape[1]):
            lens, surface = divmod(slot, MAX_SURFACES)
            if surface == 0:
                glass = thicknesses[:, slot : slot + MAX_SURFACES - 1]
                from_centre = -glass.sum(axis=1) / 2.0
            curvature, index_after = curvatures[:, slot], indices[:, slot, light.reference]
            refracts = index_after - index
            tilted = np.zeros(shape)  # the surface's normal at its vertex's old place
            tilted[:, 2 * lens] = curvature
            tilted[:, 2 * lens + 1] = 1.0 + curvature * from_centre
            incidence = index * (angle + height * curvature)  # A
            chief_incidence = index * (chief_angle + chief_height * curvature)  # B
            angle_after = (index * angle - refracts * curvature * height) / index_after
            chief_after = (index * chief_angle - refracts * curvature * chief_height) / index_after
            change = -height * (angle_after / index_after - angle / index)
            turned = added_angle + curvature[:, None] * added_height - tilted
            added_incidence = index[:, None] * turned
            bends = 1.0 / index_after - 1.0 / index
            invariant = incidence * chief_height - height * chief_incidence
            # The same of the field curvature. A tilted sphere is one moved across by tilt / c,
            # and the ray's height counts from there; times c, that holds for a flat face too
            added_petzval = bends[:, None] * (
                incidence[:, None] * tilted
                - curvature[:, None]
                * (incidence[:, None] * added_height - height[:, None] * added_incidence)
            )
            coma += (change * incidence)[:, None] * added_incidence / 2.0
            both = (change * chief_incidence)[:, None] * added_incidence
            astigmatism += both
            focus += both / 2.0 + invariant[:, None] * added_petzval / 2.0
            added_angle = (
                index[:, None] * added_angle
                - refracts[:, None] * (curvature[:, None] * added_height - tilted)
            ) / index_after[:, None]
            angle, chief_angle, index = angle_after, chief_after, index_after
            thickness = thicknesses[:, slot]
            height = height + thickness * angle
            chief_height = chief_height + thickness * chief_angle
            added_height = added_height + thickness[:, None] * added_angle
            from_centre = from_centre + thickness
        # An error in the plane of the field, and one across it: each lens has both
        in_plane = (
            astigmatism**2 * SHAPE_COVARIANCE[ASTIGMATISM, ASTIGMATISM]
            + 2.0 * astigmatism * focus * SHAPE_COVARIANCE[ASTIGMATISM, FOCUS]
            + focus**2 * SHAPE_COVARIANCE[FOCUS, FOCUS]
        )
        across = astigmatism**2 * OBLIQUE_ASTIGMATISM_VARIANCE
        square = 2.0 * coma**2 * COMA_VARIANCE + in_plane + across
        largest = np.tile([mount.decentre_mm, math.radians(mount.tilt_deg)], lens_count)
        # The mean square of an error that is anywhere up to its largest is a third of that's
        loss = np.sqrt((square * largest**2 / 3.0).sum(axis=1))
    loss = loss / light.wavelengths_mm[light.reference]
    return np.where(np.isfinite(loss), loss, 99.0)
