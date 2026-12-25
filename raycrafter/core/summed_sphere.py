"""The sphere the PSF, the Strehl ratio, the encircled energy and the MTF sum the light from (#558):
nearly always the exit pupil's, as the wavefront error's (``wavefront``), but where that lies close to
the focus and is no edge of the light, one through the last lens.
"""

from __future__ import annotations

import numpy as np
from optiland.optic import Optic

from raycrafter.core.cylinder_wavefront import meets_sphere
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.state import AnyField, ObjectPoint, OpticalState, PlacedLens
from raycrafter.core.stop import filled_stop, stop_radius_mm
from raycrafter.core.windows import is_window

# The first lens cuts the light that fills this share of its opening: the grid over the light ends
# up to 0.5 % inside its edge (``pupil_fit``).
FILLS_THE_OPENING = 0.97


def first_lens_landing(state: OpticalState, optic: Optic) -> list[tuple[np.ndarray, float]]:
    """For each surface of the first lens (or curved mirror), where the rays of the last trace of
    ``optic`` met it (x, y in mm; n x 2) and the half-width of its opening (mm). Read it before
    anything else is traced (an ideal lens's path correction is)."""
    index = next(n for n, each in enumerate(state.elements) if each is state.focusing_elements[0])
    element = state.elements[index]
    if isinstance(element, PlacedLens):
        openings = element.surface_semi_apertures_mm()
    else:
        openings = [stop_radius_mm(element)]
    first, _ = state.surface_range(index)
    surfaces = optic.surfaces.surfaces
    return [
        (np.column_stack([np.asarray(getattr(surfaces[n], axis), float) for axis in "xy"]), opening)
        for n, opening in enumerate(openings, first)
    ]


def first_lens_cuts(landing: list[tuple[np.ndarray, float]], rays: np.ndarray) -> bool:
    """True if the light fills the opening of a surface of the first lens (``first_lens_landing``),
    so that its rim is the light's edge. Object points send their chief rays through the middle of
    that lens, so the exit pupil is its image. ``rays``: the numbers of those that get through. The
    light's width is taken, not its distance from the axis, so a lens a tolerance has moved is
    judged as one in place."""
    return any(
        0.5 * float(np.ptp(points[rays], axis=0).max()) >= FILLS_THE_OPENING * opening
        for points, opening in landing
    )


def summed_radius_mm(
    state: OpticalState,
    light: AnyField,
    rays: tuple[np.ndarray, np.ndarray, np.ndarray],
    pupil_mm: float,
    chief_cosine: float,
    cut_at_pupil: bool = False,
) -> float:
    """The radius (mm) of the sphere about P that the PSF and the MTF sum the light from: the
    exit pupil's, unless the light is an object point's cone, not cut there (``cut_at_pupil``) and
    narrower at that pupil than where it leaves the last lens or curved mirror (not a window);
    then the one through the back of that.

    Fresnel's integral from any sphere gives the field at P if the rays give the light on that
    sphere, which near a focus they do not. The exit pupil is where the edge of a beam, or of a
    filled stop, is sharp, so the sum from it is right however near the focus it lies: the exact
    field agrees to 0.001 at 1.5 Fresnel zones, where a sum of plane waves puts the PSF up to 0.14
    of its peak off (0.6 mm beam, f = 100 mm, 15 mm out of focus). The cone of an object point has
    no edge there: it is given by its angle, and the pupil is only where the chief rays cross.
    Where the light is narrower there than at the last lens, the pupil is the nearer of the two to
    the focus. An AC254-050-A whose pupil is 1.4 mm from the focus had the Strehl ratio 0.011
    where 0.257 is exact 1 mm out of focus, at 2.3 Fresnel zones (#558), and 0.106 for 0.374 in
    focus at 7.8; from the lens it is right to 0.002. Plane waves are up to 0.015 off there: they
    put the cone's edge at infinity.

    If the rim of the first lens cuts the cone (``first_lens_cuts``) the pupil is that rim's image:
    a sharp edge, as a beam's. (A relay whose image of it is 25 mm beyond the focus: the PSF is
    0.089 of the peak off from the last lens, 0.001 from the pupil.) A window behind the last lens
    is no place to sum from: the cone is as narrow there as anywhere near the focus.

    A plane on which some ray misses its sphere is as good as on the pupil: the light there is
    no image, and the sum is given up (``PupilWave.misses_sphere``), as it is on either side,
    where the phases on so small a sphere are too steep for the rays. With a cylindrical lens
    plane waves are summed there, as the pupil is then laid out (``cylinder_wavefront``).

    Widths are compared, not distances to the image, so moving the image plane never changes the
    choice. Moving an element can: where the widths are equal both spheres are as far from
    the focus, D, and the defocus differs by at most twice the image's distance from focus
    over D (the Strehl ratio by 0.05 at 6 mm of 200, by nothing in focus).

    ``rays``: P, and the positions and directions of the rays that get through, where they meet
    the image. ``pupil_mm`` is the exit pupil's distance along the axis, and ``chief_cosine``
    the chief ray's direction cosine along it."""
    exit_radius_mm = pupil_mm / abs(chief_cosine)
    if has_cylinders(state) and not meets_sphere(*rays, exit_radius_mm):
        return float("inf")
    focusing = state.focusing_elements
    powered = [element for element in focusing if not is_window(element)] or focusing
    lens_mm = state.image_z - powered[-1].back_z
    if (
        not np.isfinite(pupil_mm)
        or lens_mm <= 0.0
        or not isinstance(light, ObjectPoint)
        or filled_stop(state) is not None
        or cut_at_pupil
    ):
        return exit_radius_mm
    _, positions, directions = rays
    slopes = directions[:, :2] / directions[:, 2:]
    at_pupil, at_lens = (
        rms_spread(positions[:, :2] - slopes * distance) for distance in (pupil_mm, lens_mm)
    )
    return exit_radius_mm if at_pupil >= at_lens else lens_mm / abs(chief_cosine)


def rms_spread(points: np.ndarray) -> float:
    """The RMS distance of points (n x 2) from their middle."""
    return float(np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1))))
