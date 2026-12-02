"""WORKAROUND: the optical path through an ideal (paraxial) lens, for the wavefront.

Optiland issue: https://github.com/optiland/optiland/issues/1248 (see ``optiland_fix.md``).
Delete this module, and its one use in ``wavefront.trace_wavefronts``, once a release
computes the path rightly.

Optiland bends rays through an ideal lens correctly, but adds the path
f - sqrt(x^2 + y^2 + f^2), which depends only on where a ray crosses the lens. That is right
only for light coming from, or going to, the point on the axis one focal length away: off the
axis the wavefront comes out many waves wrong.

An ideal lens turns a spherical wave (or a plane one) into another. With (a, V) the slopes of
the rays reaching it, dx/dz = a_x + V x and dy/dz = a_y + V y, the path across the plane of
the lens of such a wave, from its value at the middle, is

    W(a, V; x, y) = (V (x^2 + y^2) + 2 (a_x x + a_y y))
                    / (sqrt((a_x + V x)^2 + (a_y + V y)^2 + 1) + sqrt(a_x^2 + a_y^2 + 1)),

which also holds for a plane wave (V = 0). The lens leaves with slopes (a, V - 1/f), so the
path it must add is W(a, V - 1/f) - W(a, V).

In media (#188), of index n in front of the lens and n' behind it, Optiland bends the rays by
the lens's power in air, in optical slopes: n' (slope after) = n (slope before) - (x, y) / f.
The wave leaves with (n a / n', (n V - 1/f) / n'), and the path the lens must add is
n' W(n a / n', (n V - 1/f) / n') - n W(a, V). Optiland still adds its formula for air. This
is exact for light from or to any point,
near or far, on or off the axis, and to first order in the aberrations of light that is not
quite spherical; (a, V) are fitted to the rays of each field. On the axis with parallel light
it is Optiland's own formula.

The correction is worked out from the traced rays, so Optiland itself is not changed. Only
RayCrafter's wavefront uses it; the MTF, which Optiland computes, is still wrong off axis.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np
from optiland.optic import Optic

from raycrafter.core.state import OpticalState, PlacedLens


def ideal_lens_surfaces(state: OpticalState) -> list[tuple[int, float]]:
    """(surface number, focal length in mm) of every ideal lens of the design."""
    return [
        (state.surface_range(index)[0], element.paraxial_focal_length_mm)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens) and element.paraxial_focal_length_mm is not None
    ]


def spherical_wave_path(
    a_x: float, a_y: float, vergence: float, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """W of the module docstring: the path (mm) of a wave across the plane of a lens at
    (x, y), from its value at the middle. ``vergence`` is 1/mm, positive diverging."""
    squared = x**2 + y**2
    at_point = np.sqrt((a_x + vergence * x) ** 2 + (a_y + vergence * y) ** 2 + 1.0)
    at_middle = np.sqrt(a_x**2 + a_y**2 + 1.0)
    return (vergence * squared + 2.0 * (a_x * x + a_y * y)) / (at_point + at_middle)


def path_correction(
    state: OpticalState,
    optic: Optic,
    groups: list[slice],
    arrived: np.ndarray,
    wavelengths_nm: list[float] | None = None,
) -> np.ndarray:
    """What to add (mm) to each ray's optical path, from the most recent trace of ``optic``.

    Parameters
    ----------
    state : OpticalState
        The bench ``optic`` was built from.
    optic : optiland.optic.Optic
        Its surfaces hold where every ray of the trace crossed them and which way it went.
    groups : list of slice
        The rays of each field: each is fitted as one wave.
    arrived : numpy.ndarray
        Boolean: the rays to fit to (those that get through).
    wavelengths_nm : list of float, optional
        Each group's wavelength, for the indices of the media either side of a lens; all in
        air if left out.

    Returns
    -------
    numpy.ndarray
        One value for each ray; zeros where there is no ideal lens.
    """
    correction = np.zeros(arrived.size)
    if wavelengths_nm is None:
        wavelengths_nm = [float("nan")] * len(groups)
    for surface, focal_length_mm in ideal_lens_surfaces(state):
        lens_surface = optic.surfaces.surfaces[surface]
        x = np.asarray(optic.surfaces.x[surface], dtype=float)
        y = np.asarray(optic.surfaces.y[surface], dtype=float)
        # The direction after the surface in front is the direction the ray arrives with.
        direction_z = np.asarray(optic.surfaces.N[surface - 1], dtype=float)
        slope_x = np.asarray(optic.surfaces.L[surface - 1], dtype=float) / direction_z
        slope_y = np.asarray(optic.surfaces.M[surface - 1], dtype=float) / direction_z
        optilands = focal_length_mm - np.sign(focal_length_mm) * np.sqrt(
            x**2 + y**2 + focal_length_mm**2
        )
        for rays, wavelength_nm in zip(groups, wavelengths_nm):
            fitted = arrived[rays] & np.isfinite(slope_x[rays]) & np.isfinite(x[rays])
            if fitted.sum() < 3:
                continue
            a_x, a_y, vergence = _fit_wave(
                x[rays][fitted], y[rays][fitted], slope_x[rays][fitted], slope_y[rays][fitted]
            )
            before, after = _indices(lens_surface, wavelength_nm)
            ratio = before / after
            needed = after * spherical_wave_path(
                ratio * a_x,
                ratio * a_y,
                (before * vergence - 1.0 / focal_length_mm) / after,
                x[rays],
                y[rays],
            ) - before * spherical_wave_path(a_x, a_y, vergence, x[rays], y[rays])
            correction[rays] += needed - optilands[rays]
    return np.where(np.isfinite(correction), correction, 0.0)


def _indices(surface, wavelength_nm: float) -> tuple[float, float]:
    """The refractive indices in front of and behind a surface (1, 1 for no wavelength)."""
    if not np.isfinite(wavelength_nm):
        return 1.0, 1.0
    wavelength_um = wavelength_nm * 1e-3
    before, after = (
        float(np.ravel(np.asarray(material.n(wavelength_um), dtype=float))[0])
        for material in (surface.material_pre, surface.material_post)
    )
    return before, after


def _fit_wave(
    x: np.ndarray, y: np.ndarray, slope_x: np.ndarray, slope_y: np.ndarray
) -> tuple[float, float, float]:
    """The (a_x, a_y, V) that best give the rays' slopes as a + V (x, y)."""
    spread_x, spread_y = x - x.mean(), y - y.mean()
    size = float(np.sum(spread_x**2 + spread_y**2))
    vergence = 0.0
    if size > 0.0:
        vergence = float(
            np.sum(spread_x * (slope_x - slope_x.mean()) + spread_y * (slope_y - slope_y.mean()))
            / size
        )
    return (
        float(slope_x.mean() - vergence * x.mean()),
        float(slope_y.mean() - vergence * y.mean()),
        vergence,
    )
