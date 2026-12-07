"""Where the light leaving the objective of a tissue phantom's collection path falls on a plane
behind it (2p_tissue_phantom #19; Zinter & Levene 2011, Fig. 5b).

``scattered_rays_at`` takes the rays that leave the objective's back aperture (OBA) for one
emitter depth, exactly the ones ``scattered_collection.phantom_objective_rays`` keeps (so a sweep
over planes or apertures at one depth costs no new Monte Carlo), carries each on in a straight
line to a plane, and reports:

- for each circular aperture diameter D, centred on the axis, the fraction of the flux leaving
  the objective that is inside it (``ApertureFraction``), with the standard error from the
  spread of the replicates. As a curve against D this is the radial cumulative of Fig. 5b;
- the paper's x-axis for it, the angle ``theta_f`` of ``aperture_theta_f_deg``;
- histograms of the rays' angle to the axis (after the OBA) and of their radius at the plane.

**The plane** is a z on the bench, or the front of a named (or numbered) element. It must be at
or behind the OBA. The rays travel straight: nothing between the OBA and the plane is traced
(a note names any element there), and the medium does not matter for a straight line. For the
paper's geometry (a fold mirror unfolded, a Ø38 aperture 58.45 mm behind the OBA) that is what
is wanted.

**Shares** are of the rays at the OBA, as ``PlaceArrival.fraction_of_oba`` is: geometric, with
no glass or coating loss. A ray with no forward direction after the OBA never reaches the plane
(it counts as outside every aperture and is left out of the histograms).

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core.back_aperture import clear_radius_mm
from raycrafter.core.collection import objective_element_index
from raycrafter.core.scattered_collection import (
    PHOTONS,
    REPLICATES,
    SEED,
    _mean_and_error,
    _with_objective,
    phantom_objective_rays,
    phantom_unavailable_reason,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom

HISTOGRAM_BINS = 60
# A plane this far in front of the OBA is taken as on it (mm)
ON_OBA_TOLERANCE_MM = 1.0e-6


@dataclass
class ApertureFraction:
    """The share of the flux leaving the objective that is inside one centred circle."""

    diameter_mm: float
    theta_f_deg: float  # the paper's angle for this diameter (NaN if it is not defined)
    fraction_of_oba: float
    standard_error: float  # from the spread of the replicates (NaN with one)


@dataclass
class Histogram:
    """The share of the flux leaving the objective in each bin (the replicates' mean).

    The bins start at 0 and end at the largest value found, so the shares add up to the share
    of the rays that reach the plane.
    """

    edges: np.ndarray  # n + 1 bin edges
    fraction_of_oba: np.ndarray  # n shares
    standard_error: np.ndarray  # n (NaN with one replicate)

    @property
    def centres(self) -> np.ndarray:
        """The middle of each bin."""
        return 0.5 * (self.edges[:-1] + self.edges[1:])


@dataclass
class RaysAtPlane:
    """The light leaving the objective, on a plane behind it (see the module's description).

    With nothing to give, ``apertures`` is empty and ``unavailable_reason`` says why.
    """

    depth_um: float
    plane: str = ""  # "z = 158.45 mm" or the element's name
    plane_z_mm: float = math.nan
    oba_z_mm: float = math.nan  # the objective's last surface
    distance_mm: float = math.nan  # from the OBA to the plane
    oba_radius_mm: float = math.nan  # of the back aperture (NaN if it has none)
    photons: int = 0  # emitted, all replicates together
    rays_at_oba: int = 0  # leaving the objective, all replicates together
    apertures: list[ApertureFraction] = field(default_factory=list)
    angle_histogram: Histogram | None = None  # ray angle to the axis, degrees
    radius_histogram: Histogram | None = None  # ray radius at the plane, mm
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""


def aperture_theta_f_deg(
    diameters_mm: Sequence[float] | np.ndarray, oba_radius_mm: float, distance_mm: float
) -> np.ndarray:
    """The paper's angle for an aperture of diameter D at ``distance_mm`` from the OBA (degrees).

    tan(theta_f) = (D / 2 - r_OBA) / distance: the angle to the axis of a ray that leaves the
    rim of the OBA (radius ``oba_radius_mm``) and reaches the rim of the aperture. Zinter and
    Levene use it as the axis of Fig. 5b; D = 23 mm and 38 mm at 58.45 mm give 2.89 and 10.14
    degrees for an OBA radius of 8.55 mm. NaN if ``distance_mm`` is not positive.
    """
    diameters = np.asarray(diameters_mm, dtype=float)
    if not distance_mm > 0:
        return np.full(diameters.shape, math.nan)
    return np.degrees(np.arctan((0.5 * diameters - oba_radius_mm) / distance_mm))


def plane_positions(
    rays: dict[str, np.ndarray], plane_z_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """Each ray carried straight to the plane: (radius there in mm, angle to the axis in
    degrees). The radius is NaN for a ray with no forward direction (N <= 0)."""
    z_direction = np.asarray(rays["N"], dtype=float)
    forward = z_direction > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        travel = np.where(
            forward, (plane_z_mm - np.asarray(rays["z"], dtype=float)) / z_direction, 0
        )
    x = np.asarray(rays["x"], dtype=float) + np.asarray(rays["L"], dtype=float) * travel
    y = np.asarray(rays["y"], dtype=float) + np.asarray(rays["M"], dtype=float) * travel
    radius = np.where(forward, np.hypot(x, y), math.nan)
    angle = np.degrees(np.arccos(np.clip(z_direction, -1.0, 1.0)))
    return radius, angle


def _histogram(values_by_replicate: list[np.ndarray], bins: int) -> Histogram:
    """The replicates' mean share of their rays in each of ``bins`` bins from 0 to the largest
    value of any of them. Each share is of all the rays of the replicate, so those with no
    value (NaN) are left out of the bins but not of the total."""
    largest = max(
        (float(np.nanmax(values)) for values in values_by_replicate if np.isfinite(values).any()),
        default=0.0,
    )
    edges = np.linspace(0.0, largest if largest > 0 else 1.0, bins + 1)
    shares = np.array(
        [
            np.histogram(values[np.isfinite(values)], edges)[0] / values.size
            for values in values_by_replicate
            if values.size
        ]
    ).reshape(-1, bins)
    if not shares.shape[0]:
        return Histogram(edges, np.zeros(bins), np.full(bins, np.nan))
    error = (
        shares.std(axis=0, ddof=1) / math.sqrt(shares.shape[0])
        if shares.shape[0] > 1
        else np.full(bins, np.nan)
    )
    return Histogram(edges, shares.mean(axis=0), error)


def plane_statistics(
    radius_mm_by_replicate: list[np.ndarray],
    angle_deg_by_replicate: list[np.ndarray],
    diameters_mm: Sequence[float],
    theta_f_deg: Sequence[float] | None = None,
    bins: int = HISTOGRAM_BINS,
) -> tuple[list[ApertureFraction], Histogram, Histogram]:
    """The fractions through each aperture and the two histograms, from each replicate's rays
    (their radius at the plane and angle to the axis, one entry per ray leaving the objective).

    The standard error of a fraction is that of the replicates' fractions (NaN with one)."""
    apertures = []
    for number, diameter in enumerate(diameters_mm):
        shares = [
            float(np.count_nonzero(radius <= 0.5 * diameter)) / radius.size
            if radius.size
            else math.nan
            for radius in radius_mm_by_replicate
        ]
        fraction, error = _mean_and_error(shares)
        theta_f = math.nan if theta_f_deg is None else float(theta_f_deg[number])
        apertures.append(ApertureFraction(float(diameter), theta_f, fraction, error))
    return (
        apertures,
        _histogram(angle_deg_by_replicate, bins),
        _histogram(radius_mm_by_replicate, bins),
    )


def oba_radius_mm(state: OpticalState) -> float | None:
    """The radius of the objective's back aperture: the clear radius of its last surface (an
    aperture's own); None for an open aperture marking a plane, which has none."""
    element = state.elements[objective_element_index(state)]
    return clear_radius_mm(element, max(element.surface_count - 1, 0))


def _plane(
    state: OpticalState, oba_z_mm: float, z_mm: float | None, element: int | str | None
) -> tuple[float, str]:
    """The plane's z on the bench and what to call it; ValueError if it is not given once or
    is in front of the OBA."""
    if (z_mm is None) == (element is None):
        raise ValueError(
            "Give the plane once: a z (z_mm) or an element (element), not neither or both"
        )
    if element is None:
        assert z_mm is not None
        plane_z, name = float(z_mm), f"z = {float(z_mm):g} mm"
    elif isinstance(element, str):
        matches = [index for index, each in enumerate(state.elements) if each.name == element]
        if len(matches) != 1:
            raise ValueError(
                f"{len(matches)} elements are named {element!r}: give the element's index instead"
                if matches
                else f"There is no element named {element!r}"
            )
        plane_z, name = state.elements[matches[0]].z, f"front of {element} (element {matches[0]})"
    else:
        if not 0 <= element < len(state.elements):
            raise IndexError(f"There is no element {element}")
        each = state.elements[element]
        plane_z, name = each.z, f"front of {each.name} (element {element})"
    if plane_z < oba_z_mm - ON_OBA_TOLERANCE_MM:
        raise ValueError(
            f"The plane ({name}, z = {plane_z:g} mm) is in front of the objective's back "
            f"aperture (z = {oba_z_mm:g} mm)"
        )
    return plane_z, name


def scattered_rays_at(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    depth_um: float,
    *,
    z_mm: float | None = None,
    element: int | str | None = None,
    aperture_diameters_mm: Sequence[float] = (),
    photons: int = PHOTONS,
    replicates: int = REPLICATES,
    seed: int = SEED,
    oba_radius_mm_override: float | None = None,
    bins: int = HISTOGRAM_BINS,
) -> RaysAtPlane:
    """The light leaving the objective for an emitter at ``depth_um``, on a plane behind it
    (see the module's description).

    Parameters
    ----------
    state : OpticalState
        The design, as for ``scattered_collection.compute_scattered_collection``.
    phantom, emitter : TissuePhantom, Emitter
        The tissue and where in it the light starts; the emitter's depth is replaced by
        ``depth_um``.
    depth_um : float
        Depth of the emitter's top face.
    z_mm, element : float, int or str, optional
        The plane, given once: a z on the bench, or the front of an element (its index or its
        name). It must not be in front of the OBA.
    aperture_diameters_mm : sequence of float
        Diameters (mm) of the circles centred on the axis to give the fraction through.
    photons, replicates, seed
        The sampling, as for ``compute_scattered_collection``; the rays are the ones it keeps.
    oba_radius_mm_override : float, optional
        The radius of the OBA for ``theta_f``, if not the back aperture's (``oba_radius_mm``).
    bins : int
        Bins of each histogram.

    Raises
    ------
    ValueError
        If the plane is not given once, names no element or several, or is in front of the OBA.
    IndexError
        If the element index is out of range.
    """
    result = RaysAtPlane(float(depth_um))
    reason = phantom_unavailable_reason(state, phantom)
    if reason:
        result.unavailable_reason = reason
        return result
    marked = any(each.is_back_aperture for each in state.elements)
    state = _with_objective(state)
    last = objective_element_index(state)
    oba_z_mm = state.elements[last].back_z
    plane_z_mm, plane_name = _plane(state, oba_z_mm, z_mm, element)

    traced = phantom_objective_rays(
        state, phantom, replace(emitter, depth_um=float(depth_um)), photons, replicates, seed
    )
    positions = [plane_positions(each.leaving.rays, plane_z_mm) for each in traced]
    radii = [radius for radius, _angle in positions]
    angles = [angle for _radius, angle in positions]

    radius_of_oba = (
        oba_radius_mm_override if oba_radius_mm_override is not None else oba_radius_mm(state)
    )
    distance_mm = plane_z_mm - oba_z_mm
    theta_f = (
        None
        if radius_of_oba is None
        else aperture_theta_f_deg(aperture_diameters_mm, radius_of_oba, distance_mm)
    )
    result.apertures, result.angle_histogram, result.radius_histogram = plane_statistics(
        radii, angles, aperture_diameters_mm, theta_f, bins
    )
    result.plane, result.plane_z_mm = plane_name, plane_z_mm
    result.oba_z_mm, result.distance_mm = oba_z_mm, distance_mm
    result.oba_radius_mm = math.nan if radius_of_oba is None else float(radius_of_oba)
    result.photons = sum(each.emitted for each in traced)
    result.rays_at_oba = sum(each.at_back for each in traced)
    result.notes = _notes(state, last, plane_z_mm, marked, radius_of_oba, distance_mm, radii)
    return result


def _notes(
    state: OpticalState,
    last: int,
    plane_z_mm: float,
    marked: bool,
    radius_of_oba: float | None,
    distance_mm: float,
    radii: list[np.ndarray],
) -> list[str]:
    """What the shares assume."""
    notes = [
        f"Shares of the rays leaving the objective ({state.elements[last].name}), carried "
        "straight to the plane; geometric, with no glass, coating or Fresnel loss"
    ]
    if not marked:
        notes.append(
            "No back aperture is marked: the objective ends at the first element that is not a window"
        )
    between = [
        each.name
        for each in state.elements[last + 1 :]
        if each.z < plane_z_mm - ON_OBA_TOLERANCE_MM
    ]
    if between:
        notes.append(
            "Not traced, the rays go straight past: "
            + ", ".join(between)
            + " between the OBA and the plane"
        )
    if radius_of_oba is None:
        notes.append(
            "The back aperture has no size (an open aperture marking a plane), so theta_f is "
            "not defined: give oba_radius_mm_override"
        )
    elif not distance_mm > 0:
        notes.append("The plane is on the OBA, so theta_f is not defined")
    missing = sum(int(np.count_nonzero(np.isnan(radius))) for radius in radii)
    if missing:
        notes.append(
            f"{missing} rays have no forward direction after the OBA and never reach the plane"
        )
    return notes
