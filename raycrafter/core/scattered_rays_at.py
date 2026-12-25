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
- histograms of the rays' angle to the axis (after the OBA) and of their radius at the plane,
  on fixed bins (0 to 90 degrees in 1 degree steps; 0 to the larger of the largest aperture's
  radius and the OBA's, in ``HISTOGRAM_BINS`` steps), so those of two depths or planes can be
  overlaid; ``angle_edges_deg`` and ``radius_edges_mm`` give others. A ray beyond the last edge
  is in no bin.

**The plane** is a z on the bench, or the front of a named (or numbered) element. It must be at
or behind the OBA. The rays travel straight: nothing between the OBA and the plane is traced
(a note names any element there), and the medium does not matter for a straight line. For the
paper's geometry (a fold mirror unfolded, a Ø38 aperture 58.45 mm behind the OBA) that is what
is wanted. The front of an element is its ``z``: for a fold mirror or a dichroic, its centre
on the axis, not where the rays meet the tilted face.

**Shares** are of the rays at the OBA, as ``PlaceArrival.fraction_of_oba`` is: geometric, with
no glass or coating loss. A ray with no forward direction after the OBA never reaches the plane
(it counts as outside every aperture and is left out of both histograms, but not of the total).
A replicate with no rays at the OBA makes the fractions and the histograms NaN, as for
``PlaceArrival``, and a note names it.

**The OBA radius** for theta_f is the clear radius of the objective's last surface: for an
aperture marked as the back aperture, its own (8.55 mm for Ø17.1, as in the paper). For a lens it
is the lens's mechanical clear radius, not the pupil's: give ``oba_radius_mm_override``.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core.back_aperture import clear_radius_mm, clear_rectangle_half_sides_mm
from raycrafter.core.collection import objective_element_index
from raycrafter.core.scattered_collection import (
    PHOTONS,
    REPLICATES,
    SEED,
    _mean_and_error,
    _with_objective,
    phantom_objective_rays,
    phantom_unavailable_reason,
    photons_per_replicate,
)
from raycrafter.core.state import OpticalState, PlacedAperture
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom

HISTOGRAM_BINS = 60  # of the default radius histogram
ANGLE_RANGE_DEG = 90.0  # the default angle histogram: 1 degree bins
DEFAULT_RADIUS_RANGE_MM = 25.0  # of the default radius histogram with no aperture or OBA radius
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

    The shares add up to the share of the rays that reach the plane within the last edge.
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
    diameters_mm: Sequence[float] | np.ndarray,
    back_aperture_radius_mm: float,
    distance_mm: float,
) -> np.ndarray:
    """The paper's angle for an aperture of diameter D at ``distance_mm`` from the OBA (degrees).

    tan(theta_f) = (D / 2 - r_OBA) / distance: the angle to the axis of a ray that leaves the
    rim of the OBA (radius ``back_aperture_radius_mm``) and reaches the rim of the aperture. Zinter and
    Levene use it as the axis of Fig. 5b; D = 23 mm and 38 mm at 58.45 mm give 2.89 and 10.14
    degrees for an OBA radius of 8.55 mm. NaN if ``distance_mm`` is not positive.
    """
    diameters = np.asarray(diameters_mm, dtype=float)
    if not distance_mm > 0:
        return np.full(diameters.shape, math.nan)
    return np.degrees(np.arctan((0.5 * diameters - back_aperture_radius_mm) / distance_mm))


def plane_positions(
    rays: dict[str, np.ndarray], plane_z_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """Each ray carried straight to the plane: (radius there in mm, angle to the axis in
    degrees). Both are NaN for a ray with no forward direction (N <= 0)."""
    z_direction = np.asarray(rays["N"], dtype=float)
    forward = z_direction > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        travel = np.where(
            forward, (plane_z_mm - np.asarray(rays["z"], dtype=float)) / z_direction, 0
        )
    x = np.asarray(rays["x"], dtype=float) + np.asarray(rays["L"], dtype=float) * travel
    y = np.asarray(rays["y"], dtype=float) + np.asarray(rays["M"], dtype=float) * travel
    radius = np.where(forward, np.hypot(x, y), math.nan)
    angle = np.where(forward, np.degrees(np.arccos(np.clip(z_direction, -1.0, 1.0))), math.nan)
    return radius, angle


def _histogram(values_by_replicate: list[np.ndarray], edges: np.ndarray) -> Histogram:
    """The replicates' mean share of their rays in each bin. Each share is of all the rays of
    the replicate, so those with no value (NaN) or beyond the last edge are left out of the bins
    but not of the total. A replicate with no rays makes every bin NaN."""
    shares = np.array(
        [
            np.histogram(values[np.isfinite(values)], edges)[0] / values.size
            if values.size
            else np.full(edges.size - 1, math.nan)
            for values in values_by_replicate
        ]
    )
    error = (
        shares.std(axis=0, ddof=1) / math.sqrt(shares.shape[0])
        if shares.shape[0] > 1
        else np.full(edges.size - 1, math.nan)
    )
    return Histogram(edges, shares.mean(axis=0), error)


def default_radius_edges_mm(
    diameters_mm: Sequence[float], back_aperture_radius_mm: float | None
) -> np.ndarray:
    """The radius histogram's bins when none are given: ``HISTOGRAM_BINS`` from 0 to the larger of
    the largest aperture's radius and the OBA's (``DEFAULT_RADIUS_RANGE_MM`` with neither). They
    depend on the arguments, not on the rays, so equal arguments give equal bins."""
    top = max(
        [0.5 * float(each) for each in diameters_mm]
        + ([] if back_aperture_radius_mm is None else [float(back_aperture_radius_mm)])
        + [0.0]
    )
    return np.linspace(0.0, top if top > 0 else DEFAULT_RADIUS_RANGE_MM, HISTOGRAM_BINS + 1)


def _checked_edges(edges: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(edges, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.all(np.diff(values) > 0):
        raise ValueError(f"{name} must be at least two increasing values")
    return values


def plane_statistics(
    radius_mm_by_replicate: list[np.ndarray],
    angle_deg_by_replicate: list[np.ndarray],
    diameters_mm: Sequence[float],
    theta_f_deg: Sequence[float] | None = None,
    angle_edges_deg: Sequence[float] | None = None,
    radius_edges_mm: Sequence[float] | None = None,
) -> tuple[list[ApertureFraction], Histogram, Histogram]:
    """The fractions through each aperture and the two histograms, from each replicate's rays
    (their radius at the plane and angle to the axis, one entry per ray leaving the objective).

    A fraction pools the replicates; its standard error is that of the replicates' fractions (NaN with one). The
    edges are the default ones (``ANGLE_RANGE_DEG``, ``default_radius_edges_mm``) if not given."""
    angle_edges = (
        np.linspace(0.0, ANGLE_RANGE_DEG, int(ANGLE_RANGE_DEG) + 1)
        if angle_edges_deg is None
        else _checked_edges(angle_edges_deg, "angle_edges_deg")
    )
    radius_edges = (
        default_radius_edges_mm(diameters_mm, None)
        if radius_edges_mm is None
        else _checked_edges(radius_edges_mm, "radius_edges_mm")
    )
    apertures = []
    for number, diameter in enumerate(diameters_mm):
        shares = [
            float(np.count_nonzero(radius <= 0.5 * diameter)) / radius.size
            if radius.size
            else math.nan
            for radius in radius_mm_by_replicate
        ]
        inside = sum(
            int(np.count_nonzero(radius <= 0.5 * diameter)) for radius in radius_mm_by_replicate
        )
        total = sum(radius.size for radius in radius_mm_by_replicate)
        # Pooled over the replicates (as ``scattered_collection``'s shares); the error is theirs
        fraction = inside / total if total and not np.isnan(shares).any() else math.nan
        error = _mean_and_error(shares)[1]
        theta_f = math.nan if theta_f_deg is None else float(theta_f_deg[number])
        apertures.append(ApertureFraction(float(diameter), theta_f, fraction, error))
    return (
        apertures,
        _histogram(angle_deg_by_replicate, angle_edges),
        _histogram(radius_mm_by_replicate, radius_edges),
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
    angle_edges_deg: Sequence[float] | None = None,
    radius_edges_mm: Sequence[float] | None = None,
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
        The radius of the OBA for ``theta_f``, if not the back aperture's (``oba_radius_mm``): the
        clear radius of a lens is not its pupil's, so give the pupil's for a lens.
    angle_edges_deg, radius_edges_mm : sequence of float, optional
        The histograms' bin edges (increasing), to overlay those of other depths or planes;
        else the fixed ones of ``plane_statistics`` and ``default_radius_edges_mm``.

    Raises
    ------
    ValueError
        If the plane is not given once, names no element or several, or is in front of the OBA;
        if a diameter is not a positive number, ``photons`` or ``replicates`` is below 1, or
        bin edges are not increasing.
    IndexError
        If the element index is out of range.
    """
    diameters = np.asarray(aperture_diameters_mm, dtype=float)
    if diameters.ndim != 1 or not np.all(np.isfinite(diameters) & (diameters > 0)):
        raise ValueError("aperture_diameters_mm must be positive numbers (mm)")
    photons_per_replicate(photons, replicates)  # refuses fewer than 1 of either
    angle_edges = (
        None if angle_edges_deg is None else _checked_edges(angle_edges_deg, "angle_edges_deg")
    )
    radius_edges = (
        None if radius_edges_mm is None else _checked_edges(radius_edges_mm, "radius_edges_mm")
    )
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
    if radius_edges is None:
        radius_edges = default_radius_edges_mm(diameters, radius_of_oba)
    result.apertures, result.angle_histogram, result.radius_histogram = plane_statistics(
        radii, angles, diameters, theta_f, angle_edges, radius_edges
    )
    result.plane, result.plane_z_mm = plane_name, plane_z_mm
    result.oba_z_mm, result.distance_mm = oba_z_mm, distance_mm
    result.oba_radius_mm = math.nan if radius_of_oba is None else float(radius_of_oba)
    result.photons = sum(each.emitted for each in traced)
    result.rays_at_oba = sum(each.at_back for each in traced)
    result.notes = _notes(
        state, last, plane_z_mm, marked, (radius_of_oba, oba_radius_mm_override), distance_mm, radii
    )
    return result


def _notes(
    state: OpticalState,
    last: int,
    plane_z_mm: float,
    marked: bool,
    oba_radius: tuple[float | None, float | None],  # used, and given by the caller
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
    radius_of_oba, given = oba_radius
    if given is None and not isinstance(state.elements[last], PlacedAperture):
        notes.append(
            "theta_f uses the clear radius of the objective's last surface, not its pupil's "
            "radius: give oba_radius_mm_override for the pupil's"
        )
    if given is None and clear_rectangle_half_sides_mm(state.elements[last]) is not None:
        notes.append(
            f"The back aperture is rectangular: theta_f takes it as a circle of radius "
            f"{radius_of_oba:g} mm"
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
    empty = [str(number) for number, radius in enumerate(radii) if not radius.size]
    if empty:
        notes.append(
            f"No ray leaves the objective in replicate {', '.join(empty)}: the fractions and "
            "histograms are NaN. Use more photons or fewer replicates"
        )
    return notes
