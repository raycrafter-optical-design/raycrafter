"""Where a tissue phantom's photons cross one surface of the design, as a density image.

The window's footprint diagram and Detector tab show these when the design has a phantom: the
photons of the phantom's Monte Carlo (``scattered_collection``), not the object points' rays,
so they change with the scattering length, the anisotropy and the emitter's depth.

``phantom_on_surface`` follows the photons of the default sampling (``PHOTONS`` over
``REPLICATES`` runs, the same as the other phantom analyses, so they share the kept Stage A runs
and rays at the OBA) to one surface of ``footprint_diagram.footprint_surfaces``:

- a surface behind the objective: the rays leaving the objective's back aperture (OBA), kept by
  ``scattered_collection.phantom_objective_rays``, traced on surface by surface;
- a surface of the objective or in front of it: the escaped photons launched as
  ``scattered_collection`` launches them and traced from the source plane;
- an open aperture (no surface): carried straight on from the surface before it.

As in the footprint diagram, every photon that reaches the surface counts, including those the
surface then cuts off (``inside`` says which are within its clear aperture). On the image plane
``delivered`` also says which land on the detector (or, with none, inside the image's clear
opening) within its acceptance NA, as ``collection`` counts the light delivered. Photons that
meet the housing of a named detector (``detector_parts``) never reach that plane. Shares are of
all the photons emitted (4 pi), geometric: no glass, coating or Fresnel loss at the design's
surfaces. A black box in the objective is traced as the surface it is; rays outside the beam
it was fitted to are not told apart here (``scattered_collection`` does that).

``density_image`` bins the photons on a square grid: each bin's share of the photons emitted.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from optiland.rays import RealRays

from raycrafter.core import detector as detector_module
from raycrafter.core.back_aperture import (
    clear_radius_mm,
    clear_rectangle_half_sides_mm,
    inside_opening,
)
from raycrafter.core.collection import _going, objective_last_surface
from raycrafter.core.detector_parts import clears_housing
from raycrafter.core.field_launch import (
    local_z,
)
from raycrafter.core.footprint_diagram import FootprintSurface
from raycrafter.core.image_surface import inside_image_aperture
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.scattered_collection import (
    PHOTONS,
    REPLICATES,
    SEED,
    _launched,
    _stage_a,
    _with_objective,
    phantom_objective_rays,
    phantom_unavailable_reason,
    photons_per_replicate,
    tissue_top,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom

# Bins across the square of ``density_image``: about sqrt(photons) / 2, so a bin holds a few
# photons where the light is, within these bounds
FEWEST_BINS = 21
MOST_BINS = 81
VIEW_MARGIN = 1.15  # the view reaches this far beyond the aperture or the photons' reach
REACH_PERCENTILE = 99.0  # the photons' reach: the radius within which this share of them land
DEFAULT_HALF_WIDTH_MM = 1.0  # the view with no aperture and no photons
MAX_VIEW_FACTOR = 2.0  # the view reaches at most this many aperture radii


@dataclass
class PhantomOnSurface:
    """The phantom's photons that reach one surface (positions in mm from the axis).

    With nothing to give, ``unavailable_reason`` says why and the arrays are empty.
    """

    surface: FootprintSurface
    radius_mm: float | None  # the surface's clear radius; None where it has none
    photons: int = 0  # emitted, all replicates together
    x_mm: np.ndarray = field(default_factory=lambda: np.empty(0))  # each photon reaching it
    y_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    inside: np.ndarray = field(default_factory=lambda: np.empty(0, bool))  # its clear aperture
    # On the image plane: on the detector (else inside the image's opening) within its NA.
    # Elsewhere the same as ``inside``.
    delivered: np.ndarray = field(default_factory=lambda: np.empty(0, bool))
    unavailable_reason: str = ""
    # Half the width and height of a rectangular opening, in place of ``radius_mm`` (#23).
    rectangle_half_sides_mm: tuple[float, float] | None = None

    @property
    def opening_reach_mm(self) -> float | None:
        """How far from the axis the clear opening reaches along x or y; None with none."""
        if self.rectangle_half_sides_mm is not None:
            return max(self.rectangle_half_sides_mm)
        return self.radius_mm

    def _share(self, count: int) -> float:
        return count / self.photons if self.photons else math.nan

    @property
    def fraction_arriving(self) -> float:
        """The share of the photons emitted that reach the surface."""
        return self._share(int(self.x_mm.size))

    @property
    def fraction_inside(self) -> float:
        """The share of the photons emitted inside the surface's clear aperture."""
        return self._share(int(np.count_nonzero(self.inside)))

    @property
    def fraction_delivered(self) -> float:
        """The share of the photons emitted delivered (see ``delivered``)."""
        return self._share(int(np.count_nonzero(self.delivered)))


@dataclass
class DensityImage:
    """Photons binned on a square grid centred on the axis."""

    shares: np.ndarray  # [x bin, y bin]: each bin's share of the photons emitted
    half_width_mm: float  # the grid spans -half_width to +half_width in x and y

    @property
    def bin_width_mm(self) -> float:
        """The side of one bin."""
        return 2.0 * self.half_width_mm / self.shares.shape[0]


def density_bins(photon_count: int) -> int:
    """How many bins across for ``photon_count`` photons (see FEWEST_BINS)."""
    return int(np.clip(round(math.sqrt(photon_count) / 2), FEWEST_BINS, MOST_BINS))


def density_image(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    photons: int,
    half_width_mm: float,
    bins: int | None = None,
) -> DensityImage:
    """The photons at (x, y) binned on a ``bins`` x ``bins`` grid (``density_bins`` if not
    given) from -``half_width_mm`` to +``half_width_mm``; each bin holds its share of the
    ``photons`` emitted, so the bins add up to the share that lands within the grid."""
    if bins is None:
        bins = density_bins(int(np.size(x_mm)))
    edges = np.linspace(-half_width_mm, half_width_mm, bins + 1)
    counts, _x_edges, _y_edges = np.histogram2d(x_mm, y_mm, bins=(edges, edges))
    return DensityImage(counts / photons if photons else counts, float(half_width_mm))


def view_half_width_mm(radius_mm: float | None, x_mm: np.ndarray, y_mm: np.ndarray) -> float:
    """How far a plot reaches from the axis: past the radius holding REACH_PERCENTILE percent
    of the photons (a few strays far out do not shrink the rest), and past ``radius_mm`` (a
    clear aperture or a detector's reach), but at most MAX_VIEW_FACTOR times that radius: in
    front of an objective most photons miss it by far."""
    reach = float(np.percentile(np.hypot(x_mm, y_mm), REACH_PERCENTILE)) if x_mm.size else 0.0
    if radius_mm:
        reach = min(max(reach, radius_mm), MAX_VIEW_FACTOR * radius_mm)
    return VIEW_MARGIN * reach if reach > 0 else DEFAULT_HALF_WIDTH_MM


def _surface_radius_mm(state: OpticalState, target: FootprintSurface) -> float | None:
    if target.element_index is None:
        return state.image_semi_aperture_mm
    return clear_radius_mm(state.elements[target.element_index], target.surface_number)


def _ray_set(values: dict[str, np.ndarray], z_shift_mm: float) -> RealRays:
    return RealRays(
        x=values["x"],
        y=values["y"],
        z=values["z"] + z_shift_mm,
        L=values["L"],
        M=values["M"],
        N=values["N"],
        intensity=values["i"],
        wavelength=values["w"],
    )


def _trace_to(
    state: OpticalState,
    optic,
    rays: RealRays,
    first: int,
    target: FootprintSurface,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trace ``rays`` from surface ``first`` up to the target; return x, y and the z direction
    cosine there, and which rays reach it (going before it, and meeting it; at the image plane,
    also past the housing of a named detector, ``detector_parts``)."""
    surfaces = optic.surfaces.surfaces
    if target.element_index is None:
        number, has_surface = len(surfaces) - 1, True
    else:
        element = state.elements[target.element_index]
        number = state.surface_range(target.element_index)[0] + target.surface_number
        has_surface = element.surface_count > 0
    for surface in surfaces[first:number]:
        surface.trace(rays, record=False)
    going = _going(rays)
    if has_surface:
        surfaces[number].trace(rays, record=False)
        x, y = np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)
    else:  # an open aperture has no surface: carry the rays straight on to its plane
        assert target.element_index is not None
        plane_z = local_z(state, optic, state.elements[target.element_index].z)
        direction_z = np.asarray(rays.N, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            travel = (plane_z - np.asarray(rays.z, dtype=float)) / direction_z
        x = np.asarray(rays.x, dtype=float) + np.asarray(rays.L, dtype=float) * travel
        y = np.asarray(rays.y, dtype=float) + np.asarray(rays.M, dtype=float) * travel
        going &= direction_z > 0
    arrives = going & np.isfinite(x) & np.isfinite(y)
    if target.element_index is None:
        directions = np.array([rays.L, rays.M, rays.N], dtype=float)
        arrives &= clears_housing(state, x, y, directions)
    return x, y, np.asarray(rays.N, dtype=float), arrives


def phantom_on_surface(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    target: FootprintSurface,
    photons: int = PHOTONS,
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> PhantomOnSurface:
    """The phantom's photons on one surface (see the module's description).

    Parameters
    ----------
    state : OpticalState
        The design, as for ``scattered_collection.compute_scattered_collection``.
    phantom, emitter : TissuePhantom, Emitter
        The tissue and where in it the light starts (at the emitter's own depth).
    target : FootprintSurface
        One of ``footprint_diagram.footprint_surfaces(state)``.
    photons, replicates, seed
        The sampling, as for ``compute_scattered_collection``; the replicates' photons are
        pooled.
    """
    radius_mm = _surface_radius_mm(state, target)
    result = PhantomOnSurface(target, radius_mm)
    if target.element_index is not None:
        result.rectangle_half_sides_mm = clear_rectangle_half_sides_mm(
            state.elements[target.element_index]
        )
    reason = phantom_unavailable_reason(state, phantom)
    if reason:
        result.unavailable_reason = reason
        return result
    photons_per_replicate(photons, replicates)  # refuses fewer than 1 of either
    state = _with_objective(state)
    optic = build_optic(state)
    last = objective_last_surface(state)
    target_number = (
        len(optic.surfaces.surfaces) - 1
        if target.element_index is None
        else state.surface_range(target.element_index)[0] + target.surface_number
    )
    traced = phantom_objective_rays(state, phantom, emitter, photons, replicates, seed)
    result.photons = sum(each.emitted for each in traced)
    if target_number > last:
        # Behind the objective: the kept rays leaving it, traced on.
        shift_mm = local_z(state, optic, 0.0)
        batches = [(_ray_set(each.leaving.rays, shift_mm), last + 1) for each in traced]
    else:
        # In the objective or in front of it: every escaped photon, from the source plane.
        top = tissue_top(state, optic, phantom.wavelength_nm, phantom.refractive_index)
        per_replicate = photons_per_replicate(photons, replicates)
        batches = [
            (
                _launched(
                    state,
                    optic,
                    _stage_a(phantom, emitter, per_replicate, seed + run, top.layers_above),
                    top,
                    phantom.refractive_index,
                    phantom.wavelength_nm / 1000.0,
                ),
                0,
            )
            for run in range(replicates)
        ]
    xs, ys, directions = [], [], []
    for rays, first in batches:
        x, y, direction_z, arrives = _trace_to(state, optic, rays, first, target)
        xs.append(x[arrives])
        ys.append(y[arrives])
        directions.append(direction_z[arrives])
    result.x_mm, result.y_mm = np.concatenate(xs), np.concatenate(ys)
    result.inside = inside_opening(
        result.x_mm, result.y_mm, radius_mm, result.rectangle_half_sides_mm
    )
    result.delivered = result.inside
    if target.element_index is None:
        result.delivered = result.inside & _delivered(
            state, result.x_mm, result.y_mm, np.concatenate(directions), phantom.wavelength_nm
        )
    return result


def _delivered(
    state: OpticalState,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    direction_z: np.ndarray,
    wavelength_nm: float,
) -> np.ndarray:
    """Which photons on the image plane are delivered, as ``collection`` counts them: inside
    the image's clear opening and, with a detector, on it within its acceptance NA."""
    delivered = inside_image_aperture(state, x_mm, y_mm)
    if state.detector is not None:
        delivered &= detector_module.contains(state.detector, x_mm, y_mm)
        delivered &= detector_module.within_acceptance(
            state.detector, direction_z, image_index(state, wavelength_nm)
        )
    return delivered


def design_phantom_on_surface(state: OpticalState, target: FootprintSurface) -> PhantomOnSurface:
    """``phantom_on_surface`` for the design's own phantom and emitter, default sampling."""
    phantom, emitter = design_phantom(state)
    return phantom_on_surface(state, phantom, emitter, target)
