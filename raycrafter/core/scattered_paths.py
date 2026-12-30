"""Where a tissue phantom's scattered light goes through the design, for drawing it in the side
view (an envelope and a few sample rays), and the angles it leaves the tissue and the objective
at (2p_tissue_phantom; Zinter & Levene 2011, Fig. 5b).

``compute_scattered_paths`` takes the photons of the phantom's Monte Carlo (Stage A,
``scattered_collection._stage_a``, with the default sampling, so it shares the runs the other
phantom analyses keep) and traces them through the whole design surface by surface, keeping
each photon's position at every surface (the light-delivered analyses keep only who is still
going). From those:

- **The envelope.** Along the axis, the radius that holds ``fraction`` (90 %) of the photons
  still going there. In front of the objective's back aperture (OBA) only the photons the
  objective collects (still going at the OBA) count: the many that leave the tissue at angles
  it does not take would spread over the whole view and say nothing about the design. Behind
  the OBA, the photons still going at each place. Between two surfaces each photon goes
  straight, so its position is interpolated along its path (``STEPS_PER_GAP`` points a gap); a
  point's z is the median of the photons' (a curved surface puts them at different z). A mirror's
  face is too steep for that: at 45 degrees the photons meet it at z as far apart as the beam is
  wide. There the radius is where their paths cross the plane through the mirror's middle.
- **Sample rays.** ``SAMPLE_RAYS`` collected photons, their height (y) at every surface, to draw
  as faint rays: NaN once a photon is stopped. They are stratified by where each photon stops
  (reaching the end, or the surface it is lost at): every fate with photons gets at least
  ``MIN_RAYS_PER_FATE`` rays, the rest are shared in proportion, and within a fate the rays are
  drawn at random (``SAMPLE_SEED``, so the drawing is stable). The sample therefore
  over-represents rare fates: it shows where the light goes, not how much goes there. (A plain
  random sample is nearly all photons that leave the objective within a few degrees and reach
  the end; the steep ones that miss a later lens would almost never be drawn.)
- **Angle histograms.** The angle to the axis of every photon leaving the tissue's top (in the
  tissue, as Stage A gives it), and of the collected photons after the objective's last surface
  (Fig. 5b's angle, as ``scattered_rays_at`` bins it).
- **The acceptance angle.** The largest angle (in the tissue) at which a ray from the axis at the
  tissue top reaches the OBA, every smaller angle reaching it too.

Geometric only, as ``scattered_collection``: no glass, coating or Fresnel loss at the design's
surfaces, and a black box's rays outside the beam it was fitted to are traced as it gives them.
A path that folds (at a mirror or in a cube) is given as the side view draws it, straight on
(``fold_mirrors``). It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core.collection import objective_element_index, objective_last_surface
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plate_tilt import first_vertex_local_z
from raycrafter.core.scattered_collection import (
    PHOTONS,
    REPLICATES,
    SEED,
    TissueTop,
    _launched,
    _stage_a,
    _with_objective,
    phantom_unavailable_reason,
    photons_per_replicate,
    tissue_top,
)
from raycrafter.core.state import OpticalState, PlacedMirror
from raycrafter.core.tissue_scattering import Emitter, EscapedPhotons, TissuePhantom

FRACTION = 0.9  # of the photons going at a place that the envelope holds
SAMPLE_RAYS = 100  # collected photons drawn as rays
SAMPLE_SEED = 0  # which photons they are
MIN_RAYS_PER_FATE = 3  # of the sample rays, for each place photons stop
STEPS_PER_GAP = 12  # envelope points between two surfaces
TISSUE_BIN_DEG = 1.0  # as ``scattered_rays_at``'s angle histogram
# The light out of the objective spans a few degrees: finer bins (1 degree = 4 of them)
OBJECTIVE_BIN_DEG = 0.25
ACCEPTANCE_STEP_DEG = 0.1


@dataclass
class AngleHistogram:
    """Shares of photons by their angle to the axis (degrees), from 0 to 90 degrees."""

    edges_deg: np.ndarray
    share: np.ndarray  # of the photons counted; sums to 1 (all zero with none)
    count: int  # photons counted

    @property
    def centres_deg(self) -> np.ndarray:
        """The middle of each bin."""
        return 0.5 * (self.edges_deg[:-1] + self.edges_deg[1:])

    def angle_holding(self, fraction: float) -> float:
        """The angle below which ``fraction`` of the photons are (at a bin's edge); NaN with
        none."""
        if not self.count:
            return math.nan
        reached = np.cumsum(self.share) >= fraction - 1e-12
        return float(self.edges_deg[1:][np.argmax(reached)])


@dataclass
class ScatteredPaths:
    """Where the phantom's light goes through the design; see the module's description.

    With nothing to give, the arrays are empty and ``unavailable_reason`` says why.
    """

    fraction: float = FRACTION
    z_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))  # on the bench
    radius_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))  # NaN with none going
    going: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # photons counted
    ray_z_mm: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # (surfaces, rays)
    ray_y_mm: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    leaving_tissue: AngleHistogram | None = None  # every escaped photon, angle in the tissue
    leaving_objective: AngleHistogram | None = None  # the collected, after the objective
    acceptance_deg: float = math.nan  # in the tissue, from the axis at its top
    oba_z_mm: float = math.nan
    photons: int = 0  # emitted
    escaped: int = 0  # out of the tissue's top
    collected: int = 0  # still going at the OBA
    unavailable_reason: str = ""


def _histogram(angles_deg: np.ndarray, bin_deg: float) -> AngleHistogram:
    edges = np.arange(0.0, 90.0 + bin_deg / 2, bin_deg)
    counts, _ = np.histogram(angles_deg[np.isfinite(angles_deg)], bins=edges)
    total = int(counts.sum())
    share = counts / total if total else np.zeros(counts.size)
    return AngleHistogram(edges, share, total)


def _stratified_sample(fates: np.ndarray, size: int, seed: int = SAMPLE_SEED) -> np.ndarray:
    """Sorted indices of ``size`` of the photons (all if fewer), chosen so every fate in
    ``fates`` (an integer per photon) has at least ``MIN_RAYS_PER_FATE`` of them, or all its
    photons if fewer; the rest go to the fates in proportion to their photons. Within a fate
    the photons are chosen at random."""
    if fates.size <= size:
        return np.arange(fates.size)
    rng = np.random.default_rng(seed)
    labels, counts = np.unique(fates, return_counts=True)
    take = np.minimum(counts, MIN_RAYS_PER_FATE)
    if take.sum() > size:  # more fates than the sample can hold: the biggest first
        take = np.zeros_like(take)
        take[np.argsort(-counts)[:size]] = 1
    spare = counts - take
    extra = size - take.sum()
    if spare.sum() > 0 and extra > 0:
        wanted = extra * spare / spare.sum()
        add = np.minimum(np.floor(wanted).astype(int), spare)
        order = np.argsort(-(wanted - add))  # the largest remainders get the rest
        for k in order:
            if add.sum() >= extra:
                break
            if add[k] < spare[k]:
                add[k] += 1
        take = take + add
    chosen = [
        rng.choice(np.flatnonzero(fates == label), n, replace=False)
        for label, n in zip(labels, take)
        if n
    ]
    return np.sort(np.concatenate(chosen))


def _angle_deg(N: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(N, -1.0, 1.0)))


def _all_escaped(
    phantom: TissuePhantom, emitter: Emitter, layers_above: tuple[tuple[float, float], ...]
) -> EscapedPhotons:
    """Every replicate's escaped photons of the default sampling, joined into one set (the
    counts added). The runs are those ``scattered_collection`` keeps."""
    per_replicate = photons_per_replicate(PHOTONS, REPLICATES)
    runs = [
        _stage_a(phantom, emitter, per_replicate, SEED + replicate, layers_above)
        for replicate in range(REPLICATES)
    ]
    arrays = {
        name: np.concatenate([getattr(run, name) for run in runs])
        for name in ("x_mm", "y_mm", "L", "M", "N", "scatter_count", "origin_x_mm", "origin_y_mm")
    }
    counts = {
        name: sum(getattr(run, name) for run in runs)
        for name in (
            "emitted",
            "escaped_top",
            "lost_side",
            "lost_bottom",
            "absorbed",
            "event_cap",
            "reflected_back",
        )
    }
    return EscapedPhotons(**arrays, **counts)


def _trace_recording(optic: Optic, rays: RealRays) -> tuple[np.ndarray, ...]:
    """Trace through every surface; return x, y, z, L, M, N (each (surfaces, rays), Optiland's
    frame) after each surface, and which rays are still going there."""
    rows: list[list[np.ndarray]] = [[], [], [], [], [], [], []]
    for surface in optic.surfaces.surfaces:
        surface.trace(rays, record=False)
        for row, name in zip(rows, "xyzLMN"):
            row.append(np.array(getattr(rays, name), dtype=float))
        rows[-1].append(transmitted(rays))
    return tuple(np.array(row) for row in rows)


def _acceptance_deg(
    state: OpticalState,
    optic: Optic,
    phantom: TissuePhantom,
    top: TissueTop,
    last_surface: int,
) -> float:
    """The largest angle in the tissue at which a ray from the axis at its top gets through
    the objective, every smaller one getting through too (NaN if none does)."""
    angles = np.arange(0.0, 90.0, ACCEPTANCE_STEP_DEG)
    radians = np.radians(angles)
    zeros = np.zeros(angles.size)
    fan = EscapedPhotons(
        zeros, zeros, zeros, np.sin(radians), np.cos(radians), zeros, angles.size, angles.size,
        0, 0, 0, 0,
    )  # fmt: skip
    rays = _launched(
        state, optic, fan, top, phantom.refractive_index, phantom.wavelength_nm / 1000.0
    )
    for surface in optic.surfaces.surfaces[: last_surface + 1]:
        surface.trace(rays, record=False)
    through = transmitted(rays)
    if not through[0]:
        return math.nan
    blocked = np.flatnonzero(~through)
    return float(angles[-1] if blocked.size == 0 else angles[blocked[0] - 1])


def _on_plane(
    points: tuple[np.ndarray, ...], directions: tuple[np.ndarray, ...], plane_z: float | None
) -> tuple[np.ndarray, ...]:
    """Where the straight paths through ``points`` (x, y, z) along ``directions`` (L, M, N) cross
    the plane at ``plane_z``; the points themselves if it is None."""
    if plane_z is None:
        return points
    x, y, z = points
    L, M, N = directions
    with np.errstate(divide="ignore", invalid="ignore"):  # along the plane: it never gets there
        ahead = (plane_z - z) / N
        return x + ahead * L, y + ahead * M, np.where(np.isfinite(ahead), plane_z, np.nan)


def _envelope(
    positions: tuple[np.ndarray, ...],
    directions: tuple[np.ndarray, ...],
    counted: np.ndarray,
    fraction: float,
    mirror_planes: dict[int, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The envelope's z (Optiland's frame), radius and photons counted, from the photons'
    positions (x, y, z) at each surface, their directions (L, M, N) behind it and which count
    along the path from each surface on. ``mirror_planes`` has the z of each mirror's middle,
    by its surface: the radius there is measured on that plane, not on the face."""
    steps = np.arange(STEPS_PER_GAP) / STEPS_PER_GAP
    z_points, radii, counts = [], [], []
    for row in range(counted.shape[0]):
        last = row == counted.shape[0] - 1
        mine = counted[row]
        if not mine.any():
            continue
        ahead = row if last else row + 1
        fractions = steps[:1] if last else steps
        # Both ends of the gap are on the paths behind this surface, so both are moved along those
        direction = tuple(values[row, mine] for values in directions)
        start, end = (
            _on_plane(
                tuple(values[surface, mine] for values in positions),
                direction,
                mirror_planes.get(surface),
            )
            for surface in (row, ahead)
        )
        along = [
            begin[None, :] + fractions[:, None] * (finish - begin)[None, :]
            for begin, finish in zip(start, end)
        ]
        radius = np.hypot(along[0], along[1])
        finite = np.isfinite(radius) & np.isfinite(along[2])
        for step in range(fractions.size):
            good = finite[step]
            if not good.any():
                continue
            z_points.append(float(np.median(along[2][step, good])))
            radii.append(float(np.quantile(radius[step, good], fraction)))
            counts.append(int(good.sum()))
    return np.array(z_points), np.array(radii), np.array(counts, dtype=int)


def compute_scattered_paths(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    fraction: float = FRACTION,
    sample_rays: int = SAMPLE_RAYS,
) -> ScatteredPaths:
    """Where the phantom's light goes through the design (see the module's description).

    Parameters
    ----------
    state : OpticalState
        The design, as for ``scattered_collection.compute_scattered_collection``.
    phantom, emitter : TissuePhantom, Emitter
        The tissue, and where in it the light starts (the emitter's own depth).
    fraction : float
        The share of the photons going at a place that the envelope's radius holds.
    sample_rays : int
        How many collected photons to give as rays (fewer if fewer are collected).
    """
    result = ScatteredPaths(fraction=fraction)
    reason = phantom_unavailable_reason(state, phantom)
    if reason:
        result.unavailable_reason = reason
        return result
    state = _with_objective(state)
    optic = build_optic(state)
    top = tissue_top(state, optic, phantom.wavelength_nm, phantom.refractive_index)
    escaped = _all_escaped(phantom, emitter, top.layers_above)
    result.photons = escaped.emitted
    result.escaped = int(escaped.N.size)
    result.leaving_tissue = _histogram(_angle_deg(escaped.N), TISSUE_BIN_DEG)
    last_surface = objective_last_surface(state)
    result.oba_z_mm = state.elements[objective_element_index(state)].back_z
    result.acceptance_deg = _acceptance_deg(state, optic, phantom, top, last_surface)

    rays = _launched(
        state, optic, escaped, top, phantom.refractive_index, phantom.wavelength_nm / 1000.0
    )
    x, y, z, L, M, N, going = _trace_recording(optic, rays)
    collected = going[last_surface]
    result.collected = int(collected.sum())
    result.leaving_objective = _histogram(_angle_deg(N[last_surface, collected]), OBJECTIVE_BIN_DEG)
    if not result.collected:
        return result

    # Up to the OBA the photons it collects count; behind it, those still going
    counted = going.copy()
    counted[: last_surface + 1] = collected
    to_bench_mm = state.first_surface_z() - first_vertex_local_z(state, optic)
    mirror_planes = {
        state.surface_range(index)[0]: element.z - to_bench_mm
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror)
    }
    z_points, result.radius_mm, result.going = _envelope(
        (x, y, z), (L, M, N), counted, fraction, mirror_planes
    )
    result.z_mm = z_points + to_bench_mm

    chosen = np.flatnonzero(collected)
    # The fate: the surface a photon stops at (the number of surfaces if it gets to the end)
    stopped_at = np.where(going.all(axis=0), going.shape[0], np.argmin(going, axis=0))
    chosen = chosen[_stratified_sample(stopped_at[chosen], sample_rays)]
    ray_y = y[:, chosen].copy()
    ray_z = z[:, chosen] + to_bench_mm
    # A photon stopped at a surface reaches it, and goes no further
    stopped_before = np.zeros_like(going[:, chosen])
    stopped_before[1:] = np.cumsum(~going[:-1, chosen], axis=0) > 0
    ray_y[stopped_before] = np.nan
    ray_z[stopped_before] = np.nan
    result.ray_z_mm, result.ray_y_mm = ray_z, ray_y
    return result
