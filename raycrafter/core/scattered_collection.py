"""Light from a scattering tissue phantom, followed through the objective and the collection path.

The two stages of the tissue-phantom plan (2p_tissue_phantom WP3, issues #17 and #18 there):

- **Stage A** (``tissue_scattering.escaping_photons``): photons from an emitter in the tissue
  random-walk until they leave through its top surface, with their direction *in the tissue*.
  It does not depend on the optics, so it is kept by what it does depend on (``_stage_a``).
- **Stage B** (here): those photons become rays and are traced through what is above the
  tissue (a coverslip window, the immersion), the objective and the rest of the design.

**The tissue top.** The phantom, the emitter and the design are given separately: nothing here
reads the phantom from the design. Where the design puts the tissue:

- If the first element with a surface is a window (a coverslip), the tissue fills the gap from
  the source plane to it, and its top is the window's front face. The medium above (for the
  Fresnel and total internal reflection of Stage A) is the lowest index among the glass of the
  windows at the front and the gaps behind them: flat layers keep n sin(theta), so a photon is
  totally reflected where it meets the lowest of them (the air between a coverslip and an air
  objective such as the Cousa, #25), and goes back into the tissue to escape later.
- Otherwise (water dipping) the tissue top is the source plane and the medium above is the
  medium of the source gap.

Each escaping photon is refracted (Snell, a flat face) from the tissue into the source gap's
medium (no change if that is the tissue's own index), then stepped back along its direction to
the source plane, as ``ray_launch._rays_through_reference`` does, so that it crosses the tissue
top where it escaped. The design's surfaces do the rest of the refraction; nothing is refracted
twice. A photon that would be totally reflected on the way (in a source gap of lower index than
the tissue, or in a layer behind a coverslip that Stage A did not allow for) is
**trapped above the tissue**: it is lost here, though really it would go back into the tissue
and could escape again. Their share is reported (``escape["trapped_above_tissue"]``).

**The places** (``PlaceArrival``), in z order, each as a share of all the light emitted (4 pi)
and of the light leaving the objective:

- the **objective front aperture** (OFA): still going after the first surface of the
  objective's first element that is not a window (inside its clear aperture);
- the **objective back aperture** (OBA): still going after the objective's last surface
  (``collection.objective_last_surface``; the light ``collection`` calls *collected*);
- each element behind the objective, by its name: still going after its last surface;
- the image plane, inside its clear opening; the detector, if there is one.

The rays leaving the objective are traced on by ``collection._behind_objective``, unchanged.
Its losses (``lost_at``) are turned into the arrivals above. They are kept
(``collection._kept_result``) by the objective, phantom, emitter and sampling, so a change
behind the objective traces only the rest. The shares are geometric: no glass or coating loss
and no Fresnel loss at the design's surfaces. The sampling uncertainty is the spread of
``replicates`` independent runs (each its own Stage A seed). It has no Qt code.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import collection
from raycrafter.core.collection import (
    BESIDE_DETECTOR,
    MISSED_IMAGE,
    OUTSIDE_FIT,
    OUTSIDE_IMAGE_OPENING,
    RAY_NAMES,
    _behind_objective,
    _kept_result,
    _objective_key,
    _ObjectiveRays,
    _through_objective,
    objective_element_index,
    objective_only,
)
from raycrafter.core.media import medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import local_z, transmitted
from raycrafter.core.state import OpticalState
from raycrafter.core.tissue_scattering import (
    Emitter,
    EscapedPhotons,
    TissuePhantom,
    escaping_photons,
)
from raycrafter.core.windows import is_window

PHOTONS = 100_000  # emitted at each depth, all replicates together
REPLICATES = 4  # independent runs: their spread is the uncertainty
SEED = 17  # replicate r uses SEED + r
# Stage A results kept, by phantom, emitter, photons, seed and medium above (``_stage_a``).
# 32 runs of 25 000 photons hold a few tens of MB.
STAGE_A_KEPT = 32
# A source gap whose index differs from the tissue's by more than this is noted: the light
# crosses a layer of it between the tissue and the window.
INDEX_NOTE_TOLERANCE = 0.01

OFA = "objective front aperture (OFA)"
OBA = "objective back aperture (OBA)"
IMAGE_PLANE = "image plane (inside its clear opening)"
DETECTOR = "detector"


@dataclass(frozen=True)
class TissueTop:
    """Where the design puts the top of the tissue, and what is above it."""

    z_mm: float  # on the bench
    medium_above_index: float  # what Stage A reflects against
    source_gap_index: float  # the medium the rays are launched in
    window: str  # the coverslip's name, "" for none


@dataclass
class PlaceArrival:
    """The light still going at one place (shares from 0 to 1; NaN with none at the OBA)."""

    place: str
    z_mm: float
    fraction_of_emitted: float  # of all the light emitted (4 pi)
    fraction_of_oba: float  # of the light leaving the objective
    standard_error_of_emitted: float  # from the spread of the replicates (NaN with one)
    standard_error_of_oba: float


@dataclass
class DepthCollection:
    """What arrives where, for the emitter at one depth."""

    depth_um: float
    photons: int  # emitted, all replicates together
    places: list[PlaceArrival] = field(default_factory=list)
    # Of the light leaving the objective, the share lost at each place behind it, largest first
    losses: dict[str, float] = field(default_factory=dict)
    # Stage A, as shares of the light emitted: each fate of ``EscapedPhotons``,
    # "reflected_back" (events per photon), "trapped_above_tissue"; and "mean_scatter_count"
    # of the escaped photons
    escape: dict[str, float] = field(default_factory=dict)
    # The light outside the beam a black box in the objective was fitted to, over the light
    # leaving the objective (``collection.OUTSIDE_FIT``)
    outside_fit: float = 0.0

    def place(self, name: str) -> PlaceArrival:
        """The arrival at the place of this name."""
        return next(each for each in self.places if each.place == name)


@dataclass
class ScatteredCollection:
    """Arrivals at each place for each depth; see the module's description.

    With nothing to give, ``depths`` is empty and ``unavailable_reason`` says why.
    """

    phantom: TissuePhantom
    emitter: Emitter
    objective: str = ""  # the name of the objective's last element
    tissue_top: TissueTop | None = None
    depths: list[DepthCollection] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""


@dataclass
class PhantomObjectiveRays:
    """One replicate's photons, as Stage A gives them and as they leave the objective.

    The masks are over the escaped photons, in the order of ``escaped``."""

    escaped: EscapedPhotons
    leaving: _ObjectiveRays  # ``collected``: still going at the OBA
    above_tissue: np.ndarray  # not trapped between the tissue and the objective
    at_front: np.ndarray  # still going at the OFA


# ---------------------------------------------------------------- the tissue top and Stage A


def objective_front_element(state: OpticalState) -> int:
    """The objective's first element: the first with a surface that is not a window, up to
    the objective's last (the first with a surface if all are windows)."""
    last = objective_element_index(state)
    with_surface = [index for index in range(last + 1) if state.elements[index].surface_count]
    lenses = [index for index in with_surface if not is_window(state.elements[index])]
    return (lenses or with_surface)[0]


def _leading_windows(state: OpticalState) -> list[int]:
    """The indices of the windows at the front of the design: those from its first element
    with a surface, up to the first that is not a window."""
    windows: list[int] = []
    for index, element in enumerate(state.elements):
        if not element.surface_count:
            continue
        if not is_window(element):
            break
        windows.append(index)
    return windows


def tissue_top(state: OpticalState, optic: Optic, wavelength_nm: float) -> TissueTop:
    """Where the tissue's top is and what is above it (see the module's description).

    ``optic`` is the system of ``state`` or of its objective (``objective_only``)."""
    source_gap_index = medium_index(state.medium_at_source(), wavelength_nm)
    windows = _leading_windows(state)
    if not windows:
        return TissueTop(state.source_z, source_gap_index, source_gap_index, "")
    # The flat layers keep n sin(theta): a photon is totally reflected where it meets the
    # lowest index of them, glass or gap (the air between a coverslip and an air objective).
    indices = [medium_index(state.medium_behind(index), wavelength_nm) for index in windows]
    for index in windows:
        glass = optic.surfaces.surfaces[state.surface_range(index)[0]].material_post
        indices.append(float(np.ravel(glass.n(wavelength_nm / 1000.0))[0]))
    first = state.elements[windows[0]]
    return TissueTop(first.z, min(indices), source_gap_index, first.name)


_stage_a_kept: dict[tuple, EscapedPhotons] = {}
_stage_a_lock = threading.Lock()


def _stage_a(
    phantom: TissuePhantom, emitter: Emitter, photons: int, seed: int, medium_above_index: float
) -> EscapedPhotons:
    """``escaping_photons``, kept for the STAGE_A_KEPT keys used last (it needs no optics)."""
    key = (phantom, emitter, photons, seed, round(medium_above_index, 9))
    with _stage_a_lock:
        if key in _stage_a_kept:
            _stage_a_kept[key] = _stage_a_kept.pop(key)  # now the latest used
            return _stage_a_kept[key]
    escaped = escaping_photons(
        phantom, emitter, photons, medium_above_index=medium_above_index, seed=seed
    )
    with _stage_a_lock:
        _stage_a_kept[key] = escaped
        while len(_stage_a_kept) > STAGE_A_KEPT:
            del _stage_a_kept[next(iter(_stage_a_kept))]
    return escaped


# ---------------------------------------------------------------- Stage B: the objective


def _launched(
    state: OpticalState,
    optic: Optic,
    escaped: EscapedPhotons,
    top: TissueTop,
    tissue_index: float,
    wavelength_um: float,
) -> RealRays:
    """Rays on the source plane that cross the tissue top where the photons escaped, refracted
    into the source gap's medium. A photon with no refracted ray there has no intensity."""
    ratio = tissue_index / top.source_gap_index
    sine_squared = ratio**2 * (escaped.L**2 + escaped.M**2)
    refracted = sine_squared < 1.0
    L = np.where(refracted, ratio * escaped.L, 0.0)
    M = np.where(refracted, ratio * escaped.M, 0.0)
    N = np.sqrt(np.clip(1.0 - L**2 - M**2, 0.0, 1.0))
    back_mm = top.z_mm - state.source_z  # 0 with no window: the source plane is the top
    return RealRays(
        x=escaped.x_mm - back_mm * L / N,
        y=escaped.y_mm - back_mm * M / N,
        z=np.full(L.size, local_z(state, optic, state.source_z)),
        L=L,
        M=M,
        N=N,
        intensity=refracted.astype(float),
        wavelength=np.full(L.size, wavelength_um),
    )


def _copy(rays: RealRays) -> RealRays:
    """A second set of the same rays, to be traced on its own."""
    values = {name: np.array(getattr(rays, name), dtype=float) for name in RAY_NAMES}
    return RealRays(
        x=values["x"],
        y=values["y"],
        z=values["z"],
        L=values["L"],
        M=values["M"],
        N=values["N"],
        intensity=values["i"],
        wavelength=values["w"],
    )


def _through_front(
    objective: OpticalState, optic: Optic, rays: RealRays
) -> tuple[np.ndarray, np.ndarray]:
    """Which rays get through what is above the tissue (not trapped), and which are still
    going after the objective's front surface (the OFA)."""
    front_surface = objective.surface_range(objective_front_element(objective))[0]
    surfaces = optic.surfaces.surfaces
    for surface in surfaces[:front_surface]:
        surface.trace(rays, record=False)
    above_tissue = transmitted(rays)
    surfaces[front_surface].trace(rays, record=False)
    return above_tissue, transmitted(rays)


def _traced_replicate(
    objective: OpticalState,
    optic: Optic,
    phantom: TissuePhantom,
    escaped: EscapedPhotons,
    top: TissueTop,
) -> PhantomObjectiveRays:
    """One replicate's escaped photons traced through the objective alone."""
    wavelength_um = phantom.wavelength_nm / 1000.0
    launched = _launched(objective, optic, escaped, top, phantom.refractive_index, wavelength_um)
    above_tissue, at_front = _through_front(objective, optic, _copy(launched))
    rays, collected, outside_fit = _through_objective(objective, optic, launched)
    # In the frame of the whole design, whose first surfaces are the objective's
    rays.z = rays.z - local_z(objective, optic, 0.0)
    leaving = _ObjectiveRays(
        point_x_mm=np.empty(0),
        point_y_mm=np.empty(0),
        rays={name: np.array(getattr(rays, name), dtype=float) for name in RAY_NAMES},
        collected=collected & at_front,
        angle_deg=np.degrees(np.arccos(np.clip(escaped.N, -1.0, 1.0))),  # in the tissue
        outside_fit=outside_fit,
    )
    return PhantomObjectiveRays(escaped, leaving, above_tissue, at_front)


def _per_replicate(photons: int, replicates: int) -> int:
    if photons < replicates or replicates < 1:
        raise ValueError("photons must be at least replicates, and replicates at least 1")
    return photons // replicates


def phantom_objective_rays(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    photons: int = PHOTONS,
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> list[PhantomObjectiveRays]:
    """Each replicate's phantom photons traced through the design's objective (issue #17).

    Stage A runs once per replicate (seed ``seed + r``, ``photons // replicates`` photons),
    against the medium above the tissue (``tissue_top``); its rays are launched on the source
    plane and traced through the objective (``collection.objective_only``), recording the OFA
    and the OBA. Kept (``collection._kept_result``) by the objective, the phantom, the emitter
    (its depth included) and the sampling.
    """
    per_replicate = _per_replicate(photons, replicates)
    key = ("phantom", _objective_key(state), phantom, emitter, per_replicate, replicates, seed)

    def work() -> list[PhantomObjectiveRays]:
        objective = objective_only(state)
        optic = build_optic(objective)
        top = tissue_top(objective, optic, phantom.wavelength_nm)
        return [
            _traced_replicate(
                objective,
                optic,
                phantom,
                _stage_a(phantom, emitter, per_replicate, seed + replicate, top.medium_above_index),
                top,
            )
            for replicate in range(replicates)
        ]

    return _kept_result(key, work)


# ---------------------------------------------------------------- arrivals at each place

_LABEL_PREFIX = "\x00element "  # a name no user gives, so each element is told apart


def _numbered(state: OpticalState) -> OpticalState:
    """The design with each element named by its index (``_LABEL_PREFIX``): the same optics,
    but losses at two elements of the same name are told apart."""
    return replace(
        state,
        elements=[
            replace(element, label=f"{_LABEL_PREFIX}{index}")
            for index, element in enumerate(state.elements)
        ],
    )


def _lost_counts(lost_at: np.ndarray) -> dict[str, int]:
    places, counts = np.unique(lost_at[lost_at != ""].astype(str), return_counts=True)
    return dict(zip(places.tolist(), counts.tolist()))


def _replicate_counts(
    state: OpticalState, traced: PhantomObjectiveRays, lost: dict[str, int]
) -> list[tuple[str, float, int]]:
    """(place, z, rays still going there) for one replicate, in z order."""
    elements = state.elements
    front = objective_front_element(state)
    last = objective_element_index(state)
    oba = int(traced.leaving.collected.sum())
    counts = [
        (OFA, elements[front].z, int(traced.at_front.sum())),
        (OBA, elements[last].z, oba),
    ]
    going = oba
    for index in range(last + 1, len(elements)):
        name = f"{_LABEL_PREFIX}{index}"
        going -= lost.get(name, 0) + lost.get(f"{name} ({OUTSIDE_FIT})", 0)
        counts.append((elements[index].name, elements[index].z, going))
    going -= lost.get(MISSED_IMAGE, 0) + lost.get(OUTSIDE_IMAGE_OPENING, 0)
    counts.append((IMAGE_PLANE, state.image_z, going))
    if state.detector is not None:
        counts.append((DETECTOR, state.image_z, going - lost.get(BESIDE_DETECTOR, 0)))
    return counts


def _mean_and_error(values: list[float]) -> tuple[float, float]:
    values_array = np.asarray(values, dtype=float)
    if np.isnan(values_array).any():
        return math.nan, math.nan
    error = (
        float(np.std(values_array, ddof=1) / math.sqrt(values_array.size))
        if values_array.size > 1
        else math.nan
    )
    return float(np.mean(values_array)), error


def _named_loss(state: OpticalState, place: str) -> str:
    """A loss's place with each element's own name and index back."""
    if not place.startswith(_LABEL_PREFIX):
        return place
    number, _, rest = place[len(_LABEL_PREFIX) :].partition(" ")
    index = int(number)
    named = f"{state.elements[index].name} (element {index})"
    return f"{named} {rest}" if rest else named


def _escape_statistics(traced: list[PhantomObjectiveRays]) -> dict[str, float]:
    emitted = sum(each.escaped.emitted for each in traced)
    statistics = {
        fate: sum(each.escaped.fates[fate] for each in traced) / emitted
        for fate in traced[0].escaped.fates
    }
    statistics["reflected_back"] = sum(each.escaped.reflected_back for each in traced) / emitted
    statistics["trapped_above_tissue"] = (
        sum(int((~each.above_tissue).sum()) for each in traced) / emitted
    )
    counts = np.concatenate([each.escaped.scatter_count for each in traced])
    statistics["mean_scatter_count"] = float(counts.mean()) if counts.size else math.nan
    return statistics


def _depth_collection(
    state: OpticalState,
    optic: Optic,
    depth_um: float,
    traced: list[PhantomObjectiveRays],
) -> DepthCollection:
    """Turn each replicate's losses behind the objective into arrivals at each place."""
    numbered = _numbered(state)
    downstream = [_behind_objective(numbered, optic, each.leaving) for each in traced]
    per_replicate = [
        _replicate_counts(state, each, _lost_counts(behind.lost_at))
        for each, behind in zip(traced, downstream)
    ]
    emitted = [each.escaped.emitted for each in traced]
    oba = [counts[1][2] for counts in per_replicate]
    result = DepthCollection(depth_um, photons=sum(emitted))
    for position, (place, z_mm, _count) in enumerate(per_replicate[0]):
        counts = [replicate[position][2] for replicate in per_replicate]
        of_emitted = _mean_and_error([count / total for count, total in zip(counts, emitted)])
        of_oba = _mean_and_error(
            [count / total if total else math.nan for count, total in zip(counts, oba)]
        )
        result.places.append(
            PlaceArrival(place, z_mm, of_emitted[0], of_oba[0], of_emitted[1], of_oba[1])
        )

    collected = sum(oba)
    if collected:
        lost = _lost_counts(np.concatenate([each.lost_at for each in downstream]))
        result.losses = {
            _named_loss(state, place): count / collected
            for place, count in sorted(lost.items(), key=lambda item: -item[1])
        }
        result.outside_fit = sum(int(each.leaving.outside_fit.sum()) for each in traced) / collected
    result.escape = _escape_statistics(traced)
    return result


def compute_scattered_collection(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    depths_um: Sequence[float] | None = None,
    photons: int = PHOTONS,
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> ScatteredCollection:
    """The light from a tissue phantom arriving at each place of the design, at each depth
    (issue #18; see the module's description).

    Parameters
    ----------
    state : OpticalState
        The design: object points as its fields, the source plane at (or a hair in front of a
        coverslip on) the tissue top, the objective's back aperture marked.
    phantom, emitter : TissuePhantom, Emitter
        The tissue, and where in it the light starts. The rays are traced at the phantom's
        wavelength.
    depths_um : sequence of float, optional
        Depths of the emitter's top face; the emitter's own depth if left out.
    photons : int
        Emitted at each depth, shared evenly over the replicates.
    replicates : int
        Independent runs (seeds ``seed`` to ``seed + replicates - 1``); with one there is no
        uncertainty.
    seed : int
        The first replicate's Stage A seed.
    """
    result = ScatteredCollection(phantom, emitter)
    reason = collection.unavailable_reason(state)
    if reason:
        result.unavailable_reason = reason
        return result
    result.objective = state.elements[objective_element_index(state)].name
    optic = build_optic(state)
    result.tissue_top = tissue_top(state, optic, phantom.wavelength_nm)
    for depth_um in [emitter.depth_um] if depths_um is None else list(depths_um):
        at_depth = replace(emitter, depth_um=float(depth_um))
        traced = phantom_objective_rays(state, phantom, at_depth, photons, replicates, seed)
        result.depths.append(_depth_collection(state, optic, float(depth_um), traced))
    result.notes = _notes(state, result)
    return result


def _notes(state: OpticalState, result: ScatteredCollection) -> list[str]:
    """What the shares assume, for this design and phantom."""
    phantom, emitter, top = result.phantom, result.emitter, result.tissue_top
    assert top is not None
    size = (
        f"a disc of radius {emitter.radius_um:g} um"
        if emitter.shape == "disc"
        else f"a box {emitter.size_x_um:g} x {emitter.size_y_um:g} um"
    )
    notes = [
        f"Phantom {phantom.name}: l_s {phantom.scattering_length_um:g} um, g "
        f"{phantom.anisotropy_g:g}, n {phantom.refractive_index:g}, traced at "
        f"{phantom.wavelength_nm:g} nm; emitter {size}, {emitter.thickness_um:g} um thick, "
        "centred on the axis, emitting equally in all directions",
        (
            f"Tissue top: the front of {top.window} (n {top.medium_above_index:.4f} above)"
            if top.window
            else f"Tissue top: the source plane (n {top.medium_above_index:.4f} above, no coverslip)"
        ),
        f"OFA: still going after the front surface of "
        f"{state.elements[objective_front_element(state)].name}; OBA: after {result.objective} "
        "(the back aperture where one is marked, else the first element)",
        "Geometric shares: no glass, coating or Fresnel loss at the design's surfaces",
    ]
    if top.window and abs(top.source_gap_index - phantom.refractive_index) > INDEX_NOTE_TOLERANCE:
        notes.append(
            f"The source gap holds a medium of n {top.source_gap_index:.4f}, not the tissue's "
            f"{phantom.refractive_index:g}: the light crosses it between the tissue and {top.window}"
        )
    if {light.wavelength_nm for light in state.fields} != {phantom.wavelength_nm}:
        notes.append(
            f"The fields' wavelengths differ from the phantom's {phantom.wavelength_nm:g} nm, "
            "at which the rays are traced"
        )
    trapped = max((each.escape["trapped_above_tissue"] for each in result.depths), default=0.0)
    if trapped > 0.0:
        notes.append(
            f"Up to {100.0 * trapped:.1f}% of the light emitted is totally reflected between the "
            "tissue and the objective: lost here, though it would go back into the tissue"
        )
    outside = max((each.outside_fit for each in result.depths), default=0.0)
    if outside > 0.0:
        notes.append(
            "Some light falls outside the beam a black box in the objective was fitted to "
            f"({100.0 * outside:.1f}% as much as leaves it): counted as not collected"
        )
    caps = sum(each.escape.get("event_cap", 0.0) for each in result.depths)
    if caps:
        notes.append("Some photons were still travelling when Stage A's event cap ran out")
    return notes
