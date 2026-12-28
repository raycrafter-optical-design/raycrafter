"""Light from a scattering tissue phantom, followed through the objective and the collection path.

The two stages of the tissue-phantom plan (2p_tissue_phantom WP3, issues #17 and #18 there):

- **Stage A** (``tissue_scattering.escaping_photons``): photons from an emitter in the tissue
  random-walk until they leave through its top surface, with their direction *in the tissue*.
  It does not depend on the optics, so it is kept by what it does depend on (``_stage_a``).
- **Stage B** (here): those photons become rays and are traced through what is above the
  tissue (a coverslip window, the immersion), the objective and the rest of the design.

**The tissue top.** The phantom, the emitter and the design are given separately: nothing here
reads the phantom from the design. Where the design puts the tissue (``tissue_top``):

- If the first element with a surface is a window whose front is within COVERSLIP_GAP_MM of
  the source plane, it is the coverslip: the tissue fills the gap up to it, and its front face
  is the tissue top.
- Otherwise (a phantom with no coverslip) the tissue top is the source plane, under the source
  gap's medium (the immersion when water dipping, air for a dry objective): the light leaves
  the tissue straight into it. This is the coverslip case with no glass layer: the same flat
  stack, Fresnel and total internal reflection at the tissue's own face. A window farther away
  (a filter, an objective's flat front) is not taken as a coverslip, and a note says so.
- A source gap that holds the tissue itself (``source_gap_holds_tissue``: the medium
  ``set_tissue_phantom`` put there, judged by where it came from, never by its index) with
  no coverslip on the source plane says nothing about what is above the tissue: that design is
  refused (``phantom_unavailable_reason``). Any other medium, of the tissue's index or not, is
  what is above the tissue: water over a phantom of water's index, or an index-matched
  immersion over cleared tissue, is a face that reflects nothing.

Stage A owns the flat layers between the tissue and the objective (``TissueTop.layers_above``,
as (index, thickness) from the tissue up): the coverslip, else the source gap, then the leading
windows and the gaps behind them, the last being the medium in front of the objective. Under a
coverslip, a source gap whose index is not the tissue's comes first, with no thickness, as Stage
B refracts into it. Far windows are taken as infinitely wide and bare (their coatings are not
used: raycrafter#316). It
reflects at each of their faces (Fresnel, and total internal reflection where there is no
refracted ray), and light the layers send back goes into the tissue, moved sideways by its runs
through them, to scatter and escape later (2p_tissue_phantom #32: the coverslip's back face; #25:
the air between a coverslip and an air objective such as the Cousa). Stage B traces the same
layers again, geometrically, so nothing is counted twice.

Each escaping photon is refracted (Snell, a flat face) from the tissue into the source gap's
medium (no change if that is the tissue's own index), then stepped back along its direction to
the source plane, as ``field_launch.rays_through_reference`` does, so that it crosses the tissue
top where it escaped. The design's surfaces do the rest of the refraction; nothing is refracted
twice. Light lost between the tissue and the objective is reported in two shares:

- ``trapped_tir_above_tissue``: totally reflected on the way. Stage A allows for the flat
  layers, so this is normally none; it is lost here, though really it would go back into the
  tissue;
- ``lost_at_coverslip_rim``: stopped by the rim of a window in front of the objective.

**The objective** is the elements up to the marked back aperture (``collection``). With none
marked, ``collection`` would take the first element, the coverslip here; this analysis takes
the first element that is not a window instead, and says so in a note.

**The places** (``PlaceArrival``), in z order, each as a share of all the light emitted (4 pi)
and of the light leaving the objective:

- the **objective front aperture** (OFA): still going after the first surface of the
  objective's first element that is not a window (inside its clear aperture);
- the **objective back aperture** (OBA): still going after the objective's last surface
  (``collection.objective_last_surface``; the light ``collection`` calls *collected*), placed at
  that element's ``back_z``;
- each element behind the objective, as "<name> (element <index>)": still going after its
  last surface;
- the image plane, inside its clear opening; the detector, if there is one.

The rays leaving the objective are traced on by ``collection._behind_objective``, unchanged.
Its losses (``lost_at``) are turned into the arrivals above. The shares ``fraction_of_emitted``
and ``fraction_of_oba`` are geometric: photons counted, with no loss in glass or at its faces.
Each place also has its light with the glass and coating losses behind the objective
(``PlaceArrival.with_losses``, #540): every photon's own, at each face at its own angle and along
its own path in the glass (``scattered_flux``); the objective's are left out, as for the light
delivered. The sampling uncertainty is the spread of ``replicates`` independent runs
(each its own Stage A seed).

**Kept results** (``_kept``, least recently used first out, within KEPT_BYTES): each Stage A
run, and each depth's rays at the OBA (only those still going there, with the counts in front),
keyed by the objective, phantom, emitter (with its depth) and sampling. A sweep of tens of
depths at the paper's 5e5 photons fits, so a change behind the objective traces only the rest,
and a change in the objective reuses Stage A. It is this module's own cache, so a sweep does
not push out what ``collection`` keeps for the window. It has no Qt code.
"""

from __future__ import annotations

import dataclasses
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import collection
from raycrafter.core.collection import (
    BESIDE_DETECTOR,
    DETECTOR_HOUSING,
    MISSED_IMAGE,
    OUTSIDE_DETECTOR_NA,
    OUTSIDE_FIT,
    OUTSIDE_IMAGE_OPENING,
    RAY_NAMES,
    _behind_objective,
    _objective_key,
    _ObjectiveRays,
    _through_objective,
    objective_element_index,
    objective_only,
)
from raycrafter.core.field_launch import (
    local_z,
    transmitted,
)
from raycrafter.core.media import medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.prescription import (
    D_LINE,
    model_glass_name,
)
from raycrafter.core.ray_losses import DesignLosses, design_losses
from raycrafter.core.scattered_flux import (
    CentralShares,
    PlaceFlux,
    ReplicateLight,
    central_shares,
    place_fluxes,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tissue_scattering import (
    Emitter,
    EscapedPhotons,
    TissuePhantom,
    escaping_photons,
)
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog.catalog import LensCatalog

# Emitted at each depth, all replicates together (as ``compute_collection``'s rays); each
# replicate's share is rounded up to a power of two, which a Sobol sequence wants.
PHOTONS = 131_072
REPLICATES = 4  # independent runs: their spread is the uncertainty
SEED = 17  # replicate r uses SEED + r
# A first window whose front is this close behind the source plane is the coverslip (plan
# decision 2 puts the source plane a hair in front of it)
COVERSLIP_GAP_MM = 0.01
# A source gap under a coverslip within this of the tissue's index is the tissue: no face
TISSUE_INDEX_TOLERANCE = 1.0e-4
# The phantom's medium is a model glass with water's Abbe number (the plan's choice, §3
# decision 2)
TISSUE_ABBE_NUMBER = 55.8
# A source gap whose index differs from the tissue's by more than this, under a coverslip, is
# noted: the light crosses a layer of it between the tissue and the coverslip.
INDEX_NOTE_TOLERANCE = 1.0e-3
# What the kept Stage A runs and rays may hold. At 5e5 photons per depth a Stage A run of a
# replicate is about 5 MB and a depth's rays at the OBA about 6 MB: about 30 MB a depth.
KEPT_BYTES = 1_000_000_000

OFA = "objective front aperture (OFA)"
OBA = "objective back aperture (OBA)"
IMAGE_PLANE = "image plane (inside its clear opening)"
DETECTOR = "detector"


@dataclass(frozen=True)
class TissueTop:
    """Where the design puts the top of the tissue, and what is above it."""

    z_mm: float  # on the bench
    # The flat layers up to the objective, (index, thickness in mm) from the tissue up; the
    # last is the medium in front of the objective (Stage A's ``layers_above``)
    layers_above: tuple[tuple[float, float], ...]
    source_gap_index: float  # the medium the rays are launched in
    window: str  # the coverslip's name, "" for none
    # A first window too far from the source plane to be the coverslip, "" for none
    not_coverslip: str = ""


@dataclass
class PlaceArrival:
    """The light still going at one place (shares from 0 to 1; NaN with none at the OBA)."""

    place: str
    z_mm: float
    fraction_of_emitted: float  # of all the light emitted (4 pi)
    fraction_of_oba: float  # of the light leaving the objective
    standard_error_of_emitted: float  # from the spread of the replicates (NaN with one)
    standard_error_of_oba: float
    # The same light with the glass and coating losses behind the objective (#540); all NaN
    # where they are not known (``DepthCollection.losses_reason``) and in front of the OBA
    with_losses: PlaceFlux = field(default_factory=PlaceFlux)


@dataclass
class KindStats:
    """The ballistic (never scattered) or the scattered photons of those the objective collects:
    how many go on to each place, and how they focus (all replicates pooled).

    ``survival`` is for each of the depth's ``places`` the share of this kind's photons at the OBA
    still going there (NaN at the OFA, and with none). The focus is measured about the ideal
    image of each photon's own emission point (#339), so the emitter's size does not count: at
    each plane, offset from the image plane (``defocus_mm``, positive = behind), the map
    position = A * emission point + b is fitted to the *ballistic* photons (``fit_on``), and the
    kind's blur is the residual of its photons from that map. ``rms_um`` is the RMS of the
    residual radius, ``ee50_um`` the radius holding half the photons, and ``best_defocus_mm`` /
    ``best_ee50_defocus_mm`` the offsets of their smallest (NaN if at the end of the span).
    ``best_focus_mm`` is the RMS's, except where the wings dominate it (the RMS at its smallest
    over ``WINGS_RATIO`` times the EE50 at its smallest; 1.2 for a Gaussian blur) and the scattered
    light's focus is the EE50's (``best_basis``); the ballistic one is always the RMS, as a
    sequential through-focus has it.
    ``radius_edges_mm`` and ``radius_share`` histogram the residual radius at the image plane (bins
    shared by the kinds, first from 0, the rest even in the logarithm), as shares of the kind's photons
    at the OBA. ``focus_note`` says how the map was fitted when
    that was not on the ballistic photons.
    """

    name: str
    share_of_oba: float
    survival: list[float] = field(default_factory=list)
    defocus_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rms_um: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ee50_um: np.ndarray = field(default_factory=lambda: np.zeros(0))
    best_defocus_mm: float = math.nan
    best_ee50_defocus_mm: float = math.nan
    best_focus_mm: float = math.nan  # the offset the kind is said to focus at, by ``best_basis``
    best_basis: str = "RMS"  # "RMS", or "EE50" where the RMS is dominated by the wings
    radius_edges_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    radius_share: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fit_on: str = "ballistic"
    focus_note: str = ""
    # The angle to the axis of the photons as they leave the objective (degrees; bins shared by
    # the kinds), as shares of the kind's photons at the OBA
    angle_edges_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    angle_share: np.ndarray = field(default_factory=lambda: np.zeros(0))


@dataclass
class DepthCollection:
    """What arrives where, for the emitter at one depth."""

    depth_um: float
    photons: int  # emitted, all replicates together
    places: list[PlaceArrival] = field(default_factory=list)
    # Of the light leaving the objective, the share lost at each place behind it, largest first
    losses: dict[str, float] = field(default_factory=dict)
    # As shares of the light emitted: each fate of ``EscapedPhotons``, "reflected_back"
    # (events per photon), "trapped_tir_above_tissue", "lost_at_coverslip_rim"; and
    # "mean_scatter_count" of the escaped photons
    escape: dict[str, float] = field(default_factory=dict)
    # The light outside the beam a black box in the objective was fitted to, over the light
    # leaving the objective (``collection.OUTSIDE_FIT``)
    outside_fit: float = 0.0
    # "ballistic" and "scattered", for the report's comparison
    by_kind: dict[str, KindStats] = field(default_factory=dict)
    # Why the places have no light with losses (``PlaceArrival.with_losses``); "" if they have
    losses_reason: str = ""
    # A maker's broadband coating is among the faces: its loss at an angle is assumed
    has_unknown_coating: bool = False

    @property
    def last_share(self) -> float:
        """Of the light the objective collects, the share at the last place (the detector, else
        the image plane): with the glass and coating losses where they are known."""
        last = self.places[-1]
        known = math.isfinite(last.with_losses.of_oba)
        return last.with_losses.of_oba if known else last.fraction_of_oba

    @property
    def last_share_error(self) -> float:
        """The standard error of ``last_share``."""
        last = self.places[-1]
        known = math.isfinite(last.with_losses.of_oba)
        return last.with_losses.standard_error_of_oba if known else last.standard_error_of_oba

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
class ObjectiveTrace:
    """Every escaped photon of one run, traced through the objective (masks in its order)."""

    escaped: EscapedPhotons
    rays: RealRays  # after the objective's last surface, in the objective's own frame
    totally_reflected: np.ndarray  # between the tissue and the objective
    stopped: np.ndarray  # by a window's rim in front of the objective
    at_front: np.ndarray  # still going at the OFA
    collected: np.ndarray  # still going at the OBA
    outside_fit: np.ndarray  # outside the beam a black box in the objective was fitted to
    top: TissueTop  # where the photons left the tissue, and the layers above it


@dataclass
class PhantomObjectiveRays:
    """One replicate's photons: Stage A's tally, and the rays still going at the OBA."""

    emitted: int
    fates: dict[str, int]  # ``EscapedPhotons.fates``
    reflected_back: int
    scatter_events: int  # summed over the escaped photons
    trapped_tir: int  # totally reflected between the tissue and the objective
    lost_at_rim: int  # stopped by a window's rim in front of the objective
    at_front: int  # still going at the OFA
    outside_fit: int  # outside the beam a black box in the objective was fitted to
    # Only the rays still going at the OBA (``collected`` all True), in the whole design's frame
    leaving: _ObjectiveRays
    ballistic_at_back: int = 0  # of those at the OBA, the photons that never scattered
    # Which of the rays at the OBA never scattered (``leaving``'s order)
    ballistic: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # Where each of those rays was emitted (mm from the box centre; NaN if not known)
    origin_x_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    origin_y_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def at_back(self) -> int:
        """Still going at the OBA."""
        return int(self.leaving.collected.size)


# ---------------------------------------------------------------- kept results


def _size_bytes(value: Any) -> int:
    """The memory held by the arrays in a kept result (dataclasses, dicts and lists searched)."""
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return sum(_size_bytes(getattr(value, each.name)) for each in dataclasses.fields(value))
    if isinstance(value, dict):
        return sum(_size_bytes(each) for each in value.values())
    if isinstance(value, list | tuple):
        return sum(_size_bytes(each) for each in value)
    return 0


class _KeptByBytes:
    """Results kept by key, the least recently used dropped first once they hold more than
    ``budget_bytes`` (one larger than that is returned but not kept)."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget_bytes = budget_bytes
        self._entries: OrderedDict[tuple, tuple[Any, int]] = OrderedDict()
        self._lock = threading.Lock()  # an agent's tool may run beside the window
        self._under_way: dict[tuple, threading.Event] = {}  # keys being worked out now
        self.held_bytes = 0

    def get(self, key: tuple, work: Callable[[], Any]) -> Any:
        """``work()``, kept by ``key``. A caller asking for a key another thread is working out
        waits for that result rather than repeating the work (the window's phantom views ask
        for the same runs together)."""
        while True:
            with self._lock:
                if key in self._entries:
                    self._entries.move_to_end(key)
                    return self._entries[key][0]
                under_way = self._under_way.get(key)
                if under_way is None:
                    self._under_way[key] = threading.Event()
                    break
            under_way.wait()  # then look again: kept, or (failed or too large) work it out
        try:
            value = work()
            size = _size_bytes(value)
            with self._lock:
                if size <= self.budget_bytes and key not in self._entries:
                    self._entries[key] = (value, size)
                    self.held_bytes += size
                    while self.held_bytes > self.budget_bytes:
                        _old_key, (_old, old_size) = self._entries.popitem(last=False)
                        self.held_bytes -= old_size
        finally:
            with self._lock:
                self._under_way.pop(key).set()
        return value

    def clear(self) -> None:
        """Forget everything kept."""
        with self._lock:
            self._entries.clear()
            self.held_bytes = 0

    def __len__(self) -> int:
        return len(self._entries)


_kept = _KeptByBytes(KEPT_BYTES)


# ---------------------------------------------------------------- the design and the tissue top


def _first_non_window(state: OpticalState) -> int | None:
    return next(
        (
            index
            for index, element in enumerate(state.elements)
            if element.surface_count and not is_window(element)
        ),
        None,
    )


def _with_objective(state: OpticalState) -> OpticalState:
    """The design with its back aperture marked: as it is if one is, else (on a copy) the first
    element with a surface that is not a window, so a coverslip is never the objective."""
    if any(element.is_back_aperture for element in state.elements):
        return state
    index = _first_non_window(state)
    if index is None:
        return state
    elements = list(state.elements)
    elements[index] = replace(elements[index], is_back_aperture=True)
    return replace(state, elements=elements)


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


def _is_coverslip(state: OpticalState, windows: list[int]) -> bool:
    return bool(windows) and state.elements[windows[0]].z - state.source_z <= COVERSLIP_GAP_MM


def oba_z_mm(state: OpticalState) -> float:
    """Where the OBA is on the bench: the back of the objective's last element (with no back
    aperture marked, of the first element that is not a window, as everywhere here)."""
    marked = _with_objective(state)
    return marked.elements[objective_element_index(marked)].back_z


def has_coverslip(state: OpticalState) -> bool:
    """True if a window lies on the source plane (within COVERSLIP_GAP_MM): the coverslip on
    the tissue, which then fills the source gap (``tissue_top``)."""
    return _is_coverslip(state, _leading_windows(state))


def coverslip_element(state: OpticalState) -> int | None:
    """The index of the coverslip on the source plane (``has_coverslip``), None for none."""
    windows = _leading_windows(state)
    return windows[0] if _is_coverslip(state, windows) else None


def tissue_top_z(state: OpticalState) -> float:
    """z of the tissue's top (mm): the coverslip's front, or with none the source plane."""
    index = coverslip_element(state)
    return state.source_z if index is None else state.elements[index].z


def _flat_layers(
    state: OpticalState, optic: Optic, wavelength_nm: float, first: int, top_z: float
) -> tuple[tuple[float, float], ...]:
    """(index, thickness in mm) of each flat layer from the tissue top at ``top_z`` up to the
    objective's front, from element ``first`` on: the gaps' media and the windows' glass (an
    aperture changes only the medium behind it). Neighbours of equal index are one layer, as
    there is no face between them. The last layer is the gap in front of the objective."""
    front = _first_non_window(state)
    front = len(state.elements) if front is None else front
    front_z = state.elements[front].z if front < len(state.elements) else state.image_z
    layers: list[tuple[float, float]] = []
    medium = medium_index(state.medium_at_source(), wavelength_nm)
    position = top_z
    for index in range(first, front):
        element = state.elements[index]
        if element.z > position:
            layers.append((medium, element.z - position))
        if element.surface_count and is_window(element):
            glass = optic.surfaces.surfaces[state.surface_range(index)[0]].material_post
            glass_index = float(np.ravel(glass.n(wavelength_nm / 1000.0))[0])
            layers.append((glass_index, element.back_z - element.z))
        position = max(position, element.back_z)
        medium = medium_index(state.medium_behind(index), wavelength_nm)
    layers.append((medium, max(front_z - position, 0.0)))
    return _merged(layers)


def _merged(layers: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """The layers with neighbours of equal index joined into one (no face between them)."""
    merged: list[tuple[float, float]] = []
    for layer_index, thickness in layers:
        if merged and merged[-1][0] == layer_index:
            merged[-1] = (layer_index, merged[-1][1] + thickness)
        else:
            merged.append((layer_index, thickness))
    return tuple(merged)


def tissue_top(
    state: OpticalState, optic: Optic, wavelength_nm: float, tissue_index: float
) -> TissueTop:
    """Where the tissue's top is and what is above it (see the module's description).

    ``optic`` is the system of ``state`` or of its objective (``objective_only``)."""
    source_gap_index = medium_index(state.medium_at_source(), wavelength_nm)
    windows = _leading_windows(state)
    if _is_coverslip(state, windows):
        # The tissue fills the source gap up to the coverslip, so the layers start with it.
        coverslip = state.elements[windows[0]]
        layers = _flat_layers(state, optic, wavelength_nm, windows[0], coverslip.z)
        if abs(source_gap_index - tissue_index) > TISSUE_INDEX_TOLERANCE:
            # Stage B refracts the light into the source gap's medium on its way to the
            # coverslip (``_launched``), so Stage A has that face too. The layer has no
            # thickness: the rays cross the coverslip's front where the photons escaped.
            layers = _merged(((source_gap_index, 0.0), *layers))
        return TissueTop(coverslip.z, layers, source_gap_index, coverslip.name)
    # The elements behind the source plane, as for ``OpticalState.medium_at_source``
    first = next(
        (
            index
            for index, element in enumerate(state.elements)
            if not state.is_in_front_of_source(element)
        ),
        len(state.elements),
    )
    layers = _flat_layers(state, optic, wavelength_nm, first, state.source_z)
    far = state.elements[windows[0]].name if windows else ""
    return TissueTop(state.source_z, layers, source_gap_index, "", far)


def phantom_unavailable_reason(state: OpticalState, phantom: TissuePhantom) -> str:
    """Why the light from a phantom means nothing for this design ("" if it does)."""
    reason = collection.unavailable_reason(state)
    if reason:
        return reason
    if _first_non_window(state) is None:
        return "No objective: every element is a window"
    if source_gap_holds_tissue(state, phantom) and not has_coverslip(state):
        return (
            "The source gap holds the tissue itself (the medium set_tissue_phantom put there "
            "under a coverslip) and there is no coverslip on the source plane, so nothing "
            "says what is above the tissue. "
            "Fill the source gap with what is above it (the immersion medium, or air for a dry "
            "objective; set_tissue_phantom again puts back the medium it replaced), or put a "
            f"coverslip window within {COVERSLIP_GAP_MM:g} mm of the source plane"
        )
    return ""


def phantom_medium(phantom: TissuePhantom) -> str:
    """The phantom's tissue as a medium: a model glass whose index at the phantom's
    wavelength is the phantom's index, with water's Abbe number (``TISSUE_ABBE_NUMBER``)."""
    target = phantom.refractive_index
    index_d = target
    for _step in range(3):  # n(wavelength) is nearly linear in n_d: this converges at once
        found = medium_index(
            model_glass_name(index_d, TISSUE_ABBE_NUMBER, D_LINE), phantom.wavelength_nm
        )
        index_d += target - found
    return model_glass_name(round(index_d, 6), TISSUE_ABBE_NUMBER, D_LINE)


def source_gap_holds_tissue(state: OpticalState, phantom: TissuePhantom) -> bool:
    """True if the medium of the source gap is the tissue: the medium ``set_tissue_phantom``
    put there (``OpticalState.source_gap_tissue``), still unchanged. With none recorded (put
    back by hand), only this phantom's ``phantom_medium`` itself. Judged by where the medium
    came from, never by its index or kind: an immersion of the tissue's index (water over a
    phantom of water's index, an index-matched immersion over cleared tissue) or a water-like
    gel is what is above the tissue."""
    gap_medium = state.medium_at_source()
    if state.source_gap_tissue is not None:
        return gap_medium == state.source_gap_tissue
    try:
        return gap_medium == phantom_medium(phantom)
    except ValueError:  # no model glass has the phantom's index (n 1): it cannot be there
        return False


def _stage_a(
    phantom: TissuePhantom,
    emitter: Emitter,
    photons: int,
    seed: int,
    layers_above: Sequence[tuple[float, float]],
) -> EscapedPhotons:
    """``escaping_photons``, kept (``_kept``): it needs no optics. The last layer's thickness
    (the working distance) is not used, so it is not part of the key: moving the objective
    reuses Stage A."""
    layers = tuple((float(index), float(thickness)) for index, thickness in layers_above)
    key = (
        "stage A",
        phantom,
        emitter,
        photons,
        seed,
        tuple((round(index, 9), round(thickness, 9)) for index, thickness in layers[:-1]),
        round(layers[-1][0], 9),
    )
    return _kept.get(
        key,
        lambda: escaping_photons(phantom, emitter, photons, layers_above=layers, seed=seed),
    )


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
    back_mm = top.z_mm - state.source_z  # 0 with no coverslip: the source plane is the top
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


def _finite_directions(rays: RealRays) -> np.ndarray:
    return np.logical_and.reduce(
        [np.isfinite(np.asarray(getattr(rays, name), dtype=float)) for name in "LMN"]
    )


def _through_front(
    objective: OpticalState, optic: Optic, rays: RealRays
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace the rays to the objective's front surface; return which were totally reflected
    on the way (no refracted ray: Optiland's direction becomes NaN, or none at the launch),
    which were stopped by a rim in front of the objective, and which are still going after the
    front surface (the OFA)."""
    front_surface = objective.surface_range(objective_front_element(objective))[0]
    surfaces = optic.surfaces.surfaces
    totally_reflected = ~transmitted(rays)  # no refracted ray into the source gap
    stopped = np.zeros_like(totally_reflected)
    for surface in surfaces[:front_surface]:
        going = transmitted(rays)
        surface.trace(rays, record=False)
        lost = going & ~transmitted(rays)
        directions = _finite_directions(rays)
        totally_reflected |= lost & ~directions
        stopped |= lost & directions
    surfaces[front_surface].trace(rays, record=False)
    return totally_reflected, stopped, transmitted(rays)


def _trace_escaped(
    objective: OpticalState,
    optic: Optic,
    phantom: TissuePhantom,
    escaped: EscapedPhotons,
    top: TissueTop,
) -> ObjectiveTrace:
    """Escaped photons traced through the objective alone (``optic`` is its system)."""
    wavelength_um = phantom.wavelength_nm / 1000.0
    launched = _launched(objective, optic, escaped, top, phantom.refractive_index, wavelength_um)
    totally_reflected, stopped, at_front = _through_front(objective, optic, _copy(launched))
    rays, collected, outside_fit = _through_objective(objective, optic, launched)
    return ObjectiveTrace(
        escaped, rays, totally_reflected, stopped, at_front, collected & at_front, outside_fit, top
    )


def objective_trace(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    photons: int,
    seed: int = SEED,
) -> ObjectiveTrace:
    """One run of ``photons`` photons through the design's objective, every photon kept (not
    cached; for looking at where the light goes, photon by photon)."""
    state = _with_objective(state)
    objective = objective_only(state)
    optic = build_optic(objective)
    top = tissue_top(objective, optic, phantom.wavelength_nm, phantom.refractive_index)
    escaped = _stage_a(phantom, emitter, photons, seed, top.layers_above)
    return _trace_escaped(objective, optic, phantom, escaped, top)


def _traced_replicate(
    objective: OpticalState,
    optic: Optic,
    phantom: TissuePhantom,
    escaped: EscapedPhotons,
    top: TissueTop,
) -> PhantomObjectiveRays:
    """One replicate traced through the objective, only the rays at the OBA kept."""
    trace = _trace_escaped(objective, optic, phantom, escaped, top)
    collected = trace.collected
    # In the frame of the whole design, whose first surfaces are the objective's
    z_shift_mm = local_z(objective, optic, 0.0)
    leaving = _ObjectiveRays(
        point_x_mm=np.empty(0),
        point_y_mm=np.empty(0),
        rays={
            name: np.array(getattr(trace.rays, name), dtype=float)[collected]
            - (z_shift_mm if name == "z" else 0.0)
            for name in RAY_NAMES
        },
        collected=np.ones(int(collected.sum()), dtype=bool),
        angle_deg=np.degrees(np.arccos(np.clip(escaped.N[collected], -1.0, 1.0))),  # in tissue
    )
    return PhantomObjectiveRays(
        emitted=escaped.emitted,
        fates=dict(escaped.fates),
        reflected_back=escaped.reflected_back,
        scatter_events=int(escaped.scatter_count.sum()),
        trapped_tir=int(trace.totally_reflected.sum()),
        lost_at_rim=int(trace.stopped.sum()),
        at_front=int(trace.at_front.sum()),
        outside_fit=int(trace.outside_fit.sum()),
        leaving=leaving,
        ballistic_at_back=int((escaped.scatter_count[collected] == 0).sum()),
        ballistic=escaped.scatter_count[collected] == 0,
        origin_x_mm=escaped.origin_x_mm[collected],
        origin_y_mm=escaped.origin_y_mm[collected],
    )


def photons_per_replicate(photons: int, replicates: int) -> int:
    """Each replicate's photons: ``photons / replicates`` rounded up to a power of two."""
    if photons < 1 or replicates < 1:
        raise ValueError("photons and replicates must be at least 1")
    return 2 ** max(0, math.ceil(math.log2(photons / replicates)))


def phantom_objective_rays(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    photons: int = PHOTONS,
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> list[PhantomObjectiveRays]:
    """Each replicate's phantom photons traced through the design's objective (issue #17).

    Stage A runs once per replicate (seed ``seed + r``, ``photons_per_replicate`` photons),
    reflecting as the layers above the tissue have it (``tissue_top``); its rays are launched on
    the source plane and traced through the objective (``collection.objective_only``; with no
    back aperture marked, up to the first element that is not a window), recording the OFA and
    the OBA. Kept (``_kept``) by the objective, the phantom, the emitter (its depth included)
    and the sampling.
    """
    state = _with_objective(state)
    per_replicate = photons_per_replicate(photons, replicates)
    key = ("objective", _objective_key(state), phantom, emitter, per_replicate, replicates, seed)

    def work() -> list[PhantomObjectiveRays]:
        objective = objective_only(state)
        optic = build_optic(objective)
        top = tissue_top(objective, optic, phantom.wavelength_nm, phantom.refractive_index)
        runs = []
        for replicate in range(replicates):
            escaped = _stage_a(phantom, emitter, per_replicate, seed + replicate, top.layers_above)
            runs.append(_traced_replicate(objective, optic, phantom, escaped, top))
        return runs

    return _kept.get(key, work)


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


def _element_place(state: OpticalState, index: int) -> str:
    return f"{state.elements[index].name} (element {index})"


def _lost_counts(lost_at: np.ndarray) -> dict[str, int]:
    places, counts = np.unique(lost_at[lost_at != ""].astype(str), return_counts=True)
    return dict(zip(places.tolist(), counts.tolist()))


def _replicate_counts(
    state: OpticalState,
    traced: PhantomObjectiveRays,
    lost: dict[str, int],
    at_back: int | None = None,
) -> list[tuple[str, float, int]]:
    """(place, z, rays still going there) for one replicate, in z order; for ``at_back`` of its
    rays at the OBA only, if given (the OFA's count is then NaN-like, -1)."""
    elements = state.elements
    last = objective_element_index(state)
    back = traced.at_back if at_back is None else at_back
    counts = [
        (
            OFA,
            elements[objective_front_element(state)].z,
            traced.at_front if at_back is None else -1,
        ),
        (OBA, elements[last].back_z, back),
    ]
    going = back
    for index in range(last + 1, len(elements)):
        name = f"{_LABEL_PREFIX}{index}"
        going -= lost.get(name, 0) + lost.get(f"{name} ({OUTSIDE_FIT})", 0)
        counts.append((_element_place(state, index), elements[index].z, going))
    going -= sum(
        lost.get(place, 0) for place in (DETECTOR_HOUSING, MISSED_IMAGE, OUTSIDE_IMAGE_OPENING)
    )
    counts.append((IMAGE_PLANE, state.image_z, going))
    if state.detector is not None:
        missed = lost.get(BESIDE_DETECTOR, 0) + lost.get(OUTSIDE_DETECTOR_NA, 0)
        counts.append((DETECTOR, state.image_z, going - missed))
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
    named = _element_place(state, int(number))
    return f"{named} {rest}" if rest else named


def _pooled_and_error(counts: list[int], totals: list[int]) -> tuple[float, float]:
    """The share ``sum(counts) / sum(totals)`` (replicates pooled, as the kinds' shares are, so
    that they combine exactly), and its standard error from the spread of the replicates' own
    shares. NaN where the total is nought."""
    total = sum(totals)
    share = sum(counts) / total if total else math.nan
    spread = _mean_and_error(
        [count / each if each else math.nan for count, each in zip(counts, totals)]
    )
    return share, spread[1]


def _escape_statistics(traced: list[PhantomObjectiveRays]) -> dict[str, float]:
    emitted = sum(each.emitted for each in traced)
    statistics = {
        fate: sum(each.fates[fate] for each in traced) / emitted for fate in traced[0].fates
    }
    statistics["reflected_back"] = sum(each.reflected_back for each in traced) / emitted
    statistics["trapped_tir_above_tissue"] = sum(each.trapped_tir for each in traced) / emitted
    statistics["lost_at_coverslip_rim"] = sum(each.lost_at_rim for each in traced) / emitted
    escaped = sum(each.fates["escaped_top"] for each in traced)
    statistics["mean_scatter_count"] = (
        sum(each.scatter_events for each in traced) / escaped if escaped else math.nan
    )
    at_back = sum(each.at_back for each in traced)
    statistics["ballistic_of_oba"] = (
        sum(each.ballistic_at_back for each in traced) / at_back if at_back else math.nan
    )
    statistics["ballistic_of_oba_standard_error"] = _mean_and_error(
        [each.ballistic_at_back / each.at_back if each.at_back else math.nan for each in traced]
    )[1]
    return statistics


@dataclass(frozen=True)
class _GlassLosses:
    """What says how much the glass and coatings behind the objective take: what each photon
    loses on its own way, and the rest along the central ray."""

    of_rays: DesignLosses
    central: CentralShares


def _glass_losses(
    state: OpticalState, wavelength_nm: float, catalog: LensCatalog | None
) -> tuple[_GlassLosses | None, str]:
    """The glass and coating losses behind the objective at the phantom's wavelength; (None,
    why) if they are not known."""
    uncounted = range(objective_element_index(state) + 1)
    central, reason = central_shares(state, wavelength_nm, uncounted, catalog)
    if central is None:
        return None, reason
    of_rays = design_losses(state, wavelength_nm, catalog, leave_out=uncounted)
    return _GlassLosses(of_rays, central), ""


def _stopped_at(state: OpticalState, lost_at: np.ndarray) -> np.ndarray:
    """For each photon leaving the objective, where it stopped, as ``ReplicateLight.stopped_at``
    numbers it (``lost_at`` as ``_behind_objective`` names the places of the numbered design)."""
    count = len(state.elements)
    stage_of = {"": count + 2}
    # The image plane's light is what is past a named detector's housing (``_replicate_counts``)
    stage_of |= dict.fromkeys((DETECTOR_HOUSING, MISSED_IMAGE, OUTSIDE_IMAGE_OPENING), count)
    stage_of |= dict.fromkeys((BESIDE_DETECTOR, OUTSIDE_DETECTOR_NA), count + 1)
    for index in range(count):
        name = f"{_LABEL_PREFIX}{index}"
        stage_of[name] = stage_of[f"{name} ({OUTSIDE_FIT})"] = index
    places, inverse = np.unique(lost_at.astype(str), return_inverse=True)
    stages = np.array([stage_of[place] for place in places.tolist()])
    return stages[inverse]


def _with_losses(
    state: OpticalState,
    result: DepthCollection,
    traced: list[PhantomObjectiveRays],
    downstream: list[Any],
    losses: _GlassLosses,
) -> None:
    """Give each place of ``result`` behind the objective its light with the glass and coating
    losses; the OBA's is its geometric share, the objective's own losses not being counted."""
    light = [
        ReplicateLight(each.emitted, _stopped_at(state, behind.lost_at), behind.passed_by_element)
        for each, behind in zip(traced, downstream)
    ]
    count, last = len(state.elements), objective_element_index(state)
    stage_of = {OBA: last, IMAGE_PLANE: count, DETECTOR: count + 1}
    stage_of.update({_element_place(state, index): index for index in range(last + 1, count)})
    behind_objective = [place for place in result.places if place.place in stage_of]
    fluxes = place_fluxes(
        light, [stage_of[place.place] for place in behind_objective], losses.central
    )
    for place, flux in zip(behind_objective, fluxes):
        place.with_losses = flux
    result.has_unknown_coating = losses.of_rays.has_unknown_coating


def _depth_collection(
    state: OpticalState,
    optic: Optic,
    depth_um: float,
    traced: list[PhantomObjectiveRays],
    losses: _GlassLosses | None = None,
    losses_reason: str = "",
) -> DepthCollection:
    """Turn each replicate's losses behind the objective into arrivals at each place; with
    ``losses``, each place's light with the glass and coating losses too."""
    numbered = _numbered(state)
    of_rays = None if losses is None else losses.of_rays
    downstream = [_behind_objective(numbered, optic, each.leaving, of_rays) for each in traced]
    per_replicate = [
        _replicate_counts(state, each, _lost_counts(behind.lost_at))
        for each, behind in zip(traced, downstream)
    ]
    emitted = [each.emitted for each in traced]
    oba = [each.at_back for each in traced]
    result = DepthCollection(depth_um, photons=sum(emitted))
    names = [place for place, _z, _count in per_replicate[0]]
    oba_position = names.index(OBA) if OBA in names else 0
    for position, (place, z_mm, _count) in enumerate(per_replicate[0]):
        counts = [replicate[position][2] for replicate in per_replicate]
        of_emitted = _pooled_and_error(counts, emitted)
        of_oba = _pooled_and_error(counts, oba)
        before_oba = position < oba_position  # a share of the OBA's light means nothing there
        result.places.append(
            PlaceArrival(
                place,
                z_mm,
                of_emitted[0],
                math.nan if before_oba else of_oba[0],
                of_emitted[1],
                math.nan if before_oba else of_oba[1],
            )
        )

    collected = sum(oba)
    if collected:
        lost = _lost_counts(np.concatenate([each.lost_at for each in downstream]))
        result.losses = {
            _named_loss(state, place): count / collected
            for place, count in sorted(lost.items(), key=lambda item: -item[1])
        }
        result.outside_fit = sum(each.outside_fit for each in traced) / collected
    result.escape = _escape_statistics(traced)
    result.by_kind = _kinds(state, traced, downstream, [place.place for place in result.places])
    result.losses_reason = losses_reason
    if losses is not None:
        _with_losses(state, result, traced, downstream, losses)
    return result


RADIUS_BINS = 40
RADIUS_RANGE = (
    1000.0  # the histogram's bins span this factor in distance, below the 99th percentile
)
DEFOCUS_STEPS = 121
WINGS_RATIO = 1.5  # RMS over EE50 at their smallest beyond which the wings dominate the RMS
FINE_STEPS = 41  # planes between the neighbours of the coarse minimum of the EE50 curve
MIN_FOCUS_RAYS = 20  # fewer and the through-focus curve is noise (a map has 3 numbers)


ANGLE_BINS = 40


def _leaving_angles(
    kinds: dict[str, KindStats],
    traced: list[PhantomObjectiveRays],
    masks_of: dict[str, list[np.ndarray]],
    counts: dict[str, int],
) -> None:
    """Each kind's histogram of the angle to the axis after the objective's last surface, on
    bins shared by the kinds (0 to the 99th percentile of all the photons)."""
    angles = {
        name: np.concatenate(
            [
                np.degrees(np.arccos(np.clip(np.abs(each.leaving.rays["N"][mask]), 0.0, 1.0)))
                for each, mask in zip(traced, masks)
            ]
        )
        for name, masks in masks_of.items()
    }
    pooled = np.concatenate(list(angles.values()))
    pooled = pooled[np.isfinite(pooled)]
    if not pooled.size:
        return
    edges = np.linspace(0.0, float(np.percentile(pooled, 99)) or 1.0, ANGLE_BINS + 1)
    for name, values in angles.items():
        kinds[name].angle_edges_deg = edges
        kinds[name].angle_share = (
            np.histogram(values[np.isfinite(values)], bins=edges)[0] / counts[name]
            if counts[name]
            else np.zeros(ANGLE_BINS)
        )


@dataclass
class _ImageRays:
    """The rays of one kind that reached the image plane going forward: where they are there
    (mm), their slopes, and where each was emitted."""

    x: np.ndarray
    y: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray
    origin_x: np.ndarray
    origin_y: np.ndarray

    @property
    def count(self) -> int:
        return int(self.x.size)

    def at(self, defocus_mm: float) -> tuple[np.ndarray, np.ndarray]:
        """Their positions on the plane ``defocus_mm`` behind the image plane (carried straight)."""
        return self.x + defocus_mm * self.slope_x, self.y + defocus_mm * self.slope_y


def _image_rays(
    traced: list[PhantomObjectiveRays], downstream: list[Any], masks: list[np.ndarray]
) -> _ImageRays | None:
    """The rays of one kind (``masks``, per replicate) that reached the image plane, pooled."""
    pieces, origins = [], []
    for run, behind, mask in zip(traced, downstream, masks):
        if behind.at_image is None or behind.reached_image is None:
            continue
        reached = behind.reached_image & mask
        pieces.append(behind.at_image[:, reached])
        origins.append(np.array([run.origin_x_mm[reached], run.origin_y_mm[reached]]))
    if not pieces:
        return None
    x, y, direction_x, direction_y, direction_z = np.concatenate(pieces, axis=1)
    origin_x, origin_y = np.concatenate(origins, axis=1)
    forward = direction_z > 1e-6
    return _ImageRays(
        x[forward],
        y[forward],
        direction_x[forward] / direction_z[forward],
        direction_y[forward] / direction_z[forward],
        origin_x[forward],
        origin_y[forward],
    )


def _ideal_image_map(reference: _ImageRays, defocus_mm: float):
    """position = A * emission point + b on a plane, fitted by least squares to ``reference``
    (A one number for x and y, as the design is round; b for each). Returns a function of
    (emission x, y) giving the ideal image's (x, y). With no spread of emission points A is 0
    (the map is the centroid) and so it is when the emission points are not known."""
    x, y = reference.at(defocus_mm)
    spread_x = reference.origin_x - np.mean(reference.origin_x)
    spread_y = reference.origin_y - np.mean(reference.origin_y)
    spread = float(spread_x @ spread_x + spread_y @ spread_y)
    magnification = 0.0
    if np.isfinite(spread) and spread > 0.0:
        magnification = float(spread_x @ (x - np.mean(x)) + spread_y @ (y - np.mean(y))) / spread
    if not np.isfinite(magnification):
        magnification = 0.0
    shift_x = float(np.mean(x) - magnification * np.nanmean(reference.origin_x))
    shift_y = float(np.mean(y) - magnification * np.nanmean(reference.origin_y))
    if not (math.isfinite(shift_x) and math.isfinite(shift_y)):
        shift_x, shift_y = float(np.mean(x)), float(np.mean(y))
    return lambda origin_x, origin_y: (
        magnification * np.nan_to_num(origin_x) + shift_x,
        magnification * np.nan_to_num(origin_y) + shift_y,
    )


def _residual_radius_mm(rays: _ImageRays, ideal, defocus_mm: float) -> np.ndarray:
    """The distance of each ray from the ideal image of its own emission point."""
    x, y = rays.at(defocus_mm)
    ideal_x, ideal_y = ideal(rays.origin_x, rays.origin_y)
    return np.hypot(x - ideal_x, y - ideal_y)


def _kinds(
    state: OpticalState,
    traced: list[PhantomObjectiveRays],
    downstream: list[Any],
    places: list[str],
) -> dict[str, KindStats]:
    """Ballistic against scattered: survival at each place, and focus at the image plane."""
    kinds = {}
    at_back = sum(each.at_back for each in traced)
    masks_of, counts = {}, {}
    for name, want in (("ballistic", True), ("scattered", False)):
        masks = [each.ballistic == want for each in traced]
        masks_of[name] = masks
        count = counts[name] = sum(int(mask.sum()) for mask in masks)
        stats = KindStats(name, count / at_back if at_back else math.nan)
        if count:
            per_replicate = [
                _replicate_counts(state, each, _lost_counts(behind.lost_at[mask]), int(mask.sum()))
                for each, behind, mask in zip(traced, downstream, masks)
            ]
            stats.survival = [
                math.nan
                if per_replicate[0][position][2] < 0
                else sum(replicate[position][2] for replicate in per_replicate) / count
                for position in range(len(places))
            ]
        else:
            stats.survival = [math.nan] * len(places)
        kinds[name] = stats
    _leaving_angles(kinds, traced, masks_of, counts)
    images = {name: _image_rays(traced, downstream, masks) for name, masks in masks_of.items()}
    _focus(kinds, images, counts)
    return kinds


def _focus(
    kinds: dict[str, KindStats], images: dict[str, _ImageRays | None], counts: dict[str, int]
) -> None:
    """Fill in each kind's through-focus blur and its radius histogram at the image plane, about
    the ideal image of each photon's own emission point (see ``KindStats``)."""
    usable = {
        name: rays
        for name, rays in images.items()
        if rays is not None and rays.count >= MIN_FOCUS_RAYS
    }
    if not usable:
        return
    everything = list(usable.values())
    x0 = np.concatenate([rays.x for rays in everything])
    y0 = np.concatenate([rays.y for rays in everything])
    slope_x = np.concatenate([rays.slope_x for rays in everything])
    slope_y = np.concatenate([rays.slope_y for rays in everything])
    radius = np.hypot(x0 - np.mean(x0), y0 - np.mean(y0))
    slope = np.hypot(slope_x, slope_y)
    span_mm = float(np.clip(3.0 * np.median(radius) / max(np.median(slope), 1e-6), 0.5, 200.0))
    defocus_mm = np.linspace(-span_mm, span_mm, DEFOCUS_STEPS)  # shared, so the kinds compare
    reference = images.get("ballistic")
    enough_ballistic = reference is not None and reference.count >= MIN_FOCUS_RAYS
    at_image_mm: dict[str, np.ndarray] = {}
    for name, rays in usable.items():
        stats = kinds[name]
        fit_on = reference if enough_ballistic and reference is not None else rays
        stats.defocus_mm = defocus_mm
        stats.fit_on = "ballistic" if enough_ballistic else name
        if not enough_ballistic:
            stats.focus_note = (
                f"fewer than {MIN_FOCUS_RAYS} ballistic photons reach the image plane, so the map "
                f"from emission point to image is fitted to the {name} photons themselves"
            )

        def residuals(d: float, rays=rays, fit_on=fit_on) -> np.ndarray:
            return _residual_radius_mm(rays, _ideal_image_map(fit_on, d), d)

        coarse = [residuals(d) for d in defocus_mm]
        stats.rms_um = 1000.0 * np.array([math.sqrt(np.mean(r**2)) for r in coarse])
        stats.ee50_um = 1000.0 * np.array([float(np.median(r)) for r in coarse])
        stats.best_defocus_mm = _parabola_vertex(defocus_mm, stats.rms_um**2)
        stats.best_ee50_defocus_mm = _refined_minimum(
            defocus_mm, stats.ee50_um, lambda d: float(np.median(residuals(d)))
        )
        stats.best_focus_mm, stats.best_basis = stats.best_defocus_mm, "RMS"
        wings = stats.rms_um.min() > WINGS_RATIO * stats.ee50_um.min()
        if name == "scattered" and wings and math.isfinite(stats.best_ee50_defocus_mm):
            stats.best_focus_mm, stats.best_basis = stats.best_ee50_defocus_mm, "EE50"
        at_image_mm[name] = coarse[int(np.argmin(np.abs(defocus_mm)))]
    # One set of bins for both kinds, evenly spaced in the logarithm of the distance (the
    # ballistic photons land a thousand times closer than the scattered ones), the first from 0
    edge_mm = max(float(np.percentile(each, 99)) for each in at_image_mm.values()) or 1.0
    edges = np.concatenate([[0.0], np.geomspace(edge_mm / RADIUS_RANGE, edge_mm, RADIUS_BINS)])
    for name, distances in at_image_mm.items():
        kinds[name].radius_edges_mm = edges
        kinds[name].radius_share = np.histogram(distances, bins=edges)[0] / counts[name]


def _parabola_vertex(defocus_mm: np.ndarray, squared: np.ndarray) -> float:
    """Where the mean squared residual is smallest. With the map fitted at each plane it is
    exactly a parabola in the offset (the residual is linear in it), so the vertex of the
    parabola through the grid's smallest value and its neighbours is the best focus, to much
    better than the grid's step. NaN if the smallest is at the end of the span (only its edge)
    or the curve has no minimum."""
    smallest = int(np.argmin(squared))
    if not 0 < smallest < squared.size - 1:
        return math.nan
    x = defocus_mm[smallest - 1 : smallest + 2]
    curvature, slope, _ = np.polyfit(x - x[1], squared[smallest - 1 : smallest + 2], 2)
    if curvature <= 0.0:
        return math.nan
    return float(x[1] - slope / (2.0 * curvature))


def _refined_minimum(defocus_mm: np.ndarray, values: np.ndarray, value_at) -> float:
    """The offset of the smallest of ``values`` (not a parabola, so found on a finer grid
    between the neighbours of the coarse minimum); NaN if it is at the end of the span."""
    smallest = int(np.argmin(values))
    if not 0 < smallest < values.size - 1:
        return math.nan
    fine = np.linspace(defocus_mm[smallest - 1], defocus_mm[smallest + 1], FINE_STEPS)
    return float(fine[int(np.argmin([value_at(d) for d in fine]))])


def compute_scattered_collection(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    depths_um: Sequence[float] | None = None,
    photons: int = PHOTONS,
    replicates: int = REPLICATES,
    seed: int = SEED,
    catalog: LensCatalog | None = None,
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
        Emitted at each depth, all replicates together; each replicate's share is rounded up
        to a power of two (``photons_per_replicate``), and ``DepthCollection.photons`` is the
        number emitted.
    replicates : int
        Independent runs (seeds ``seed`` to ``seed + replicates - 1``); with one there is no
        uncertainty.
    seed : int
        The first replicate's Stage A seed.
    catalog : LensCatalog, optional
        Where the lenses' coatings are looked up, for the light with losses; the packaged
        catalogue if left out.
    """
    result = ScatteredCollection(phantom, emitter)
    reason = phantom_unavailable_reason(state, phantom)
    if reason:
        result.unavailable_reason = reason
        return result
    marked = any(element.is_back_aperture for element in state.elements)
    state = _with_objective(state)
    result.objective = state.elements[objective_element_index(state)].name
    optic = build_optic(state)
    result.tissue_top = tissue_top(state, optic, phantom.wavelength_nm, phantom.refractive_index)
    losses, losses_reason = _glass_losses(state, phantom.wavelength_nm, catalog)
    for depth_um in [emitter.depth_um] if depths_um is None else list(depths_um):
        at_depth = replace(emitter, depth_um=float(depth_um))
        traced = phantom_objective_rays(state, phantom, at_depth, photons, replicates, seed)
        result.depths.append(
            _depth_collection(state, optic, float(depth_um), traced, losses, losses_reason)
        )
    result.notes = _notes(state, result, marked)
    return result


def _losses_note(result: ScatteredCollection) -> str:
    """What the shares count of the losses in glass and at its faces."""
    reason = next((each.losses_reason for each in result.depths if each.losses_reason), "")
    if reason:
        return f"Geometric shares only: the glass and coating losses are not known ({reason})"
    return (
        "The shares of photons are geometric. The light with losses takes, behind the "
        "objective, every photon's reflection at each glass face at its own angle (unpolarised) "
        "and its absorption along its own path in the glass; the objective's own losses are not "
        "counted"
    )


def _notes(state: OpticalState, result: ScatteredCollection, marked: bool) -> list[str]:
    """What the shares assume, for this design and phantom."""
    phantom, emitter, top = result.phantom, result.emitter, result.tissue_top
    assert top is not None
    size = (
        f"a disc of radius {emitter.radius_um:g} µm"
        if emitter.shape == "disc"
        else f"a box {emitter.size_x_um:g} x {emitter.size_y_um:g} µm"
    )
    photons = result.depths[0].photons if result.depths else 0
    *between, (last_index, _last_thickness) = top.layers_above
    reflection = "Fresnel reflection" if phantom.fresnel else "only total internal reflection"
    above = (
        "flat layers up to the objective, n x thickness: "
        + "".join(f"{index:.4f} x {thickness:g} mm, " for index, thickness in between)
        + f"then {last_index:.4f}; {reflection} at each face, the light they reflect going "
        "back into the tissue"
    )
    notes = [
        f"Phantom {phantom.name}: l_s {phantom.scattering_length_um:g} µm, g "
        f"{phantom.anisotropy_g:g}, n {phantom.refractive_index:g}, traced at "
        f"{phantom.wavelength_nm:g} nm; emitter {size}, {emitter.thickness_um:g} µm thick, "
        f"centred on the axis, emitting equally in all directions; {photons} photons at each "
        "depth",
        (
            f"Tissue top: the front of {top.window}, the coverslip ({above})"
            if top.window
            else f"Tissue top: the source plane, no coverslip ({above})"
        ),
        f"OFA: still going after the front surface of "
        f"{state.elements[objective_front_element(state)].name}; OBA: after {result.objective}"
        + (
            " (the back aperture)"
            if marked
            else " (no back aperture is marked: the first element that is not a window)"
        ),
        _losses_note(result),
    ]
    if any(each.has_unknown_coating for each in result.depths):
        notes.append(
            "How much a maker's broadband coating reflects at an angle is assumed, not known: "
            "makers publish it at normal incidence. It is taken to rise as a typical three-layer "
            "coating's does, and the range beside a share is for half to twice that rise"
        )
    if top.not_coverslip:
        notes.append(
            f"{top.not_coverslip} is more than {COVERSLIP_GAP_MM:g} mm from the source plane, "
            "so it is not taken as a coverslip on the tissue"
        )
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
    trapped = max((each.escape["trapped_tir_above_tissue"] for each in result.depths), default=0)
    if trapped > 0.0:
        notes.append(
            f"Up to {100.0 * trapped:.1f}% of the light emitted is totally reflected between the "
            "tissue and the objective: lost here, though it would go back into the tissue"
        )
    rim = max((each.escape["lost_at_coverslip_rim"] for each in result.depths), default=0.0)
    if rim > 0.0:
        notes.append(
            f"Up to {100.0 * rim:.1f}% of the light emitted is stopped by the rim of a window in "
            "front of the objective"
        )
    housing = max((each.losses.get(DETECTOR_HOUSING, 0.0) for each in result.depths), default=0.0)
    if housing > 0.0:
        assert state.detector is not None  # only a named one has a housing
        notes.append(
            f"The housing of the {state.detector.part_number} stops {100.0 * housing:.1f}% of the "
            "light collected, just in front of the image plane: it does not count as reaching it"
        )
    outside = max((each.outside_fit for each in result.depths), default=0.0)
    if outside > 0.0:
        notes.append(
            "Some light falls outside the beam a black box in the objective was fitted to "
            f"({100.0 * outside:.1f}% as much as leaves it): counted as not collected"
        )
    if any(each.escape.get("event_cap", 0.0) for each in result.depths):
        notes.append("Some photons were still travelling when Stage A's event cap ran out")
    return notes
