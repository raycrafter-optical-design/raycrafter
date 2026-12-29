"""A bench of the user's own, with a tissue phantom and an objective, beside the collection paths that a
search found (#609).

The search's designs are chains of catalogue lenses. The user's need not be: there may be windows,
irises, mirrors, custom or ideal lenses, and any number of them. So nothing is rebuilt here. The
photons that score the designs found (``collection_phantom.figure_rays``) are sent through the bench
itself, from the back of its objective on (``collection._behind_objective``), with each photon's
losses in glass and coatings. What is counted is as for the designs found:

- **in a mount**: catalogue lenses pass light inside their clear aperture only. Other parts pass what
  they pass on the bench;
- on **the search's detector**, where the bench's stands. Without one it is set where most light
  arrives;
- the coating range, the light from the centre and the edge of the field, and the light that is left
  with all lenses and the detector a little smaller (``FoundDesign``).

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import cage_cubes, collection
from raycrafter.core.back_aperture import back_aperture_index, set_back_aperture
from raycrafter.core.clear_aperture import clear_diameter_in_mount
from raycrafter.core.collection_phantom import (
    CENTRE,
    EDGE,
    PhantomSource,
    bench_of,
    figure_rays,
    figure_rays_from,
    share_error,
    start_z_mm,
)
from raycrafter.core.collection_phantom import _objective_index as known_objective
from raycrafter.core.collection_results import (
    ROOM_DETECTOR_SHARE,
    ROOM_LENS_SHARE,
    FoundDesign,
    _check,
    place_detector,
)
from raycrafter.core.collection_scene import (
    BEFORE_CUBES,
    BEFORE_DETECTOR,
    CollectionScene,
    LensSlot,
    detector_array,
)
from raycrafter.core.collection_trace import light_landed
from raycrafter.core.face_reflection import ASSUMED, LEAST, MOST
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.own_design import NO_LENS, is_turned
from raycrafter.core.own_design_collected import LONGER_MM, cubes_note
from raycrafter.core.phantom_settings import design_phantom, set_emitter
from raycrafter.core.ray_losses import design_losses
from raycrafter.core.scattered_collection import phantom_unavailable_reason
from raycrafter.core.scattered_flux import central_shares
from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
)
from raycrafter.core.tissue_scattering import UM_PER_MM
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog.vendors import load_catalog

# How far the detector may stand behind the last part where the bench has none, and how finely
MOST_TO_DETECTOR_MM, DETECTOR_STEPS_MM = 200.0, (4.0, 0.5, 0.1)


def has_phantom_path(bench: OpticalState) -> bool:
    """True for a bench that has light of its own for this: a phantom, and something to collect it."""
    return bench.tissue_phantom is not None and any(
        each.surface_count and not is_window(each) for each in bench.elements
    )


def phantom_path_judged(bench: OpticalState, scene: CollectionScene) -> FoundDesign:
    """A bench measured as the designs of a search for a phantom's collection path.

    Parameters
    ----------
    bench : OpticalState
        It is not changed.
    scene : CollectionScene
        What the search was asked for; its source is a ``PhantomSource``.

    Raises
    ------
    ValueError
        If no light of a phantom gets anywhere on this bench, with the reason in words for the user.
    """
    source = scene.source
    assert isinstance(source, PhantomSource)
    state = copy.deepcopy(bench)
    last = _objective_end(state, bench_of(source))
    if back_aperture_index(state) is None:
        set_back_aperture(state, last)
    behind = state.elements[last + 1 :]
    lenses = [each for each in behind if isinstance(each, PlacedLens) and not is_window(each)]
    if not lenses:
        raise ValueError(NO_LENS)
    set_emitter(state, "disc", radius_um=0.5 * source.field_width_mm * UM_PER_MM)
    phantom, _emitter = design_phantom(state)
    reason = phantom_unavailable_reason(state, phantom)
    if reason:
        raise ValueError(reason)

    notes = _light_notes(state, last, source)
    detector, depth_mm = detector_array(scene.detector)
    had_detector = state.detector is not None
    state.detector, state.image_semi_aperture_mm = None, None
    first_z, end_z = start_z_mm(state), float(state.elements[-1].back_z)
    mounted = _Traced.of(_narrowed(state, last, in_mount=True), last, source, first_z)
    if not mounted.is_known:
        notes.append(f"The losses in its glass and coatings are not known ({mounted.reason})")
    if not had_detector:
        # Its housing may not fit there: a window of a bare detector is often the last part
        off_mm = mounted.best_place(detector, end_z - state.image_z)
        state.image_z += off_mm
        notes.append(
            "It has no detector on its bench: it is set "
            f"{state.image_z - end_z:.1f} mm behind the last part, where most light arrives"
        )
    else:
        off_mm = 0.0
    if depth_mm > state.image_z - end_z:
        notes.append(
            f"The housing of the {scene.detector.part_number or 'detector'} reaches {depth_mm:.1f} mm in "
            f"front of its active area, and only {state.image_z - end_z:.1f} mm are free there: it does "
            "not fit as it is"
        )
    smaller = detector.copy()
    smaller[:2] *= ROOM_DETECTOR_SHARE
    whole = _Traced.of(_narrowed(state, last), last, source, first_z)
    room = _Traced.of(
        _narrowed(state, last, in_mount=True, share=ROOM_LENS_SHARE), last, source, first_z
    )
    place_detector(state, scene.detector)

    cubes = _cubes_of(state, behind)
    length_mm = float(state.image_z - first_z)
    notes += _asked_for(scene, state, last, len(cubes), length_mm, depth_mm)
    gaps = [float(lenses[0].z - first_z)]
    for front, back in zip(lenses, lenses[1:]):
        gaps += [float(back.z - front.back_z), 0.0]
    gaps.append(float(state.image_z - lenses[-1].back_z))
    names = tuple(each.part_number or each.name for each in lenses)
    score = mounted.score(detector, off_mm)
    design = FoundDesign(
        lenses=names,
        turned=tuple(is_turned(each) for each in lenses),
        suppliers=tuple(each.vendor or "" for each in lenses),
        cubes=cubes,
        gaps_mm=tuple(gaps),
        length_mm=length_mm,
        score=score,
        score_range=(
            mounted.score(detector, off_mm, MOST),
            mounted.score(detector, off_mm, LEAST),
        ),
        ranking=score,
        room_for_error=room.score(smaller),
        # For the distances: what stands between the lenses is in them
        scene=replace(scene, parts=(LensSlot(),) * len(lenses)),
        notes=list(dict.fromkeys(notes)),
        state=state,
        whole_glass_score=whole.score(detector),
        centre_score=mounted.score(detector, off_mm, among=figure_rays_from(source, CENTRE)),
        edge_score=mounted.score(detector, off_mm, among=figure_rays_from(source, EDGE)),
        into_first_lens=mounted.share_past(state.elements.index(lenses[0])),
        score_error=share_error(score, figure_rays(source)),
    )
    _check(design)
    return design


# ------------------------------------------------------------------ the objective


def _objective_end(state: OpticalState, start: OpticalState) -> int:
    """The place of the objective's last part: the marked one, or a datasheet or ideal objective; the
    search's own objective, if the bench begins with it; else the first part that is no window, as
    everywhere for a phantom."""
    known = known_objective(state)
    if known is not None:
        return known
    ends = known_objective(start)
    if ends is not None and _same_parts(state.elements[: ends + 1], start.elements[: ends + 1]):
        return ends
    return next(
        place
        for place, each in enumerate(state.elements)
        if each.surface_count and not is_window(each)
    )


def _same_parts(some: list[AnyElement], others: list[AnyElement]) -> bool:
    return [_what(each) for each in some] == [_what(each) for each in others]


def _what(element: AnyElement) -> tuple:
    surfaces = element.surfaces if isinstance(element, PlacedLens) else ()
    return type(element), element.name, tuple(surfaces)


def _light_notes(state: OpticalState, last: int, source: PhantomSource) -> list[str]:
    """What to say where the light on its own bench is not that of the search."""
    start = bench_of(source)
    ends = known_objective(start)
    assert ends is not None
    if _same_parts(state.elements[last : last + 1], start.elements[ends : ends + 1]):
        return []
    return [
        f"It has another objective, {state.elements[last].name}: its lenses are judged in the light of "
        f"the search's, {start.elements[ends].name}"
    ]


# ------------------------------------------------------------------ the light


@dataclass(frozen=True)
class _Traced:
    """The photons behind one bench: where each is on the image plane, in air, and what is left of it.

    ``weight`` (VARIANTS, photons) is 0 for those that did not get there; ``stopped_at`` the place
    of the element that stopped each, or the number of elements.
    """

    x: np.ndarray
    y: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray
    weight: np.ndarray
    stopped_at: np.ndarray
    reason: str

    @property
    def is_known(self) -> bool:
        """False if the losses are not known, and only what is blocked counts."""
        return not self.reason

    @classmethod
    def of(cls, state: OpticalState, last: int, source: PhantomSource, start_z: float) -> _Traced:
        """The search's photons sent on through ``state`` from the back of its objective, at ``last``."""
        phantom, _emitter = design_phantom(bench_of(source))
        nm = float(phantom.wavelength_nm)
        start = figure_rays(source).start
        count = start.shape[1]
        ones = np.ones(count)
        values = dict(zip("xyLMN", start), z=start_z * ones, i=ones, w=nm / 1000.0 * ones)
        leaving = collection._ObjectiveRays(
            np.empty(0), np.empty(0), values, np.ones(count, dtype=bool), np.zeros(count)
        )
        uncounted = range(last + 1)
        central, reason = central_shares(state, nm, uncounted)
        losses = None if central is None else design_losses(state, nm, leave_out=uncounted)
        labelled = replace(
            state,
            elements=[replace(each, label=str(at)) for at, each in enumerate(state.elements)],
        )
        traced = collection._behind_objective(labelled, build_optic(state), leaving, losses)
        assert traced.at_image is not None and traced.reached_image is not None
        x, y, L, M, N = traced.at_image  # noqa: N806
        elements = len(state.elements)
        stopped_at = np.full(count, elements)
        for place in np.unique(traced.lost_at.astype(str)):
            number = place.split(" ")[0]
            if number.isdigit():
                stopped_at[traced.lost_at == place] = int(number)
        passed = np.ones((3, count)) if traced.passed is None else traced.passed
        rest = 1.0 if central is None else central.up_to(elements)
        arrived = traced.reached_image & np.isfinite(x) & np.isfinite(y) & (N > 0.0)
        x, y, L, M, N = (np.where(arrived, each, 1.0) for each in (x, y, L, M, N))  # noqa: N806
        weight = np.ascontiguousarray(np.where(arrived, passed * rest, 0.0))
        return cls(x, y, L / N, M / N, weight, stopped_at, reason)

    def score(
        self,
        detector: np.ndarray,
        off_mm: float = 0.0,
        variant: int = ASSUMED,
        among: np.ndarray | None = None,
    ) -> float:
        """The share of the light on this detector, ``off_mm`` behind the image plane."""
        weight = self.weight[variant]
        if among is not None:
            weight = weight * among
        landed = light_landed(
            detector,
            self.x + off_mm * self.slope_x,
            self.y + off_mm * self.slope_y,
            self.slope_x,
            self.slope_y,
            weight,
        )
        return float(landed) / (len(weight) if among is None else int(among.sum()))

    def share_past(self, place: int) -> float:
        """The share that gets through the element at this place, with no losses in glass."""
        return float(np.mean(self.stopped_at > place))

    def best_place(self, detector: np.ndarray, least_mm: float) -> float:
        """How far behind the image plane most light lands on the detector."""
        low, high, best = least_mm, least_mm + MOST_TO_DETECTOR_MM, least_mm
        for step_mm in DETECTOR_STEPS_MM:
            tried = np.arange(low, high + 0.5 * step_mm, step_mm)
            best = float(tried[int(np.argmax([self.score(detector, at) for at in tried]))])
            low, high = max(least_mm, best - step_mm), best + step_mm
        return best


def _narrowed(
    state: OpticalState, last: int, in_mount: bool = False, share: float = 1.0
) -> OpticalState:
    """A copy whose round lenses behind the objective pass light over ``share`` of their width and,
    ``in_mount``, catalogue lenses no further out than their clear aperture."""
    elements = list(state.elements)
    for place, each in enumerate(elements):
        if place <= last or not isinstance(each, PlacedLens) or each.rectangle_mm is not None:
            continue
        most_mm = math.inf
        part = load_catalog().get(each.part_number, each.vendor) if each.vendor else None
        if in_mount and part is not None and not is_window(each):
            most_mm = 0.5 * clear_diameter_in_mount(part)[0]

        def narrow(semi_mm: float, most_mm: float = most_mm) -> float:
            return share * min(semi_mm, most_mm)

        elements[place] = replace(
            each,
            semi_aperture=narrow(each.semi_aperture),
            surfaces=[
                surface
                if surface.semi_aperture_mm is None
                else replace(surface, semi_aperture_mm=narrow(surface.semi_aperture_mm))
                for surface in each.surfaces
            ],
        )
    return replace(state, elements=elements)


# ------------------------------------------------------------------ what was asked for


def _cubes_of(state: OpticalState, behind: list[AnyElement]) -> tuple[str, ...]:
    """The cage cubes behind the objective, by their part numbers."""
    names: dict[int | None, str] = {}
    for each in behind:
        if isinstance(each, PlacedCubeSection) and each.assembly_id not in names:
            instrument = (
                None if each.assembly_id is None else state.instruments.get(each.assembly_id)
            )
            known = instrument is not None and instrument.kind == cage_cubes.KIND_NAME
            names[each.assembly_id] = str(instrument.inputs["part"]) if known else "cage cube"  # type: ignore[union-attr]
    return tuple(names.values())


def _asked_for(
    scene: CollectionScene,
    state: OpticalState,
    last: int,
    cubes: int,
    length_mm: float,
    depth_mm: float,
) -> list[str]:
    """Where the bench is not what the search was asked for."""
    notes = []
    source = scene.source
    assert isinstance(source, PhantomSource)
    behind = state.elements[last + 1 :]
    first = next(each for each in behind if isinstance(each, PlacedLens) and not is_window(each))
    first_mm, asked_mm = float(first.z - start_z_mm(state)), source.to_first_lens_mm
    if asked_mm is not None and abs(first_mm - asked_mm) > LONGER_MM:
        notes.append(
            f"The first lens stands {first_mm:.0f} mm behind the objective, as on its bench, not the "
            f"{asked_mm:g} mm asked for"
        )
    if scene.longest_mm is not None and length_mm > scene.longest_mm + LONGER_MM:
        notes.append(
            f"It is {length_mm:.0f} mm long, more than the {scene.longest_mm:g} mm asked for"
        )
    notes += cubes_note(scene, cubes)
    free_mm = _free_mm(scene, state, last, depth_mm)
    if free_mm is not None and free_mm < scene.free_space_mm - LONGER_MM:
        notes.append(
            f"{max(free_mm, 0.0):.0f} mm are free where {scene.free_space_mm:g} mm were to stay free"
        )
    return notes


def _free_mm(
    scene: CollectionScene, state: OpticalState, last: int, depth_mm: float
) -> float | None:
    """How much is free where the search kept a space free; None if it kept none, or if the bench has
    no cage cube for it to be beside."""
    if not scene.free_space_mm:
        return None
    elements = state.elements
    if scene.free_space_at == BEFORE_DETECTOR:
        return float(state.image_z - depth_mm - elements[-1].back_z)
    cubes = [
        place
        for place in range(last + 1, len(elements))
        if isinstance(elements[place], PlacedCubeSection)
    ]
    if not cubes:
        return None
    if scene.free_space_at == BEFORE_CUBES:
        return float(elements[cubes[0]].z - elements[cubes[0] - 1].back_z)
    after = cubes[-1] + 1
    ends_z = elements[after].z if after < len(elements) else state.image_z - depth_mm
    return float(ends_z - elements[cubes[-1]].back_z)
