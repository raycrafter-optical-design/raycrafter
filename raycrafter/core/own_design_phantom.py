"""A bench of the user's own beside the collection paths that a search found (#609): one with a tissue
phantom and an objective, or with a light guide.

The search's designs are chains of catalogue lenses. The user's need not be: there may be windows,
irises, mirrors, custom or ideal lenses, and any number of them. So nothing is rebuilt here. The
rays that score the designs found (``collection_photons.Light``) are sent through the bench
itself, from the back of its objective or the end of its guide on, with each ray's
losses in glass and coatings. What is counted is as for the designs found:

- **in a mount**: catalogue lenses pass light inside their clear aperture only. Other parts pass what
  they pass on the bench;
- on **the search's detector**, where the bench's stands. Without one it is set where most light
  arrives;
- the coating range, the light from the centre and the edge of the field, and what simulated builds
  of it deliver (``collection_builds``).

It has no Qt code.
"""

from __future__ import annotations

import copy
from dataclasses import replace

from raycrafter.core import cage_cubes
from raycrafter.core.back_aperture import back_aperture_index, set_back_aperture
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
from raycrafter.core.collection_photons import Light, Traced, narrowed
from raycrafter.core.collection_results import (
    FoundDesign,
    _check,
    build,
    place_detector,
    place_guide,
)
from raycrafter.core.collection_scene import (
    BEFORE_CUBES,
    BEFORE_DETECTOR,
    CageCube,
    CollectionScene,
    GuideSource,
    LensSlot,
    detector_array,
)
from raycrafter.core.detector_parts import DetectorPart, part_of
from raycrafter.core.detector_window import add_window, without_window
from raycrafter.core.face_reflection import LEAST, MOST
from raycrafter.core.materials import AIR
from raycrafter.core.own_design import NO_LENS, is_turned
from raycrafter.core.own_design_collected import LONGER_MM, cubes_note
from raycrafter.core.phantom_settings import design_phantom, set_emitter
from raycrafter.core.scattered_collection import phantom_unavailable_reason
from raycrafter.core.state import (
    AnyElement,
    ObjectPoint,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
)
from raycrafter.core.tissue_scattering import UM_PER_MM
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog.catalog import UNCOATED

BUILD_THREADS = 2  # that the window can spare


def has_phantom_path(bench: OpticalState) -> bool:
    """True for a bench that has light of its own for this: a phantom, and something to collect it."""
    return bench.tissue_phantom is not None and any(
        each.surface_count and not is_window(each) for each in bench.elements
    )


def has_guide_path(bench: OpticalState) -> bool:
    """True for a bench whose light starts at a light guide's end, in front of all that is on it."""
    return (
        bench.light_guide is not None
        and bool(bench.elements)
        and isinstance(bench.fields[0], ObjectPoint)
        and bench.source_z < bench.elements[0].z
    )


IN_AIR = "It is measured with air behind {}: the bench has another medium there"


def path_judged(bench: OpticalState, scene: CollectionScene) -> FoundDesign:
    """A bench measured as the designs of a search for a collection path.

    Parameters
    ----------
    bench : OpticalState
        It is not changed.
    scene : CollectionScene
        What the search was asked for. The bench has light of the same kind (``has_phantom_path``,
        ``has_guide_path``).

    Raises
    ------
    ValueError
        If it cannot be measured, with the reason in words for the user. A bench on which something
        blocks all of the light delivers 0.
    """
    source = scene.source
    state, its_window = without_window(copy.deepcopy(bench), scene.detector.part)
    if its_window is None:  # the bench may have another detector, with a window of its own
        state, _its_window = without_window(state, part_of(state.detector))
    if isinstance(source, PhantomSource):
        last = _objective_end(state, bench_of(source))
        wet = state.elements[last].medium_after != AIR
        state.elements[last].medium_after = AIR
        if back_aperture_index(state) is None:
            set_back_aperture(state, last)
    else:
        last = -1
    behind = state.elements[last + 1 :]
    lenses = [each for each in behind if isinstance(each, PlacedLens) and not is_window(each)]
    if not lenses:
        raise ValueError(NO_LENS)
    if isinstance(source, PhantomSource):
        set_emitter(state, "disc", radius_um=0.5 * source.field_width_mm * UM_PER_MM)
        phantom, _emitter = design_phantom(state)
        reason = phantom_unavailable_reason(state, phantom)
        if reason:
            raise ValueError(reason)
        notes = _light_notes(state, last, source)
        if wet:
            notes.append(IN_AIR.format("the objective"))
    else:
        notes = _guide_notes(state, source)
        if state.source_medium != AIR:
            state.source_medium = AIR
            notes.append(IN_AIR.format("the guide"))
        place_guide(state, source, scene.wavelengths_nm, float(state.source_z))
    notes += _window_notes(its_window, scene.detector.part)
    detector, depth_mm = detector_array(scene.detector, scene.wavelengths_nm)
    had_detector = state.detector is not None
    state.detector, state.image_semi_aperture_mm = None, None
    light = Light.of(scene, last)
    first_z = start_z_mm(state) if scene.from_objective else float(state.source_z)
    end_z = float(state.elements[-1].back_z)
    mounted = Traced.of(narrowed(state, last, in_mount=True), light, first_z)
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
    whole = Traced.of(narrowed(state, last), light, first_z)

    cubes = _cubes_of(state, behind)
    length_mm = float(state.image_z - first_z)
    notes += _asked_for(scene, state, last, len(cubes), length_mm, depth_mm)
    place_detector(state, scene.detector)
    add_window(state, scene.detector.part)
    gaps = [float(lenses[0].z - first_z)]
    parts: list[LensSlot | CageCube] = [LensSlot()]
    for front, back in zip(lenses, lenses[1:]):
        between = state.elements[state.elements.index(front) + 1 : state.elements.index(back)]
        cube = [each for each in between if isinstance(each, PlacedCubeSection)]
        if cube:
            gaps += [float(cube[0].z - front.back_z), float(back.z - cube[-1].back_z)]
            parts.append(CageCube())
        else:
            gaps += [float(back.z - front.back_z), 0.0]
        parts.append(LensSlot())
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
        # For the distances: what stands between the lenses is in them
        scene=replace(scene, parts=tuple(parts)),
        notes=list(dict.fromkeys(notes)),
        state=state,
        whole_glass_score=whole.score(detector),
    )
    if isinstance(source, PhantomSource):
        design.centre_score, design.edge_score = (
            mounted.score(detector, off_mm, among=figure_rays_from(source, place))
            for place in (CENTRE, EDGE)
        )
        design.into_first_lens = mounted.share_past(state.elements.index(lenses[0]))
        design.score_error = share_error(score, figure_rays(source))
    _check(design)
    build(design, scene, BUILD_THREADS)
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


def _guide_notes(state: OpticalState, source: GuideSource) -> list[str]:
    """What to say where the guide on its own bench is not that of the search."""
    guide = state.light_guide
    assert guide is not None
    own, asked = (
        (float(each.diameter_mm), float(each.numerical_aperture)) for each in (guide, source)
    )
    if own == asked:
        return []
    return [
        f"Its guide is {own[0]:g} mm wide with an NA of {own[1]:g}: its lenses are judged in the light of "
        f"the search's, {asked[0]:g} mm and {asked[1]:g}"
    ]


def _window_notes(window: PlacedLens | None, part: DetectorPart | None) -> list[str]:
    """That a window in front of the user's detector is taken as the search's detector's own, where
    the two differ."""
    if window is None or part is None or part.window is None:
        return []
    spec, own = window.window, part.window
    assert spec is not None
    if (spec.material, spec.coating) == (own.material, own.coating):
        return []
    coated = "uncoated" if own.coating == UNCOATED else f"coated ({own.coating})"
    return [
        f"The window in front of its detector is taken as the {part.part_number}'s own, as for every "
        f"design: {own.material}, {own.thickness_mm:g} mm, {coated}"
    ]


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
    if isinstance(source, PhantomSource):
        behind = state.elements[last + 1 :]
        first = next(
            each for each in behind if isinstance(each, PlacedLens) and not is_window(each)
        )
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
