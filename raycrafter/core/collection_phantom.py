"""The light of a tissue phantom, as it leaves an objective, as the source of the light collection
search (#593, recipe B).

A ``PhantomSource`` holds the user's own bench up to the objective's back, and how wide the scanned
field is. Its light is a cloud of photons: ``scattered_collection`` follows them out of the tissue
and through the objective, and this module hands out where they are at the objective's back, and in
which direction they go, in place of the even set of rays of a light guide.

- **One large set, shared out** (``_photons``). Half of it is for searching and for ranking, the
  other half, from other random numbers, for the figure that is given (``FIGURE_SEED``). A few
  hundred random photons scatter far more than an even set of rays. So the photons are put in order
  along a curve that keeps neighbours in place and direction together, and every n-th is taken.
- **How densely the light is packed** (``most_light_in``). The bound from the last lens says how
  much size x NA the detector takes through that lens. A guide's light is even over its size x NA; a
  phantom's is densest in the middle. The most light that any region of a given size x NA holds is
  that of its fullest cells, taken in order. It is counted on the very photons that fill the cells,
  which says a little too much: a bound may, as it then throws away fewer designs. The cells are
  rings, so light that is not even around the axis is taken as if it were.
- **The scanned field** (``field_width_mm``). The detector stands before the scanners, so the light
  comes from where the laser is, and leaves the objective at another angle at each place. The
  emitter is therefore a disc as wide as the field; ``CENTRE`` and ``EDGE`` are parts of it.

The light has one colour, the phantom's. It has no Qt code.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from raycrafter.core.back_aperture import back_aperture_index, set_back_aperture
from raycrafter.core.collection_trace import Rays
from raycrafter.core.materials import AIR
from raycrafter.core.phantom_settings import design_phantom, set_emitter
from raycrafter.core.placement import delete_element
from raycrafter.core.scattered_collection import (
    compute_scattered_collection,
    oba_z_mm,
    phantom_objective_rays,
    phantom_unavailable_reason,
)
from raycrafter.core.state import OpticalState, PlacedLens, state_from_dict, state_to_dict
from raycrafter.core.tissue_scattering import UM_PER_MM
from raycrafter.core.windows import is_window

HALF_THE_PHOTONS = 2**17  # wanted at the objective's back, for searching and again for the figure
FEWEST_PHOTONS = 2**14  # with fewer nothing can be ranked
PHOTONS_A_RUN = 2**18
MOST_RUNS = 16  # for each half: some 80 s on a slow computer
SEARCH_SEED, FIGURE_SEED, CHECK_SEED = 5930, 59300, 593000  # far apart: a run adds 1 to its seed
CHECK_PHOTONS, CHECK_RUNS = 2**19, 4
CURVE_BITS = 8  # for each of x, y, L and M along the curve
# Cells for how densely the light is packed: rings of equal area, steps in the sine, and steps in
# the angle between where a photon is and where it goes
RINGS, SINES, TURNS = 16, 40, 8
CENTRE, EDGE = "centre", "edge"
CENTRE_WITHIN, EDGE_FROM = 0.25, 0.9  # of the scanned field's radius
WIDTH_HOLDS = 0.9  # of the light, for the width of the beam at the objective's back

NO_PHANTOM = (
    "There is no tissue phantom on the bench. Put your objective on the bench, then choose the "
    "tissue phantom in the source's settings"
)
NO_OBJECTIVE = (
    "No objective is marked on the bench. Click its last lens and choose Back aperture, so that it "
    "is known where the objective ends"
)


@dataclass(frozen=True)
class PhantomSource:
    """The tissue phantom and the objective of a user's bench.

    Attributes
    ----------
    bench : str
        The bench up to the objective's back, its emitter as wide as the scanned field, as JSON of
        ``state_to_dict`` (text, so that scenes can be told apart). Made by ``phantom_source``.
    field_width_mm : float
        The diameter of the scanned field, in the tissue.
    room_mm : float
        Kept free behind the objective, as for the laser's dichroic.
    to_first_lens_mm : float or None
        Exactly how far behind the objective's back the first lens's front vertex stands; None to
        search that distance too.
    """

    bench: str
    field_width_mm: float
    room_mm: float = 0.0
    to_first_lens_mm: float | None = None


def _objective_index(state: OpticalState) -> int | None:
    """The objective's last element: the marked back aperture, else a datasheet or ideal objective
    that is the first on the bench but for windows, which nobody has to mark; else None."""
    marked = back_aperture_index(state)
    if marked is not None:
        return marked
    for index, element in enumerate(state.elements):
        if element.surface_count and not is_window(element):
            is_known = isinstance(element, PlacedLens) and (
                element.is_objective or element.sine_condition
            )
            return index if is_known else None
    return None


def source_problem(state: OpticalState) -> str:
    """Why this bench gives no such light, and what to do about it ("" if it does). What stands
    behind the objective does not matter: the search's lenses take its place."""
    try:
        _up_to_the_objective(state)
    except ValueError as problem:
        return str(problem)
    return ""


def _up_to_the_objective(state: OpticalState) -> OpticalState:
    """A copy of the bench without what stands behind its objective, which is marked.

    Raises
    ------
    ValueError
        If it gives no light of a phantom, with what to do about it.
    """
    if state.tissue_phantom is None:
        raise ValueError(NO_PHANTOM)
    last = _objective_index(state)
    if last is None:
        raise ValueError(NO_OBJECTIVE)
    objective = state.elements[last]
    if isinstance(objective, PlacedLens) and objective.is_objective_to_sample:
        raise ValueError(
            f"{objective.name} sends light to a sample behind it, and this search needs one that "
            "collects light from the phantom: turn it round (F)"
        )
    copied = state_from_dict(state_to_dict(state))
    while len(copied.elements) > last + 1:
        delete_element(copied, len(copied.elements) - 1)
    set_back_aperture(copied, last)
    # The search's lenses stand in air: a medium left there would give the light other angles
    copied.elements[last].medium_after = AIR
    copied.detector = None
    assert copied.tissue_phantom is not None
    reason = phantom_unavailable_reason(copied, copied.tissue_phantom)
    if reason:
        raise ValueError(reason)
    return copied


def field_width_of(state: OpticalState) -> float:
    """How wide the light starts on this bench, in mm."""
    _phantom, emitter = design_phantom(state)
    return 2.0 * max(emitter.lateral_half_extent_mm())


def phantom_source(
    state: OpticalState,
    field_width_mm: float | None = None,
    room_mm: float = 0.0,
    to_first_lens_mm: float | None = None,
) -> PhantomSource:
    """The source that a bench has: its phantom and its objective, without what stands behind.

    Parameters
    ----------
    state : OpticalState
        It is not changed.
    field_width_mm : float, optional
        The diameter of the scanned field; the bench's emitter's width if left out.
    room_mm : float
        Kept free behind the objective.
    to_first_lens_mm : float, optional
        The exact distance to the first lens, which is searched if left out.

    Raises
    ------
    ValueError
        If the bench has no phantom or no marked objective, or the field does not fit in the
        phantom, with what to do about it.
    """
    copied = _up_to_the_objective(state)
    width_mm = field_width_of(copied) if field_width_mm is None else float(field_width_mm)
    if not (math.isfinite(width_mm) and width_mm > 0.0):
        raise ValueError(f"The scanned field must be wider than 0, not {width_mm:g} mm")
    if not (math.isfinite(room_mm) and room_mm >= 0.0):
        raise ValueError(f"The room behind the objective cannot be {room_mm:g} mm")
    if to_first_lens_mm is not None:
        to_first_lens_mm = float(to_first_lens_mm)
        if not (math.isfinite(to_first_lens_mm) and to_first_lens_mm > max(room_mm, 0.0)):
            least = f"more than the {room_mm:g} mm kept free" if room_mm else "more than 0"
            raise ValueError(
                f"The distance to the first lens must be {least}, not {to_first_lens_mm:g} mm"
            )
    set_emitter(copied, "disc", radius_um=0.5 * width_mm * UM_PER_MM)
    copied.image_z = max(copied.image_z, start_z_mm(copied) + 1.0)
    bench = json.dumps(state_to_dict(copied), sort_keys=True)
    return PhantomSource(bench, width_mm, float(room_mm), to_first_lens_mm)


@lru_cache(maxsize=8)
def _bench(bench: str) -> OpticalState:
    return state_from_dict(json.loads(bench))


def bench_of(source: PhantomSource) -> OpticalState:
    """The source's bench, a new copy each time."""
    return state_from_dict(json.loads(source.bench))


def start_z_mm(state: OpticalState) -> float:
    """Where the source's rays start on the bench: the objective's back. A datasheet objective is
    drawn at its principal plane, and ends no nearer than its back aperture."""
    back_z = oba_z_mm(state)
    index = _objective_index(state)
    last = None if index is None else state.elements[index]
    if isinstance(last, PlacedLens) and last.objective is not None:
        values = last.objective
        aperture_mm = values.pupil_distance_mm
        return max(
            back_z, last.z + (values.focal_length_mm if aperture_mm is None else aperture_mm)
        )
    return back_z


def first_lens_distance_mm(state: OpticalState) -> float | None:
    """How far behind the objective's back the bench's next lens stands (its front vertex); None if
    there is none."""
    index = _objective_index(state)
    if index is None:
        return None
    behind = (each for each in state.elements[index + 1 :] if isinstance(each, PlacedLens))
    lens = next(behind, None)
    return None if lens is None else lens.z - start_z_mm(state)


def is_without_glass(state: OpticalState) -> bool:
    """True if the objective is a datasheet or ideal one. The source's rays then start at its back
    aperture, which in many objectives is inside the housing, and nothing on the bench shows how far
    that reaches."""
    index = _objective_index(state)
    last = None if index is None else state.elements[index]
    return isinstance(last, PlacedLens) and (last.is_objective or bool(last.sine_condition))


def starts_at(source: PhantomSource) -> str:
    """What of the objective the distances to the lenses are from, in words."""
    return "back aperture" if is_without_glass(_bench(source.bench)) else "last glass"


def wavelength_nm(source: PhantomSource) -> float:
    """The light's one colour."""
    phantom, _emitter = design_phantom(_bench(source.bench))
    return float(phantom.wavelength_nm)


class _Photons(NamedTuple):
    """Photons at the objective's back: ``start`` as ``Rays.start``, and how far from the middle of
    the scanned field each was sent out, as a share of its radius."""

    start: np.ndarray
    place: np.ndarray


@lru_cache(maxsize=8)
def _photons(bench: str, seed: int) -> _Photons:
    """``HALF_THE_PHOTONS`` of them if ``MOST_RUNS`` give as many, a power of two, along the curve.

    Raises
    ------
    ValueError
        If hardly any light leaves the objective.
    """
    state = _bench(bench)
    phantom, emitter = design_phantom(state)
    start_z = start_z_mm(state)
    pieces: list[np.ndarray] = []
    kept = 0
    for run in range(MOST_RUNS):
        (found,) = phantom_objective_rays(state, phantom, emitter, PHOTONS_A_RUN, 1, seed + run)
        rays = {name: np.asarray(found.leaving.rays[name], float) for name in "xyzLMN"}
        on_mm = (start_z - rays["z"]) / rays["N"]
        place = np.hypot(found.origin_x_mm, found.origin_y_mm) / (emitter.radius_um / UM_PER_MM)
        piece = np.array(
            [
                rays["x"] + on_mm * rays["L"],
                rays["y"] + on_mm * rays["M"],
                rays["L"],
                rays["M"],
                rays["N"],
                place,
            ]
        )
        piece = piece[:, np.isfinite(piece[:5]).all(axis=0) & (rays["N"] > 0.0)]
        pieces.append(piece)
        kept += piece.shape[1]
        if kept >= HALF_THE_PHOTONS:
            break
    if kept < FEWEST_PHOTONS:
        raise ValueError(
            f"Hardly any of the phantom's light leaves the objective ({kept:,} of "
            f"{MOST_RUNS * PHOTONS_A_RUN:,} photons): is it focused into the tissue?"
        )
    count = min(HALF_THE_PHOTONS, 2 ** int(math.log2(kept)))
    photons = np.concatenate(pieces, axis=1)
    # They come with the least scattered first: cut off at the end, the widest light would be missing
    kept_ones = np.random.default_rng(seed).permutation(photons.shape[1])[:count]
    photons = photons[:, kept_ones]
    photons = photons[:, np.argsort(_along_the_curve(photons[:4]), kind="stable")]
    return _Photons(np.ascontiguousarray(photons[:5]), photons[5])


def _along_the_curve(values: np.ndarray) -> np.ndarray:
    """Each photon's place along a curve through (x, y, L, M) that keeps neighbours together: the
    bits of the four, in ranks, by turns (a Z-order curve)."""
    count = values.shape[1]
    key = np.zeros(count, dtype=np.int64)
    ranks = values.argsort(axis=1).argsort(axis=1) * 2**CURVE_BITS // count
    for bit in range(CURVE_BITS):
        for number, rank in enumerate(ranks):
            key |= ((rank >> bit) & 1) << (4 * bit + number)
    return key


def _as_rays(start: np.ndarray) -> Rays:
    count = start.shape[1]
    return Rays(
        np.ascontiguousarray(start), np.full(count, 1.0 / count), np.zeros(count, dtype=np.int64)
    )


def phantom_rays(source: PhantomSource, count: int, seed: int) -> Rays:
    """``count`` photons, or as many as there are, spread evenly over the whole set. Another
    ``seed`` gives others, as long as there are enough."""
    photons = _photons(source.bench, SEARCH_SEED)
    step = max(1, photons.start.shape[1] // count)
    first = int(np.random.default_rng(seed).integers(step))
    return _as_rays(photons.start[:, first::step])


def figure_rays(source: PhantomSource, part: str = "") -> Rays:
    """The photons of the figure that is given for a design, none of which the search used: all of
    them, or those from the ``CENTRE`` or the ``EDGE`` of the scanned field."""
    photons = _photons(source.bench, FIGURE_SEED)
    return _as_rays(photons.start[:, figure_rays_from(source, part)])


def figure_rays_from(source: PhantomSource, part: str = "") -> np.ndarray:
    """Which of the ``figure_rays`` come from the ``CENTRE`` or the ``EDGE`` (True or False for
    each); all of them without a part."""
    place = _photons(source.bench, FIGURE_SEED).place
    if part == CENTRE:
        return place <= CENTRE_WITHIN
    if part == EDGE:
        return place >= EDGE_FROM
    return np.ones(place.shape, dtype=bool)


def share_error(share: float, rays: Rays) -> float:
    """The statistical error (one standard error) of a share counted on that many photons."""
    return math.sqrt(max(share * (1.0 - share), 0.0) / rays.weight.size)


@lru_cache(maxsize=8)
def _packed(bench: str) -> tuple[np.ndarray, np.ndarray]:
    """(size x NA in mm^2, light in it) of the fullest cells, one more at a time; from (0, 0)."""
    start = _photons(bench, SEARCH_SEED).start
    x, y, L, M = start[:4]  # noqa: N806
    radius2, sine2 = x * x + y * y, L * L + M * M
    with np.errstate(invalid="ignore", divide="ignore"):
        turned = np.nan_to_num((x * L + y * M) / np.sqrt(radius2 * sine2))
    turn = np.arccos(np.clip(turned, -1.0, 1.0))
    edges = [
        np.linspace(0.0, radius2.max() * (1.0 + 1e-9), RINGS + 1),
        np.linspace(0.0, math.sqrt(sine2.max()) * (1.0 + 1e-9), SINES + 1) ** 2,
        np.linspace(0.0, math.pi * (1.0 + 1e-9), TURNS + 1),
    ]
    light = np.histogramdd(np.array([radius2, sine2, turn]).T, bins=edges)[0] / len(x)
    size = np.einsum("i,j,k->ijk", *(np.diff(edge) for edge in edges)) / math.pi
    light, size = light.ravel(), size.ravel()
    order = np.argsort(-light / size, kind="stable")
    order = order[light[order] > 0.0]
    return (
        np.concatenate([[0.0], np.cumsum(size[order])]),
        np.concatenate([[0.0], np.cumsum(light[order])]),
    )


def most_light_in(source: PhantomSource, etendue_mm2: np.ndarray | float) -> np.ndarray:
    """The most of the light that any region of this size x NA holds (in mm^2, pi left out twice, as
    ``collection_scene.source_etendue_mm2``)."""
    return np.interp(etendue_mm2, *_packed(source.bench))


def etendue_of_light(source: PhantomSource, share: np.ndarray | float) -> np.ndarray:
    """The least size x NA that holds this share of the light."""
    sizes, light = _packed(source.bench)
    return np.interp(share, light, sizes)


@lru_cache(maxsize=8)
def _width_mm(bench: str) -> float:
    x, y = _photons(bench, SEARCH_SEED).start[:2]
    return 2.0 * float(np.quantile(np.hypot(x, y), WIDTH_HOLDS))


def width_mm(source: PhantomSource) -> float:
    """How wide the light is at the objective's back: the diameter that holds ``WIDTH_HOLDS``."""
    return _width_mm(source.bench)


def bench_figure(state: OpticalState) -> tuple[float, float, str]:
    """What the bench itself says of a design behind its phantom: (the share of the light that the
    objective collects which lands on the detector, its statistical error, why there is none). It
    follows more photons than the search did, from other random numbers."""
    phantom, emitter = design_phantom(state)
    result = compute_scattered_collection(
        state, phantom, emitter, photons=CHECK_PHOTONS, replicates=CHECK_RUNS, seed=CHECK_SEED
    )
    if result.unavailable_reason:
        return float("nan"), float("nan"), result.unavailable_reason
    (depth,) = result.depths
    return depth.last_share, depth.last_share_error, ""
