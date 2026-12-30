"""The best MIRROR-SYMMETRIC relay, for the list of a 1:1 relay (#608).

A relay that keeps the beam's width may be the same lenses twice, the second half turned round. That
halves the number of different parts to buy and mount, and the second half then undoes the first
one's coma, distortion and lateral colour. What the two halves do to spherical aberration,
astigmatism, field curvature and axial colour adds up, and there two different halves can do better.
So nothing makes the search itself (``relay_lists``) keep to symmetry: ``relay_search`` ranks the best
symmetric relay with the designs found, by the same figure, and says what symmetry costs.

``mirror_pairs`` makes the best such relays of one focal length: every scan lens of the lists with
its own mirror image as the tube lens, then each lens of the best exchanged for every other, in both
halves at once. A lens that suits a mirror pair may be a poor scan lens by itself, as its coma does
not matter there, so the lists alone do not find it.

**What is the same in both halves:** the lenses, by part number, and the gaps between them. The two
mirrors stand about equally far from the glass, but not to the last tenth of a millimetre: the second
stands where the beam moves least. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np

from raycrafter.core.relay_combinations import Group, traced_relays, turned
from raycrafter.core.relay_task import Relays, RelayTask, no_relays, polish
from raycrafter.core.state import OpticalState, PlacedLens

Stop = Callable[[], bool]

# With the mirror at the front focal point its image stands as far behind the other half, so that a
# mirror pair works best about there; ``polish`` moves the mirror on. Tried at the seven places of
# ``relay_lists`` too, the best relay of each focal length was within 0.0004 waves of the one from there
KEPT = 300  # relays of each number of lenses that are polished
SWAP_BEAM, SWAP_SWEEPS = 12, 6
TRIED_PER_PLACE = 6  # of all lenses tried in one place of one relay, those that go on
ROUNDS = 8
FINAL, FINAL_ROUNDS = 40, 12
SAME_GAP_MM = 0.05  # gaps closer than this are the same: nobody sets them finer


def is_symmetric_bench(state: OpticalState) -> bool:
    """True if the second half of the lenses of a bench is the first half turned round, with the same gaps.
    Mirrors, and the ideal lens that a relay is judged with, are passed over; so are the distances to the
    mirrors at its two ends (see the module docstring)."""
    lenses = [
        each
        for each in state.elements
        if isinstance(each, PlacedLens) and not each.is_ideal_thin_lens
    ]
    gaps_mm = [behind.z - front.back_z for front, behind in pairwise(lenses)]
    return (
        len(lenses) > 1
        and all(_is_turned(one, other) for one, other in zip(lenses, reversed(lenses)))
        and all(abs(one - other) < SAME_GAP_MM for one, other in zip(gaps_mm, reversed(gaps_mm)))
    )


def _is_turned(one: PlacedLens, other: PlacedLens) -> bool:
    """True if a lens is another turned round. Their surfaces are listed as the maker has them, and
    ``flipped`` says which way round each stands."""
    if one.black_box is not None or other.black_box is not None:
        return one.black_box == other.black_box and one.flipped != other.flipped
    if _shape(one) != _shape(other):
        return False
    faces, inside = _shape(one)
    from_behind = tuple(
        (-curvature, conic, tuple(-each for each in terms), is_cylinder)
        for curvature, conic, terms, is_cylinder in reversed(faces)
    )
    return one.flipped != other.flipped or (faces == from_behind and inside == inside[::-1])


def _shape(lens: PlacedLens) -> tuple[tuple, tuple]:
    """Of each surface of a lens its curvature (1/mm), conic, aspheric terms and whether it is a cylinder; and
    the thickness and glass behind each but the last."""
    faces = tuple(
        (
            round(1.0 / each.radius, 9) if each.radius else 0.0,
            each.conic,
            tuple(each.aspheric_coefficients),
            each.is_cylinder,
        )
        for each in lens.surfaces
    )
    inside = tuple(
        (round(each.thickness_after, 6), each.material_after) for each in lens.surfaces[:-1]
    )
    return faces, inside


def mirrored(
    task: RelayTask, scan: np.ndarray, gaps_mm: np.ndarray, mirror_mm: np.ndarray, focal_mm: float
) -> Relays:
    """Scan lenses [n, k], each with its mirror image as the tube lens, traced whole; those that
    keep the limits.

    Parameters
    ----------
    task : RelayTask
        With a magnification of 1.
    scan : ndarray [n, k] of int
    gaps_mm : ndarray [n, k - 1]
        In the scan lens; the last is set for the focal length.
    mirror_mm : ndarray [n]
        From the mirror to the first vertex.
    focal_mm : float
        Of the scan lens.
    """
    count = scan.shape[1]
    combination = np.concatenate([scan, turned(task)[scan[:, ::-1]]], axis=1)
    gaps = np.concatenate([gaps_mm, np.zeros((len(scan), 1)), gaps_mm[:, ::-1]], axis=1)
    settled = task.complete(combination, gaps, count, np.full(len(scan), focal_mm))
    mirror = np.clip(mirror_mm, settled.nearest_mm, settled.furthest_mm)
    good = np.flatnonzero(settled.allowed & np.isfinite(mirror))
    allowed = np.ones(len(good), dtype=bool)
    return traced_relays(
        task, combination[good], count, settled.gaps_mm[good], mirror[good], allowed
    )


def is_mirror_pair(task: RelayTask, relays: Relays) -> np.ndarray:
    """True for each relay whose second half is its first turned round, in lenses and gaps."""
    if relays.scan_count != relays.tube_count:
        return np.zeros(len(relays), dtype=bool)
    lenses, gaps_mm = relays.combination, relays.gaps_mm
    same_lenses = (turned(task)[lenses[:, ::-1]] == lenses).all(axis=1)
    return same_lenses & (np.abs(gaps_mm - gaps_mm[:, ::-1]) <= SAME_GAP_MM).all(axis=1)


def mirror_pairs(
    task: RelayTask, scans: list[Group], pool: np.ndarray, focal_mm: float, stop: Stop
) -> list[Relays]:
    """The best mirror pairs of a scan lens's focal length, best first.

    Parameters
    ----------
    task : RelayTask
        With a magnification of 1.
    scans : list of Group
        The scan lenses of that focal length, a group for each number of lenses.
    pool : ndarray of int
        The lenses to exchange each lens for.
    focal_mm : float
    stop : callable

    Returns
    -------
    list of Relays
        One for each number of lenses that has any, and none for a search that was stopped meanwhile:
        what was not finished is not shown as the best.
    """
    found: list[Relays] = []
    for scan in scans:
        if stop() or not len(scan):
            continue
        relays = mirrored(task, scan.combination, scan.gaps_mm, scan.pupil_mm, focal_mm)
        relays = polish(task, relays.best(KEPT), ROUNDS, stop, mirrored=True)
        relays = _with_pairs_exchanged(task, relays, pool, focal_mm, stop)
        relays = polish(task, relays.best(FINAL), FINAL_ROUNDS, stop, mirrored=True)
        if len(relays) and not stop():
            found.append(relays)
    return found


def _with_pairs_exchanged(
    task: RelayTask, relays: Relays, pool: np.ndarray, focal_mm: float, stop: Stop
) -> Relays:
    """As ``relay_combinations.improved_by_swaps``, a lens and its mirror image at a time."""
    every, count = relays, relays.scan_count
    expanded: set[tuple[int, ...]] = set()
    for _ in range(SWAP_SWEEPS):
        now = every.best(SWAP_BEAM)
        rows = [row for row in range(len(now)) if tuple(now.combination[row]) not in expanded]
        if not rows or stop():
            break
        now = now.take(np.array(rows))
        expanded.update(tuple(row) for row in now.combination)
        new = no_relays(count, count)
        for row in range(len(now)):
            for place in range(count):
                scan = np.tile(now.combination[row, :count], (len(pool), 1))
                scan[:, place] = pool
                gaps_mm = np.tile(now.gaps_mm[row, : count - 1], (len(pool), 1))
                mirror_mm = np.full(len(pool), now.mirror_mm[row])
                own_mm = float(
                    task.focal_length(
                        now.combination[row : row + 1, :count],
                        now.gaps_mm[row : row + 1, : count - 1],
                    )[0]
                )
                tried = mirrored(task, scan, gaps_mm, mirror_mm, own_mm)
                new = new.joined(tried.best(TRIED_PER_PLACE))
        known = {tuple(row) for row in every.combination}
        fresh = [row for row in range(len(new)) if tuple(new.combination[row]) not in known]
        new = new.take(np.array(fresh, dtype=int)).best(5 * SWAP_BEAM)
        every = every.joined(polish(task, new, ROUNDS, stop, mirrored=True))
    return every
