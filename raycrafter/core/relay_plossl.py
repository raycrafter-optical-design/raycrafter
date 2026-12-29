"""A relay of two Plossl pairs, to compare the found ones with (#608): what a person would build first.

Each Plossl is one catalogue achromat bought twice, crown facing crown, as near each other as
``plossl`` puts them (``PLOSSL_GAP_MM``). Its focal length is then whatever the catalogue gives, so
nothing is moved inside it: ``best_plossls`` tries every achromat as scan lens with every one as tube
lens whose focal lengths have about the ratio asked for, and moves only the distance between the two
and where the mirror and the objective stand. (``scan_lens_search._achromat_pair`` is another thing: two
achromats moved apart until they have a focal length.)

It is shown however poor it is, so nothing here is held to the limit on how far the beam moves. It has
no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from raycrafter.core.lens_search import NOT_ALLOWED
from raycrafter.core.oriented_lenses import SearchLenses
from raycrafter.core.placement import make_lens
from raycrafter.core.plossl import face_as_plossl
from raycrafter.core.relay_combinations import traced_relays
from raycrafter.core.relay_lists import APART_WANDER
from raycrafter.core.relay_task import Relays, RelayTask
from raycrafter.core.scan_lens_search import _is_achromat

# How far the ratio of the two focal lengths may be from the one asked for, and how far beyond the
# range asked for each may be: the first of these that gives any relay is taken
RATIO_REACH = (0.02, 0.05, 0.1)
FOCAL_REACH = (1.0, 1.25, 1.6, 2.0)
MIRROR_PLACES = 15  # that are tried, evenly between the nearest and the furthest
HALVINGS = 8  # of the step between them


def plossl_pairs(lenses: SearchLenses) -> tuple[np.ndarray, np.ndarray]:
    """Every achromat of the lenses as a Plossl pair: the two oriented lenses [n, 2], and the gap
    between their vertices [n, 1]."""
    oriented = lenses.oriented
    where = {
        (int(shape), bool(turned)): number
        for number, (shape, turned) in enumerate(
            zip(oriented.shape_index, oriented.reversed, strict=True)
        )
    }
    pairs, gaps_mm = [], []
    for shape in np.unique(oriented.shape_index[_is_achromat(oriented)]):
        left, right = make_lens(lenses.parts[shape]), make_lens(lenses.parts[shape])
        face_as_plossl(left, right)
        alone = where[int(shape), False]  # the same both ways round, it is there only once
        pairs.append([where.get((int(shape), lens.flipped), alone) for lens in (left, right)])
        gaps_mm.append([right.z - left.back_z])
    return np.array(pairs, dtype=int).reshape(-1, 2), np.array(gaps_mm).reshape(-1, 1)


def best_plossls(task: RelayTask, lenses: SearchLenses) -> tuple[Relays, str]:
    """The best relay of two Plossl pairs, or none; and what to know of it, or why there is none.

    Parameters
    ----------
    task : RelayTask
    lenses : SearchLenses
        Those of the task, with the part to buy for each.
    """
    pairs, gaps_mm = plossl_pairs(lenses)
    scan, tube = (each.ravel() for each in np.indices((len(pairs), len(pairs))))
    least_mm, most_mm = task.scan_focal_mm
    for ratio_reach in RATIO_REACH:
        for focal_reach in FOCAL_REACH:
            loose = replace(
                task,
                magnification_tolerance=ratio_reach,
                scan_focal_mm=(least_mm / focal_reach, most_mm * focal_reach),
                wander_limit=max(task.wander_limit, APART_WANDER),
            )
            relays = _with_mirror_moved(
                loose,
                np.concatenate([pairs[scan], pairs[tube]], axis=1),
                gaps_mm[scan],
                gaps_mm[tube],
            ).best(1)
            if len(relays):
                note = ""
                if focal_reach > 1.0:
                    own_mm = task.focal_length(relays.combination[:, :2], relays.gaps_mm[:, :1])[0]
                    asked = f"{least_mm:.3g}"
                    if most_mm > least_mm:
                        asked += f" to {most_mm:.3g}"
                    note = (
                        "No two pairs of achromats have the focal lengths asked for: this scan lens "
                        f"has {own_mm:.3g} mm, not {asked} mm"
                    )
                return relays, note
    if not len(pairs):
        return relays, "No achromat among the lenses searched"
    return (
        relays,
        "No two pairs of achromats have the ratio of focal lengths and pass all the light",
    )


def _with_mirror_moved(
    task: RelayTask, combination: np.ndarray, in_scan: np.ndarray, in_tube: np.ndarray
) -> Relays:
    """These relays, as they are, with the mirror where the merit is best."""
    settled = task.settled(combination, in_scan, in_tube)
    good = np.flatnonzero(settled.allowed)
    combination, gaps_mm = combination[good], settled.gaps_mm[good]
    nearest, furthest = settled.nearest_mm[good], settled.furthest_mm[good]
    allowed = np.ones(len(good), dtype=bool)

    def at(mirror_mm: np.ndarray) -> Relays:
        return traced_relays(task, combination, in_scan.shape[1] + 1, gaps_mm, mirror_mm, allowed)

    best = at(nearest)

    def try_at(mirror_mm: np.ndarray) -> None:
        nonlocal best
        tried = at(np.clip(mirror_mm, nearest, furthest))
        better = tried.merit < best.merit
        for name in ("mirror_mm", "objective_mm", "merit"):
            setattr(best, name, np.where(better, getattr(tried, name), getattr(best, name)))

    step = (furthest - nearest) / (MIRROR_PLACES - 1)
    for place in range(1, MIRROR_PLACES):
        try_at(nearest + place * step)
    for _ in range(HALVINGS):
        step = step / 2.0
        middle = best.mirror_mm
        for side in (-1.0, 1.0):
            try_at(middle + side * step)
    return best.take(np.flatnonzero(best.merit < NOT_ALLOWED))
