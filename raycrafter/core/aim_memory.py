"""What aiming the fields at a filled stop remembers from one launch to the next
(``stop_aiming``, ``ray_launch``): the last solutions, the chief rays and the aiming maps
(``aim_maps``). All of it is only a place to start from or a result to take as found on the
very same system, so a memory does not change what is solved, only (rarely) which of two rays
that cross the stop at one place is found.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from optiland.optic import Optic

from raycrafter.core import aiming
from raycrafter.core.aim_maps import AimMap

MAX_KEPT_MAPS = 64  # aiming maps an ``AimMemory`` keeps (``keep_maps``)


@dataclass
class Solution:
    """One aiming's result, from which the next can start."""

    pupil_x: np.ndarray
    pupil_y: np.ndarray
    radius_mm: float  # of the stop
    chiefs: np.ndarray  # fields x 2: each chief ray's unknowns
    chief_slopes: np.ndarray  # fields x 2 x 2: for finding the chief ray
    unknowns: np.ndarray  # rays x 2
    slopes: np.ndarray  # rays x 2 x 2
    on_target: np.ndarray  # rays: False for those that could not get there
    signs: np.ndarray  # 2: -1 where the stop is inverted (``Aim.signs``)


class AimMemory:
    """Remembers aimed rays, so that the next aiming starts close to its answer.

    Between two redraws of a drag the rays hardly move, so starting from the last solution
    takes far fewer traces than starting afresh. What is remembered is only a first guess:
    the result is solved to the same targets either way. Where a pupil folds over, though, two
    rays cross the stop at one place, and which is found can depend on the start: once edits
    have settled, the window aims again with an empty memory (``gui.exact_spots``).
    """

    def __init__(self) -> None:
        self.solutions: dict[tuple, Solution] = {}
        self.launches = 0  # how many launches at a stop have used it
        # Each field's aiming map (``aim_maps``) from its last fresh aiming, by
        # ``light_key``: a start for aiming it again, at any pupil points.
        self.maps: dict[tuple, AimMap] = {}
        # Each field's chief ray, by ``light_key``, with the Optiland system it was solved on:
        # taken as found only by a launch on that very system (``Aim.launch``).
        self.chief_rays: dict[tuple, tuple[Optic, OneChief]] = {}

    def keep_maps(self, maps: dict[tuple, AimMap]) -> None:
        """Keep these fields' maps (by ``light_key``), with at most ``MAX_KEPT_MAPS``: the
        oldest go first, as fields edited step by step leave one behind at each step."""
        for key, fitted in maps.items():
            self.maps.pop(key, None)  # to the end, as the newest
            self.maps[key] = fitted
        while len(self.maps) > MAX_KEPT_MAPS:
            del self.maps[next(iter(self.maps))]

    def recall(self, key: tuple, pupil_x: np.ndarray, pupil_y: np.ndarray) -> Solution | None:
        """The last solution for this kind of launch, if it was for the same pupil points."""
        solution = self.solutions.get(key)
        if solution is None:
            return None
        same = np.array_equal(solution.pupil_x, pupil_x) and np.array_equal(
            solution.pupil_y, pupil_y
        )
        return solution if same else None


@dataclass
class Chiefs:
    """The chief rays of some fields, as ``Aim.find_chiefs`` found them."""

    chiefs: np.ndarray  # fields x 2
    chief_slopes: np.ndarray  # fields x 2 x 2
    slopes: np.ndarray  # fields x 2 x 2: about each chief ray
    aimable: np.ndarray  # fields
    centres: np.ndarray | None
    signs: np.ndarray  # 2


@dataclass
class OneChief:
    """One field's share of a ``Chiefs``: what a launch of that field alone can start from."""

    chief: np.ndarray  # 2
    chief_slopes: np.ndarray  # 2 x 2
    slopes: np.ndarray  # 2 x 2
    aimable: bool
    centre: np.ndarray | None  # 2, a beam's only
    signs: np.ndarray  # 2: those found with the other fields of its launch


class ChiefMemory:
    """Keeps the chief rays found for one launch, for more launches of the same fields at
    other pupil points, on the same system (#293), and each field's aiming map
    (``aim_maps``), from which their other rays start.

    Each launch at a filled stop first solves every field's chief ray, which does not depend
    on the pupil points. Probing a cut beam's pupil (``pupil_fit``) launches one field many
    times over: with this, its chief ray is solved once. The result is the same as solving
    it each time. Use a memory only while the bench, the system and the fields stay the same.
    """

    def __init__(
        self, memory: AimMemory | None = None, effort: aiming.AimingEffort = aiming.EXACT
    ) -> None:
        self.found: Chiefs | None = None
        # How hard the launches that use this memory try for a ray that will not aim (#447).
        self.effort = effort
        self.maps: dict[int, AimMap] = {}  # by field number; the first fitted is kept
        # Where to find a map for a field this memory has none for yet: one from a launch of
        # the same field on (nearly) the same system, such as the redraw it is part of.
        self.memory = memory
