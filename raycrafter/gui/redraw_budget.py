"""How long a redraw may take before the spots of cut beams wait for it (``RedrawBudget``).

An edit must show at once. Most of a slow redraw is the search for the light of the beams that a
design cuts (``core.spots.refit_sparse_spots``), which only their spots' numbers need. Where the
last redraw took longer than ``BUDGET_MS``, the next draws the rays and keeps each cut spot's
pattern over the whole beam (``FastTrace.spots_held_back``); ``gui.exact_spots`` then measures
the spots in a thread, as soon as the bench is still. A design whose redraw is within the budget
never notices.
"""

from __future__ import annotations

BUDGET_MS = 100.0  # what a redraw's traces may take
# Of the budget, what the rays may take if the search for the light is to follow: it traces them
# several times more. So the first redraw of a slow design does not wait for it either.
SHARE_BEFORE_SPOTS = 0.5


class RedrawBudget:
    """Remembers what the last redraws took, while something is dragged and at rest."""

    def __init__(self) -> None:
        self._last_ms = {True: 0.0, False: 0.0}  # by whether something was dragged
        self.waits = True  # False: the spots are measured in the redraw, however long it takes

    def before_spots_s(self, dragging: bool) -> float | None:
        """How long the rays of the next redraw may take for its cut spots to be measured in it
        too (``trace_fast``'s ``spots_within_s``): 0 if the last one took too long."""
        if not self.waits:
            return None
        if self._last_ms[dragging] > BUDGET_MS:
            return 0.0
        return SHARE_BEFORE_SPOTS * BUDGET_MS / 1000.0

    def took(self, dragging: bool, traces_ms: float, held_back: bool) -> None:
        """A redraw's traces, or the exact spots after it, took this long. One that held its
        spots back does not tell what they take, so it changes nothing."""
        if not held_back:
            self._last_ms[dragging] = traces_ms
        if not dragging:
            self._last_ms[True] = 0.0  # each drag finds out for itself
