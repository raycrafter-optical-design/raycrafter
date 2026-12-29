"""What the window works out again, exactly, once the bench has been still a while.

While a design is edited, the window keeps the spot pattern of a beam that rims cut only
lightly (``core.light_cut_policy``: within about 1 % of the exact RMS spot, and much
quicker on designs of many surfaces). Once nothing has changed for ``STILL_MS``, this traces
a copy of the design again in a thread, refitting every cut spot, and hands the window the
exact spots if the design is still the same; any change before then drops the result. A
design with no spot kept that way starts nothing. The spots that a slow redraw held back
(``gui.redraw_budget``) are measured the same way, after ``HELD_BACK_MS``. Those can be far off
until then, so the window is told if they could not be measured (``failed``).

Fields that fill the stop are aimed at it from the last redraw's solution (``AimMemory``), which
keeps a drag quick. Rarely the rays found, and so the numbers, are then not those of the design
opened afresh. So ``SETTLED_MS`` after the last edit the same pass aims and traces the whole
design again with nothing remembered, and hands the window all of it (``FreshTraces``). A
new edit stops its aiming at the next step (``aiming.given_up_when``), so it does not slow a drag.

One pass runs at a time: Python runs one thread's code at a time, so passes left over from quick
edits of a slow design would slow each other and the window. The next waits for the last to end.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from raycrafter.core import aiming
from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.analysis import FastTrace, trace_fast
from raycrafter.core.spots import has_kept_patterns
from raycrafter.core.state import OpticalState

logger = logging.getLogger(__name__)

STILL_MS = 5000  # how long the bench must be still before the exact pass starts
HELD_BACK_MS = 200  # the same where the redraw left the spots to it
SETTLED_MS = 300  # the same where the redraw aimed the fields from the one before


@dataclass
class DrawnDesign:
    """The design as the side view draws it, for ``FreshTraces``.

    Attributes
    ----------
    state : OpticalState or None
        The whole design (a copy); None if it is the one the spots are traced in, as while the
        evaluation plane is the image plane.
    options : dict
        The redraw's arguments for ``trace_fast`` (rays on the detector, rays drawn ...).
    """

    state: OpticalState | None
    options: dict[str, Any]


@dataclass
class FreshTraces:
    """A redraw's traces made again, with the fields aimed afresh."""

    drawn: FastTrace  # the whole design, as the side view draws it
    evaluated: FastTrace  # at the evaluation plane; ``drawn`` itself while that is the image's
    memory: AimMemory  # for the next redraw to start from


class _Signals(QObject):
    # Generation, design traced, FastTrace or FreshTraces, how long it took (ms).
    finished = pyqtSignal(int, object, object, float)


class ExactSpots:
    """Starts the exact pass after a settled redraw that kept a spot's pattern, and passes
    its spots to ``show`` if the design has not changed since.

    Parameters
    ----------
    evaluated_state : callable
        The design as the spots are traced (``OpticalModel.evaluated_state``).
    show : callable
        Given the design traced and its ``FastTrace`` with every spot exact.
    drawn_design : callable
        The ``DrawnDesign``, asked for when a pass that aims afresh starts.
    show_fresh : callable
        Given the design traced and its ``FreshTraces``.
    failed : callable
        Called if spots that a redraw held back could not be measured.
    """

    def __init__(
        self,
        evaluated_state: Callable[[], OpticalState],
        show: Callable[[OpticalState, FastTrace], None],
        drawn_design: Callable[[], DrawnDesign],
        show_fresh: Callable[[OpticalState, FreshTraces], None],
        failed: Callable[[], None] = lambda: None,
    ) -> None:
        self.evaluated_state = evaluated_state
        self.show = show
        self.drawn_design = drawn_design
        self.show_fresh = show_fresh
        self.failed = failed
        # While something is dragged, or the window is still at its slower plots, which a second
        # thread would hold up
        self.is_paused: Callable[[], bool] = lambda: False
        self.took_ms = 0.0  # the last pass handed to ``show``
        self.generation = 0  # bumped by every change; older results are dropped
        self._wait_ms = STILL_MS
        self._held_back = False  # the spots waiting are those of a slow redraw
        self._aims_afresh = False  # the redraw's fields were aimed from the one before
        self._overtaken = threading.Event()  # set by a change: the pass running gives up
        self._is_running = False  # a pass, perhaps of an earlier design
        self._is_due = False  # the next, as soon as that one has ended
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._start)
        self._signals = _Signals()
        self._signals.finished.connect(self._on_finished)

    def changed(self) -> None:
        """The design has changed (or is being redrawn): drop any pass waiting or running."""
        self.generation += 1
        self._overtaken.set()
        self._is_due = False
        self.timer.stop()

    def settled(self, spots_trace: FastTrace) -> None:
        """A settled redraw has drawn ``spots_trace``: wait for the bench to be still, then
        measure its spots exactly, if it kept the pattern of a cut one or held them back, and
        aim its fields afresh, if they were aimed from the redraw before."""
        self.changed()
        self._held_back = spots_trace.spots_held_back
        self._aims_afresh = spots_trace.aimed_from_memory
        if self._held_back:
            self._wait_ms = HELD_BACK_MS
        elif self._aims_afresh:
            self._wait_ms = SETTLED_MS
        elif has_kept_patterns(spots_trace.spots):
            self._wait_ms = STILL_MS
        else:
            return
        self.timer.start(self._wait_ms)

    def _start(self) -> None:
        if self.is_paused():  # e.g. something is held, though it has not moved yet
            self.timer.start(HELD_BACK_MS)  # ask again soon, not after the whole wait
            return
        if self._is_running:
            self._is_due = True
            return
        self._is_running = True
        generation = self.generation
        state = copy.deepcopy(self.evaluated_state())
        drawn = self.drawn_design() if self._aims_afresh else None
        overtaken = self._overtaken = threading.Event()

        def work() -> None:
            start = time.perf_counter()
            # A new thread starts outside ``quick_light_cuts``: every cut spot is refitted.
            try:
                with aiming.given_up_when(overtaken.is_set):
                    result: object = (
                        trace_fast(state, 0, AimMemory())
                        if drawn is None
                        else _trace_afresh(state, drawn)
                    )
            except aiming.AimingGivenUp as given_up:
                result = given_up  # the design has changed: ``_on_finished`` drops it
            except Exception as error:  # noqa: BLE001 (the quick spots simply stay)
                logger.exception("The spots could not be measured exactly")
                result = error
            try:
                took_ms = (time.perf_counter() - start) * 1000.0
                self._signals.finished.emit(generation, state, result, took_ms)
            except RuntimeError:  # the window has closed and Qt deleted the signal's object
                return

        threading.Thread(target=work, name="exact spots", daemon=True).start()

    def _on_finished(
        self, generation: int, state: OpticalState, result: object, took_ms: float
    ) -> None:
        self._is_running = False
        if self._is_due:
            self._is_due = False
            self._start()
            return
        if generation != self.generation:
            return
        if not isinstance(result, FastTrace | FreshTraces):
            if self._held_back:
                self.failed()
            return
        if state != self.evaluated_state():  # changed with no redraw, e.g. a name: once more
            self.timer.start(self._wait_ms)
            return
        self.took_ms = took_ms
        if isinstance(result, FreshTraces):
            self.show_fresh(state, result)
        else:
            self.show(state, result)


def _trace_afresh(evaluated: OpticalState, drawn: DrawnDesign) -> FreshTraces:
    """Both traces of a redraw, in its order, with nothing remembered from the one before."""
    memory = AimMemory()
    if drawn.state is None:
        trace = trace_fast(evaluated, memory=memory, **drawn.options)
        return FreshTraces(trace, trace, memory)
    drawn_trace = trace_fast(drawn.state, memory=memory, **drawn.options)
    evaluated_trace = trace_fast(evaluated, 0, memory)
    return FreshTraces(
        drawn_trace, dataclasses.replace(evaluated_trace, aimed_from_memory=False), memory
    )
