"""The spots of lightly cut beams, measured exactly once the bench has been still a while.

While a design is edited, the window keeps the spot pattern of a beam that rims cut only
lightly (``core.light_cut_policy``: within about 1 % of the exact RMS spot, and much
quicker on designs of many surfaces). Once nothing has changed for ``STILL_MS``, this traces
a copy of the design again in a thread, refitting every cut spot, and hands the window the
exact spots if the design is still the same; any change before then drops the result. A
design with no spot kept that way starts nothing.
"""

from __future__ import annotations

import copy
import logging
import threading
from collections.abc import Callable

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.analysis import FastTrace, trace_fast
from raycrafter.core.spots import has_kept_patterns
from raycrafter.core.state import OpticalState

logger = logging.getLogger(__name__)

STILL_MS = 5000  # how long the bench must be still before the exact pass starts


class _Signals(QObject):
    finished = pyqtSignal(int, object, object)  # generation, design traced, FastTrace


class ExactSpots:
    """Starts the exact pass after a settled redraw that kept a spot's pattern, and passes
    its spots to ``show`` if the design has not changed since.

    Parameters
    ----------
    evaluated_state : callable
        The design as the spots are traced (``OpticalModel.evaluated_state``).
    show : callable
        Given the design traced and its ``FastTrace`` with every spot exact.
    """

    def __init__(
        self,
        evaluated_state: Callable[[], OpticalState],
        show: Callable[[OpticalState, FastTrace], None],
    ) -> None:
        self.evaluated_state = evaluated_state
        self.show = show
        self.is_paused: Callable[[], bool] = lambda: False  # the main window's is_dragging
        self.generation = 0  # bumped by every change; older results are dropped
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._start)
        self._signals = _Signals()
        self._signals.finished.connect(self._on_finished)

    def changed(self) -> None:
        """The design has changed (or is being redrawn): drop any pass waiting or running."""
        self.generation += 1
        self.timer.stop()

    def settled(self, spots_trace: FastTrace) -> None:
        """A settled redraw has drawn ``spots_trace``: wait for the bench to be still, then
        measure its spots exactly, if it kept the pattern of a cut one."""
        self.changed()
        if has_kept_patterns(spots_trace.spots):
            self.timer.start(STILL_MS)

    def _start(self) -> None:
        if self.is_paused():  # something is held, though it has not moved yet
            self.timer.start(STILL_MS)
            return
        generation = self.generation
        state = copy.deepcopy(self.evaluated_state())

        def work() -> None:
            # A new thread starts outside ``quick_light_cuts``: every cut spot is refitted.
            try:
                result: object = trace_fast(state, 0, AimMemory())
            except Exception as error:  # noqa: BLE001 (the quick spots simply stay)
                logger.exception("The spots could not be measured exactly")
                result = error
            try:
                self._signals.finished.emit(generation, state, result)
            except RuntimeError:  # the window has closed and Qt deleted the signal's object
                return

        threading.Thread(target=work, name="exact spots", daemon=True).start()

    def _on_finished(self, generation: int, state: OpticalState, result: object) -> None:
        if generation != self.generation or not isinstance(result, FastTrace):
            return
        if state != self.evaluated_state():
            return
        self.show(state, result)
