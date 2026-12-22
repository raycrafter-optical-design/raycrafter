"""A tissue phantom's photons drawn as a density image, worked out away from the Qt thread.

The footprint diagram and the Detector tab show where the phantom's photons cross a surface
(``core.phantom_footprint``) when the design has a phantom. Its Monte Carlo takes from 0.1 s
(little scattering) to several seconds (a short scattering length), so ``PhantomJob`` runs it on
a thread of its own and hands back only the result of the latest request: one asked for while
another runs waits for it, and a result for a design that has since changed is dropped.

``DensityLayer`` draws the image: each bin's share of the photons emitted, on a log scale over
``DECADES`` decades below the densest bin (a ballistic core and a scattered halo differ by
orders of magnitude), with matplotlib's "inferno" reversed so that faint light fades into the
plot's paper and the densest is darkest. Empty bins are transparent.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QRectF, pyqtSignal

from raycrafter.core.phantom_footprint import DensityImage
from raycrafter.core.state import OpticalState, state_to_dict

DECADES = 3.0  # of density shown below the densest bin
COMPUTING_TEXT = "Tissue phantom: tracing its photons…"
OUTLINE_UNDERLAY_PX = 5  # a pale band under an outline drawn over the image
SCALE_TEXT = "log scale"


def share_text(fraction: float) -> str:
    """A share of the photons emitted, e.g. "1.39%" or "0.0221%" (three figures)."""
    if not np.isfinite(fraction):
        return "-"
    return f"{100.0 * fraction:.3g}%"


def design_key(state: OpticalState, *extra: Any) -> str:
    """What a phantom result depends on: the whole design, and what the panel adds."""
    return repr((state_to_dict(state), extra))


class PhantomJob(QObject):
    """Runs one function of a design at a time on a thread; ``finished(result)`` is emitted
    on the Qt thread for the latest request only (an exception is passed as the result)."""

    finished = pyqtSignal(object)
    _done = pyqtSignal(str, object)  # from the thread: (key, result)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._done.connect(self._on_done)
        self.running_key: str | None = None
        self.latest_key: str | None = None  # of the last request
        self.shown_key: str | None = None  # of the result last handed back
        self.shown_result: object = None  # the result last handed back
        self._waiting: tuple[str, Callable[[], Any]] | None = None
        self.is_paused: Callable[[], bool] = lambda: False  # the main window's is_dragging

    @property
    def busy(self) -> bool:
        """True while a request has not yet been answered."""
        return self.running_key is not None

    def request(self, key: str, work: Callable[[], Any]) -> bool:
        """Run ``work`` unless ``key`` is already shown or under way; True if it will run
        (the caller then says it is computing). ``work`` must not touch the window's state:
        give it a copy (``copy.deepcopy``)."""
        unanswered = self.latest_key != self.shown_key  # the request before this one
        self.latest_key = key
        if key == self.shown_key:
            if unanswered or self.running_key is not None:  # back to what is shown:
                self._waiting = None  # the other's result is not wanted, so hand back the shown
                self.finished.emit(self.shown_result)  # one again (the caption is restored)
            return False
        if key == self.running_key:
            self._waiting = None
            return False
        if self.running_key is not None:
            self._waiting = (key, work)
            return True
        self._start(key, work)
        return True

    def forget(self) -> None:
        """Drop what is shown and any result still to come (the panel shows something else)."""
        self.latest_key = self.shown_key = None
        self.shown_result = None
        self._waiting = None

    def _start(self, key: str, work: Callable[[], Any]) -> None:
        self.running_key = key

        def run() -> None:
            try:
                result = work()
            except Exception as error:  # noqa: BLE001 - shown to the user by the panel
                result = error
            try:
                self._done.emit(key, result)
            except RuntimeError:  # the panel was deleted meanwhile (its window closed)
                pass

        threading.Thread(target=run, daemon=True).start()

    def _on_done(self, key: str, result: object) -> None:
        self.running_key = None
        if self._waiting is not None:
            waiting, self._waiting = self._waiting, None
            if self.is_paused():
                return  # not during a drag: the panel asks again once it has ended
            if waiting[0] == self.latest_key:
                self._start(*waiting)
                return
        if key == self.latest_key:
            self.shown_key, self.shown_result = key, result
            self.finished.emit(result)


def run_on_copy(state: OpticalState, function: Callable[[OpticalState], Any]) -> Callable[[], Any]:
    """``function`` of a copy of the design, so the thread never sees later edits."""
    snapshot = copy.deepcopy(state)
    return lambda: function(snapshot)


class DensityLayer:
    """A density image in a plot, under its outlines (``z_value``)."""

    def __init__(self, z_value: float = -10) -> None:
        self.item = pg.ImageItem()  # [x bin, y bin], as numpy's histogram2d gives them
        self.item.setZValue(z_value)
        self.colour_map = pg.colormap.get("inferno", source="matplotlib")
        self.shown: DensityImage | None = None  # the image drawn last

    def show(self, image: DensityImage) -> None:
        """Draw the image (each bin's share; see the module's description)."""
        self.shown = image
        shares = image.shares
        rgba = np.zeros(shares.shape + (4,), dtype=np.ubyte)
        lit = shares > 0
        if lit.any():
            logs = np.log10(shares[lit])
            top = logs.max()
            scaled = np.clip((logs - (top - DECADES)) / DECADES, 0.0, 1.0)
            rgba[lit] = self.colour_map.map(1.0 - scaled, mode="byte")
            rgba[lit, 3] = 255
        self.item.setImage(rgba, autoLevels=False, levels=(0, 255))
        width = 2.0 * image.half_width_mm
        self.item.setRect(QRectF(-image.half_width_mm, -image.half_width_mm, width, width))
