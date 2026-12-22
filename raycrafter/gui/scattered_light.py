"""A tissue phantom's scattered light in the side view.

With a phantom under the design, the side view's rays are only its ballistic light (the
fields). ``ScatteredLight`` adds where the scattered photons go (``core.scattered_paths``): a
translucent rose band, the radius that holds 90 % of the photons still going at each place
(in front of the objective's back aperture, of those it collects), and a few faint sample
photons, all under the fields' rays. (Its angle histograms, ``ScatteredPaths.leaving_tissue``
and ``leaving_objective``, are not shown in the window: Rob, 261209, they belong in the web report.)

The Monte Carlo takes from a tenth of a second to a few seconds, so it runs in a background
thread on a copy of the design, once changes settle (``refresh``, on the window's slow path).
Only the latest design's result is drawn: one that arrives for an older design is dropped,
and the latest is then worked out. While a result is due, or something is dragged, the band
is drawn faded. With no phantom nothing is drawn. Not drawn in the folded side view.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, Qt, pyqtSignal

from raycrafter import palette
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.scattered_paths import ScatteredPaths, compute_scattered_paths
from raycrafter.core.state import OpticalState, state_to_dict
from raycrafter.gui.style import colour_with_alpha, join_with_gaps

BAND_Z = -20  # under the lenses' fill and the fields' rays
SAMPLE_RAYS_Z = -19
SAMPLE_RAY_ALPHA = palette.SCATTERED_SAMPLE_ALPHA
EDGE_ALPHA = palette.SCATTERED_EDGE_ALPHA
FADED_OPACITY = 0.35  # while the result is out of date


def _paths_of(state: OpticalState) -> ScatteredPaths:
    """The scattered paths of a design (run in the background thread)."""
    phantom, emitter = design_phantom(state)
    return compute_scattered_paths(state, phantom, emitter)


class ScatteredLight(QObject):
    """Works out the scattered light in the background and draws it.

    Parameters
    ----------
    model : OpticalModel
        The design.
    side_plot : pg.PlotItem
        The side view's plot, where the band and the sample photons are drawn.
    """

    # (generation, ScatteredPaths or the error's text), from the background thread
    computed = pyqtSignal(int, object)

    def __init__(self, model: OpticalModel, side_plot: pg.PlotItem) -> None:
        super().__init__()
        self.model = model
        self.generation = 0  # of the latest design asked for
        self.design_key: str | None = None  # of the design last asked for
        self.running = False
        self.is_paused: Callable[[], bool] = lambda: False  # the main window's is_dragging
        self.shown: ScatteredPaths | None = None  # drawn now
        self.faded_by_window = False

        brush = colour_with_alpha(palette.SCATTERED_LIGHT, palette.SCATTERED_ALPHA)
        edge = pg.mkPen(colour_with_alpha(palette.SCATTERED_LIGHT, EDGE_ALPHA), width=1)
        self.upper = pg.PlotCurveItem(pen=edge)
        self.lower = pg.PlotCurveItem(pen=edge)
        self.band = pg.FillBetweenItem(self.upper, self.lower, brush=brush)
        self.sample_rays = pg.PlotCurveItem(
            connect="finite",
            pen=pg.mkPen(colour_with_alpha(palette.SCATTERED_LIGHT, SAMPLE_RAY_ALPHA), width=1),
        )
        for item, z_value in (
            (self.band, BAND_Z),
            (self.upper, BAND_Z),
            (self.lower, BAND_Z),
            (self.sample_rays, SAMPLE_RAYS_Z),
        ):
            item.setZValue(z_value)
            side_plot.addItem(item)
        self.computed.connect(self._on_computed, Qt.ConnectionType.QueuedConnection)
        self._draw(None)

    # ------------------------------------------------------------------ asking

    def refresh(self) -> None:
        """Follow the design: draw nothing without a phantom, else work out the scattered
        light if the design changed since it was last asked for (slow path)."""
        state = self.model.state
        if state.tissue_phantom is None:
            self.generation += 1
            self.design_key = None
            self._draw(None)
            return
        key = repr(state_to_dict(state))
        if key == self.design_key:
            return
        self.design_key = key
        self.generation += 1
        self._set_opacity()
        if not self.running:
            self._start(copy.deepcopy(state), self.generation)

    def _start(self, state: OpticalState, generation: int) -> None:
        self.running = True
        self._set_opacity()

        def work() -> None:
            try:
                result: object = _paths_of(state)
            except Exception as error:  # noqa: BLE001 (shown, never lost in a thread)
                result = f"Scattered light not worked out: {error}"
            try:
                self.computed.emit(generation, result)
            except RuntimeError:  # the window was closed meanwhile: nobody to tell
                pass

        threading.Thread(target=work, name="scattered light", daemon=True).start()

    def _on_computed(self, generation: int, result: object) -> None:
        self.running = False
        if generation != self.generation:  # the design changed meanwhile: work out the latest
            if self.is_paused():
                self.design_key = None  # not during a drag: ``refresh`` asks again after it
            elif self.model.state.tissue_phantom is not None:
                self._start(copy.deepcopy(self.model.state), self.generation)
            return
        paths = (
            result
            if isinstance(result, ScatteredPaths)
            else ScatteredPaths(unavailable_reason=str(result))
        )
        self._draw(paths)

    def is_busy(self) -> bool:
        """True while a result is being worked out."""
        return self.running

    # ------------------------------------------------------------------ drawing

    def set_faded(self, faded: bool) -> None:
        """Draw the band faded (the window's slow plots are out of date), or as usual."""
        self.faded_by_window = faded
        self._set_opacity()

    def _set_opacity(self) -> None:
        stale = self.faded_by_window or self.running
        for item in (self.band, self.upper, self.lower, self.sample_rays):
            item.setOpacity(FADED_OPACITY if stale else 1.0)

    def _draw(self, paths: ScatteredPaths | None) -> None:
        self.shown = paths
        if paths is None or paths.unavailable_reason or not paths.z_mm.size:
            for curve in (self.upper, self.lower, self.sample_rays):
                curve.setData([], [])
            self.band.setVisible(False)
            self._set_opacity()
            return
        finite = np.isfinite(paths.radius_mm)
        z_mm, radius_mm = paths.z_mm[finite], paths.radius_mm[finite]
        self.upper.setData(z_mm, radius_mm)
        self.lower.setData(z_mm, -radius_mm)
        self.band.setVisible(True)
        ray_z, ray_y = join_with_gaps(list(paths.ray_z_mm.T), list(paths.ray_y_mm.T))
        self.sample_rays.setData(ray_z, ray_y)
        self._set_opacity()

    def is_drawn(self) -> bool:
        """True while a band is drawn."""
        return self.band.isVisible()
