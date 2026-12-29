"""The tissue phantom's light, followed through the design, shown live in the window.

While the design has a tissue phantom, its Monte Carlo (``core.scattered_collection``) is run
in a background thread each time the design settles, and the window shows the share of the
emitted photons that leave the tissue top and reach the objective's front aperture (OFA), its
back aperture (OBA) and the detector, or the image plane with none. The headline (the share
at the detector or image plane) is in the status bar, in the place of "Light delivered"
(``CollectionReadout.show_phantom``); all four are in the phantom page of the field editor
(``PhantomResultsTable``).

Each run is two passes: a quick one with ``1 / QUICK_SHARE`` of the photons, then the full
one (``scattered_collection.PHOTONS``, the default sampling, so the core's kept Stage A runs
and rays at the OBA are shared with the other phantom analyses: an optics-only change is
quick). A result for a design that has changed since is dropped. The thread computes on a copy
of the design, so the window is never held up and never sees half an edit.
"""

from __future__ import annotations

import copy
import logging
import math
import threading
from collections.abc import Callable

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core import scattered_collection
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.plot_geometry import share_with_error_text as share_text
from raycrafter.core.scattered_collection import (
    DETECTOR,
    PHOTONS,
    DepthCollection,
    ScatteredCollection,
)
from raycrafter.core.state import OpticalState
from raycrafter.gui.status_readouts import READOUT_SEPARATOR

logger = logging.getLogger("raycrafter.gui")

QUICK_SHARE = 8  # the quick pass follows this fraction of the photons
COMPUTING = "computing…"
UNAVAILABLE = "Phantom light -"  # the status bar's line when it cannot be followed
# The rows of the phantom page's table: (label, tooltip)
ROWS = [
    ("Ballistic at objective", "Collected light never scattered"),
    ("Collected → image plane", "Collected light arriving, less known glass losses"),
]


# ---------------------------------------------------------------- words (no Qt)


def last_place_name(depth: DepthCollection) -> str:
    """ "detector" or "image plane": where the last of the design's places is."""
    return "detector" if depth.places[-1].place == DETECTOR else "image plane"


def headline_text(result: ScatteredCollection, full: bool = True) -> str:
    """The status bar's line, e.g. "Image plane: 76.0% of collected light   98.0% excluding
    transmission losses" (only the second number where the losses are not known); a quick pass's
    line ends "(refining…)"."""
    if result.unavailable_reason or not result.depths:
        return UNAVAILABLE
    depth = result.depths[0]
    last = depth.places[-1]

    def short(share: float) -> str:
        """No error bar, which is too much detail for the footer, and no room to spare."""
        text = share_text(share)
        return "100%" if text == "100.0%" else text

    place = last_place_name(depth).capitalize()
    text = f"{place}: {short(depth.last_share)} of collected light"
    if math.isfinite(last.with_losses.of_oba):
        rays_only = f"{short(last.fraction_of_oba)} excluding transmission losses"
        text = READOUT_SEPARATOR.join((text, rays_only))
    else:
        text += ", excluding transmission losses"
    return text if full else f"{text} (refining…)"


def table_values(result: ScatteredCollection) -> list[str]:
    """The values of the table's ``ROWS``, all "-" if the light cannot be followed."""
    if result.unavailable_reason or not result.depths:
        return ["-"] * len(ROWS)
    depth = result.depths[0]
    values = [
        share_text(
            depth.escape.get("ballistic_of_oba", math.nan),
            depth.escape.get("ballistic_of_oba_standard_error", math.nan),
        )
    ]
    values.append(share_text(depth.last_share, depth.last_share_error))
    return values


def details_heading(result: ScatteredCollection, full: bool = True) -> str:
    """What the shares of ``collected_rows`` are of, or why there are none."""
    if result.unavailable_reason:
        return f"The phantom's light cannot be followed: {result.unavailable_reason}"
    quick = "" if full else " A quick estimate: the full run is under way."
    return f"Of the light the objective collects:{quick}"


def collected_rows(result: ScatteredCollection) -> list[tuple[str, str]]:
    """The breakdown window's first rows: how much of the light the objective collects gets to the
    end, which is what the optics behind it can be judged by."""
    if result.unavailable_reason or not result.depths:
        return []
    depth = result.depths[0]
    last = depth.places[-1]
    with_losses = "unknown"
    if math.isfinite(last.with_losses.of_oba):
        with_losses = share_text(last.with_losses.of_oba, last.with_losses.standard_error_of_oba)
    place = last_place_name(depth)
    return [
        (f"Reach the {place}, including transmission and reflection losses", with_losses),
        (
            f"Reach the {place}, excluding those losses",
            share_text(last.fraction_of_oba, last.standard_error_of_oba),
        ),
        ("Never scattered", share_text(depth.escape.get("ballistic_of_oba", math.nan))),
    ]


def emitted_rows(result: ScatteredCollection) -> list[tuple[str, str]]:
    """The breakdown window's other rows, under a heading: each place on the way and the share of
    all the light emitted that reaches it."""
    if result.unavailable_reason or not result.depths:
        return []
    depth = result.depths[0]
    rows = [
        (f"Of the {depth.photons:,} photons emitted {depth.depth_um:g} µm deep:", ""),
        ("Leave the tissue top", share_text(depth.escape["escaped_top"])),
    ]
    for place in depth.places:
        share = share_text(place.fraction_of_emitted, place.standard_error_of_emitted)
        rows.append((f"Reach the {place.place}", share))
    last = depth.places[-1]
    if math.isfinite(last.with_losses.of_emitted):
        share = share_text(last.with_losses.of_emitted, last.with_losses.standard_error_of_emitted)
        rows.append(
            (f"Reach the {last.place}, including transmission and reflection losses", share)
        )
    return rows


# ---------------------------------------------------------------- the background runs


def run_passes(state: OpticalState, photons: int) -> ScatteredCollection:
    """The phantom's light through ``state`` with ``photons`` emitted (no Qt; any thread)."""
    phantom, emitter = design_phantom(state)
    return scattered_collection.compute_scattered_collection(
        state, phantom, emitter, photons=photons
    )


class _Signals(QObject):
    """Carries a pass's result from the worker thread to the window's thread."""

    # generation, the result (a ScatteredCollection, or the exception raised), full pass
    finished = pyqtSignal(int, object, bool)


class PhantomResults(QObject):
    """Runs the phantom's Monte Carlo in a background thread and shows its results.

    Parameters
    ----------
    model_source : callable
        Returns the window's model when asked.
    headline : CollectionReadout
        The status bar's "Light delivered" label, which shows the headline while the design
        has a phantom.
    table : PhantomResultsTable
        The phantom page's table.
    compute : callable, optional
        ``run_passes`` by default; tests may slow it down.
    """

    def __init__(
        self,
        model_source: Callable[[], OpticalModel],
        headline,
        table: PhantomResultsTable,
        compute: Callable[[OpticalState, int], ScatteredCollection] = run_passes,
    ) -> None:
        super().__init__()
        self._model_source = model_source
        self.headline = headline
        self.table = table
        self.compute = compute
        self.generation = 0  # bumped by each new request; older results are dropped
        self.requested: OpticalState | None = None  # the design last sent to the thread
        self.is_computing = False
        self._signals = _Signals()
        self._signals.finished.connect(self._on_finished)
        self._lock = threading.Lock()
        self._wanted: tuple[int, OpticalState] | None = None  # the next job for the thread
        self._wake = threading.Event()
        self._may_start = threading.Event()  # cleared while something is dragged
        self._may_start.set()
        self._thread: threading.Thread | None = None

    def hold_back(self) -> None:
        """Start no pass until the next ``refresh``: something is being dragged, and a pass
        would slow the drag. One already running goes on."""
        self._may_start.clear()

    def refresh(self) -> None:
        """Start a run if the design has a phantom and has changed since the last one (the
        window calls this once changes settle)."""
        try:
            self._request_run()
        finally:
            self._may_start.set()  # only now, so that no pass of an older design starts first

    def _request_run(self) -> None:
        state = self._model_source().state
        if state.tissue_phantom is None:
            if self.requested is not None:
                self.generation += 1  # drop any result still on its way
                self.requested = None
                self.is_computing = False
                with self._lock:
                    self._wanted = None  # and any run not yet started
            return
        if self.requested is not None and state == self.requested:
            return
        self.requested = copy.deepcopy(state)
        self.generation += 1
        self.is_computing = True
        self.headline.show_phantom(f"Phantom light {COMPUTING}")
        self.table.show_computing()
        with self._lock:
            self._wanted = (self.generation, self.requested)
        self._wake.set()
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, name="phantom light", daemon=True)
            self._thread.start()

    def _newer_waiting(self) -> bool:
        with self._lock:
            return self._wanted is not None

    def _work(self) -> None:
        """The thread: run the latest job's quick then full pass, giving up on a job as soon
        as a newer one waits."""
        while True:
            self._wake.wait()
            with self._lock:
                job, self._wanted = self._wanted, None
                self._wake.clear()
            if job is None:
                continue
            generation, state = job
            for photons, full in ((PHOTONS // QUICK_SHARE, False), (PHOTONS, True)):
                self._may_start.wait()
                if self._newer_waiting() or generation != self.generation:
                    break
                try:
                    result: object = self.compute(state, photons)
                except Exception as error:  # noqa: BLE001 (any failure is shown, not raised)
                    logger.exception("The tissue phantom's light could not be followed")
                    result = error
                try:
                    self._signals.finished.emit(generation, result, full)
                except RuntimeError:  # the window has closed and Qt deleted the signal's object
                    return
                if not isinstance(result, ScatteredCollection) or result.unavailable_reason:
                    break  # the full pass would say the same

    def _on_finished(self, generation: int, result: object, full: bool) -> None:
        """Show a pass's result, unless the design has changed since it was asked for."""
        if generation != self.generation:
            return
        if not isinstance(result, ScatteredCollection):
            self.is_computing = False
            self.headline.show_phantom(UNAVAILABLE, f"Could not be worked out: {result}")
            self.table.show_values(["-"] * len(ROWS), "failed", "")
            return
        finished = full or bool(result.unavailable_reason)
        self.is_computing = not finished
        self.headline.show_phantom(
            headline_text(result, finished),
            details_heading(result, finished),
            collected_rows(result),
            emitted_rows(result),
        )
        if result.unavailable_reason:
            status = "not available"
        elif finished:
            status = ""
        else:
            status = "refining…"
        last = last_place_name(result.depths[0]).capitalize() if result.depths else ""
        self.table.show_values(table_values(result), status, last)


class PhantomResultsTable(QWidget):
    """The phantom page's shares of the emitted photons: four rows, always the same size, so
    nothing moves as the numbers come and go. Values are greyed while a run is under way."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 6, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(1)
        heading = QLabel("% of collected light")
        heading.setStyleSheet("font-weight: bold;")
        heading.setToolTip("Share of the photons the objective collects")
        self.status = QLabel("")
        self.status.setStyleSheet(f"color: {palette.TEXT_MUTED};")
        self.status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(heading, 0, 0)
        grid.addWidget(self.status, 0, 1)
        self.row_labels: list[QLabel] = []
        self.values: list[QLabel] = []
        for row, (label, tip) in enumerate(ROWS, start=1):
            name = QLabel(label)
            name.setToolTip(tip)
            name.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
            value = QLabel("-")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(name, row, 0)
            grid.addWidget(value, row, 1)
            self.row_labels.append(name)
            self.values.append(value)
        grid.setColumnStretch(1, 1)
        # As wide as the sketch above, never wider, so that nothing beside it moves
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(1)

    def show_computing(self) -> None:
        """Grey the last values and say a run is under way."""
        self.status.setText(COMPUTING)
        for value in self.values:
            value.setStyleSheet(f"color: {palette.TEXT_MUTED};")

    def show_values(self, values: list[str], status: str, last_place: str) -> None:
        """Show a pass's values (greyed while it is only the quick pass) and its status."""
        stale = status == "refining…"
        for label, text in zip(self.values, values):
            label.setText(text)
            label.setStyleSheet(f"color: {palette.TEXT_MUTED};" if stale else "")
        if last_place:
            self.row_labels[-1].setText(last_place)
        self.status.setText(status)
