"""The analysis modes: which plots the three panes below the side view hold (#345, #346).

The plots follow a reading sequence in three stages: the rays (where they land: spot, ray
fan, through focus), the field (how that changes across the field: field of view, field
curvature and distortion, quality against field) and the wavefront (the wavefront and the
image it makes: OPD fan, PSF, the star test, MTF, a field of stars). A mode chooses which
tabs each of the three panes holds and which is in front:

- a stage mode (Rays, Field, Wavefront) puts the main plots of one stage side by side, e.g.
  the spot next to the ray fan;
- Summary gives each pane one stage (left the rays, middle the field, right the wavefront),
  for comparisons across stages.

Every plot is in one stage, so it is in the same pane's tabs in that stage's mode and in
Summary (``STAGE_OF``). A widget can live in only one tab widget, so a mode change takes every
tab out of the panes and adds those of the new mode (``AnalysisPanes.set_mode``).

The mode is switched by the row of joined buttons at the left of the evaluation plane's row
(``ModeButtons``), by Cmd/Ctrl+1 to 4 (the View menu's entries), or, in Summary, by
double-clicking beside the selector to open the plot's stage. The mode never switches
by itself, except for a lesson step (``lesson_actions.show_plots``). Each mode remembers the tab
the user last clicked in each pane. The mode and those tabs are
window settings (``QSettings``), not part of the design: a fresh install starts in Summary,
afterwards in the mode last used.

The star pictures' two tabs and the eyepiece view (``TELESCOPE_TABS``) are there only while a telescope is on the
bench (``AnalysisPanes.set_hidden``): without one they are left out of the panes, and nothing
else moves. So is "Quality 2D" (``SCAN_MAP_TAB``) with fewer than two scanners that turn; with two that scan
the same way it is there, and says so.

A mode whose every tab means nothing for the design (``core.availability``) has its button
greyed, with the reason as its tooltip. If the mode in use becomes so, its panes simply show
greyed tabs.
"""

from __future__ import annotations

from enum import Enum

from PyQt6.QtCore import QObject, QSettings, pyqtSignal
from PyQt6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QTabWidget, QWidget

from raycrafter.gui.analysis_panels import AnalysisPane, grey_out_tabs, make_tabs
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX
from raycrafter.gui.style import PLOT_MIN_SIZE_PX
from raycrafter.gui.update_notice import ORGANISATION


class Mode(Enum):
    """An analysis mode; its value is the name on its button."""

    SUMMARY = "Summary"
    RAYS = "Rays"
    FIELD = "Field"
    WAVEFRONT = "Wavefront"


# The stages, in reading order: in Summary, the left, middle and right panes.
STAGES = (Mode.RAYS, Mode.FIELD, Mode.WAVEFRONT)
MODE_TIPS = {
    Mode.SUMMARY: "Summary: one pane per stage",
    Mode.RAYS: "Rays: where the rays land",
    Mode.FIELD: "Field: how it changes across the field",
    Mode.WAVEFRONT: "Wavefront: the wavefront and the image it makes",
}
# Cmd (macOS) or Ctrl with the mode's number, in the buttons' order.
MODE_SHORTCUTS = {mode: f"Ctrl+{number}" for number, mode in enumerate(Mode, start=1)}

# The tabs of each stage mode, by key, in its left, middle and right panes; the first of each
# is in front until the user chooses another.
STAGE_PANES: dict[Mode, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    Mode.RAYS: (("spot", "detector"), ("ray_fan",), ("through_focus", "focal_rays")),
    Mode.FIELD: (
        ("field_of_view", "footprint_diagram", "alignment_card"),
        ("field_curvature", "distortion"),
        ("quality", "scan_map", "vignetting", "back_aperture"),
    ),
    Mode.WAVEFRONT: (
        ("opd_fan", "wavefront_map", "zernike"),
        ("psf", "two_photon", "star_test"),
        ("mtf", "star_field", "eyepiece_view"),
    ),
}
# Summary: each pane holds every tab of one stage.
PANES: dict[Mode, tuple[tuple[str, ...], ...]] = {
    Mode.SUMMARY: tuple(sum(STAGE_PANES[stage], ()) for stage in STAGES),
    **STAGE_PANES,
}
# The tabs of the star pictures (#379) and the eyepiece view (#417), shown only with a telescope
# on the bench.
TELESCOPE_TABS = frozenset({"star_field", "star_test", "eyepiece_view"})
SCAN_MAP_TAB = "scan_map"  # "Quality 2D", shown only with two scanners that turn (#645, #652)
STAGE_OF = {key: stage for stage in STAGES for pane in STAGE_PANES[stage] for key in pane}

# QSettings keys
MODE_KEY = "analysis/mode"
FRONT_KEY = "analysis/front/{mode}/{pane}"  # the key of the tab in front


def shown_together(keys: list[str], mode: Mode) -> list[str]:
    """Which of these plots (keys, in the order named) a mode can show at once: those in its
    panes, the first named of each pane winning."""
    shown: dict[int, str] = {}
    for key in keys:
        for number, pane in enumerate(PANES[mode]):
            if key in pane:
                shown.setdefault(number, key)
    return [key for key in keys if key in shown.values()]


def mode_for_plots(keys: list[str], current: Mode, greyed: frozenset[Mode] = frozenset()) -> Mode:
    """The mode a lesson step naming these plots (keys, in order) should show: the only time
    the mode is switched for the user (Rob/coordinator, 261212).

    The current mode if it shows every named plot in front of some pane at once; else the
    first of Summary, Rays, Field, Wavefront that does; else the one showing the most, a mode
    with the first-named plot before others, then the current mode. A mode whose every tab
    is greyed (``greyed``) is never chosen, unless it is the current one.
    """
    unique = list(dict.fromkeys(keys))
    if not unique:
        return current
    candidates = [mode for mode in Mode if mode not in greyed or mode == current]

    def score(mode: Mode) -> tuple[int, bool, bool]:
        shown = shown_together(unique, mode)
        return len(shown), unique[0] in shown, mode == current

    if len(shown_together(unique, current)) == len(unique):
        return current
    return max(candidates, key=score)  # max keeps the first of equals: Summary's order


def window_settings() -> QSettings:
    """Where the window's own settings are kept (not the design's). The GUI tests replace this
    with a file of their own."""
    return QSettings(ORGANISATION, ORGANISATION)


class AnalysisPanes(QObject):
    """The three tab widgets below the side view (``panes``: left, middle, right) and the mode
    that fills them.

    Parameters
    ----------
    tabs : dict
        Every plot, by key (those of ``PANES``): its tab's label and its panel widget.

    Signals
    -------
    front_changed(QTabWidget)
        Another tab came to the front of this pane, or the pane was filled anew: its plot must
        be brought up to date.
    mode_changed(Mode)
        The mode was switched.
    """

    front_changed = pyqtSignal(object)
    mode_changed = pyqtSignal(object)

    def __init__(self, tabs: dict[str, tuple[str, QWidget]]) -> None:
        super().__init__()
        self.tabs = tabs
        for key, (_label, panel) in tabs.items():
            panel.setProperty("plotKey", key)
            panel.setMinimumSize(*PLOT_MIN_SIZE_PX)
        self.key_of = {panel: key for key, (_label, panel) in tabs.items()}
        self.panes: list[AnalysisPane] = [make_tabs([]) for _pane in range(3)]
        for pane in self.panes:
            pane.setObjectName("analysisPane")
        self.hidden: frozenset[str] = frozenset()  # keys of the plots left out for now
        self.reasons: dict[QWidget, str] = {}  # why a plot means nothing ("" if it does)
        self.notes: dict[QWidget, str] = {}  # the tooltip of an enabled tab
        self.settings = window_settings()
        # True while the panes are filled or greyed: the window brings the plots in front up to
        # date afterwards, once per pane, so no tab coming to the front meanwhile is computed.
        self.quiet = False
        for number, pane in enumerate(self.panes):
            pane.currentChanged.connect(
                lambda _index, number=number: self._on_front_changed(number)
            )
            # Only a tab the user clicks is remembered, not one that comes to the front because
            # another was greyed or the panes were filled (#345 review).
            pane.tabBar().tabBarClicked.connect(
                lambda index, number=number: self._on_tab_clicked(number, index)
            )
            pane.tabBarDoubleClicked.connect(
                lambda index, pane=pane: self._on_double_click(pane, index)
            )
        saved = self.settings.value(MODE_KEY, Mode.SUMMARY.value)
        self.mode = Mode(saved) if saved in {mode.value for mode in Mode} else Mode.SUMMARY
        self._fill_panes()

    # ------------------------------------------------------------------ choosing

    def set_mode(self, mode: Mode, front: QWidget | None = None) -> None:
        """Switch to ``mode``, with ``front`` (a panel) in front of its pane if given; else
        each pane shows the tab it last showed in that mode."""
        if mode == self.mode and front is None:
            return
        self.mode = mode
        self.settings.setValue(MODE_KEY, mode.value)
        if front is not None and front in self.key_of:
            pane = self.pane_number(self.key_of[front], mode)
            if pane is not None:
                self._remember(mode, pane, self.key_of[front])
        self._fill_panes()
        self.mode_changed.emit(mode)
        for pane in self.panes:
            self.front_changed.emit(pane)

    def set_hidden(self, keys: frozenset[str]) -> None:
        """Leave the plots with these keys out of the panes (those of ``TELESCOPE_TABS`` while
        no telescope is on the bench). Each pane keeps the tab in front, unless that is now
        hidden: then its first tab comes to the front. Quiet, like ``set_availability``: the caller
        brings the plots in front up to date (``MainWindow.update_shown_plots``)."""
        if keys == self.hidden:
            return
        fronts = [pane.currentWidget() for pane in self.panes]
        self.hidden = keys
        self._fill_panes()
        self.quiet = True
        try:
            for pane, front in zip(self.panes, fronts, strict=True):
                if front is not None and pane.indexOf(front) >= 0:
                    pane.setCurrentWidget(front)
        finally:
            self.quiet = False

    def visible_keys(self, mode: Mode) -> tuple[tuple[str, ...], ...]:
        """The plots of each pane in a mode, without the hidden ones."""
        return tuple(tuple(key for key in keys if key not in self.hidden) for keys in PANES[mode])

    def pane_number(self, key: str, mode: Mode | None = None) -> int | None:
        """Which pane (0 left, 1 middle, 2 right) holds a plot (by key) in a mode (the current
        one by default); None if the mode does not show it."""
        for number, keys in enumerate(self.visible_keys(mode or self.mode)):
            if key in keys:
                return number
        return None

    def tabs_holding(self, panel: QWidget) -> QTabWidget | None:
        """The pane that has ``panel`` as a tab now; None if the mode does not show it."""
        return next((pane for pane in self.panes if pane.indexOf(panel) >= 0), None)

    def show_tab(self, panel: QWidget) -> None:
        """Bring a plot's tab to the front, if the mode shows it (it never switches mode)."""
        pane = self.tabs_holding(panel)
        if pane is not None:
            pane.setCurrentWidget(panel)

    def front_panels(self) -> list[QWidget]:
        """The plot in front of each pane, left to right."""
        return [pane.currentWidget() for pane in self.panes]

    # ---------------------------------------------------------------- availability

    def set_availability(self, reasons: dict[QWidget, str], notes: dict[QWidget, str]) -> None:
        """Grey out the tabs of the plots that mean nothing (``reasons``, the tooltip), give
        the others their ``notes`` as tooltip, and keep both for the tabs of other modes.

        A greyed tab in front gives way to the first enabled one quietly: the caller brings
        the plots in front up to date (``MainWindow.update_shown_plots``)."""
        self.reasons = dict(reasons)
        self.notes = dict(notes)
        self.quiet = True
        try:
            for pane in self.panes:
                self._apply_availability(pane)
        finally:
            self.quiet = False

    def mode_reason(self, mode: Mode) -> str:
        """Why every tab of a mode means nothing for the design; "" if one of them does."""
        keys = [key for pane in self.visible_keys(mode) for key in pane]
        reasons = [self.reasons.get(self.tabs[key][1], "") for key in keys]
        return reasons[0] if all(reasons) else ""

    def _apply_availability(self, pane: AnalysisPane) -> None:
        panels = [pane.widget(index) for index in range(pane.count())]
        grey_out_tabs(pane, {panel: self.reasons.get(panel, "") for panel in panels})
        for panel in panels:
            index = pane.indexOf(panel)
            if pane.isTabEnabled(index):
                pane.setTabToolTip(index, self.notes.get(panel, ""))
        pane.heading.refresh()

    # ------------------------------------------------------------------- internals

    def _fill_panes(self) -> None:
        """Take every tab out of the panes and add the current mode's, each pane with its
        remembered tab in front. Quiet: nothing is computed (``set_mode`` asks once per pane).

        All three panes are emptied before any is filled: adding a panel still in another
        pane would take it from there, and that pane's next tab would come to the front."""
        self.quiet = True
        try:
            for pane in self.panes:
                pane.blockSignals(True)
            for pane in self.panes:
                while pane.count():
                    pane.removeTab(0)  # the panel is kept, only its tab goes
            for number, (pane, keys) in enumerate(
                zip(self.panes, self.visible_keys(self.mode), strict=True)
            ):
                for key in keys:
                    label, panel = self.tabs[key]
                    pane.addTab(panel, label)
                front = self.settings.value(FRONT_KEY.format(mode=self.mode.value, pane=number))
                if front in keys:
                    pane.setCurrentWidget(self.tabs[front][1])
            for pane in self.panes:
                pane.blockSignals(False)
                self._apply_availability(pane)
        finally:
            self.quiet = False

    def _remember(self, mode: Mode, pane: int, key: str) -> None:
        self.settings.setValue(FRONT_KEY.format(mode=mode.value, pane=pane), key)

    def _on_front_changed(self, number: int) -> None:
        if not self.quiet:
            self.front_changed.emit(self.panes[number])

    def _on_tab_clicked(self, number: int, index: int) -> None:
        """The user clicked a tab: remember it as this mode's choice for the pane."""
        pane = self.panes[number]
        panel = pane.widget(index)
        if panel in self.key_of and pane.isTabEnabled(index):
            self._remember(self.mode, number, self.key_of[panel])

    def _on_double_click(self, pane: QTabWidget, index: int) -> None:
        """In Summary, a double-clicked tab opens its stage's mode, with it in front; not a
        greyed tab, nor into a mode whose every tab is greyed."""
        panel = pane.widget(index)
        if self.mode != Mode.SUMMARY or panel not in self.key_of or not pane.isTabEnabled(index):
            return
        stage = STAGE_OF[self.key_of[panel]]
        if self.mode_reason(stage):
            return
        self.set_mode(stage, front=panel)


class ModeButtons(QWidget):
    """The joined, exclusive buttons Summary | Rays | Field | Wavefront that choose the mode.

    ``chosen(Mode)`` is emitted when one is clicked.
    """

    chosen = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.group = QButtonGroup(self)
        self.buttons: dict[Mode, QPushButton] = {}
        modes = list(Mode)
        for number, mode in enumerate(modes):
            button = QPushButton(mode.value)
            button.setObjectName("modeButton")
            # The style sheet rounds the outer ends only, so that the buttons read as one.
            position = "first" if number == 0 else "last" if number == len(modes) - 1 else ""
            button.setProperty("position", position)
            button.setCheckable(True)
            button.setFixedHeight(BOX_HEIGHT_PX)
            button.setToolTip(MODE_TIPS[mode])
            self.group.addButton(button, number)
            layout.addWidget(button)
            self.buttons[mode] = button
            button.clicked.connect(lambda _checked, mode=mode: self.chosen.emit(mode))
        self.group.setExclusive(True)

    def show_mode(self, mode: Mode) -> None:
        """Latch the button of the mode in use."""
        self.buttons[mode].setChecked(True)

    def show_reasons(self, reasons: dict[Mode, str]) -> None:
        """Grey out the button of each mode with a reason (its tooltip), enable the others."""
        for mode, button in self.buttons.items():
            reason = reasons.get(mode, "")
            button.setEnabled(not reason)
            button.setToolTip(reason or MODE_TIPS[mode])
