"""The RayCrafter main window: side view on top, analysis plots below.

Laid out like a graphics editor: a palette of tools down the left
(``raycrafter.gui.tool_palette``) and a context bar across the top that shows the settings
of the active tool (``raycrafter.gui.context_bar``); on macOS the bar sits in the title bar.
What each tool does is in ``raycrafter.gui.tool_actions``.

- The add tools (paraxial lens, custom lens, aperture) make a ghost of the new
  element follow the pointer along the axis; a click places it and goes back to Move with it
  selected, Escape cancels. The focus lock sits at the left of the status bar.
- Hover a lens and it turns a darker shade; that is the lens the actions apply to. Drag a
  lens to slide it along the axis; drag it past a neighbour's centre to swap them. Drag the
  green line to move the image plane (not while "Lock focus" is on or the gap to it is
  locked). Click one of the gap dimensions below the lenses to type that distance;
  right-click it to lock or unlock it, or to collimate the output or focus by setting it
  (``raycrafter.gui.gap_optimiser``), or set several gaps at once
  (``raycrafter.gui.gaps_window``). Lenses joined by locked gaps move as one. The fields
  are defined at the source plane ("source"), which by default moves with the first lens;
  right-click its caption to unlock it, then drag it or type its gap.
- Hovering or selecting a lens marks its focal points (those of its assembly, as one optic).
  Dragged and placed elements snap to focal points and foci (Alt moves freely), and "Move to"
  in the element menu puts one exactly on a plane.
- Right-click a lens or aperture and tick "Aperture stop" to make it the stop (tagged "stop").
  "Fields fill the stop", in the field editor, then aims every field's rays to fill it; the
  status bar says if a field cannot, or if something clips the light before the stop.
- The Add detector tool puts a sensor on the image plane (one per design): it is drawn as a
  bar as tall as its active area, and the Detector tab beside the spot diagram shows the
  light on it. Select it to change its shape and size; Del over it removes it.
- Right-click a lens for Flip (F), Delete (Del or Backspace), the replace actions
  (``raycrafter.gui.lens_replacement``), Make Plossl, and the assembly
  actions: Make assembly (from lenses joined by locked gaps), Split assembly, and Save as
  user part. F flips a whole assembly. "Add custom lens" places a saved part, as one assembly.
- The RayCrafter menu has About and Quit. The File menu (``raycrafter.gui.file_actions``) has
  New, Open, Open Recent, Save, Save As, Save Without Original ZMX, Import ZMX and Export (ZMX, STEP, the bench
  as SVG). New, Open, Import and Quit ask first if the design has changed since it was last saved, opened or
  imported.
- Analyse > Web report opens the report in the web browser, where it stays up to date
  (``raycrafter.gui.report_actions``). Analyse > Tolerance analysis runs one and opens its
  report, saved beside the design file; Saved tolerance reports lists the design's earlier ones
  (``raycrafter.gui.tolerance_actions``).
- Optimise > A new design… searches the catalogue for a design, and A better lens for one lens
  (``raycrafter.gui.search_actions``); Optimise > Gaps… sets the gaps of
  the bench together (``raycrafter.gui.gaps_window``).
- Analyse > iPython console puts an iPython prompt beside the side view, in which ``rc`` is this
  window's bench (``raycrafter.gui.ipython_mode``).
- The Bench button (Ctrl+B) lists the lenses and fields; the 3D button shows the bench in 3D.
  Either covers two panes of plots, and 3D can be detached (``raycrafter.gui.docked_views``).
- The Edit menu has Undo and Redo. One action (a whole drag, a typed value) is one step; New,
  Open and Import clear the history.
- The plots below the side view are in three panes whose tabs follow the analysis mode
  (``raycrafter.gui.analysis_modes``): Summary, Rays, Field or Wavefront, chosen by the buttons
  at the right of the evaluation plane's row, View > <mode> plots (Cmd/Ctrl+1 to 4), or a
  double click on a tab in Summary.
- The Add field tool shows the field editor (``raycrafter.gui.field_editor``) in place of
  the right pane's plots, where fields are added, removed, edited and coloured while the
  bench updates live. Its "Light" drop-down also offers a scattering tissue phantom
  (``raycrafter.gui.phantom_editor``).

Updates come in two speeds, to keep the window responsive (see CLAUDE.md). The side view,
spot, through-focus plot and status bar are recomputed on every change (coalesced, so a
burst of drag events costs one recompute). Everything else waits until nothing is being
dragged (a lens, a plane or a slider of the field editor):

- The other plots (MTF, ray fan, field of view, field curvature and distortion, PSF, OPD fan
  and the rest) are faded while a drag goes on, then recomputed once the mouse is released
  (or SLOW_PLOT_DELAY_MS after a change that is not a drag), and only for the tab in front
  of each pane.
- The f-number needs an extra trace, so during a drag the status bar keeps showing the
  last value, and it is recomputed on release.
- The 3D view, if shown, is redrawn along with the slower plots.
- The side view's rays are drawn without antialiasing while the design is changing, and
  smoothly along with the slower plots.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import time
import webbrowser
from collections.abc import Callable, Hashable
from functools import partial
from typing import TYPE_CHECKING, Any

import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer, QUrl
from PyQt6.QtGui import (
    QCloseEvent,
    QDesktopServices,
    QGuiApplication,
    QKeyEvent,
    QShowEvent,
)
from PyQt6.QtWidgets import (
    QMainWindow,
    QStatusBar,
    QWidget,
)

from raycrafter import claude_connect, codex_connect, palette
from raycrafter.core import field_names, phantom_settings
from raycrafter.core.analysis import DetectorLight, FastTrace
from raycrafter.core.detector import DETECTOR_RAYS, DRAG_DETECTOR_RAYS
from raycrafter.core.field_colours import field_colours, wavelength_colours
from raycrafter.core.focusing import image_z_within_limits
from raycrafter.core.history import IMAGE_Z_TOLERANCE_MM
from raycrafter.core.image_surface import image_shape
from raycrafter.core.light_cut_policy import exact_light_cuts, quick_light_cuts
from raycrafter.core.light_guide_image import (
    core_light_by_wavelength,
    guide_point_shares,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import field_position_text
from raycrafter.core.rim_diffraction import without_rim_notes
from raycrafter.core.state import OpticalState
from raycrafter.core.trace_agreement import rays_agree, spots_agree
from raycrafter.gui.aberration_actions import AberrationActions
from raycrafter.gui.about_dialog import (
    DOCS_URL,
    EVALUATION_URL,
    AboutDialog,
    evaluation_url_with_link,
)
from raycrafter.gui.analysis_tab_control import AnalysisTabControl
from raycrafter.gui.app import fit_to_screen
from raycrafter.gui.context_bar import put_in_title_bar
from raycrafter.gui.element_commands import ElementCommands
from raycrafter.gui.exact_spots import DrawnDesign, ExactSpots, FreshTraces
from raycrafter.gui.failure_cover import FailureCovers
from raycrafter.gui.file_actions import FileActions
from raycrafter.gui.gap_optimiser import GapOptimiser
from raycrafter.gui.gaps_window import GapsWindow
from raycrafter.gui.image_simulation_window import ImageSimulationWindow
from raycrafter.gui.instrument_actions import InstrumentActions
from raycrafter.gui.lens_replacement import LensReplacer
from raycrafter.gui.lesson_actions import LessonActions
from raycrafter.gui.lost_release import mouse_button_is_down
from raycrafter.gui.parts_list_window import PartsListWindow
from raycrafter.gui.redraw_budget import RedrawBudget
from raycrafter.gui.report_actions import ReportActions
from raycrafter.gui.return_pass_actions import ReturnPassActions
from raycrafter.gui.safety_net import (
    collected_failures,
    keeping_failures,
    report_together,
    run_guarded,
    run_part_guarded,
)
from raycrafter.gui.search_actions import SearchActions
from raycrafter.gui.style import style_sheet
from raycrafter.gui.tolerance_actions import ToleranceActions
from raycrafter.gui.tool_actions import ToolActions
from raycrafter.gui.tool_palette import Tool
from raycrafter.gui.window_layout import WindowLayout

if TYPE_CHECKING:
    from raycrafter.gui.agent_link import AgentLink

SLOW_PLOT_DELAY_MS = 120  # the slower plots wait this long after the last change
# The same after a redraw that held spots back, should their exact pass not come to an end.
PLOTS_AFTER_SPOTS_MS = 5000
# While the evaluation plane is dragged, the plots in view follow it live only if they took no
# longer than this the last time (#245): the Strehl ratio against field takes 0.1 to 1 s, which
# would make the drag stutter. Slower ones are faded and wait for the release, as in other drags.
LIVE_PLOTS_BUDGET_MS = 40.0
STATUS_MESSAGE_MS = 5000


class MainWindow(WindowLayout, ElementCommands, AnalysisTabControl, QMainWindow):
    """Side view, analysis plots and controls in one window.

    Its methods are in four files: this one (start-up, redrawing after a change: the drag
    fast path and the slow path; undo, the detector tab), ``window_layout.WindowLayout``
    (building the widgets and menus and connecting their signals),
    ``element_commands.ElementCommands`` (commands on elements, gaps and fields) and
    ``analysis_tab_control.AnalysisTabControl`` (the analysis tabs and their panes).

    Parameters
    ----------
    model : OpticalModel, optional
        The bench to show. A new one is made if not given: the packaged default design, which
        is shown exactly as saved (no autofocus), as the application's first window does.
    focus_on_start : bool, optional
        Autofocus the bench before showing it. By default (None) that is done for a ``model``
        that is given, not for the default design, whose image plane was saved in focus (an
        autofocus would move it by about 0.1 mm). True or False overrides this.
    """

    # Set by the GUI tests: the update path's safety net then re-raises after reporting, so a
    # bug fails the test instead of only showing in the status bar (#277).
    reraise_errors = False

    # The window's agent link, set by ``AgentLink.start``: the port and browser token that
    # Help > Comparison with Zemax (web) hands to the evaluation site (#292). None without one.
    agent_link: AgentLink | None = None

    def __init__(
        self, model: OpticalModel | None = None, focus_on_start: bool | None = None
    ) -> None:
        super().__init__()
        self.setWindowTitle("RayCrafter")
        put_in_title_bar(self)  # on macOS, the context bar goes in the title bar
        self.resize(1450, 900)
        # Sized and placed on the screen before the menus are built, which creates the native
        # window on macOS (see fit_to_screen).
        fit_to_screen(self, QGuiApplication.primaryScreen().availableGeometry())
        self.setStyleSheet(style_sheet())
        pg.setConfigOptions(background=palette.PAPER, foreground=palette.TEXT, antialias=True)

        if focus_on_start is None:
            focus_on_start = model is not None  # the default design opens as it was saved
        self.model = model if model is not None else OpticalModel()
        # How the next redraw enters the undo history (see record_undo_step).
        self.undo_merge_key: Hashable | None = None
        self.next_redraw_is_undo_step = True
        self.next_redraw_counts_as_saved = False  # see show_replaced_design
        # "Lock focus" was switched off for a named design, and is to come back.
        self.lock_focus_released = False
        # It was last switched for a design, not by the user: undo and redo then switch it too.
        self.lock_focus_set_for_design = False
        # An example switched it on (``OpeningView.lock_focus``): the next design switches it off.
        self.lock_focus_set_by_example = False
        self.lifted_to_top = False  # see showEvent
        # What went wrong while redrawing (``safety_net``): whether the last redraw of the design
        # failed, and the errors of the parts of the update under way (None between updates).
        self.redraw_failed = False
        self.part_failures: list[Exception] | None = None
        self.failure_covers = FailureCovers()  # why, over the plots that failed
        # The last redraw's traces: the whole design's, and the one at the evaluation plane.
        self.drawn_traces: tuple[FastTrace, FastTrace] | None = None
        self.undrawn_plots: set[QWidget] = set()  # hidden since the last redraw's traces
        self.plot_update_ms: dict[QWidget, float] = {}  # how long each took the last time
        self.files = FileActions(self)  # the File menu
        self.replacer = LensReplacer(self)  # the lens menu's replace actions
        self.gap_optimiser = GapOptimiser(self)  # the gap menu's optimise actions
        self.lessons = LessonActions(self)  # Help > Optics tutorials
        self.reports = ReportActions(self)  # "Generate report", kept up to date
        self.tolerancing = ToleranceActions(self)  # Analyse > Tolerance analysis
        self.image_window: ImageSimulationWindow | None = None  # made when first asked for
        self.gaps_window: GapsWindow | None = None  # so is this one
        self.parts_window: PartsListWindow | None = None  # and this one
        self.lens_searches = SearchActions(self)  # Optimise > A new design, A better lens
        # Why analyses mean nothing for the design, by plot name (``update_tab_availability``)
        self.unavailable: dict[str, str] = {}
        # The last exact redraw's trace (at the evaluation plane), with the state it traced.
        self.settled_trace: tuple[OpticalState, FastTrace] | None = None
        self._build_widgets()
        self.aberrations = AberrationActions(self)  # the aberrations panel beside the side view
        self.return_pass = ReturnPassActions(self)  # light sent back by a mirror (#588)
        self.instruments = InstrumentActions(self)  # the Instruments menu and page (#377)
        self.tools = ToolActions(self)  # what the palette's tools do
        self.catalogue_drawer.dismissed.connect(self.tools.escape)
        self.optomech_drawer.dismissed.connect(self.tools.escape)
        self.instrument_drawer.dismissed.connect(self.tools.escape)
        self.scanner_drawer.dismissed.connect(self.tools.escape)
        self.polarisation_drawer.dismissed.connect(self.tools.escape)
        self.custom_drawer.dismissed.connect(self.tools.escape)
        self.objective_drawer.dismissed.connect(self.tools.escape)
        self._build_menus()
        self._connect_signals()

        # Updates are coalesced: many drag events trigger one recompute per event-loop pass.
        self.update_timer = QTimer(self)
        self.update_timer.setSingleShot(True)
        self.update_timer.timeout.connect(self.recompute_and_redraw)

        # The slower plots are redrawn only after changes have stopped for a moment.
        self.slow_timer = QTimer(self)
        self.slow_timer.setSingleShot(True)
        self.slow_timer.timeout.connect(self._update_next_slow_part)
        self._slow_parts: list[Callable[[], object]] | None = None  # still to do; None: all
        self._slow_failures: list[Exception] = []  # of the parts done
        # Lightly cut spots, measured exactly once the bench is still (``gui.exact_spots``).
        self.exact_spots = ExactSpots(
            self.model.evaluated_state,
            self.show_exact_spots,
            self.drawn_design,
            self.show_fresh_traces,
            self.measure_spots_in_redraw,
        )
        self.exact_spots.is_paused = lambda: self.is_dragging() or self.is_slow_path_under_way()
        # Where a redraw takes too long, cut spots wait for that pass (``gui.redraw_budget``).
        self.redraw_budget = RedrawBudget()

        if focus_on_start:
            with contextlib.suppress(ValueError):  # nowhere to focus: leave the image plane
                self.model.autofocus(move_source=False)
        self.side_view.rebuild_element_graphics()
        self.recompute_and_redraw()
        self.docked.restore()  # the bench or 3D view, if one was shown last time

        # The start-up bench (after its autofocus) counts as saved: New, Load and Quit ask
        # before throwing away a design that differs from the saved one. It is also where
        # undo stops.
        self.model.mark_saved()
        self.model.clear_undo_history()
        self.update_undo_actions()
        self.files.update_title()

    # ------------------------------------------------------------------ setup

    def statusBar(self) -> QStatusBar:
        """Return the footer beside the tool palette, including for temporary messages."""
        return self.footer

    # --------------------------------------------------------------- controls

    def on_bar_fields_changed(self, undo_merge_key: Hashable | None) -> None:
        """The context bar changed the fields or picked one: the field editor follows."""
        self.field_editor.refresh()
        self.request_update(undo_merge_key)

    def request_update(self, undo_merge_key: Hashable | None = None) -> None:
        """Schedule one recompute; repeated requests before it runs collapse into one.

        ``undo_merge_key`` names a value that changes in small steps, so that changes made
        in quick succession are undone together (see ``UndoHistory.record``).
        """
        self.undo_merge_key = undo_merge_key
        if not self.update_timer.isActive():
            self.update_timer.start(0)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Pressing Option (Alt) changes the label of the lens under the pointer, so redraw it."""
        if event.key() == Qt.Key.Key_Alt:
            self.side_view.place_name_tag()
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        """Releasing Option (Alt) restores the part number on the lens label."""
        if event.key() == Qt.Key.Key_Alt:
            self.side_view.place_name_tag()
        super().keyReleaseEvent(event)

    # ------------------------------------------------------------------ undo and redo

    def undo(self) -> None:
        """Edit > Undo."""
        self._step_through_history(self.model.undo)

    def redo(self) -> None:
        """Edit > Redo."""
        self._step_through_history(self.model.redo)

    def _step_through_history(self, step: Callable[[], bool]) -> None:
        """Run the model's undo or redo and show the result, unless something is being held."""
        if self.is_dragging():
            return
        self.finish_pending_redraw()  # a change not yet drawn must be recorded first
        if step():
            self.aberrations.follow_replaced_elements()
            if self.lock_focus_set_for_design:
                self.suit_lock_focus_to_chosen_design()
            self.show_replaced_design()

    def finish_pending_redraw(self) -> None:
        """Do the redraw that is due, if one is, now: what comes next is another undo step."""
        if self.update_timer.isActive():
            self.update_timer.stop()
            self.recompute_and_redraw()

    def record_undo_step(self) -> None:
        """Called by each redraw made with nothing held, so a whole drag is one step.

        Redraws that follow undo, redo, New or Load are not user actions: anything "Lock
        focus" changes during one becomes part of the step already shown.
        """
        if self.next_redraw_is_undo_step:
            self.model.record_undo_step(self.undo_merge_key)
        else:
            self.model.amend_undo_step()
        if self.next_redraw_counts_as_saved:
            # "Lock focus" may have refocused a design just opened; that is part of opening
            # it, as the start-up autofocus is part of starting, not an unsaved change.
            self.model.mark_saved()
            self.next_redraw_counts_as_saved = False
        self.next_redraw_is_undo_step = True
        self.undo_merge_key = None
        self.update_undo_actions()
        self.files.update_title()  # once per completed change, not on every drag event

    def update_undo_actions(self) -> None:
        """Grey out Undo or Redo when there is no step to take."""
        self.undo_action.setEnabled(self.model.history.can_undo)
        self.redo_action.setEnabled(self.model.history.can_redo)

    # ------------------------------------------------------------------ files

    def show_replaced_design(self, counts_as_saved: bool = False) -> None:
        """Redraw after undo, redo, New or Load, none of which is itself an undo step.

        ``counts_as_saved`` is True after New, Open and Import: the design as redrawn
        (after any "Lock focus" refocus) is the saved one.
        """
        self.show_new_design()
        self.next_redraw_is_undo_step = False
        self.next_redraw_counts_as_saved = counts_as_saved

    def show_new_design(self) -> None:
        """Redraw everything after the lenses or the whole design changed behind the view."""
        # What a placement just put on the bench may no longer be where it was, so ending the
        # placement must not select it.
        self.side_view.last_placed_elements = []
        self.side_view.cancel_placement()
        with self.tools.objectives.keeping_selection(), self.instruments.keeping_panel():
            self.side_view.rebuild_element_graphics()
        self.design_bar.refresh()
        self.field_editor.refresh()
        self.status_label.forget()
        self.request_update()

    def open_documentation(self) -> None:
        """Help > RayCrafter Documentation: open the online documentation in the web browser."""
        QDesktopServices.openUrl(QUrl(DOCS_URL))

    def open_connect_to_claude(self) -> None:
        """Help > Connect to Claude: open a page with the lines to paste, made for this install."""
        webbrowser.open(claude_connect.write_page().as_uri())

    def open_connect_to_codex(self) -> None:
        """Help > Connect to Codex: the same page for OpenAI's Codex."""
        webbrowser.open(codex_connect.write_page().as_uri())

    def open_evaluation(self) -> None:
        """Help > Comparison with Zemax (web): open the evaluation page in the web browser.

        With the agent link running, the address carries its port and browser token in the
        fragment, so that the page's "Open in RayCrafter" buttons can send designs here (#292).
        """
        link = self.agent_link
        url = (
            EVALUATION_URL
            if link is None
            else evaluation_url_with_link(link.server.port, link.server.browser_token)
        )
        QDesktopServices.openUrl(QUrl(url))

    def show_about(self) -> None:
        """RayCrafter > About: the icon, name, version and project link."""
        AboutDialog(self).exec()

    def showEvent(self, event: QShowEvent) -> None:
        """On the first show, lift the window to the top of the screen: ``fit_to_screen`` left
        room for a title bar, but on macOS the content now fills the title bar's place."""
        super().showEvent(event)
        if not self.lifted_to_top:
            self.lifted_to_top = True
            available = QGuiApplication.primaryScreen().availableGeometry()
            if self.frameGeometry().top() == self.geometry().top() > available.top():
                self.move(self.x(), available.top())

    def closeEvent(self, event: QCloseEvent) -> None:
        """Closing the window (or Quit) asks first if there are unsaved changes.

        A lesson is ended first, so that the question is about the user's own design.
        """
        if not self.lessons.leave_lesson("quitting"):
            event.ignore()
            return
        if self.files.confirm_discard_changes("quitting"):
            self.reports.stop()
            self.files.stop()
            self.tolerancing.stop()
            self.psf_panel.stop_light_sheet()
            self.two_photon_panel.stop()
            if self.gaps_window is not None:
                self.gaps_window.leave_no_process()
            self.lens_searches.stop()
            if self.image_window is not None:
                self.image_window.stop()
            self.design_bar.stop()
            self.docked.close_view_window()
            self.lessons.stop()
            self.ipython.stop()
            self.exact_spots.changed()  # no exact pass after the window has gone
            event.accept()
        else:
            event.ignore()

    def generate_report(self) -> None:
        """Open the report in the web browser (see ``raycrafter.gui.report_actions``)."""
        if not self.model.state.focusing_elements:
            self.statusBar().showMessage("Add a lens before generating a report", 5000)
            return
        self.reports.open_report()

    def show_image_simulation(self) -> None:
        """Open the image simulation window (``raycrafter.gui.image_simulation_window``)."""
        if self.image_window is None:
            self.image_window = ImageSimulationWindow(self.model, self)
        self.image_window.show()
        self.image_window.raise_()
        self.image_window.activateWindow()

    def show_gaps_window(self, element_index: int | None = None) -> None:
        """Optimise several gaps… (Analyse, and a gap's menu, whose gap is then ticked): the form,
        search and result of ``raycrafter.gui.gaps_window``."""
        if self.gaps_window is None:
            self.gaps_window = GapsWindow(self)
        self.gaps_window.open_on_bench(element_index)

    def show_parts_window(self) -> None:
        """View > Parts list…: what to buy for the design (``raycrafter.gui.parts_list_window``)."""
        if self.parts_window is None:
            self.parts_window = PartsListWindow(self)
        self.parts_window.open_on_bench()

    def on_lock_focus_toggled(self, locked: bool) -> None:
        """Lock focus on: the image plane follows best focus and cannot be dragged."""
        self.lock_focus_released = False  # the button now says what is wanted
        self.model.focus_is_locked = locked  # what is moved is then not held by the image plane
        self.lock_focus_set_for_design = False
        self.lock_focus_set_by_example = False
        self.side_view.set_image_line_locked(locked)
        self.request_update()

    def apply_image_gap_lock(self) -> None:
        """A locked gap to the image plane and "Lock focus" conflict, so only the lock applies.

        While the gap is locked (e.g. after opening a project or undoing), "Lock focus" is
        turned off and greyed out. Cheap enough to run on every redraw.
        """
        state = self.model.state
        image_gap_locked = bool(state.elements) and state.image_gap_locked
        if image_gap_locked and self.lock_focus_button.isChecked():
            self.lock_focus_button.blockSignals(True)  # no redraw of its own: one is running
            self.lock_focus_button.setChecked(False)
            self.lock_focus_button.blockSignals(False)
            self.model.focus_is_locked = False
            self.side_view.set_image_line_locked(False)
        self.lock_focus_button.setEnabled(not image_gap_locked)

    def apply_focus_locks(self) -> None:
        """Put the image plane where a locked gap to it, or else "Lock focus", wants it."""
        self.apply_image_gap_lock()
        if self.lock_focus_button.isChecked():
            with exact_light_cuts():  # it moves the image plane: measured exactly
                self.refocus_if_focus_in_view()

    def refocus_if_focus_in_view(self) -> None:
        """With "Lock focus" on, move the image plane to focus if that is visible.

        If it falls beyond the right edge of the side view, or there is nowhere to focus
        (see ``core.focusing``), the image plane stays where it was.
        """
        state = self.model.state
        if not state.focusing_elements:
            return

        previous_image_z = state.image_z
        try:
            focus_z = self.model.autofocus(move_source=False)
        except ValueError:
            return
        # As near the last element as the Focus button goes: under 1 mm behind a collimator (#603).
        focus_is_in_view = state.last_back_z() < focus_z <= self.side_view.image_max_z()
        if not focus_is_in_view:
            state.image_z = previous_image_z

    def suit_lock_focus_to_chosen_design(self) -> str:
        """Keep "Lock focus" from moving the image plane of a named design just put on the
        bench, so that it shows as it was kept.

        The lock is switched off if it would move that plane, and back on at the next design
        it would not move, unless the user has used the button in between.

        Returns
        -------
        str
            What was done, in words for the user; "" if nothing.
        """
        state = self.model.state
        locked = self.lock_focus_button.isChecked()
        if not (locked or self.lock_focus_released):
            return ""
        if state.elements and state.image_gap_locked:  # the lock cannot apply to this design
            return ""
        kept_z = state.image_z
        with exact_light_cuts():  # as the refocus itself is
            self.refocus_if_focus_in_view()
        moves = abs(state.image_z - kept_z) > IMAGE_Z_TOLERANCE_MM
        state.image_z = kept_z
        if moves != locked:
            return ""
        self.lock_focus_button.setChecked(not moves)
        self.lock_focus_released = moves  # after the toggle, which forgets it
        self.lock_focus_set_for_design = True
        return "Lock focus switched off" if moves else "Lock focus back on"

    # ------------------------------------------------------------------ redraw

    def recompute_and_redraw(self) -> None:
        """Re-trace the system; refresh the side view, spot, through-focus and readouts.

        An error is logged and shown in the status bar, and the last drawing stays (#277).
        Lightly cut spots keep their pattern (``light_cut_policy``): ``exact_spots`` measures
        them exactly once the bench has been still a while.
        """
        with quick_light_cuts():
            run_guarded(self, self._recompute_and_redraw)

    def _recompute_and_redraw(self) -> None:
        state = self.model.state
        self.exact_spots.changed()
        self.show_present_tabs()
        start = time.perf_counter()
        phantom_settings.follow_emitter(state)  # for the few edits made straight on the state
        try:
            self.apply_focus_locks()
        finally:
            # After any refocus, which is part of the same step; recorded even if the refocus
            # failed, so that Edit > Undo goes back one step, not two (#277).
            if not self.is_dragging():
                self.record_undo_step()
        by_height = self.aberrations.colour_by_height()  # "Colour by height" (#360)
        # While dragged, the spots of cut beams are measured the quicker way, to about 1 %; the
        # redraw on release measures them exactly (#412).
        exact = not self.is_dragging()
        self.side_view.section_switch.refresh(state, self.folded.is_shown())
        # A light guide has no exact pass that could measure its spots afterwards.
        spots_within_s = (
            self.redraw_budget.before_spots_s(dragging=not exact)
            if state.light_guide is None
            else None
        )
        traces_start = time.perf_counter()
        fast_trace = self.model.trace_fast(
            **self._drawing_options(),
            exact_lit_pupil=exact,
            spots_within_s=spots_within_s,
            from_memory=True,  # ``exact_spots`` aims afresh once edits have settled
        )
        # The spot and through-focus are those of the evaluation plane (#245), the side view's
        # rays the whole design's: the same trace while the plane is the image plane.
        evaluated_trace = (
            fast_trace
            if self.model.evaluation_z() is None
            else self.model.trace_at_evaluation_plane(
                exact_lit_pupil=exact, spots_within_s=spots_within_s, from_memory=True
            )
        )
        self.redraw_budget.took(
            dragging=not exact,
            traces_ms=(time.perf_counter() - traces_start) * 1000.0,
            held_back=fast_trace.spots_held_back or evaluated_trace.spots_held_back,
        )
        # Its spots, as exact as ``analysis.trace_spot`` traces them, spare the slow path
        # tracing the selected one again (``update_tab_availability``).
        self.settled_trace = (
            (copy.deepcopy(self.model.evaluated_state()), evaluated_trace) if exact else None
        )
        self.drawn_traces = (fast_trace, evaluated_trace)
        trace_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        if not self.is_dragging():
            # The axes are refitted only once nothing is held, so they never move under the
            # mouse; a design dragged beyond the view is brought into view on release.
            self.side_view.fit_to_design()
            # The end view shows the same height as the side view (#454).
            self.field_editor.field_sketch.set_side_view_half_height(
                self.side_view.fitted_y_range[1]
            )
        self.side_view.set_rays_settled(False)  # until the slow plots are updated
        self.side_view.colour_by_height = by_height
        self._draw_rays(fast_trace)
        self.view_buttons.refresh()
        if self.is_dragging():
            self.clear_focus_guides()  # out of date until the slow path draws them again
            self.phantom_results.hold_back()  # until the slow path has the design as it is left
        self._show_stop_values(fast_trace)
        self.context_bar.image_radius.show_shape(image_shape(state))
        self.context_bar.image_radius.show_aperture(state.image_semi_aperture_mm)
        self.update_teaching_overlays()  # on every change while shown, so they follow a drag
        self.tools.show_selected_aperture(fast_trace.aperture_open_diameters_mm)
        self.tools.show_selected_mirror()
        self.tools.objectives.show_selected()
        self.docked.refresh_bench()
        self.draw_live_plots()
        self.evaluation_bar.show_model(self.model)
        for pane in self.panes.panes:
            pane.heading.refresh()
        # The plots in view follow the evaluation plane live while it is dragged, if they are
        # quick enough (#245).
        live_plots = (
            self.side_view.evaluation_plane.is_dragging()
            and self.shown_plots_ms <= LIVE_PLOTS_BUDGET_MS
        )
        if live_plots:
            with without_rim_notes():  # nobody reads a note during a drag (#581)
                self.update_shown_plots()
        # The ray fan and the focus rays in view follow every change, as the spot does: each
        # takes about a millisecond (#360). So does the alignment card (#448), with fewer rays
        # while dragged: watching the light change as a plane moves is what it is for.
        live_panels = [
            panel
            for panel in (self.ray_fan_panel, self.focal_rays_panel, self.alignment_card_panel)
            if self.is_in_front(panel)
        ]
        if not live_plots:
            for panel in live_panels:
                self.update_panel(panel)
        if self.is_in_front(self.detector_panel):
            self.show_detector_light(fast_trace.detector_light)
        if self.side_view.detector.selected:
            self.tools.show_detector_settings()
        draw_ms = (time.perf_counter() - start) * 1000

        self.status_label.show_trace(
            self.model,
            fast_trace,
            self.is_dragging(),
            None if evaluated_trace is fast_trace else evaluated_trace,
        )
        self.side_view.set_timings(trace_ms, draw_ms)

        if live_plots:
            self.slow_timer.stop()  # the plots in view are already live
        elif self.is_dragging():
            # The slower plots wait for the mouse to be released; faded, they read as stale.
            self.slow_timer.stop()
            self.set_slow_plots_faded(True)
            self.two_photon_panel.stop()  # the drag needs the processor
            for panel in (self.ray_fan_panel, self.focal_rays_panel.plot_widget):
                panel.graphicsEffect().setEnabled(False)  # up to date: drawn above
        else:
            # Spots held back come first: the plots would keep the window busy meanwhile.
            held_back = evaluated_trace.spots_held_back
            self.start_slow_path(PLOTS_AFTER_SPOTS_MS if held_back else SLOW_PLOT_DELAY_MS)
            # They follow a plate being turned (#592)
            self.glass_readout.refresh_polarisation()
            self.collection_readout.refresh_polarisation()
            # Not with a light guide: its spot and RMS readout are the slow path's whole-core
            # ones, which the exact spots would only replace by the guide points' (#435).
            if self.model.state.light_guide is None:
                self.exact_spots.settled(evaluated_trace)

    def _drawing_options(self) -> dict[str, Any]:
        """The arguments of ``trace_fast`` that say which rays a redraw shows."""
        return {
            "detector_ray_count": self.detector_ray_count(),
            "ray_count": self.aberrations.drawn_ray_count(),
            "fan_along": self.side_view.section,  # the side view's rays, in its section (#449)
        }

    def _draw_rays(self, fast_trace: FastTrace) -> None:
        """Draw the traced rays on the bench, in the side view and the folded one."""
        self.side_view.update_view(fast_trace.paths, fast_trace.aperture_open_diameters_mm)
        self.folded.update(fast_trace, fit=not self.is_dragging())

    def _show_stop_values(self, fast_trace: FastTrace) -> None:
        """Show what a filled stop sets for each field, wherever the fields are edited."""
        values = fast_trace.stop_values
        of_selected = values[self.model.state.selected_field_index] if values else None
        if self.context_bar.field_settings is not None:
            self.context_bar.field_settings.refresh(of_selected)
        self.field_editor.show_stop(of_selected)
        self.field_editor.field_list.show_stop_values(values)

    def drawn_design(self) -> DrawnDesign:
        """The design as the side view draws it, for ``exact_spots`` to trace afresh."""
        is_evaluated = self.model.evaluation_z() is None
        state = None if is_evaluated else copy.deepcopy(self.model.state)
        return DrawnDesign(state, self._drawing_options())

    def show_fresh_traces(self, evaluated: OpticalState, fresh: FreshTraces) -> None:
        """Show the design traced again with its fields aimed afresh (``exact_spots``), and let
        the next redraw start from there. What agrees with the redraw is left as drawn."""
        if self.drawn_traces is None:
            return
        self.model.aim_memory = fresh.memory
        fast_trace, evaluated_trace = self.drawn_traces
        same_rays = rays_agree(fast_trace, fresh.drawn)
        if (
            same_rays
            and not evaluated_trace.spots_held_back
            and spots_agree(evaluated_trace.spots, fresh.evaluated.spots)
        ):
            return
        if not same_rays:
            self._draw_rays(fresh.drawn)
            self._show_stop_values(fresh.drawn)
            self.tools.show_selected_aperture(fresh.drawn.aperture_open_diameters_mm)
            self.start_slow_path(SLOW_PLOT_DELAY_MS)  # it says that the rays have settled
        self._show_settled_traces(evaluated, fresh.drawn, fresh.evaluated)

    def show_exact_spots(self, evaluated: OpticalState, exact: FastTrace) -> None:
        """Redraw the spot, through-focus and readouts with every cut spot measured exactly
        (``exact_spots``, on the design as it still is); the side view's rays stay."""
        if self.drawn_traces is None:
            return
        fast_trace, evaluated_trace = self.drawn_traces
        exact_evaluated = dataclasses.replace(
            evaluated_trace, spots=exact.spots, spots_held_back=False
        )
        exact_fast = exact_evaluated if evaluated_trace is fast_trace else fast_trace
        self._show_settled_traces(evaluated, exact_fast, exact_evaluated)

    def _show_settled_traces(
        self, evaluated: OpticalState, fast_trace: FastTrace, evaluated_trace: FastTrace
    ) -> None:
        """Show the spot, through-focus and readouts of traces that ``exact_spots`` made, in
        place of the last redraw's."""
        assert self.drawn_traces is not None
        was_held_back = self.drawn_traces[1].spots_held_back
        self.drawn_traces = (fast_trace, evaluated_trace)
        self.settled_trace = (evaluated, evaluated_trace)
        self.draw_live_plots()
        self.status_label.show_trace(
            self.model,
            fast_trace,
            False,
            None if evaluated_trace is fast_trace else evaluated_trace,
        )
        if was_held_back:
            self.redraw_budget.took(
                dragging=False, traces_ms=self.exact_spots.took_ms, held_back=False
            )
            self.start_slow_path(SLOW_PLOT_DELAY_MS)  # the plots, which waited for these spots

    def measure_spots_in_redraw(self) -> None:
        """Redraw with every spot measured in the redraw itself, as the pass in a thread that
        held-back ones wait for has failed (``exact_spots``). Should it fail here too, the status
        bar says so, as of any redraw."""
        self.redraw_budget.waits = False
        try:
            self.recompute_and_redraw()
        finally:
            self.redraw_budget.waits = True

    def detector_ray_count(self) -> int:
        """How many rays per field to count the detector's light with: none unless its tab
        shows, and fewer while something is dragged."""
        if not self.is_in_front(self.detector_panel):
            return 0
        return DRAG_DETECTOR_RAYS if self.is_dragging() else DETECTOR_RAYS

    def show_detector_light(
        self, light: list[DetectorLight] | None, whole_core: bool = False
    ) -> None:
        """Draw the Detector tab from each field's light (None with no detector). A light
        guide's is by wavelength (#330): of its whole core if ``whole_core`` (the slow path's,
        ``compute_core_on_detector``), else of its own points (the fast path's). With a tissue
        phantom it draws nothing: ``update_detector_tab`` shows the phantom's photons."""
        state = self.model.state
        if state.tissue_phantom is not None:
            return
        if state.light_guide is None or light is None:
            self.detector_panel.show_result(
                state.detector, light, field_colours(state), state.selected_field_index
            )
            return
        if not whole_core:
            light = core_light_by_wavelength(
                light,
                [each.wavelength_nm for each in state.fields],
                guide_point_shares(state.fields),
            )
        colour_of = wavelength_colours(state)
        self.detector_panel.show_result(
            state.detector,
            light,
            list(colour_of.values()),
            0,
            names=[f"{nm:g} nm" for nm in colour_of],
        )

    def update_detector_tab(self) -> None:
        """When the Detector tab is selected, trace and show its light."""
        if not self.is_in_front(self.detector_panel):
            return
        state = self.model.state
        if state.tissue_phantom is not None:
            self.detector_panel.request_phantom(state)  # on a thread
        elif state.detector is None:
            self.show_detector_light(None)
        elif state.light_guide is not None:
            self.show_detector_light(self.model.compute_core_on_detector(), whole_core=True)
        else:
            self.show_detector_light(self.model.compute_detector())

    def show_detector_tab(self) -> None:
        """Bring the Detector tab to the front, if the analysis mode shows it."""
        self.show_tab(self.detector_panel)

    def is_dragging(self) -> bool:
        """True while the mouse holds something that changes the design: an element, a plane,
        a slider of the field editor, the context bar or the aberrations panel, or the image
        plane in the Focus rays plot.

        The release can be lost (e.g. a dialog opened while the button was down), and the drag
        would then last for ever, with Undo and agents' edits held up. So a drag with no mouse
        button down is ended here, as the release would have ended it (#519).
        """
        holders = (
            self.side_view,
            self.field_editor,
            self.context_bar,
            self.aberrations.panel,
            self.focal_rays_panel,
        )
        if not any(holder.is_dragging() for holder in holders):
            return False
        if mouse_button_is_down():
            return True
        for holder in holders:
            if holder.is_dragging():
                holder.end_drag()
        return False

    def on_focal_image_dragged(self, wanted_z: float) -> None:
        """The image plane was dragged in the Focus rays plot: move it there, keeping it
        behind the last lens and inside the side view, as a drag there would."""
        self.model.state.image_z = image_z_within_limits(
            self.model.state, wanted_z, self.side_view.image_max_z()
        )
        self.request_update()

    def set_slow_plots_faded(self, faded: bool) -> None:
        """Fade the slower plots (out of date), or show them normally."""
        for fade in self.slow_plot_fades:
            fade.setEnabled(faded)
        self.scattered_light.set_faded(faded)

    def start_slow_path(self, delay_ms: int) -> None:
        """Bring the slower plots and readouts up to date after a delay, from the first of them
        on, whatever is still to do of an earlier time."""
        self._slow_parts = None
        self.slow_timer.start(delay_ms)

    def is_slow_path_under_way(self) -> bool:
        """Whether some of the slower plots and readouts are done and others still to do."""
        return self._slow_parts is not None and self.slow_timer.isActive()

    def _update_next_slow_part(self) -> None:
        """Bring the next of the slower plots and readouts up to date (``_slow_path_parts``).

        Each has a turn of its own, so that the window answers between two of them: together they
        take some tenths of a second on a design of many surfaces. ``slow_timer`` stays active
        until the last is done. A redraw starts them all again (``start_slow_path``).
        """
        if self.is_dragging():
            return  # they are recomputed when the drag ends (``start_slow_path``)
        if self._slow_parts is None:
            self._slow_parts, self._slow_failures = self._slow_path_parts(), []
        elif self.update_timer.isActive():
            return  # the redraw that is due starts them again
        part = self._slow_parts.pop(0)
        if self._slow_parts:
            self.slow_timer.start(0)
        with quick_light_cuts(), keeping_failures(self, self._slow_failures):
            run_part_guarded(self, part)
        if not self._slow_parts and not self.slow_timer.isActive():
            self._slow_parts = None
            report_together(self, self._slow_failures)

    def update_slow_plots(self) -> None:
        """Bring all the slower plots and readouts up to date now, in one go.

        Each part is guarded on its own, so that one that fails does not keep the others from
        updating (#517).
        """
        if self.is_dragging():
            return  # they are recomputed when the drag ends
        with quick_light_cuts(), collected_failures(self):
            for part in self._slow_path_parts():
                run_part_guarded(self, part)

    def _slow_path_parts(self) -> list[Callable[[], object]]:
        """What the slow path does (once changes have settled), in its order: the slower readouts,
        then the plots, which it un-fades. Quick for lightly cut spots, as
        ``recompute_and_redraw`` is."""
        parts: list[Callable[[], object]] = [
            lambda: self.side_view.set_rays_settled(True),
            self.update_focus_guides,
        ]
        if not self.update_timer.isActive():  # else a redraw is due, and this runs again after
            parts += [self._show_settled_readouts, self.source_focus_offer.refresh]
        parts.append(self.reports.design_settled)
        if self.image_window is not None:
            parts.append(self.image_window.design_changed)
        if self.gaps_window is not None:
            parts.append(self.gaps_window.bench_settled)
        if self.parts_window is not None:
            parts.append(self.parts_window.bench_settled)
        parts += [
            self.docked.refresh_3d,
            self.design_bar.refresh,  # whether the bench is now an edited design
            lambda: self.side_view.set_glass_hatching(self.glass_readout.refresh()),
            self.collection_readout.refresh,
            self.phantom_results.refresh,  # the phantom's light, in a thread
            self.field_editor.follow_phantom,
            self.scattered_light.refresh,
        ]
        if self.aberrations.is_open():
            # The beams and the field's wavelength may have changed.
            parts.append(self.aberrations.refresh)
        if self.lens_browser.isVisible():  # a changed wavelength changes what can be chosen
            parts.append(self.tools.tell_browser_the_wavelengths)
        parts += [
            self.instruments.refresh_results,  # the warnings of the instruments on the bench
            self.update_tab_availability,  # before the tabs: it may change which is in front
            *(partial(self.update_pane, pane) for pane in self.panes.panes),
            lambda: self.set_slow_plots_faded(False),
        ]
        return parts

    def _show_settled_readouts(self) -> None:
        """The status bar's slower readouts, and the notice that goes by one of them."""
        self.status_label.show_settled(self.model)
        self.focus_notice.refresh(self.status_label.output_is_collimated)

    def select_field(self, field_index: int) -> None:
        """Make a field the selected one, as the field panel does."""
        self.model.select_field(field_index)
        self.field_editor.refresh()
        self.request_update()

    def field_position(self) -> str:
        """Where the selected field is, for the plots' titles (e.g. "+2.5 deg", or for a scan
        position "x=-10.00°, y=0.00°")."""
        state = self.model.state
        light = state.selected_field
        return field_names.scan_position_text(state, light) or field_position_text(light)

    def field_title(self, field_index: int) -> str:
        """What a field is called in the plots' titles (``field_names.field_title``). Its number
        alone where a result is of a field that has just gone."""
        state = self.model.state
        if field_index >= len(state.fields):
            return field_names.field_name(field_index)
        return field_names.field_title(state, field_index)

    def _toggle_source_editor(self, opened: bool) -> None:
        self.tools.choose_tool(Tool.ADD_FIELD if opened else Tool.MOVE)

    def show_in_bottom_right(self, widget: QWidget) -> None:
        """Show the right pane's plots, or a tool's panel, bottom right."""
        self.catalogue_drawer.set_open(widget is self.lens_browser)
        self.optomech_drawer.set_open(widget is self.optomech_browser)
        self.instrument_drawer.set_open(widget is self.instrument_panel)
        self.docked.make_room()
        self.scanner_drawer.set_open(widget is self.scanner_browser)
        self.polarisation_drawer.set_open(widget is self.polarisation_browser)
        self.custom_drawer.set_open(widget is self.custom_parts_panel)
        self.objective_drawer.set_open(widget is self.objective_panel)
        self.source_button.button.setChecked(widget is self.field_editor)
        # drawers over the plots
        if widget in (
            self.lens_browser,
            self.optomech_browser,
            self.instrument_panel,
            self.scanner_browser,
            self.polarisation_browser,
            self.custom_parts_panel,
            self.objective_panel,
        ):
            widget = self.right_tabs
        if widget is self.field_editor:
            widget = self.editor_scroll
        if self.bottom_right.currentWidget() is widget:
            return
        self.bottom_right.setCurrentWidget(widget)
        self.docked.arrange()  # a docked view leaves the right column to the editor
        self._fit_source_editor()
        if widget is self.right_tabs:
            self.update_pane(self.right_tabs)  # it was not kept up to date while hidden

    def resizeEvent(self, event) -> None:
        """Let the source form use the spare row above its plot on wider windows."""
        super().resizeEvent(event)
        if hasattr(self, "analysis_layout"):
            QTimer.singleShot(0, self._fit_source_editor)

    def _fit_source_editor(self) -> None:
        if not hasattr(self, "editor_scroll"):
            return
        opened = self.bottom_right.currentWidget() is self.editor_scroll
        room = self.bottom_right.x() > self.evaluation_bar.geometry().right() + 8
        top = 0 if opened and room else 1
        item = self.analysis_layout.indexOf(self.bottom_right)
        row, _, _, _ = self.analysis_layout.getItemPosition(item)
        if row != top:
            self.analysis_layout.removeWidget(self.bottom_right)
            self.analysis_layout.addWidget(self.bottom_right, top, 4, 2 - top, 1)
            self.analysis_layout.removeWidget(self.editor_rule)
            self.analysis_layout.addWidget(self.editor_rule, top, 3, 2 - top, 1)
            self.bottom_right.raise_()
