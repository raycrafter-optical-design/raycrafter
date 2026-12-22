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
  (``raycrafter.gui.gap_optimiser``). Lenses joined by locked gaps move as one. The fields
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
  (``raycrafter.gui.tolerance_actions``). View > View bench lists the lenses and fields.
- Analyse > iPython console puts an iPython prompt beside the side view, in which ``rc`` is this
  window's bench (``raycrafter.gui.ipython_mode``).
- View > Show 3D View opens a window showing the bench in 3D (``raycrafter.gui.view_3d``),
  brought up to date with the slower plots, once nothing is being dragged.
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
- The 3D view, if open, is redrawn along with the slower plots.
- The side view's rays are drawn without antialiasing while the design is changing, and
  smoothly along with the slower plots.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import sys
import time
import webbrowser
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QPoint, QSize, Qt, QTimer, QUrl
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDesktopServices,
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
    QShortcut,
    QShowEvent,
)
from PyQt6.QtWidgets import (
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from raycrafter import claude_connect, palette
from raycrafter.core.analysis import DetectorLight, FastTrace, airy_ring
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.black_box import check_black_box_wavelengths
from raycrafter.core.detector import DETECTOR_RAYS, DRAG_DETECTOR_RAYS
from raycrafter.core.field_colours import field_colours, wavelength_colours
from raycrafter.core.fields import chief_ray_angle_deg
from raycrafter.core.focal_links import put_source_on_focus_text
from raycrafter.core.focus_guides import focus_guides, folded_polylines, straight_polylines
from raycrafter.core.focusing import SourceOffFocusError
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.gaps import MIN_IMAGE_GAP_MM, SOURCE_GAP_INDEX
from raycrafter.core.history import IMAGE_Z_TOLERANCE_MM
from raycrafter.core.image_surface import image_shape
from raycrafter.core.instruments import has_telescope
from raycrafter.core.light_cut_policy import exact_light_cuts, quick_light_cuts
from raycrafter.core.light_guide import POINT_HEIGHTS
from raycrafter.core.light_guide_image import (
    core_image_from_spots,
    core_light_by_wavelength,
    guide_point_shares,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    black_box_side_text,
    distortion_current_value,
    field_position_text,
)
from raycrafter.core.section_view import Y_SECTION
from raycrafter.core.state import AnyElement, Instrument, OpticalState, PlacedLens
from raycrafter.gui.aberration_actions import AberrationActions
from raycrafter.gui.about_dialog import (
    DOCS_URL,
    EVALUATION_URL,
    AboutDialog,
    evaluation_url_with_link,
)
from raycrafter.gui.agent_activity import AgentActivity
from raycrafter.gui.alignment_card_panel import AlignmentCardPanel
from raycrafter.gui.analysis_modes import (
    MODE_SHORTCUTS,
    MODE_TIPS,
    TELESCOPE_TABS,
    AnalysisPanes,
    Mode,
    ModeButtons,
)
from raycrafter.gui.analysis_panels import (
    AnalysisPane,
    DistortionTab,
    FieldCurvatureTab,
    MtfPanel,
    RayFanPanel,
    SpotPanel,
    ThroughFocusPanel,
)
from raycrafter.gui.app import fit_to_screen
from raycrafter.gui.bench_viewer import BenchViewer
from raycrafter.gui.collection_readout import CollectionReadout
from raycrafter.gui.context_bar import ContextBar, hide_title_text, put_in_title_bar
from raycrafter.gui.custom_parts_panel import LENS, MIRROR, OBJECTIVE, CustomPartsPanel
from raycrafter.gui.design_bar import DesignBar
from raycrafter.gui.detector_panel import DetectorPanel
from raycrafter.gui.element_clipboard import ElementClipboard
from raycrafter.gui.element_menu import build_element_menu
from raycrafter.gui.evaluation_plane_view import (
    EvaluationPlaneBar,
    move_to_nearest_focus,
    set_separate,
    set_z,
)
from raycrafter.gui.exact_spots import ExactSpots
from raycrafter.gui.eyepiece_view_panel import EyepieceViewPanel
from raycrafter.gui.field_editor import GUIDE_RAYS, GUIDE_RAYS_LONG_NAMES, FieldEditor
from raycrafter.gui.field_settings import FieldSettings
from raycrafter.gui.file_actions import FileActions
from raycrafter.gui.focal_rays_panel import FocalRaysPanel
from raycrafter.gui.focus_guide_lines import guides_shown_setting, remember_guides_shown
from raycrafter.gui.focus_notice import FocusNotice, SourceFocusOffer
from raycrafter.gui.folded_view import FoldedViewSwitch
from raycrafter.gui.footprint_diagram_panel import FootprintDiagramPanel
from raycrafter.gui.gap_optimiser import GapOptimiser
from raycrafter.gui.glass_readout import GlassReadout
from raycrafter.gui.illumination import SourceButton
from raycrafter.gui.image_simulation_window import ImageSimulationWindow
from raycrafter.gui.image_surface_view import set_aperture as set_image_aperture
from raycrafter.gui.image_surface_view import set_radius as set_image_radius
from raycrafter.gui.instrument_actions import InstrumentActions
from raycrafter.gui.ipython_mode import IPythonMode
from raycrafter.gui.lens_browser import CatalogueDrawer, LensBrowser
from raycrafter.gui.lens_replacement import LensReplacer
from raycrafter.gui.lesson_actions import LessonActions
from raycrafter.gui.mirror_form import MirrorForm
from raycrafter.gui.objective_settings import ObjectiveSettings
from raycrafter.gui.optomech_browser import DRAWER_SHARE as OPTOMECH_DRAWER_SHARE
from raycrafter.gui.optomech_browser import OptomechBrowser
from raycrafter.gui.phantom_readout import PhantomReadout
from raycrafter.gui.phantom_results import PhantomResults
from raycrafter.gui.report_actions import ReportActions
from raycrafter.gui.safety_net import run_guarded
from raycrafter.gui.scanner_browser import DRAWER_SHARE as SCANNER_DRAWER_SHARE
from raycrafter.gui.scanner_browser import ScannerBrowser
from raycrafter.gui.scattered_light import ScatteredLight
from raycrafter.gui.side_readouts import COLUMN_GAP_PX, Workspace
from raycrafter.gui.side_view import SideView
from raycrafter.gui.singlet_form import SingletForm
from raycrafter.gui.star_panels import StarFieldPanel, StarTestPanel
from raycrafter.gui.status_readouts import StatusReadouts
from raycrafter.gui.style import section_label, style_sheet
from raycrafter.gui.sweep_panels import BackAperturePanel, FootprintPanel, VignettingPanel
from raycrafter.gui.teaching_overlays import GROUP_NAMES
from raycrafter.gui.tolerance_actions import ToleranceActions
from raycrafter.gui.tool_actions import ToolActions
from raycrafter.gui.tool_icons import focus_lock_icon
from raycrafter.gui.tool_palette import Tool, ToolPalette
from raycrafter.gui.user_part_dialog import UserPartDialog
from raycrafter.gui.wavefront_panels import (
    OpdFanPanel,
    PsfPanel,
    QualityVsFieldPanel,
    WavefrontMapPanel,
)
from raycrafter.gui.windows_shortcuts import create_shortcuts

if TYPE_CHECKING:
    from raycrafter.gui.agent_link import AgentLink
    from raycrafter.gui.view_3d import View3DWindow

# macOS adds AutoFill, Start Dictation and Emoji & Symbols to any menu called "Edit", none of
# which is any use here, and Qt has no setting to stop it. A zero-width space after the name
# looks the same but is not recognised, so the menu holds only RayCrafter's own items.
EDIT_MENU_TITLE = "Edit\u200b" if sys.platform == "darwin" else "Edit"
SLOW_PLOT_DELAY_MS = 120  # the slower plots wait this long after the last change
STALE_PLOT_OPACITY = 0.4  # the slower plots are this faded while a drag makes them out of date
# While the evaluation plane is dragged, the plots in view follow it live only if they took no
# longer than this the last time (#245): the Strehl ratio against field takes 0.1 to 1 s, which
# would make the drag stutter. Slower ones are faded and wait for the release, as in other drags.
LIVE_PLOTS_BUDGET_MS = 40.0
# After the title of a light guide's core image while it is of its centre and rim only (#330)
QUICK_CORE_IMAGE_NOTE = " (centre and rim)"
STATUS_MESSAGE_MS = 5000
PREVIOUS_DESIGN_KEY, NEXT_DESIGN_KEY = "Alt+Left", "Alt+Right"  # Option on a Mac
STATUS_LOCK_GAP_PX = 5  # room between the focus lock and readouts


class MainWindow(QMainWindow):
    """Side view, analysis plots and controls in one window.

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
        self.bench_viewer: BenchViewer | None = None  # made on first use, then kept
        self.view_3d: View3DWindow | None = None  # made on first use, then kept
        # How the next redraw enters the undo history (see record_undo_step).
        self.undo_merge_key: Hashable | None = None
        self.next_redraw_is_undo_step = True
        self.next_redraw_counts_as_saved = False  # see show_replaced_design
        # "Lock focus" was switched off for a named design, and is to come back.
        self.lock_focus_released = False
        self.title_text_hidden = False  # see showEvent
        self.files = FileActions(self)  # the File menu
        self.replacer = LensReplacer(self)  # the lens menu's replace actions
        self.gap_optimiser = GapOptimiser(self)  # the gap menu's optimise actions
        self.lessons = LessonActions(self)  # Teaching > Optics tutorials
        self.reports = ReportActions(self)  # "Generate report", kept up to date
        self.tolerancing = ToleranceActions(self)  # Analyse > Tolerance analysis
        self.image_window: ImageSimulationWindow | None = None  # made when first asked for
        # Why analyses mean nothing for the design, by plot name (``update_tab_availability``)
        self.unavailable: dict[str, str] = {}
        # The last exact redraw's trace (at the evaluation plane), with the state it traced.
        self.settled_trace: tuple[OpticalState, FastTrace] | None = None
        self._build_widgets()
        self.aberrations = AberrationActions(self)  # the aberrations panel beside the side view
        self.instruments = InstrumentActions(self)  # the Instruments menu and page (#377)
        self.tools = ToolActions(self)  # what the palette's tools do
        self.catalogue_drawer.dismissed.connect(self.tools.escape)
        self.optomech_drawer.dismissed.connect(self.tools.escape)
        self.scanner_drawer.dismissed.connect(self.tools.escape)
        self.custom_drawer.dismissed.connect(self.tools.escape)
        self._build_menus()
        self._connect_signals()

        # Updates are coalesced: many drag events trigger one recompute per event-loop pass.
        self.update_timer = QTimer(self)
        self.update_timer.setSingleShot(True)
        self.update_timer.timeout.connect(self.recompute_and_redraw)

        # The slower plots are redrawn only after changes have stopped for a moment.
        self.slow_timer = QTimer(self)
        self.slow_timer.setSingleShot(True)
        self.slow_timer.timeout.connect(self.update_slow_plots)
        # Lightly cut spots, measured exactly once the bench is still (``gui.exact_spots``).
        self.exact_spots = ExactSpots(self.model.evaluated_state, self.show_exact_spots)
        self.drawn_traces: tuple[FastTrace, FastTrace] | None = None  # the last redraw's
        self.shown_plots_ms = 0.0  # how long ``update_shown_plots`` took the last time

        if focus_on_start:
            with contextlib.suppress(ValueError):  # nowhere to focus: leave the image plane
                self.model.autofocus(move_source=False)
        self.side_view.rebuild_element_graphics()
        self.recompute_and_redraw()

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

    def _build_widgets(self) -> None:
        """Create the side view, the analysis plots and the control panel, and lay them out."""
        self.side_view = SideView(self.model)
        self.side_view.section_switch.changed.connect(self.recompute_and_redraw)
        self.folded = FoldedViewSwitch(self)  # View > Folded side view, in the side view's place
        self.ipython = IPythonMode(self, self.folded.stack)  # Analyse > iPython console, beside it
        self.spot_panel = SpotPanel()
        self.through_focus_panel = ThroughFocusPanel()
        self.focal_rays_panel = FocalRaysPanel()
        self.focal_rays_panel.field_chosen.connect(self.select_field)
        self.focal_rays_panel.image_dragged.connect(self.on_focal_image_dragged)
        self.focal_rays_panel.drag_finished.connect(self.request_update)
        self.detector_panel = DetectorPanel()
        self.mtf_panel = MtfPanel()
        self.ray_fan_panel = RayFanPanel()
        # Field curvature with the distortion beside it (#345)
        self.curvature_panel = FieldCurvatureTab()
        self.distortion_panel = DistortionTab()
        self.footprint_panel = FootprintPanel()  # the field of view, with the distortion (#345)
        self.footprint_diagram_panel = FootprintDiagramPanel()
        self.alignment_card_panel = AlignmentCardPanel()  # #448: drawn live, never faded
        self.quality_panel = QualityVsFieldPanel()  # RMS spot, RMS wavefront or Strehl (#345)
        self.vignetting_panel = VignettingPanel()
        self.psf_panel = PsfPanel()
        self.opd_fan_panel = OpdFanPanel()
        self.wavefront_map_panel = WavefrontMapPanel()
        self.back_aperture_panel = BackAperturePanel()
        # The star pictures (#379), worked out on a thread of their own.
        self.star_field_panel = StarFieldPanel()
        self.star_test_panel = StarTestPanel()
        self.eyepiece_view_panel = EyepieceViewPanel()  # #417
        self.eyepiece_view_panel.is_paused = self.is_dragging  # its animation waits for a drag

        # The slower plots fade while a drag leaves them out of date. The effect is switched
        # off (not set to full opacity) when they are current, so it costs nothing then.
        self.slow_plot_fades: list[QGraphicsOpacityEffect] = []
        slow_plots = (
            self.mtf_panel,
            self.ray_fan_panel,
            self.footprint_panel.plot_widget,
            self.footprint_diagram_panel.plot_widget,
            *self.quality_panel.plots,
            self.vignetting_panel,
            self.psf_panel.plot_widget,
            self.psf_panel.light_sheet_plot,
            self.opd_fan_panel,
            self.wavefront_map_panel,
            *self.curvature_panel.plots,
            *self.distortion_panel.plots,
            *self.back_aperture_panel.plots,
            *self.focal_rays_panel.plots,
            *self.star_field_panel.plots,
            *self.star_test_panel.plots,
            *self.eyepiece_view_panel.plots,
        )
        for panel in slow_plots:
            fade = QGraphicsOpacityEffect(panel)
            fade.setOpacity(STALE_PLOT_OPACITY)
            fade.setEnabled(False)
            panel.setGraphicsEffect(fade)
            self.slow_plot_fades.append(fade)

        # Three panes of equal width, whose tabs the analysis mode chooses (#345).
        self.panes = AnalysisPanes(
            {
                "spot": ("Spot", self.spot_panel),
                "detector": ("Detector", self.detector_panel),
                "ray_fan": ("Ray fan", self.ray_fan_panel),
                "through_focus": ("Through-focus", self.through_focus_panel),
                "focal_rays": ("Focus rays", self.focal_rays_panel),
                "field_of_view": ("Field of view", self.footprint_panel),
                # Short labels: Summary's middle pane holds six (#345 review).
                "footprint_diagram": ("Footprints", self.footprint_diagram_panel),
                "alignment_card": ("Card", self.alignment_card_panel),
                "field_curvature": ("Field curv.", self.curvature_panel),
                "distortion": ("Distortion", self.distortion_panel),
                "quality": ("Quality", self.quality_panel),
                "vignetting": ("Vignetting", self.vignetting_panel),
                "back_aperture": ("Back aperture", self.back_aperture_panel),
                "opd_fan": ("OPD fan", self.opd_fan_panel),
                "wavefront_map": ("Wavefront map", self.wavefront_map_panel),
                "psf": ("PSF", self.psf_panel),
                "mtf": ("MTF", self.mtf_panel),
                "star_field": ("Stars", self.star_field_panel),
                "star_test": ("Star test", self.star_test_panel),
                "eyepiece_view": ("Eyepiece", self.eyepiece_view_panel),
            }
        )
        self.left_tabs, self.middle_tabs, self.right_tabs = self.panes.panes
        self.show_present_tabs()
        self.mode_buttons = ModeButtons()
        self.mode_buttons.show_mode(self.panes.mode)
        # What brings each plot up to date while its tab is in front; the spot and the
        # through-focus are drawn on every change (``recompute_and_redraw``).
        self.plot_updates: dict[QWidget, Callable[[], None]] = {
            self.spot_panel: self.update_core_image,
            self.detector_panel: self.update_detector_tab,
            self.ray_fan_panel: self.update_ray_fan,
            self.focal_rays_panel: lambda: self.focal_rays_panel.refresh(
                self.model,
                self.aberrations.colour_by_height(),
                not self.side_view.image_line_fixed,
            ),
            self.footprint_panel: lambda: self.footprint_panel.refresh(
                self.model,
                not self.unavailable.get("distortion"),
                self.distortion_panel.reference,
            ),
            self.footprint_diagram_panel: lambda: self.footprint_diagram_panel.refresh(self.model),
            self.alignment_card_panel: lambda: self.alignment_card_panel.refresh(
                self.model, self.is_dragging()
            ),
            self.curvature_panel: self.update_field_curvature,
            self.distortion_panel: self.update_distortion,
            self.quality_panel: lambda: self.quality_panel.refresh(self.model),
            self.vignetting_panel: lambda: self.vignetting_panel.refresh(self.model),
            self.back_aperture_panel: lambda: self.back_aperture_panel.refresh(self.model),
            self.opd_fan_panel: lambda: self.opd_fan_panel.refresh(self.model),
            self.wavefront_map_panel: lambda: self.wavefront_map_panel.refresh(self.model),
            self.psf_panel: lambda: self.psf_panel.refresh(self.model),
            self.star_field_panel: lambda: self.refresh_star_picture(self.star_field_panel),
            self.star_test_panel: lambda: self.refresh_star_picture(self.star_test_panel),
            self.eyepiece_view_panel: lambda: self.refresh_star_picture(self.eyepiece_view_panel),
            self.mtf_panel: lambda: self.mtf_panel.show_result(
                self.model.compute_mtf(), self.field_position()
            ),
        }

        # The right pane shows its plots or the editor of the "Add field"
        # tool while it is active (see show_in_bottom_right).
        self.lens_browser = LensBrowser(self.model.catalog)
        self.optomech_browser = OptomechBrowser()  # the cage cubes (#450)
        self.scanner_browser = ScannerBrowser()  # the catalogue scanners (#487)
        # The Custom button's drawer (#368): its forms save through ``tools.custom_parts``.
        self.singlet_form = SingletForm(
            self.model.state.selected_field.wavelength_nm,
            lambda spec, name: self.tools.custom_parts.save_singlet(spec, name),
        )
        self.mirror_form = MirrorForm(
            lambda spec, name: self.tools.custom_parts.save_mirror(spec, name)
        )
        # The objective being placed; a selected one's settings stay in the context bar.
        self.drawer_objective_settings = ObjectiveSettings(in_drawer=True)
        self.custom_parts_panel = CustomPartsPanel(
            {
                LENS: self.singlet_form,
                MIRROR: self.mirror_form,
                OBJECTIVE: self.drawer_objective_settings,
            }
        )
        self.field_editor = FieldEditor(self.model)
        self.field_editor.fields_changed.connect(self.request_update)
        # Releasing one of its sliders brings back what is skipped during a drag.
        self.field_editor.drag_finished.connect(self.request_update)
        self.field_editor.refused.connect(
            lambda reason: self.statusBar().showMessage(reason, STATUS_MESSAGE_MS)
        )
        self.phantom_editor = self.field_editor.phantom_editor  # shown while Light is a phantom
        self.phantom_editor.changed.connect(self.request_update)
        # The phantom's scattered light in the side view, and its angles in the phantom panel
        self.scattered_light = ScatteredLight(self.model, self.side_view.getPlotItem())
        for reason_signal in (self.phantom_editor.refused, self.phantom_editor.note):
            reason_signal.connect(
                lambda reason: self.statusBar().showMessage(reason, STATUS_MESSAGE_MS)
            )
        self.bottom_right = QStackedWidget()
        # Keep the same column width for either page. A short laptop window
        # scrolls the form instead of moving the bench when the editor opens.
        self.editor_scroll = QScrollArea()
        self.editor_scroll.setObjectName("illuminationEditor")
        self.editor_scroll.setWidgetResizable(True)
        self.editor_scroll.setWidget(self.field_editor)
        self.editor_scroll.setMinimumWidth(
            self.field_editor.minimum_width_for_modes()
            + self.editor_scroll.verticalScrollBar().sizeHint().width()
            + 2 * self.editor_scroll.frameWidth()
        )
        for panel in (self.right_tabs, self.editor_scroll):
            self.bottom_right.addWidget(panel)

        bottom_row = QGridLayout()
        self.analysis_layout = bottom_row
        bottom_row.setHorizontalSpacing((COLUMN_GAP_PX - 1) // 2)
        bottom_row.setVerticalSpacing(12)
        bottom_row.setContentsMargins(0, 0, 0, 0)
        bottom_row.setRowStretch(1, 1)
        for index, tab_widget in enumerate((self.left_tabs, self.middle_tabs, self.bottom_right)):
            tab_widget.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
            column_index = index * 2
            if index:
                rule = QWidget()
                rule.setObjectName("columnRule")
                rule.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
                rule.setFixedWidth(1)
                bottom_row.addWidget(rule, 1, column_index - 1)
                if index == 2:
                    self.editor_rule = rule
            bottom_row.addWidget(tab_widget, 1, column_index)
            bottom_row.setColumnStretch(column_index, 1)

        central = Workspace(self.side_view, self.middle_tabs, self.mode_buttons)
        self.side_view.grid_changed.connect(central.update)
        layout = QVBoxLayout(central)
        layout.setSpacing(12)
        # Plot widgets report a large preferred height, which skewed the 2:3 split between the
        # side view and the bottom row; ignoring it lets the stretch factors alone decide.
        for plot_area in (
            self.folded.stack,
            self.ipython.row,
            self.left_tabs,
            self.middle_tabs,
            self.bottom_right,
        ):
            plot_area.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        layout.addWidget(self.lessons.bar)  # hidden unless a lesson is being played
        self.focus_notice = FocusNotice(self)  # hidden unless a plane has left a focal point
        layout.addWidget(self.focus_notice)
        self.source_focus_offer = SourceFocusOffer(self)  # hidden unless autofocus refused
        layout.addWidget(self.source_focus_offer)
        layout.addWidget(self.ipython.row, stretch=2)
        # The evaluation plane (#245): the row above the plots; the status bar says (#283) when
        # readouts follow it.
        self.evaluation_bar = EvaluationPlaneBar()
        self.evaluation_bar.separate_toggled.connect(lambda on: set_separate(self, on))
        self.evaluation_bar.z_chosen.connect(lambda z_mm: set_z(self, z_mm))
        self.evaluation_bar.nearest_focus_requested.connect(lambda: move_to_nearest_focus(self))
        bar_row = QHBoxLayout()
        bar_row.setSpacing(14)
        bar_row.addWidget(section_label("Analysis", 18))
        bar_row.addWidget(self.mode_buttons)
        rule = QWidget()  # a short, faint divider before the evaluation plane
        rule.setObjectName("columnRule")
        rule.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        rule.setFixedSize(1, 16)
        bar_row.addWidget(rule)
        bar_row.addWidget(self.evaluation_bar)
        bar_row.addStretch()  # the room to the right, above the right plot, stays clear
        bottom_row.addLayout(bar_row, 0, 0, 1, 5)
        layout.addLayout(bottom_row, stretch=3)
        # A native main-window status bar spans under every toolbar. Keep the
        # footer inside the central column so the tool palette reaches the sill.
        column = QWidget()
        rows = QVBoxLayout(column)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        rows.addWidget(central, 1)
        self.footer = QStatusBar()
        self.footer.setObjectName("footer")
        self.footer.setSizeGripEnabled(False)
        # Focus and its lock sit beside the status bar, not in it: a temporary message hides
        # everything a status bar holds.
        self.footer_row = QWidget()
        self.footer_row.setObjectName("footerRow")
        self.footer_row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        footer_layout = QHBoxLayout(self.footer_row)
        footer_layout.setContentsMargins(2, 1, 0, 0)  # the top one clears the border
        footer_layout.setSpacing(6)
        footer_layout.addWidget(self.footer, 1)
        rows.addWidget(self.footer_row)
        self.setCentralWidget(column)

        self.tool_palette = ToolPalette(self)
        self.focus_button = self.tool_palette.footer_focus(self.footer_row)
        footer_layout.insertWidget(0, self.focus_button)
        self.lock_focus_button = QToolButton()
        self.lock_focus_button.setObjectName("lockFocusButton")
        self.lock_focus_button.setCheckable(True)  # off by default
        self.lock_focus_button.setAccessibleName("Lock focus")
        self.lock_focus_button.setIcon(focus_lock_icon())
        self.lock_focus_button.setIconSize(QSize(20, 20))
        self.lock_focus_button.setFixedSize(28, 22)
        self.lock_focus_button.setToolTip("Lock focus")
        footer_layout.insertWidget(1, self.lock_focus_button)
        self.status_label = StatusReadouts()
        self.status_label.setContentsMargins(STATUS_LOCK_GAP_PX, 0, 0, 0)
        self.statusBar().addWidget(self.status_label, 1)
        self.agent_activity = AgentActivity()  # hidden unless an agent's analysis is running
        self.statusBar().addPermanentWidget(self.agent_activity)
        self.phantom_readout = PhantomReadout(lambda: self.model)  # shown only with a phantom
        self.statusBar().addPermanentWidget(self.phantom_readout)
        self.collection_readout = CollectionReadout(lambda: self.model)
        self.statusBar().addPermanentWidget(self.collection_readout)
        # With a tissue phantom, its light in the readout above and the phantom page's table
        self.phantom_results = PhantomResults(
            lambda: self.model, self.collection_readout, self.phantom_editor.results
        )
        self.glass_readout = GlassReadout(lambda: self.model)
        self.statusBar().addPermanentWidget(self.glass_readout)

        self.addToolBar(Qt.ToolBarArea.LeftToolBarArea, self.tool_palette)
        self.context_bar = ContextBar(self)
        self.context_bar.bench = self.side_view
        self.side_view.grid_changed.connect(self.context_bar.update)
        self.design_bar = DesignBar(self)
        self.context_bar.add_design_bar(self.design_bar)
        field_settings = FieldSettings(self.model, self.phantom_editor)
        field_settings.changed.connect(self.on_bar_fields_changed)
        field_settings.drag_finished.connect(self.request_update)
        field_settings.refused.connect(
            lambda reason: self.statusBar().showMessage(reason, STATUS_MESSAGE_MS)
        )
        self.context_bar.add_field_page(field_settings)
        field_settings.refresh()
        self.context_bar.show_page(Tool.MOVE)  # nothing is selected yet
        self.context_bar.aperture_drag_finished.connect(self.request_update)
        self.context_bar.paraxial_drag_finished.connect(self.request_update)
        self.context_bar.image_radius.radii_chosen.connect(
            lambda tangential_mm, sagittal_mm: set_image_radius(self, tangential_mm, sagittal_mm)
        )
        self.context_bar.image_radius.aperture_chosen.connect(
            lambda semi_aperture_mm: set_image_aperture(self, semi_aperture_mm)
        )
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.context_bar)
        self.source_button = SourceButton(self.field_editor)
        self.source_button.button.clicked.connect(self._toggle_source_editor)
        self.statusBar().addPermanentWidget(self.source_button)  # last: at the far right
        self.catalogue_drawer = CatalogueDrawer(central, self.mode_buttons, self.lens_browser)
        self.optomech_drawer = CatalogueDrawer(
            central, self.mode_buttons, self.optomech_browser, OPTOMECH_DRAWER_SHARE
        )
        self.scanner_drawer = CatalogueDrawer(
            central, self.mode_buttons, self.scanner_browser, SCANNER_DRAWER_SHARE
        )
        # As wide as its list and form need (share 0), not a share of the analysis width.
        self.custom_drawer = CatalogueDrawer(
            central, self.mode_buttons, self.custom_parts_panel, share=0.0
        )
        self.custom_parts_panel.width_changed.connect(self.custom_drawer.refit)

    def _build_menus(self) -> None:
        """The RayCrafter menu (About, Quit), File (see ``file_actions``), Edit, View, Analyse
        and Help.

        On macOS, Qt moves About and Quit into the application menu, which is named after
        the app, so they appear where Mac users expect them; the menu roles tell it which.
        """
        menu_bar = self.menuBar()

        def add_action(menu, text: str, slot, shortcut=None, role=None) -> QAction:
            action = menu.addAction(text)
            action.triggered.connect(slot)
            if shortcut is not None:
                action.setShortcut(QKeySequence(shortcut))
            if role is not None:
                action.setMenuRole(role)
            return action

        app_menu = menu_bar.addMenu("RayCrafter")
        add_action(app_menu, "About", self.show_about, role=QAction.MenuRole.AboutRole)
        add_action(
            app_menu,
            "Quit RayCrafter",
            self.close,  # closeEvent asks first if there are unsaved changes
            shortcut=QKeySequence.StandardKey.Quit,
            role=QAction.MenuRole.QuitRole,
        )

        self.files.build_menu(menu_bar.addMenu("File"))

        edit_menu = menu_bar.addMenu(EDIT_MENU_TITLE)
        self.undo_action = add_action(
            edit_menu, "Undo", self.undo, shortcut=QKeySequence.StandardKey.Undo
        )
        self.redo_action = add_action(edit_menu, "Redo", self.redo)
        # Shift with the undo keys redoes on every system, besides the system's own keys.
        shift_redo = QKeySequence("Ctrl+Shift+Z")
        other_redo_keys = [
            keys
            for keys in QKeySequence.keyBindings(QKeySequence.StandardKey.Redo)
            if keys != shift_redo
        ]
        self.redo_action.setShortcuts([shift_redo, *other_redo_keys])
        self.clipboard = ElementClipboard(self)
        self.clipboard.add_menu_actions(edit_menu)

        view_menu = menu_bar.addMenu("View")
        self.view_bench_action = add_action(
            view_menu, "View bench", self.open_bench_viewer, shortcut="Ctrl+B"
        )
        self.view_bench_action.setToolTip(
            "List the lenses and fields with the numbers scripts and AI agents use for them"
        )
        self.image_simulation_action = add_action(
            view_menu, "Image simulation...", self.show_image_simulation, shortcut="Ctrl+I"
        )
        self.image_simulation_action.setToolTip(
            "Show a chessboard, or any picture, as the design images it"
        )
        view_menu.setToolTipsVisible(True)
        view_menu.addSeparator()
        # The analysis modes (#345), as the buttons above the plots; the one in use ticked.
        self.mode_actions: dict[Mode, QAction] = {}
        mode_group = QActionGroup(self)
        for mode in Mode:
            action = add_action(
                view_menu,
                f"{mode.value} plots",
                lambda _checked=False, mode=mode: self.set_analysis_mode(mode),
                shortcut=MODE_SHORTCUTS[mode],
            )
            action.setCheckable(True)
            action.setChecked(mode == self.panes.mode)
            action.setToolTip(MODE_TIPS[mode])
            mode_group.addAction(action)
            self.mode_actions[mode] = action
        view_menu.addSeparator()
        self.view_3d_action = add_action(view_menu, "Show 3D View", self.show_3d_view)
        self.folded.add_menu_action(view_menu)
        self.focus_guides_action = view_menu.addAction("Focus guides")
        self.focus_guides_action.setCheckable(True)
        self.focus_guides_action.setChecked(guides_shown_setting())
        self.focus_guides_action.setToolTip("Faint rays from each element's true focus")
        self.focus_guides_action.toggled.connect(self.show_focus_guides)
        view_menu.addSeparator()
        teaching_menu = view_menu.addMenu("Teaching overlays")
        teaching_menu.setToolTipsVisible(True)
        self.teaching_actions = {}
        for group, name in GROUP_NAMES.items():
            action = teaching_menu.addAction(name)
            action.setCheckable(True)
            action.toggled.connect(
                lambda shown, group=group: self.show_teaching_group(group, shown)
            )
            self.teaching_actions[group] = action
        timings = self.side_view.timings
        self.timings_action = view_menu.addAction(timings.menu_text())
        self.timings_action.triggered.connect(self.toggle_timings)

        self.instruments.build_menu(menu_bar.addMenu("Instruments"))

        self._build_analyse_menu(menu_bar.addMenu("Analyse"))

        self._build_teaching_menu(menu_bar.addMenu("Teaching"))

        help_menu = self.help_menu = menu_bar.addMenu("Help")  # the update entries join it (app.py)
        add_action(
            help_menu,
            "RayCrafter Documentation",
            self.open_documentation,
            shortcut=QKeySequence.StandardKey.HelpContents,
        )
        help_menu.setToolTipsVisible(True)
        comparison = add_action(help_menu, "Comparison with Zemax (web)", self.open_evaluation)
        comparison.setToolTip("RayCrafter against Zemax on every test design, in your web browser")
        self.files.add_examples_menu(help_menu, "Examples")
        connect_claude = add_action(help_menu, "Connect to Claude...", self.open_connect_to_claude)
        connect_claude.setToolTip("Lines to paste to let Claude control RayCrafter")
        if sys.platform == "win32":  # .lnk files: desktop icon and Start menu entry
            help_menu.addAction(
                "Create desktop and Start menu shortcuts", lambda: create_shortcuts(self)
            )

    def toggle_timings(self) -> None:
        """Show or hide the side view's trace and draw times (View > Show timings)."""
        self.side_view.timings.toggle()
        self.timings_action.setText(self.side_view.timings.menu_text())

    def _build_teaching_menu(self, menu: QMenu) -> None:
        """Teaching: the lessons."""
        menu.setToolTipsVisible(True)
        tutorials = menu.addAction("Optics tutorials")
        tutorials.triggered.connect(self.lessons.open_lessons)
        tutorials.setToolTip("Lessons in your web browser that build designs step by step here")

    def _build_analyse_menu(self, menu: QMenu) -> None:
        """Analyse: the web report, the tolerance analysis and its saved reports (a submenu,
        filled each time the menu opens, greyed out while the design has none), and the
        iPython console."""
        menu.setToolTipsVisible(True)
        self.web_report_action = menu.addAction("Web report")
        self.web_report_action.triggered.connect(self.generate_report)
        self.web_report_action.setToolTip(
            "Open a report in your web browser; the page updates as the design changes"
        )
        self.tolerance_action = menu.addAction("Tolerance analysis...")
        self.tolerance_action.triggered.connect(self.tolerancing.open_dialog)
        self.tolerance_action.setToolTip(
            "How good a real build will be, with every lens a little off: opens a report"
        )
        self.saved_tolerance_menu = menu.addMenu("Saved tolerance reports")
        self.saved_tolerance_menu.menuAction().setToolTip(
            "The design's tolerance reports, saved beside its file, newest first"
        )
        menu.aboutToShow.connect(
            lambda: self.tolerancing.fill_saved_reports_menu(self.saved_tolerance_menu)
        )
        menu.addSeparator()
        self.ipython.add_menu_action(menu)

    def _connect_signals(self) -> None:
        """Wire the side view, the focus lock and keyboard shortcuts to their handlers."""
        self.lock_focus_button.toggled.connect(self.on_lock_focus_toggled)

        self.side_view.changed.connect(self.request_update)
        self.side_view.element_menu_requested.connect(self.show_element_menu)
        self.side_view.gap_menu_requested.connect(self.show_gap_menu)
        self.side_view.message_requested.connect(
            lambda message: self.statusBar().showMessage(message, STATUS_MESSAGE_MS)
        )

        # Releasing a dragged item brings back the readouts that are skipped during a drag.
        self.side_view.drag_finished.connect(self.request_update)

        # F and Delete/Backspace act on the lens under the pointer.
        QShortcut(
            QKeySequence("F"), self, activated=lambda: self.act_on_hovered_element(self.flip_lens)
        )
        for delete_key in ("Delete", "Backspace"):  # Backspace is "delete" on Mac keyboards
            QShortcut(
                QKeySequence(delete_key),
                self,
                activated=self.delete_under_pointer,
            )
        QShortcut(QKeySequence("Escape"), self, activated=self.tools.escape)
        # Option (Alt) with the arrow keys steps through the named designs. Without these, a
        # tab bar holding the keyboard focus took the keys to switch its plots.
        for key, step in ((PREVIOUS_DESIGN_KEY, -1), (NEXT_DESIGN_KEY, 1)):
            QShortcut(
                QKeySequence(key),
                self,
                activated=lambda step=step: self.design_bar.choose_neighbour(step),
            )

        self.side_view.detector_menu_requested.connect(self.show_detector_menu)

        # Only the plot in front of each pane is computed, so a tab coming to the front, or a
        # mode filling the panes anew, must bring its plot up to date.
        self.panes.front_changed.connect(self.update_pane)
        self.panes.mode_changed.connect(self.on_mode_changed)
        self.mode_buttons.chosen.connect(self.panes.set_mode)
        # The distortion's setting, in the Distortion tab, applies to the footprint too.
        for panel in (self.footprint_panel, self.distortion_panel):
            self.distortion_panel.settings_changed.connect(
                lambda panel=panel: self.update_panel_if_shown(panel)
            )
        self.quality_panel.settings_changed.connect(
            lambda: self.update_panel_if_shown(self.quality_panel)
        )
        self.footprint_diagram_panel.choice_changed.connect(
            lambda: self.update_panel_if_shown(self.footprint_diagram_panel)
        )
        self.alignment_card_panel.choice_changed.connect(
            lambda: self.update_panel_if_shown(self.alignment_card_panel)
        )
        for star_panel in (self.star_field_panel, self.star_test_panel, self.eyepiece_view_panel):
            star_panel.settings_changed.connect(
                lambda panel=star_panel: self.update_panel_if_shown(panel)
            )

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

    def start_element_placement(
        self,
        new_lenses: list[AnyElement],
        assembly_name: str | None = None,
        instrument: Instrument | None = None,
    ) -> None:
        """Make new elements (a lens, an aperture or a user part) follow the pointer until a
        click; with ``instrument`` (a part's recipe), they go on as that live instrument.

        A black box with no data for a beam gets no ghost: the reason is shown instead (#268).
        """
        try:
            check_black_box_wavelengths(
                new_lenses, [light.wavelength_nm for light in self.model.state.fields]
            )
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.side_view.start_placement(new_lenses, assembly_name, instrument)
        name = assembly_name or new_lenses[0].name
        self.statusBar().showMessage(
            f"Click on the axis to place {name}. Esc or right-click to cancel."
        )

    def act_on_hovered_element(self, action: Callable[[int], None]) -> None:
        """Keyboard shortcuts: run ``action(index)`` for the lens under the pointer, if any."""
        if self.side_view.hovered_index is not None:
            action(self.side_view.hovered_index)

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

    def delete_under_pointer(self) -> None:
        """Del: remove the detector or the element under the pointer, if either is; else
        empty the selected gap of its medium."""
        if self.side_view.detector.hovered:
            self.remove_detector()
        elif self.side_view.hovered_index is None and self.side_view.media.selected_gap is not None:
            self.tools.remove_selected_medium()
        else:
            self.act_on_hovered_element(self.delete_element)

    def remove_detector(self) -> None:
        """Take the detector off the image plane, if there is one."""
        if self.model.state.detector is None:
            return
        self.model.remove_detector()
        self.side_view.detector.set_hovered(False)
        self.request_update()

    def show_detector_menu(self, global_position: QPoint) -> None:
        """Pop up the actions for the detector at the pointer."""
        self.build_detector_menu().exec(global_position)

    def build_detector_menu(self) -> QMenu:
        """The detector's context menu."""
        menu = QMenu(self)
        menu.addAction("Remove detector\tDel").triggered.connect(self.remove_detector)
        return menu

    def move_element_to(self, element_index: int, front_z: float) -> None:
        """Put an element exactly somewhere (the menu's "Move to"), or say why it cannot go."""
        try:
            self.model.move_to(element_index, front_z)
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.side_view.rebuild_element_graphics()  # the order may have changed
        self.request_update()

    def set_stop(self, element_index: int | None) -> None:
        """Make an element the aperture stop, or have none."""
        try:
            self.model.set_stop(element_index)
        except ValueError as error:  # it would open an instrument's aperture, for example
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        if element_index is not None and not self.model.state.fields_fill_stop:
            self.statusBar().showMessage(
                'To aim the fields at the stop, tick "Fields fill the stop" in the field panel (R)',
                STATUS_MESSAGE_MS,
            )
        self.request_update()

    def set_back_aperture(self, element_index: int | None) -> None:
        """Mark an element as the back aperture, and show its tab; or mark none."""
        self.model.set_back_aperture(element_index)
        if element_index is not None:
            self.show_tab(self.back_aperture_panel)  # if the mode shows it
        self.request_update()

    def delete_element(self, element_index: int) -> None:
        """Remove one element (a lens, an aperture or a fold mirror), or say why not. A cage
        cube's element removes the whole cube: it is one part to the user."""
        try:
            self.model.delete_element(element_index)
        except ValueError as error:  # it would leave a black box beside water, for example
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.side_view.rebuild_element_graphics()
        self.request_update()

    def flip_lens(self, element_index: int) -> None:
        """Turn one lens around; an element in an assembly turns the whole assembly round."""
        flipped = self.model.state.elements[element_index]
        in_assembly = flipped.assembly_id is not None
        if isinstance(flipped, PlacedLens) and flipped.is_objective:
            self.statusBar().showMessage(
                f"{flipped.name} has one way round, so it is not turned", STATUS_MESSAGE_MS
            )
            return
        try:
            if in_assembly:
                self.model.flip_assembly(element_index)
            else:
                self.model.flip_lens(element_index)  # does nothing to an aperture
        except ValueError as error:  # it would overlap a neighbour, for example
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        if in_assembly:
            self.side_view.rebuild_element_graphics()  # the elements inside it changed order
        element = self.model.state.elements[element_index]
        facing = None
        if not in_assembly and isinstance(element, PlacedLens):
            facing = black_box_side_text(element)
        if facing is not None:  # a black box: say which way round it now is (#299)
            self.statusBar().showMessage(f"{element.name}: {facing}", STATUS_MESSAGE_MS)
        self.request_update()

    def make_plossl(self, element_index: int) -> None:
        """Turn a lens into a Plossl pair and refocus, or say why that is not possible."""
        try:
            self.model.make_plossl(element_index)
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.side_view.rebuild_element_graphics()
        if not self.model.state.image_gap_locked:
            with contextlib.suppress(ValueError):
                self.model.autofocus(
                    move_source=False
                )  # the pair has a new focal length: the focus is stale
        self.request_update()

    def make_assembly(self, element_index: int) -> None:
        """Make the lenses joined to this one by locked gaps into one assembly."""
        block = self.model.block_indices(element_index)
        try:
            self.model.make_assembly(block[0], block[-1])
        except ValueError as error:  # it would take in an instrument, for example
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.request_update()

    def split_assembly(self, element_index: int) -> None:
        """Dissolve a lens's assembly (e.g. a Plossl pair), unlocking the gaps inside it."""
        try:
            self.model.split_assembly(element_index)
        except ValueError as error:  # an instrument's (#377)
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.request_update()

    def save_as_user_part(self, element_index: int) -> None:
        """Ask for a name, then save the lens, or its assembly, as a user part.

        For a lens saved on its own the vendor and part number are asked for too (not for a
        window or a black box, which keep theirs). If a part of that name exists, ask before
        replacing it.
        """
        element = self.model.state.elements[element_index]
        vendor = part_number = None
        lone_lens = element if isinstance(element, PlacedLens) else None
        if (
            lone_lens
            and lone_lens.assembly_id is None
            and lone_lens.window is None
            and not lone_lens.is_black_box
        ):
            answers = UserPartDialog.ask(self, lone_lens)
            if answers is None:
                return
            name, vendor, part_number = answers
        else:
            suggested = self.model.assembly_name(element_index) or element.name
            name, accepted = QInputDialog.getText(
                self, "Save as user part", "Name of the new user part:", text=suggested
            )
            if not accepted:
                return
        name = name.strip()
        if not name:
            return
        overwrite = False
        if any(part.name == name for part in self.model.user_parts()):
            answer = QMessageBox.question(
                self,
                "Replace user part?",
                f"There is already a user part called {name!r}. Replace it?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        try:
            file_path = self.model.save_user_part(
                element_index, name, overwrite, vendor, part_number
            )
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Could not save the part: {error}", STATUS_MESSAGE_MS)
            return
        self.statusBar().showMessage(f"Saved user part {name!r} to {file_path}", 8000)

    def show_element_menu(self, element_index: int, global_position: QPoint) -> None:
        """Pop up the actions for one lens at the pointer."""
        self.build_element_menu(element_index).exec(global_position)

    def build_element_menu(self, element_index: int) -> QMenu:
        """The context menu for one element (see ``element_menu.build_element_menu``)."""
        return build_element_menu(self, element_index)

    def show_gap_menu(self, element_index: int, global_position: QPoint) -> None:
        """Pop up the actions for the gap behind one element at the pointer."""
        self.build_gap_menu(element_index).exec(global_position)

    def build_gap_menu(self, element_index: int) -> QMenu:
        """The context menu for the gap behind one element: Lock or Unlock gap, its medium, and
        optimise it.

        ``element_index`` is SOURCE_GAP_INDEX for the gap from the source plane to the first lens.

        The gaps inside an assembly cannot be unlocked, and the gap to the image plane
        cannot be locked while "Lock focus" is on, as both would set the image plane.
        """
        if element_index == SOURCE_GAP_INDEX:
            gap = self.model.source_gap()
            if gap is None:
                return QMenu(self)  # no lenses: no gap from the source plane
        else:
            gap = self.model.air_gaps()[element_index]
        menu = QMenu(self)
        if gap.locked:
            action = menu.addAction("Unlock gap")
            action.setEnabled(not gap.in_assembly)
        else:
            action = menu.addAction("Lock gap")
            action.setEnabled(not (gap.to_image and self.lock_focus_button.isChecked()))
        action.triggered.connect(lambda: self.set_gap_locked(element_index, not gap.locked))
        self.tools.add_medium_menu(menu, element_index)
        state = self.model.state
        if element_index == SOURCE_GAP_INDEX and state.light_guide is not None:
            self.add_guide_rays_menu(menu)
        if element_index == SOURCE_GAP_INDEX and (
            state.scan_mirror.enabled or state.has_finite_object
        ):
            # A scanner or an object plane is a thing to put on F; a bare source plane is not
            # offered unless autofocus refuses for it (``SourceFocusOffer``).
            put_text = put_source_on_focus_text(state)
            if put_text is not None:
                menu.addSeparator()
                action = menu.addAction(put_text)
                action.triggered.connect(self.put_source_on_focus)
        if not gap.to_image:  # autofocus is what optimises the gap to the image plane
            menu.addSeparator()
            self.gap_optimiser.add_menu_entries(menu, element_index)
        return menu

    def add_guide_rays_menu(self, menu: QMenu) -> None:
        """Add the light guide's "Rays" submenu: cones from points of the core, or beams across
        it, the current one checked (the Field panel's Rays box)."""
        guide = self.model.state.light_guide
        assert guide is not None
        submenu = menu.addMenu("Fibre rays")
        assert submenu is not None
        for _short, rays in GUIDE_RAYS:
            action = submenu.addAction(GUIDE_RAYS_LONG_NAMES[rays])
            action.setCheckable(True)
            action.setChecked(rays == guide.rays)
            action.triggered.connect(lambda _checked=False, rays=rays: self.set_guide_rays(rays))

    def set_guide_rays(self, rays: str) -> None:
        """Make the light guide draw ``rays`` (the Rays box's choice, here from a menu)."""
        self.field_editor.guide_rays_box.setCurrentIndex(
            self.field_editor.guide_rays_box.findData(rays)
        )

    def put_source_on_focus(self) -> None:
        """Put the source plane on the first lens's front focal point, or say why not."""
        try:
            self.model.put_source_on_focus()
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.request_update()

    def set_gap_locked(self, element_index: int, locked: bool) -> None:
        """Lock or unlock the gap behind an element, or say why that is not allowed."""
        try:
            if element_index == SOURCE_GAP_INDEX:
                self.model.set_source_gap_locked(locked)
            else:
                self.model.set_gap_locked(element_index, locked)
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.request_update()

    def run_autofocus(self) -> None:
        """Move the image plane to focus (``OpticalModel.autofocus``), or say why not."""
        try:
            focus_z = self.model.autofocus()
        except ValueError as error:
            self.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            if isinstance(error, SourceOffFocusError):
                self.source_focus_offer.offer(str(error))
            return
        self.source_focus_offer.hide()
        message = self.gap_optimiser.describe_image_plane(focus_z)
        if message:
            self.statusBar().showMessage(message, STATUS_MESSAGE_MS)
        self.request_update()

    def choose_focus_criterion(self, criterion: str) -> None:
        """Set what the Focus button and "Lock focus" take as best, and focus by it."""
        self.model.focus_criterion = criterion
        if not self.lock_focus_button.isChecked():  # it focuses as it redraws
            self.run_autofocus()
        self.request_update()

    def name_element(self, element_index: int, name: str) -> None:
        """Give an element the user's name (blank: its usual name), as one undo step."""
        self.model.set_label(element_index, name)
        self.request_update()

    def open_bench_viewer(self) -> None:
        """Show the bench viewer (made on first use) and bring it to the front."""
        if self.bench_viewer is None:
            self.bench_viewer = BenchViewer(self.model, parent=self)
            self.bench_viewer.highlight_requested.connect(self.side_view.set_highlight)
            self.bench_viewer.delete_element_requested.connect(self.delete_element)
            self.bench_viewer.delete_fields_requested.connect(self.delete_fields)
            self.bench_viewer.name_requested.connect(self.name_element)
        self.bench_viewer.show()
        self.refresh_bench_viewer()  # once shown: a hidden viewer is not kept up to date
        self.bench_viewer.raise_()
        self.bench_viewer.activateWindow()

    def refresh_bench_viewer(self) -> None:
        """Bring the bench viewer up to date, if it is open."""
        if self.bench_viewer is not None and self.bench_viewer.isVisible():
            self.bench_viewer.refresh(
                self.side_view.highlighted_element_index, self.side_view.highlighted_field_index
            )

    def delete_fields(self, field_indices: list[int]) -> None:
        """Remove fields (the bench viewer's Delete); at least one always remains."""
        self.model.remove_fields(field_indices)
        self.field_editor.refresh()
        self.request_update()

    def show_3d_view(self) -> None:
        """View > Show 3D View: open the 3D window (made on first use) and bring it forward."""
        if self.view_3d is None:
            # Imported on first use: loading OpenGL would slow every start-up.
            from raycrafter.gui.view_3d import View3DWindow

            self.view_3d = View3DWindow(parent=self)
        self.view_3d.show()
        self.view_3d.raise_()
        self.view_3d.activateWindow()
        self.refresh_3d_view()  # once shown: a hidden view is not kept up to date

    def refresh_3d_view(self) -> None:
        """Bring the 3D view up to date, if it is open. Not for the fast path (it traces)."""
        if self.view_3d is not None and self.view_3d.isVisible():
            self.view_3d.show_scene(self.model.build_scene())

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
        if self.update_timer.isActive():  # a change not yet drawn must be recorded first
            self.update_timer.stop()
            self.recompute_and_redraw()
        if step():
            self.aberrations.follow_replaced_elements()
            self.show_replaced_design()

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
        """On the first show, hide macOS's window title, which would cover the context bar,
        and lift the window to the top of the screen: ``fit_to_screen`` left room for a title
        bar, but on macOS the content now fills the title bar's place."""
        super().showEvent(event)
        if not self.title_text_hidden:
            hide_title_text(self)
            self.title_text_hidden = True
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
            if self.image_window is not None:
                self.image_window.stop()
            self.design_bar.stop()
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

    def on_lock_focus_toggled(self, locked: bool) -> None:
        """Lock focus on: the image plane follows best focus and cannot be dragged."""
        self.lock_focus_released = False  # the button now says what is wanted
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
            self.side_view.set_image_line_locked(False)
        self.lock_focus_button.setEnabled(not image_gap_locked)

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
        focus_is_in_view = (
            state.last_back_z() + MIN_IMAGE_GAP_MM <= focus_z <= self.side_view.image_max_z()
        )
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
        try:
            self.apply_image_gap_lock()
            if self.lock_focus_button.isChecked():
                with exact_light_cuts():  # it moves the image plane: measured exactly
                    self.refocus_if_focus_in_view()
        finally:
            # After any refocus, which is part of the same step; recorded even if the refocus
            # failed, so that Edit > Undo goes back one step, not two (#277).
            if not self.is_dragging():
                self.record_undo_step()
        by_height = self.aberrations.colour_by_height()  # "Colour by height" (#360)
        # While dragged, the spots of cut beams are measured the quicker way, to about 1 %; the
        # redraw on release measures them exactly (#412).
        exact = not self.is_dragging()
        self.side_view.section_switch.refresh(state)  # back to y-z where x-z is not drawn
        fast_trace = self.model.trace_fast(
            self.detector_ray_count(),
            self.aberrations.drawn_ray_count(),
            exact_lit_pupil=exact,
            fan_along=self.side_view.section,  # the side view's rays, in its section (#449)
        )
        # The spot and through-focus are those of the evaluation plane (#245), the side view's
        # rays the whole design's: the same trace while the plane is the image plane.
        evaluated_trace = (
            fast_trace
            if self.model.evaluation_z() is None
            else self.model.trace_at_evaluation_plane(exact_lit_pupil=exact)
        )
        through_focus = self.model.compute_through_focus(evaluated_trace)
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
            self.field_editor.field_sketch.set_side_view_half_height(self.side_view.y_range[1])
        self.side_view.set_rays_settled(False)  # until the slow plots are updated
        self.side_view.colour_by_height = by_height
        self.side_view.update_view(fast_trace.paths, fast_trace.aperture_open_diameters_mm)
        self.folded.update(fast_trace, fit=not self.is_dragging())
        if self.is_dragging():
            self.clear_focus_guides()  # out of date until the slow path draws them again
        if self.context_bar.field_settings is not None:
            self.context_bar.field_settings.refresh(
                fast_trace.stop_values[state.selected_field_index]
                if fast_trace.stop_values
                else None
            )
        self.context_bar.image_radius.show_shape(image_shape(state))
        self.context_bar.image_radius.show_aperture(state.image_semi_aperture_mm)
        self.update_teaching_overlays()  # on every change while shown, so they follow a drag
        self.field_editor.show_stop(
            fast_trace.stop_values[state.selected_field_index] if fast_trace.stop_values else None
        )
        self.field_editor.field_list.show_stop_values(fast_trace.stop_values)
        self.tools.show_selected_aperture(fast_trace.aperture_open_diameters_mm)
        self.tools.show_selected_mirror()
        self.refresh_bench_viewer()
        if state.light_guide is None:
            self.spot_panel.show_result(
                evaluated_trace,
                field_colours(state),
                airy_note(state),
                by_height,
                airy_ring(state, evaluated_trace.spot),
            )
        else:  # the image of its core: of its centre and rim now, of all of it once settled
            self.spot_panel.show_core_image(
                core_image_from_spots(
                    evaluated_trace.spots, len(POINT_HEIGHTS), guide_point_shares(state.fields)
                ),
                wavelength_colours(state),
                QUICK_CORE_IMAGE_NOTE,
            )
        self.through_focus_panel.show_result(through_focus)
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
                self.plot_updates[panel]()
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
            for panel in (self.ray_fan_panel, self.focal_rays_panel.plot_widget):
                panel.graphicsEffect().setEnabled(False)  # up to date: drawn above
        else:
            self.slow_timer.start(SLOW_PLOT_DELAY_MS)
            # Not with a light guide: its spot and RMS readout are the slow path's whole-core
            # ones, which the exact spots would only replace by the guide points' (#435).
            if self.model.state.light_guide is None:
                self.exact_spots.settled(evaluated_trace)

    def show_exact_spots(self, evaluated: OpticalState, exact: FastTrace) -> None:
        """Redraw the spot, through-focus and readouts with every cut spot measured exactly
        (``exact_spots``, on the design as it still is); the side view's rays stay."""
        if self.drawn_traces is None:
            return
        fast_trace, evaluated_trace = self.drawn_traces
        exact_evaluated = dataclasses.replace(evaluated_trace, spots=exact.spots)
        exact_fast = exact_evaluated if evaluated_trace is fast_trace else fast_trace
        self.drawn_traces = (exact_fast, exact_evaluated)
        self.settled_trace = (evaluated, exact_evaluated)
        state = self.model.state
        self.spot_panel.show_result(
            exact_evaluated,
            field_colours(state),
            airy_note(state),
            self.aberrations.colour_by_height(),
            airy_ring(state, exact_evaluated.spot),
        )
        self.through_focus_panel.show_result(self.model.compute_through_focus(exact_evaluated))
        self.status_label.show_trace(
            self.model,
            exact_fast,
            False,
            None if exact_evaluated is exact_fast else exact_evaluated,
        )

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
        plane in the Focus rays plot."""
        return (
            self.side_view.is_dragging()
            or self.field_editor.is_dragging()
            or self.context_bar.is_dragging()
            or self.aberrations.panel.is_dragging()
            or self.focal_rays_panel.is_dragging()
        )

    def on_focal_image_dragged(self, wanted_z: float) -> None:
        """The image plane was dragged in the Focus rays plot: move it there, keeping it
        behind the last lens and inside the side view, as a drag there would."""
        state = self.model.state
        wanted_z = min(wanted_z, self.side_view.image_max_z())
        if state.elements:
            wanted_z = max(wanted_z, state.last_back_z() + MIN_IMAGE_GAP_MM)
        state.image_z = wanted_z
        self.request_update()

    def set_slow_plots_faded(self, faded: bool) -> None:
        """Fade the slower plots (out of date), or show them normally."""
        for fade in self.slow_plot_fades:
            fade.setEnabled(faded)
        self.scattered_light.set_faded(faded)

    def update_slow_plots(self) -> None:
        """Recompute the slower plots (run once changes have settled) and un-fade them.

        Guarded like ``recompute_and_redraw`` (#277), and quick for lightly cut spots as it is.
        """
        with quick_light_cuts():
            run_guarded(self, self._update_slow_plots)

    def _update_slow_plots(self) -> None:
        if self.is_dragging():
            return  # they are recomputed when the drag ends
        self.side_view.set_rays_settled(True)
        self.update_focus_guides()
        if not self.update_timer.isActive():  # else a redraw is due, and this runs again after
            self.status_label.show_settled(self.model)
            self.focus_notice.refresh(self.status_label.output_is_collimated)
            self.source_focus_offer.refresh()
        self.reports.design_settled()
        if self.image_window is not None:
            self.image_window.design_changed()
        self.refresh_3d_view()
        self.design_bar.refresh()  # whether the bench is now an edited design
        self.side_view.set_glass_hatching(self.glass_readout.refresh())
        self.collection_readout.refresh()
        self.phantom_readout.refresh()
        self.phantom_results.refresh()  # the phantom's light, in a thread
        self.field_editor.follow_phantom()
        self.scattered_light.refresh()
        if self.aberrations.is_open():
            self.aberrations.refresh()  # the beams and the field's wavelength may have changed
        self.instruments.refresh_results()  # whether its elements clip the beams
        self.update_tab_availability()  # before the tabs: it may change which is in front
        self.update_shown_plots()

    def update_shown_plots(self) -> None:
        """Recompute the slower plots in view (the others wait until selected) and un-fade
        them. How long they took is kept in ``shown_plots_ms``."""
        start = time.perf_counter()
        for pane in self.panes.panes:
            self.update_pane(pane)
        self.set_slow_plots_faded(False)
        self.shown_plots_ms = (time.perf_counter() - start) * 1000

    def show_present_tabs(self) -> None:
        """Show the star pictures' tabs only with a telescope on the bench, the Detector tab
        only with a detector or a tissue phantom (whose photons it draws), and the Card tab
        only without a tissue phantom. Cheap: it only looks at what is there, on every redraw.
        Quiet: the slow path updates the plots in front (``update_shown_plots``)."""
        state = self.model.state
        hidden = set() if has_telescope(state) else set(TELESCOPE_TABS)
        if state.detector is None and state.tissue_phantom is None:
            hidden.add("detector")
        if state.tissue_phantom is not None:
            # The card would show the emitters' rays, not the phantom's light (Rob 261221).
            hidden.add("alignment_card")
        self.panes.set_hidden(frozenset(hidden))

    def update_tab_availability(self) -> None:
        """Leave out the tabs of what is not on the bench, and grey out the plots that mean
        nothing for this design (``core.availability``)."""
        self.show_present_tabs()
        # The last exact redraw's spot, if it was of the design as it is now (an edit or a
        # newly opened design not yet redrawn traces it afresh).
        evaluated = self.model.evaluated_state()
        selected_spot = None
        if self.settled_trace is not None and self.settled_trace[0] == evaluated:
            selected_spot = self.settled_trace[1].spots[evaluated.selected_field_index]
        reasons = self.unavailable = self.model.unavailable_analyses(selected_spot)
        why = reasons.get  # a light guide greys out more than the usual few (#330)

        def both(first: str, second: str) -> str:
            """A tab of two analyses is greyed out only if neither applies."""
            return why(first, "") if why(first, "") and why(second, "") else ""

        # An afocal design imaging a tissue phantom has no image (#348): its spot, fans and
        # footprints would judge the ballistic rays, so they are greyed as the report leaves
        # them out (``availability.NOT_FOR_AFOCAL_PHANTOM``).
        greyed = {
            self.spot_panel: why("spot_diagram", ""),
            self.footprint_panel: why("footprint", ""),
            self.footprint_diagram_panel: why("footprint_diagram", ""),
            self.through_focus_panel: why("through_focus", ""),
            self.focal_rays_panel: why("focal_rays", ""),
            self.psf_panel: why("psf", ""),
            self.opd_fan_panel: why("opd_fan", ""),
            self.wavefront_map_panel: why("wavefront_map", ""),
            self.mtf_panel: why("mtf", ""),
            self.ray_fan_panel: why("ray_fan", ""),
            self.quality_panel: both("rms_vs_field", "wavefront_vs_field"),
            self.vignetting_panel: why("vignetting", ""),
            self.curvature_panel: why("field_curvature", ""),
            self.distortion_panel: why("distortion", ""),
            self.star_field_panel: why("star_field", ""),
            self.star_test_panel: why("star_test", ""),
            self.eyepiece_view_panel: why("eyepiece_view", ""),
        }
        # Said on the tabs of the pictures of the image if folds mirror it (hover over a tab).
        note = image_orientation_text(self.model.state)
        oriented = (
            self.spot_panel,
            self.detector_panel,
            self.psf_panel,
            self.footprint_panel,
            self.footprint_diagram_panel,
            self.alignment_card_panel,
            self.back_aperture_panel,
            self.star_field_panel,
            self.star_test_panel,
        )
        self.panes.set_availability(greyed, {panel: note for panel in oriented})
        mode_reasons = {mode: self.panes.mode_reason(mode) for mode in Mode}
        self.mode_buttons.show_reasons(mode_reasons)
        for mode, action in self.mode_actions.items():
            action.setEnabled(not mode_reasons[mode])

    def analysis_tab_widgets(self) -> list[QTabWidget]:
        """The three panes of plots below the side view: left, middle, right."""
        return list(self.panes.panes)

    def tabs_holding(self, panel: QWidget) -> QTabWidget | None:
        """The pane that has ``panel`` as a tab in the current mode; None if none has."""
        return self.panes.tabs_holding(panel)

    def show_tab(self, panel: QWidget) -> None:
        """Bring the tab of a plot panel to the front, if the mode shows it."""
        self.show_present_tabs()  # what was just added has its tab only from now
        self.panes.show_tab(panel)

    def is_in_front(self, panel: QWidget) -> bool:
        """True if ``panel`` is the tab in front of its pane, and the pane is not covered by a
        tool's panel (bottom right)."""
        pane = self.tabs_holding(panel)
        if pane is None or pane.currentWidget() is not panel:
            return False
        return pane is not self.right_tabs or self.bottom_right.currentWidget() is pane

    def set_analysis_mode(self, mode: Mode) -> None:
        """Switch the analysis mode (the buttons, View menu and Cmd/Ctrl+1 to 4)."""
        self.panes.set_mode(mode)

    def on_mode_changed(self, mode: Mode) -> None:
        """Show the mode in use on its buttons and in the View menu."""
        self.mode_buttons.show_mode(mode)
        self.mode_actions[mode].setChecked(True)

    def set_teaching_groups(self, groups: set[str]) -> None:
        """Show exactly these groups of teaching overlays, as if ticked in the View menu."""
        for group, action in self.teaching_actions.items():
            action.setChecked(group in groups)

    def show_teaching_group(self, group: str, shown: bool) -> None:
        """Switch one group of the teaching overlays on or off (View > Teaching overlays)."""
        overlays = self.side_view.teaching
        if shown:
            overlays.groups_shown.add(group)
        else:
            overlays.groups_shown.discard(group)
        self.side_view.restyle_ray_curves()  # faded while any is shown
        self.update_teaching_overlays()

    def show_focus_guides(self, shown: bool) -> None:
        """Switch the focus guides on or off (View > Focus guides), remembered for next time."""
        remember_guides_shown(shown)
        self.update_focus_guides()

    def update_focus_guides(self) -> None:
        """Draw the focus guides (#495) on the side view, and on the folded view while it is
        shown; none while they are switched off. On the slow path only: the fast path clears
        them while something is dragged (``recompute_and_redraw``)."""
        if not self.focus_guides_action.isChecked():
            self.clear_focus_guides()
            return
        self.side_view.focus_guides.show(
            straight_polylines(focus_guides(self.side_view.drawn_state))
        )
        if self.folded.is_shown():
            state = self.model.state
            self.folded.view.focus_guides.show(folded_polylines(state, focus_guides(state)))
        else:
            self.folded.view.focus_guides.clear()

    def clear_focus_guides(self) -> None:
        """Remove the focus guides from the side view and the folded view."""
        self.side_view.focus_guides.clear()
        self.folded.view.focus_guides.clear()

    def update_teaching_overlays(self) -> None:
        """Recompute and redraw the teaching overlays; nothing at all while none is shown."""
        overlays = self.side_view.teaching
        # They are of the y-z section: not drawn on the bench seen from above (#449)
        if overlays.active and self.side_view.section == Y_SECTION:
            overlays.show(self.model.state, self.model.compute_annotations())
        else:
            overlays.clear()

    def update_ray_fan(self) -> None:
        """Draw the ray fan of the selected field, with the dots of "Colour by height"
        while it is on (#360)."""
        self.ray_fan_panel.show_result(
            self.model.compute_ray_fan(),
            self.field_position(),
            self.aberrations.colour_by_height(),
        )

    def update_core_image(self) -> None:
        """With a light guide, draw the image of its whole core in the spot diagram, if that is
        in front (#330; the fast path draws that of its centre and rim). The detector's tab
        does the same for its light (``update_detector_tab``)."""
        state = self.model.state
        if state.light_guide is None or not self.is_in_front(self.spot_panel):
            return
        self.spot_panel.show_core_image(
            self.model.compute_core_image(), wavelength_colours(state), ""
        )

    def select_field(self, field_index: int) -> None:
        """Make a field the selected one, as the field panel does."""
        self.model.select_field(field_index)
        self.field_editor.refresh()
        self.request_update()

    def field_position(self) -> str:
        """Where the selected field is, for the plots' titles (e.g. "+2.5 deg")."""
        return field_position_text(self.model.state.selected_field)

    def update_pane(self, pane: QTabWidget) -> None:
        """Bring the plot in front of a pane up to date (the others wait until shown).

        Nothing is computed while a tool's panel covers the right pane (see
        ``show_in_bottom_right``).
        """
        panel = pane.currentWidget()
        if panel is not None and self.is_in_front(panel):
            update = self.plot_updates.get(panel)
            if update is not None:
                with quick_light_cuts():  # as the redraws (``recompute_and_redraw``)
                    update()
        if isinstance(pane, AnalysisPane):
            pane.heading.refresh()

    def refresh_star_picture(
        self, panel: StarFieldPanel | StarTestPanel | EyepieceViewPanel
    ) -> None:
        """Work out a star picture (#379, #417) for the design, unless something is being dragged:
        the plots that follow the evaluation plane live while it is dragged leave these until
        it is released (each request copies the design)."""
        if not self.is_dragging():
            panel.refresh(self.model)

    def update_panel_if_shown(self, panel: QWidget) -> None:
        """Bring one plot up to date if it is in front (its settings changed)."""
        if self.is_in_front(panel):
            with quick_light_cuts():  # as at every settle (light_cut_policy)
                self.plot_updates[panel]()

    def _toggle_source_editor(self, opened: bool) -> None:
        self.tools.choose_tool(Tool.ADD_FIELD if opened else Tool.MOVE)

    def show_in_bottom_right(self, widget: QWidget) -> None:
        """Show the right pane's plots, or a tool's panel, bottom right."""
        self.catalogue_drawer.set_open(widget is self.lens_browser)
        self.optomech_drawer.set_open(widget is self.optomech_browser)
        self.scanner_drawer.set_open(widget is self.scanner_browser)
        self.custom_drawer.set_open(widget is self.custom_parts_panel)
        self.source_button.button.setChecked(widget is self.field_editor)
        # drawers over the plots
        if widget in (
            self.lens_browser,
            self.optomech_browser,
            self.scanner_browser,
            self.custom_parts_panel,
        ):
            widget = self.right_tabs
        if widget is self.field_editor:
            widget = self.editor_scroll
        if self.bottom_right.currentWidget() is widget:
            return
        self.bottom_right.setCurrentWidget(widget)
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

    def update_field_curvature(self) -> None:
        """Compute and draw the field curvature, marking the selected field's angle."""
        state = self.model.state
        self.curvature_panel.field_curvature.show_result(
            self.model.compute_field_curvature(),
            chief_ray_angle_deg(state, state.selected_field),
        )

    def update_distortion(self) -> None:
        """Compute and draw the distortion (both rules are drawn, so the f-tan one is
        computed: the rule only sets the grid's scale)."""
        panel = self.distortion_panel
        panel.distortion.show_result(
            self.model.compute_distortion(panel.reference, "f-tan"),
            distortion_current_value(self.model.state),
        )
