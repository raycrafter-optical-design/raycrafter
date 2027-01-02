"""How the main window is put together: its widgets, menus and signal connections, for
``MainWindow`` (``raycrafter.gui.main_window``) to inherit.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
    QKeySequence,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QStackedWidget,
    QStatusBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from raycrafter.gui.agent_activity import AgentActivity
from raycrafter.gui.alignment_card_panel import AlignmentCardPanel
from raycrafter.gui.analysis_modes import (
    MODE_SHORTCUTS,
    MODE_TIPS,
    AnalysisPanes,
    Mode,
    ModeButtons,
)
from raycrafter.gui.analysis_panels import (
    DistortionTab,
    FieldCurvatureTab,
    MtfPanel,
    RayFanPanel,
    SpotPanel,
    ThroughFocusPanel,
)
from raycrafter.gui.collection_readout import CollectionReadout
from raycrafter.gui.context_bar import ContextBar
from raycrafter.gui.cube_ways_marks import CUBE_WAYS_TEXT, ways_shown_setting
from raycrafter.gui.custom_parts_panel import LENS, MIRROR, TUNABLE, CustomPartsPanel
from raycrafter.gui.design_bar import DesignBar
from raycrafter.gui.detector_panel import DetectorPanel
from raycrafter.gui.docked_views import DockedViews
from raycrafter.gui.element_clipboard import ElementClipboard
from raycrafter.gui.evaluation_plane_view import (
    EvaluationPlaneBar,
    move_to_nearest_focus,
    set_separate,
    set_z,
)
from raycrafter.gui.eyepiece_view_panel import EyepieceViewPanel
from raycrafter.gui.field_editor import FieldEditor
from raycrafter.gui.field_settings import FieldSettings
from raycrafter.gui.focal_rays_panel import FocalRaysPanel
from raycrafter.gui.focus_guide_lines import guides_shown_setting
from raycrafter.gui.focus_notice import FocusNotice, SourceFocusOffer
from raycrafter.gui.folded_view import FoldedViewSwitch
from raycrafter.gui.footprint_diagram_panel import FootprintDiagramPanel
from raycrafter.gui.gaps_window import OPTIMISE_ENTRY as GAPS_ENTRY
from raycrafter.gui.glass_readout import GlassReadout
from raycrafter.gui.illumination import SourceButton
from raycrafter.gui.image_surface_view import set_aperture as set_image_aperture
from raycrafter.gui.image_surface_view import set_conic as set_image_conic
from raycrafter.gui.image_surface_view import set_radius as set_image_radius
from raycrafter.gui.instrument_panel import DRAWER_SHARE as INSTRUMENT_DRAWER_SHARE
from raycrafter.gui.instrument_panel import InstrumentPanel
from raycrafter.gui.ipython_mode import IPythonMode
from raycrafter.gui.lens_browser import CatalogueDrawer, LensBrowser
from raycrafter.gui.mirror_form import MirrorForm
from raycrafter.gui.objective_panel import DRAWER_SHARE as OBJECTIVE_DRAWER_SHARE
from raycrafter.gui.objective_panel import ObjectivePanel
from raycrafter.gui.optomech_browser import DRAWER_SHARE as OPTOMECH_DRAWER_SHARE
from raycrafter.gui.optomech_browser import OptomechBrowser
from raycrafter.gui.palette_frame import PaletteFrame
from raycrafter.gui.parts_list_window import MENU_ENTRY as PARTS_ENTRY
from raycrafter.gui.phantom_results import PhantomResults
from raycrafter.gui.polarisation_parts_browser import DRAWER_SHARE as POLARISATION_DRAWER_SHARE
from raycrafter.gui.polarisation_parts_browser import PolarisationPartsBrowser
from raycrafter.gui.scan_map_panel import ScanMapPanel
from raycrafter.gui.scanner_browser import DRAWER_SHARE as SCANNER_DRAWER_SHARE
from raycrafter.gui.scanner_browser import ScannerBrowser
from raycrafter.gui.scattered_light import ScatteredLight
from raycrafter.gui.search_actions import BETTER_LENS_MENU
from raycrafter.gui.search_actions import MENU_ENTRY as SEARCH_ENTRY
from raycrafter.gui.side_readouts import COLUMN_GAP_PX, Workspace
from raycrafter.gui.side_view import SideView
from raycrafter.gui.singlet_form import SingletForm
from raycrafter.gui.star_panels import StarFieldPanel, StarTestPanel
from raycrafter.gui.status_readouts import StatusReadouts
from raycrafter.gui.style import section_label
from raycrafter.gui.sweep_panels import BackAperturePanel, FootprintPanel, VignettingPanel
from raycrafter.gui.teaching_overlays import GROUP_NAMES
from raycrafter.gui.tool_icons import focus_lock_icon
from raycrafter.gui.tool_palette import PALETTE_WIDTH_PX, Tool, ToolPalette
from raycrafter.gui.tunable_lens_form import TunableLensForm
from raycrafter.gui.two_photon_panel import TwoPhotonPanel
from raycrafter.gui.view_buttons import ViewButtons
from raycrafter.gui.wavefront_panels import (
    OpdFanPanel,
    PsfPanel,
    QualityVsFieldPanel,
    WavefrontMapPanel,
    ZernikePanel,
)
from raycrafter.gui.windows_shortcuts import create_shortcuts

# macOS adds AutoFill, Start Dictation and Emoji & Symbols to any menu called "Edit", none of
# which is any use here, and Qt has no setting to stop it. A zero-width space after the name
# looks the same but is not recognised. AutoFill is also recognised by Copy and Paste
# (see ``element_clipboard``).
EDIT_MENU_TITLE = "Edit\u200b" if sys.platform == "darwin" else "Edit"
STALE_PLOT_OPACITY = 0.4  # the slower plots are this faded while a drag makes them out of date
STATUS_MESSAGE_MS = 5000
PREVIOUS_DESIGN_KEY, NEXT_DESIGN_KEY = "Alt+Left", "Alt+Right"  # Option on a Mac
STATUS_LOCK_GAP_PX = 5  # room between the focus lock and readouts


# The attributes and methods this mixin uses are MainWindow's: to the type checker its base is
# ``Any``, so that it takes them on trust.
_MainWindowPart: Any = object


class WindowLayout(_MainWindowPart):
    """Builds the main window's widgets and menus and connects their signals; run once, by
    ``MainWindow.__init__``."""

    def _build_widgets(self) -> None:
        """Create the side view, the analysis plots and the control panel, and lay them out."""
        self.side_view = SideView(self.model)
        self.side_view.section_switch.changed.connect(self.recompute_and_redraw)
        self.folded = FoldedViewSwitch(self)  # View > Folded side view, in the side view's place
        self.view_buttons = ViewButtons(self)  # y/z and Fold, over the side view (#498)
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
        self.scan_map_panel = ScanMapPanel()  # "Quality 2D" (#645), on a thread of its own
        self.vignetting_panel = VignettingPanel()
        self.psf_panel = PsfPanel()
        self.two_photon_panel = TwoPhotonPanel()  # #595: its sums on a thread of their own
        self.opd_fan_panel = OpdFanPanel()
        self.wavefront_map_panel = WavefrontMapPanel()
        self.zernike_panel = ZernikePanel()
        self.back_aperture_panel = BackAperturePanel()
        # The star pictures (#379), worked out on a thread of their own.
        self.star_field_panel = StarFieldPanel()
        self.star_test_panel = StarTestPanel()
        self.eyepiece_view_panel = EyepieceViewPanel()  # #417
        self.eyepiece_view_panel.is_paused = self.is_dragging  # its animation waits for a drag
        for titled_panel in (  # they name a scan position by its angles (#645)
            self.spot_panel,
            self.detector_panel,
            self.psf_panel,
            self.psf_panel.light_sheet_plot,
            self.opd_fan_panel,
            self.wavefront_map_panel,
            self.zernike_panel,
            self.back_aperture_panel,
        ):
            titled_panel.field_title = self.field_title
        for job in (
            self.detector_panel.phantom_job,
            self.footprint_diagram_panel.phantom_job,
            self.star_field_panel.job,
            self.scan_map_panel.job,
            self.star_test_panel.job,
        ):
            job.is_paused = self.is_dragging  # so does the photons' or stars' next run

        # The slower plots fade while a drag leaves them out of date. The effect is switched
        # off (not set to full opacity) when they are current, so it costs nothing then.
        self.slow_plot_fades: list[QGraphicsOpacityEffect] = []
        slow_plots = (
            self.mtf_panel,
            self.ray_fan_panel,
            self.footprint_panel.plot_widget,
            self.footprint_diagram_panel.plot_widget,
            *self.quality_panel.plots,
            *self.scan_map_panel.plots,
            self.vignetting_panel,
            self.psf_panel.plot_widget,
            self.psf_panel.light_sheet_plot,
            self.two_photon_panel.pages,
            self.opd_fan_panel,
            self.wavefront_map_panel,
            *self.zernike_panel.plots,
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
                "scan_map": ("Quality 2D", self.scan_map_panel),
                "vignetting": ("Vignetting", self.vignetting_panel),
                "back_aperture": ("Back aperture", self.back_aperture_panel),
                "opd_fan": ("OPD fan", self.opd_fan_panel),
                "wavefront_map": ("Wavefront map", self.wavefront_map_panel),
                "zernike": ("Zernike", self.zernike_panel),
                "psf": ("PSF", self.psf_panel),
                "two_photon": ("Two-photon", self.two_photon_panel),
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
        # The plots drawn on every change, from the redraw's own trace, while in front
        # (``draw_live_plots``).
        self.live_plot_draws: dict[QWidget, Callable[[], None]] = {
            self.spot_panel: self.draw_spot,
            self.through_focus_panel: self.draw_through_focus,
        }
        # What brings each of the slower plots up to date while its tab is in front (and, with a
        # light guide, the spot's whole core).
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
            self.scan_map_panel: lambda: self.refresh_star_picture(self.scan_map_panel),
            self.vignetting_panel: lambda: self.vignetting_panel.refresh(self.model),
            self.back_aperture_panel: lambda: self.back_aperture_panel.refresh(self.model),
            self.opd_fan_panel: lambda: self.opd_fan_panel.refresh(self.model),
            self.wavefront_map_panel: lambda: self.wavefront_map_panel.refresh(self.model),
            self.zernike_panel: lambda: self.zernike_panel.refresh(self.model),
            self.psf_panel: lambda: self.psf_panel.refresh(self.model),
            self.two_photon_panel: lambda: self.two_photon_panel.refresh(self.model),
            self.star_field_panel: lambda: self.refresh_star_picture(self.star_field_panel),
            self.star_test_panel: lambda: self.refresh_star_picture(self.star_test_panel),
            self.eyepiece_view_panel: lambda: self.refresh_star_picture(self.eyepiece_view_panel),
            self.mtf_panel: lambda: self.mtf_panel.show_result(
                self.model.compute_mtf(self.mtf_panel.geometric_chosen), self.field_position()
            ),
        }

        # The right pane shows its plots or the editor of the "Add field"
        # tool while it is active (see show_in_bottom_right).
        self.lens_browser = LensBrowser(self.model.catalog)
        self.optomech_browser = OptomechBrowser()  # the cage cubes (#450)
        self.instrument_panel = InstrumentPanel()  # an instrument to be played with (#605)
        self.scanner_browser = ScannerBrowser()  # the catalogue scanners (#487)
        self.polarisation_browser = PolarisationPartsBrowser()  # wave plates, cubes (#592)
        # The Custom button's drawer (#368): its forms save through ``tools.custom_parts``.
        self.singlet_form = SingletForm(
            self.model.state.selected_field.wavelength_nm,
            lambda spec, name: self.tools.custom_parts.save_singlet(spec, name),
        )
        self.mirror_form = MirrorForm(
            lambda spec, name: self.tools.custom_parts.save_mirror(spec, name)
        )
        self.tunable_lens_form = TunableLensForm(
            self.model.state.selected_field.wavelength_nm,
            lambda inputs, name: self.tools.custom_parts.save_tunable_lens(inputs, name),
        )
        self.custom_parts_panel = CustomPartsPanel(
            {
                LENS: self.singlet_form,
                MIRROR: self.mirror_form,
                TUNABLE: self.tunable_lens_form,
            }
        )
        self.objective_panel = ObjectivePanel()  # the next or the selected objective's (#587)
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
        self.scattered_light.is_paused = self.is_dragging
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
        self.docked = DockedViews(self)  # the bench and 3D views (#499)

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
        # Shown in place of the middle and right panes (after their size policies are set:
        # it adds to them).
        self.docked.place_over([self.middle_tabs, self.editor_rule, self.bottom_right])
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
        bar_row.addWidget(self.docked.buttons)  # Bench and 3D (#499)
        rule = QWidget()  # a short, faint divider before the evaluation plane
        rule.setObjectName("columnRule")
        rule.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        rule.setFixedSize(1, 16)
        bar_row.addWidget(rule)
        bar_row.addWidget(self.evaluation_bar)
        bar_row.addStretch()  # the room to the right, above the right plot, stays clear
        bottom_row.addLayout(bar_row, 0, 0, 1, 5)
        layout.addLayout(bottom_row, stretch=3)
        # The footer is in the central column, not the main window's own status bar, so that
        # the tool palette can float over it (raycrafter.gui.palette_frame). The column leaves
        # room for the palette beside the workspace; the footer runs under it to the edge.
        column = QWidget()
        rows = QVBoxLayout(column)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        workspace_row = QHBoxLayout()
        workspace_row.setContentsMargins(0, 0, 0, 0)
        self.palette_room = QSpacerItem(PALETTE_WIDTH_PX, 0)  # its height is set below
        workspace_row.addItem(self.palette_room)
        workspace_row.addWidget(central, 1)
        rows.addLayout(workspace_row, 1)
        self.footer = QStatusBar()
        self.footer.setObjectName("footer")
        self.footer.setSizeGripEnabled(False)
        # Focus and its lock sit beside the status bar, not in it: a temporary message hides
        # everything a status bar holds.
        self.footer_row = QWidget()
        self.footer_row.setObjectName("footerRow")
        self.footer_row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        footer_layout = QHBoxLayout(self.footer_row)
        # Clear of the palette, and of the footer's top border.
        footer_layout.setContentsMargins(PALETTE_WIDTH_PX + 2, 1, 0, 0)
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
        self.collection_readout = CollectionReadout(lambda: self.model, line=self.status_label)
        self.statusBar().addPermanentWidget(self.collection_readout)
        # With a tissue phantom, its light in the readout above and the phantom page's table
        self.phantom_results = PhantomResults(
            lambda: self.model, self.collection_readout, self.phantom_editor.results
        )
        self.glass_readout = GlassReadout(lambda: self.model)
        self.statusBar().addPermanentWidget(self.glass_readout)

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
        self.context_bar.image_radius.conic_chosen.connect(
            lambda conic: set_image_conic(self, conic)
        )
        self.context_bar.image_radius.aperture_chosen.connect(
            lambda semi_aperture_mm: set_image_aperture(self, semi_aperture_mm)
        )
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.context_bar)
        self.palette_frame = PaletteFrame(self.tool_palette, self, self.context_bar)
        # The window is never too short to show every tool: the palette also has the footer's height
        self.palette_room.changeSize(
            PALETTE_WIDTH_PX,
            self.palette_frame.shortest_below_bar_px() - self.footer_row.sizeHint().height(),
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Minimum,
        )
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
        self.polarisation_drawer = CatalogueDrawer(
            central, self.mode_buttons, self.polarisation_browser, POLARISATION_DRAWER_SHARE
        )
        self.instrument_drawer = CatalogueDrawer(
            central,
            self.mode_buttons,
            self.instrument_panel,
            INSTRUMENT_DRAWER_SHARE,
            leaves_plots=True,
        )
        self.objective_drawer = CatalogueDrawer(
            central, self.mode_buttons, self.objective_panel, OBJECTIVE_DRAWER_SHARE
        )
        # As wide as its list and form need (share 0), not a share of the analysis width.
        self.custom_drawer = CatalogueDrawer(
            central, self.mode_buttons, self.custom_parts_panel, share=0.0
        )
        self.custom_parts_panel.width_changed.connect(self.custom_drawer.refit)

    def _build_menus(self) -> None:
        """The RayCrafter menu (About, Quit), File (see ``file_actions``), Edit, View, Instruments,
        Analyse, Optimise and Help.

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
        self.return_pass.add_menu_actions(edit_menu)

        view_menu = menu_bar.addMenu("View")
        self.parts_list_action = add_action(view_menu, PARTS_ENTRY, self.show_parts_window)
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
        self.zoom_to_fit_action = add_action(
            view_menu, "Zoom to fit", self.side_view.zoom.fit, shortcut="Ctrl+0"
        )
        self.zoom_to_fit_action.setToolTip("Show the whole bench")
        self.zoom_to_fit_action.setEnabled(False)  # until zoomed in
        self.side_view.zoom.zoomed_changed.connect(self.zoom_to_fit_action.setEnabled)
        self.true_scale_action = view_menu.addAction("True scale (1:1)")
        self.true_scale_action.setCheckable(True)
        self.true_scale_action.setToolTip("Same scale along and across the bench")
        self.true_scale_action.toggled.connect(self.side_view.zoom.set_true_scale)
        self.side_view.zoom.true_scale_changed.connect(self.true_scale_action.setChecked)
        self.folded.add_menu_action(view_menu)
        self.focus_guides_action = view_menu.addAction("Focus guides")
        self.focus_guides_action.setCheckable(True)
        self.focus_guides_action.setChecked(guides_shown_setting())
        self.focus_guides_action.setToolTip("Faint rays from each OAP's true focus")
        self.focus_guides_action.toggled.connect(self.show_focus_guides)
        self.cube_ways_action = view_menu.addAction(CUBE_WAYS_TEXT)
        self.cube_ways_action.setCheckable(True)
        self.cube_ways_action.setChecked(ways_shown_setting())
        self.cube_ways_action.setToolTip("The first 15 mm, and the share going each way")
        self.cube_ways_action.toggled.connect(self.show_cube_ways)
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

        self._build_optimise_menu(menu_bar.addMenu("Optimise"))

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
        self.files.add_examples_menus(help_menu)
        connect_claude = add_action(help_menu, "Connect to Claude...", self.open_connect_to_claude)
        connect_claude.setToolTip("Lines to paste to let Claude control RayCrafter")
        connect_codex = add_action(help_menu, "Connect to Codex...", self.open_connect_to_codex)
        connect_codex.setToolTip("Lines to paste to let Codex control RayCrafter")
        help_menu.addSeparator()
        tutorials = add_action(help_menu, "Optics tutorials", self.lessons.open_lessons)
        tutorials.setToolTip("Lessons in your web browser that build designs step by step here")
        if sys.platform == "win32":  # .lnk files: desktop icon and Start menu entry
            help_menu.addAction(
                "Create desktop and Start menu shortcuts", lambda: create_shortcuts(self)
            )

    def toggle_timings(self) -> None:
        """Show or hide the side view's trace and draw times (View > Show timings)."""
        self.side_view.timings.toggle()
        self.timings_action.setText(self.side_view.timings.menu_text())

    def _build_analyse_menu(self, menu: QMenu) -> None:
        """Analyse: the web report, the tolerance analysis and its saved reports (a submenu,
        filled each time the menu opens, greyed out while the design has none), and the iPython
        console."""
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

    def _build_optimise_menu(self, menu: QMenu) -> None:
        """Optimise (#611): what changes the design, by how much of it: its gaps, one of its lenses (a
        submenu of those on the bench, filled each time the menu opens), or all of it."""
        menu.setToolTipsVisible(True)
        self.optimise_gaps_action = menu.addAction(GAPS_ENTRY)
        self.optimise_gaps_action.triggered.connect(lambda: self.show_gaps_window())
        self.optimise_gaps_action.setToolTip("Keep the lenses, and move them")
        self.better_lens_menu = menu.addMenu(BETTER_LENS_MENU)
        self.better_lens_menu.menuAction().setToolTip(
            "Another lens in the place of one on the bench"
        )
        menu.aboutToShow.connect(
            lambda: self.lens_searches.fill_better_lens_menu(self.better_lens_menu)
        )
        self.find_lenses_action = menu.addAction(SEARCH_ENTRY)
        self.find_lenses_action.triggered.connect(self.lens_searches.show)
        self.find_lenses_action.setToolTip("The lens optimiser: search the catalogue for a design")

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

        # F and Delete/Backspace act on the lens under the pointer; F on one being placed first.
        QShortcut(QKeySequence("F"), self, activated=self.flip_ghost_or_hovered)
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
        self.two_photon_panel.settings_changed.connect(
            lambda: self.update_panel_if_shown(self.two_photon_panel)
        )
        self.quality_panel.settings_changed.connect(
            lambda: self.update_panel_if_shown(self.quality_panel)
        )
        for panel in (self.quality_panel, self.scan_map_panel):
            panel.own_focus.chosen.connect(self.ignore_field_curvature)
        self.mtf_panel.settings_changed.connect(lambda: self.update_panel_if_shown(self.mtf_panel))
        self.footprint_diagram_panel.choice_changed.connect(
            lambda: self.update_panel_if_shown(self.footprint_diagram_panel)
        )
        self.alignment_card_panel.choice_changed.connect(
            lambda: self.update_panel_if_shown(self.alignment_card_panel)
        )
        for star_panel in (
            self.star_field_panel,
            self.star_test_panel,
            self.eyepiece_view_panel,
            self.scan_map_panel,
        ):
            star_panel.settings_changed.connect(
                lambda panel=star_panel: self.update_panel_if_shown(panel)
            )
