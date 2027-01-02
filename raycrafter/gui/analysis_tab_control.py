"""Which analysis tabs the main window shows and keeps up to date, for ``MainWindow``
(``raycrafter.gui.main_window``) to inherit: their availability, the analysis mode and
teaching groups, the focus guides, and the panes redrawn on demand.
"""

from __future__ import annotations

import time
from typing import Any

from PyQt6.QtWidgets import (
    QTabWidget,
    QWidget,
)

from raycrafter.core.availability import AFOCAL_PHANTOM_REASON
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.field_colours import field_colours, wavelength_colours
from raycrafter.core.fields import chief_ray_angle_deg
from raycrafter.core.focus_guides import focus_guides, folded_polylines, straight_polylines
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.footprint_diagram import footprint_surfaces
from raycrafter.core.instruments import has_telescope
from raycrafter.core.light_cut_policy import quick_light_cuts
from raycrafter.core.light_guide import POINT_HEIGHTS
from raycrafter.core.light_guide_image import core_image_from_spots, guide_point_shares
from raycrafter.core.opening_view import OpeningView
from raycrafter.core.plot_geometry import distortion_current_value
from raycrafter.core.scan_map import map_scanners, one_way_reason
from raycrafter.core.section_view import Y_SECTION
from raycrafter.core.spots import airy_ring
from raycrafter.gui.analysis_modes import (
    SCAN_MAP_TAB,
    TELESCOPE_TABS,
    Mode,
)
from raycrafter.gui.analysis_panels import (
    AnalysisPane,
)
from raycrafter.gui.cube_ways_marks import remember_ways_shown
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.eyepiece_view_panel import EyepieceViewPanel
from raycrafter.gui.focus_guide_lines import remember_guides_shown
from raycrafter.gui.footprint_diagram_panel import surface_key
from raycrafter.gui.safety_net import collected_failures, run_part_guarded
from raycrafter.gui.scan_map_panel import ScanMapPanel
from raycrafter.gui.star_panels import StarFieldPanel, StarTestPanel
from raycrafter.gui.tool_palette import Tool

# After the title of a light guide's core image while it is of its centre and rim only (#330)
QUICK_CORE_IMAGE_NOTE = " (centre and rim)"

# The attributes and methods this mixin uses are MainWindow's: to the type checker its base is
# ``Any``, so that it takes them on trust.
_MainWindowPart: Any = object


class AnalysisTabControl(_MainWindowPart):
    """The main window's analysis tabs and the panes in them."""

    def update_shown_plots(self) -> None:
        """Recompute the slower plots in view (the others wait until selected) and un-fade
        them."""
        with collected_failures(self):  # one report, however many panes fail
            for pane in self.panes.panes:
                self.update_pane(pane)
        self.set_slow_plots_faded(False)

    @property
    def shown_plots_ms(self) -> float:
        """How long the slower plots in view took to update, each the last time it was."""
        shown = [panel for panel in self.panes.front_panels() if self.is_in_front(panel)]
        return sum(self.plot_update_ms.get(panel, 0.0) for panel in shown)

    def draw_live_plots(self) -> None:
        """Draw the spot and through-focus from the last redraw's trace. One not in view waits
        until it is (``update_pane``), as they are redrawn on every tick of a drag (#519)."""
        for panel, draw in self.live_plot_draws.items():
            if self.is_in_front(panel):
                draw()
                self.undrawn_plots.discard(panel)
            else:
                self.undrawn_plots.add(panel)

    def draw_spot(self) -> None:
        """Draw the spots of the last redraw's trace at the evaluation plane."""
        state = self.model.state
        _whole_design, evaluated_trace = self.drawn_traces
        if state.light_guide is None:
            self.spot_panel.show_result(
                evaluated_trace,
                field_colours(state),
                airy_note(state),
                self.aberrations.colour_by_height(),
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

    def draw_through_focus(self) -> None:
        """Draw the through-focus curve of the last redraw's trace at the evaluation plane."""
        _whole_design, evaluated_trace = self.drawn_traces
        self.through_focus_panel.show_result(self.model.compute_through_focus(evaluated_trace))

    def show_present_tabs(self) -> None:
        """Show the star pictures' tabs only with a telescope on the bench, the Detector tab only
        with a detector or a tissue phantom (whose photons it draws), the Card tab only without a
        tissue phantom, and "Quality 2D" only with two scanners that turn: if both scan the
        same way, it says so in place of the map (#652). Cheap: it only looks at
        what is there, on every redraw. Quiet: the slow path updates the plots in front
        (``update_shown_plots``)."""
        state = self.model.state
        hidden = set() if has_telescope(state) else set(TELESCOPE_TABS)
        if state.detector is None and state.tissue_phantom is None:
            hidden.add("detector")
        if map_scanners(state) is None and not one_way_reason(state):
            hidden.add(SCAN_MAP_TAB)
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

        # The two-photon panel says most of its reasons itself, in a sentence (#595).
        two_photon = why("two_photon", "")
        if self.model.state.light_guide is None and two_photon != AFOCAL_PHANTOM_REASON:
            two_photon = ""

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
            self.two_photon_panel: two_photon,
            self.opd_fan_panel: why("opd_fan", ""),
            self.wavefront_map_panel: why("wavefront_map", ""),
            self.zernike_panel: why("zernike", ""),
            self.mtf_panel: why("mtf", ""),
            self.ray_fan_panel: why("ray_fan", ""),
            self.quality_panel: both("rms_vs_field", "wavefront_vs_field"),
            # It says itself that its scanners scan the same way (#652)
            self.scan_map_panel: "" if one_way_reason(evaluated) else why("scan_map", ""),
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
        """Bring the tab of a plot panel to the front, if the mode shows it, with the plots
        back in place of a docked view that covered it."""
        self.show_present_tabs()  # what was just added has its tab only from now
        self.panes.show_tab(panel)
        pane = self.tabs_holding(panel)
        if pane is not None and self.docked.covers(pane):
            self.docked.show_view(DockedView.PLOTS)

    def show_opening_view(self, view: OpeningView) -> None:
        """Show the plots chosen for an example just opened or an instrument just placed, whatever
        was shown before."""
        self.show_in_bottom_right(self.right_tabs)
        self.docked.show_view(DockedView.PLOTS)
        self.quality_panel.choose(view.quality)
        state = self.model.state
        self.footprint_diagram_panel.chosen_key = None  # its usual surface
        if view.footprints_on_image:
            image = next(each for each in footprint_surfaces(state) if each.is_image_plane)
            self.footprint_diagram_panel.chosen_key = surface_key(state, image)
        self.set_analysis_mode(Mode(view.mode))
        for key in view.plots:
            self.show_tab(self.panes.tabs[key][1])
        self.update_shown_plots()
        if view.view_3d:
            self.docked.show_view(DockedView.VIEW_3D)
        if view.selected_element is not None:
            self.tools.choose_tool(Tool.MOVE)
            self.tools.select_element(state.elements[view.selected_element])
        if view.lock_focus and not self.lock_focus_button.isChecked():
            self.lock_focus_button.setChecked(True)
            self.lock_focus_set_by_example = True  # after the toggle, which forgets it

    def is_in_front(self, panel: QWidget) -> bool:
        """True if ``panel`` is the tab in front of its pane, and the pane is not covered by a
        tool's panel (bottom right) or a docked view (#499)."""
        pane = self.tabs_holding(panel)
        if pane is None or pane.currentWidget() is not panel or self.docked.covers(pane):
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

    def show_cube_ways(self, shown: bool) -> None:
        """Switch the light leaving cubes the other way on or off (#592), remembered for next time."""
        remember_ways_shown(shown)
        self.side_view.cube_ways.switched_on = shown
        self.recompute_and_redraw()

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
            state = self.side_view.drawn_state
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

    def update_pane(self, pane: QTabWidget) -> None:
        """Bring the plot in front of a pane up to date (the others wait until shown).

        Nothing is computed while a tool's panel covers the right pane (see
        ``show_in_bottom_right``).
        """
        panel = pane.currentWidget()
        if panel is not None and self.is_in_front(panel):
            # Not if a redraw is due (it draws this) or failed: the last trace may then be of
            # another design.
            redrawn = not self.update_timer.isActive() and not self.redraw_failed
            if panel in self.undrawn_plots and redrawn:
                self.undrawn_plots.discard(panel)
                with quick_light_cuts():  # as the redraws (``recompute_and_redraw``)
                    run_part_guarded(self, self.live_plot_draws[panel])
            if panel in self.plot_updates:
                self.update_panel(panel)
        if isinstance(pane, AnalysisPane):
            pane.heading.refresh()

    def refresh_star_picture(
        self, panel: StarFieldPanel | StarTestPanel | EyepieceViewPanel | ScanMapPanel
    ) -> None:
        """Work out a star picture (#379, #417) or the map over a scan (#645) for the design,
        unless something is being dragged: the plots that follow the evaluation plane live while it
        is dragged leave these until it is released (each request copies the design)."""
        if not self.is_dragging():
            panel.refresh(self.model)

    def ignore_field_curvature(self, ignore: bool) -> None:
        """Judge the design with each point at its own best focus, or all on one plane (#646): an
        edit of the design, which everything that judges it goes by."""
        self.model.set_ignore_field_curvature(ignore)
        self.request_update()

    def update_panel_if_shown(self, panel: QWidget) -> None:
        """Bring one plot up to date if it is in front (its settings changed)."""
        if self.is_in_front(panel):
            self.update_panel(panel)

    def update_panel(self, panel: QWidget) -> None:
        """Recompute one plot; if that fails, it says why in place of its curves, and nothing
        else is held up (#517)."""
        start = time.perf_counter()
        with quick_light_cuts():  # as the redraws (``recompute_and_redraw``)
            error = run_part_guarded(self, self.plot_updates[panel])
        self.plot_update_ms[panel] = (time.perf_counter() - start) * 1000
        self.failure_covers.show_outcome(panel, error)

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
