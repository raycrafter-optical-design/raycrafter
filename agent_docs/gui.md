# gui: the PyQt6 + pyqtgraph window

## Scope
`g.*`, `raycrafter.palette` (colours shared with the report), `raycrafter.__main__`.
Tests: unit `test_scaled_slider` `test_compile_notice` `test_splash` `test_view_3d` `test_gui_conventions`
`test_recent_files`; all of
`tests/test_integration/gui/` (fixtures in its `conftest.py`, shared helpers `helpers.py`, one
file per area: ipython, placing, gaps, assemblies, fields, lens_browser, side_view, files, undo,
report_3d, black_box_stamp, black_box_reversed, window, apertures, fold_mirrors, windows_media, detector, drop_downs, stop, key_planes, sweeps, footprint_diagram, focal_rays, named_designs, teaching, lessons, focus_notice, safety_net, availability, image_surface, tolerancing, update_notice, cad_install, windows_shortcuts, tissue_phantom, scattered_light). A new GUI test goes in its area's file.

## Layout of the window (MW)
- Left: `ToolPalette` (`g.tool_palette`; `Tool` enum). Top: `ContextBar` (`g.context_bar`;
  per-tool pages + "Lock focus"; on macOS drawn in the title bar).
- Top 2/5: SV. Bottom 3/5: three tab widgets: spot/through-focus/focus rays/detector/PSF,
  MTF/ray fan/footprint diagram/field of view/RMS against field/vignetting, and `MW.bottom_right` (a stack: field
  curvature/distortion/back aperture/Strehl against field/colour tabs, or the active tool's
  panel:
  `LensBrowser` or `FieldEditor` (which holds `PhantomEditor`); switched by `MW.show_in_bottom_right`).
- Status bar: `StatusReadouts` (`g.status_readouts`): image plane, then the image's or, while
  the output is collimated, the output's (`collimation_status_texts`), with a tooltip. While the EP is separate, RMS, image height and Airy radius are the EP's (the spot panel's trace, `show_trace(..., evaluated_trace)`; no extra trace) and end "at EP"; EFL, BFL, magnification, f/# stay the whole design's; coupled again they revert (#283). With a light guide: "core image RMS" (its points' on the fast path, the whole core's from `show_settled`), no image height or Airy radius (#331). SV bottom-right: trace and draw times in ms.
- MW delegates menus and tools to helper objects that "carry out X on the window's model":
  `ToolActions`, `FileActions`, `GapOptimiser`, `LensReplacer`, `ReportActions`, `ToleranceActions`, `AgentLink`.

## Map (one line each; details in module docstrings)
- `main_window`: MW; menus (`build_element_menu` `build_gap_menu` `build_detector_menu`);
  update path (`recompute_and_redraw` `update_slow_plots`); undo (`record_undo_step`). HOT.
- `side_view`: SV: draws elements, rays, SP, IP (`update_view`, `fit_to_design`); drags
  (`on_element_dragged`); ghost placement (`start_placement`, `move_ghost`; a click the model refuses with
  `ValueError` shows the reason and keeps the ghost); clicks and hover
  (`on_scene_clicked`, `on_hover`); `is_dragging`. Edits OM directly while dragging, then emits
  `changed`. HOT. Option (Alt) held over a lens swaps its name tag for the supplier, diameter
  and focal length (`option_key_held`, `plot_geometry.lens_label_text`); a named element's tag
  is "name · usual name" (#109); `MW.keyPressEvent`
  redraws the tag on Option press and release.
- `lens_shapes`: shapes of lenses, apertures and fold mirrors (`shape_for`), drag handle and the
  black box's stamp (`StampLabel`: its short name, 25% opaque, centred, sized each time the view
  zooms or the box moves, hidden when too small; also in `g.folded_view`);
  selected element's glow (`ElementGraphics`); `Placement` ghost. A mirror (#154) is drawn
  straight: its tilted face at true angle and size, the path carrying on past it. Its drag
  region and picking are a band round z and the neighbourhood of the drawn face
  (`MirrorDragRegion`, `mirror_is_at`), not the plot's height, so a lens behind the face can
  still be grabbed.
- `mirror_settings`: the context bar's page for a fold mirror (`MirrorSettings`: shape, the
  sizes of that shape, angle of incidence, direction the light turns, free angle); limits are
  `c.fold_mirrors`' (never repeat them). Shown for the Mirror tool and for a selected mirror;
  `ToolActions.on_mirror_changed` applies it (a refusal goes to the status bar), and a run of
  edits of one box is one undo step. `fold_tags`: `FoldTags`, the "fold, turns up" tag by each
  mirror saying that the side view is drawn straight (View > Folded side view draws it folded). The element menu
  leaves out Flip, stop and back aperture for a mirror, which it refuses.
- `folded_view`: View > Folded side view (#156). `FoldedViewSwitch` (`MW.folded`) holds the
  item (enabled only with fold mirrors, unticked when the last goes) and a stack in the SV's
  place; `FoldedSideView` draws `c.folded_drawing` read-only, equal scales, in the SV's element
  colours and ray pens; redrawn in `recompute_and_redraw` only while shown (~1 ms), refitted
  only when nothing is dragged. A fold out of the plane: a note instead. Choosing any tool but
  Move or Field goes back to the straight view (`ToolActions.choose_tool`).
- `ipython_mode`: Analyse > iPython console (#227, Ctrl/Cmd+Shift+I). `IPythonMode` (`MW.ipython`)
  owns the top row (`row`: SV or folded view 65%, prompt 35%), starts the prompt on first use and
  keeps it, with its own `AgentLink` (private endpoint file, sender "iPython"); `stop` on close.
  While shown, `SV.set_fit_closely` ends the z axis just past the design
  (`axis_ranges(close_z=True)`). `ipython_console`: `IPythonConsole`, a qtconsole widget over an
  ipykernel in a second process, where rc is `Bench.connect(that link)` (`startup_lines`);
  imported only on first use. Keys typed there are kept from the window's shortcuts; Cmd/Ctrl
  ones are the window's, except undo/redo.
- `window_settings`: the context bar's page for a window (`WindowSettings`: diameter,
  thickness, material, coating; `window_settings_of`). Shown for the Window tool and for a
  selected window; `ToolActions.on_window_changed` applies it like a mirror's (refusal to the
  status bar, the bar then shows the window as it is). `material_choice`: `MaterialChoice`,
  the material drop-down with "Custom (n, V)" boxes (index, Abbe number, d or e line) shared
  by windows and media.
- `medium_settings`: the context bar's page for an immersion medium (`MediumSettings`): the
  Immersion tool's next medium ("Fill with"), or a selected gap's ("Gap medium"). Air is not
  offered (`FILLING_MEDIA`): Delete empties a selected gap (`MW.delete_under_pointer` ->
  `ToolActions.remove_selected_medium`), as other things are removed.
- `medium_graphics`: `MediumGraphics` (`SV.media`): each filled gap washed in its colour
  (`c.plot_geometry.medium_regions`, behind lenses and rays; ~0.05 ms per update); with the
  Immersion tool the gap under the pointer is outlined and a click emits `gap_clicked`; with
  Move a click in a filled gap selects it (`medium_selected`). Right-clicking a gap anywhere
  opens the gap menu, which has a "Medium" submenu (`ToolActions.add_medium_menu`).
- `tag_labels`: the SV's rounded tags: element name tag, and plane captions (source, object,
  image) that stop at the plot edge (`PlaneLabel`).
- `mirror_graphics`: the scan mirror's cross-section on SV (`MirrorGraphics`; geometry from
  `c.plot_geometry.scan_mirror_outlines`).
- `evaluation_plane_view`: the EP (#245; rules in `c.evaluation_plane`, bench.md):
  `SideEvaluationPlane` (`SV.evaluation_plane`: dashed `palette.EVALUATION_PLANE` line + "evaluation"
  caption, shown only while separate; dragged like the IP, snapping through `PlaneGuide`; ghost rays
  on from the IP to an EP behind it (`c.plot_geometry.ray_extensions`); held at the right edge it
  grows the axis (`grow_towards`, `SideView.extend_z_range`: the one axis change during a drag);
  `start_plane_drag("evaluation")`; part of `SV.is_dragging`), `EvaluationPlaneBar` (`MW.evaluation_bar`,
  the row above the bottom tabs: "Evaluation plane" box, z box, a pale-red reticle with a dark-grey italic f (centred by its ink box, as big as fits the ring) icon button (`tool_icons.nearest_focus_icon`, tooltip "Move the evaluation plane to the nearest focus"); the z box and button are always shown and only greyed while the box is unticked, so nothing moves (the greyed z box then shows the IP's z); refusals to the status
  bar); no caption on the plots (#297; the HTML report still captions its figures).
- `image_surface_view`: a curved IMG (#191): `SideImageSurface` (the curve on the SV; the
  draggable image line is thin then; selected with Move by clicking the line, curve or caption)
  and `ImageRadiusControl`, the context bar page of a selected image: "Tangential R",
  "Sagittal R" and "Bowl" (keeps them equal; ticked on selection if they are). 0 = "flat";
  `ImageRadiusSpinBox.stepBy` steps the curvature, stopping at flat. Also "Clear radius"
  (`ImageApertureSpinBox`, 0 = "none"; `set_aperture`, #225) and the bars at its edge on the SV
  (`SideImageSurface.opening`). The field editor shows a beam's vignetting factors read only
  (`FieldEditor.show_vignetting`, #222).
- `detector_graphics`: the detector on the SV (`SideDetector`: bar on the image surface, hover, select,
  `start_placement`).
- `detector_panel`: the Detector tab: light over the active area, fraction per fld. With a phantom: its photons on
  the image plane (`request_phantom` from `MW.update_detector_tab`, slow path; `MW.show_detector_light` then draws nothing),
  share of emitted delivered in the title.
- `phantom_density`: `PhantomJob` (one `c.phantom_footprint` run at a time on a `threading.Thread` on a deep copy of OS;
  `finished` only for the latest request, a newer one waits, an older result is dropped; `busy`), `DensityLayer`
  (log scale over `DECADES` below the densest bin, inferno reversed, empty bins transparent; `shown`).
- `detector_settings`: the context bar's shape, size and Remove for a selected detector.
- `plane_guide`: the SV's focal point marks and the snapping during drags and placing
  (`PlaneGuide`; Alt drags freely; the moving lens's own F/F′ are marked too, redrawn by
  `PlaneGuide.arrived`). `move_to_menu`: the element menu's "Move to".
- `side_readouts`: the SV's square grid and trace/draw timings.
- `ray_curves`: width, colour and antialiasing of the SV's rays.
- `role_markers`: the SV's "stop" and "back aperture" tags (`RoleMarkers`). Both roles are
  chosen from the element menu (`MW.set_stop`, `MW.set_back_aperture`); the "Fields fill the
  stop" box and greyed sliders are in `field_editor` (`show_stop`).
- `focal_rays_panel`: the "Focus rays" tab (`FocalRaysPanel`): entry drop-down (selects the
  fld through `MW.select_field`), zoomable plot (`style_plot(zoomable=True)`).
- `status_readouts`: the status bar's line (`StatusReadouts.show_trace`).
- `glass_readout`: `GlassReadout`, the button at the right of the status bar (glass and coating transmission and
  GDD of the selected fld; slow path only; hidden with no real glass; with a black box: "Glass/coatings - (black box)   GDD ..." and the reason in the tooltip, #289; "Transmission" renamed in #301).
- `phantom_readout`: `PhantomReadout`, "Tissue phantom: <name>" left of the light delivered, only while the design has
  one (2p_tissue_phantom #16; read only, text from `c.phantom_settings.phantom_summary`, tooltip `phantom_details` with
  its warnings; slow path). The phantom is chosen in the field editor's "Light" drop-down (`phantom_editor`).
- `phantom_editor`: `PhantomEditor`, the phantom's controls (2p_tissue_phantom #71), a page of `FieldEditor.values_stack`
  shown while "Light" is "Tissue phantom (beta)" (`PHANTOM_LIGHT`; brief tooltips on the values, CLAUDE.md "Tooltips are
  brief labels"). `FieldEditor.on_light_kind_changed` calls `switch_on` (preset shown, default `DEFAULT_PRESET`) + object
  points, or `switch_off` (clear) + beams/points; the list and settings below are hidden meanwhile (`bottom_part`; the
  controls need the panel's height). `FieldEditor.follow_phantom` (slow path) follows a script's change. Preset, the
  phantom's values, the emitter's
  (one size row: radius or x × y); 0 in a length's box = none (inf). Values always shown as the model has them
  (`show_value` widens a box's range and decimals for a script's value; never clamps). Edits only through OM `set_tissue_phantom`
  `clear_tissue_phantom` `set_emitter` (the agent tools' calls); `changed(undo key)` -> `MW.request_update`;
  `refused`/`note` -> status bar. `phantom_warnings` one elided line each (`ElidedLines`, whole text in the tooltip).
  Refreshed on `showEvent` and `MW.update_slow_plots` (`refresh_if_shown`). `phantom_sketch`: `PhantomSketch`, the
  drawing beside it (objective, gap and medium, coverslip or a dashed "no coverslip" line, tissue, emitter at its
  depth; "not to scale"; ink from the widget palette, translucent washes; labels elided, `label_boxes` for tests).
  `fibre_sketch`: `FibreSketch`, the light guide's end from the side in the field editor (fibre, core band not to
  scale, cone at the true half-angle in the SP medium, edges per wavelength colour; labels to its right, so it reads
  at ~56 px high: NA and angle, core; tooltip `description`).
- `phantom_results`: `PhantomResults` (`MW.phantom_results`), the phantom's light live: `refresh` on the slow path
  starts `c.scattered_collection` in one daemon thread on a copy of the design (only if it changed), a quick pass
  (1/`QUICK_SHARE` of the photons) then the full default sampling (shares Stage A and OBA rays with the other phantom
  analyses); results tagged by `generation`, stale ones dropped. Headline "Image plane: 1.54 ± 0.02% of emitted" in the
  `CollectionReadout` (`show_phantom`; its `refresh` leaves it alone while there is a phantom), "Phantom light
  computing…" meanwhile; `PhantomResultsTable` (`PhantomEditor.results`, under the sketch): left the tissue, OFA,
  OBA, image plane/detector, greyed while stale.
- `scattered_light`: `ScatteredLight` (MW `scattered_light`, demo 261209): with a phantom, `c.scattered_paths` worked out in a
  `threading.Thread` on a deepcopy of the OS once changes settle (`refresh` in `_update_slow_plots`, keyed by
  `repr(state_to_dict)`; one run at a time, a result for an older generation dropped and the latest started), drawn in SV as
  a rose `FillBetweenItem` (`palette.SCATTERED_LIGHT`, z -20, under lenses and rays) plus 100 faint sample photons; faded
  while running or while `set_slow_plots_faded`. None without a phantom; not in the folded view. Angle histograms (`c.scattered_paths`) not shown in the window
  (Rob 261209: for the web report).
- `collection_readout`: `CollectionReadout`, "Light delivered 92.0%" left of it (#301, `c.collection`; object points
  only; slow path, `MW._update_slow_plots`; ~80 ms behind an ideal objective, the rays leaving the objective are kept so
  a downstream edit is quicker; `window_replicates`: one sampling, not four, with a black box in the objective). `glass_dialog`:
  `GlassDialog`, per lens, with the input pulse duration (#87, #88).
- `tolerance_actions` (#252): Analyse > Tolerance analysis: `ToleranceDialog` (mounting tolerances,
  compensator, Monte Carlo builds and seed; written to `OS.tolerances` via OM, so saved and
  undoable), then `ToleranceActions.start`: `r.tolerance_process` on a thread that only waits,
  progress by Qt signal to a cancellable `QProgressDialog`. The report is saved beside the
  design file as `<stem>_tolerance_YYMMDD_HHMM.html` (`report_path`; a temp folder if never
  saved), written by the worker as the Monte Carlo goes and opened in the browser at its first
  page; cancel leaves it marked stopped. Analyse > Saved tolerance reports: a submenu of the
  design's reports, newest first (`saved_reports`, `fill_saved_reports_menu` on the menu's
  `aboutToShow`), greyed out while there are none. The last finished run's numbers are kept
  (`open_report`, `report_snapshot`) for the agents' `get_open_tolerance_report` (#295,
  scripting.md); `AgentLink` wires it.
- `image_simulation_window`: `ImageSimulationWindow` (View > Image simulation, #125): traces
  on Render, then renders in a `QThread` (numpy only) with a progress bar (the one button reads
  Stop meanwhile); marked
  stale when the design changes (`MW.update_slow_plots`), stopped when MW closes. Imaged at the EP
  while it is separate; the notes under the picture say so (#249).
- `polychromatic_panel`: `ColourPanel`, the bottom-right "Colour" tab: radio buttons for
  `COLOUR_VIEWS` (spot, MTF, focus shift at all wavelengths); computes only the chosen one (#89).
- `wavefront_panels`: `PsfPanel` (bottom-left "PSF" tab, linear/log) and
  `WavefrontVsFieldPanel` (bottom-right "Strehl/field" tab) (#47, #49).
- `design_bar`: `DesignBar` in the context bar: named designs' drop-down, +, Update, ⋯, Compare;
  Option/Alt+arrows step through the designs (`choose_neighbour`; shortcuts in MW). Choosing
  one switches "Lock focus" off if it would move its image plane, and back on at the next it
  would not (`MW.suit_lock_focus_to_chosen_design`). The Compare page is built in a separate
  `ReportProcess` from a thread and served by `r.page_server`; the button stays pressed and
  says Building…/Opening… until the browser shows the page. The context bar's page stack is as
  wide as its current page (`ContextBar._fit_to_current_page`), leaving room for the bar. In a
  narrow window the bar gives way in order (`ContextBar.fit_to_width`, #128): the title is
  elided or hidden, then this bar collapses to one button with a menu (`DesignBar.set_compact`).
- `teaching_overlays`: `TeachingOverlays` on the SV (View > Teaching overlays; `GROUP_NAMES`);
  `MW.show_teaching_group`, `MW.update_teaching_overlays` (fast path, only while one is on).
- `lesson_actions`: Help > Optics tutorials (`LessonActions`: server, signals for the page's
  requests, "Switch to lesson", `show_plots`); MW's `analysis_tab_widgets`,
  `set_teaching_groups`. "Lock focus" is off during a lesson; File actions that replace the
  design go through `FileActions.ready_to_replace`, which ends the lesson first.
- `lesson_bar`: `LessonBar` over the SV while a lesson is on. `window_switching`:
  `bring_to_front`, `frontmost_other_program`, `switch_to_program` (macOS and Windows).
- `element_menu`: the context menu of an element (`build_element_menu`): "Name…" for every
  element (`ask_element_name`, #109), "Name assembly…" in an asm (`ask_assembly_name`).
  `user_part_dialog`: `UserPartDialog`, name, vendor and part number of a lens saved on its own.
- `sweep_panels`: `FootprintPanel` (the "Field of view" tab: image plane, field scan),
  `RmsVsFieldPanel`, `VignettingPanel`, `BackAperturePanel`; each `refresh`es itself from OM.
- `footprint_diagram_panel`: `FootprintDiagramPanel`, the "Footprint diagram" tab (#238): a
  `CurrentFirstComboBox` of every surface (`c.footprint_diagram.footprint_surfaces`), the rays of
  every fld, aperture circle, legend (`legend_view`, a `pg.LegendItem` in its own view beside the
  plot, not over it; `fit_legend` sizes it to its text, in as many columns as its height needs,
  at most `LEGEND_MAX_SHARE` of the panel), two lines of Zemax's numbers. With a phantom: its photons as a density image
  (`request_phantom`/`show_phantom`, on a thread), aperture circle over a pale band, caption with the shares; "Fill beams" greyed. The user's choice is kept by
  element id (`surface_key`) until the element goes; before that it follows `default_surface`.
  `choice_changed` makes MW recompute. Rule (#288): its plot and legend views have vertical size
  policy Ignored; the wrapped summary makes the panel height-for-width, so any child asking ~480 px
  (a `PlotWidget`, a `GraphicsView`) pushes the window's bottom row up and squeezes SV to nothing.
- `gap_dimensions`: gap labels (with focal point notes, `c.focal_links.gap_notes`) and the
  typed-gap box (`GapEditor`).
- `safety_net`: `run_guarded` wraps `MW.recompute_and_redraw` and `update_slow_plots`: an error is logged
  (`raycrafter.gui`), the last drawing stays, the status bar says the design cannot be traced (#277);
  `install_excepthook` (only in `g.app.main`) logs any other slot's error and says only that
  something went wrong (the design may be fine). The undo step is recorded even if the refocus fails.
- `focus_notice`: `FocusNotice`, the bar above SV after a lens change moves a plane off a focal
  point ("Move back", "Dismiss"); refreshed by MW on the slow path (#57). `SourceFocusOffer`
  (`MW.source_focus_offer`): the bar after `MW.run_autofocus` is refused with a
  `SourceOffFocusError`: the reason and "Put scanner on F of ..", kept until the SP is on F or
  Dismiss (#279). The same action is in the source gap's menu while there is a scanner or
  object plane (`MW.build_gap_menu`, `MW.put_source_on_focus`). The source gap label's off-F warning with a scanner is `c.focal_links.gap_notes`.
- `analysis_panels`: one panel class per analysis plot (`SpotPanel` ... `DistortionPanel`, whose
  `settings_changed` asks for a recompute: centroid box, and for beams the f-tan/f-theta box).
- `field_editor` (the Field tool's panel, `MW.field_editor`): "Light" switch (beams, object points, light guide `GUIDE_LIGHT` with its own sliders `GUIDE_CONTROLS` -> `set_guide_value`, #330, and under them `fibre_sketch.FibreSketch`, its wavelengths in `guide_wavelength_list` in the list's place (`list_stack`, `show_guide`); tissue phantom), value sliders (`VALUE_CONTROLS`), fld list ("λ" button: `ask_for_wavelengths` / `set_wavelengths_from_text`, every angle at each wavelength, #137), colour and ray
  settings ("Colour by" has an "Automatic" entry, text "Automatic (by angle)" while on, #284);
  emits `fields_changed` and `drag_finished`, and `refused` (to the status bar) for an
  edit the model refuses, e.g. a wavelength a black box has no data for (the form then shows the
  field again); `is_dragging` (part of `MW.is_dragging`). Scan mirror (#79): `show_mirror` swaps the width and angle rows for the
  mirror's (`MIRROR_CONTROLS`, `MIRROR_BOXES`), whose room is kept so nothing moves. The beam
  profile's drop-down is beside "Light" (`show_profile`, #133). "Round across the beam" box
  (`round_box`, `show_round_across_beam`, #208): beams only, greyed out under fill stop or mirror.
  `show_tilt_in_x` (#210): a label only (no slider) when the beam has `angle_x_deg` / `offset_x_mm`;
  set them with `Bench.set_field`.
  Scan mirror: "Underfilled" box and laser diameter box (`underfilled_row`, `underfilled_box`,
  `laser_box`) in the form row that `round_box` has while there is no mirror: the panel has no
  room (or width) for another row or column. The same row holds "Fill [n] % of the stop"
  (`fill_fraction_row`, `fill_fraction_box`, #204) while the flds fill the stop; `round_box` hides.
- `lens_browser`: catalogue search tree + filters (`LensFilterControls` live in the context bar:
  signs, |f|, diameter, vendor, the vendor's coatings). Emits `CatalogEntry` objects. A complete
  design's row shows its `short_name` and type; its part number is in the tooltip, with what
  its source states (`stated_values_line`: NA, WD; `immersion_line`) and its `notes` (#318). A diameter
  group's rows are built when it is first opened (`_fill_group`; `shown_entries` is the list,
  `_lens_items` only the rows built). Make every group row before any lens row: with thousands of
  rows `setFirstColumnSpanned` costs ~10 ms a call. A slider's free end never limits the other's
  span (`ChosenRange.chosen_limits_mm`).
- `tool_palette` (`Tool`, `TOOL_DETAILS`; the Lens button holds `LENS_FAMILY`: catalogue
  lens, window, immersion, chosen by its right-click menu, one button shown at a time,
  shortcuts L W I as `QShortcut`s since a hidden action takes none) `tool_actions` (`ToolActions.choose_tool`,
  `on_element_selected`) `tool_icons` `context_bar` (`ContextBar`): tools, what they do, their
  icons; settings of a selected paraxial lens or aperture (`aperture_slider`). The paraxial page's
  checkable "Aberrations" button shows or hides the aberrations panel (#323, below). The user part
  page has Rename and Delete (`ToolActions.rename_chosen_user_part`,
  `delete_chosen_user_part`).
- `file_actions`: File menu (Re-import Original ZMX is enabled in `update_title` by `OM.can_reimport_original_zmx`), and the example designs submenu that Help shares (`EXAMPLES`). `step_export_dialog`: `StepExportDialog`, which rays a STEP file
  gets. `recent_files`: the files of File > Open Recent (Qt-free JSON in
  `~/.raycrafter`; GUI tests redirect it in their `conftest.py`). `lens_replacement`: replace actions. `gap_optimiser`: collimate/focus
  dialogs. `report_actions`: live report. `view_3d`: 3D window (draws `c.scene`).
- `bench_viewer`: list of lenses/flds with API indices (Index header's tooltip); an element's
  name is edited by double-click (`name_requested` -> `MW.name_element`; blank = usual name);
  sections Elements, Fields, Other (the IP; more may join it); `BenchRowDelegate` draws the
  column rules and a heavier rule and gap before each section after the first;
  Delete is a small red cross (`tool_icons.delete_icon`) at the bottom right.
- `agent_link`: window end of the agent link (server is `ct.link`); runs agent and connected
  Bench calls on the window's OM, on the Qt thread, except slow analyses, which go to
  `ct.tool_process` (scripting.md). `agent_activity`: `AgentActivity`, the moving bar in the
  status bar while one of those runs.
- `aberration_settings`: `AberrationPanel` (#323), framed, at the right of SV in the top row
  (`IPythonMode.add_beside_view`; SV shrinks, its axes are not refitted): header row: tick box (terms on/off),
  full field, wavelength, close (the lens name is the panel's tooltip); per term name and
  `CentredSlider` (waves only: the report's card has the mm); "Fill this lens" + Petzval and its value;
  one short line below (`lens_brief_notes`; "Select a paraxial lens" when none).
  Fixed rows: unticking only greys them (no show/hide), so nothing moves; long text is elided
  (`ElidedLabel`); scrolls only in a window shorter than ~680 px. Width from its contents (`sizeHint`).
  `aberration_actions`: `AberrationActions` (`MW.aberrations`): which lens it shows (paraxial tool:
  the next lens; else the selected paraxial lens, or the last shown while something else is
  selected; `follow_selection` from `ToolActions`; a deleted lens or New/Open shows none, undo/redo
  keep the lens at the same index, `follow_replaced_elements`). Opens only by the bar button or the
  element menu's "Aberrations…" (not on selecting a lens: that narrowed SV as a drag began), closes
  only by its close button or the bar button. An elided line's tooltip is its whole text. Edits change only the lens's terms (one undo step per run); unticked terms are kept
  greyed and given back on ticking (`switched_off`); `fill_lens` is the only path to
  `OM.fit_beams_to_lens`. Refreshed on the slow path while open (note, wavelength; ~6 ms). Test
  `test_aberrated_lens_editor` (toggle moves nothing, stays open, fits at 1150x750 and up).
- `bar_controls`: the context bar's building blocks: `number_box`, `drop_down` (both
  `BOX_HEIGHT_PX`, text right-aligned), `group` (a label `LABEL_GAP_PX` from its controls),
  `page_row` (groups `GROUP_GAP_PX` apart). Every page is built from them (tested).
- Widgets: `range_slider` `scaled_slider` (`ScaledSlider`, `CentredSlider`) `aperture_slider`
  `hue_strip` `axis_glyph` `undo_keys`.
- `current_first_combo`: `CurrentFirstComboBox`, a drop-down that opens with the current choice
  on top, the rest in their usual order; read and set it by data. Every drop-down is one
  (CLAUDE.md "GUI conventions"; `test_gui_conventions`).
- `style`: style sheet (`$name` colours filled in from `raycrafter.palette`), `app_palette`,
  app icon, `style_plot`, `force_light_colour_scheme`. `style_plot` also switches off pyqtgraph's SI-prefix rescaling (no "(x0.001)" in labels); put the unit in the label. A new colour goes in `palette`, not here.
  `app`: `main()`, `fit_to_screen`. `splash` (`StartupProgress`: each start-up step is printed and shown on a splash drawn over `gui/assets/splash_bench.png`, a picture of the default bench; regenerate it with `scripts/make_splash_image.py`).
  `about_dialog`, `compile_notice` (tells the user numba is compiling), `update_notice` (`UpdateChecker`,
  `UpdateNotice`, `close_and_run`: new-release line in the status bar and Help entries, #329; logic in `raycrafter.updates`),
  `cad_install` (`offer_cad_install`: File > Export STEP without the CAD library offers install + restart, #329),
  `windows_shortcuts` (Help > Create desktop and Start menu shortcuts, Windows only; `.ico` drawn from `make_app_icon`;
  logic in `raycrafter.shortcuts`; `app.log_without_console` since a shortcut runs pythonw).

## The update path (read before adding anything that computes)
1. Any change -> `MW.request_update(undo_merge_key=None)`: a 0 ms single-shot timer, so a burst
   of drag events = one recompute.
2. Fast path, `MW.recompute_and_redraw`: IP lock, refocus if "Lock focus", record undo (only if
   not dragging), `OM.trace_fast` (all flds in one trace), through-focus, SV redraw, spot,
   through-focus plot, teaching overlays if any are on (10-20 ms), readouts. Times shown in
   the SV corner. With a separate EP (#245) the spot and through-focus come from a second trace,
   `OM.trace_at_evaluation_plane` (the SV keeps the whole design's), and while the EP itself is
   dragged the plots in view are recomputed too (`MW.update_shown_plots`, not faded), if
   they took no more than `LIVE_PLOTS_BUDGET_MS` last time (`MW.shown_plots_ms`); slower ones fade as
   in other drags. With the Detector tab showing,
   the same trace carries its rays (`DETECTOR_RAYS`; fewer while dragging).
3. While `MW.is_dragging()`: no SV refit, no slow-path readouts (last values kept), no
   stop check, no undo record; slow plots faded (`STALE_PLOT_OPACITY`).
4. Slow path, `MW.update_slow_plots` after `SLOW_PLOT_DELAY_MS` (120) or on release: f-number and
   collimation (`StatusReadouts.show_settled`; at once only for a new design), focus notice, SV
   rays antialiased, live report, 3D view, plots that mean nothing greyed out
   (`MW.update_tab_availability` -> `analysis_panels.grey_out_tabs`, the reason as the tab's
   tooltip; 4-10 ms), and the tab showing in the middle
   (MTF, ray fan, footprint diagram, field of view, RMS against field, vignetting), bottom left (focus rays or PSF)
   and bottom right (field curvature, distortion, back aperture, Strehl against field, colour);
   the design bar, glass readout and the image window's "stale" mark. Footprint, RMS against
   field and back aperture take ~7-9 ms each on a small design (M-series Mac); Strehl against
   field about 200 ms on the telescope examples.

5. Safety net (#277): both paths run through `g.safety_net.run_guarded`. A new slot that computes
   should be called from them, or accept that only `install_excepthook` catches it. A specific
   refusal (`ValueError` with a reason) must still be caught where the edit is made; the net is
   the fallback for what no rule refuses yet.

## How to add
- A `Bench` call from the iPython prompt arrives through the link like an agent's (scripting.md):
  it needs a `DesignTools` tool, nothing here.
- Anything visible: first read `visual_design_templates.md` (Rob's look rules).
- An analysis plot: panel class in `analysis_panels`; slow path unless the user watches it
  while dragging; compute only the visible tab; fade it during drags (`slow_plot_fades`).
- A context bar page: `bar_controls` (`page_row`, `group`, `number_box`, `drop_down`); show
  or hide whole groups. Pills and the style's colours come from the style sheet.
- A bench action: OM method first (bench.md), then a menu entry (`MW.build_element_menu` /
  `build_gap_menu`) or a tool (`Tool` + `ToolActions` + icon + context-bar page). Show a refused
  edit's `ValueError` in the status bar for `STATUS_MESSAGE_MS`.

## Rules and pitfalls
- Add tools return to Move after placing (`ToolActions.on_placement_finished`); only the
  Immersion tool stays active.
- One thing is selected at a time: an element, the detector, the image plane
  (`SV.image_surface.selected`) or a filled gap (`SV.media.selected_gap`).
- A new element kind (checklist step 6 in README): `Tool` + `TOOL_DETAILS` + icon, a context
  bar page (`ContextBar.page_of_tool`), `shape_for`, `ghost_colour`, `element_colour`,
  `element_index_at`, the element menu, `BenchViewer`, `axis_ranges`, the report's figure. Grep
  `isinstance(..., PlacedAperture)` and `PlacedLens` in `g.*`.
- MW holds no optical state beyond what it draws; all edits go through OM.
- Measure anything added to the fast path (SV timings). Must stay smooth on Rob's slow Windows PC.
  The SV "draw" time leaves out Qt's painting: time `side_view.grab()` for that.
- Antialiased lines wider than 1 px paint tens of times slower. Many or often redrawn lines are
  1 px, or have antialiasing off (`curve.opts["antialias"]`). SV rays: above 15 in total,
  aliased until `SideView.set_rays_settled(True)` (slow path); see `g.ray_curves` for the rule.
- SV refits its axes only when nothing is held, so they never move under the mouse.
- A new draggable control: give it `is_dragging` and `drag_finished`, add it to
  `MW.is_dragging`, and request an update on release.
- Tests run headless (`QT_QPA_PLATFORM=offscreen`). Windows made in tests are kept alive for the
  session (`keep_windows_alive`): garbage-collecting or deleting them crashed Qt.
- macOS: context bar lives in the title bar (`put_in_title_bar`); light palette forced.
- Icons are drawn in code; no image files are shipped.
- The window must fit a small laptop screen (about 1150 px wide, tested): nothing may force it
  wider, and no context bar page may push the focus lock into the toolbar's overflow (tested;
  the catalogue filters at 1150 px have only about 10 px to spare). A long label needs `setMinimumWidth(1)`; the bottom tab bars scroll when too narrow.
  `g.app.fit_to_screen` (called in MW's constructor, before the menus create the native
  window) stops it opening larger than the screen, and places it inside it.
- Switching named designs keeps what the user is comparing with (#247): `design_for_bench` sets the new bench's
  selected fld to the equivalent of the old one (`equivalent_field_index`: same kind and angle/height, nearest
  wavelength; else same number if the fld counts match; else 0). Panel state lives in the widgets, which a switch
  does not rebuild (tabs, footprint surface by key, options, zoom): do not reset it in `show_new_design`. Reset only
  what belongs to the old design (side-view element selection, last placement, status text).

## Log
### 261206 A black box is stamped with its short name
D: the side view (straight and folded) and the report's ray diagram stamp each black box with its
short name (`whitebox.short_name`: "SL50-2P2", "Cousa"), 25% opaque, across its middle, as big as
fits (`c.plot_geometry.stamp_font_px`), left out below 9 px. Rob asked for it, 2026-12-06. Folded:
only a box square to the page (a 90 degree turn is square).
W: `StampLabel` is made only for a black box, so other lenses pay nothing (30 drags: 0.41 s before,
0.40 s after). Tests: `test_black_box_stamp.py` (unit and GUI).

### 261123 pyqtgraph, not matplotlib, for the GUI (pilot)
D: GUI = PyQt6 + pyqtgraph; matplotlib only for the static report.
W: pilot draw ~1 ms vs ~6 ms (full update ~26 vs ~65 ms); items can be dragged directly.

### 261123 Fast and slow update paths (pilot)
D: SV, spot, through-focus, status bar on every change (~17 ms). MTF, ray fan, field curvature
120 ms after the last change, visible tab only.
W: smooth dragging while still showing costlier analyses.

### 261123 GUI in the plain install; Qt Designer later
D: `pip install raycrafter` installs PyQt6 + pyqtgraph; layout stays in code.
W: simplest install for colleagues. `c` has no Qt, so a `[gui]` extra can be split out later;
`.ui` files when someone wants to edit the layout by hand.

### 261124 Lens picker design (#1)
D: "Add lens" -> category -> diameter -> lens tree, part-number search, filters for coating
(default all), |f| range (log slider, on magnitude) and sign (hide +/-). After Insert a ghost
follows the pointer and snaps to the nearest gap the lens fits.
W: an "Uncoated" default hid every achromat. Log scale suits 4 mm-2.5 m. Snapping = no overlap.
N: picker is now the in-window `LensBrowser` (#70).

### 261124 Responsiveness first: only essential work on every frame
D: work on every change must be something the user watches; the rest after settling or once
nothing is dragged. First case: f-number only computed then.
X: 261124 "f-number from the transmitted beam" (its ~3.5 ms per fast update).
W: OL is much slower on some machines (Rob's Windows PC); nobody reads f/# while dragging.

### 261124 Slow plots fade during a drag, update on release
D: while a lens, the IP or a slider handle is dragged, MTF, ray fan, field curvature are faded
(40%) and not recomputed; recomputed on release. f-number keeps its last value.
X: pilot slow path's "after changes settle" (drags only; others still wait SLOW_PLOT_DELAY_MS);
hiding f/# in "Responsiveness first".
W: a pause mid-drag triggered the slow plots -> stutter on slow machines.

### 261124 Fields replace the beam sliders (#7)
D: a list of flds (diameter, angle, vergence, offset, wavelength, colour) edited live. Beam
sliders and "Reset beam" removed. Spot and SV show every fld; through-focus, MTF, ray fan,
field curvature, f-number, autofocus use the selected fld.
W: sliders were a one-beam prototype; Rob chose one way of setting a beam.
N: the fld window is now the in-window `FieldEditor` (#70).

### 261124 SV fits the design (#17)
D: SV and report keep 0-450 mm x ±32 mm if the design fits, else reach 10% beyond IP (and above
the tallest lens). Refit after each update, never during a drag.
W: fixed axes cut off long systems (SMOD4.5, 760 mm). Fitting to rays rejected: they diverge
without limit after the last lens.

### 261128 Rays 1 px wide; 3-51 drawn per field (#84)
D: ray pen 1.3 -> 1.0 px; highlighted rays stay 3 px but aliased. `OS.rays_per_field`, odd, 3-51,
default 5. Rob agreed.
W: painting, not tracing, limits ray count: 12 lenses x 9 flds, 51 rays: 254 ms to paint at 1.3 px,
under 11 ms now (offscreen, M-series Mac; 1x and 2x scale).

### 261128 Rays aliased during changes, antialiased 1.3 px once settled (#84)
D: Rob asked for aliased rays during interaction and 1.3 px antialiased ones after.
X: 261128 "Rays 1 px wide; 3-51 drawn per field" (ray width and highlight; the range stands).
W: keeps the old look at rest; painting stays under 12 ms during changes (12 lenses x 9 flds).

### 261128 At most 31 rays per field; above 50 in total, settled rays are 1 px (#84)
D: `MAX_RAYS_PER_FIELD` 31. `MAX_SMOOTH_THICK_RAYS` 50 (fields x rays). Rob's choice.
W: more rays only clutter the drawing. Antialiasing 459 rays at 1.3 px took 0.25-0.8 s per
repaint, which later repaints (hover) would repeat.
X: the 3-51 range of 261128 "Rays 1 px wide; 3-51 drawn per field".

### 261128 Up to 15 rays are always antialiased (#84)
D: `MAX_ALWAYS_SMOOTH_RAYS` 15 (fields x rays), during changes too. Rob's choice.
W: no change of look in simple designs; a frame stays near 25 ms in a 2500 px window at 2x (M-series
Mac, offscreen; slow Windows PC not measured). Counted in total: paint time follows it, not rays/fld.

### 261128 A catalogue lens is placed once, then back to Move
D: after placing a catalogue lens the tool goes back to Move with it selected. (The paraxial
lens tool stayed active until 261209, when Rob made it the same: empty context bar while the
ghost follows the pointer, the lens's settings once placed.)
W: the next ghost, snapped beside the new lens, looked like a second lens placed by mistake.
Keeping the browser open with no ghost rejected.
X: #70's add tools staying active until another tool.

### 261128 Every drop-down opens with the selected entry on top
D: all drop-downs are `CurrentFirstComboBox`; the other entries keep their usual order. A test
refuses a plain `QComboBox`. Rob's rule.
W: otherwise the highlight jumps as the list opens. A rule for the context bar only was my too
narrow reading.

### 261129 Panels for the field sweeps; collimation in the status bar (#39, #44, #45, #46)
D: footprint, RMS against field and back aperture are plot tabs, computed on the slow path only
while shown; the collimated output readout shows in the status bar only while collimated.
X: "No GUI panel at this stage" in 261129 "Field sweeps" (analyses.md). Rob chose panels.

### 261129 A collimated output takes the place of the image readouts in the status bar (#39)
D: while collimated, the status bar swaps RMS, magnification, EFL, BFL, f/# and Airy radius for
divergence, diameter and angular magnification; measured when nothing is dragged, as f/# is.
X: the status bar part of 261129 "Panels for the field sweeps" (a second readout beside them).
W: the second readout filled the status bar. Rob chose this over a box on the SV or a tag.

### 261129 Vintage look: sepia inks and round icons
D: warm paper + sepia ink; colours named in `palette` and filled into the style sheet; tool and
context-bar icons are medallions drawn in code, lettering serif; palette 68 px.
W: must not look like a vanilla Qt app or other optical software (Rob). No circular context
menu yet. N: details open, e.g. bar height (52 px, Rob's notes ask for the palette's width).

### 261130 Choosing a named design switches Lock focus off if it would move the image (#81)
D: only then; the design shows as it was kept, with a message. Rob's choice.
W: refocusing hid a deliberately defocused design and Update would have overwritten its image
plane. Keeping the lock on and ignoring the image plane when comparing designs rejected.

### 261130 Lock focus comes back after a named design switched it off (#81)
D: at the next chosen design whose image plane it would not move, unless the button was used in
between. Rob's choice.
X: adds to 261130 "Choosing a named design switches Lock focus off if it would move the image".
W: leaving it off meant turning it on by hand each time; the status message was easy to miss.

### 261201 f-number and collimation on the slow path (#13)
D: computed once changes settle, with the focus notice, which needs the collimation; before, on
every change that was no drag. The stop check stays on the fast path.
W: spin-box auto-repeat paid for them at every tick. Counting auto-repeat as a drag rejected
(Rob). The stop check names an element, which a change may remove before it is refreshed.
X: 261124 "Responsiveness first" (f-number computed at once when nothing is dragged).

### 261202 Windows and immersion share the Lens button (#187)
D: the Lens button holds three tools (catalogue lens, window, immersion), chosen by its
right-click menu, each with its own icon and corner triangle. Media are drawn as a wash in
their gap, following the lens faces; the Immersion tool stays active; a filled gap can be
selected with Move and edited in the context bar. Rob asked for the menu and the context bar.
W: three more buttons would crowd the palette; a medium is set per gap, not placed.

### 261202 A medium is removed with Delete, not by choosing Air (#187)
D: neither the bar's drop-down nor the gap menu offers Air; select the gap with Move, then
Delete. Rob's choice.
W: choosing Air made the medium vanish, and with it the selection: surprising, and unlike
removing anything else.

### 261202 A narrow context bar gives way in a set order (#128)
D: title elided, then hidden; then the design controls collapse to one button with a menu
(Update included); catalogue range sliders 10 px shorter. Tool settings and focus lock stay.
W: Rob chose this over a separate design strip (costs plot height) or an always-compact button.

### 261202 The image radius shows only while the image plane is selected (#191)
D: click the image (line, curve or caption) with Move: the context bar then has "Image R".
It is no longer beside Lock focus whatever the tool. Rob's choice.
W: a permanent box was unexpected, and pushed Lock focus into the overflow at 1150 px (#128).

### 261203 One look for the context bar's controls (visual_design notes)
D: number boxes and drop-downs 22 px (was 28), text right-aligned, arrows inside the border;
a label 3 px from its control, groups 12 px apart; all built with `g.bar_controls`. Serif kept
for now. Bench viewer: rules, alternate rows, red cross for Delete. Rob's choices.
W: the bar looked uneven (heights, alignment, labels nearer the wrong box, clipped arrows).

### 261203 Folded side view: to look at only, from the View menu (#156)
D: View > Folded side view shows a read-only folded drawing in the SV's place; editing tools
switch back to the straight view. No dragging, labels or markers on the folded legs. Rob's choice.
W: #156 as written (editing along each leg) was L in the hot SV for little gain; the 3D view
already shows the layout. Editing in it can be added later if needed.

### 261203 The iPython prompt runs in its own process (#227)
D: qtconsole over an ipykernel in a second process, both now core dependencies; rc is a connected
`Bench` over a private `AgentLink`. Rob agreed.
W: a kernel inside the window's process would freeze the window during a loop, with no way to
interrupt it.

### 261204 "Footprint diagram" tab beside the other plots; "Footprint" renamed "Field of view" (#238)
D: the diagram is the third tab of `MW.mtf_tabs` (after MTF and ray fan, so `setCurrentIndex(1)` is
still the ray fan); the old image-plane "Footprint" tab is "Field of view". The tab bar now scrolls
at narrow widths (6 tabs). Right-click "Back aperture" and its tab are unchanged.
W: Rob: footprint plots "not hidden via right click". Where plots belong is still open (#230).

### 261204 A design switch keeps the selected fld and the panels' choices (#247)
D: choosing a named design carries the selected fld over by angle/height (then number, then 0), in
`named_designs.design_for_bench`. Tabs, footprint surface (by key, default if absent), plot options kept.
Reset: element selection and placement (design-specific), focus-rays zoom (reset on every redraw anyway).
W: the selection lives in `OpticalState`, so each design brought its own, usually 0 (comparing designs at
an off-axis fld was impossible). N: opening a project file still takes the file's saved selection.

### 261204 The f-number tooltip is one short line (#248)
D: `plot_geometry.F_NUMBER_HELP` (status bar tooltip, report chip hover) is one line pointing to the docs; the
full explanation (Zemax comparison, clipped beams) is the `SystemSummary.f_number` docstring and a warning box
in the user docs. W: Rob: a four-line tooltip is not appropriate. X: the long text of #5 (261204).

### 261204 The evaluation plane's controls sit in a row above the plots (#245)
D: "Evaluation plane" box, z box and "Nearest focus" in a slim row above the bottom tabs; the EP a dashed
indigo line on the SV, draggable, snapping to focal points and foci; every follow plot captioned. While the EP
is dragged the plots in view (focus tab, middle tab, bottom right) follow live; other drags keep the fast-path rules.
W: the IP's context-bar page shows only while the IP is selected, too hidden for the switch (#245 asked for
"somewhere obvious"). Timing, scan relay (M-series Mac): fast path 5.2 ms coupled, 8.2 ms separate, 16.9 ms
while dragging the EP with MTF and field curvature live.

### 261204 Live plots during an EP drag only within a time budget (#245, review)
D: while the EP is dragged, the plots in view follow it live only if `update_shown_plots` took <=
`LIVE_PLOTS_BUDGET_MS` (40) the last time; else they fade and wait for the release.
W: Strehl against field takes 90-840 ms (scan relay, AC254 objective): recomputed on every drag event it
made the drag stutter. A budget adapts to slow machines; a fixed list of "slow" plots would not.

### 261204 Tolerance reports saved beside the design, named with the time (#252)
D: `<design>_tolerance_YYMMDD_HHMM.html` beside the `.raycrafter` file (start of the run); a design
never saved writes to a temp folder and the status bar says to save it. View > Open saved tolerance
report opens one. Dialog labels say "Max decentre", "Max tilt", "Max gap error".
W: Rob asked for it: reports take minutes, so they are kept and found again by name and date.

### 261204 An Analyse menu; slim boxes slim in dialogs too
D: Analyse (after View): Web report (no shortcut), Tolerance analysis, Saved tolerance reports (a
submenu of this design's, greyed out with none), iPython console. `drop_down` / `number_box` set the
`slim` property; the style sheet gives it the toolbar's 0 px vertical padding anywhere.
W: Rob asked for both. In a dialog the general 4 px padding of a 22 px box clipped descenders (g, µ).

### 261205 GUI tests: no modifier key left held between tests (#251)
D: `tests/test_integration/gui/conftest.py::release_held_modifiers` (autouse) releases Shift/Ctrl/Alt
after each test; `test_isolation.py` runs the bad order. Also fixed two stale tests (f-number
tooltip in test_sweeps, Analyse menu in test_files).
W: `QTest.keyClick(widget, key, modifiers)` leaves the modifiers in `QGuiApplication` state; the
bench-viewer test's `setCurrentItem` then extended the selection (Shift, ExtendedSelection), two
rows selected, Del did nothing. Only after test_undo's Ctrl+Shift+Z. Test-only; no app leak.

### 261205 A refused placement says why (#268)
D: `MainWindow.start_element_placement` refuses a black box (Whitebox part) with no data for a beam
(`c.black_box.check_black_box_wavelengths`): no ghost, the reason in the status bar. A click whose
`insert_elements` raises `ValueError` emits `message_requested` and keeps the ghost.
W: the default beam is 555 nm and boxes cover 750-1070 nm (hidden by "Suits the beams", but shown
under "All coatings"). The ghost came up red (`fits` False: its key-plane build raised) and the click
did nothing; the error was lost. Test: `test_placing.py::test_a_whitebox_part_...`. A project file
with such a box and beam is refused on loading (`ProjectFileError`), as it would stop every trace.

### 261206 A box beside an immersion medium is refused (#270)
D: a black box needs air on both sides (surrogate fitted in air). `check_black_box_media` refuses it
in `insert_elements` (the click keeps the ghost and shows the reason in the status bar),
`set_gap_medium` (`ToolActions.fill_gap` shows it), a drag or "Move to" that would leave the box
beside a filled gap (`SideView.on_element_dragged` asks `moving.box_move_refusal`, which tries the
move on a copy: a swap, or a move past an iris that parts two media), replacing a lens,
deleting the element between a box and a filled gap (`MW.delete_element` shows it; a held
aperture that would leave one stays put), and opening a file or named design (the usual "Open
failed" dialog). Before, every trace raised
and the window silently stopped updating. Tests: `test_black_box_media.py` (unit and GUI).
D: `field_editor._keep_wide_enough` and the fill-factor box set their minimum width to the larger
of the least width and the size hint: with `setMinimumWidth(least)` alone the layout squeezed a
Fixed box 6 px below its hint on Linux when the scan mirror was on (#262 review).

### 261206 A safety net around the update path (#277)
D: `MW.recompute_and_redraw` and `update_slow_plots` catch `Exception` (`g.safety_net.run_guarded`): traceback to the log
(`raycrafter.gui`), last drawing kept, status bar "This design cannot be traced or drawn (...). Undo
(Ctrl+Z) to go back." for 15 s. `g.app.main` also installs a `sys.excepthook` that does the same for any slot.
Specific refusals stay as they were. Tests: `MW.reraise_errors` is True in the GUI `conftest`
(autouse), so the net reports and then re-raises and a bug still fails the test; the hook is never
installed in tests. `test_safety_net.py` sets it False to check the app behaviour.
W: #268 and #270 were silent freezes (Rob agreed the fallback).
N: 261206 review: the excepthook's status text is generic ("Something went wrong (...)"), not the
design wording, as a menu action's bug says nothing of the design; the text says "Edit > Undo" (Cmd+Z on
the Mac, not Ctrl+Z); `_recompute_and_redraw` records the undo step in a `finally`, so a failing
refocus does not make Undo skip a step.

### 261206 Footprint diagram legend and summary never overlap (#238)
D: with 15 fields the report figure's legend ran into the Zemax summary text, and the window's in-plot
legend hid the rays and aperture. Report: summary at the bottom right, legend measured and widened into
columns until clear (`footprint_figures.place_legend`). Window: legend in its own `legend_view` beside the
plot. Tests: `test_footprint_diagram.py` (bounding boxes, 1 to 20 fields) and the GUI file.
N: 261206 review: labels with wavelengths ran off the right of the figure (now smaller fonts are
tried too) and off the fixed 150 px window column (now `fit_legend`); the report figure keeps its
canvas (no `FigureCanvasAgg` swapped in). One colour for many fields is the colour rule, not a bug.

### 261206 The evaluation-plane controls stay put, greyed (#280)
D: the z box and "Nearest focus" button are always in the row and disabled unless "Evaluation plane" is ticked
(was: hidden, so ticking moved the panels). "Nearest focus" text was clipped; it is now an icon-only button, a
red riflescope ring and cross-hairs (open at the centre) with an italic f (`tool_icons.nearest_focus_icon`).
W: Rob (#280).

### 261206 Status bar and report chips follow the evaluation plane (#283)
D: while the EP is separate, the status bar's and the report's RMS, image height and Airy radius are the EP's
(status bar "at EP"; chips "(at the evaluation plane)"); coupled again they are the IP's. The status bar reuses
`evaluated_trace` that `recompute_and_redraw` already makes for the spot panel. First-order readouts unchanged.
W: Rob 261206 ("Yes. Follow. They should switch to image plane when eval closes."), so the numbers beside the
spot panel and `Bench.summary()` agree. Tests: `test_status_at_evaluation_plane.py`.

### 261206 Lenses snap onto the source plane of angled beams (#286)
D: pointer only; the rule is logged in bench.md ("Beams at several angles: the source plane is built on like a scanner"). `PlaneGuide` needed no change: it takes `key_planes.targets`.

### 261206 Lenses snap onto a point source (#300)
D: pointer only; the rule is logged in bench.md ("The source gap's lock holds on an empty bench only where the source plane is placeless"). `PlaneGuide` needed no change: it takes `key_planes.targets`.

### 261206 Elements are made draggable only through `ElementGraphics.set_movable` (#287)
D: never `region.setMovable`: pyqtgraph's `LinearRegionItem.setMovable` also makes its two edge lines movable, and
those show a red hover line on either side of the element and take its clicks.
W: after any placement ended, a paraxial lens showed two pale red lines on mouse-over and could not be clicked.
Test: `test_side_view.py::test_clicking_a_paraxial_lens_after_placing_one_opens_its_editor`.

### 261206 Footprint diagram tab no longer squeezes the side view away (#288); Help link (#291)
D: the panel's wrapped summary made it height-for-width, and its plot and legend asked ~480 px, so the
window's bottom row took nearly all the height (SV 19 px at 1436x754). Both views now ignore their
vertical size hint. Test: `test_footprint_diagram.py` (every middle tab keeps SV's height).
D: Help > "Comparison with Zemax (web)" opens `about_dialog.EVALUATION_URL` (the evaluation page).

### 261206 Field curvature axis in um, range follows the data (#290)
D: `style_plot` switches off pyqtgraph's SI-prefix rescaling for every plot (the per-panel copies are gone). Field
curvature plots um below 1 mm of shift, else mm (`plot_geometry.field_curvature_axis`): symmetric, 20% beyond the data,
at least +-5 um. The HTML report's field curvature figure and chart use the same helper (Rob, 261206).
W: the plot showed "(mm) (x0.001)" on a fixed +-0.5 mm minimum range, so a well corrected design's curves looked flat.

### 261206 The glass readout and dialog with a black box (#289)
D: the button reads "Transmission - (black box)   GDD 4,908 fs²" (GDD from the surrogate, analyses.md), its tooltip the reasons of whichever number is "-". The dialog lists each lens's GDD with "-" for transmission and the reason under its heading; `glass_report` leaves out the card without numbers (and its tile; dev rule of 261206), lists the box in the GDD table and puts the wavelength range in the notes. Tests: `test_black_box_readouts`, `test_black_box_gdd`.
W: the button gave "-" for both while the reason sat only in the dialog's heading, and the glass path refused the whole design.

### 261206 A black box with a measured transmission in the glass readout (#289)
D: with the Cousa the button reads "Transmission 86 %   GDD ..." and its tooltip adds "Cousa: 86 % (measured at 910 nm, ..., flat over 800-1300 nm assumed)"; the dialog has a row for the box; the report card and `get_transmission` (`black_boxes`) carry the source. See analyses.md.

### 261206 No evaluation-plane text on the plots; plots never clip (#297)
D: the blue "at the evaluation plane, z = .." caption on the plots is gone (`EvaluationCaptions` removed). The ticked "Evaluation plane" row above them and "at EP" in the status bar (#283) say the readouts follow it. The MTF panel's unavailable reason is a tooltip with a short title ("No MTF (hover for why)"), as field curvature's. `style_plot` leaves `PLOT_RIGHT_GAP_PX` right of every plot (the last tick label, e.g. "8", was half cut) and `TitleWidthCap` stops a long title widening the plot past its panel. Tests: `test_plot_clipping`, `test_evaluation_plane`.
W: Rob's call (#297). The long MTF title made the plot wider than the panel, so the legend text (at the right) was out of view.

### 261208 The tissue phantom is edited in a tab of the Field tool's panel (2p_tissue_phantom #71)
D: Rob asked for it "as an option in the fields" with a drawing beside it. The panel became tabs, "Fields" (as before)
and "Tissue phantom": the field editor has no room for ten more rows at 1150 px. A box turns it on (off by default);
edits use the agent tools' OM calls, so undo, unsaved changes and named designs need nothing new. Warnings one line
each (tooltip whole) so the panel never grows. W: a separate window or a context-bar page would hide it from "the fields".

### 261208 The aberrations panel is docked beside the side view; ticking changes only the lens (#323)
D: the paraxial lens's aberrations moved from a drop-down under the context bar to a panel at the
right of SV, open until closed (`aberration_settings`, `aberration_actions`). Ticking the box, placing
or editing changes only the lens's terms; only "Fill this lens" fits the beams (and `fill=True` in
`Bench`/agent tools, now default False). Tooltips a few words; explanation in the docs.
W: Rob (261208): the drop-down closed on every click outside it, ticking moved the bench (it made the
lens the stop and refilled the beams), long tooltips, text cut off. X: 261208 Fit the beams to the
aberrated lens (#323) (optics.md), for when the fit happens.

### 261208 The aberrations panel is in waves only; its line gives the field in degrees (#323)
D: the panel's S I-V (mm) column is gone (it restated the five sliders in Zemax's units); the sliders
take its width. `brief_scale_note`: "Beam fills N % of the lens", "Largest field X.X° (full field Y°)",
or both in one line; no field while every field is on the axis (the analysis then takes its own 10°).
The side view's role tags step below a plane's caption they would cover (`RoleMarkers._overlap_px`).
W: Rob (261208) asked what "Sums (mm)" meant and said it took a lot of space; orchestrator review:
"field 434 % of full" read badly, and "stop" sat on "source" when both were at one z.

### 261208 Review: the panel no longer opens on a click; tidy Seidel tables (#323)
D: selecting a lens with aberrations no longer opens the panel; deleting the shown lens shows none
(it used to show the lens that took its index); New/Open forget it. The report's Seidel tables are
`seidel-table`: fixed layout, equal right-aligned term columns; waves with 4 decimals, never -0.
W: review (261208): opening on the mouse press narrowed SV under the pointer as a drag started, and
reopened a panel the user had closed; the waves table's columns sat at uneven x.

### 261209 Aberrations panel one row shorter for a 13-inch screen (#323)
D: the lens-name line is gone (the box says aberrated or paraxial; the name is the panel's tooltip). Full field and
wavelength moved into the header row; "Fill this lens" sits in the Petzval row, "Petzval" beside its value. The panel
needs 202 px, was 226: it stops scrolling at a window height of ~680 px, was ~740.
W: Rob's call: the panel scrolled on a 13-inch MacBook. The note line keeps its own row, as it can be ~280 px long.

### 261209 The tissue phantom is an option of the Light drop-down, not a tab (2p_tissue_phantom #71)
D: Rob: a tab is misleading. "Light" has a third entry, "Tissue phantom (beta)"; choosing it puts the phantom
(preset) under the design and makes the fields object points (the phantom's light needs them: `c.collection`), as
one undo step; beams or object points clear it. The tick box is gone, and the field list and settings are hidden
while it is chosen. X: 261208 The tissue phantom is edited in a tab of the Field tool's panel.
W: it is another kind of light. Open (Rob decides): the tool is still called "Fields"; object heights and NAs
cannot be edited while the phantom is chosen (choosing object points clears it; undo brings it back); no
memory of the last phantom's values.

### 261209 Field editor: room kept for what comes and goes; taller drop-downs and boxes (Rob)
D: the profile drop-down and the fill factor keep their room while hidden (`_keep_room`: `setRetainSizeWhenHidden`),
so a Gaussian profile or object points move and resize nothing. "Fill N % of the stop" moved from the values to the
settings, under "Fields fill the stop", in the row the scan mirror's first box has (the two are never both on).
The "Light"/profile drop-downs are `COMBO_HEIGHT_PX` (32) high, every number box `SPIN_BOX_HEIGHT_PX` (26). The phantom
page's vertical policy is Ignored, so its height is not in the stack's least. Least height of the editor 398 px
(412 before). CLAUDE.md: "A control appearing or disappearing moves nothing else". Test: `test_fields`
(`test_a_gaussian_profile_brings_its_fill_in_and_moves_nothing`).
W: Rob (261209): text cut at the bottom of the drop-downs, boxes tight around their digits, and the panel
reconfigured whenever "fill =" came or went (its width was only reserved while it showed).

### 261209 Field editor number boxes drawn by the style sheet on macOS (Rob)
D: `_size_box` marks its boxes `sized` (styled in `gui.style` as the aberrations panel's) and lays them out by their own outline (`WA_LayoutUsesWidgetRect`, also on the sliders' tracks); settings rows 6 px apart.
W: the native macOS box is ~21 px and was cut off at 26 px, text off-centre (Rob's screenshot; offscreen renders did not show it). Measured natively: the editor's least height fell from 445 px to 394, inside the 438 it gets at the default size.

### 261209 The light guide and the phantom are kept when switched away from (Rob)
D: the field editor keeps the guide and its profile (`guide_set_aside`), the phantom editor the phantom and emitter (`set_aside`), when another light is chosen, and puts them back when theirs is chosen again; for the session only (not in the file, not for scripts). The footprint diagram traces 3x the back aperture's rays (`footprint_diagram.FOOTPRINT_RAYS`).
W: Rob: switching to beams and back lost what he had typed. Kept in the window, not in `OpticalState`: it is the window's memory of a choice, not part of the design, and needs no file format change before his demo.

### 261209 The phantom's light is computed live in a thread (demo)
D: `g.phantom_results` runs the phantom Monte Carlo on every settled change in a daemon `threading.Thread` (as
`update_notice`), quick pass then full; the status bar's "Light delivered" shows the image-plane share while there
is a phantom; the table sits under the sketch, which gives up the height.
W: Rob changed l_s and nothing changed. A thread, not `ct.tool_process`, so the core's kept Stage A is shared.
Beside the form the table squeezed the boxes at 1150x750. The GIL costs the UI pauses of up to ~0.1-0.3 s at l_s 30.
### 261209 Phantom density images computed on a thread, log scale
D: the phantom's photons in the Footprint diagram and Detector tabs (`g.phantom_density`) are traced on a plain thread
(`PhantomJob`, latest request only, "tracing its photons…" meanwhile, the old picture kept), on the slow path only; drawn as
a log-scale density over 3 decades with inferno reversed (faint = pale on PAPER, densest dark), aperture/detector outline
over a pale band. W: 0.1-4 s per run (l_s 1000-30 um); a ballistic core and the scattered halo differ by decades, so linear
hides the halo. Bins ~sqrt(n)/2: a few photons each where the light is.

### 261209 Scattered light worked out in a thread, not a worker process (demo)
D: `g.scattered_light` runs `c.scattered_paths` in a `threading.Thread` on a copy of the OS, newest result only; drawn under the ballistic rays.
W: 0.1-4 s (l_s 1000 to 30 um) is too slow for the slow path; a worker process (`agent_link`) would not share `c.scattered_collection._kept` (Stage A) with the light delivered. Risk: Optiland run in two threads at once (main thread traces meanwhile); not seen in tests. Agent's choice, open to change.

### 261209 Phantom panel: numbers under the sketch, angle histogram out (Rob)
D: the merged demo branches put both the results table and the angle histogram under the sketch; at 1150x750 they did not fit
(overlap). The histogram is removed from the window (`g.scatter_angle_plot` deleted); its data stays in `c.scattered_paths`.
W: Rob: "The histogram can go on the web report potentially."

### 261209 The window fits 1150 px on Linux again (release CI)
D: the field editor's Light row has no extra gaps (it was 484 px, the window 1155 on CI's Linux font); `PhantomSketch` may
shrink to 80 px wide (the phantom page, though hidden, sets the values stack's least width). macOS least width now 1134.
W: v0.0.12's tag CI failed every 1150-px fit test on ubuntu (1155 px). The scattered-light test no longer asserts a run is
still going after settle (at l_s 1000 um it can finish first).

### 261210 Start-up splash screen
D: `g.app.main` creates the `QApplication` first and opens `g.splash.StartupProgress`, so a desktop icon on Windows shows the version and each step (Qt, Optiland, the window, numba compiling) instead of nothing. Every step is still printed. `g.splash` imports no pyqtgraph/numpy (it covers that import).
W: the shortcut runs `pythonw`, with no terminal, and start-up takes seconds (minutes while numba compiles). The picture is a screenshot of the default bench, faded under a card; it is stored at 2x width and drawn at the screen's pixel ratio.
