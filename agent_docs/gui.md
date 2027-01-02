# gui: the PyQt6 + pyqtgraph window

## Scope
`g.*`, `raycrafter.palette` (colours shared with the report), `raycrafter.__main__`.
Tests (#375): gui `test_scanning_mirror` (the Scan box, flds and list).
Tests: unit `test_scaled_slider` `test_compile_notice` `test_splash` `test_view_3d` `test_gui_conventions`
`test_recent_files`; all of
`tests/test_integration/gui/` (fixtures in its `conftest.py`, shared helpers `helpers.py`, one
file per area (on a Mac the pretend screen is 1920 x 1200, `offscreen_screen.json`: Qt's 800 px is too narrow): ipython, placing, gaps, gaps_window, assemblies, fields, lens_browser, side_view, files, undo,
report_3d, black_box_stamp, black_box_reversed, window, apertures, obstructions, instruments, fold_mirrors, windows_media, objective_gui, objective_sketch, detector, drop_downs, stop, key_planes, sweeps, footprint_diagram, focal_rays, field_editor_fit, field_settings, named_designs, teaching, lessons, focus_notice, safety_net, availability, image_surface, tolerancing, update_notice, cad_install, windows_shortcuts, tissue_phantom, scattered_light, wavefront_panels, scan_map_panel, analysis_modes, star_pictures, telescope_tabs, eyepiece_tab, docked_views, return_pass_gui, folded_tags, agent_requests, lost_release, drag_work, bench_zoom). A new GUI test goes in its area's file.

## Layout of the window (MW)
- #454: the illumination editor uses the analysis paper. On wide windows its column spans
  the spare analysis heading row; on small windows it stays below the heading and scrolls.
  Beam/object lists are `field_table.FieldTable` (a list drawn as a table by its
  `FieldRowDelegate`): always five rows high (`TABLE_ROWS`, empty or not, so nothing below
  moves as flds are added), then scroll; values shown to 3 significant figures (`shown`); selected row warm paper and an
  ink rule. The table's values have no box below it (`TABLE_ATTRIBUTES`: boxes kept hidden for
  their limits and the context bar). Values edit in place like a spreadsheet: a click on a value makes it the current
  cell (outlined), typing a number replaces it, a second click/Enter/F2 edits it, left/right
  move it, Tab moves on while editing; the box has no arrows (`#fieldCellEditor` in `style`;
  NoButtons collapses its text field). A click on a value of a selected row keeps the
  selection, and the value goes to every selected row (`OM.set_fields_value`, all or none,
  one undo step). A box opened and left alone sets nothing (Qt commits it regardless; its rounding
  would reach every selected row). With "Fields fill the stop" the table shows the stop's widths or
  NAs (`show_stop_values`, from `FastTrace.stop_values`), greyed. `field_sketch.FieldSketch` is the end view only (side view removed, #454):
  a square plot, one scale for x and y; its half-width is 1.25x the side view's half-height
  (`end_view_extent_mm`, set by `MW` after `fit_to_design`; lenses only, never the beam), held
  during a drag; a beam beyond it is clipped, its handle on the edge; dragging sets x/y offset (beam) or height (object point) through
  the value boxes, drag-finished feeding the slow path/undo. The context bar retains its sliders.
  Columns: beams λ, width, angle, vergence; object points λ, height x, height y, NA. Every
  kind of light has one layout (#454): Light row (with + - λ), the table (a guide's
  wavelengths, styled the same), then a left column (form; values that share a row are in
  `PAIRED_ROWS`: "Offset (mm)" x and y, a guide's "Core Ø (mm)" and NA; number boxes only,
  the context bar has the sliders; then the settings panel: profile + fill, colour, rays,
  stop box, round box) beside the end view
  (`sketch_panel`). A guide's `fibre_sketch` (`fibre_drawing`) sits in the column under its
  core and NA, with a gap before the settings; its caption gives only the half-angle (core and
  NA are in the boxes). `_arrange` shows what the light has (a guide has no stop box; the end view hides for a guide) and spreads object
  points' fewer settings (`OBJECT_ROW_SPACING_PX`). The values' height is their layout's
  (`set_values_height`: no fixed height, which squeezed rows); spare height goes to the
  drawing. Phantom results span the form.

- `illumination`: `SourceButton`, far right of the footer, names the source and opens its editor
  (R too); the source is changed by the editor's "Light" switch.
  Only explicit activation switches via the editor's Light combo. Short windows scroll the form.
- Left: `ToolPalette` (`g.tool_palette`; `Tool` enum), floating over the window's left edge from just inside the context bar to a sliver above the bottom, over the footer (`palette_frame`). Top: `ContextBar` (`g.context_bar`;
  per-tool pages, drawn in the title bar on macOS; `TitleTextHider` alone keeps the system's title text off it, also when Qt replaces the native window, as for the first 3D view: `test_title_text.py`). A page behind the bar's >> is hidden and ignores layout requests, so `_width_of_the_rest` first drops Qt's cached sizes (`_forget_old_size_hints`); a change made while hidden shows at the next resize. The footer (`MW.footer_row`) starts with the Spot/Wavefront split button and
  `MW.lock_focus_button` (a 20 px drawing in a 28 × 22 px button), then the status bar. Both are
  beside the status bar, not in it: a temporary message hides what a status bar holds.
- Top 2/5: SV. Bottom 3/5: three panes (`MW.left_tabs` `middle_tabs` `right_tabs`, of `MW.panes`,
  `g.analysis_modes`) whose tabs the analysis mode chooses (Summary | Rays | Field | Wavefront buttons at the
  left of the EP bar's row); the right pane sits in `MW.bottom_right` (a stack: the right pane, or the active tool's
  panel:
  `FieldEditor` (which holds `PhantomEditor`); switched by `MW.show_in_bottom_right`). The bench
  list or the 3D view can cover the middle and right panes (`docked_views`, #499).
- Status bar: MW.statusBar() returns the status bar in the central column's footer, which runs under the tool palette. `StatusReadouts` (`g.status_readouts`): image plane, then the image's or, while
  the output is collimated, the output's (`collimation_status_texts`), with a tooltip. While the EP is separate, RMS, image height and Airy radius are the EP's (the spot panel's trace, `show_trace(..., evaluated_trace)`; no extra trace) and end "at EP"; EFL, BFL, magnification, f/# stay the whole design's; coupled again they revert (#283). With a light guide: "core image RMS" (its points' on the fast path, the whole core's from `show_settled`), no image height or Airy radius (#331). SV bottom-right: trace and draw times in ms.
- MW delegates menus and tools to helper objects that "carry out X on the window's model":
  `ToolActions`, `FileActions`, `GapOptimiser`, `LensReplacer`, `ReportActions`, `ToleranceActions`, `AgentLink`. `GapsWindow` does so itself.

## Map (one line each; details in module docstrings)
- `main_window`: MW; update path (`recompute_and_redraw` `update_slow_plots`); undo
  (`record_undo_step`). HOT. MW inherits three mixins:
- `window_layout`: `WindowLayout`: MW's widgets, menus and signal connections (`_build_widgets`,
  `_build_menus`, `_connect_signals`), `EDIT_MENU_TITLE`.
- `element_commands`: `ElementCommands`: the element, gap and detector menus
  (`build_element_menu` `build_gap_menu` `build_detector_menu`) and their actions, placement,
  autofocus.
- `analysis_tab_control`: `AnalysisTabControl`: which analysis tabs show and are up to date
  (`update_tab_availability`, `update_shown_plots`), modes and teaching groups, focus guides.
- `side_view_hover`: `SideViewHover`, SV's mixin: what is under the pointer (`element_index_at`,
  `on_hover`), element colours, name tags, `option_key_held`.
- `side_view_placement`: `SideViewPlacement`, SV's mixin: the ghost of a new element
  (`start_placement`, `move_ghost`, `on_scene_clicked`); F turns it round (`turn_ghost`, `c.assemblies.turned_round`,
  as Flip would once placed), and `SV.ghosts_turned` keeps that for later ghosts until `ToolActions.choose_tool`. `ghost_shadow`: `GhostShadow`, the ghost's soft shadow (its silhouette blurred in screen pixels, offset down-right, none inside the ghost itself), so it looks lifted off the bench until placed; about 0.3 ms a move.
- `side_view`: SV: draws elements, rays, SP, IP (`update_view`, `fit_to_design`); drags
  (`on_element_dragged`); ghost placement (`start_placement`, `move_ghost`; a click the model refuses with
  `ValueError` shows the reason and keeps the ghost); clicks and hover
  (`on_scene_clicked`, `on_hover`); `is_dragging`. Edits OM directly while dragging, then emits
  `changed`. HOT. Option (Alt) held over a lens swaps its name tag for the supplier, diameter
  and focal length (`option_key_held`, `element_drawing.lens_label_text`); a named element's tag
  is "name · usual name" (#109); `MW.keyPressEvent`
  redraws the tag on Option press and release.
- `lens_shapes`: `OpeningBlades`: an objective's back aperture or other opening in air (`LensOutline.blades`), 2 px on every
  screen (other pens count device pixels, half as wide on a Retina screen), never dashed. Shapes of lenses, apertures and fold mirrors (`shape_for`), drag handle and the
  black box's stamp (`StampLabel`: its short name, 25% opaque, centred, sized each time the view
  zooms or the box moves, hidden when too small; also in `g.folded_view`; under it `.engraving`, the ray trace showing which side focuses, `c.element_drawing.engraved_trace`);
  selected element's glow (`ElementGraphics`); `Placement` ghost. A mirror (#154) is drawn
  straight: its tilted face at true angle and size, the path carrying on past it. Its drag
  region and picking are a band round z and the neighbourhood of the drawn face
  (`MirrorDragRegion`, `mirror_is_at`), not the plot's height, so a lens behind the face can
  still be grabbed.
- `aperture_settings` (#23): the context bar's page for a selected aperture (`ApertureSettings`): Round / Rectangular, then in
  one slot the diameter (`ApertureSlider`) or "size = w × h". Round -> the square as wide, back -> the circle inside.
- `obstruction_settings` (#374): the context bar's page for an obstruction (`ObstructionSettings`:
  shape drop-down, one slot (`size_slot`, a stack) holding "Ø =" or "size = w × h", "x, y ="
  (centre), "vanes = n × width at angle"). Labels are terse so the page fits the 1150 px bar
  (`test_window` narrow context bar). `ToolActions.__init__` fills the mirror page once, so it is
  never shown with every size box (it pushed the design bar off when chosen after a wide page). Tool `Tool.ADD_OBSTRUCTION` ("B", beside Aperture),
  icon `tool_icons.obstruction_icon`; `ToolActions.on_obstruction_changed`. Side view:
  `lens_shapes.ObstructionShapeOnPlot` (body thick, vanes thin, `reach_mm` set by
  `SideView.refresh_element_colours`); no stop / back aperture entries in `element_menu`.
- `telescope_dialogs.TelescopeDialog` and `telescope_sketch.TelescopeSketch` (#419–422): the
  refractor's live dialog (#420; `REFRACTOR`, with `inputs`: OK/Cancel, `input_values`, the
  prescription table and readouts from `c.refractor.objective`, OK off if it cannot be designed;
  the objective drop-down's data are `c.objective_design` type names, the sketch gets the label),
  opened by `InstrumentActions._input_dialog` for New and Inputs…; the SCT's likewise (#421; `SCT`,
  boxes from `c.sct.KIND`'s specs, drop-down data the choice names, the prescription table
  `_parts_table` and the asphere line; a focus inside the tube in `notice`), and the Hubble's
  (#422; `HUBBLE`, one Mirror drop-down, a two-row table with conic constants and the source line,
  no preview any more). `LIVE_KINDS` maps the sketch's names to kinds. Viewing is the shared
  `eyepiece_control.EyepieceControl` in all three (#419).
- `eyepiece_control.EyepieceControl` (#419): the one eyepiece control of every telescope (in
  `InstrumentDialog` for the Newtonian, in `TelescopeDialog`): eyepiece drop-down (None, the
  generated forms at standard focal lengths with the magnification, "Custom X…" with a focal
  length box in an always-shown row so that it moves nothing), view (focal plane / eyepiece /
  eye: focal plane = no eyepiece, an eyepiece with the focal plane shown brings up the view last
  used), the eyepiece size where the kind has no `barrel`, and a readout (magnification, true
  field, exit pupil, warnings in the warning colour, from `c.eyepieces.readout`). `values` /
  `set_values` are the kind's `eyepiece*` inputs; the dialogs leave those out of their own boxes
  (`InstrumentDialog._own_inputs`). On the context bar, `EyepieceBar` (#459): eyepiece and view
  drop-downs only (a custom eyepiece listed last while it is on), each choice rebuilding at once
  through `rebuild_requested`; custom focal length and barrel stay in the dialog ("Inputs…").
  Tool `ADD_CAGE_CUBE` ("C") opens the optomech drawer (`g.optomech_browser`, see optomech).
  Tests: `test_instrument_previews`.
- `published_instrument_dialog.PublishedInstrumentDialog`: the window for a kind with a `publication` (its
  `validation`: the evaluation design whose page is linked, "Checked against Zemax"): title,
  introduction, paper and link, licence if any, OK and Cancel; as high as its text needs. Instruments lists
  these kinds last, below a divider (`InstrumentActions.introduce`); their inputs are only on the
  context bar. Tests: gui `test_published_instrument_dialog`.
- `instrument_chooser.InstrumentChooser` (#605): the list of a kind with `presets`, with a sketch, key numbers, the paper
  and its check; fixed size, nothing moves with the choice. `InstrumentActions.choose`, `choose_another` ("Systems…").
- `instrument_panel.InstrumentPanel` (`MW.instrument_panel`, in `MW.instrument_drawer`, #605): for a kind with an
  `explorer`: a slider and box per input, readings (`ReadingRow`, room for the widest value so nothing jitters), the
  verdict, and the curve (a `PhantomJob`: threaded, stale ones dropped). `_tell` 15 ms after a change ->
  `InstrumentActions.change_from_panel` (rebuild, one undo step per gesture). The curve before a new gesture is kept,
  dashed; `swept_input` moves the point only. An undo or an agent's edit leaves it open (`InstrumentActions.keeping_panel`). A refusal stands until the next change. The drawer leaves the plots uncovered
  (`CatalogueDrawer(leaves_plots=...)`), and a docked 3D view stands beside it (`DockedViews.make_room`).
  Tests: gui `test_remote_focusing_panel`. The list's dialog (`instrument_chooser`) gives the name over the
  details room for the longest one, so its width does not depend on the choice.
- `instrument_actions` (#377): `InstrumentActions` (`MW.instruments`): the Instruments menu (one entry per
  `c.instruments.KINDS`, `InstrumentDialog` for the inputs, its heading the kind's description or live
  `summary`. The Newtonian uses `newtonian_preview.NewtonianPreview` beside the form for both
  New and Inputs. It draws the folded on-axis cone to the mirror's focus, extends the drawn focuser for
  clarity, places the optional corrector symbol inside its barrel, and shows system values from `c.newtonian.telescope_summary`. An invalid edit
  clears the preview and disables OK. Then a new design holding only the instrument, selected: `FileActions.new_design_with` asks about
  unsaved changes and undo starts from it),
  `show_for` (called first by `ToolActions.on_element_selected`: an instrument's element shows its page),
  Rebuild (`set_instrument_inputs`, one undo step, graphics rebuilt and the element reselected), Detach, and
  the element menu's Detach / Remove (`add_menu_entries`; `build_element_menu` leaves out every editing entry
  for an instrument's element). `instrument_settings`: `InstrumentSettings`, the bar page (name, a box per
  input made for the kind (a choice by its `choice_label`, the drop-down as wide as the longest),
  Rebuild and Detach pills); inputs apply on Rebuild only. Its results are not on the bar (#459): its
  dialog shows them (telescopes their own readouts; a kind with no `summary` a live "Results" list,
  `InstrumentDialog._show_results`), and only the warnings of every instrument go above the side view
  (`InstrumentActions.refresh_results`, MW's slow path, as they depend on the beams, #405; `SV.instrument_caption`). A kind
  with more than `MAX_INPUTS_ON_BAR` inputs (the Newtonian, #369), or `inputs_in_dialog` (the refractor, #420), shows an "Inputs…" pill instead
  (`inputs_requested` -> `InstrumentActions.edit_selected_inputs`: `InstrumentDialog` with its inputs,
  rebuild on OK), a wider title, and Rebuild hidden with its room kept; a telescope also gets
  `EyepieceBar` there (#459).
  Refused edits of its elements reach the status bar (MW's `delete_element`, `set_stop`, `make_assembly`,
  `split_assembly`, `SV.on_element_dragged` catch the guard's `ValueError`).
- `scanner_fill`: `ScannerFillControls` ("Fill [ 100 % ] (pictures) power 93 %" on the scanner page: the beam's width over the first
  scanner's, in per cent; `FillPicture` draws the face as the beam sees it (its true outline, `BeamFill.corners_mm`, #532) with the beam on it (brightness per pixel,
  `ray_image`), `ProfilePicture` beside it the beam's profile across the face (Rob 261221: both, A then B); the group keeps its room when
  hidden; `ScannerActions.on_fill_chosen` sets the selected beam's width). Also last on the mirror page while a plain mirror scans
  (#633, `is_compact`: the power is in the pictures' tooltip; `show_picture_alone` beside a rectangle's two sizes; no room kept there, and hidden where the bar has none: `ContextBar._fit_beam_fill`).
  The beam's width in mm is beside the fill (#635), as the searches ask for it. Numbers: `c.scanners.beam_fill`.
- Check boxes: always `style.check_box(text)`, not `QCheckBox(text)` (macOS cut the last letter; a test checks).
- `scanner_settings` (#451, #487): `ScannerSettings`, the context bar's page for the Scanner tool (`Tool.ADD_SCANNER`,
  "S"): the part's name in bold where a page's title is (`part_label`, read-only: the part is chosen in the
  drawer; no "Scanner" title), an "Orientation" drop-down (Rob 261221; was "Light to") (`rotation_group`: +x/+y/-x/-y = rotation 0/90/180/270,
  `scanner_parts.ROTATIONS_DEG`, named by `element_drawing.mirror_turn_text`; hidden, no room kept (Rob 261224: it left a wide gap), for a whole
  close-coupled pair: `ScannerActions.is_pair_mirror` / `next_is_pair`), the quick scan boxes
  (`scan_settings.QuickScanBoxes`: "Scan +-" and "Angles", off while placing) and, with 2+ scanners, the
  pattern drop-down (`scan_settings.PatternBox`, room kept). No pivot depth (a catalogue part's is the part's), no
  fast-axis control anywhere in the GUI (`scanners.fast_number` and `Bench.set_fast_scanner` stay for scripts).
  `show_part` (placing), `show_scanner` (a placed scanner: the mirror's name). `scanner_actions`:
  `ScannerActions` (`scanner_tool` of `ToolActions`): `start_placement` (ghost = `scanner_parts.make_scanner` for the
  drawer's choice `(part_number, mirror_index)`; a whole pair is an assembly named by the part; the click, snapping
  and refusals are the side view's, as for any assembly: no Bench path of its own), `on_scanner_chosen` (the
  drawer: a new ghost), rotation choices (placing: a new ghost; placed: the unit's first mirror's
  `turn_deg` via `set_mirror`, one undo step, merged by key), `show_selected`; `light_ready` (Rob 261220: the
  Scanner tool, or a mirror's scan, on light that is not beams: an empty bench is switched to beams without asking,
  else `ask_to_switch` asks "Switch to beams" / "Don't place"; declining chooses Move). A selected mirror with a
  `ScannerPart` shows this page (`ToolActions.on_element_selected`, `show_selected_mirror`); other mirrors keep
  `mirror_settings`. A placed pair is split by the element menu's "Split into two scanners" (the assembly split;
  each mirror then turns on its own, names stay). Tests: `test_scanner_tool`.
  Scan patterns (shown in the 3D view): lines and corners = each scanner swept alone through the centre, plus the
  corners of the scan square (cheapest, the default when scanners are first added); lines and outline = those lines
  plus the whole edge of the square; grid = every combination of the angles.
- `scanner_browser` (#487): `ScannerBrowser`, the scanner drawer (`DrawerPage`; `MW.scanner_drawer`, share 0.82, opened
  by the Scanner tool): list by maker (headings) with a `maker_filter` drop-down under it; a pair is a row and
  under it "mirror 1 alone" / "mirror 2 alone" (rows' item = `(part_number, mirror_index or None)`; `chosen`,
  `select`); `scanner_chosen(part_number, mirror_index)`; content = `ScannerPicture` + the specs grid (`spec_rows`).
  `scanner_picture`: `ScannerPicture` (a `PaperPicture` of `optomech_browser`): each mirror face-on (the catalogue
  outline, shaft line) and edge-on (thickness, shaft depth), width/length/thickness dimension lines, one scale;
  `drawing_layout` is the pure geometry (pixels from the part and the picture's size; tests read it).
- `mirror_settings`: the context bar's page for a mirror (`MirrorSettings`: shape drop-down, which
  never offers POLYGON or ELLIPSE_FREE (`READ_ONLY_SHAPES`, #451): such a mirror shows its size in
  `outline_label`, in the drop-down's own slot (`shape_slot`), and also offers the curved faces Sphere / Parabola / Other conic (#373; `face_of`), the sizes of that
  shape, then one slot (`face_settings`, a stack) holding either angle of incidence, direction the
  light turns, free angle, or a curved mirror's R (+ concave) and K, or a catalogue off-axis parabola's (#481: no
  OAP face is offered; its part number shows in `outline_label`, in the drop-down's slot, its RFL and theta as
  labels, the diameter box disabled not hidden, and the turn and a "Flip orientation" button, which swaps the side of the true focus (`collimates`, #495), stay editable; an on-axis catalogue mirror, #534: its part number there too, diameter, R and K disabled); the slot keeps its width, so
  the face changes nothing else's place), then, for a flat mirror, the "Scan +-" check box (makes it
  scan, #375) with the range, and the number of "Angles" (`scan_settings.QuickScanBoxes(with_scans_box=True)`;
  the boxes are greyed out while it stands still). The page is at the 1150 px limit (`test_window`'s narrow-bar
  test): the scan pattern is not on this page (the scanner page; scripts: `set_scan_pattern`). A plain scanning
  mirror's pivot is fixed at `c.scanners.PLAIN_PIVOT_DEPTH_MM` (0.5 mm; Rob 261221: a part for trying ideas;
  scripts may still set it, `Bench.set_mirror_scan`); limits are
  `c.fold_mirrors`' and `c.scanners`' (never repeat them). The direction drop-down names where the light goes
  after the mirror: "+x", "+y", "-x", "-y" (`element_drawing.TURN_DIRECTIONS`) or "Other" (the angle box). The field list names a scan field
  "Field 1: x=-10.00°, y=0.00°" (`field_names.field_title`, as the context bar and the plot titles do); + and - are off while scanners make the flds. Shown for the Mirror tool and for a selected mirror;
  `ToolActions.on_mirror_changed` applies it (a refusal goes to the status bar), and a run of
  edits of one box is one undo step. A mirror has no permanent tag in the side view (the hover
  tag names it; View > Folded side view draws it folded). The element menu
  leaves out Flip, stop and back aperture for a mirror, which it refuses.
- `view_buttons` (#498): `ViewButtons` (`MW.view_buttons`), over the stack of the SV and the folded
  view, bottom-right of the data area: the y/z pill (anchored, never moves)
  and, to its left, "Fold"/"Unfold" (shown only while View > Folded side view is enabled, i.e. with
  a fold mirror; it toggles the same `FoldedViewSwitch.action`). Between them one pill that never moves: "1:1" while the whole bench is
  shown, "Fit" while zoomed in or at 1:1 (`bench_zoom`); greyed "1:1" over the folded view. `refresh` runs
  after `folded.update`. `InstrumentKind.opens_folded` (SCT, Newtonian, Hubble) makes
  `InstrumentActions.add` call `folded.show_folded()`.
- `folded_tags` (#588): `FoldedTags` (tags "image", "return mirror") and `MirrorBack` (hatching), drawn by `folded_view`.
- `folded_view`: View > Folded side view (#156; the action is made in `FoldedViewSwitch.__init__`). `FoldedViewSwitch` (`MW.folded`) holds the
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
- `window_settings`: the context bar's page for a window (`WindowSettings`: shape (signs "Ø", "▭") and
  size (one slot, #23), thickness, material, coating; `window_settings_of`, `changed_window_settings`: a diameter and a
  width and height replace each other). As wide as the bar allows at 1150 px, so terse. Shown for the Window tool and for a
  selected window; `ToolActions.on_window_changed` applies it like a mirror's (refusal to the
  status bar, the bar then shows the window as it is). `material_choice`: `MaterialChoice`,
  the material drop-down with "Custom (n, V)" boxes (index, Abbe number, d or e line) shared
  by windows and media. It emits `custom_shown` before the boxes appear and after they go: showing one lays the whole bar out at once, so what makes room for them (its drop-down, the cube's coating box) is narrowed first, or the page passes behind >> and its drop-down loses the keyboard's focus (#640).
- Beam splitter cube (#592): `Tool.ADD_BEAM_SPLITTER_CUBE` in the wave plates' button's menu (`POLARISATION_FAMILY`; no key), `cube_actions`
  (`CubeActions`: ghost, page, edits; a cube of the way back shows and edits the first pass's), `cube_settings`
  (`CubeSettings`: size, split or polarising with its share or Tp and Rs in one slot, "in" and "back" straight or turned, "to" which side (greyed if never turned), glass, coating). Tests: gui `test_beam_splitter_cube_gui`.
- Wave plates and polarisers (#592): a button under Window that the cube shares, `POLARISATION_FAMILY` (the plates alone: `PLATE_TOOLS`; `Tool.ADD_HALF_WAVE_PLATE`, `ADD_QUARTER_WAVE_PLATE` (shown at start, `SHOWN_AT_START`), `ADD_POLARISER`; no keys; `POLARISATION_KINDS` gives the kind each adds; another kind chosen in the bar while placing changes the tool too), `polarisation_actions`
  (`PolarisationActions`: as `CubeActions`; a new wave plate is for the selected fld's wavelength until the user gives one), `polarisation_settings`
  (`PolarisationPlateSettings`). An angle without front or back (axis, linear light) is a `bar_controls.DirectionBox`: Qt's wrapping stuck at 0. On Linux the window is never narrower than the bar's page + 21 px (macOS does not count the page), and text is wider: hence `MaterialChoice(compact=True)` (the window's page too) and the narrower coating box beside a custom glass; the pages stay below 1015 px on a Mac.
  Catalogue parts: `polarisation_parts_browser` (`PolarisationPartsBrowser`, `DrawerPage`; `MW.polarisation_drawer`) opens with these tools and the cube's; "Custom" (default) = the bar's settings. `chosen_part()` is read by
  `polarisation_actions._next_plate` and `cube_actions._next_elements`; the bar's controls the maker decides are greyed. `specs_table` (`SpecsTable`) shows a part's figures, here and in the scanner drawer.
  How the light starts: `source_polarisation_row` (`SourcePolarisationRow`), under the beam profile in the field editor's settings.
  What becomes of it: "Polarisation 94.5% left" ("left", or it reads as a degree of polarisation; with its range if uncertain) in `glass_readout` (its own readout beside "Glass/coatings"; `refresh` is slow path, `refresh_polarisation` runs at every change but a drag's, as no ray is traced: an arrow held down keeps the slow path waiting) and `polarisation_table`
  (`PolarisationTable`) in `glass_dialog`; neither shows for a design with nothing polarised; both do without any glass.
  Light on the detector: `collection_readout` (`CollectionReadout`) says "On the detector 77%" ("At the image" without one) for beams (`c.light_on_target`, `says_something`), "Light delivered" for object points; `refresh` traces (slow path),
  `refresh_polarisation` does not and runs beside the glass readout's. Its breakdown: `LightDeliveredDialog.show_target`. `source_power_row` (`SourcePowerRow`): the power, under the polarisation; 0 = not given. The detector panel's title is of rays alone.
  Light leaving a cube the other way: `cube_ways_marks` (`CubeWaysMarks`, one item in screen pixels on the SV and the folded view; View menu, `CUBE_WAYS_TEXT`, `SHOWN_KEY`) draws `c.cube_ways` (report3d.md) at every redraw;
  words go where they cover least (`_beside`, `_place_label`) or are left out, gap labels counted: after `gap_dimensions.place` call `cube_ways.place`; "back 25%" in the folded view, where one cube has both passes. Tests: gui `test_cube_ways_gui`. Tests: gui `test_polarisation_gui`.
- `lens_turn_settings` (#365, #403): the context bar's page for a selected cylindrical or
  rectangular lens (`LensTurnSettings`: "turned =" drop-down of 0°/90°, and "power in y/x");
  `ToolActions.on_lens_rotation_changed` -> OM `set_lens_rotation` (one undo step per choice). With
  any cylinder the status bar shows "EFL y=.. x=..", "BFL y=.. x=.." (x as last settled,
  `compute_section_summaries`), the magnification and each section's f-number marked "(y)"/"(x)".
- `plate_tilt_settings` (#425): `PlateTiltSettings` ("tilt =" box to ±60°, then an x/y drop-down for its axis).
  On the window page for a selected window (`WindowSettings.tilt`, room kept while hidden, as a new
  window is placed straight) and on its own page ("Plate", `show_plate_tilt_page`) for another
  flat plate (an imported dichroic). A rectangular flat plate (#438) has a second one beside the turn on
  the lens-turn page (`rectangle_tilt_settings`, room kept while hidden). `ToolActions.on_plate_tilt_changed` -> OM `set_plate_tilt`
  (a run of steps is one undo step; a refusal goes to the status bar). Side view: `lens_shapes`
  draws `LensOutline.faint_lines` dashed (`FAINT_LINE_ALPHA`).
- `lens_coating_settings` (#316): `LensCoatingSettings` ("coating =" drop-down; the MgF2 design wavelength
  or fixed reflectance box in one place whose room is kept). Three of them
  (`ContextBar.all_lens_coating_settings`): on its own page (`show_lens_coating_page`), the plate-tilt page and
  the lens-turn page; shown only where `c.lens_coating.coating_problem` is None. `lens_coating_actions`:
  `LensCoatingActions` (`ToolActions.lens_coating`): `set_coating` records an undo step and traces nothing;
  `refresh_light` (timer) updates the glass and light readouts and the live report. Lens menu: "Use coating for
  whole assembly". An instrument's page has none (Bench/MCP only). Tests `test_lens_coating_gui`.
- `collar_settings` / `collar_actions`: the context bar's page for an objective with a correction collar
  (`show_collar_page`): cover glass, gap, "Set for this bench" (`c.correction_collar`). A run of steps is one undo step.
  `lens_shapes` draws its lenses inside its housing (`BoxShell.is_cut_open`). Tests: gui `test_collar_gui`.
- `objective_panel` (#355, #587): `ObjectivePanel` (a `DrawerPage` with no list), the datasheet
  objective's drawer (`MW.objective_drawer`, a `CatalogueDrawer` at `DRAWER_SHARE`): every value and
  limit (f, NA, WD, medium and index, back aperture size and distance, field limit: a front aperture or
  a fall-off table, each in the same room) and the diagram beside them. A size of 0 is "not given"
  (None). A number is drawn while typed (`_draw_typed`) and applied when finished; a refused one stays
  in its box with the reason below and is tried again with the next change (`pending`), the
  objective and diagram staying as they were. `objective_sketch`: `ObjectiveSketch`, the diagram, from the
  `AplanaticObjective` itself (its geometry and its own `trace`): `objective_drawing` lays out the
  section (one scale; what is not to it is in `not_to_scale` and named in the diagram), `field_curve`
  the light collected across the field when there is a field limit, plotted on its side about the
  section's axis (on a scale of its own, as tall for any field).
  `objective_actions`: `ObjectiveActions`
  (`ToolActions.objectives`): the tool (`ADD_OBJECTIVE`, key O, a button of its own under the paraxial
  lens), the drawer opening for a selected objective (`follow_selection`), kept up to date on each
  redraw (`show_selected`), and the selection kept over an undo or an agent's edit
  (`keeping_selection`, round `MW.show_new_design`'s rebuild, by `element_id`). The bar is empty meanwhile.
  The diagram measures its text: no serif is shipped, so Linux may draw it in the much wider DejaVu Serif,
  which `test_objective_sketch` tries too. Tests `test_objective_gui`, `test_objective_sketch`. The objective's body is
  drawn out in front of its z, so picking, the drag region, the hover tag and the ghost's tag use
  `lens_shapes.drawn_extent_z`, not `z..back_z` (`ElementGraphics.front_offset_mm` keeps a drag
  moving the principal plane). Flip (F) turns it, and a
  ghost faces the way it will stand where it is held (`SideViewPlacement._face_objective`, `ghost_turned` to the drawer, whose
  diagram is mirrored by `show_side`, #648): `ObjectiveShape.start_z`/`end_z` are its ends along the light. It is not an ideal thin lens (`is_ideal_thin_lens`): no
  Aberrations panel, no Replace/Plossl/user-part/Aperture stop/Flip in its menu.
- `medium_settings`: the context bar's page for an immersion medium (`MediumSettings`): the
  Immersion tool's next medium ("Fill with"), or a selected gap's ("Gap medium"). Air is not
  offered (`FILLING_MEDIA`), nor the catalogue glasses: a gap that holds one shows it in an added row
  (`MaterialChoice._add_guest`, #200). Delete empties a selected gap (`MW.delete_under_pointer` ->
  `ToolActions.remove_selected_medium`), as other things are removed.
- `medium_graphics`: `MediumGraphics` (`SV.media`): each filled gap washed in its colour
  (`c.element_drawing.medium_regions`, behind lenses and rays; ~0.05 ms per update); with the
  Immersion tool the gap under the pointer is outlined and a click emits `gap_clicked`; with
  Move a click in a filled gap selects it (`medium_selected`). Right-clicking a gap anywhere
  opens the gap menu, which has a "Medium" submenu (`ToolActions.add_medium_menu`).
- `tag_labels`: the SV's rounded tags: element name tag, and plane captions (source, object,
  image) that stop at the plot edge (`PlaneLabel`). A caption rests with a see-through box just above its line, under
  the rays; `SV.update_plane_labels_hover` brings it forward while its line or itself is hovered (#537).
- `lost_release` (#519): `mouse_button_is_down`, `release_line`, `forget_scene_drag`. `MW.is_dragging` ends a drag with
  no mouse button down (a dialog or menu that opens mid-drag keeps the release from the widget) by `end_drag` of
  what holds it, which reports the drag finished as a release does. GUI tests simulate drags without a button:
  conftest's `simulated_drags_are_held` counts one as down. pyqtgraph drops a mouse move within 10 ms of the
  last (`mouseRateLimit`): a test whose drag is one movement sets it to 0 (`test_lock_focus_drag`, #640).
- `mirror_graphics`: each scanning mirror's face faint at the ends of
  its scan (`MirrorGraphics`; `mirror_swing_outlines_mm`, #388; its face at rest is `lens_shapes`'). The folded view
  draws the same as the mirror's `thin_lines` ("swing", faint).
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
  "Sagittal R", "Bowl" (keeps them equal; ticked on selection if they are) and "Conic" (greyed unless
  a bowl, #195). 0 = "flat"; "+ aspheric" names terms from a file or script (no editor; a new radius keeps
  them and the conic, flat or a toroid drops them);
  `ImageRadiusSpinBox.stepBy` steps the curvature, stopping at flat. Also "Clear radius"
  (`ImageApertureSpinBox`, 0 = "none"; `set_aperture`, #225) and the bars at its edge on the SV
  (`SideImageSurface.opening`). The field editor shows a beam's vignetting factors read only
  (`FieldEditor.show_vignetting`, #222).
- `detector_graphics`: the detector on the SV (`SideDetector`: bar on the image surface, a named one's housing faintly, hover, select,
  `start_placement`).
- `detector_panel`: the Detector tab: light over the active area, fraction per fld. With a phantom: its photons on
  the image plane (`request_phantom` from `MW.update_detector_tab`, slow path; `MW.show_detector_light` then draws nothing),
  share of emitted delivered in the title.
- `phantom_density`: `PhantomJob` (one `c.phantom_footprint` run at a time on a `threading.Thread` on a deep copy of OS;
  `finished` only for the latest request, a newer one waits, an older result is dropped; `busy`; a waiting one is dropped while `is_paused` = `MW.is_dragging`: the slow path asks again), `DensityLayer`
  (log scale over `DECADES` below the densest bin, inferno reversed, empty bins transparent; `shown`).
- `detector_settings`: the context bar's page for a selected detector: which one (Custom or a named one, whose
  shape and size are greyed), shape, size, acceptance, Remove.
- `plane_guide`: the SV's focal point marks and the snapping during drags and placing
  (`PlaneGuide`; Alt drags freely; the moving lens's own F/F′ are marked too, redrawn by
  `PlaneGuide.arrived`). `move_to_menu`: the element menu's "Move to".
- `side_readouts`: Workspace draws the bench grid and column rules. ContextBar shares the optical origin via SideView.grid_origin. Also trace/draw timings (hidden by default; View > Show timings, kept in `window_settings`), and `InstrumentCaption` (#459): the instruments' warnings only, in `palette.WARNING_TEXT`, in the plot's title row (from the y axis across the plot; the row kept, empty when nothing warns, while the design holds an instrument, so a warning moves nothing), elided to the width (less the document's name's), whole in its tooltip. `DocumentNameReadout`: the file name (no `.raycrafter`), serif italic, right-aligned in the row above the plot (`SIDE_PLOT_TOP_GAP_PX`), outside the data area so it never covers an element; set by `FileActions.update_title`.
- `ray_curves`: width, colour and antialiasing of the SV's rays. `c.stopped_rays`: the fan's outermost rays have stand-ins 0.5 %
  inside them, drawn where only the outermost is stopped (`trace_fast`, paths only); crosses at the ends of stopped rays.
- `role_markers`: the SV's "stop" and "back aperture" tags (`RoleMarkers`). Both roles are
  chosen from the element menu (`MW.set_stop`, `MW.set_back_aperture`); the "Fields fill the
  stop" box and greyed sliders are in `field_editor_display` (`show_stop`).
- `focal_rays_panel`: the "Focus rays" tab (`FocalRaysPanel`): best foci dashed (the solid line is the draggable image plane); rays are redrawn out to the view's edges on zoom or pan (`fill_view_with_rays`, `c.focal_rays.extended_rays`, never back past the last lens); entry drop-down (selects the
  fld through `MW.select_field`), zoomable plot (`style_plot(zoomable=True)`; a user zoom is kept
  across updates until reset (round-arrow button, `reset_button`) or another field; `zoom_out_button` /
  `zoom_in_button` zoom 2x about the image plane, `FocalRaysPanel.zoom`). Default length:
  `c.focal_rays` margins (the caustic, 1 depth of focus, at least 0.5 mm either side). Its image-plane line (`image_line`) can be
  dragged for fine focus (#360): `image_dragged` -> `MW.on_focal_image_dragged` (clamped as in
  the side view); the frame stays still during the drag (`frame_shift_mm`); counts in
  `MW.is_dragging`; not movable when `side_view.image_line_fixed`.
- `status_readouts`: the status bar's line (`StatusReadouts.show_trace`). EFL and BFL shown as ∞ and no f-number when the design is nearly afocal (`OM.is_nearly_afocal`, slow path, #459). `text()` is the whole line; `paintEvent` draws only the whole readouts that fit (`readouts_that_fit`, ends " …"), using the actual bold value widths. So warnings that must be seen come first, in a few words with the sentences in the tooltip: a black box's, lenses overlapping at a cube, light outside a stated clear aperture (#145). The same `paint_readouts` draws the glass and collection values, so with the phantom and glass readouts at 1150 px no word is cut in half (#332).
- `steady_text`: `SteadyWidths` / `draw_steady`: numbers that change without moving what is beside them (equal digits, room kept, percentages with room for 88.8 %). The status bar's readouts are laid out and painted with it (`status_readouts.readouts_that_fit`, `paint_readouts`); use it for any other painted line of live numbers.
- `glass_readout`: `GlassReadout` the button at the right of the status bar (glass and coating transmission and
  GDD of the selected fld; a microscope objective not counted in the transmission, and labelled so, as in the report (#527); a datasheet objective is said once ahead of both numbers (beside the GDD if there is no transmission; twice where the transmission also leaves out glass whose GDD counts); slow path only; hidden with no real glass; with a black box: "Glass/coatings - (black box)   GDD ..." and the reason in the tooltip, #289; "Transmission" renamed in #301).
- `phantom_editor`: `PhantomEditor`, the phantom's controls (2p_tissue_phantom #71), a page of `FieldEditor.values_stack`
  shown while "Light" is "Tissue phantom (beta)" (`PHANTOM_LIGHT`; brief tooltips on the values, CLAUDE.md "Tooltips are
  brief labels"). `FieldEditor.on_light_kind_changed` calls `switch_on` (preset shown, default `DEFAULT_PRESET`) + object
  points, or `switch_off` (clear) + beams/points; the list and settings are hidden meanwhile (`list_panel`, and the values page the settings are on; the
  controls need the panel's height). `FieldEditor.follow_phantom` (slow path) follows a script's change. Preset, the
  phantom's values, the line on the unscattered rays (`rays_label`), the emitter's
  (one size row: radius or x × y); 0 in a length's box = none (inf). Values always shown as the model has them
  (`show_value` widens a box's range and decimals for a script's value; never clamps). Edits only through OM `set_tissue_phantom`
  `clear_tissue_phantom` `set_emitter` (the agent tools' calls); `changed(undo key)` -> `MW.request_update`;
  `refused`/`note` -> status bar. `phantom_warnings` one word-wrapped paragraph each, whole (`WrappedLines`: a label in a scroll area capped at `MAX_WARNING_LINES` lines; `warnings_label` is the label, no tooltip).
  Refreshed on `showEvent` and `MW.update_slow_plots` (`refresh_if_shown`). `phantom_sketch`: `PhantomSketch`, the
  schematic beside it (hatched objective, dimensioned gap and medium, optional windows and coverslip,
  stippled tissue, emitter at compressed depth in the bench wavelength colour, properties below). Labels elide to fit (`label_boxes` for tests).
  Extra layers share a summary row if the panel is too short.
  `fibre_sketch`: `FibreSketch`, the light guide's end from the side in the field editor (fibre, core band not to
  scale, cone at the true half-angle in the SP medium, edges per wavelength colour; serif labels below it for
  NA, angle, medium and core diameter; tooltip `description`).
- `exact_spots`: `ExactSpots` (`MW.exact_spots`): after a settled redraw that kept a cut spot's
  pattern (`c.light_cut_policy`), `STILL_MS` (5 s) of no change starts `trace_fast` on a copy of
  `evaluated_state` in a thread (exact); `MW.show_exact_spots` redraws spot, through-focus and
  readouts (and `settled_trace`) if the design is unchanged. `changed` (each redraw) drops it; it does not start while `is_paused` (`MW.is_dragging`).
  The sweeps (RMS against field, footprint) stay quick in the window (also when a plot's setting
  changes, `update_panel_if_shown`); a refocus (Lock focus) is exact (`exact_light_cuts`), as it
  moves the image plane. No pass with a light guide (its readouts are the slow path's).
  Spots that a slow redraw held back are measured the same way after `HELD_BACK_MS` (0.2 s), and the slow
  plots wait for them (`PLOTS_AFTER_SPOTS_MS` at most). One pass at a time: the next waits for a stale one to end. Should
  the pass fail, `MW.measure_spots_in_redraw` measures them in the redraw: held-back spots never stay.
  After a redraw aimed at a filled stop from the one before (`FastTrace.aimed_from_memory`), the pass comes after
  `SETTLED_MS` (0.3 s; `HELD_BACK_MS` if spots are held back) and traces all the redraw shows (`DrawnDesign`: the rays drawn too) with an empty
  `AimMemory` (`FreshTraces`). `MW.show_fresh_traces` gives that memory to the OM and redraws only if something shown
  differs (`c.trace_agreement`). `changed` also stops a running pass at its next aiming step (`aiming.given_up_when`).
- `redraw_budget`: `RedrawBudget` (`MW.redraw_budget`): after a redraw whose traces took over
  `BUDGET_MS` (100), the next holds cut spots back (`trace_fast(spots_within_s=)`), dragged or not (never with a light guide, which has no exact pass); what
  the exact pass took decides when they are measured in the redraw again. GUI tests turn it off
  (`redraws_are_never_too_slow` in their conftest): numbers must not depend on the machine's load.
- `phantom_results`: `PhantomResults` (`MW.phantom_results`), the phantom's light live: `refresh` on the slow path
  starts `c.scattered_collection` in one daemon thread on a copy of the design (only if it changed), a quick pass
  (1/`QUICK_SHARE` of the photons) then the full default sampling (shares Stage A and OBA rays with the other phantom
  analyses); results tagged by `generation`, stale ones dropped; no pass starts between `hold_back` (a drag's redraws) and the next `refresh`. Headline "Image plane: 76.0% of collected light   98.0% excl. transmission losses" (the phantom is not named in the status bar: Rob) in the
  `CollectionReadout` (`show_phantom`; its `refresh` leaves it alone while there is a phantom), "Phantom light
  computing…" meanwhile; `PhantomResultsTable` (`PhantomEditor.results`, under the sketch): left the tissue, OFA,
  OBA, image plane/detector, greyed while stale.
- `scattered_light`: `ScatteredLight` (MW `scattered_light`, demo 261209): with a phantom, `c.scattered_paths` worked out in a
  `threading.Thread` on a deepcopy of the OS once changes settle (`refresh` in `update_slow_plots`, keyed by
  `repr(state_to_dict)`; one run at a time, a result for an older generation dropped and the latest started, not during a drag: `is_paused`), drawn in SV as
  a rose `FillBetweenItem` (`palette.SCATTERED_LIGHT`, z -20, under lenses and rays) plus 100 faint sample photons; faded
  while running or while `set_slow_plots_faded`. None without a phantom; not in the folded view. Angle histograms (`c.scattered_paths`) not shown in the window
  (Rob 261209: for the web report).
- `collection_readout`: `CollectionReadout`, "Light delivered 92.0%" left of it, a flat button that opens
  `light_delivered_dialog` (`LightDeliveredDialog`, #429: all losses against rays only, where rays are lost, each lens's
  coating and loss; with a phantom `show_phantom`: the shares of the light collected, less losses then rays only (bold: what the optics can be improved by), then under a dark rule (`_Table.show_sections`) the share of all emitted at each place) (#301, `c.collection`; object points
  only; slow path, `MW.update_slow_plots`; ~80 ms behind an ideal objective, the rays leaving the objective are kept so
  a downstream edit is quicker; `window_replicates`: one sampling, not four, with a black box in the objective). `glass_dialog`:
  `GlassDialog`, per lens, with the input pulse duration (#87, #88).
- `light_tolerance_dialog` (#611): the same entry for a design that collects light (`bench_tolerances.judged_by`).
- `tolerance_actions` (#252): Analyse > Tolerance analysis: `ToleranceDialog` (mounting tolerances, `mount` drop-down
  that fills them from `c.mount_presets` or shows "Your own values", #259, compensator, Monte Carlo builds and seed; written to `OS.tolerances` via OM, so saved and
  undoable), then `ToleranceActions.start`: `r.tolerance_process` on a thread that only waits,
  progress by Qt signal to a cancellable `QProgressDialog`. The report is saved beside the
  design file as `<stem>_tolerance_YYMMDD_HHMM.html` (`report_path`; a temp folder if never
  saved), written by the worker as the Monte Carlo goes and opened in the browser at its first
  page; cancel leaves it marked stopped. Analyse > Saved tolerance reports: a submenu of the
  design's reports, newest first (`saved_reports`, `fill_saved_reports_menu` on the menu's
  `aboutToShow`), greyed out while there are none. The last finished run's numbers are kept
  (`open_report`, `report_snapshot`) for the agents' `get_open_tolerance_report` (#295,
  scripting.md); `AgentLink` wires it. A report reopened from the submenu (`reopen`) takes its
  place, read from the page (`r.tolerance_data`, #296); one without numbers is `unreadable_report`.
- `gaps_window` (#593): `GapsWindow` (`MW.gaps_window`, made by `MW.show_gaps_window`; Optimise > Gaps…
  and every gap's menu, `MENU_ENTRY`): form, search, result and Apply in one non-modal window. It starts from
  `c.design_form`, runs `ct.gap_search_jobs` (polled by a timer; Stop is `finish_early`; `last_found` and `last_failed` are kept for agents whatever the form shows, `open_searches`; its worker stands by while it is
  open, `keep_ready`; closing it or MW kills the worker, `leave_no_process`), and follows the bench on the slow path while open (`bench_settled`); it starts anew when none of its elements is left (another file). The magnification follows the bench too, until the user gives one. A result shows until the form is changed;
  it is stale once `design_fingerprint` differs. Apply for relay/focus turns "Lock focus" off, as an agent's does (#515).
- `parts_list_window` (#594): `PartsListWindow` (`MW.parts_window`, made by `MW.show_parts_window`; View > Parts
  list…): one table of `c.parts_list`; a row click selects its element (the next of the row on a further
  click: the side view selects one), the Page column opens the link; Enter does the same. Listed again by `bench_settled`
  (the slow path) while visible.
- `search_window` (#593): `SearchWindow(searches, drawings, past)`: the one window that searches the catalogue, in four steps
  (choose, values, search, compare). It knows only `c.search_report` (bench.md), is
  not modal, goes on searching while closed, and emits `design_opened(OS)`. "All searches" is on every page; a search under way goes on, one at a time, and `RunningBar` says so. `search_actions` `SearchActions`
  (`MW.lens_searches`; Optimise > A new design…) makes it, without a parent so that either window can be in front, with
  `ct.lens_search_jobs` (a worker stands by while it is open), opens a design as one undo step (`model.replace_bench`; "Lock
  focus" is let go if it would move the image plane, and undo takes it again: `MW.lock_focus_set_for_design`), and ends the
  search and every process when MW closes (`stop`). Tests `test_search_actions`. Its parts:
  Each row of the list has a tick box (`DesignList.tick_boxes`; Space on the selected row; a
  click does not select it; at most `MOST_COMPARED`, as more columns collide on the page), and
  "Compare" opens the ticked designs (`SearchWindow.compare_designs`: the states of "Open on the
  bench", named by `compared_names`) with a `ComparisonOpener`. Ticks go when a search starts.
  `search_pages` (`ChoosePage`, `RunningPage`, `NothingPage`, `first_page_drawings`), `housing_dialog` (`HousingDialog`: a detector's section and sizes), `search_values` (`ValuesPage`; a row with `words_below` is two rows high, its line under the boxes: any
  `SearchForm`; what is wrong stands beside its row where there is room, and always beside the Search button: `problem_words`) with `search_sketch_view` (`SketchView`), `search_list` (`DesignList`: designs that tie stand under one
  heading, `heading_of`; `CountStrip`: the best with each number of lenses, up to five; in narrow tiles the name shrinks and the figures lose their words), `search_detail` (`DesignPane`, `CloseLook`), both
  with a `search_curve` `CurveView` (the Strehl ratio at each angle; `CurveAsker` has it made finer).
  A row of `DesignList` has no part numbers, but how many lenses and how long (`two_lines`): the drawing has the room. The common scale is that of the designs found; a larger one of the
  user's (folded by mirrors) is drawn smaller. Under a figure: the typical build AND what 9 in 10 reach (`nine_in_ten_words`), as a tolerance report has them. `search_uses` (#636): `UseChooser` above the list (`ComparePage.whole` is the search's report, `.report` that for the use chosen), `UsesMap` in both views of a design.
  `design_drawing` paints a `FoldedDrawing` small (`paint_design`, `common_scale`, `DesignPicture`), in the look of the
  side view. The first page's cards stand in the order of `ct.lens_search_jobs.joined_searches`, three in a row, or four with more than six cards (a family of searches has one card,
  `choose_card` goes to the one used last; a card whose search the bench lacks something for is greyed, `ChoiceCard.look_again`), and a long name shrinks to fit; their drawings are made by `scripts/make_search_drawings.py`: run it again when
  `c.folded_drawing` changes. Example reports: `tests/test_integration/gui/search_examples.py`; tests
  `test_search_window` `test_housing_dialog`. `DesignPane.whole_bench`: a line above the buttons that asks for a tolerance analysis of the whole bench, if the search simulated builds;
  the comparison page says why (`r.comparison_imaging.whole_bench_line`, two designs or more).
  Past searches (bench.md): `past_searches_page` `PastSearchesPage` (the list), `matched` (the saved one that the form offers: found at every
  change of a value, and again at the click), `trash` (removed ones go to the system's Trash; on Linux deleted after asking; tests use the fixture `private_trash`), `results` (what is shown for each search, `ShownResult`: each with its own designs).
  `search_compare` `ComparePage`; `search_trail`: `StepTrail`, `RunningBar`. `own_designs` (#609; judging gives way to a new search and starts again after it; a result opened again keeps its `ShownResult` while a design is on its way to it): `OwnDesignButton` (menu: bench, named designs,
  file), `OwnDesignPanel` (on `RunningPage`), `JudgingLine` (keeps its room), `OwnDesigns` (queue, one job at a time; writes the past search again).
  A report with one more design: `ComparePage.update_report`, which keeps ticks and selection. Tests `gui/test_own_designs`. Tests `gui/test_past_searches`.
  For agents (#608, scripting.md): `open_searches` `open_searches(MW)` gives what this window and `gaps_window` hold and run, closed or
  not; `AgentLink` wires it. It reads `results` (each `ShownResult` has `asked`, what it was started with, and `ended_at`), `ended`,
  `last_failure` (until the next start), and first calls `poll`, so that a search that has just ended is not told as under way. A new
  search among `joined_searches` needs nothing there. Tests `gui/test_open_searches`.
- `image_simulation_window`: `ImageSimulationWindow` (View > Image simulation, #125; Picture box:
  Chessboard, `BUILT_IN_PICTURES` by name, then files loaded): traces
  on Render, then renders in a `QThread` (numpy only) with a progress bar (the one button reads
  Stop meanwhile); marked
  stale when the design changes (`MW.update_slow_plots`), stopped when MW closes. Imaged at the EP
  while it is separate; the notes under the picture say so (#249).
- `analysis_modes` (#345, #346): `Mode`, `PANES` (each mode's tabs by key per pane; Summary = one stage per
  pane, `STAGE_OF`), `AnalysisPanes` (`MW.panes`: the three `QTabWidget`s, `set_mode` takes every tab out and adds
  the mode's, the remembered front per mode and pane; quiet while filling or greying (`quiet`: no
  `front_changed`, the caller updates each pane once); `front_changed` -> `MW.update_pane`; only a tab the user
  clicks is remembered (`tabBarClicked`), not one moved forward by greying or `show_tab`; `set_availability`
  keeps reasons and notes for tabs of other modes; `mode_reason` for a mode whose every tab is greyed;
  double-click in Summary on an enabled tab -> that tab's stage (unless all greyed), it in front), `ModeButtons` (joined `QPushButton#modeButton`,
  style sheet). `analysis_panels.AnalysisPane` retains the Qt tabs underneath a compact
  `PlotHeading` menu. Its actions read availability and tooltips at opening. Single plots have no menu.
  The heading hosts the current panel's `heading_controls` or puts them in a popup when narrow.
  Keep the control widget with its panel when moving plots between modes. Spot, field of view,
  ray fan, MTF and OPD publish `headingValue` for the live metric. Mode and fronts in `QSettings` via `window_settings` (GUI tests: a file per test, conftest).
  View menu "<mode> plots", Cmd/Ctrl+1-4 (`MODE_SHORTCUTS`, `MW.mode_actions`). Never switches by itself
  but for a lesson step (`mode_for_plots`: the current mode if it shows every plot named at once, else the first of
  Summary/Rays/Field/Wavefront that does, else the one showing most); `MW.show_tab` (back aperture, detector placed)
  brings a tab forward only if the mode shows it.
- `wavefront_panels`: `PsfPanel` ("PSF" tab, linear/log) (#49; angles and `FAR_FIELD_LINE` for light that leaves parallel, #596; at a line focus its stack
  shows `light_sheet_plot.LightSheetPlot` instead, #439, buttons greyed; worked out on a
  `_LightSheetWorker` thread, stopped on a change or on closing: `stop_light_sheet`); `QualityVsFieldPanel` (the
  "Quality" tab, #345: buttons RMS spot / RMS wavefront / Strehl over a stack of
  `sweep_panels.RmsVsFieldPanel` and `WavefrontVsFieldPanel`; `refresh` computes only the analysis
  shown, switching to a stale one emits `settings_changed`) (#47); `OpdFanPanel` (tangential and
  sagittal plots, y linked, every wavelength; title: largest P-V of a fan) and `WavefrontMapPanel`
  (`RdBu_r` image, NaN transparent, colour bar; title RMS and P-V, tooltip RMS without tilt) (#346);
  `ZernikePanel` ("Zernike" tab, Wavefront stage left pane, #504: `BarGraphItem`s of `c.zernike`'s 21
  terms, 1-4 `TEXT_MUTED`, rest `ACCENT`; heading readout RMS; a note line below, room kept, with
  residual and wavelength; hover names the bar under the pointer, `sigMouseMoved`; refused: title says so,
  tooltip why; greyed by `why("zernike")`).
- `star_panels` (#379): `PicturePanel` (the base: settings row, picture, `NoteLine`, `PhantomJob`), `StarFieldPanel` ("Stars": RGB picture, zoomable, width box with "auto",
  "stars drawn" drop-down) and `StarTestPanel` ("Star test": the frames as one mosaic of
  `ImageItem`s with titles and widths, largest defocus box), both in the Wavefront stage, there only while a telescope is on the bench (`AnalysisPanes.set_hidden(TELESCOPE_TABS)`,
  `MW.show_present_tabs` on every redraw, which also leaves the Detector tab out without a detector or phantom; hidden tabs are left out of `_fill_panes`, so nothing is computed or moved); each works
  out its picture with `phantom_density.PhantomJob` on a copy, only while in front (slow path); a
  `NoteLine` under the picture keeps its room when empty and is cut to its width (`full_text`).
- `ct.lens_search_jobs.TubeSearch` (#646): the tube lens form starts on "scanning" where a mirror scans (`Search.form_to_start`, asked when its page is made).
- `own_focus_row` (#646): `OwnFocusRow`, the tick box "Ignore field curvature and tilt" over the Quality and Quality 2D plots, and "Bow .. µm" beside it where that is large. It edits the design (`AnalysisTabControl.ignore_field_curvature`, one undo step): one setting for both tabs, the tolerance dialog and the reports. In the same place, instead of the bow, "Strehl reads high" (`c.thin_lens_note`). `clicked`, not `toggled`: `show_design` ticks it too. Tests: gui `test_scan_map_panel`, `test_tolerancing`.
- `scan_map_panel` (#645): `ScanMapPanel` ("Quality 2D", Field stage right pane, `SCAN_MAP_TAB`: there only with two scanners that turn; if they scan the same way it says so in place of the map, #652): a `star_panels.PicturePanel` on paper (thread, never while dragging or
  behind another tab; `MW.refresh_star_picture`). Strehl or RMS wavefront (the same map drawn again) and 5 or 9 cells each way; the pointer's cell in the tooltip. The job's key has the selection replaced by `same_map_field_index`. An old map redrawn keeps "working it out…" (`PicturePanel.say_computing`); a failure drops it. Frame = diffraction limited, missing corner = light cut off. No line of notes under it (Rob): `notes_text`, the tooltip beside the cells. Buttons: cells, then RMS wavefront | Strehl as on "Quality".
- Names of scan positions (#645): panels with a fld in the title have `field_title` (default the number alone), which `window_layout` sets to `MW.field_title`. A new such panel goes in that list.
- `eyepiece_view_panel` (#417): `EyepieceViewPanel` ("Eyepiece", Wavefront stage right pane, in
  `TELESCOPE_TABS`; greyed without an eyepiece): a `star_panels.PicturePanel` (thread, notes line).
  Target, seeing (Pickering or none), zoom drop-downs; the picture takes the pane's shape
  (`aspect`, re-asked on resize); the corner `TextItem` at the picture's top left holds
  `EyepieceViewResult.corner_lines`; its `EyepieceViewCache` keeps pupil, seeing and Jupiter's picture. Animate:
  `frame_timer` (`FRAME_INTERVAL_MS` = the eye's 0.05 s) asks for the frame of the time now
  (real speed whatever is dropped) of the last refresh's design copy; a tick is skipped while
  hidden, busy or `is_paused` (= `MW.is_dragging`). The thread also makes the 8-bit
  `screen_image`, so a frame draws in about 1 ms.
  Jupiter: the UTC minute and the Red Spot's track are part of the settings; `clock_timer` (20 s)
  asks again when the minute passes; the Red Spot's track is fetched once on a thread
  (`fetch_red_spot`, `red_spot_fetched`).
- `design_bar`: `DesignBar` in the context bar: named designs' drop-down, +, ⋯ (rename,
  delete), Compare; Option/Alt+arrows step through the designs (`choose_neighbour`; shortcuts in MW). Choosing
  one switches "Lock focus" off if it would move its image plane, and back on at the next it
  would not (`MW.suit_lock_focus_to_chosen_design`). The Compare page is opened by a
  `comparison_opener` `ComparisonOpener` (also the search window's): built in a separate
  `ReportProcess` from a thread and served by `r.page_server`; `stage` says how far it is, and the
  button stays pressed and says Building…/Opening… until the browser shows the page. The context bar's page stack is as
  wide as its current page (`ContextBar._fit_to_current_page`), leaving room for the bar. In a
  narrow window the bar gives way in order (`ContextBar.fit_to_width`, #128): the title is
  elided or hidden, then this bar collapses to one button with a menu (`DesignBar.set_compact`).
  It lays the bar out at once (`layout.activate`), else one frame shows ">>"; a page that changes width calls it itself.
  Room for a page at 1150 px on a Mac with a design kept: 916 px (1150 - 89 - 145); at 1280, 1046. A rectangular detector's page takes 851 (it took 932).
- `teaching_overlays`: `TeachingOverlays` on the SV (View > Teaching overlays; `GROUP_NAMES`);
  `MW.show_teaching_group`, `MW.update_teaching_overlays` (fast path, only while one is on).
- `focus_guide_lines` (#495): `FocusGuideLines` (`SV.focus_guides`, `FoldedSideView.focus_guides`), the
  focus guides of `c.focus_guides`: one dotted 2 px `palette.KEY_PLANE` curve (`FOCUS_GUIDE_ALPHA` 0.9; 1 px dots at 0.55 were far too faint, Rob 261222), under the
  rays. View > Focus guides (`MW.focus_guides_action`, on by default, kept in `window_settings`, `SHOWN_KEY`).
  Slow path only (`MW.update_focus_guides`, well under 1 ms); the fast path clears them while `MW.is_dragging` (`MW.clear_focus_guides`), so a drag never computes
  them. Drawn from `SV.drawn_state` (the x-z section in the view from above).
- `lesson_actions`: Help > Optics tutorials (`LessonActions`: server, signals for the page's
  requests, "Switch to lesson", `show_plots`, which may switch the mode; the lesson's end puts the
  mode back); MW's `analysis_tab_widgets`,
  `set_teaching_groups`. "Lock focus" is off during a lesson; File actions that replace the
  design go through `FileActions.ready_to_replace`, which ends the lesson first.
- `lesson_bar`: `LessonBar` over the SV while a lesson is on. `window_switching`:
  `bring_to_front` (on Windows by `_take_the_front`, else the taskbar button flashes, #113),
  `frontmost_other_program`, `switch_to_program` (macOS and Windows). Tests: unit `test_window_switching`.
- `element_clipboard`: `ElementClipboard` (`MW.clipboard`), Edit > Copy / Paste and the element
  menu's Copy: the selected element (else the hovered one), its asm or instrument with it
  (`c.user_parts.copy_from_bench`); paste is an ordinary placement ghost. Its own clipboard, not
  the system's; text boxes keep the keys for their text.
- `element_menu`: the context menu of an element (`build_element_menu`): "Name…" for every
  element (`ask_element_name`, #109), "Name assembly…" in an asm (`ask_assembly_name`).
  `user_part_dialog`: `UserPartDialog`, name, vendor and part number of a lens saved on its own.
  `singlet_form`: `SingletForm` (#368), in the custom parts drawer while Add custom lens is on:
  designs a glass singlet (`c.singlet_design`) as the boxes change; "Save part" saves it as a
  user part (shows the reason if refused), which is then chosen and follows the pointer like
  any part. Thickness boxes at 0 read "Auto"; Width at 0 reads "Round"; "Power in y only"
  makes a cylinder (#365).
- `drawer_page`: `DrawerPage`, the layout both parts drawers share (Rob 261220): a printed
  title with a note at its right (what is chosen), a fixed-width list in the lens list's look
  (`add_heading`, `add_row`, `add_note`, `chosen_item`, `choose`; rows keep their item in
  `ITEM_ROLE`) with `list_column` for buttons under it, and `content` on the right.
  `g.optomech_browser` and `custom_parts_panel` are both `DrawerPage`s.
- `custom_parts_panel` (#368, Rob 261220): `CustomPartsPanel`, the drawer of the Custom
  button's tools (held by a second `CatalogueDrawer`, `MW.custom_drawer`, share 0: as wide as
  its content, opened by `MW.show_in_bottom_right`): the saved parts of the tool's kind in the
  list (`show_kind`: lenses, mirrors, or saved assemblies and instruments with no form), Rename
  and a red cross under it, and the kind's design form on the right at its natural width,
  scrolling only on a short screen; `grid_form` lays a form out two pairs to a row, Name and
  `save_row` (Save part, at the right) last. `width_changed` -> the drawer's `refit`, so an open drawer fits each form. `mirror_form`: `MirrorForm`, the
  custom mirror's form (`c.mirror_design`; K enabled only for "other conic"; no off-axis parabola face, #481).
  `custom_part_actions`: `CustomPartActions` (`ToolActions.custom_parts`): reads the parts
  (`part_kind`, `part_label`), places the chosen one, renames, deletes, saves the forms' designs;
  `parts_changed`: after an agent's part tool (`g.agent_link` `USER_PART_TOOL_NAMES`) the drawer
  is read again (its ghost started afresh; its tool chosen again if the redraw ended it).
- `sweep_panels`: `FootprintPanel` (the "Field of view" tab: image plane, field scan, and the
  distortion, #345: the faint chief-ray grid alone, its bending shows the distortion (no undistorted grid, Rob
  261213); no controls, axes fitted to the grid (`c.plot_geometry.footprint_view_ranges_mm`), one
  title line with the largest distortion by both rules (`c.plot_geometry.field_of_view_title`), its size as
  `headingValue` (`field_of_view_heading`: in degrees for light that leaves parallel, with the angles in of that grid's sides, not of its corners), so the
  plot gets the room on a laptop (Rob 261213); its distortion's "Spot centroid" is the Distortion
  tab's), `RmsVsFieldPanel`, `VignettingPanel`, `BackAperturePanel`; each `refresh`es itself from OM.
- `alignment_card_panel` (#448): `AlignmentCardPanel`, the "Card" tab beside Footprints (Field
  stage): a `CurrentFirstComboBox` of `c.alignment_card.card_planes`, the light on a matte black
  card (`palette.CARD`, print `palette.CARD_PRINT`, no vendor branding) glowing in each
  wavelength's `palette.spectral_rgb` and whitening where brightest (`glowing_picture`), crosshair,
  rings 5 to 25 mm across numbered by diameter (`ring_labels`), the print drawn once (fixed
  card); the picture transparent past the rounded corners (`on_card`); no text on the card but
  its print (Rob 261221: no foot line, no plane or z; with no light the heading says "no light",
  the plot's tooltip why); the beam's D4-sigma in the heading as "beam Ø 12.0 mm", to 0.1, "<1 µm" below 1 µm
  (`diameter_text`, `length_text`, Rob 261221). Offered for every design (Rob 261220)
  but one with a tissue phantom, whose light it would not show: hidden (`MW.show_present_tabs`, Rob 261221).
  Live: in `MW._recompute_and_redraw`'s `live_panels` while in front, with `DRAG_TOTAL_RAYS` while
  dragging; never faded. Tests `test_alignment_card`.
- `footprint_diagram_panel`: `FootprintDiagramPanel`, the "Footprints" tab (#238): a
  `CurrentFirstComboBox` of every surface (`c.footprint_diagram.footprint_surfaces`), the rays of
  every fld, aperture circle, legend over the plot (Rob 261214; `fit_legend`: columns by height,
  the emptiest corner). No text under the plot (Rob 261214): Zemax's numbers in its tooltip, messages in its title. Tiny footprints far apart are each magnified
  in place, "×N" in the title, without chief-ray crosses (`c.footprint_diagram.footprint_magnification`;
  window only, not the report). With a phantom: its photons as a density image
  (`request_phantom`/`show_phantom`, on a thread), aperture circle over a pale band, the shares in the tooltip; "Fill beams" greyed. The user's choice is kept by
  element id (`surface_key`) until the element goes; before that it follows `default_surface`.
  `choice_changed` makes MW recompute. Rule (#288): its plot has vertical size
  policy Ignored: a child asking ~480 px (e.g. a `PlotWidget`) pushes the window's bottom row up and squeezes SV to nothing.
- `gap_dimensions`: gap labels (with focal point notes, `c.focal_links.gap_notes`) and the
  typed-gap box (`GapEditor`). Labels stay inside the view; once the 3 rows are full a label goes
  beside another, with a dotted leader back to its gap (`place_labels`, #303). They keep clear of
  the pills in the corner (`buttons_px`, from `ViewButtons.room_px`). No gap that repeats one of
  the way there is dimensioned (`c.return_pass.ReturnPassLayout.repeats_a_gap`). Gaps inside an
  assembly without a warning (`may_hide`) get the lowest row only, longest first
  (`fit_in_lowest_row`; `KEEP_HIDDEN_PX` against flicker); those left out (`crowded_out`, still in
  `gaps`, label invisible) show above the rest while hovered (`set_pointer`) or a neighbour is
  selected (`place_above`). Tab / Shift+Tab in
  the box accept it and open the next / previous typeable gap's box along the axis, none past the
  ends (`SV.open_next_gap_editor`); zoomed in, a gap out of view is panned to first.
- `bench_zoom` (#303): `BenchZoom` (`SV.zoom`): pinch or Cmd/Ctrl + scroll zooms about the pointer, same
  factor in z and y, never further out than the whole view; scroll, or a drag of empty space (middle
  button: of anything), pans while zoomed. Way back: "Fit" pill, View > Zoom to fit (Ctrl+0), or zooming
  out. True scale (`show_true_scale`, "1:1" pill, View > True scale): z at the scale of y, whole height, kept through zooming, resizing
  and edits (`_at_true_scale` in `_show`), and `is_zoomed`; a mouse wheel alone then scrolls along the axis. RULES: `SV.fitted_z_range`/`fitted_y_range` = what fits the design (limits of dragging and placing,
  `image_max_z`); `shown_z_range`/`shown_y_range` = on screen (`zoom.ranges`, None = whole view). Never set
  the plot's range yourself: `apply_shown_ranges`. An edit, an undo or another named design leaves a zoomed view alone,
  unless nothing of the design is in it any more (`brought_back`); a new, opened or lesson design calls `zoom.fit()`. Anything placed or sized in pixels must be moved in
  `SV.place_screen_items`, which redraws only (no optics, no model calculation; a test checks it).
- `safety_net`: `run_guarded` wraps `MW.recompute_and_redraw`: an error is logged
  (`raycrafter.gui`), the last drawing stays, the status bar says the design cannot be traced (#277);
  `run_part_guarded` wraps each readout and plot of the slow path (and the live plots of the fast one), so one
  that fails holds up no other (#517). `collected_failures` makes one status message of all that fail in an update
  ("Some results could not be worked out"; the design's message if its redraw failed), each different error logged once.
  `failure_cover`: `FailureCovers` (`MW.failure_covers`), the reason over a plot whose update failed.
  `install_excepthook` (only in `g.app.main`) logs any other slot's error and says only that
  something went wrong (the design may be fine). The undo step is recorded even if the refocus fails.
- `focus_notice`: `FocusNotice`, the bar above SV after a lens change moves a plane off a focal
  point ("Move back", "Dismiss"); refreshed by MW on the slow path (#57). `SourceFocusOffer`
  (`MW.source_focus_offer`): the bar after `MW.run_autofocus` is refused with a
  `SourceOffFocusError`: the reason and "Put source plane (or scanner) on F of ..", kept until it
  is on F or Dismiss (#279). The same action is in the source gap's menu with an object plane, and
  in the menu of the gap labelled for a front scanner (#501) (`MW.build_gap_menu`,
  `MW.put_source_on_focus`). That label's off-F warning is `c.focal_links.gap_notes`. Before a
  black-box scan lens all of these say "scan plane", not F (#529); `g.plane_guide` marks the scan
  plane only while a scanner moves.
- `analysis_panels`: one panel class per analysis plot (`SpotPanel` ... `FieldCurvaturePanel`); `MtfPanel`'s heading buttons
  Diffraction | Geometric (`MTF_VIEWS`, #551; `settings_changed` -> MW computes it), "(geometric)" in the legend and a
  muted line under it (`GEOMETRIC_LINE`, or `INSTEAD_LINE` where shown in the diffraction MTF's place); `PsfPanel`'s title gives a
  Strehl bound ("≈ 0 (< 0.01)", HTML-escaped) where too aberrated for a picture;
  `FieldCurvatureTab` and `DistortionTab` (the "Field curv." and "Distortion" tabs, one pane
  choosing between them: `FieldCurvaturePanel` with "Zero on axial focus" (#443, redraws only,
  `FieldCurvatureResult.axial_shift_mm`; the report stays from the image plane, SVG export follows
  the box), `DistortionCurvePanel` with "Spot centroid", whose `settings_changed` recomputes that
  tab and the field of view).
  `make_tabs`, `grey_out_tabs`.
- `field_settings`: `FieldSettings`, the context bar's page for the fields (Rob 261214), shown with Move while nothing is selected and with Add field (`add_field_page`; a selected thing with no settings gets `show_empty_page`, see `ToolActions.show_unselected_page`). Beams: fld drop-down ("All fields" or one, the selected fld), width/angle/offset (with scanners: angle and offset are not shown, a wavelength box shares their slot (`beam_slot`, a stack: nothing moves), and the fld drop-down takes from it the width its longest name needs (`_share_room`, #645), and the width ends at `scanner_parts.rated_beam_mm`; the Fields window hides the offset row keeping its room, blanks the Angle column and disables lambda: one wavelength while scanning); points: height y, NA; guide: profile, core, NA; phantom: l_s, thickness, depth (made through `PhantomEditor`). "All fields" rules in `c.all_fields`. Changes -> `MW.on_bar_fields_changed`.
- `field_controls`: the field editor's control sizes, `ValueControl`s (`VALUE_CONTROLS`,
  `GUIDE_CONTROLS`), light kinds, profiles, guide rays, colour-rule texts and icons.
- `field_editor_display`: `FieldEditorDisplay`, the field editor's mixin that fills its
  controls from the design (`refresh`, `fill_form`, `show_light_kind`, `show_stop`).
- `field_editor` (the illumination panel, `MW.field_editor`): with a light guide the list is its wavelengths, and "+", "-" (`ask_for_new_wavelength`) and λ edit them. must fit a 13" screen (`test_field_editor_fit`: no box outside a parent). Boxes are `BOX_HEIGHT_PX`; the values take their layout's height; `MW.showEvent` gives the pane the editor's least height; the editor's least width is measured in `__init__` after its nested layouts are invalidated (stale, it pushed the pane out of the heading row). "Light" switch (beams, object points, light guide `GUIDE_LIGHT` with its own boxes `GUIDE_CONTROLS` -> `set_guide_value`, #330, and under them `fibre_sketch.FibreSketch`, its wavelengths in `guide_wavelength_list` in the list's place (`list_stack`, `show_guide`); tissue phantom), value sliders (`VALUE_CONTROLS`), fld list ("λ" button: `ask_for_wavelengths` / `set_wavelengths_from_text`, every angle at each wavelength, #137), colour and ray
  settings ("Colour by" has an "Automatic" entry, text "Automatic (by angle)" while on, #284);
  emits `fields_changed` and `drag_finished`, and `refused` (to the status bar) for an
  edit the model refuses, e.g. a wavelength a black box has no data for (the form then shows the
  field again); `is_dragging` (part of `MW.is_dragging`). With scanners (`scanners.has_scanners`) the light is beams only: `show_light_kinds_allowed` greys
  the other "Light" entries (item disabled, `BEAMS_ONLY_TIP`), and `show_scan_set_values` greys
  the beam's angle and offset boxes (`SCAN_LOCKED_ATTRIBUTES`; room kept), the table's angle
  column (`FieldTable.may_edit`) and the context bar's angle and y offset (`FieldSettings.refresh`);
  width, wavelengths and profile stay editable. Core refuses the same (`scanners.check_may_set`,
  `check_light_may_change`). The beam
  profile's drop-down is in the settings panel for beams and beside the guide controls for fibre
  (`show_profile`, #133). "Round across the beam" box
  (`round_box`, `show_round_across_beam`, #208): beams only, hidden under fill stop.
  `show_tilt_in_x` (#210): a label only (no slider) when the beam has `angle_x_deg`; set it with
  `Bench.set_field`. A beam's `offset_x_mm` has its own "Offset x" row below "Offset y" (#399);
  both greyed with scanners. "Fill [n] % of the stop"
  (`fill_fraction_row`, `fill_fraction_box`, #204) shows while the flds fill the stop; `round_box` hides.
- `lens_browser`: catalogue search tree + filters (`LensFilterControls` live above the tree in the left CatalogueDrawer:
  |f|, diameter, vendor, the vendor's coatings). Only same-focal-length replacement filters by sign. Emits `CatalogEntry` objects (a mirror is a row too, in the categories "Mirrors", #534, and "Off-axis parabolas", #481; `ToolActions.on_catalogue_lens_chosen` places it as a mirror through `OM.make_catalogue_part`; replacing a lens hides mirrors, `LensFilter.lenses_only`). Placement clears the choice but keeps the drawer open. A complete
  design's row shows its `short_name` and type; every black box is listed (`LensFilter.keep_black_boxes`), faded and not
  selectable where the beams' wavelengths do not suit it (`selection.is_usable`), its type column saying what it needs; the open list follows the beams (`ToolActions.tell_browser_the_wavelengths`); its part number is in the tooltip, with what
  its source states (`stated_values_line`: NA, WD; `immersion_line`), its `provenance_line` (catalog.md) and its `notes` (#318). A diameter
  group's rows are built when it is first opened (`_fill_group`; `shown_entries` is the list,
  `_lens_items` only the rows built). The last column holds the count on group rows. A slider's free end never limits the other's
  span (`ChosenRange.chosen_limits_mm`).
- `tool_palette` (`Tool`, `TOOL_DETAILS`; a button may hold a family of tools (`TOOL_FAMILIES`, named in its tooltip after "Corner:",
  `FAMILY_OF`): the Lens button `LENS_FAMILY` (catalogue lens L, beam expander (no key; `custom_parts_panel.EXPANDER`, its list is in the custom parts drawer, #628)),
  the Custom button `CUSTOM_FAMILY` (custom lens, custom mirror, custom ETL (`custom_parts_panel.TUNABLE`, form `tunable_lens_form`;
  its power and focal length on the bar, `focal_length_box`), saved assembly; #368), the
  Aperture button `APERTURE_FAMILY` (aperture, obstruction), the button under Window `POLARISATION_FAMILY` (half-wave plate, quarter-wave plate, linear polariser, beam splitter cube, #592); Objective (#587), Window and Immersion have buttons of their own; chosen by corner click or right-click,
  one tool shown at a time (`show_in_button`), family shortcuts (U, A B) as `QShortcut`s since a
  hidden action takes none) `tool_actions` (`ToolActions.choose_tool`,
  `on_element_selected`) `tool_icons` `context_bar` (`ContextBar`): tools, what they do, their
  icons (38 px ink drawings on the 40 px palette and in menus, medallions in the context bar); settings of a selected paraxial lens or aperture (`aperture_slider`). The paraxial page's
  checkable "Aberrations" button shows or hides the aberrations panel (#323, below). The custom
  parts (#368) and the objective (#587) have no context bar page: their controls are in their drawers.
- `palette_frame` (`PaletteFrame`, `PaletteShadow`): places the palette (not in a toolbar area, which cannot overlap the context bar or footer) and its soft shadow. The window cannot be made too short to show every tool (`shortest_below_bar_px`, the height of `MW.palette_room`; about 580 px with 13 buttons). The palette paints its rounded body and the chosen tool's tile and edge marker itself (`ToolPalette.paintEvent`); the central column keeps `PALETTE_WIDTH_PX` free beside the workspace. The lens and parts drawers (`CatalogueDrawer`) continue it: same colour, rounded right-hand corners (style), and the same shadow (`shadow_picture`, cast evenly above and below too); they overhang the analysis row by `OVERHANG_PX` top and bottom, so their edges miss the bench's and footer's rules.
- `file_actions`: File menu (Re-import Original ZMX is enabled in `update_title` by `OM.can_reimport_original_zmx`; Import ZMX and Open Recent of a file with several configurations ask which one, `zmx_configuration_dialog.ask_configuration`, #524), and the example submenus of Help (`EXAMPLE_MENUS`). `step_export_dialog`: `StepExportDialog`, which rays a STEP file
  gets. `svg_export_dialog`: `SvgExportDialog`, File > Export > Export SVG (`picker_order` lists the checkboxes: `FIRST_KINDS`, a separator, the rest by name; `EXAMPLES` supplies captions on hover or keyboard focus, overwrite prompt; writes in the report worker held by `FileActions.svg_process`, stopped by `FileActions.stop`; see report3d.md `r.svg_figures`). `recent_files`: the files of File > Open Recent (Qt-free JSON in
  `~/.raycrafter`; GUI tests redirect it in their `conftest.py`). `lens_replacement`: replace actions. `gap_optimiser`: collimate/focus
  dialogs. `report_actions`: live report. `view_3d`: `View3D`, the 3D view (draws `c.scene`), docked or detached; its buttons are
  `bar_controls.rounded_button` with property `plain` (shaped as Bench and 3D, uncoloured); the last of them are left out where the view is too narrow (`resizeEvent`).
- `return_pass_actions`, `return_pass_marks` (#588): return_pass.md, "Window".
- `docked_views` (#499): `DockedViews` (`MW.docked`) shows the bench list or the 3D view (one at a
  time, `DockedView`) in place of the middle and right panes; the left pane stays. Its `area` is
  not in the grid: it lies over the covered widgets (`place_over`: middle pane, `editor_rule`,
  `bottom_right`, kept sized while hidden by `setRetainSizeWhenHidden`, set after their size
  policies) and follows them (`fit_area`, event filter); over the middle pane only while the
  illumination editor is open (`arrange`, called by `MW.show_in_bottom_right`). Switched only
  by `DockedViewButtons` (Bench and 3D, after the mode buttons in the Analysis row; apart, not joined as those are, #514;
  dark blue `VIEW_BUTTON_INK` via property `docked`; Bench has Ctrl+B; the lit one clicked =
  plots; no View menu items, Rob 261222). Covered
  panes are not computed (`covers` in `MW.is_in_front`); `MW.show_tab` of a covered plot brings
  the plots back; on hiding, the middle and right panes are updated. Costs: bench list refreshed
  on the fast path only while shown (`refresh_bench`), 3D scene on the slow path only while shown
  (`refresh_3d`); the 3D view (OpenGL) made on first show. Remembered (`SHOWN_KEY`).
  Detach (the view's top right button) moves the same `View3D` into `View3DWindow` (non-modal
  QDialog, own undo keys): `detached` is True and `shown` is not VIEW_3D, so `covers` is False
  while `refresh_3d` goes on. Close or Escape there attaches; 3D raises the window;
  `close_view_window` when MW closes. Not remembered. The GL items survive the move only with
  `AA_ShareOpenGLContexts`, set in `gui.app` before the application is made.
- `bench_viewer`: `BenchViewer`, docked (`docked_views`); its tree keeps Delete/Backspace from
  `MW`'s delete-under-pointer shortcut (`eventFilter`, ShortcutOverride). List of lenses/flds with API indices (Index header's tooltip); the asm or live
  instrument an element is in (`assembly_text`, #398) in its Details; an element's
  name is edited by double-click (`name_requested` -> `MW.name_element`; blank = usual name);
  sections Elements, Fields, Other (the IP; more may join it); `BenchRowDelegate` draws section bands
  and a selection mark. The lower left Delete action names its target.
- `agent_link`: window end of the agent link (server is `ct.link`); runs agent and connected
  Bench calls on the window's OM, on the Qt thread, except slow analyses, which go to
  `ct.tool_process` (scripting.md). Requests run in the order they came; an editing one waits while a menu,
  drop-down list or modal dialog is open (`menu_or_dialog_is_open`, #516: a menu holds element indices) or something is dragged (`MW.is_dragging`, #531), so give a new
  dialog that acts on an element `exec`, or look the element up again when it closes.
  "Lock focus" (#515): `_show_edit` switches it off after a tool that placed the IP itself, refocuses before the reply goes out
  after any other edit, and treats new/load as File > Open (`FileActions.show_replaced_design`), `choose_design` as the
  design bar (`DesignBar.show_chosen_design`). New/load during a lesson ends it, with a note (#531; `LessonActions.end_lesson(bring_back_design=False)`;
  refused if the user's own design, set aside, is unsaved, without `discard_unsaved`); a loaded file joins Open Recent (`FileActions.remember`).
  No agent call may open a dialog. An edit that leaves the OS as it was but for the selected field (saves, `select_field`) redraws
  without `show_new_design`, so a gap being typed or a ghost stays (#519); one that raises part way is drawn as far as it went. `agent_activity`: `AgentActivity`, the moving bar in the
  status bar while one of those runs. It also serves Open in RayCrafter (#292): `open_from_browser`, and
  `MW.agent_link` (set by `AgentLink.start`) so Help > Comparison with Zemax (web) can put the port and browser token
  in the URL fragment (`about_dialog.evaluation_url_with_link`); without the link (`--no-agent-link`) it opens the plain
  address. Test: `test_open_from_browser`.
- `elided_label`: labels that never show part of a number (one that lost its first digits reads as another):
  `ElidedLabel` ends in "…" (`shortened`, also for `CurrentFirstComboBox`), `WholeLabel` (a plot heading's
  readout) shows all or nothing.
- `scrolling_dialog`: `ScrollingDialog`, the base of any dialog that may be larger than a small screen (911 x 512 px):
  `lay_out(content, footer)`, the content scrolls, the buttons stay; it opens at the size its text needs, not at Qt's
  two thirds of the screen, and grows with its content until the user resizes it. The scroll area never takes the focus
  (a dialog's first box must be ready for typing). `ContentScroller` alone for a window
  (`SearchWindow`) or a panel (`InstrumentPanel`).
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
  `OM.fit_beams_to_lens`. A live instrument's lens is shown greyed (`show_lens(editable=False)`)
  with the note "Part of the <name>: Detach it to edit" (#398). Refreshed on the slow path while open (note, wavelength; ~6 ms). Test
  `test_aberrated_lens_editor` (toggle moves nothing, stays open, fits at 1150x750 and up).
  "Colour by height" (#360; box in the Fill/Petzval row, `show_colour_by_height`): `AberrationActions.colour_by_height`
  (ticked, panel open, `c.height_colours.colour_by_height_reason` empty) and `drawn_ray_count` feed MW's fast path
  (`trace_fast` ray count, `SV.colour_by_height`: a curve per height class, `SpotPanel.show_result(by_height)`,
  `RayFanPanel.height_dots`, `FocalRaysPanel.refresh(by_height)`: 7 rays, a line per height); ticking -> Rays
  mode, spot, ray fan and focus rays in front; `FieldEditor.set_drawn_ray_count`
  greys the rays box at 7. Not in the file or undo; closing the panel or a 2nd fld unticks it (on the slow path).
  Ray fan and focus rays live (#360, Rob: always): drawn on the fast path whenever in front (~1 ms each),
  never faded during drags; also on the slow path.
- `bar_controls`: the context bar's building blocks: `number_box`, `drop_down` (both
  `BOX_HEIGHT_PX`, text right-aligned), `group` (a label `LABEL_GAP_PX` from its controls),
  `page_row` (groups `GROUP_GAP_PX` apart). Every page is built from them (tested).
- Widgets: `range_slider` `scaled_slider` (`ScaledSlider`, `CentredSlider`) `aperture_slider`
  `hue_strip` `undo_keys`.
- `two_photon_panel` (#595): `TwoPhotonPanel`, the "Two-photon" tab: `SpotView` (`SpotPictures`: the side
  view upright at the right, light from above, x/y at the top left, one scale; `SpotText` under x/y, headed FWHM) or `ScanView`, by the heading's buttons. `refresh` traces, then a `_Worker` thread
  sums; `stop` on a change, a drag, closing, or hiding it (`showEvent` starts it again). A view gone back to is not worked out again.
  `SpotView.arrange` gives the text the room it needs and the pictures the rest (none under
  `SMALLEST_PICTURE_PX`; then the text scrolls if it must). Notices (what to put right; where a scan has no spot) are `_notice` labels. Its plots ask for no height (`Ignored`), else the workspace takes it from the bench. Only while in front, after changes settle. Greyed only with a light guide: `message`
  says why there is nothing. `wait` is for tests.
- `light_sheet_plot` (#439): `LightSheetPlot`, a light sheet's FWHM (solid) and 1/e^2 width (dashed)
  against z, the waist a dot, its length a band (`c.light_sheet`).
- `section_switch` (#449): `SectionSwitch`, the y/z pill ("y/z" names the section shown,
  "x/z" the other; there is no axis glyph any more, #498); its place is `view_buttons`'; `SideView.section`, `SideView.drawn_state` (`c.section_view`) is what
  the side view, its image surface, detector and media draw, and (#576) `mirror_graphics`, the folded view,
  the ghosts (`Placement.section`); one element alone: `drawn_element` (picking). Every straight design has both
  sections. Folded, `refresh` greys the pill if the other section has a fold out of its plane
  (`folded_refusal`), and shows the other if only that can be drawn, going back on Unfold (`straight_section`).
  A design opened (New, Open, Import, an example) that scans only in x is first shown in x/z, and the view goes back
  for the next (`show_opened`, `c.scan_view.opening_section`); no edit, undo or placing turns it.
  Texts that name a direction come from the design's own element, never the drawn one.
  The teaching overlays are y-z only: hidden while x-z is shown. Not saved, not in undo.
- `current_first_combo`: `CurrentFirstComboBox`, the drop-down (styled list; entries never
  reorder, the name is historical). Every drop-down is one
  (CLAUDE.md "GUI conventions"; `test_gui_conventions`).
- `style`: style sheet (`$name` colours filled in from `raycrafter.palette`), `app_palette`,
  `style_plot`, `force_light_colour_scheme`. `style_plot` also switches off pyqtgraph's SI-prefix rescaling (no "(x0.001)" in labels); put the unit in the label. `label_axes_inside` puts the axes' names inside the plot at the axis ends (Spot, Field of view; Rob 261213: more room for the plot). A new colour goes in `palette`, not here.
  `app`: `main()`, `fit_to_screen`. `app_icon` (`make_app_icon`, set right after the `QApplication`, before the slow imports, so the macOS Dock shows it from the start; imports only Qt and `palette`). `splash` (`StartupProgress`: each start-up step is printed and shown in the strip below `gui/assets/splash_art.png`).
  `about_dialog`, `compile_notice` (tells the user numba is compiling), `update_notice` (`UpdateChecker`,
  `UpdateNotice`, `close_and_run`: new-release line in the status bar and Help entries, #329; logic in `raycrafter.updates`),
  `cad_install` (`offer_cad_install`: File > Export STEP without the CAD library offers install + restart, #329),
  `windows_shortcuts` (Help > Create desktop and Start menu shortcuts, Windows only; `.ico` drawn from `make_app_icon`;
  logic in `raycrafter.shortcuts`; `app.log_without_console` since a shortcut runs pythonw).

## The update path (read before adding anything that computes)
1. Any change -> `MW.request_update(undo_merge_key=None)`: a 0 ms single-shot timer, so a burst
   of drag events = one recompute.
2. Fast path, `MW.recompute_and_redraw`: IP lock, refocus if "Lock focus", record undo (only if
   not dragging), `OM.trace_fast` (all flds in one trace), SV redraw, spot and
   through-focus plots if in front (`MW.draw_live_plots`; a hidden one is in `MW.undrawn_plots` and drawn by `MW.update_pane` once shown, #519), teaching overlays if any are on (10-20 ms), readouts. Times shown in
   the SV corner. With a separate EP (#245) the spot and through-focus come from a second trace,
   `OM.trace_at_evaluation_plane` (the SV keeps the whole design's), and while the EP itself is
   dragged the plots in view are recomputed too (`MW.update_shown_plots`, not faded), if
   they took no more than `LIVE_PLOTS_BUDGET_MS` last time (`MW.shown_plots_ms`: the sum of `MW.plot_update_ms` of the panels in front); slower ones fade as
   in other drags. With the Detector tab showing,
   the same trace carries its rays (`DETECTOR_RAYS`; fewer while dragging).
3. While `MW.is_dragging()`: no SV refit, no slow-path readouts (last values kept), no
   stop check, no undo record; slow plots faded (`STALE_PLOT_OPACITY`).
4. Slow path, the parts `MW._slow_path_parts` lists, each in an event-loop turn of its own (`MW._update_next_slow_part`; the window answers in between, so **keep a part under ~0.1 s** on a bench of 120 surfaces; `slow_timer` is active until the last), after `SLOW_PLOT_DELAY_MS` (120) or on release. Start it with `MW.start_slow_path` (from the first part), never `slow_timer.start`; `MW.update_slow_plots` does all of it at once (tests, scripts). `g.exact_spots` waits while it is under way. The parts: focus guides, f-number and
   collimation (`StatusReadouts.show_settled`; at once only for a new design), focus notice, SV
   rays antialiased, live report, 3D view (if docked and shown), plots that mean nothing greyed out
   (`MW.update_tab_availability` -> `analysis_panels.grey_out_tabs`, given the selected spot of
   `MW.settled_trace`, the last exact redraw's, so it is not traced again; the reason as the tab's
   tooltip; 4-10 ms), and the plot in front of each pane (`MW.update_pane`, via `MW.plot_updates`; the right
   pane only while no tool panel covers it, `MW.is_in_front`);
   the design bar, glass readout and the image window's "stale" mark. Footprint, RMS against
   field and back aperture take ~7-9 ms each on a small design (M-series Mac); Strehl against
   field about 200 ms on the telescope examples.

5. Safety net (#277, #517): the fast path runs through `g.safety_net.run_guarded`, each part of the slow path
   (a line in `_slow_path_parts`' list) and each plot (`MW.update_panel`) through `run_part_guarded`. A new slot
   that computes should be called from them, or accept that only `install_excepthook` catches it. A specific
   refusal (`ValueError` with a reason) must still be caught where the edit is made; the net is
   the fallback for what no rule refuses yet.

## How to add
- A `Bench` call from the iPython prompt arrives through the link like an agent's (scripting.md):
  it needs a `DesignTools` tool, nothing here.
- Anything visible: first read `visual_design_templates.md` (Rob's look rules).
- An analysis plot: panel class in `analysis_panels`; slow path unless the user watches it
  while dragging; a key in `AnalysisPanes`' tabs (`MW._build_widgets`) and in one stage of
  `g.analysis_modes.STAGE_PANES` (Summary follows); its update in `MW.plot_updates` (computed only
  while in front); fade it during drags (`slow_plot_fades`); its reason in `MW.update_tab_availability`.
- A context bar page: `bar_controls` (`page_row`, `group`, `number_box`, `drop_down`); show
  or hide whole groups. Pills and the style's colours come from the style sheet.
- A bench action: OM method first (bench.md), then a menu entry (`MW.build_element_menu` /
  `build_gap_menu`) or a tool (`Tool` + `ToolActions` + icon + context-bar page). Show a refused
  edit's `ValueError` in the status bar for `STATUS_MESSAGE_MS`.

## Rules and pitfalls
- Add tools return to Move after placing (`ToolActions.on_placement_finished`); the
  Immersion tool after it has filled a gap (`fill_clicked_gap`; Rob, 2027-01-02: a further click filled another by accident).
- One thing is selected at a time: an element, the detector, the image plane
  (`SV.image_surface.selected`) or a filled gap (`SV.media.selected_gap`).
- A new element kind (checklist step 6 in README): `Tool` + `TOOL_DETAILS` + icon, a context
  bar page (`ContextBar.page_of_tool`), `shape_for`, `ghost_colour`, `element_colour`,
  `element_index_at`, the element menu, `BenchViewer`, `axis_ranges`, the report's figure. Grep
  `isinstance(..., PlacedAperture)` and `PlacedLens` in `g.*`.
- MW holds no optical state beyond what it draws; all edits go through OM.
- Measure anything added to the fast path (SV timings, View > Show timings). Must stay smooth on Rob's slow Windows PC.
  The SV "draw" time leaves out Qt's painting: time `side_view.grab()` for that.
- Antialiased lines wider than 1 px paint tens of times slower. Many or often redrawn lines are
  1 px, or have antialiasing off (`curve.opts["antialias"]`). SV rays: above 15 in total,
  aliased until `SideView.set_rays_settled(True)` (slow path); see `g.ray_curves` for the rule.
- SV refits its axes only when nothing is held, so they never move under the mouse.
- A new draggable control: give it `is_dragging`, `end_drag` and `drag_finished`, add it to
  `MW.is_dragging`, and request an update on release.
- Tests run headless (`QT_QPA_PLATFORM=offscreen`; on Windows conftest also sets `QT_QPA_FONTDIR`, else Qt finds no fonts). Windows made in tests are kept alive for the
  session (`keep_windows_alive`): garbage-collecting or deleting them crashed Qt.
- macOS: context bar lives in the title bar (`put_in_title_bar`); light palette forced.
- Tool icons are drawn in code; the app icon is an image file. Where splash, icons, colours and fonts live:
  `branding.md`.
- The window can be made as small as 1366 x 768 at 150 % (911 x 512 px, `test_small_screens`): `PLOT_MIN_SIZE_PX` is small for
  it, and the tool palette's icons shrink in a low window (`ToolPalette.fit_icons`).
- Everything must fit a small laptop screen (about 1150 px wide, tested): nothing may force it
  wider or push tool settings into the context bar overflow. A long label needs `setMinimumWidth(1)`; each analysis heading opens the plot choices.
  `g.app.fit_to_screen` (called in MW's constructor, before the menus create the native
  window) stops it opening larger than the screen, and places it inside it.
- Switching named designs keeps what the user is comparing with (#247): `design_for_bench` sets the new bench's
  selected fld to the equivalent of the old one (`equivalent_field_index`: same kind and angle/height, nearest
  wavelength; else same number if the fld counts match; else 0). Panel state lives in the widgets, which a switch
  does not rebuild (tabs, footprint surface by key, options, zoom): do not reset it in `show_new_design`. Reset only
  what belongs to the old design (side-view element selection, last placement, status text).

## Log
In `log/gui.md`: read it only before changing or reversing a decision; add new entries there.

- `g.result_files`: the *Save* button of the results (file, ticked benches, all benches; #620). In the list a design's builds
  are bars (`search_list._paint_builds`), with a dashed line for perfect alignment (Rob: no other line). Figures are said in few
  words there: a long one takes its room from the drawings and the bars.
