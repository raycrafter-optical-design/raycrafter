# report3d: HTML report, live report, 3D scene, shared drawing geometry

## Scope
`r.*` (incl. `r/assets/`: three.js 0.160.0), `c.scene`, `c.scene_camera`, `c.plot_geometry`, `c.element_drawing`, `c.mirror_tags`, `c.scan_view`, `c.scanned_light`, `c.svg_export`, `r.svg_figures`, `c.fold_path`,
`c.folded_drawing`, `c.cube_ways`, `c.focus_guides`, `c.phantom_layout`. GUI ends:
`g.report_actions`, `g.view_3d` (gui.md).
Tests: unit `test_scan_pictures` `test_svg_export` `test_svg_figures` `test_comparison_summary` `test_tolerance_charts` `test_report_linked` `test_scan_fields` `test_report_header` `test_report_sections` `test_chart_specs` `test_scene` `test_plot_geometry` `test_box_shells` `test_fold_path` `test_folded_drawing` `test_focus_guides` `test_phantom_layout` `test_black_box_stamp` `test_live_report` `test_late_panel` `test_light_guide_front_ends` (+ `test_report_browser`: live Save)
`test_view_3d`;
integration `test_report.py` `test_report_browser.py` (playwright, skipped without a browser) `test_tolerance_run.py` (tolerance report, worker, Monte Carlo); gui `test_report_3d`.

## Map
- `c.box_shells`: the housing outline of a black box, from the maker's drawing or STEP file (`box_shell`; every
  packaged box). Picture only; drawn by the side view and the report's ray diagram, not yet by SVG,
  folded view or 3D. `l.cousa`'s lenses are drawn in the same housing (`is_cut_open`: no knurling), which grows with
  its collar.
- `c.plot_geometry`: geometry and label text used by both GUI and report (`axis_ranges`,
  `detector_outline`, `footprint_view_half_width_mm`,
  `back_aperture_view_half_width_mm`, `circle_outline`, `collimation_text`, `focal_length_text`, `overlay_plane_labels`, `length_line_heights_mm`,
  `stop_warnings`, `ray_polylines`, readout text
  such as `f_number_text`). Change a drawing here once.
- `c.element_drawing`: how each element is drawn and labelled, for both GUI and report:
  `lens_outline` -> `LensOutline` (a black box: narrowing to its output end, so which way round it is shows, and with a vendor stop its blades on the input plane, #294, #299), `black_box_stamp` -> `BoxStamp` + `stamp_font_px` (the name across a black box, window and report), `engraved_trace` (under it, infinity sign + rays meeting on the focus side; `BoxStamp.focus_direction`), `medium_regions`/`gap_outline` (media, #187), `aperture_blade_mm`. A mirror's drawing: `mirror_outline_mm`
  (the face seen from the side, true angle and size; a curved one's profile as the unfolded path
  sees it, `c.fold_mirrors.face_profile_mm`; `axis_ranges` counts its height and reach),
  a central hole (an obstruction on the face: `c.fold_mirrors.hole_radius_mm`, `is_mirror_hole`,
  #456) leaves a gap, and the obstruction is not drawn,
  its texts `mirror_text` `mirror_size_text` `mirror_turn_text`, and
  `TURN_DIRECTIONS` (named by where the light goes: 0 deg is +x, 90 +y, 180 -x, 270 -y). The report draws a
  mirror with `ray_diagram_figures.draw_fold_mirror` (same look as the window, which has only hover tags).
- Benches that scan, in the report and `Bench.plot("ray_diagram")` (`section="auto"`, the default): `c.scan_view.scan_views`
  -> a `ScanView` per section scanned in (x-z on top), with only the scan's ends and middle as fields, the other
  scanner at rest, coloured by `field_colours.scan_colours`; `r.scan_figure.draw_scan_diagram` draws them, z and height to one
  scale. It draws the edges and middle of the light that gets through, and faintly where a beam's edge is stopped.
  `section="y"/"x"` = one section with every field (`draw_ray_diagram(section=)`; compared designs share one,
  `comparison._compared_section`). Both draw with `ray_diagram_figures.draw_bench`.
- `c.mirror_tags` -> the words of the mirrors' tags: "X galvo", "resonant", "X and Y galvos" (one tag for a pair; the
  user's own name wins), never "fold"; a fold only where it turns out of the plane drawn. `r.tag_placement.place_tag`
  finds each a place clear of tags, rays and lenses, with a leader line if far. Draw everything else first.
- `c.scanned_light.drawn_light`: a scanner's traced point is on the unfolded face, so a line to it is not the way the
  light came; drawings (side view, SVG, plots) turn the ray where its ways in and out meet. Drawing only. Not in
  the folded view, which has both coordinates.
- `c.svg_export`: the side view's rail as an SVG to edit in Affinity (`OM.save_svg`; the window's File > Export > Export SVG reaches it through `r.svg_figures`): its
  own writer over `plot_geometry`, a named group per field, element (assemblies nested) and plane, in mm,
  no text (Rob), background, grid or gap dimensions. A new thing drawn on the side view goes here too.
- `r.svg_figures` (#364): File > Export > Export SVG writes `STEM_<kind>.svg` per graph (`write_svgs`, `svg_file_name`): the bench
  (`BENCH_KIND` "2D_bench") by `c.svg_export`, every other kind of `SVG_KINDS` (= `figures.PLOT_KINDS` less `LEFT_OUT_KINDS`: the ray diagram, as the bench shows it, and five plots Rob left out; the bench
  covers it) by `draw_named_plot` + `savefig`. `unavailable_kinds` greys out graphs (the window's `unavailable` reasons, not
  re-traced; no detector; no back aperture marked). Done in `r.report_process` (`ReportProcess.write_svgs`, request key
  `SVG_REQUEST_KEY`), never in the GUI process. The window's "Zero on axial focus" (#443) and "Spot centroid" go with the request (`figures.PlotChoices`). Window: `g.svg_export_dialog` (gui.md); thumbnails in `gui/assets/svg_thumbnails/`
  by `scripts/make_svg_thumbnails.py`. A new plot kind: add it to `KIND_LABELS` and the `g.svg_export_dialog.EXAMPLES` captions, then run the script.
- `c.phantom_layout`: what lies between a tissue phantom and the objective, for the field panel's sketch
  (`phantom_layout` -> `PhantomLayout`: coverslip by `scattered_collection.has_coverslip`, its glass and
  thickness, the gap in front of `objective_front_element` (as the analyses) and its medium, and `between`:
  any other gaps and windows (`Layer`), walked as `_flat_layers` does; 2p_tissue_phantom #71). Drawn by `g.phantom_sketch`.
- Beam splitter cubes (#592): `fold_path.folds` lists the mirrors and the cubes that turn the light (`Fold`; `folds_path`). OL has no
  surface at a cube's diagonal, so `scene.rays_in_space` adds the point where each ray meets it (`_with_diagonal_row`).
- `c.fold_path`: where a folded (mirror) path is in space: `legs`, `to_space`, `to_path`,
  `directions_to_space`, `is_folded`, `is_in_side_plane`, `image_is_turned_over`,
  `is_mirror_shadow` (an obstruction where a tilted mirror of another leg is, e.g. a Newtonian's diagonal:
  the folded and 3D views leave it out, #513),
  `mirror_face_point_z`, and the one sentence that says the real image is mirrored,
  `image_orientation_text` (+ `ORIENTED_PLOTS`; analyses.md "Fold mirrors"). Axes after a mirror
  are its mirror images (left-handed after an odd number, as Zemax's local axes).
- `c.folded_drawing`: the side view's outlines and rays put on the folded path, in the side
  view's plane (`folded_drawing` -> `FoldedDrawing`; nothing drawn, `in_side_plane` False, if a
  fold leaves it; `ElementDrawing.stamp` for a black box). Legs as `c.scene` (it reuses `rays_in_space`), so 2D and 3D agree. Drawn by
  `g.folded_view`; the report's ray diagram and lesson pictures stay straight.
- `c.focus_guides` (#495): faint rays from each off-axis parabola's parent focus (`collimates`)
  to its rim, parallel for RFL/3 on its other side (`focus_guides` -> `FocusGuide`;
  `straight_polylines`, and `folded_polylines`, split where a ray crosses a mirror's face). OAPs
  only: a lens's or on-axis mirror's two foci are equally real (Rob 261222). First order, no ray
  traced. Drawn by
  `g.focus_guide_lines` (gui.md); not in the SVG, the report or 3D (a view aid, like the
  teaching overlays).
- An obstruction (#374) is drawn alike everywhere from `c.element_drawing.obstruction_lines_mm`
  (side view, SVG, report, folded view: body thick, vanes thin, out to
  `c.obstructions.drawn_reach_mm`) and in 3D by `c.scene.obstruction_object` (kind `OBSTRUCTION`).
- A cage cube (#450) is drawn cut, from `c.cage_cube_drawing.section_cut` on its front section
  only (side view, report: engraved brass), and whole in 3D (`c.scene.cube_object`, kind
  `MOUNT`, report layer "Mounts"). The report's table gives it one row. See optomech.
- `c.cube_ways` (#592): the first 15 mm of the light a beam splitter cube does not send along the design, and the share going each way.
  `cube_ways(state)` (shares, `c.polarisation`; no trace; a cube that sends all one way is left out), `ways_drawing` (straight, or folded with `legs`), `aside_in_space` (3D).
  **Rule**: a cube is its own mirror image in its diagonal, so on the leg behind it the other way out is always towards `turn_deg`, whether the design turns or not; a ray's stub is the mirror image of how it goes on. Light going back along the design's own (to the source) has
  an arrow, no lines (`_is_along_the_path`); out of the page: a ring with a cross or dot. Drawn by `g.cube_ways_marks`, `r.cube_ways_figure`, `c.scene.cube_way_objects` (dashes cut from lines, paler colour: the viewers have neither dashes nor see-through lines; no words). On a long bench the report's words would lie over each other: `r.tag_placement.move_if_covered` then moves them, once the tags are placed (`clear_cube_words`). Tests: unit `test_cube_ways`.
- `c.scene_camera`: where a 3D view looks from, for `g.view_3d` and `r.viewer_3d`: a bench folded upwards lies on its
  side in the opening view (`is_tall`, `to_view`), at the angle that shows it largest (`opening_view`, `best_oblique_angles`).
- `c.scene`: bench -> 3D meshes and polylines (`build_scene`), JSON form `scene_to_dict`;
  a cylindrical or rectangular lens is meshed over its own outline and turned (`_shaped_lens_parts`,
  #365), a rectangular aperture is a flat frame (`_rectangular_frame`, #23). In 2D a cylinder is drawn as its y-z section (`c.cylinders.side_section` in `lens_outline`),
  stamped with its power's direction, "cyl y" or "cyl x" (`cylinder_stamp`, `cylinder_text`).
  A tilted plate (#425) is turned about its centre in 3D (`_tilted`) and drawn in 2D by
  `c.plate_tilt.plate_section`: far rims faint and dashed (`LensOutline.faint_lines`, also in
  `r.ray_diagram_figures`, `c.svg_export` and `c.folded_drawing`'s `thin_lines`).
  (`raycrafter-scene` v1; a `SceneObject` has a kind, e.g. `LENS`, `MIRROR`, `DETECTOR`). Drawn by
  `g.view_3d` (pyqtgraph.opengl; `LINE_WIDTH_PX` per kind) and `r.viewer_3d` (three.js).
  With mirrors every mesh and line is put in space by `c.fold_path.to_space` (`in_space`,
  `rays_in_space`); not changed without mirrors. Rules: an element is on the leg given by its
  place in `elements` (mirrors before it), never by z; the source plane is on the leg after the
  mirrors with `z < source_z`, image plane and detector on the last leg. A ray's row r is on the
  leg of the mirror surfaces below r (row = surface number; a fold mirror's row is its face point,
  same on both legs; a curved mirror's row is recorded unfolded, so it goes on the leg after, #373);
  row 0 is the source's leg. The folded drawing puts a curved mirror's (unfolded) profile on the leg
  after it too; 3D draws its real face on the leg in front (`_curved_mirror_object`, a solid of
  revolution; an off-axis parabola, #376: `_off_axis_mirror_object`, its true cut-out, the face grid of
  `c.off_axis_parabola` and walls along the parent axis, its back behind `face_depth_range_mm`; face, wall and back meshed
  apart so the rims stay sharp, as a lens's, #385; side and folded views draw its unfolded rim,
  `rim_points`); STEP writes the same solids (cad.md, #385). The axis bends at each mirror's axis point.
  A curved image (#191, #195) is a cap of its surface in 3D and a solid curve with a faint vertex line
  in the ray diagram (`image_profile`, `image_half_height_mm`). The detector follows the
  surface in 3D (`scene.detector_object`; a named one's housing: `housing_object`), the ray diagram and the SV.
  A mesh on a left-handed leg has its triangle order reversed (outward normals; the viewers
  draw both sides, so it only matters to code reading the normals). A mirror is a plate
  (`mirror_object`, `MIRROR_THICKNESS_MM` behind its face, away from the light), `palette.MIRROR`.
  A scanning mirror part way along the path (#388) is drawn at
  rest with its face faint at the ends of its scan (`swing_objects`; ray diagram
  `draw_fold_mirror`, SVG, folded drawing's `thin_lines`: `element_drawing.mirror_swing_outlines_mm`),
  not at the selected fld's angle.
  Viewers fit the camera to `Scene.bounds` (app) and the scene's bounding box (report), so the folded design is framed. The data
  format is unchanged (v1): "mirror" is only a new `kind`, which the viewers treat as any other.
- EP (#245): `r.figures.EVALUATION_PLANE_PLOTS` are drawn by `draw_named_plot` on `evaluated_state`, captioned at
  the top (also "seidel", #249; `draw_image_simulation` captions itself). `r.html_report`: the main part runs on `at_image_plane(model)` (coupled copy); a separate EP adds
  `evaluation_plane_section` (spot, PSF, MTF, ray fan, field curvature; `EXPLANATIONS["evaluation_plane"]`)
  and an "Evaluation plane" chip; the RMS radius, image height and Airy radius chips are the EP's then, the section giving the IP's (#283).
- Instruments (#377): one "Instrument" chip each in `build_report_html`, `c.instruments.describe` (name, kind, inputs, results).

- Page frame (report redesign stage 2): `r.theme` (`report_css()` = the CSS variables of the one look, the app's
  warm paper from `palette` (`SHEET_VARIABLES` on the cards, `DESK` behind them; no dark theme, Rob 261206) +
  `assets/report.css`; every page style comes from it),
  `r.report_page` (`page_html`: head, the sticky bar of section names, `<h1>` = the
  design's title, scripts), `r.report_sections` (`SECTIONS`, `CARDS_OF_SECTION`: each card is found by its
  `data-card` key and put in a section, `parts_html`; a card nobody listed goes to "More", a test forbids it; the
  evaluation-plane grid is the last part; its cards' ids are `card-ep-<key>`, `html_report.EVALUATION_PREFIX`, as the
  image plane's have the same keys). `report.js`: folding (kept in `sessionStorage`, so the live report keeps it; any
  link into a folded part opens it), scroll-spy, print (every part open, the 3D canvas as an image). Title: `build_report_html(model, title)`, default the project file's name, with ": design" where the file has several (`html_report.report_title`); `Bench.write_report` and the live
  report (`LiveReport.set_design(state, title)` -> `report_title` in the request) pass it.
- Header (stage 3): `r.report_header` (`key_numbers` = the large numbers, `focal_length_chips` = EFL/BFL
  chips, per section with a cylinder, with each section's magnification and f-number (#365), `indicators` = 6 statements each with its
  status (within / near / beyond / not assessed), one sentence giving the number and the rule, and a link to its card
  (none if the card is left out: `header_html(card_ids=report_sections.card_ids(parts))`, so no link dangles);
  thresholds are named constants at the top of the module; no advice wording, a test checks). The chips are the
  folded "Specification". The spot indicator and the RMS tile (RMS radius, its ratio to the Airy radius) are the worst field's (`worst_spot`: the largest ratio, a field with no light worst; named with its position and "the worst of N fields"; Rob 261206, #285), as are the comparison table's spot rows (`c.comparison_metrics`, "worst field"); the chips stay the selected field's. The spot follows
  the evaluation plane as the chips do (#283, `plane_note`; its link goes to `card-ep-spot`); focus and Strehl ratio are
  the image plane's, as the cards they link to, and say so while the plane is separate. A design with every field on
  the axis is judged on the axis only (`field_angle_deg` = 0; its sweeps run to a default 10° it does not use). A Strehl ratio the core cannot compute (NaN: `compute_wavefront_vs_field`'s grid cannot follow it and its bound is over 0.01; at most 0.01 it is 0, graded as such and read "≈ 0 (< 0.01)", `worst_strehl_text`; NaN, not known to be below 0.01, stays the worst, its sentence giving the bound, `bound_sentence_text`; ties of 0 go to the lowest bound; the comparison table shows 0 so and never marks it best, #551) is graded beyond, and the sentence gives the RMS wavefront error at that angle (`rms_wavefront_text`, #285). No
  spot tile for a collimated output (its RMS radius is the beam's size). `ideal_lenses_only` designs (nothing but plain ideal lenses focuses; one with aberrations, #323, or a curved mirror does not count) grey the spot,
  focus, Strehl and transmission indicators; `lenses_without_glass` (ideal lenses, mirrors or not) the transmission alone; `r.comparison_metrics` leaves out the same numbers. With a tissue phantom
  (`HeaderFacts.phantom`) the verdicts on the fields' rays (spot, focus, Strehl, light through) and the RMS and Strehl tiles say
  they are of the ballistic light, and "Light through" is grey (`PHANTOM_LIGHT_THROUGH`: it would contradict the phantom's number); the "Light delivered" tile is the phantom's (`phantom_report.phantom_tile`). An analysis that means nothing
  for the design (`analysis_card_html` with a reason; the aberration cards, Seidel, and Rays at focus) has no card at all, and
  a section left empty has no heading or bar entry (261206, Rob).
- Linking (stage 5): `r.linking` (matplotlib gids `field-N` / `element-N` on the ray diagram, spot and detector
  drawings; `figure_to_inline_svg` turns them into `<g class="linked" data-field|data-element>`), `r.report_linked`
  (`parts_table_html` = the "Parts" card from state + `replacement.focal_length_mm`, `field_legend_html` = the row of
  field chips in the sticky bar, only with 2+ fields), `assets/linked.js` (chip click hides a field in every plot and
  tells the 3D view through `globalThis.raycrafterHiddenFields` + the `raycrafter:fields` event; hover on a chip dims
  the other fields; hover/click a lens or table row = tooltip + picked state). 3D (`viewer_3d.LAYERS`, `viewer3d.js`):
  layer toggles by scene-object kind, a section cut (clipping plane across the bench's x), snapshot (PNG). Not done:
  pan/zoom of the ray diagram, a ray-subset slider, wavelength chips (the plots with one series per wavelength keep
  their own legend), the footprint at a picked surface.
- `r.scan_fields`: how the design report speaks of a bench that scans (`is_scan`: every field a scan position): a field is
  named by its angles (`field_label`, never `field_name` in a report card; `with_labels` for the core's sentences), the
  ray diagram has one line of light (`report_cards.scanned_light_html`), the back aperture, detector and light on the target the least and most (`extreme_shares_html`), a sweep off the
  other scanners' centre its zero by angles, not "axial" (`sweep_zero_name`), the footprint diagram
  a key of the colours (`colour_key`; not in the report's card, which is `plot_only`), the bar a grid of dots (`scan_grid_html`; `.scan-line` = a row or column) in
  place of chips; more than two scanners: chips. Tests: unit `test_scan_fields`, browser.
- Tolerance report (stage 6): the same shell (`report_page.page_html` with `scripts`, `head_script`, `footer`;
  `report_sections.TOLERANCE_SECTIONS` / `TOLERANCE_CARDS_OF_SECTION`: Verdict, Which errors matter, Real builds,
  Method). `r.tolerance_charts`: `yield_chart` (step curve as a `Chart`; hover reads the share of builds, click keeps
  the read-out, click again frees it: `charts.js`, all charts) and `ranked_html` (bars, each `li.rank` with
  `data-element`/`data-error`, y errors mapped to the table's x). `assets/tolerance.js`: sortable tables
  (`th data-sort`, cells `data-value`), a bar hovered/clicked finds its holder-table cell. The holder table cells
  carry a status shape + word (■ must, ▲ take care, ● relaxed), not colour alone. Not done: a draggable
  threshold on the yield curve, a per-error histogram (the Monte Carlo draws every error at once, so there is
  none in the core).
- Comparison (stage 7): `comparison.py` uses `report_page.page_html` (sections Summary, Overlay, Side by side).
  `r.comparison_metrics` (`design_metrics` -> numbers from the core per design, `summary_table_html`: a row each, the
  difference from the first design, `best` marked only where a direction is better: smaller spot, higher Strehl, light
  delivered (`LIGHT_DELIVERED`, ideal lenses too, #301) and transmission (`TRANSMISSION`, central ray), none for focal
  lengths and f-number). With the light a search ranks by (`LIGHT_IN_A_MOUNT`: within the stated clear apertures) that row has the "best", not
  `LIGHT_COLLECTED` (the bench's, whole glass; `WHOLE_GLASS_NOTE` says why). A search passes what its list and card show with each design (`SearchFigures`,
  `g.search_list.compared_figures`): the rows Strehl ratio in practice (range under it), Length, Telecentric to within.
  A detector design (`collects_light`: a light guide or tissue, and a detector) has Light collected first (of a
  guide: "of all the guide sends", #540) and no spot radius. `r.comparison_collection`: the page for designs of a phantom path (`comparison_request(..., scene)`): which to build, what has to be right,
  where the light goes, what to build; no Strehl ratio, MTF or distortion. `r.comparison_rays` (`ray_diagram_row`): the ray diagrams, cropped to the design, all at one mm per inch,
  heights stretched if they would be too low, one under the other at page width for very long benches; no black box
  stamps (`stamps=False`). Legends and footnotes of the plots are said once per row (`_row_html(note=)`), a footnote that is not every design's after the names it is about (`_take_footnotes`). `r.comparison_charts` (`merge` / `overlay_charts`: each design's own
  `chart_specs` chart recoloured by `palette.design_colour`: through-focus, RMS against field angle; not MTF, Rob
  261214: too many curves). The RMS against field angle curve is dashed where the beam is cut or a black box is
  extrapolated past its vendor file (`doubtful_places`, `split_dashed`; `black_box_notes.lights_past_vendor_field`,
  `RmsVsFieldResult.through`), with the reason under the chart. The side-by-side table keeps its matplotlib figures (shared limits, click to enlarge) and
  leaves out the overlaid plots (`COMPARED_PLOTS`). It scrolls with the page (no box of its own, Rob 261214); the
  design names are sticky below the bar (`--bar-height`, set by `compare.js`); each row is a `tbody.row-group`, its
  title a full-width line above its cells (`_row_html`, a ▼ button that folds it). Figures are redrawn at about their
  column's width (`figure_width_inches`, `fit_to_column`, tight layout) so their text reads at `TEXT_SCALE`; rays at
  focus and MTF get their own shape (`FIGURE_ASPECTS`), the ray diagram thinner rays (`thin_rays`). The readouts
  (`summary_rows`) are one panel per design, a line each, not folded (`_readouts_row`, Rob 261214). Not done:
  a crosshair synchronised across the figures (they are matplotlib SVGs).
- Keys and extras (stage 8, `assets/keys.js`, every `page_html` page): j / k between sections (landing just
  below the sticky bar, whose height it measures: `--bar-height`), `/` opens a filter list of sections and plots to jump to, the "Data" button
  downloads every chart's series as one JSON (charts register in `globalThis.raycrafterCharts`), the page icon is an
  inline SVG data address (`report_page.FAVICON`). Not done: sharing a link of the state, lesson pages on this shell
  (Rob decided: not now).
- `r.charts` + `r.chart_specs` + `assets/charts.js` (report redesign stage 4): the report's curves. A
  `charts.Chart` (series, reference lines, ranges; `chart_html` writes it as JSON in `<div class="chart">`) is made
  by `chart_specs.*_chart` from the same core result, ranges and colours as the matplotlib `draw_*` it replaces on
  the page (MTF, through-focus, ray fan, field curvature, RMS vs field, Strehl + RMS wavefront (two charts),
  encircled energy, vignetting, distortion, transmission, GDD; the EP section's MTF/ray fan/field curvature via
  `evaluation_plane_chart`). `plot_html(chart, draw)` falls back to the figure when the analysis has nothing to
  plot (the figure says why). The script draws SVG at the card's width (same type size everywhere), hover read-out
  of every series at the point nearest along `independent`, legend click hides a series, drag-box zoom (double-click
  resets), CSV download. Numbers to 6 figures; NaN is a gap. Not yet charts: spot, PSF, wavefront map, footprint,
  Seidel, ray diagram (figures). The comparison page and scripts/agents keep the figures.
- Layout of the design report's cards: `report_sections.fill_rows` sets the widths (two a row, the last three together if
  odd; `span-6` cards untouched), so `width_class` only says narrow (`span-2`), half (`span-3`) or full. Heights are
  capped: charts by `chart_specs.CHART_MAX_HEIGHT_PX`, figures by `report.css`. `figure_to_inline_svg` crops a figure's
  empty margins (`crop=False` where plots side by side share a scale: comparison, lessons). Field curvature is always
  zeroed on the axial focus, and `field_curvature_zero_text` says where that is (the real
  distance; the curves are in air).
- `r.ray_diagram_figures`: the side view as a figure (`draw_ray_diagram`, its elements `draw_element`, the teaching
  overlays `draw_annotations`), split from `r.figures` for size; used by the report, lesson pictures, tolerance report. With a
  tissue phantom: `draw_phantom` (its box; the name goes in the box if it fits clear of the lenses, else above it, else left out)
  and `draw_scattered_light` (the window's 90 % band and sample rays from `c.scattered_paths`, `palette.SCATTERED_*`, under the
  fields' rays; a folded design's straight on, as the diagram; the report calls `phantom_report.scattered_light_paths`). `fitted_z_range(state, range,
  collimated)`: a collimated output without a detector ends behind the last lens, not at a far image plane (#334).
- `r.parts_list_report` (#594): `parts_list_card`, the "Parts list" section (`c.parts_list`); element numbers
  from 0, as the report's Parts table and the window.
- `r.figures`: matplotlib figures (`draw_*`; `PLOT_KINDS` and `draw_named_plot`, used by
  scripts and agents). With a light guide (#331): `draw_core_image` is its spot diagram; the
  others of `light_guide.NOT_FOR_LIGHT_GUIDE` draw their result's reason, as for any reason. A geometric MTF
  (`MtfResult.geometric`, #551) names its curves "(geometric)" (`draw_mtf`, `mtf_chart`, `draw_colour_mtf`) and its
  cards "Geometric MTF" / "Polychromatic geometric MTF"; the header's Strehl reading gives a bound (`strehl_text`).
- `r.glass_figures` (`draw_transmission`, `draw_dispersion`), `r.glass_report` (`glass_chips`,
  `glass_cards`; with `r.polarisation_report` (`polarisation_card`, #592: a table per wavelength, only for a design with something polarised;
  `polarisation_rows` are the window's too): the tiles and the two cards with their tables, only with real glass;
  the objective left out by default, with it behind a checkbox (`c.transmission.objective_to_leave_out`, #429; CSS only), also in
  the header, and in the comparison table and the window's footer (#527);
  card titled "Glass and coating transmission", its table one row per lens: coating
  (`coating_text`), reflected, absorbed, passes; the header's indicator and tile "Glass and coatings", #301).
- `r.light_on_target_report` (#592): the tile "On the detector" and card "Light on the detector" (a row per beam), as `c.light_on_target.says_something`.
- `r.collection_report` (#301): `collection_tile` (the header's "Light delivered" tile, beside the glass one, via
  `key_numbers(delivered=)`), `collection_card` (key `collection`, section "Pupils and detector": per wavelength
  delivered, rims/apertures/detector only, glass and coatings behind, where the rest is lost; notes), text helpers
  `headline_text` `losses_text` `uncertainty_text` (also used by `g.collection_readout` and `comparison.summary_rows`).
  No indicator: there is no threshold to state. The share of 4 pi is not shown (Rob: only the light collected).
- `r.two_photon_figures` (#595): `draw_two_photon_spot` (arranged as the panel, its FWHM table written in the figure), `draw_two_photon_scan`; cards by `report_cards.two_photon_cards`.
- `r.two_photon_images_report` (#649): the card "Simulated 2-photon images" (key `two_photon_images`): `images_html`,
  pictures (`picture_svg`, PNGs in an SVG), contour maps (`draw_brightness_map`; hover numbers `map_dict`, read by
  `assets/two_photon_images.js`) and the graph (`brightness_chart`: its lines are `charts.Series.silent`, not read out). `pending_html` with `waiting_html` while the live report waits for it: black pictures with angles and scale bars, empty maps and graph, as large as they will be (`c.two_photon_images.images_to_come`).
- Shown large: `#enlarged` (`report_page.ENLARGED`, in every page) and `assets/enlarged.js` (its one function takes the items, which to show, and options), used by `compare.js` and `two_photon_images.js`.
- `r.scan_map_report` (#645): the map over a scan. Report: `scan_map_html`, the cells' numbers, colours and hover lines as JSON (`scan_map_dict`), drawn by `assets/scan_map.js` (`maps`: one or two, each with `views` and
  `cells[].lines` for the hover; `box`: the tick box that switches them and their `.scan-map-notes`, #647). `draw_scan_map`: the figure (plots, SVG, comparison row, where the RMS colours are shared). Card: `report_cards.scan_map_card`.
  Every kind of `figures.SWEEP_PLOTS` has the scan line as a footnote (`draw_named_plot`).
- `r.wavefront_figures`: `draw_psf` (against the angle for a collimated output, #596: that card is no longer left out), `draw_wavefront_vs_field`.
- `r.footprint_figures`: `draw_footprint_diagram` (#238; `PLOT_KINDS` `footprint_diagram`, a
  card in `r.html_report`: legend, aperture circle and Zemax's numbers beside the plot). The
  "footprint" card is titled "Field of view".
- `r.aberration_figures` (`draw_wavefront_map`, `draw_opd_fan`, `draw_encircled_energy`,
  `draw_incident_angles`, `draw_seidel`, `draw_zernike_bars`, `draw_zernike_triangle`: an axes per shape
  in rows n, columns m, each in its own scale, faded below `ZERNIKE_FADE_SHARE` of the largest of terms
  5-21 or `ZERNIKE_FADE_WAVES`) and `r.aberration_report` (`wavefront_detail_cards`:
  two rows of two after the PSF cards; `zernike_card` (#504): triangle then bars, full width, left out
  when refused; `seidel_card`: full width, after the colour
  cards; sums only, with a "Full report" button for every surface, `report.js`, kept in sessionStorage; a mm | waves switch sets the whole card, chart and table, sums and full report (`.seidel-view`, `draw_seidel_waves`); a line under the card per aberrated lens read scaled and per `field_notes` entry, `_notes_html`), #229, #323. `figures.ABERRATION_PLOTS`: their `PLOT_KINDS` names, drawn by
  `draw_aberration_plot`.
- `r.crossing_report`: the "Where the beams cross" card (`crossing_body`: findings in words, two
  plots, tables) and the note at the top of the page that links to it (`top_note_html`).
- `r.image_figures`: `draw_image_simulation` (source beside image; `PLOT_KINDS`
  "image_simulation"; takes seconds, so it is not a report card).
- `r.star_figures` (#379): `draw_star_field`, `draw_star_test` (`PLOT_KINDS` "star_field",
  "star_test"; up to a second each, so not report cards; left out of SVG export).
  `draw_eyepiece_view` (#417, for the agents' `get_eyepiece_view`; not a plot kind).
- `r.polychromatic_figures`: `draw_colour_spot`, `draw_colour_mtf`, `draw_focal_shift`,
  `draw_colour_plot` (by `PLOT_KINDS` name); cards only for two or more wavelengths
  (`colour_cards`).
- `r.phantom_report`: the report's card and tile for a design with a tissue phantom (#332, #334-336, #339): `phantom_result`
  (the design's `ScatteredCollection`, or None), `phantom_tile`, `phantom_card` (specification, share of emitted light at
  each place, ballistic share of what reaches the objective), `ballistic_share_at`, figures `loss_figure`, `angle_figure`,
  `focus_figure` (RMS solid, EE50 dashed, per kind; blur about the ideal image of each photon's own emission point),
  `radius_figure`, `detector_density` (the photons on the detector as a log-scale density image, as the window's tab) and
  `comparison_cards(result, state)`: all from the one kept Monte Carlo (`c.scattered_collection`, `c.phantom_footprint`), none
  runs Stage A again. The "phantom-detector" card replaces the ballistic "Detector" card (kept, titled "Ballistic rays on the
  detector", only where the photons cannot be followed to the detector). Cards in the "Pupils and detector" section. **Afocal
  phantom report** (#335; `c.availability.is_afocal_phantom`: a phantom whose light can be followed, `compute_collimation().is_collimated`, a detector; the
  window greys the same analyses, #348): the page leaves out `AFOCAL_LEFT_OUT` (`availability.NOT_FOR_AFOCAL_PHANTOM`'s cards: spot, through-focus, MTF, ray fans, wavefront, PSF, footprint, rms against field, colour,
  Seidel, the ballistic collection and detector cards, the focus and radius comparisons; `without_left_out_cards`), the
  evaluation-plane section, the spot and Strehl tiles, and greys the spot, focus and Strehl indicators ("afocal design imaging a
  tissue phantom", `HeaderFacts.afocal_phantom`); it keeps the ray diagram, parts, 3D view, vignetting, the phantom card, the
  loss, angle and detector-density cards, with `AFOCAL_NOTE` at the top. Designs without a phantom or a detector are unchanged.
- `r.html_report`: one self-contained page (`build_report_html`, `build_report_from_data` from
  `state_to_dict` data). `r.report_cards`: its building blocks (`card_html`, `chip_html`,
  `analysis_card_html`: an analysis that means nothing has no card) and its groups of cards
  (`field_sweep_cards`, `illumination_cards`, `scan_cards`, `distortion_cards`, `detector_card`, ...). A
  light guide (#331): the cards of one fld drop out by their results' `unavailable_reason`
  (set in `c`, analyses.md), `spot_card` is the core image, `LIGHT_GUIDE_NOTE` at the top, the RMS
  chip and tile are the core image's, and the header's indicators of one fld are grey
  (`HeaderFacts.light_guide`, `report_header.for_light_guide`). `r.explanations`: `EXPLANATIONS`, the "?" text per plot.
- `r.tolerance_data` (#296): `data_script` puts a tolerance page's numbers and design in it as JSON;
  `read_data` reads them back (None for a page without, or damaged). `FORMAT` goes up if the
  layout changes incompatibly.
- `r.bench_tolerance` (#611): the tolerance report of a design with no image to judge, light on a detector or a beam expander (collection.md).
- `r.tolerance_report` (#252): the tolerance report, a page of its own (`build_tolerance_report`
  from a `ToleranceResult`, and the state for the drawing): ranked errors, holder spec table
  (with the note sending one-lens tolerances to the AI assistant, #255), focal plane, shim,
  other effects, assumptions and method (tolerances with footnote marks for their sources).
  Its top is `r.tolerance_summary`: the finding as h1 (`headline`), then the verdict card, then the design drawn with marks
  (header: `r.tolerance_light` `light_words`, the beam's width and profile, the scanner's fill, the wavelengths; `r.tolerance_adjustable`, #642: what to make adjustable; `r.tolerance_checked`, #614: `draw_checked`, arrows for each error tried and a cross on an optic taken as perfect; `checked_table_html`, a row per part; `not_checked_html`, the warning on top), "In plain terms": must do at full width (the gap to shim boxed on top, `_shim_step`; then a table with a row per part, `_holds_table`), take care and
  relaxed below it (from `c.tolerance_advice`), KPIs with the 9-in-10 Strehl as hero beside the yield
  curve. A partial result (Monte Carlo under way, `MonteCarloResult.is_complete` False) gets a
  live banner and reloads itself (`live_banner_html`); `stopped_page` freezes one when a run
  is cancelled. Written for the builder: every card has a "?" (`r.tolerance_explanations`,
  `TOLERANCE_EXPLANATIONS`). Plots: `r.tolerance_figures`. Built in its own worker,
  `r.tolerance_process` (`ToleranceProcess.run`), which writes the page to a path as it goes
  (every `PARTIAL_EVERY_BUILDS` builds, then finished; `write_page` replaces it whole).
- `r.live_report` (`LiveReport`: keeps one report current) -> `r.report_process` (builds reports
  in a separate Python process, `raycrafter.worker_process`) and `r.live_server` (serves it on 127.0.0.1; page reloads).
- `r.late_panel` (#649): `LatePanel`, the card that takes long, for the live report only. `LiveReport.set_design` gives it the
  design and its key (`late_key_of_state`, 1 ms) and asks the builder (`html_report.LATE_PANEL_KEY`) to leave room; the page's
  `assets/late_panel.js` asks `live_server` for `panel?key=`, which starts the work, in a second `ReportProcess` (`.panel`: low
  priority, ended after each). A design of another key kills that process. `live_server` puts a finished panel into the page
  it serves, and a download waits for it. `build_report_html` (scripts, exports) works it out itself.
- The served page (`r.live_server`) has no floating bar: `live_page` adds a "Save" button to the top bar (before Print; `live.js` sends it
  to `download`, a file named `<design>_<date>.html` without `live.js`, so it never polls). The saved/static report has no Save.
- `r.comparison`: page of named designs side by side (`build_comparison_html`; `searched_for` names the search that found them; rows of plots
  share limits, `share_axis_limits`; plots with nothing drawn are left out; a click enlarges,
  `assets/compare.js`, `enlarged.js`; a click on a row title folds the row); `_row_figures` draws a row: rays at focus at each
  design's `fields.largest_angle_field_index`, every design's drawn over the row's whole z range
  (`draw_focal_rays(z_range_mm=)`, `focal_rays.extended_rays`), field curvature in one unit for the row
  (`draw_field_curvature(largest_shift_mm=)`: each plot chose µm or mm alone, so shared numbers mixed units); built
  in the report worker (`comparison_request`). The lesson pictures
  (lessons.md) reuse `share_axis_limits`, `figures` and `live_server.closed_by_browser`.
- `r.page_server`: `PageServer`, one page on 127.0.0.1 with a token; reports when the browser
  fetches and shows it (the comparison's progress in `g.design_bar`). Its Save button (`assets/save_copy.js`) fetches `copy`, the page as built, on
  load, so that it still works once the server has ended. Tests `test_page_server`.
  `with_file_save_button`: the Save button of a tolerance report (both kinds), a page opened from
  a file, which may not fetch itself: `assets/save_file.js` copies the document before the other
  scripts change it and adds their elements on Save; no button while the report is filling in.
- `r.viewer_3d`: embeds the scene, the viewer and three.js in the page, each gzip + base64 in a
  `<script type="text/plain" data-packed=NAME>` (`pack`/`unpack`); `assets/viewer3d_boot.js` unpacks them with
  `DecompressionStream`, gives the modules blob URLs (it rewrites their `from 'three'`), sets
  `globalThis.raycrafterScene` and imports the viewer. No import map. A browser without
  `DecompressionStream` shows a one-line message in the 3D box.

## Rules and pitfalls
- A lens with its own surface apertures (#146) is drawn element by element: each face to its
  own clear radius, flat from there to the element's wider one, and blades about a narrower
  opening in air (`surfaces_in_air`). Others are one body. Side view, report, 3D and STEP agree.
- `r` must not import Qt. Report building never runs in the GUI process (it stalls drags).
- GUI and report must draw the same thing: shared geometry goes in `c.plot_geometry` / `c.element_drawing` / `c.scene`.
- A report must work offline as one file (three.js embedded; packed, a report is ~1.2 to 1.4 MB, a test
  holds one lens under 1.5 MB). Browser tests (`test_report_browser.py`, playwright from the dev extra) skip
  where there is no browser.

## Log
In `log/report3d.md`: read it only before changing or reversing a decision; add new entries there.

- `r.comparison_parts`: letters, cards, tables and `builds_strips` (every build a dot), shared by the two pages of
  the searches, `r.comparison_collection` (light) and `r.comparison_imaging` (image; #622). `r.comparison` picks: a
  `CollectionScene`, an `ImageScene` with builds (or a collimator), else the plain page.
