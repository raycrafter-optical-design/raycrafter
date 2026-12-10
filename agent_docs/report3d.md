# report3d: HTML report, live report, 3D scene, shared drawing geometry

## Scope
`r.*` (incl. `r/assets/`: three.js 0.160.0), `c.scene`, `c.plot_geometry`, `c.fold_path`,
`c.folded_drawing`, `c.phantom_layout`. GUI ends:
`g.report_actions`, `g.view_3d` (gui.md).
Tests: unit `test_comparison_summary` `test_tolerance_charts` `test_report_linked` `test_report_header` `test_report_sections` `test_chart_specs` `test_scene` `test_plot_geometry` `test_fold_path` `test_folded_drawing` `test_phantom_layout` `test_black_box_stamp` `test_live_report` `test_light_guide_front_ends` (+ `test_report_browser`: live Save)
`test_view_3d`;
integration `test_report.py` `test_report_browser.py` (playwright, skipped without a browser) `test_tolerance_run.py` (tolerance report, worker, Monte Carlo); gui `test_report_3d`.

## Map
- `c.plot_geometry`: geometry and label text used by both GUI and report (`axis_ranges`,
  `lens_outline` -> `LensOutline` (a black box: narrowing to its output end, so which way round it is shows, and with a vendor stop its blades on the input plane, #294, #299), `black_box_stamp` -> `BoxStamp` + `stamp_font_px` (the name across a black box, window and report), `medium_regions`/`gap_outline` (media, #187), `aperture_blade_mm`, `detector_outline`, `footprint_view_half_width_mm`,
  `back_aperture_view_half_width_mm`, `circle_outline`, `collimation_text`, `focal_length_text`, `overlay_plane_labels`, `length_line_heights_mm`,
  `stop_warnings`, `ray_polylines`, readout text
  such as `f_number_text`). Change a drawing here once. A fold mirror's drawing: `mirror_outline_mm`
  (the face seen from the side, true angle and size; `axis_ranges` counts its height and reach),
  its texts `mirror_text` `mirror_tag_text` `mirror_size_text` `mirror_turn_text`, and
  `TURN_DIRECTIONS` (0 deg is away from the viewer of the side view, 90 up). The report draws a
  mirror with `ray_diagram_figures.draw_fold_mirror` (same look and the same tag as the window).
- `c.phantom_layout`: what lies between a tissue phantom and the objective, for the field panel's sketch
  (`phantom_layout` -> `PhantomLayout`: coverslip by `scattered_collection.has_coverslip`, its glass and
  thickness, the gap in front of `objective_front_element` (as the analyses) and its medium, and `between`:
  any other gaps and windows (`Layer`), walked as `_flat_layers` does; 2p_tissue_phantom #71). Drawn by `g.phantom_sketch`.
- `c.fold_path`: where a folded (mirror) path is in space: `legs`, `to_space`, `to_path`,
  `directions_to_space`, `is_folded`, `is_in_side_plane`, `image_is_turned_over`,
  `mirror_face_point_z`, and the one sentence that says the real image is mirrored,
  `image_orientation_text` (+ `ORIENTED_PLOTS`; analyses.md "Fold mirrors"). Axes after a mirror
  are its mirror images (left-handed after an odd number, as Zemax's local axes).
- `c.folded_drawing`: the side view's outlines and rays put on the folded path, in the side
  view's plane (`folded_drawing` -> `FoldedDrawing`; nothing drawn, `in_side_plane` False, if a
  fold leaves it; `ElementDrawing.stamp` for a black box). Legs as `c.scene` (it reuses `rays_in_space`), so 2D and 3D agree. Drawn by
  `g.folded_view`; the report's ray diagram and lesson pictures stay straight.
- `c.scene`: bench -> 3D meshes and polylines (`build_scene`), JSON form `scene_to_dict`
  (`raycrafter-scene` v1; a `SceneObject` has a kind, e.g. `LENS`, `MIRROR`, `DETECTOR`). Drawn by
  `g.view_3d` (pyqtgraph.opengl; `LINE_WIDTH_PX` per kind) and `r.viewer_3d` (three.js).
  With mirrors every mesh and line is put in space by `c.fold_path.to_space` (`in_space`,
  `rays_in_space`); not changed without mirrors. Rules: an element is on the leg given by its
  place in `elements` (mirrors before it), never by z; the source plane is on the leg after the
  mirrors with `z < source_z`, image plane and detector on the last leg. A ray's row r is on the
  leg of the mirror surfaces below r (row = surface number; a mirror's row is its face point,
  same on both legs); row 0 is the source's leg. The axis bends at each mirror's axis point.
  A curved image (#191) is a cap of its sphere in 3D and a solid curve with a faint vertex line
  in the ray diagram (`image_profile`, `image_half_height_mm`). The detector follows the
  surface in 3D (`scene.detector_object`), the ray diagram and the SV.
  A mesh on a left-handed leg has its triangle order reversed (outward normals; the viewers
  draw both sides, so it only matters to code reading the normals). A mirror is a plate
  (`mirror_object`, `MIRROR_THICKNESS_MM` behind its face, away from the light), `palette.MIRROR`.
  The scan mirror is a `MIRROR` plate too (`scan_mirror_objects`, in the poses of
  `plot_geometry.scan_mirror_poses`: at rest and faint at the ends of the scan, as the side view),
  in place of the source plane's disc.
  Viewers fit the camera to `Scene.bounds` (app) and the scene's bounding box (report), so the folded design is framed. The data
  format is unchanged (v1): "mirror" is only a new `kind`, which the viewers treat as any other.
- EP (#245): `r.figures.EVALUATION_PLANE_PLOTS` are drawn by `draw_named_plot` on `evaluated_state`, captioned at
  the top (also "seidel", #249; `draw_image_simulation` captions itself). `r.html_report`: the main part runs on `at_image_plane(model)` (coupled copy); a separate EP adds
  `evaluation_plane_section` (spot, PSF, MTF, ray fan, field curvature; `EXPLANATIONS["evaluation_plane"]`)
  and an "Evaluation plane" chip; the RMS radius, image height and Airy radius chips are the EP's then, the section giving the IP's (#283).

- Page frame (report redesign stage 2): `r.theme` (`report_css()` = the CSS variables of the one look, the app's
  warm paper from `palette` (`SHEET_VARIABLES` on the cards, `DESK` behind them; no dark theme, Rob 261206) +
  `assets/report.css`; every page style comes from it),
  `r.report_page` (`page_html`: head, the sticky bar of section names, `<h1>` = the
  design's title, scripts), `r.report_sections` (`SECTIONS`, `CARDS_OF_SECTION`: each card is found by its
  `data-card` key and put in a section, `parts_html`; a card nobody listed goes to "More", a test forbids it; the
  evaluation-plane grid is the last part; its cards' ids are `card-ep-<key>`, `html_report.EVALUATION_PREFIX`, as the
  image plane's have the same keys). `report.js`: folding (kept in `sessionStorage`, so the live report keeps it; any
  link into a folded part opens it), scroll-spy, print (every part open, the 3D canvas as an image). Title: `build_report_html(model, title)`, default the project file's name; `Bench.write_report` and the live
  report (`LiveReport.set_design(state, title)` -> `report_title` in the request) pass it.
- Header (stage 3): `r.report_header` (`key_numbers` = the large numbers, `indicators` = 6 statements each with its
  status (within / near / beyond / not assessed), one sentence giving the number and the rule, and a link to its card
  (none if the card is left out: `header_html(card_ids=report_sections.card_ids(parts))`, so no link dangles);
  thresholds are named constants at the top of the module; no advice wording, a test checks). The chips are the
  folded "Specification". The spot indicator and the RMS tile (RMS radius, its ratio to the Airy radius) are the worst field's (`worst_spot`: the largest ratio, a field with no light worst; named with its position and "the worst of N fields"; Rob 261206, #285), as are the comparison table's spot rows (`c.comparison_metrics`, "worst field"); the chips stay the selected field's. The spot follows
  the evaluation plane as the chips do (#283, `plane_note`; its link goes to `card-ep-spot`); focus and Strehl ratio are
  the image plane's, as the cards they link to, and say so while the plane is separate. A design with every field on
  the axis is judged on the axis only (`field_angle_deg` = 0; its sweeps run to a default 10° it does not use). A Strehl ratio the core cannot compute (NaN: `compute_wavefront_vs_field`'s grid cannot follow it) is graded beyond, and the sentence gives the RMS wavefront error at that angle (`rms_wavefront_text`, #285). No
  spot tile for a collimated output (its RMS radius is the beam's size). `ideal_lenses_only` designs (plain ideal lenses; one with aberrations, #323, does not count) grey the spot,
  focus, Strehl and transmission indicators; `r.comparison_metrics` leaves out the same numbers. An analysis that means nothing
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
  lengths and f-number). `r.comparison_charts` (`merge` / `overlay_charts`: each design's own
  `chart_specs` chart recoloured by `palette.design_colour`, sagittal dashed: MTF, through-focus, RMS against field
  angle). The side-by-side table keeps its matplotlib figures (shared limits, click to enlarge); its header row and row
  labels are sticky, columns share the width (`--n`) and it scrolls only below 330 px a column. Not done: a crosshair
  synchronised across the figures (they are matplotlib SVGs).
- Keys and extras (stage 8, `assets/keys.js`, every `page_html` page): j / k between sections (landing at the 96 px
  scroll margin below the sticky bar), `/` opens a filter list of sections and plots to jump to, the "Data" button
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
- `r.ray_diagram_figures`: the side view as a figure (`draw_ray_diagram`, its elements `draw_element`, the teaching
  overlays `draw_annotations`), split from `r.figures` for size; used by the report, lesson pictures, tolerance report.
- `r.figures`: matplotlib figures (`draw_*`; `PLOT_KINDS` and `draw_named_plot`, used by
  scripts and agents). With a light guide (#331): `draw_core_image` is its spot diagram, and
  `not_applicable_figure` says why for each of `availability.NOT_FOR_LIGHT_GUIDE`.
- `r.glass_figures` (`draw_transmission`, `draw_dispersion`), `r.glass_report` (`glass_chips`,
  `glass_cards`: the tiles and the two cards with their tables, only with real glass; card titled "Glass and
  coating transmission", the header's indicator and tile "Glass and coatings", #301).
- `r.collection_report` (#301): `collection_tile` (the header's "Light delivered" tile, beside the glass one, via
  `key_numbers(delivered=)`), `collection_card` (key `collection`, section "Pupils and detector": per wavelength
  delivered, rims/apertures/detector only, glass and coatings behind, where the rest is lost; notes), text helpers
  `headline_text` `losses_text` `uncertainty_text` (also used by `g.collection_readout` and `comparison.summary_rows`).
  No indicator: there is no threshold to state. The share of 4 pi is not shown (Rob: only the light collected).
- `r.wavefront_figures`: `draw_psf`, `draw_wavefront_vs_field`.
- `r.footprint_figures`: `draw_footprint_diagram` (#238; `PLOT_KINDS` `footprint_diagram`, a
  card in `r.html_report`: legend, aperture circle and Zemax's numbers beside the plot). The
  "footprint" card is titled "Field of view".
- `r.aberration_figures` (`draw_wavefront_map`, `draw_opd_fan`, `draw_encircled_energy`,
  `draw_incident_angles`, `draw_seidel`) and `r.aberration_report` (`wavefront_detail_cards`:
  two rows of two after the PSF cards; `seidel_card`: full width, after the colour
  cards; sums only, with a "Full report" button for every surface, `report.js`, kept in sessionStorage; a mm | waves switch sets the whole card, chart and table, sums and full report (`.seidel-view`, `draw_seidel_waves`); a line under the card per aberrated lens read scaled, `_lens_notes_html`), #229, #323. `figures.ABERRATION_PLOTS`: their `PLOT_KINDS` names, drawn by
  `draw_aberration_plot`.
- `r.crossing_report`: the "Where the beams cross" card (`crossing_body`: findings in words, two
  plots, tables) and the note at the top of the page that links to it (`top_note_html`).
- `r.image_figures`: `draw_image_simulation` (source beside image; `PLOT_KINDS`
  "image_simulation"; takes seconds, so it is not a report card).
- `r.polychromatic_figures`: `draw_colour_spot`, `draw_colour_mtf`, `draw_focal_shift`,
  `draw_colour_plot` (by `PLOT_KINDS` name); cards only for two or more wavelengths
  (`colour_cards`).
- `r.phantom_report`: the report's card and tile for a design with a tissue phantom (#332, #334-336): `phantom_result`
  (the design's `ScatteredCollection`, or None), `phantom_tile`, `phantom_card` (specification, share of emitted light at
  each place, ballistic share of what reaches the objective), `share_text`, figures `loss_figure`, `focus_figure`,
  `radius_figure`, and `comparison_cards`.
- `r.html_report`: one self-contained page (`build_report_html`, `build_report_from_data` from
  `state_to_dict` data; an analysis that means nothing shows why, `analysis_card_html`). A
  light guide (#331): `cards_for_light_guide` drops the cards of one fld (by `card_key`,
  `CARD_PLOT_KINDS`), `spot_card` is the core image, `LIGHT_GUIDE_NOTE` at the top, the RMS
  chip and tile are the core image's, and the header's indicators of one fld are grey
  (`HeaderFacts.light_guide`, `report_header.for_light_guide`). `r.explanations`: `EXPLANATIONS`, the "?" text per plot.
- `r.tolerance_report` (#252): the tolerance report, a page of its own (`build_tolerance_report`
  from a `ToleranceResult`, and the state for the drawing): ranked errors, holder spec table
  (with the note sending one-lens tolerances to the AI assistant, #255), focal plane, shim,
  other effects, assumptions and method (tolerances with footnote marks for their sources).
  Its top is `r.tolerance_summary`: the finding as h1 (`headline`), the design drawn with marks
  (`r.tolerance_figures.draw_design`), "In plain terms" in three tiers (must do / take care /
  relaxed, from `c.tolerance_advice`), KPIs with the 9-in-10 Strehl as hero beside the yield
  curve. A partial result (Monte Carlo under way, `MonteCarloResult.is_complete` False) gets a
  live banner and reloads itself (`live_banner_html`); `stopped_page` freezes one when a run
  is cancelled. Written for the builder: every card has a "?" (`r.tolerance_explanations`,
  `TOLERANCE_EXPLANATIONS`). Plots: `r.tolerance_figures`. Built in its own worker,
  `r.tolerance_process` (`ToleranceProcess.run`), which writes the page to a path as it goes
  (every `PARTIAL_EVERY_BUILDS` builds, then finished; `write_page` replaces it whole).
- `r.live_report` (`LiveReport`: keeps one report current) -> `r.report_process` (builds reports
  in a separate Python process, `raycrafter.worker_process`) and `r.live_server` (serves it on 127.0.0.1; page reloads).
  The served page has no floating bar: `live_page` adds a "Save" button to the top bar (before Print; `live.js` sends it
  to `download`, a file named `<design>_<date>.html` without `live.js`, so it never polls). The saved/static report has no Save.
- `r.comparison`: page of named designs side by side (`build_comparison_html`; rows of plots
  share limits, `share_axis_limits`; plots with nothing drawn are left out; a click enlarges,
  `assets/compare.js`; a click on a row title folds the row); rays at focus at each design's
  `fields.largest_angle_field_index`; built in the report worker (`comparison_request`). The lesson pictures
  (lessons.md) reuse `share_axis_limits`, `figures` and `live_server.closed_by_browser`.
- `r.page_server`: `PageServer`, one page on 127.0.0.1 with a token; reports when the browser
  fetches and shows it (the comparison's progress in `g.design_bar`).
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
- GUI and report must draw the same thing: shared geometry goes in `c.plot_geometry` / `c.scene`.
- A report must work offline as one file (three.js embedded; packed, a report is ~1.2 to 1.4 MB, a test
  holds one lens under 1.5 MB). Browser tests (`test_report_browser.py`, playwright from the dev extra) skip
  where there is no browser.

## Log
### 261126 One 3D scene for app and report; report carries three.js (#51, #52)
D: `c.scene` turns the bench into coloured meshes/polylines with a versioned JSON form. App draws
it with pyqtgraph.opengl (new dep PyOpenGL). Report embeds it with three.js 0.160.0, so a design
is shared as one offline file (~1.5 MB).
W: Rob's choices. VTK (comes with OL) fussier to embed in Qt. A hosted viewer needs a site, and a
browser can't recompute a design from its project file.

### 261126 Live report served locally, built in a separate process (#68)
D: "Generate report" opens a page on 127.0.0.1 that reloads when a newer report is ready. A
worker process builds reports one at a time, >= 10 s apart, after the first only while a page
watches. Each carries the design revision it shows.
X: "live page left for later" in 261126 "One 3D scene".
W: Rob wanted automatic updates that don't slow the GUI. A thread stalled drag redraws to
~100 ms. `multiprocessing` reruns the launching script and leaves workers if killed -> plain
subprocess (~430 MB). Rob agreed.

### 261201 Faces of different sizes: a flat step to the wider one (#146)
D: each glass element reaches its wider face; the narrower is flat from its rim out to there, in
side view, report, 3D, STEP and gap clearance. Only lenses with their own surface apertures are
drawn element by element, with blades about openings in air; others as before.
W: Rob agreed to the flat step; it keeps catalogue lenses looking as they did.

### 261204 The report keeps the image plane; the evaluation plane gets a section (#245)
D: while the EP is separate the report's main part is of the IP (a coupled copy of the model), followed by
"At the evaluation plane, z = .. mm": spot, PSF, MTF, ray fan, field curvature, each captioned. Rob's
decision 3.
W: a reader of the report expects the image plane; the section shows what the user was looking at.

### 261204 The tolerance report fills in while the Monte Carlo runs (#252)
D: the worker writes the report after the first 100 builds and every 100 after, then finished; a
partial page shows N of M builds and reloads itself every 15 s (scroll kept); cancel freezes it.
W: Rob asked for it: runs take minutes and a page after 100 builds already shows the picture. A file
that reloads keeps the report one saved page; a served page (as the live report) would vanish with it.

### 261204 Comparison: rays at focus at the largest field angle; readouts on shared rows
D: the comparison's rays at focus show each design's largest-angle field, not its selected one; the
focal lengths (BFL, EFL) and the spot radii (RMS, Airy) each share a row, labelled, with units.
W: Rob asked for it: the worst case, and the same field for every design. The other single-field
plots (MTF, ray fan, through-focus) still show the selected field.

### 261206 The chips follow the evaluation plane (#283)
D: while the EP is separate the chips RMS radius, Image height and Airy radius are the EP's, labelled "(at the
evaluation plane)", and the section "At the evaluation plane" lists the image plane's values; coupled again
they are the image plane's (`html_report.spot_readouts`). X: the "report chips are the IP's" part of 261204.
W: Rob 261206 ("Yes. Follow. They should switch to image plane when eval closes."). One extra trace for the report.

### 261206 Report redesign, stage 1: the page is half the size (plan: ~/worktrees/report_redesign_screenshots/PLAN.md)
D: three.js, the viewer and the scene are gzip + base64 in the page and unpacked in the browser
(`DecompressionStream`); matplotlib's metadata is dropped from each figure. A 6-lens report goes 2.6 MB -> 1.4 MB;
renders pixel for pixel as before. The scene format (v1) is unchanged. `playwright` joins the dev extra.
W: Rob (via the orchestrator): DecompressionStream is fine (Chrome 80, Firefox 113, Safari 16.4), with a clear
message where missing. No library added.

### 261206 The "?" note opens below its icon
D: `assets/report.js` `placeNote` puts the note just under the "?" (right edges aligned), over the plot
below if need be; above only if it does not fit below, and with its own scrollbar if it fits neither way.
Same file for the design, tolerance and live reports (the comparison has no "?"). Tested in a browser.
W: Rob: it used to open beside or above the card, out of sight of the click.

### 261206 Report redesign, stage 4: interactive curves (own SVG kit, no library)
D: the 12 curve plots of the design report draw from JSON in the browser (`assets/charts.js`, ~330 lines) with
hover read-out, legend toggles, box zoom and CSV; matplotlib remains for everything else and as the fallback when
there is nothing to plot. Chart data are the core results; `test_chart_specs` compares them. A one-lens report is
~0.1 MB smaller again (curves as numbers, not SVG paths).
W: Rob chose our own kit (uPlot not vendored). The spot diagram (hover a point for its field and pupil position)
needs data the result does not carry yet: left as a figure.

### 261206 Report redesign, stage 2: warm paper look, sections, dark and print (plan: PLAN.md in the screenshots folder)
D: the report takes the app's look (palette: parchment, paper, sepia ink); the cards are sorted into 7 sections
with a sticky bar of names and folding headings; the title is the design's name; dark theme = dark desk with the same
sheets (figures keep their colours); print opens every part and shows the 3D view as a picture; the page no
longer overflows a phone (the Seidel table scrolls inside its card; grid tracks are `minmax(0, 1fr)`).
W: Rob via the orchestrator: move to the app's look, dark theme from it, a clear message... A full-dark theme (figures
redrawn) is a possible later step; the sheets stay light for now.

### 261206 Report redesign, stage 3: at-a-glance header, indicators, one-line unavailable analyses
D: top of the report = 3-6 key numbers + 6 indicators (spot vs Airy 1x/3x, focus offset vs depth of focus 1x/3x,
worst Strehl vs 0.8/0.5, light through 99%/90%, stops, transmission 90%/70%); the chips fold under "Specification".
Thresholds are mine, named in `report_header.py` and quoted in each sentence so Rob can change them.
W: Rob (via orchestrator): informational, rule and threshold in the sentence, grey where meaningless, never advice.

### 261206 Report redesign, stage 5: linked fields, parts table, 3D layers
D: fields are a row of chips under the section bar; ray diagram, spot, detector drawings and 3D rays follow them; a
Parts table + hover/click on lenses; 3D gets layer toggles, a section slider and a snapshot. Matplotlib stays for the
ray diagram (tagged), so no pan/zoom yet. Field of view tile is now "±11°" over "28.3 mm image field" (3 sig. figs).
W: orchestrator asked for the readable field-of-view tile after stage 3; plan stage 5 in PLAN.md.

### 261206 Report redesign, stage 6: the tolerance report on the new shell
D: sections + theme + print + phone fit as the design report; yield curve is a chart (hover/pin); ranked errors as
HTML bars linked to the holder table; holder table sortable with status shown as shape + word.
W: "draggable threshold" became click-to-keep read-out (generic for all charts); no per-error histogram exists in core.

### 261206 Report redesign, stage 7: comparison with a summary, overlays and a fitted, sticky table
D: summary table (deltas against the first design, best marked where a direction is better), overlay charts, columns
fit the window (3 designs at 1400 px no longer cut), sticky headers, theme/print as the other pages.
W: palette.DESIGN_COLOURS added (6 colours). Overlay is always shown (not a switch) as it sits in its own section.

### 261206 Report redesign, stage 8: keyboard, jump list, data download, icon
D: j/k/`/` keys, "Data" JSON download, inline favicon; same on design, tolerance and comparison pages.
W: the plan's "share link of the state" was left out: a report is a file, the state is the design file.

### 261206 The reports have no dark theme (Rob)
D: every report page (design, tolerance, comparison, live) is the warm paper look whatever the browser's dark setting;
the Theme button, its `localStorage` key and the dark desk colours are gone (the CSS variables stay).
W: Rob 261206: "The dark mode on web looks bad. Do the beige."
X: 261206 "Report redesign, stage 2: warm paper look, sections, dark and print" (its dark theme part).

### 261206 "Strehl ratio cannot be computed" on telescopes is right: the field edge, not the axis (#285)
D: no change to the wavefront or Strehl calculation. The Keplerian and Galilean telescopes, and the LSM54-850 in a system, say it because the worst Strehl of the sweep is at a field angle where the RMS wavefront error is 2 to 8 waves, not on the axis (Keplerian axis 0.29 with the RMS spot 1.7 times the Airy radius; 0.9 degrees 3.3 waves; 1.5 degrees 8 waves). `strehl_indicator` now gives that RMS and the angle in its sentence, so the axis spot beside it is not misread.
W: Zemax agrees: evaluation `keplerian_telescope` and `Galilean_telescope` give Strehl 0.208 and 0.169 on the axis (RaCr 0.207, 0.171) and 0.000 and 0.001 at 1.5 degrees; the RMS wavefront matches to 0.001 waves. An afocal output is handled (a plane wave along the chief ray, `c.wavefront`); with an eye the image is a retina, and the beam expander and 4f relay (collimated) give 0.999 on the axis as Zemax does.

### 261206 The header's spot judges the worst field, as the Strehl ratio does (#285)
D: `report_header.worst_spot` picks the field with the largest RMS radius over its Airy radius (no light: worst) from every field's spot at the plane the chips follow (`HeaderFacts.spots`, so the evaluation plane while separate, #283); the spot indicator, the RMS tile and `c.comparison_metrics` ("RMS spot radius (worst field)", formerly "selected field") use it. Keplerian: 178 um, 76 times the Airy radius at Field 1 (+1.5 deg), not the axis's 1.7. Chips, through-focus and the focus indicator stay the selected field's.
W: Rob 261206: the spot should refer to the same worst case as the Strehl ratio, so the header does not show a good spot beside "Strehl cannot be computed".

### 261206 No plot for an analysis with no data (Rob)
D: the design report leaves out a card whose result has an `unavailable_reason` instead of drawing an empty figure titled with it: transmission and pulse dispersion (a black box has no glass, #289: `r.glass_report.glass_cards` also skips their spectra, so nothing is in the chart data or the Data download), field of view, RMS against field, vignetting, rays at focus, footprint diagram and the three colour cards. Nothing says it is missing. Cards that already used `analysis_card_html` or the aberration cards' note are left to the work on that mechanism. The comparison page already drops a row no design can draw (`_missing_cell` for a design that cannot); the core computes the same as before. `figures.focus_label` is public.
W: Rob 261206: "do not make plots for which there are no data, e.g. not make the transmission and GDD plots if those numbers were not calculated"; then "if they don't apply, don't waste time telling us they don't apply".

### 261206 Live report: no floating bar, Save in the top bar (Rob)
D: the live report's floating bar ("Updates as the design changes..." and "Save a copy to share") is gone; the notice and the
"cannot be reached" text with it. "Save" sits top right (Data, Save, Print) and downloads the offline copy, named after the design
and the date. The static report never had the bar; it has no Save (it already is the file).
W: Rob 261206: "Remove the text ... Add a 'save' option to the top right and get rid of the floating bar."

### 261206 The report has no Tutorial card or switch (Rob)
D: the design report's Tutorial switch (header), the Tutorial card (teaching overlays on the ray diagram, one "?" per item), its CSS/JS and the
`raycrafter-tutorial` localStorage key are gone. The overlays stay for the GUI's teaching mode, `Bench.teaching_overlays` and the MCP tool
(`c.overlays`, `draw_annotations`, `teaching_explanation`).
W: Rob 261206: "Get rid of the tutorial card and checkbox. It is not helpful enough."
X: 261129 "Teaching overlays" (the report half).

### 261206 Cards that do not apply are left out, with no note (Rob)
D: an analysis that means nothing for the design (collimated output: encircled energy, angle of incidence, through-focus,
MTF, PSF, field curvature, rays at focus; ideal lenses and black boxes: Seidel; ...) is not drawn: `analysis_card_html`
returns "" and `aberration_report` gives None; `group_cards` drops empty cards and so empty sections. The dashed note,
its CSS and its reason line are gone. The window's tabs are unchanged (still greyed with the reason).
W: Rob 261206: "Encircled energy and Angle of incidence against image height are not valid for an afocal system, but they
have report cards"; then "Just don't show the cards or anything about them. If they don't apply, don't waste time telling us."
X: stage 3 "one-line unavailable analyses" (collapse with a reason). Kept: afocal image-plane plots in mm (spot, ray fan,
RMS vs field, field of view) still show. The header keeps its indicators ("not assessed"), not linked to a card left out.
N: the worked telescope examples have an eye as the last lens, so they focus on the retina and keep every card.

### 261206 The Seidel card shows only the sums; "Full report" shows every surface (Rob)
D: both views are in the page (a sums-only bar chart and table headed "Sum (mm)", hidden: the per-surface chart and table) so
the saved file and print work offline; `report.js` toggles them ("Full report" / "Sum only", `aria-expanded`) and keeps the
choice in sessionStorage so the live report's reload keeps it. `draw_seidel(result, sum_only=True)`. The page now has two SVGs for it.
W: Rob 261206: "The Seidel coefficients report graphic is pretty, but it should by default show only the sum. The user can
press a 'full report' button to see all of them."

### 261206 A black box keeps its pulse dispersion card (#289)
D: the rule "leave out a card without data" (above) applies per card: a black box now has a GDD from its surrogate
(analyses.md), so `glass_cards` keeps the dispersion card and `glass_chips` its tile; transmission's card and tile only with a
measured whole-box value (`whitebox.BOX_TRANSMISSION`). Test: `test_report_sections`, `test_black_box_gdd`.

### 261206 The focus indicator compares the offset with half the depth of focus (release review)
D: `focus_indicator` divides the best focus's offset by n'λ/(2NA²) (a quarter wave of defocus, Strehl 0.8 from
defocus alone), not by `depth_of_focus_mm` = n'λ/NA², which spans both sides of focus; thresholds stay 1x/3x.
W: an offset of the whole depth is half a wave of defocus (Strehl 0.4) and was graded "within", against the 0.8
of the Strehl indicator. Release reviewer's fix for v0.0.11; Rob to confirm.

### 261206 Focus indicator: half the depth of focus confirmed
D: Rob confirmed the entry above ("That's bad, yes. It should as you say.").

### 261208 Seidel card: chart in mm or waves, and a line when an aberrated lens is read scaled (#323)
D: the sums' chart has a "mm | waves" segmented button (`.seidel-units`, `report.js`, sessionStorage): mm = S1-S5, CL, CT (Zemax's, default), waves = W040, W131, W222, W220, W311 of the sums at the selected field's wavelength, in the colours of the S they come from. Both SVGs are in the page (offline; the button is hidden in print). The full per-surface view stays in mm. Under the card, one line per paraxial lens with aberrations whose terms are read scaled (`SeidelResult.lens_notes`).
W: Rob wanted the Seidel terms in the chart; a toggle keeps mm for the Zemax comparison and costs one SVG, not a second card.

### 261208 The Seidel card's mm | waves switch sets the whole card (#323)
D: in mm the chart and table are S1-S5, CL, CT; in waves W040-W311 at the stated wavelength, with no
colour terms (they have no wave form here). The full report follows it too (per surface in waves,
`waves_by_surface`; `draw_seidel_waves(sum_only=False)`). Default mm. Each view is in the page
(`.seidel-view`, report.js); the page has four Seidel SVGs. Supersedes the "full view stays in mm" of
the entry 261208 above.
W: Rob (261208): "keep mm available ... but never show both units at once".
