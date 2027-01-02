# report3d log

Decisions behind `report3d.md` (format: README "Maintaining these docs").

### 261126 One 3D scene for app and report; report carries three.js (#51, #52)
D: `c.scene` turns the bench into coloured meshes/polylines with a versioned JSON form. App draws
it with pyqtgraph.opengl (new dep PyOpenGL). Report embeds it with three.js 0.160.0, so a design
is shared as one offline file.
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

### 261206 Report redesign, stage 2: warm paper look, sections and print (plan: PLAN.md in the screenshots folder)
D: the report takes the app's look (palette: parchment, paper, sepia ink), whatever the browser's dark setting; the
cards are sorted into 7 sections with a sticky bar of names and folding headings; the title is the design's name;
print opens every part and shows the 3D view as a picture; the page no longer overflows a phone (the Seidel table
scrolls inside its card; grid tracks are `minmax(0, 1fr)`).
W: Rob via the orchestrator: move to the app's look. A dark theme was tried and removed (Rob 261206: "The dark mode
on web looks bad. Do the beige.").

### 261206 Report redesign, stage 3: at-a-glance header and indicators
D: top of the report = 3-6 key numbers + 6 indicators (spot vs Airy 1x/3x, focus offset vs half the depth of focus 1x/3x,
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

### 261214 Comparison: one scrolling page, row titles between rows, no MTF overlay
D: the side-by-side table scrolls with the page (no box of its own); design names stick below the bar. Row titles
are a line of their own above each row, with a ▼ that folds it. MTF is no longer overlaid (it stays side by side);
through-focus and RMS against field angle are only overlaid. The readouts are one panel per design, a line
each, with no fold. Figures are redrawn at their column's width, so their
text is not shrunk. X: stage 7's scrolling box with sticky row labels.
W: Rob 261214: the inner scroll "feels off"; titles between rows spread the rows apart and are easier to parse;
the overlaid curves need not appear twice.

### 261206 Report redesign, stage 8: keyboard, jump list, data download, icon
D: j/k/`/` keys, "Data" JSON download, inline favicon; same on design, tolerance and comparison pages.
W: the plan's "share link of the state" was left out: a report is a file, the state is the design file.

### 261206 "Strehl ratio cannot be computed" on telescopes is right: the field edge, not the axis (#285)
D: no change to the wavefront or Strehl calculation. The Keplerian and Galilean telescopes, and the LSM54-850 in a system, say it because the worst Strehl of the sweep is at a field angle where the RMS wavefront error is 2 to 8 waves, not on the axis (Keplerian axis 0.29 with the RMS spot 1.7 times the Airy radius; 0.9 degrees 3.3 waves; 1.5 degrees 8 waves). `strehl_indicator` now gives that RMS and the angle in its sentence, so the axis spot beside it is not misread.
W: Zemax agrees: evaluation `keplerian_telescope` and `Galilean_telescope` give Strehl 0.208 and 0.169 on the axis (RaCr 0.207, 0.171) and 0.000 and 0.001 at 1.5 degrees; the RMS wavefront matches to 0.001 waves. An afocal output is handled (a plane wave along the chief ray, `c.wavefront`); with an eye the image is a retina, and the beam expander and 4f relay (collimated) give 0.999 on the axis as Zemax does.

### 261206 The header's spot judges the worst field, as the Strehl ratio does (#285)
D: `report_header.worst_spot` picks the field with the largest RMS radius over its Airy radius (no light: worst) from every field's spot at the plane the chips follow (`HeaderFacts.spots`, so the evaluation plane while separate, #283); the spot indicator, the RMS tile and `c.comparison_metrics` ("RMS spot radius (worst field)", formerly "selected field") use it. Keplerian: 178 um, 76 times the Airy radius at Field 1 (+1.5 deg), not the axis's 1.7. Chips, through-focus and the focus indicator stay the selected field's.
W: Rob 261206: the spot should refer to the same worst case as the Strehl ratio, so the header does not show a good spot beside "Strehl cannot be computed".

### 261206 No plot for an analysis with no data (Rob)
D: the design report leaves out a card whose result has an `unavailable_reason` instead of drawing an empty figure titled with it: transmission and pulse dispersion, per card (`r.glass_report.glass_cards` also skips their spectra, so nothing is in the chart data or the Data download; a black box has a GDD from its surrogate, analyses.md, so it keeps the dispersion card and `glass_chips` its tile, and has transmission's card and tile only with a measured whole-box value, `whitebox.BOX_TRANSMISSION`, #289), field of view, RMS against field, vignetting, rays at focus, footprint diagram and the three colour cards. Nothing says it is missing. The comparison page already drops a row no design can draw (`_missing_cell` for a design that cannot); the core computes the same as before. `figures.focus_label` is public.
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
D: both views are in the page (a bar chart and table of the sums, hidden: the per-surface chart and table) so
the saved file and print work offline; `report.js` toggles them ("Full report" / "Sum only", `aria-expanded`) and keeps the
choice in sessionStorage so the live report's reload keeps it. `draw_seidel(result, sum_only=True)`.
W: Rob 261206: "The Seidel coefficients report graphic is pretty, but it should by default show only the sum. The user can
press a 'full report' button to see all of them."

### 261206 The focus indicator compares the offset with half the depth of focus (release review)
D: `focus_indicator` divides the best focus's offset by n'λ/(2NA²) (a quarter wave of defocus, Strehl 0.8 from
defocus alone), not by `depth_of_focus_mm` = n'λ/NA², which spans both sides of focus; thresholds stay 1x/3x.
W: an offset of the whole depth is half a wave of defocus (Strehl 0.4) and was graded "within", against the 0.8
of the Strehl indicator. Release reviewer's fix for v0.0.11; Rob confirmed ("That's bad, yes. It should as you say.").

### 261208 Seidel card: mm or waves for the whole card, and a line when an aberrated lens is read scaled (#323)
D: a "mm | waves" segmented button (`.seidel-units`, `report.js`, sessionStorage) sets the whole card: in mm the chart and table are S1-S5, CL, CT (Zemax's, default); in waves W040, W131, W222, W220, W311 at the selected field's wavelength, in the colours of the S they come from, with no colour terms (they have no wave form here). The full report follows it too (per surface in waves, `waves_by_surface`; `draw_seidel_waves(sum_only=False)`). Each view is in the page (`.seidel-view`; offline; the button is hidden in print); the page has four Seidel SVGs. Under the card, one line per paraxial lens with aberrations whose terms are read scaled (`SeidelResult.lens_notes`).
W: Rob wanted the Seidel terms in the chart; a toggle keeps mm for the Zemax comparison rather than a second card. Rob (261208): "keep mm available ... but never show both units at once".

### 261216 File sizes after the obstruction (#374)
N: see log/files.md "Files over the ~1000-line limit that grew with the obstruction".
261229 D: one page a kind of search, leading with builds; imaging plots stay side by side at the end (#622, Rob).
261229 D: "Perfect alignment" for "as designed", "Scanner position adjusted" (Rob).

### 261231 Scan points are not listed one by one in the design report
D: a bench that scans names its fields by scan angles ("Scan −10°, +5°"), picks them from a grid laid out as the scan, and says the light and the extremes once each (`r.scan_fields`). Rob agreed.
W: 25 equal beams, "Field 0" to "Field 24", took up the bar, the ray diagram and the footprint diagram and said little.

### 261231 Report cards two to a row, low, and without the detail beside the plot
D: the cards of a section fill its rows, heights are capped, figures are cropped to what is drawn. Field curvature is always zeroed on the axial focus, the distance to the image plane said in words. The footprint card has no legend or Zemax summary (the window, exports and `Bench.plot` keep them), the field of view no list of image positions. Rob's requests.
W: lone and full-width plots took far more page than they said; an offset of the image plane hid the curvature.

### 261231 The tolerance verdict comes first, with the gap to shim boxed on top (Rob)
D: "In plain terms" is the first card, before "What was checked". Must do is one box for the gap to shim, then a table with a row per part (each error's limit, what was assumed), not a paragraph per error; what else to expect is a line each.
W: ten like paragraphs in a third of the page hid the shim, the one step that matters most.

### 270102 What takes long in the live report comes after it, from a process of its own (#649)
D: the page asks for the card by a key of what matters to it; asking starts the work, a change of key kills its process; it is put into the page with no reload. Rob allowed a button instead, which was not needed.
W: a thread in the report's own process could not be stopped cleanly and would slow the next report. Ending the process after each card frees up to 800 MB, for about 2 s of starting it again.
