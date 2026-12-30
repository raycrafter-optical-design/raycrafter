# gui log

Decisions behind `gui.md` (format: README "Maintaining these docs").

### 261218 Continuous bench (#454)
D: Rob chose graph paper through the context bar and one charcoal hairline above the open analysis surface.
W: the grid distinguishes manipulation from observation without panel frames or a heavy divider.

### 261219 Curvature, distortion and detector tabs (#454)
D: field curvature and distortion are two tabs of one pane; the Detector tab is there only with a
detector or a tissue phantom. Rob's requests.
W: side by side each was too narrow; a tab with nothing to show invites a wasted click.
X: 261129 combined "Curv./dist." tab with a shared y axis.

### 261218 Two side drawers (#454)
D: the catalogue and its filters slide over the left half of Analysis; the source editor takes the
right column, opened by a button at the footer's far right that names the source. Neither moves
the other plots.
W: hardware picking may interrupt reading the analysis, but illumination is adjusted while watching
it. X: catalogue filters in the context bar; source tabs sliding out from the right edge on hover
(built and tried; Rob: "just not good").

### 261218 Focus lives in the footer (#454)
D: the focus action, its criterion menu and the lock sit at the left of the status bar, not in the
toolbar.
W: the toolbar is for placing parts.

### 261218 Tissue phantom section
D: Rob chose a schematic brass housing, hatched glass, emitter matching the bench ray colour and a separate property block.
W: match the toolbar drawings and keep numerical labels legible against the tissue stippling.

### 261224 The lens list shows every black box, faded where the beams cannot use it
D: a black box with no data at the beams' wavelengths stays in the list, faded and not selectable, with the wavelengths it
needs. Other lenses are still left out by coating. Rob's request.
W: they are few and precious; left out, a user would not know they exist.

### 261224 A black box is engraved with a small ray trace
D: under its name each packaged black box carries an infinity sign and three parallel rays, a lens line, and the rays meeting on
the side it focuses to (`c.element_drawing.engraved_trace`); it turns with the lens. Window and report.
W: a backwards tube lens could be told only from the taper, which nothing explains. Rob chose it, 261224;
a warning when the light disagrees was proposed with it and not taken up.
N: a long cone and a lens line, because a short cone read as an arrow, which on a rightly placed tube lens
points against the light. Laid out in pixels (the axes' scales differ); left out below 9 px. A user's own box has none.

### 261206 A black box is stamped with its short name
D: the side view (straight and folded) and the report's ray diagram stamp each black box with its
short name (`whitebox.short_name`: "SL50-2P2", "Cousa"), 25% opaque, across its middle, as big as
fits (`c.element_drawing.stamp_font_px`), left out below 9 px. Rob asked for it, 2026-12-06. Folded:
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
D: catalogue browser: category -> diameter -> lens tree, part-number search, filters for coating,
|f| range (log slider, on magnitude) and sign (hide +/-); the chosen lens's ghost follows the
pointer and snaps to the nearest gap it fits. W: log scale suits 4 mm-2.5 m. Snapping = no overlap.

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
D: a list of flds (diameter, angle, vergence, offset, wavelength) edited live in the `FieldEditor`.
Spot and SV show every fld; through-focus, MTF, ray fan, field curvature, f-number, autofocus use
the selected fld. W: Rob chose one way of setting a beam.

### 261124 SV fits the design (#17)
D: SV and report keep 0-450 mm x ±32 mm if the design fits, else reach 10% beyond IP (and above
the tallest lens). Refit after each update, never during a drag.
W: fixed axes cut off long systems (SMOD4.5, 760 mm). Fitting to rays rejected: they diverge
without limit after the last lens.

### 261128 Side-view rays: 3-31 per field; aliased while changing, 1.3 px once settled (#84)
D: `OS.rays_per_field` odd, 3-31 (`MAX_RAYS_PER_FIELD`), default 5. Rays aliased during changes,
antialiased 1.3 px once settled; highlighted 3 px, aliased. Up to `MAX_ALWAYS_SMOOTH_RAYS` (15 in
total) always antialiased; above `MAX_SMOOTH_THICK_RAYS` (50 in total) settled rays are 1 px. Rob's.
W: painting, not tracing, limits rays (12 lenses x 9 flds x 51 rays: 254 ms at 1.3 px); antialiasing
459 rays at 1.3 px took 0.25-0.8 s per repaint. More rays only clutter.

### 261128 A catalogue lens is placed once, then back to Move
D: after placing a catalogue or paraxial lens the tool goes back to Move with it selected (only
Immersion stays active).
W: the next ghost, snapped beside the new lens, looked like a second lens placed by mistake.
Keeping the browser open with no ghost rejected.
X: #70's add tools staying active until another tool.

### 261219 Drop-downs keep one order (#454)
D: all drop-downs are `CurrentFirstComboBox`; entries never reorder with the choice. A test
refuses a plain `QComboBox`. Rob's trial on `feature/454-workspace`.
W: lists that rearranged by the last choice were confusing.
X: 261128 "current choice on top" (kept the highlight from jumping as the list opened).

### 261129 Panels for the field sweeps (#44, #45, #46)
D: footprint, RMS against field and back aperture are plot tabs, computed on the slow path only while shown.
X: "No GUI panel at this stage" in 261129 "Field sweeps" (analyses.md). Rob chose panels.

### 261129 A collimated output takes the place of the image readouts in the status bar (#39)
D: while collimated, the status bar swaps RMS, magnification, EFL, BFL, f/# and Airy radius for
divergence, diameter and angular magnification; measured when nothing is dragged, as f/# is.
W: a second readout beside them filled the status bar. Rob chose this over a box on the SV or a tag.

### 261218 Tool palette ink drawings
D: Rob chose unframed drawings with flat backgrounds, hatched glass and coloured rays.
W: match the app icon and splash at 38 px, leaving the corners clear for S/W and menu marks.

### 261129 Vintage look: sepia inks and round icons
D: warm paper + sepia ink; colours named in `palette` and filled into the style sheet; context-bar
icons are medallions drawn in code, lettering serif.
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

### 261202 Windows and immersion media (#187)
D: Window and Immersion are tools of their own, each with its own icon (buttons since 261220,
below; first they shared the Lens button's menu). Media are drawn as a wash in their gap,
following the lens faces; the Immersion tool stays active; a filled gap can be selected with
Move and edited in the context bar. W: a medium is set per gap, not placed. Rejected
(261220): hiding them in the Lens button's menu, where they were not found.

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
D: click the image (line, curve or caption) with Move: the context bar then has its radii.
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
D: "Evaluation plane" box, z box and nearest-focus button in a slim row above the bottom tabs; the EP a dashed
indigo line on the SV, draggable, snapping to focal points and foci. While the EP is dragged the plots in view
(focus tab, middle tab, bottom right) follow live, within a budget (next entry); other drags keep the fast-path rules.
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
never saved writes to a temp folder and the status bar says to save it.
W: Rob asked for it: reports take minutes, so they are kept and found again by name and date.

### 261204 An Analyse menu; slim boxes slim in dialogs too
D: Analyse (after View): Web report (no shortcut), Tolerance analysis, Saved tolerance reports (a
submenu of this design's, greyed out with none), iPython console. `drop_down` / `number_box` set the
`slim` property; the style sheet gives it the toolbar's 0 px vertical padding anywhere.
W: Rob asked for both. In a dialog the general 4 px padding of a 22 px box clipped descenders (g, µ).

### 261205 GUI tests: no modifier key left held between tests (#251)
D: `tests/test_integration/gui/conftest.py::release_held_modifiers` (autouse) releases Shift/Ctrl/Alt
after each test; `test_isolation.py` runs the bad order.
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
D: `field_editor._keep_wide_enough` (Light and profile drop-downs) sets the minimum width to the larger
of the least width and the size hint; the fill-factor box has a fixed width from its widest text. With
`setMinimumWidth(least)` alone the layout squeezed a Fixed box 6 px below its hint on Linux (#262 review).

### 261206 A safety net around the update path (#277)
D: `MW.recompute_and_redraw` and `update_slow_plots` catch `Exception` (`g.safety_net.run_guarded`): traceback to the log
(`raycrafter.gui`), last drawing kept, status bar "This design cannot be traced or drawn (...). Edit > Undo to go
back." for 15 s. `g.app.main` also installs a `sys.excepthook` for any other slot, with a generic "Something went
wrong (...)" (a menu action's bug says nothing of the design). The undo step is recorded in a `finally`, so a
failing refocus does not make Undo skip one. Specific refusals stay as they were. Tests: `MW.reraise_errors` is
True in the GUI `conftest` (the net reports, then re-raises); the hook is never installed in tests;
`test_safety_net.py` sets it False. W: #268 and #270 were silent freezes (Rob agreed the fallback).

### 261206 Footprint diagram legend and summary never overlap (#238)
D: with 15 fields the report figure's legend ran into the Zemax summary text, and the window's in-plot
legend hid the rays and aperture. Report: summary at the bottom right, legend measured, widened into
columns and set smaller until clear (`footprint_figures.place_legend`). Window: legend in its own `legend_view`
beside the plot, sized to its text (`fit_legend`). One colour for many fields is the colour rule, not a bug.
Tests: `test_footprint_diagram.py` (bounding boxes, 1 to 20 fields) and the GUI file.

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

### 261206 Lenses snap onto the source plane of angled beams and onto a point source (#286, #300)
D: pointer only; the rules are logged in bench.md (#286, #300). `PlaneGuide` needed no change: it takes `key_planes.targets`.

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
D: the button reads "Glass/coatings - (black box)   GDD 4,908 fs²" (GDD from the surrogate, analyses.md), its tooltip the reasons of whichever number is "-". The dialog lists each lens's GDD with "-" for transmission and the reason under its heading; `glass_report` leaves out the card without numbers (and its tile; dev rule of 261206), lists the box in the GDD table and puts the wavelength range in the notes. Tests: `test_black_box_readouts`, `test_black_box_gdd`.
W: the button gave "-" for both while the reason sat only in the dialog's heading, and the glass path refused the whole design.

### 261206 A black box with a measured transmission in the glass readout (#289)
D: with the Cousa the button reads "Glass/coatings 86 %   GDD ..." and its tooltip adds "Cousa: 86 % (measured at 910 nm, ..., flat over 800-1300 nm assumed)"; the dialog has a row for the box; the report card and `get_transmission` (`black_boxes`) carry the source. See analyses.md.

### 261206 No evaluation-plane text on the plots; plots never clip (#297)
D: the blue "at the evaluation plane, z = .." caption on the plots is gone (`EvaluationCaptions` removed). The ticked "Evaluation plane" row above them and "at EP" in the status bar (#283) say the readouts follow it. The MTF panel's unavailable reason is a tooltip with a short title ("No MTF (hover for why)"), as field curvature's. `style_plot` leaves `PLOT_RIGHT_GAP_PX` right of every plot (the last tick label, e.g. "8", was half cut) and `TitleWidthCap` stops a long title widening the plot past its panel. Tests: `test_plot_clipping`, `test_evaluation_plane`.
W: Rob's call (#297). The long MTF title made the plot wider than the panel, so the legend text (at the right) was out of view.

### 261208 The aberrations panel is docked beside the side view; ticking changes only the lens (#323)
D: the paraxial lens's aberrations moved from a drop-down under the context bar to a panel at the
right of SV, open until closed (`aberration_settings`, `aberration_actions`). Ticking the box, placing
or editing changes only the lens's terms; only "Fill this lens" fits the beams (and `fill=True` in
`Bench`/agent tools, now default False). Tooltips a few words; explanation in the docs.
W: Rob (261208): the drop-down closed on every click outside it, ticking moved the bench (it made the
lens the stop and refilled the beams), long tooltips, text cut off.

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
one undo step; beams or object points clear it. The field list and settings are hidden while it is chosen.
W: Rob asked for it "as an option in the fields" with a drawing beside it; it is another kind of light. Open (Rob decides): the tool is still called "Fields"; object heights and NAs
cannot be edited while the phantom is chosen (choosing object points clears it; undo brings it back); no
memory of the last phantom's values.

### 261209 Field editor: room kept for what comes and goes; taller drop-downs and boxes (Rob)
D: the profile drop-down and the fill factor keep their room while hidden (`_keep_room`: `setRetainSizeWhenHidden`),
so a Gaussian profile or object points move and resize nothing. "Fill N % of the stop" moved from the values to the
settings, under "Fields fill the stop", in the row the (since removed) scan mirror's first box had.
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
D: the angle histogram is not shown in the window (`g.scatter_angle_plot` deleted; with the results table under the sketch it
did not fit at 1150x750); its data stays in `c.scattered_paths`.
W: Rob: "The histogram can go on the web report potentially."

### 261209 The window fits 1150 px on Linux again (release CI)
D: the field editor's Light row has no extra gaps (it was 484 px, the window 1155 on CI's Linux font); `PhantomSketch` may
shrink to 80 px wide (the phantom page, though hidden, sets the values stack's least width). macOS least width now 1134.
W: v0.0.12's tag CI failed every 1150-px fit test on ubuntu (1155 px). The scattered-light test no longer asserts a run is
still going after settle (at l_s 1000 um it can finish first).

### 261210 Start-up splash screen
D: `g.app.main` creates the `QApplication` first and opens `g.splash.StartupProgress`, so a desktop icon on Windows shows the version and each step (Qt, Optiland, the window, numba compiling) instead of nothing. Every step is still printed. `g.splash` imports no pyqtgraph/numpy (it covers that import).
W: the shortcut runs `pythonw`, with no terminal, and start-up takes seconds (minutes while numba compiles). The picture is a screenshot of the default bench, faded under a card; it is stored at 2x width and drawn at the screen's pixel ratio.

### 261212 Open in RayCrafter from the evaluation site (#292)
D: the link server gets a `GET /open` route (browser token, separate from the agent's) rather than a second server: one port, one
lifetime, and the agent protocol (`POST /call`) is untouched. The window downloads the file itself from the fixed site (the request only
names a repository path), so a page cannot push any file or URL in; Help passes port and token in the URL fragment, which no server sees.
W: no custom URL scheme (a pip install has no app bundle to register one). The token lives as long as the window (Rob, 261212 brief).
D: the opened design has no project file (`project_path` None): the bytes came from a web page, so Save asks where to put them.
N: with `--no-agent-link` there is no listener, so Help opens the plain address and the page's button explains how to get the link.
Tests: `test_design_download.py` (unit), `test_open_from_browser.py` (gui).

### 261212 Distortion joins the field of view; one quality-against-field tab (#345, Rob)
D: no Distortion tab. The field of view keeps its faint chief-ray grid alone, adds the largest distortion in
its one-line title by both rules (f-tan θ, f-θ), with no controls and axes fitted to the grid (Rob 261213: on a laptop a
controls row, a second title line and loose margins shrank the plot; the rule drop-down only changed the title's number, and
the curve tab draws both rules); "Spot centroid" sits in the Distortion tab (261219). RMS/field and Strehl/field are one "Quality/field" tab with
RMS spot / RMS wavefront / Strehl buttons. The HTML report keeps its separate grid distortion and distortion cards.
W: fewer tabs, each answering one question; the field of view already showed the chief-ray grid. An undistorted
reference over it was tried (dashed grid, then points under a blue grid) and dropped: Rob 261213 found the plain grid
clearer. "Spot centroid" changes the title's number, not the drawn (chief-ray) grid (agent's choice).

### 261212 Analysis modes: Summary | Rays | Field | Wavefront (#345, #346, Rob)
D: the three panes below the side view keep their places; a mode chooses their tabs: a stage mode puts one stage's main
plots side by side (Rays: Spot | Ray fan | Through-focus), Summary one stage per pane. Panels are moved between the panes'
tab widgets on a switch (`g.analysis_modes.AnalysisPanes`). Switched by joined buttons, Cmd/Ctrl+1-4 (View menu) or a
double click in Summary; never automatically (a lesson or the back aperture only brings a tab forward if shown). Mode and
each mode's front tabs are `QSettings` (window, not design); a fresh install starts in Summary. A mode whose tabs are all
greyed has its button greyed (reason as tooltip) and is not left by itself.
W: Rob's reading order rays -> field -> wavefront -> image (#346). Hidden plots were already never computed on the slow
path; since #519 the fast path's spot and through-focus are not drawn hidden either (0.3-1.6 ms of a 8-17 ms drag tick).

### 261212 The afocal phantom rule lives in core.availability (#348)
D: `c.availability.is_afocal_phantom` (phantom + collimated output + detector) and `NOT_FOR_AFOCAL_PHANTOM` decide both the
report's left-out cards (`r.phantom_report.AFOCAL_LEFT_OUT` is built from them) and the window's greyed tabs (spot, fans,
through-focus, focus rays, MTF, PSF, OPD fan, wavefront map, field of view, footprint diagram, quality/field), reason
`AFOCAL_PHANTOM_REASON`. The Detector (phantom density), field curvature / distortion, vignetting and back aperture stay.
W: the report (#335) and the window disagreed (#348); one function, as for the light guide (#330).

### 261212 Mode switch review fixes (#345)
D: a switch empties all three panes (signals blocked) before filling any, then computes each front once; greying is
quiet too. Only a clicked tab is remembered per mode and pane. A double click on a greyed tab, or into a mode whose tabs
are all greyed, switches nothing.
W: re-parenting a panel from another pane brought that pane's next tab forward and computed it (Summary -> Wavefront
computed six plots, two twice); greying overwrote the user's remembered tab (reviewer).

### 261212 One afocal phantom test for report and window (#348, #345 review)
D: `c.availability.is_afocal_phantom` also asks that the phantom's light can be followed (`phantom_unavailable_reason`
empty); the report uses it alone (it added `phantom_light is not None`). The Field of view stays greyed for an afocal
phantom, so its grid distortion % is then only in the report. W: the two disagreed for a phantom the design cannot follow.

### 261212 A lesson step may switch the analysis mode (#345 review, coordinator; Rob confirmed 261213)
D: the only exception to "never switch mode automatically": a step keeps the mode in use if it shows every plot the step
names, each in front of some pane at once; else the first of Summary, Rays, Field, Wavefront that does; if none, the one
showing most (a mode with the first-named plot first, then the current one, then that order). Never into a mode whose
tabs are all greyed. The lesson's end puts the student's mode back (`g.analysis_modes.mode_for_plots`).
W: with spot, ray fan and focus rays sharing Summary's left pane, a step naming spot + ray fan hid the ray fan, and in
Rays a step naming the field of view or back aperture showed nothing.

### 261212 Field curvature spans the design's fields (#345 review)
D: `c.focus_curves.compute_field_curvature` runs from 0 to `fields.largest_field_angle_deg` (the distortion curve's range,
as Zemax's plot), 11 angles in one trace as before; the window, report figure and chart follow `max_angle_deg`.
### 261212 Analysis tabs fit at 1450 px; narrow plots' legends (#345 review)
D: tab labels "Footprints", "Quality" (were "Footprint diagram",
"Quality/field") and narrower tabs in the analysis panes (`QTabWidget#analysisPane`: min-width 28 px, padding 5 px):
Summary's six middle tabs take 417 of 438 px at 1450 px (agent's choice of labels). The field curvature's legend is "T"/"S"
and its axis "focus shift (unit)"; both narrow plots put their legend in the corner with fewest curve points
(`g.analysis_panels.corner_away_from_data`). W: "Quality/" sat behind a scroll arrow; the legends sat on the curves and
the axis label was clipped.

### 261213 Inside y-axis name reads bottom to top; field of view grid darker (#345, Rob)
D: the inside y-axis name reads bottom to top (`angle=90`, anchored at its end at the plot's top left), and the field of
view's chief-ray grid is `palette.FOOTPRINT_GRID`, `FAINT` 10% darker (Rob 261213). The fields' chief-ray rings stay for now.

### 261213 The datasheet objective's GUI (#355)
D: its settings are in a drawer of its own (261225, #587, below; at first boxes in the bar and a "Limits…" dialog). The medium is a drop-down (Air/Water/Oil/Other) beside an always-shown index box, so choosing never moves a control.
D: the body is picked and dragged over its whole drawn extent (`drawn_extent_z`), the principal plane being inside it; the ghost's z is the principal plane.
W: Flip, Aberrations, Replace, Plossl, Save as user part and Aperture stop are left out of its menu, as the core refuses them; F says why in the status bar.
Tests: `test_objective_gui.py`.

### 261214 Colour by height, and a live ray fan (#360, Rob)
D: a view, not an edit: ticking draws the one fld with 7 rays (the design keeps its count; not saved, no undo step),
coloured by |height| (chief red, +-h share a colour); the spot's hexapolar rings 2/4/6 take those colours, the rest faint;
the fan gets a dot per ray. Ticking switches to Rays (spot + ray fan; Rob's "field mode" meant this). Needs the
aberrations panel open and one fld (agent's reading of "paraxial lens aberrations mode"; Seidel box need not be ticked).
D: the ray fan and focus rays in view redraw on every change, always (Rob 261214: ~1 ms each; no time budget).
Focus rays are coloured too (7 rays, `c.focal_rays.compute_focal_rays(fan_rays=)`).
D: fine focus: drag the image plane in Focus rays (Rob chose this over a side-view "zoom to focus" toggle;
that stays a later option). Frame held still during the drag so the plane sweeps through the caustic; user zoom
kept across live updates. View widened 1.5 -> 2.25 (Rob: "50 percent more", read as along the axis).
D: superseded same day (Rob: +-6 mm too wide for the ACT508, +-0.3 too narrow for a 40 mm asphere): no fixed
widening; the view spans the rays' crossings with their central ray (caustic) and the foci, plus the largest of
1 depth of focus, half the caustic and 0.5 mm (room to drag). -, round-arrow reset, + buttons beside a drop-down
sized to its entries; zoom 2x about the image plane.

### 261216 File sizes after the obstruction (#374)
N: see log/files.md "Files over the ~1000-line limit that grew with the obstruction".

### 261219 One eyepiece control for every telescope (#419)
D: `EyepieceControl` in the three telescope dialogs; none on the context bar (its "Inputs…" opens the
dialog, its results label shows magnification, true field and exit pupil). W: the bar has no room
for eyepiece, custom focal length and view beside the results; one place is simpler. Custom focal
length box sits in an always-shown row (a form layout drops the room of a hidden row). A bar control for quick
eyepiece swaps is deferred (Rob, 261219; #459).

### 261219 An instrument's warnings above the side view; its results in its dialog (#459)
D: off the bar. Only warnings (clipping, exit pupil, barrel, lit field) go in the side view's title
row, from the y axis across the plot; the row is kept, empty, while the design holds an instrument.
The full results are in the instrument's dialog; a kind with no summary lists them live (Rob, 261219).
W: on the bar they were cut to a few words and hidden by Detach. All results above the plot was too
much text (Rejected, Rob 261219); also rejected: a Summary-tab section, a "Results…" pill.

### 261220 A Custom button and its drawer; Window and Immersion buttons of their own (#368)
D: "My parts" became "Add custom lens" (U) on a Custom button with "Add custom mirror" (no key).
(The datasheet objective was there too until #587.) Their controls live in a drawer over Analysis, like the
catalogue's: saved parts, Rename, delete, then the design form. Window (W) and Immersion (I) are buttons, before the
Aperture. Saved assemblies (and live instruments) have a tool of their own in the same menu,
"Add saved assembly" (no key), whose drawer has the list and no form (Rob, 261220: at first a
heading in the custom lens list, then "sort out"). The custom mirror form starts with a sphere,
as `MirrorSpec`, the MCP tool and the mirror tool do (agent's choice when Rob asked for one
default, 261220).
W: the singlet designer (behind My parts > New…) could not be found. Assemblies under the lens
list mixed two kinds of part in one list.

### 261220 The parts drawers share one layout
D: the custom parts drawer is laid out as the cage cube drawer is, from shared code
(`drawer_page`): title row, the saved parts in a narrow list on the left, the form on the right
at its natural width, the drawer as wide as that (no wider). Name and Save part end each form.
Two drawers and two tools stay. Rob's decision.
W: the stacked layout (a fixed-height list over the form) scrolled the lens form for a few
pixels and left the mirror's drawer mostly empty.

### 261222 Focus guides on the side view (#495)
D: (Rob, 261221-22) View > Focus guides, on by default: dotted `palette.KEY_PLANE` rays from each
off-axis parabola's parent focus to its rim, parallel for RFL/3 on the other side, on the straight and
folded views. OAPs only (Rob 261222): a lens's or on-axis mirror's two foci are equally real, so the
lines meant little there; the first version drew them for every powered element;
slow path only (cleared while dragging). A view aid: not in the SVG or the report (Rob). 2 px dots at
0.9: 1 px at 0.55 was far too faint (Rob).

### 261222 The bench list and the 3D view are docked over the right-hand plots (#499)
D: (Rob's issue; the layout and the switch were chosen overnight under Rob's go-ahead of 261222, open
to change) one at a time over the middle and right panes, the spot pane kept; the separate windows
are gone; switched by Bench | 3D buttons beside the mode buttons and the View menu; covered panes are
not computed. W: rejected mock-ups: tabs at the right of the Analysis row (the illumination editor
covers them), buttons in the side view's corner (they hit the image tag).

### 261222 Agents' edits wait for an open menu or dialog (#516)
D: `AgentLink` keeps the calls in order and holds edits while a menu, drop-down list or modal dialog is open (`menu_or_dialog_is_open`); calls that only read go through. So they are while the user drags something (#531).
W: a menu holds element indices, so an edit under it made the user's choice hit another element.

### 261222 An agent's edit that places the image plane switches Lock focus off (#515)
D: and its reply says so. Rob: if he asked an agent to do something, it should switch the lock off when it needs to.
W: Lock focus refocused straight after, so the agent's image plane was lost without a word.

### 261222 A design an agent opens during a lesson ends the lesson (#531)
D: Rob: as File > Open does, but nothing is asked; the reply's notes say so. The user's own design, set aside for the
lesson, is replaced too; the call is refused if that has unsaved changes, unless `discard_unsaved` (the rule outside lessons).
W: the bench left the lesson, but its bar, page and "Lock focus" stayed as if it were on.

### 261224 The tool palette floats over the window's edge, with an edge marker for the chosen tool
D: (Rob, from mock-ups) the palette reaches 10 px into the context bar and stops 6 px above the bottom, over the footer, with rounded right-hand corners and a faint shadow (`palette_frame`). The chosen tool: an inset tan tile and a bright blue marker (`TOOL_MARKER`) at the window's edge; slate blue (`ACCENT`) at 3 px was too faint (Rob). The lens and parts drawers that slide out of it have the same corners and shadow, so they read as one piece with it.
W: the palette ended abruptly under the context bar; the old full-width blue-grey highlight ran to the palette's edges. Rejected: an inset tint, an outline ring, a raised paper key, a pressed-in tile.

### 261224 A ghost casts a shadow until it is placed
D: (Rob) a soft shadow under the ghost, offset down-right, makes it look lifted above the bench (`ghost_shadow`). Blurred by shrinking and enlarging a small picture in screen pixels: about 0.3 ms per pointer move.
W: Qt's `QGraphicsBlurEffect` blurs in the item's units (mm, scaled differently in z and y): it smeared into a dark box.

### 261225 Gap labels kept on screen; Tab between gap boxes (#303)
D: (Rob's plan on #303, items 3-4) a label is moved in from the view's edge rather than cut off; when its rows are full it goes beside another with a dotted leader. Tab / Shift+Tab step through the gap boxes along the axis, skipping fixed gaps.
W: small gaps at the left edge had their labels cut off, and a run of small distances needed a click each. Zoom (items 1-2) waits for a hand test on a trackpad and a Windows mouse.

### 261225 Zooming into the bench (#303)
D: (Rob's plan on #303, items 1-2) zoom about the pointer, z and y alike, the whole view the furthest out; panning only while zoomed. An edit leaves the view where it is, even if what was looked at has moved away. Labels, tags and captions of what is out of a zoomed view are hidden rather than held at its edge. The Fit pill is left of Fold's room, so there is a space between it and y/z without fold mirrors: no pill moves another.
W: thin layers (a 0.17 mm coverslip) were under 1 px wide. A scroll that coasts on after a zoom is dropped, or letting go of Cmd turned it into a pan. The y axis keeps its width while zoomed: narrower numbers shifted the picture 11 px under the pointer. Rejected (on the issue): a nonlinear axis, a magnifier inset.

### 261225 The datasheet objective has its own button and a drawer with a live diagram (#587)
D: a button directly under the paraxial lens (both are ideal lenses), no longer in the Custom menu; one wide drawer for the one being placed and for a selected one; no dialog and no row in the bar. Every input redraws a section drawn from the `AplanaticObjective`'s own trace, light from left to right as on the bench, both axes at one scale; what cannot be to scale is named in it.
D: a number is drawn while typed but applied when finished, as everywhere else (one undo step, no trace per key). A refused value stays in its box with the reason and is tried again with the next change, so NA 1.0 then Water works in either order. A field limit is shown as one curve on its side, the light collected against the distance from the axis, with 0 mm on the section's axis and a scale of its own. Rejected: the section's scale (the plot was too small to read well); a column of cones at five heights, each with its share (unusual, and harder to read than a curve).
D: an undo or an agent's edit keeps the objective selected and its drawer open (by `element_id`), only for the objective: other elements are deselected by a rebuild, as before.
W: half of the limits were behind a dialog, and nothing showed what a value meant. Rejected: putting a refused value back at once (the user could not see what was refused, nor change NA before the medium); clipping the field at a front aperture's own edge (a small back aperture may stop the light much nearer the axis).

### 261226 The x-z view of benches with mirrors and scanners (#576)
D: the whole bench is turned a quarter turn about the axis on the drawing copy and drawn by the y-z code, for every kind of part; the rays are the design's own, drawn by their x. The folded view draws x-z where every fold stays in it, else it stays y-z (the pill greyed); a bench folded to the side opens there in x-z by itself.
W: one rigid turn cannot show a part turning in a plane it does not turn in, and no part needs drawing code of its own. Rejected: projecting an out-of-plane fold flat (lengths and angles would be wrong).

### 261226 Wave plates share the Window button; polarisation is a readout of its own (#592)
D: one tool for the three plates, the kind chosen in the bar; the share in the footer beside "Glass/coatings", not in it, so that turning a plate moves one number and not the other.
W: they are windows with an axis; three more buttons would lengthen the palette. The state behind each part is a table in the window the footer opens, as it is about the same central ray.
X: one drop-down for both ways through the cube, to save room (it would change the page people know): the boxes say "straight" and are narrower instead.

### 261226 Wave plates and polarisers have a button of their own (#592; supersedes "Wave plates share the Window button")
D: (the operator) a button under Window whose menu holds the half-wave plate, the quarter-wave plate (shown first) and the linear polariser, each a tool with its own icon, as the other buttons with menus. The kind can still be changed in the bar; while placing, the button follows. The window's least height now holds every tool.
W: in the Window button's menu they were hidden. Icons: a plate seen at an angle with the light's polarisation before and after it; an edge-on plate looked too much like the window, a round one face-on said nothing of what each does.

### 261229 Catalogue wave plates, polarisers and cubes are chosen with their tools, not in the lens catalogue (#592, operator)
D: a drawer beside the Wave plate / polariser and the Beam splitter cube tools lists Thorlabs' parts, "Custom" first; a part fills the bar and only its axis or ways stay the user's.
W: the lens catalogue holds lenses, and these parts have tools already.

### 261226 A slow redraw draws the rays first, the cut spots follow (evaluation#318 Job 32)
D: (the operator, 261226) a safety net: over 100 ms of traces, the next redraws keep cut spots' patterns and `g.exact_spots` measures
them in a thread once the bench is still for 0.2 s. An edit shows at once on any design and machine.
W: `g.redraw_budget` goes by measured time, so no list of slow designs. Rejected: never refitting while dragged: within the
budget the refit is affordable, and the pattern of a cut beam can be far off its spot
(582 cut spots of the catalogue: RMS off by 4 % in the median, 16 % at the 90th percentile, 3.8 times at worst).

### 261226 The other way out of a cube is a stub with a share, not a second arm (#592, operator)
D: 15 mm of dashed light with an arrow, fading with its share, and both shares in whole percent beside the cube; of the light at the diagonal, so they add up to 100 on each pass. A range of more than 10 points is given by its ends ("0 to 95%"), a smaller one as "about 25%".
W: it says what the cube does where one looks for it, without the clutter of an arm that is not there. In the folded view the shares of the way back say "back"; the straight view has each pass at its own cube.
X: percentages of the light sent in: on the way back they would not add up to anything one can check by eye. Words in the 3D views: neither viewer draws text.

### 261228 The slow path takes its parts one per event-loop turn
D: `slow_timer` runs one part, then starts itself again at 0 ms; a redraw starts them all afresh. `update_slow_plots` still does all at once.
W: together they held the window for 0.6 s on a bench of 120 surfaces, and for 0.25 s once each was quicker.
X: a worker thread for them: they draw as they go, and Python's lock would hold the window up all the same (which is why `exact_spots` waits for them).
261229 D: list: histogram + dashed line only, drawings larger, "x in practice" (Rob: squished, black line dominated).
261229 D: the searches for light draw designs straight, not folded (Rob: folded takes too much height); saved ones are redrawn as they are opened.
261229 D: a removed past search goes to the Trash (macOS, Windows), renamed so that it can be told there; Linux asks, then deletes (Rob).
