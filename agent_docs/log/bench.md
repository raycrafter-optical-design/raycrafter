# bench log

Decisions behind `bench.md` (format: README "Maintaining these docs").

### 261219 Switching beams and object points loses nothing (#454)
D: the fields of the other kind are set aside in `OpticalState.set_aside_fields`, kept with
their fields as fields are added and removed; chief-ray angle, wavelength and colour come from
the fields in use. The source plane's move to object points is set aside too
(`set_aside_source`) and undone unless it was moved again; a locked gap returns as a gap.
Not saved in files (would need a new file version). Rob: it should not reset.
### 261126 Undo = whole-OS snapshots (#37)
D: `c.history.UndoHistory` stores OS copies, recorded when nothing held (drag = 1 step). Quick
edits to one value merge. New/Load clear history.
W: snapshots cover future OS fields (locks, goals) free; cheap. Merge stops spinbox flooding.
Clearing simplest; unsaved-changes prompt exists. Merge+clear: Rob agreed.

### 261126 Typed gaps refused, not adjusted (#35)
D: too-small gap (surfaces overlap, or <1 mm to IP) refused, minimum shown. "Lock focus" on ->
IP gap can't be typed. Plossl inner gap shown but fixed.
W: silently changing a typed number misleads; "Lock focus" would overwrite it at once. Rob agreed.

### 261126 Gap locks = a flag per element (#36)
D: `locked_to_next` on each element + `OS.image_gap_locked`. Locked gaps form blocks that drag/swap as
one. Locked IP gap moves IP with last lens; refuses autofocus, "Lock focus", lenses behind;
typing a locked gap refused.
W: one mechanism for moving together.

### 261126 Assemblies replace Plossl groups; user parts in the user's folder (#43)
D: `assembly_id` + a name per asm in OS. Plossl = asm named "Plossl pair". Lock gaps then "Make
assembly"; flip reverses and flips lenses in place. "Save as user part" -> JSON in the platform
data folder (`c.user_parts`).
W: Rob chose the user folder so parts are shared between designs.

### 261126 Fields defined at a SP with its own z (#41)
D: `OS.source_z` is where each fld's diameter, offset, angle, vergence apply. SP gap locked at
0 mm by default (follows the first lens); unlocked, SP stays and lenses stop at it. Rob's choice.
X: 261124 "beam defined at first lens's front vertex" (optics.md); offset rule of 261124 "ZMX
fields are aimed through the stop" (files.md).

### 261126 Replacing a lens keeps its rear PP (#63)
D: "Replace with same f…", "Swap lens…", "Replace with paraxial" put the new lens's rear PP
where the old one's was. Locked gap in front keeps the front vertex; behind keeps the back
vertex; an overlap opens a free gap (see 261203 below). Plossl member: replace both or split. Picker coating filter defaults
to "suits the beams"; "same f" = same sign, ±10%.
W: Rob's choice, for teaching: focus barely moves. Keeping front vertex or centre shifts focus.

### 261126 Gap optimisation: own rays + 1-D search (#38, #56)
D: "Collimate output"/"Focus" scan the allowed gap range with RaCr's launched rays of the
selected fld, then SciPy bounded scalar minimiser. OL system built once per search; trials set
thicknesses. Clipping gaps never chosen. Flip of a neighbour suggested if merit <= half and
better by >= 5 urad or 1 um.
W: OL's optimiser ignores fld offset (#10) and is unbounded. Rebuild per trial ~1 s; this 0.1 s.

### 261126 OM is a thin front over topic modules
D: editing logic moved from `c.model` (998 -> 541 lines) into `c.placement` `c.moving`
`c.assemblies` `c.replacement` `c.gap_optimisation`; OM methods are one-line wrappers.
W: each feature added 30+ lines to OM. Rob rejected mixins (unclear where a method lives) and
sub-objects (`model.gaps.set` changes every caller).

### 261126 Plossl from one lens, centred on its optical centre (#67)
D: "Make Plossl" duplicates a positive lens; pair centred midway between the original's PPs.
Locked gaps keep length (joined lenses move outwards); overlap refused. Singlets: curved faces in.
W: issue asked for optical centre; positive only = Rob's choice. Achromat pairs reach further
forward than back. Rob agreed.

### 261126 "Collimate after the element" = lens or asm behind the gap (#66)
D: gap menu measures the system output or light leaving the element behind the gap (next lens,
or its whole asm). Core takes any lens behind the gap (`measure_after_element_index`); later lenses
are left out of the search, rims included.
W: an asm is used as one unit; core already allows other measurement points. Rob agreed.

### 261128 The bench is one sequence of elements (#71)
D: `OS.lenses` -> `OS.elements`; edit functions take `element_index` (`move_element`,
`delete_element`, ...). Same in `Bench` and agent tools (`bench.elements`,
`get_design()["elements"]`), no aliases. Apertures join this sequence. Rob agreed.
W: apertures then get dragging, typed gaps, locks, asm and undo unchanged; #79 and #91 will add
elements too. A separate aperture list (no gaps or locks) or keeping the name `lenses` rejected.

### 261128 A detector is a sensor on the image plane (#91)
D: one at most, on the IP, centred, round or rectangular. It reports, per fld, the share of the
light launched that lands on it, shown in its own Detector tab.
W: Rob's choices. A separate part elsewhere on the axis rejected (blocking rules, rays at a
second plane; other planes may come with #96). Off-axis offsets not wanted.

### 261128 Elements may come within 1 mm of the start of the axis
D: `FIRST_ELEMENT_MIN_Z` 20 -> 1 mm. Rob's choice.
W: objectives with 15 mm focal length or less need an object closer than 20 mm.

### 261128 What happens to the aperture stop as the bench is edited (#83)
D: an open aperture takes its present size as it becomes the stop, and cannot be opened while
it is. Replacing the stop lens passes the role to what takes its place. Rob agreed.
W: a stop needs a size of its own, as the rays follow it; a replacement keeps the design's stop.

### 261128 Apertures may stand in a locked gap or inside an assembly
D: a zero-thickness aperture may be placed or dragged into a locked gap or asm (a drag puts it in the
free place nearest the pointer, into locked gaps and asms); deleted, it leaves the gap locked. Real
and paraxial lenses still need the gap unlocked. Rob's rule. A drag of an aperture that a locked
gap joins to a neighbour moves the whole block, as for a lens (261217: dragging it out alone ignored
the lock; Rob called it a bug). To move it alone, unlock its gaps.
W: it changes no lens spacing; needed for a stop at the intermediate focus of a fixed relay.

### 261129 Focal points are marked, and elements snap or move to them (#77, #107)
D: F and F' of a lens, or of an asm as one optic, are shown for what is hovered or selected;
while dragging or placing, elements snap to them and to foci, by themselves or by their own F or
F'; a menu moves them there exactly. Rob's choices.
W: eyeballing is not enough for an iris at a focus or an objective's back focal plane. Images of
the source or stop are left to #96: in the 4f systems of interest they fall on f.

### 261129 The back aperture is a mark on an element, saved with the design (#44)
D: one lens or aperture may be marked `is_back_aperture` (`c.back_aperture`); project format 8.
It changes no optics. The window, report and scripts all use it. Rob's choice.
W: choosing the plane afresh in each view (not saved) would let them disagree. A free z position
rather than an element left to named planes (#96).

### 261129 Named designs are kept beside the bench, not in it (#81)
D: OM holds `named_designs` (name, note, bench copy), saved in the project file. The current one
is the last chosen, else the one the bench matches. Choosing one is an undo step;
keeping, renaming and deleting are not. The design on the bench takes its changes when left or
saved, with no prompt or Update button (Rob: always updated anyway). Not as they are made:
"change, then keep as new" must leave the original alone.
Deleting the design on the bench shows the one shown before it, else the next, else an empty
bench (Rob). A named design has no import record. Rob chose named
designs over sending snapshots to the browser or comparing saved files.
W: outside OS, undo snapshots stay small and undo never changes the list. Matching by content
keeps the current design right after undo. Lessons (#92) reuse the idea for their steps.

### 261129 A collimated output: the number of beam angles decides (#57)
D: one angle: IP just behind the last element; on autofocus and "Collimate", SP also goes to the
first lens if every beam is collimated on the axis and the source gap unlocked ("Lock focus"
never moves SP). Two or more angles (and object points): IP at the image of SP, wherever SP is.
W: Rob's choice. Going by where SP stood sent an expander's IP ~1.3 m away (SP 11 mm in front).
Forcing 1 f behind the last lens rejected: beams cross there only in a true 4f.

### 261129 Planes on focal points are labelled, and an edit that moves one off is reported (#57)
D: gap labels show "= F"/"= F′", or "9.2 off F" when within 25% of the focal distance (only
for a collimated output from several beam angles, or object points). A lens change that takes a
plane off a focal point raises a bar with "Move back". Rob chose both, to try them. Thresholds
and the condition: ours.
W: Rob missed that a locked source gap, kept through a Plossl swap, left SP off F. An absent
"snapped" mark was rejected as easy to overlook; a lock that holds "on F" is left for later
(needs state and file format). Lens-to-lens spacing is not labelled: real-ray "Collimate" ends
a little off confocal, so it would warn about good designs.

### 261130 Telescope examples keep their eyepiece orientation
D: curved face to the objective stays, in both examples. Rob's choice.
W: flipped, the on-axis spot is 4-8 times smaller but the tilted one 20-50% larger.

### 261130 "Move back" makes room for an aperture (#57)
D: focal point in front of (or within 1 mm of) the axis start: the whole design shifts along. At
or beyond the IP: the IP moves behind it, unless its gap is locked. Rob agreed.
W: refusing left a warning with no way to act on it. Moving the IP may lose focus: accepted.

### 261130 An open back aperture is drawn as a plane with no size (#138)
D: dashed line of fixed height tagged "no size set", not a diaphragm following the beam; the
element menu's "Set pupil diameter…" gives it one. Rules and results unchanged. Rob's choice.
W: a pupil that opens with the beam is confusing. Rejected: requiring a size when marking it (it
would block light, and a size copied from the beam is arbitrary).

### 261201 Elements have ids that are not saved (#32)
D: a random string per element, accepted by `Bench` and agent tools wherever an index is. Not
written to project or ZMX files; a replacement takes over the old lens's id. Parameters named
`element_index` became `element` there, no aliases. Rob agreed.
W: an index changes as elements move, also by hand between two calls of a connected script.
Scripts need to hold a lens only while they run; saving ids needs a new file format. Random,
not counted: a stale id never matches an element of a later session.

### 261201 Fold mirrors: straight path, traced unfolded (#60, #150)
D: a flat mirror is an element (`PlacedMirror`) with no thickness along the path, traced as a
tilted air surface that clips; nothing reflects. z is distance along the light. Round,
rectangular or elliptical (45 degrees). Never the stop; may go into locked gaps and assemblies,
as apertures may; an assembly holding one is not flipped. Rob agreed.
W: OL is wrong or refuses after a mirror (thin lens, paraxial engine: evaluation issues 1, 2, 8),
and unfolded every length rule and analysis carries over. Cannot do tilted plates, curved or
scanning mid-path mirrors (#151).

### 261201 A design brings its own stop, filled (#146)
D: a lens with its own stop put on a bench with no stop becomes the stop and the fields fill it
Added, inserted or swapped in; not on loading a file.
W: Rob chose this over only tagging it, or nothing: a design's rays should go through its iris
without being asked. Typed widths and object NA are then unused until filling is unticked.

### 261201 Autofocus may go by the RMS wavefront error
D: second criterion beside the smallest RMS spot (still the default), of the selected fld only.
Right-click menu of the Focus button; "Lock focus" follows it. Rob asked for Zemax's most
plausible alternative.
W: with spherical aberration the smallest spot is a ring. Zemax's Quick Focus has spot radial, x,
y, and wavefront; x and y are for astigmatism. Zemax averages all flds and wavelengths; RaCr not.
N: 261214 (#321, Rob agreed): the wavefront search starts from the spot focus, not the IP's
current place. From a far plane its linearised steps drifted ~170 mm away on a turned-round 40x.

### 261202 A window is a PlacedLens made from a WindowSpec (#185)
D: flat plate = `PlacedLens` with two flat surfaces and `window` (material, thickness, coating);
diameter = lens's. Saved as its spec (element type "window"). Edits go through
`replacement.replace_lens`. Coatings: Thorlabs and Edmund broadband tables. Rob agreed.
W: every lens rule (move, locks, drawing, trace, transmission, STEP, ZMX) works unchanged; a new
element kind would touch every one.

### 261202 A medium per gap, kept by the element in front (#186)
D: each gap's medium = `medium_after` of the element in front (SP gap: `OS.source_medium`), incl.
the SP and IP gaps; nothing beyond those planes is traced. An element put into a filled gap
fills both sides; deleting keeps the medium in front. Open apertures never separate media.
Rob chose a medium per gap over a fluid region with its own ends.
W: same mechanism as locks; a region with ends needs rules for elements inside it.

### 261202 Drags, placing and swaps keep concave faces clear at the rim (#58)
D: neighbours keep `touching_gap_mm`. A bench that already overlaps loads unchanged and can be
edited, but a pair never gets closer. A swap widens the inner gap, moving the pair into the
free gaps either side if need be; with no room it is not made.

### 261202 The image has a tangential and a sagittal radius (#191)
D: `OS.image_tangential_radius_mm` and `image_sagittal_radius_mm`; equal = a sphere, else a toroid as
Zemax's TOROIDAL. Moving the image moves the surface (rays meet the moved surface); results about
planes use the plane through its vertex. "Bowl" (keep them equal) is the window's aid, not saved.
W: matching Zemax on the TWINKLE lenses (position + slope*shift was 4 % off on a steep case). A toroid
has exact circles in both planes and is what Zemax exchanges; Optiland's biconic is a sum of two
circles, no sphere when the radii are equal.
N: 261222 (#195): with equal radii the image may also have a conic constant and even aspheric terms
(`OS.image_conic`, `OS.image_aspheric_coefficients`), as Zemax's EVENASPH; Rob agreed to the fields.

### 261202 One test for a real focus, measured from the last lens (#167)
D: `focusing.real_focus_z` for autofocus, through-focus, rays through focus and focal shift; a
focus counts up to 3000 mm behind the last lens, collimated or not; beyond that only if the light
converges to it as a real cone faster than f/100 (beam width at the last lens, from the spot's
rays, / distance >= 1/100: `focus_is_near_enough`), as the Hubble's is (f/24, focus 6.4 m behind
the secondary, #422). The wavefront search uses the same rule, from the last lens. Rob chose the
cone rule (Rob, 261219) after the review found that an earlier rule of max(3000 mm, 2 x |EFL|)
broke afocal outputs: with the EFL huge the limit vanished, so an eyepiece's or misadjusted
beam reducer's output (f/800 and slower) got a "focus" metres away instead of reading as
collimated (#167). It builds no system.
W: they disagreed (600 mm for a collimated output vs 2000 mm, NA > 1e-4), both from the IP, so
autofocus depended on where the IP was. 3000 covers the f = 2500 catalogue lens. Rejected: 2000;
600 for collimated outputs (a 1 mm beam through f = 1000 mm would have no focus); 2 x EFL (above).

### 261203 Flips and replacements that overlap at the rim are refused (#194)
D: an overlap the bench already had may stay but not grow (`gaps.new_overlap_mm`). A replacement
that would overlap opens a free gap to make room (261217, Rob: refusing looked like a bug): the
run moves back from what is in front, and what is behind it moves back with all beyond. Only a
locked gap is never changed: a rim overlap across one is refused, saying to unlock it. A flip is
still refused. Rob agreed.
W: a replacement should just work; `Clearances` is for moves; these edits change shapes.

### 261203 Every element can be named; `name` is the name (#109)
D: `label` on lenses and apertures as on mirrors; `name` returns it, else the usual name, so
focal points, snaps, tags, report and agents show it. Asm renamed with `rename_assembly`. Not
written to ZMX (Zemax is surface-based). Fields not named yet. Rob's choices.
W: one property used everywhere, rather than a separate display name to wire into each label.

### 261203 A replaced lens keeps the user's name (#109, #189)
D: `replace_lenses` passes `label` by position, as it does `element_id`; deleting drops it.
Also covers a window whose spec is changed (it is rebuilt and replaced). Rob's choice.
W: a name says what the lens does (e.g. "Objective"), which survives a change of part.

### 261203 Fields can fill a fraction of the stop (#204)
D: `OS.stop_fill_fraction` (default 1, 0.05 to 1): fields filling the stop aim their rim rays at
that part of its radius. GUI: "Fill ..% of the stop" in the form row shared with the other
"what sets the beam" boxes, only while the flds fill the stop. ZMX: listed as left out. Rob decided.
W: Zemax fills only the pupil the file's aperture gives at a lens-face stop. Not written to ZMX:
an EPD would be paraxial, not the real-ray fraction; Rob can ask for it later.

### 261203 The image surface has a clear opening (#225)
D: `OS.image_semi_aperture_mm` (round, centred, None = none), in `c.image_surface`; editable (context bar
"Clear radius" on a selected image, `Bench.set_image_semi_aperture`, MCP tool), saved, written to ZMX as CLAP.
Not an Optiland aperture: as in Zemax, the ray fan (`compute_ray_fan`) and the share of light (`c.vignetting`)
are cut by it, the spots and RMS against field are not (#228). Rob: "do it" (2026-12-03), as a design feature
for sensors, field stops, pinholes and fibre cores.
W: twinkle_collection: a clipped trace made the RMS spots 5 % low from 5.4 deg; drawn against a blocked
chief ray its fans end where Zemax's do (|y| = 2.4997 mm at +-10 deg); Zemax's RMS-vs-field operand ignores
the opening (equal to 1e-8 up to 7.2 deg).

### 261204 The evaluation plane: one global plane, part of the design (#245)
D: `OS.evaluation_plane_separate` + `OS.evaluation_z` (saved, undone; not "modified since import");
the follow analyses get the design cut off at the EP (`evaluated_state`), in one place per front end
(OM wrappers, `Bench`, `draw_named_plot`). Coupled = the state itself (bit-for-bit, tested against
dev 0190880). Rob's decisions 1-4 in #245.
W: one thing to drag and watch; cutting the design keeps every analysis unaware of the plane.

### 261204 A stop behind the evaluation plane still sets the pupil (#245)
D: the cut-off design keeps its whole design; when the fields fill a stop not in the cut, rays are
aimed by the whole design and traced through the cut (`stop.aiming_design`). A stop in front: the
cut aims itself (same rays). Elements behind the EP, apertures too, clip nothing.
W: of the two options in #245 this needs no new pupil model; a naive cut launches the fields as
typed (tested to differ). Rejected: giving the cut a copy of the stop (wrong surface numbers).

### 261204 Evaluation plane editing rules (#245)
D: in a gap only (inside a lens refused), from the first lens's back, with no upper limit: behind the IP
the analyses cut the design there as if nothing were at the IP, SV draws faint ghost rays to it, and
holding it at the right edge grows the axis (by timer). It keeps its z when elements or the IP move;
while an edit leaves it inside a lens (-> nearer face) or in front of the first lens's back, it is used
there and returns to its z once free. Re-coupling keeps the z; the first separation puts it half-way
from the first lens's back to the IP.
W: as the SP keeps its z; nothing to refuse after other edits, so no edit learns about the EP. Rejected:
refusing edits that cross it (#245: "let the EP move out of the way"); stopping at the IP (Rob: unexpected).

### 261204 The tolerance set is part of the design (#252)
D: `OS.tolerances`: mounting tolerances set by the user with per-lens overrides; manufacturing
tolerances default from the vendor's spec for the catalogue family and are editable per lens;
saved in project files (format 27).
W: the issue (proposal item 2).

### 261205 A scanner is not tied to a lens it never had a gap to (#265, #260)
D: lenses snap and "Move to" by F/F′ onto scanner or object. Lock on an empty bench: 261206 (#300).
W: the default lock put a 0 mm gap under a physical mirror.

### 261206 Cutting a perturbed design off keeps its misalignments (#253)
D: `evaluation_plane.cut_off` of a `PerturbedState` returns a `PerturbedEvaluatedState` (`c.perturbation`) with the misalignments of the lenses kept, not a plain `EvaluatedState`; no special case in tolerancing. Logged in analyses.md ("Tolerancing judges and refocuses at the evaluation plane").
W: a cut build lost its decentres and tilts. Rob asked for the tolerance analysis at the EP (#253).

### 261206 A scanner off F is flagged and fixable; autofocus says why it refused (#279)
D: the gap label warns "x off F" however far a scanner in front of the lenses is from the first lens's F (first for
the source-plane scan mirror, removed in #482; for bench scanners 261222 #501); a bare SP has the near-F rule. Autofocus's refusal
for a collimated output with no real SP image names the cause (SP off F of the first lens unit, and where the
beams cross once on F; plain message if on F would not give a real image). `focal_links.put_source_on_focus`
(gap menu "Put scanner on F of ..", a bar with that button after the refusal, `Bench`/MCP `put_source_on_focus`)
moves the SP or the scanner only, refused while a locked gap holds it to the lens. Rob: "If there are scanners on the bench then we
should assume something needs to be 1 f from the scanners. So it's ok to have the flag in this situation.
Normally I would not presume what the user intends."
W: the design of #279 had its scanner 32.3 mm off F (more than `NEAR_SHARE`), so autofocus failed silently.
`has_one_beam_angle` moved to `c.fields` so `c.focusing` may import `c.focal_links`.

### 261206 Beams at several angles: the source plane is built on like a scanner (#286)
D: with beams at two or more angles the source plane is a snap and "Move to" target for a lens's F ("its F on the
source plane"), unless a lock holds it on the first lens with no gap. One angle: unchanged. The off-F warning stays for
scanners only (#279). Lock on an empty bench: 261206 (#300). Rob (#286): "The lens also does not snap its front focal
plane to the source. That should happen, I feel."

### 261206 The source gap's lock holds on an empty bench only where the source plane is placeless (#300)
D: `placement.source_gap_holds` (empty bench) = locked and `fields.source_plane_is_placeless`: only collimated
beams at one angle, no pivot z. Every other source (scanner, beams at several angles, beams
with vergence, a point source, object points, any future kind) has a place of its own, so the first lens goes
where it is put, the SP stays, and the gap is unlocked (`append_element` too, not only `insert_elements`).
Diverging beams of one vergence are a point source: their point (SP - 1000/|V| mm) is a target for a lens's F
("its F on the point source"; 8 px, Alt bypasses, a target and not a lock). Tests iterate `tests/source_kinds.py`,
which a test checks covers every field kind, beam profile and the scanner. Rob: "Snapping to the point source I
think should be possible." (#300: "I can't put a lens on the rail with only a point source without having it
snap to the rail.") Saved designs are not changed: a lens on the SP with the lock is a legal design.
W: the same fault three times (#265 scanner, #286 angled beams, #300 point source and object points), each fixed
by one more exception to "the default lock counts as 0 mm on an empty bench". The lock means "the beams are
defined at the first lens", which is right only where the plane has no position, so the rule is now stated for
that kind and everything else is placed by default. X: the exceptions in "261205 A scanner is not tied to a
lens it never had a gap to" and "261206 Beams at several angles" (their targets and warnings stand).

### 261208 The tissue phantom and its emitter are two design settings (2p_tissue_phantom #13 #14)
D: `OS.tissue_phantom` and `OS.emitter` (`c.tissue_scattering` dataclasses; format 32); None emitter = a disc of the
object-field radius. `set_tissue_phantom` fills the SP gap with the tissue only under a coverslip on the SP; without one
the SP gap is what is above the tissue (the WP3 core refuses tissue there). No detector acceptance-angle field (H7422 is
bore geometry). WP2 worker, under Rob's standing instruction for routine choices; #41 (one "sample" object) still open.
W: the plan's "always set source_medium" would make every design without a coverslip unusable (`phantom_unavailable_reason`).

### 261208 Phantoms without a coverslip are a supported design
D: Rob 261208: support phantoms without a coverslip. Agent's choices, open to change: no warning for no coverslip or air
above; a tissue medium left in the SP gap by a removed coverslip stays refused, and `set_tissue_phantom` without a
coverslip puts back the medium it replaced (not done automatically when the window is removed).
W: re-setting the phantom is an explicit repair; removing a window does not change media behind the user's back.

### 261207 An immersion objective fills nothing; it warns by orientation (#318)
D: placing a catalogue immersion design changes no medium. `immersion_warnings` names the gap on
its front (in front, or after it if turned round) while it lacks the design's medium.
W: Rob's preference (2026-12-07): filling the gap was confusing, and he turns the objective round to
focus a scanned beam into water on its right. A forgotten water over-states collection by up to 43 %.

### 261207 The Immersion tool's Water satisfies a water objective (#318)
D: Water in the front gap silences the warning (|Δn_d| ≤ 0.003); the warning says "Immersion tool
→ Water". Water is 0.0004 above the patents' model water (n_d; 0.0003 to 0.0004 at 520 nm), so a
focused beam lands about 1 µm further (40x 3.2996 → 3.3006 mm). W: Rob's preference (2026-12-07).

### 261209 A detector can have an acceptance NA (a fibre at the image)
D: `Detector.acceptance_na` (None: any angle). A ray counts as on the detector if it lands on the active area and n sin(theta) <= NA, theta its angle to the axis, n the image medium's index at its wavelength. Used by `compute_detector`, the light delivered (`OUTSIDE_DETECTOR_NA` loss) and the phantom's detector count. Sharp cut (step-index), no Fresnel at the face, axis even on a curved image surface. Project format 34. GUI: "NA =" box in the detector's context bar ("any" at 0).
W: Rob (261209): for modelling fibre collection, with #330's light guide. Distinct from the H7422 PMT's collection half-angle in 2p_tissue_phantom (a recessed cathode behind a bore, modelled there by apertures).

### 261209 The phantom's wavelength is the design's (Rob)
D: `set_tissue_phantom` sets every field to the phantom's wavelength (one wavelength); the warning that the two differ is gone. A refused wavelength (no data for a black box or medium) changes nothing.
W: Rob: choosing the phantom makes it the light, so a warning about the old fields' wavelengths confused him. The fields' wavelengths are not restored when the phantom is taken away.
X: 2p_tissue_phantom WP7 (261208) "520 nm phantom presets (fields stay at 555 nm)".

### 261213 A preset can be scaled to another emission wavelength (2p_tissue_phantom #37)
D: `set_tissue_phantom(preset, wavelength_nm=...)` scales the preset's 520 nm values (`tissue_scattering.scaled_to_wavelength`): mu_s' = mu_s (1 - g) goes as (lambda/520)^-b, b = 1.611, Jacques 2013 (Phys. Med. Biol. 58:R37) Table 2 brain, eq. 1. g, index and absorption held (absorption unscaled; the presets have none). Only 400-1300 nm, the range the paper recommends for its equations (ValueError outside). Result named "<preset>, scaled to N nm". Without a preset `wavelength_nm` still only records the wavelength. Not in the GUI.
W: Rob (261208): use the paper's 520 nm values, add a way to set other wavelengths. b has SD 1.063 over 8 brain values, so it is uncertain; "brain" is the paper's tissue category (the presets are Zinter & Levene's brain-like values, (?)). g in the paper's fig. 8 scatters widely with at most a weak rise; no tissue dispersion was cited, so n is fixed.

### 261213 A detector can have an acceptance half-angle (2p_tissue_phantom #27)
D: `Detector.acceptance_half_angle_deg` (None: any angle), beside `acceptance_na`, tested in `detector.within_acceptance` so `accepted` and every caller get it (`compute_detector`, `c.collection` loss `OUTSIDE_DETECTOR_NA`, `c.phantom_footprint._delivered`; `contains` callers are all paired with it). Normal = +z (the image-plane axis, facing the light); the angle is geometric (no index); a ray moving away never counts; it combines with the NA. No format bump: the issue asked for one, but files.md (#341) says a new key goes in a table of added keys: `ADDED_DETECTOR_KEYS`, so format stays 35 and no files need re-saving. GUI: "Half-angle =" box in the detector bar ("any" at 0). Tools: `set_detector(acceptance_half_angle_deg=)`, in `get_design`.

### 261215 Curved mirrors: a PlacedMirror with a radius, traced unfolded (#373)
D: a curved mirror (sphere, paraboloid, any conic) is a `PlacedMirror` with `radius_mm` (None =
flat) and `conic`. It stays on the straight path: reflected at the real face, then mirrored
through its vertex plane (`c.mirror_optiland`); paraxially a thin element of f = R/2 (OL's
"paraxial" surface type). Normal incidence only until #365. Rob, 261215.
W: as #150, every length rule and analysis carries over; OL's folded paraxial trace is wrong or
refuses (evaluation 1, 2, 8). Stage 0: equal to OL's own folded mirror to the last bit.

### 261215 A flat mirror may scan (#375)
D: `PlacedMirror.scan`; adding, removing or changing one makes the flds again. See optics.md 261215.

### 261216 File sizes after the obstruction (#374)
N: see log/files.md "Files over the ~1000-line limit that grew with the obstruction".

### 261216 The Newtonian's coma corrector is a builder input, for every mirror (#411)
D: input `coma_corrector` (none, or any part of `l.other.coma_correctors()`), offered whatever the
mirror's size or f-ratio, labelled with its design f-ratio; placed at its fixed design spacing in front
of the mirror's focus, image at its paraxial focus; a note, never a refusal, beyond 1 stop. Rob, 261216
("only focal ratio" matters: such correctors are used on a range of mirrors).
W: rejected: a tunable spacing (not modelled yet), one corrector per mirror.

### 261216 An instrument kind loads the catalogue parts it needs itself (#411)
D: the Newtonian reads its correctors from `l.other.coma_correctors()` (Qt-free, cached) rather than
`build(inputs)` receiving a catalogue. Rob, 261216.
W: rejected for now: `build(inputs, context)` with the catalogue and wavelengths (#405), a larger
framework change; revisit when a kind needs user parts or the bench's wavelengths.

### 261216 Gaps joined across a curved mirror, open aperture or obstruction hold one medium (#382)
D: a curved mirror sends light back into the medium in front, as light passes an open aperture or
obstruction, so the gaps either side are one medium (`media.joined_gaps`). After every element edit
(`model._keeps_instruments`) `media.join_gap_media` gives them the medium of the gap in front; a mirror
cannot be made curved between two media. Rob, 261216.
W: rejected: refusing every edit that would part them (moves and deletions then fail for a medium
rule); one stored medium per joined run (changes `OpticalState`).

### 261217 The Newtonian's diagonal is exact and its spider fixed (#444)
D: no inputs for stock or exact size (always exact), vane count (4) or width (1 mm); the offset stays
an input. A kind lists such dropped names (`retired_inputs`), so files holding them still open. Rob, 261217.
W: simpler inputs; another spider is had by Detach and editing the obstruction.

### 261218 Flat mirror at normal incidence (#421)
D: a flat mirror may be at incidence exactly 0 anywhere on the bench (not only in the SCT): round,
centred, no scan, `turn_deg` ignored; written to ZMX as a bare flat MIRROR surface (no breaks) and
read back so. Rob, 261218.
W: the SCT's flat secondary needs one. Rejected: a near-flat curved mirror (huge radius), and an
SCT-only rule (a bench-wide one keeps files, the drawing and the MCP consistent).

### 261218 The SCT's secondary is sized by an illuminated field; back focus 150 mm (#421)
D: `c.sct` has an "Illuminated field" input (mm at the focus, default 18) that sizes the secondary
and so the obstruction; default back focus 150 mm behind the primary; corrector N-BK7, D/50 thick
(floor 4 mm). Rob, 261218.
W: the field drives the obstruction (23 % on the axis alone at 8 in f/10, real SCTs ~33 %); 150 mm
gives the issue's own numbers (focus 220 mm inside the tube, f/3.8, 60 %); N-BK7 is in Zemax's
standard catalogue. Rejected: a fixed 0.5 deg field, the on-axis beam only.

### 261219 The refractor's image, glasses, stored starts and Inputs dialog (#420)
D: the image is at the d line's best focus (where the eye focuses), not the C-d-F best focus; each
type has fixed glasses (achromat N-BK7 / N-F2; ED doublet and triplet S-FPL53 / N-KZFS2); the solve
starts from `objective_starts.json`, every 0.5 in focal ratio, interpolated, any ratio allowed; the
inputs live in the dialog (`inputs_in_dialog`: no room in the context bar); the triplet's rear
elements are widened to pass the beam the middle element spreads, the first lens being the stop at D. Rob, 261219.
W: C-d-F focus would give the achromat a d Strehl of 0.08. Zemax (evaluation, 5 designs): glass
indices, EFL, `AXCL` and the secondary spectrum agree to 1e-6 mm; the standard set 115 match, 5 partial.

### 261219 The SCT: all-spherical mirrors, r^4 r^6 r^8 corrector, merit at d, d best focus (#421)
D: classic all-spherical mirrors, coma left in; the corrector is a front sphere plus r^4, r^6, r^8
terms on a flat back, no r^2 term; its merit is the on-axis rays at d, with C and F at half weight;
the image is at the d line's best focus; the secondary's vertex is 1 mm behind the corrector
(`SECONDARY_GAP_MM`); the dialog's inputs are not greyed out for the flat secondaries. Rob, 261219.
W: the front sphere is the Schmidt plate's weak r^2 term (Optiland's paraxial trace ignores an
asphere's r^2). Zemax (evaluation, 5 designs): EFL, `AXCL`, d best focus (< 0.08 mm), Seidel S_I and S_II agree.

### 261219 Eyepieces for the telescopes: Plössl, Kellner, Erfle, scaled; focusing rule (#419)
D: one eyepiece input shared by every telescope kind (`c.eyepieces.with_eyepiece`): none, or a
generic form scaled from lens-vault's catalogue forms (radii, thicknesses, apertures, eye relief
by f / f_form; apparent field kept; field stop 2 f tan(half field)). Only Plössl, Kellner and Erfle
this round (Rob, 261219; the others get a known-problem issue). The eyepiece is placed with its
front focal point on the telescope's d-line image so the output is afocal on the axis, and the
eye view puts an ideal 17 mm eye at the traced exit pupil (pupil = exit pupil capped at 7 mm).
Warnings, not refusals, for an exit pupil over 7 mm and a field stop wider than the barrel's.
The focusing rule was confirmed by Rob (261219).
W: the d line is where the eye focuses (as #420, #421); a relaxed eye wants collimated light.
The exit pupil is traced (`compute_annotations`), not the stop's distance, because an SCT's
corrector (the stop) is imaged by both mirrors. Rejected: a different eyepiece class per kind.

### 261219 The Hubble: Allen report prescription, original and corrected primary, no double star yet (#422)
D: `c.hubble` is a live telescope kind with one input of its own, the primary: `original` (as flown)
or `corrected` (Rob, 261219). Built without the double star tester (#417), which stays for later:
the star test, PSF and encircled energy show it (Rob, 261219). COSTAR and the instruments' optics
are not part of it, no atmosphere. Confirmed by Rob (261219): the prescription is Allen et al., *The Hubble
Space Telescope Optical Systems Failure Report* (NASA, 1990), Appendix E, Table E-2 (as built:
R1 11041.70 mm, K1 -1.013236, R2 1358.065 mm, K2 -1.496, separation 4906.888 mm), "corrected" being
the same with K1 = Table E-1's -1.0022985 (the report's own observation (2): as-built parts with
the design conic would have been ideal); secondary 281 mm and 33 % obstruction by diameter from
Lallo 2012 (arXiv:1203.0002, Table 1); the image at the wavefront's best focus (as the report's
observation (8)), not the nominal 1500 mm; no spider (no published vane width); a round 792 mm
baffle for the obstruction. Raised for it: mirror size limit 1000 to 3000 mm, aimable stop radius
1000 to 2000 mm. The default is original.
W: the flaw is the point of showing it. The report calls its as-built figures preliminary: traced,
they give 248 nm RMS (report 253 nm, later estimates up to 277 nm) and 13 % of the light within
0.1 arcsec (report's curve about 10-15 %; 70 % within 0.7 arcsec at "an average focal position",
ours within about 0.5 arcsec at best focus). Rejected: the double star targets of the earlier
preview, a Zernike model of the flaw.

### 261219 A telescope sets its fields: the axis and the edge of the field seen (#459)
D: placing or rebuilding a telescope makes the fields on axis + edge at the wavelengths they had
(`c.telescope_fields`), replacing the user's on every rebuild (Rob, 261219). Edge = half the
visible field (eyepiece's field stop or the barrel's, capped by the barrel), capped by the fully
lit field so the edge beam is unvignetted (Rob, 261219).
W: a telescope opened with the axis alone, which shows nothing of the field. Rejected: updating
only while the fields were untouched (needs tracking); the vignetted edge; a 0.7-field angle.

### 261219 A telescope's eyepiece and eye have their own focal points; nearly afocal assemblies none (#459)
D: in `c.key_planes`, a live telescope's eyepiece and eye are optics of their own, its lenses
(objective) another, and a telescope with mirrors gives its lenses (correctors) none; an assembly
whose focal length is 1000x its strongest lens's has none (Rob, 261219).
W: the refractor and eyepiece are afocal at the d line only; at other wavelengths the whole had F
2 km in front and F' 2.5 m behind, and the SCT's Schmidt plate alone F 105 m away.

### 261220 Curved mirrors are round only (#442)
D: a curved mirror (sphere, parabola or conic on the axis) with a rectangular outline stays
refused, and is not to be built (Rob, 261220). ZMX import of one with `SQAP` makes it round, with
a note.
W: no need for one. It would need its own outline control, a rim not at one sag (rim points, side
profile, clearance at the corner), a non-revolved 3D and STEP solid and a rule for the stop.

### 261218 Catalogue scanners are scanning mirrors with a part tag (#451)
D: (Rob, 261218) a placed scanner is a scanning `PlacedMirror` whose `MirrorScan.part` names the
catalogue part; a pair is two in a locked assembly; no new element type. Faces are the outlines measured
from the vendors' STEP files (polygon; ellipse for CRS), pivot depth per mirror; a new one scans 5 deg,
3 angles, capped at the part's maximum. Catalogue parts only (other sizes: the Mirror tool). Housings
are never drawn or exported. W: tracing, scan fields, ZMX and analyses are reused unchanged.

### 261220 One fast axis, one wavelength, beams fitted to a new scanner (#451)
D: (Rob, 261220) fast and slow belong to the design, not a mirror (`OS.fast_scanner_id`, else
`scanners.automatic_fast_number`), replacing #451's per-mirror roles. With scanners the fields have one
wavelength, and scanning starts with the cheapest pattern. Placing a catalogue scanner in front of any
power sets every beam to the width it passes at its scan range (`passing_beam_mm`, traced; Rob 261221).

### 261220 Scanners take beams only (#487)
D: (Rob, 261220) a scanning mirror needs beams: object points, a light guide and a tissue phantom are
refused while one is on the bench (`scanners.check_design_may_scan`), and placing a scanner switches
the light to beams (`scanner_parts.switch_light_to_beams`: at once on an empty bench, after asking
otherwise). This reverses #375's "object points in front of a scanner stay allowed".

### 261221 A scan relay built by hand: Flip orientation, warnings (#495, #485)
D: (Rob, 261221) an OAP's "Collimates" box is a "Flip orientation" button (which leg holds the true
focus). Warned, not marked (no fold or scan markers): a scanner scanning nearer the plane the next two
OAPs fold in than across it (`c.scan_fold_plane`), and a catalogue scanner behind power rated on the
beam scaled by the paraxial marginal ray (#485, slow path). Focus guides: gui log.

### 261222 The scanner instruments are removed (#453)
D: (Rob, 261218) the kinds `scanner_relay` (#366), `oap_scanner_relay` (#367) and `galvo_pair`
(#428) are gone, with what only they used: `instrument_clipping`, `InstrumentKind.element_roles`,
`InputSpec.when_absent`, and the scan checks of `add_instrument` / `set_inputs`. Bench scanners
(#375, #451) and relays built by hand from catalogue parts replace them: the examples
`parabolic_scan_engine` (plain mirrors; OAPs are catalogue parts since #481, so RFL 101.6 mm, not
the paper's 100) and `..._catalogue` (galvos), and the hand-built lens relays. A file or part
that holds one opens with its elements and assembly, detached, with a note (`RETIRED_KINDS`).
W: keeping them: three builders to maintain beside the hand-built way, and a relay built by hand
shows what the real parts do (a galvo's pivot, a clip) which an instrument's mirrors did not.

### 261222 A scanner in front of every lens takes the SP's place in `c.focal_links` (#501)
D: a SCANNER link instead of the SOURCE one, for the label, "Put scanner on F" and autofocus's refusal (261206 #279). A mirror is where the axis meets its face; a close-coupled pair is compared and moved by its midpoint, and either mirror on F also counts.
W: the beams pivot at the scanner, so that is what belongs on F, not the SP. A lens can be snapped to either mirror or the midpoint, so all three count. Left: vendors' own scan mirror positions (#529).

### 261222 With no stop chosen, a datasheet objective's back aperture stands in for it (#361)
D: `stop.stop_stand_in`: the objective wherever it is on the bench, else the first lens; for the stop-filling analyses only (overlays, relative illumination, pictures), in their scratch copies (`fill_stop_at`). The user still cannot choose it (`set_stop`), and OS has no new field.
W: filling the tube lens sent marginal rays beyond the objective's NA (NaN), and an objective alone had no stop at all.

### 261222 A coating for lenses the catalogue does not know (#316)
D: one per lens (Rob), on every face against air: unknown (default, taken as bare), uncoated, a Thorlabs or Edmund window coating, a quarter-wave MgF2 layer at a design wavelength, or a fixed reflectance. A coating the catalogue states wins. MgF2's index is Dodge's ordinary ray (1.379 at 550 nm; films are commonly given as 1.38), at normal incidence.
W: imported lenses and patent objectives were always bare: the US 6,501,603 objective in water passes 0.452 at 520 nm bare, 0.788 with MgF2. Per-surface coatings, real angles (s and p) and losses per ray are not in.

### 261223 Rectangular apertures and windows (#23)
D: `PlacedAperture.rectangle_mm` (width, height) in place of `diameter_mm`: an aperture is round or rectangular, never both. A rectangular one cannot be the stop, set either way or read from a file. A rectangular window uses `PlacedLens.rectangle_mm` and is not turned: swap its width and height. Rob agreed.
W: a diameter kept beside the rectangle would let a missed reader clip by a circle in silence. Aiming at the stop takes it to be round. A turn would only say the swap a second way, and the controls would not show the size on the bench. Not done, not wanted (Rob): rectangular paraxial lenses, image surface or cage cube openings, off-centre rectangles.

### 261225 Manufacturing tolerances by vendor and kind of lens (#259)
D: `VENDOR_TOLERANCES[vendor][kind]`. Thorlabs: f ±1 %, singlet CT ±0.1 mm, < 3′; doublet CT
±0.2 mm (AC127-050-A drawing, no longer "assumed"); Ø2-3 mm LA1 CT ±0.03 mm, ≤ 5′. Edmund:
singlets f ±1 %, CT ±0.1 mm, < 1′ (#2366); achromats f ±2 %, CT ±0.2 mm, < 1′ (#9763), where the 1′
is beam deviation (its drawings say so), so the wedge is 1′ / (n - 1). Others
keep the typical figures, marked assumed.
W: Edmund lenses got Thorlabs' figures marked assumed. Kinds go by glass count, since a
`PlacedLens` holds no category; aspheres and best-form lenses take their vendor's singlet
figures, and the thickness basis names the families it is stated for. Thorlabs' 3′ stays the wedge: no
definition of its was found. Two mounts only, Thorlabs parts (SM lens tube, the
default) and custom machined holders (the defaults of 0.1.7): the operator's decision, 2026-12-25. Two
cage presets were dropped: a cage differs only in the gap, now a hint at its box.

### 261226 A beam splitter cube is a square window with a diagonal (#592)
D: `PlacedLens.cube` on a square window, one block of glass; users give the side the light leaves by, and "turned" or not for each pass.
W: the mirror image of a cube in its diagonal is the cube, so the same glass is right both ways, checked in space to 1e-12 mm; losses,
dispersion, locks and drawing come for nothing.
X: an element class of its own (every list of "what is glass" would need it); a fold mirror between two half blocks (three elements to
keep together, and no glass when straight).

### 261226 Lenses of a cube's two arms in one another's way are warned about, not refused (#592 review)
D: `c.arm_clashes`: a sentence for each two pieces of glass on different legs whose hulls meet; only with a cube on the bench.
W: the gap rules work along the light, and a cube puts two stretches of it side by side; 2" lenses close to a 1" cube are an easy mistake.
X: refusing the edit (the user may be half way through a move); the same for fold mirrors (no request, and other benches stay as they are).

### 261226 A named detector's housing belongs to the detector, not to the bench (#593)
D: the openings are looked up from `Detector.part_number` and tested by going back along each ray from the image; no elements are added.
W: the user cannot move or lose them, they go with the IP, and a design without a named detector is traced exactly as before.
N: the PMT5101/M's photocathode depth (8.64 mm) is derived from the maker's drawing: 64.7° in full from each edge of the photocathode past the window's front edge
(8.8 mm wide, 5.64 mm deep). The drawing's 8.9 mm is the housing's foot (8.89 mm in the STEP file); the flat face at 7.14 mm there is the window's back. No refraction at the window, as in the
maker's angle: 1.5 mm of glass would move the focus back by 0.5 to 0.6 mm and pass the photocathode's edge up to about NA 0.63.
Edge clipped from NA 0.535, centre from NA 0.82; evenly lit photocathode loses 0.2 / 3.3 / 24 % at NA 0.59 / 0.7 / 0.9. PDA45: corner from NA 0.69, centre from NA 0.86.
X: aperture elements in front of the IP; saving the openings in the project (a corrected number would not reach old files).

### 261226 A medium set on an empty bench ends at the first lens or window
D: with no lens or window on the bench, the medium is the source's: it stays in front of the first
one put there and behind that is air (an iris of any size stands in it: whether it was sized before or after must not matter); the agent tools say so. Elsewhere an added element still takes its gap's medium on both sides.
W: a dipping objective placed by z had water on its back too (magnification -23.5 for -11.1), with no warning. Rejected:
keeping it on both sides with only a warning. `immersion_warnings` names saved designs that have it.

### 261226 A lens swapped for a better one: every lens by a quick trace, only the leaders searched (#593)
D: after the first-order sifting, real rays through each lens at its first-order gaps (numpy, all lenses at once); the best 60 are searched.
W: a search from one start costs about a second a lens, so 878 lenses took 27 minutes. In the four known designs the lenses that had come first of all were among the first 26 of the quick trace.
D: the order of a lens's starting gaps is by its light, with a start a hair over a rim not put last. W: AC254-060-A (8.3 µm, third of a relay) came out at 28 µm.
D: refused where fields fill the stop and the lens is the stop or in front of it. W: a smaller lens got a narrower beam and won by it.
D: with several free gaps the magnification is held within 0.02 %, the tolerance asked for (1 %) only where that cannot be had. W: else the list compares magnifications.
X: tolerances in the ranking ("as built"): minutes for each lens; the result says that its figures are on paper.

### 261226 With "Lock focus" on, the image plane gives way to a move
D: `c.image_gives_way`: the edit is made with the IP out of the way, the IP then goes back or along, and the window refocuses.
W: the IP follows the last lens, so as an obstacle it let a lens go only its gap to the IP - 1 mm with each mouse event (0.9 mm for a Nikon 16x).
X: refocusing between small steps (one trace per mm); no obstacle for what does not focus (an iris would jump past a focus it cannot move).

### 261229 A path with a phantom and an objective is measured as a whole bench
D: not rebuilt from catalogue lenses; the search's photons are traced through it. The search takes air behind the objective.
W: Rob: a valid design with a phantom and an objective should add, however it was built. Rebuilding counted the objective and windows as lenses (8 of 5)
and refused. Water left behind an objective gave the search angles 1.33 times too small. X: lifting the limit of five lenses only.

### 261229 The user's own designs are judged as they made them (#609)
D: (the operator) added from the bench, a project file or a named design, during a search or on its results; only the focus is set, the lenses and gaps stay.
A design that misses what was asked is listed with a note of what differs; refused only if it cannot be judged. W: the question is how good the design
one has is, not what its lenses could do (the gap optimiser does that). X: typed part numbers; every gap set anew.

### 261227 Examples in four submenus, each opening with its own plots
D: `EXAMPLE_MENUS` (basic, custom optics, scanning) with an `ExampleView` each. The 4f scan system and the phantom relay are in no menu but still open by name from scripts (the published guide does so). Cooke triplet doubled. The Cousa example scans with a GVS002 pair (#599).
W: the operator: too many in one list; what was shown before stayed open; the 4f system tilted beams with no scan mirrors.

### 261227 Published instruments, with their scanners, are in the Instruments menu again
D: (the operator) an instrument from a paper may hold scanners: the parabolic scan engine is the first. This settles anew what #453 decided for the kinds it removed, which stay removed (their files open detached).
D: a kind with a `Publication` is placed whole, with the paper's light, after a window that says what it is and links the paper. One input, the scan angle; Detach for anything else.
W: #453's reasons were three builders beside the hand-built way, and mirrors unlike the real parts. Here the example and the instrument share one builder, and its results show no clip check of their own: the bench's do.
D: Help's scanning examples keep the version from catalogue parts, renamed to say so. X: both there: the same thing twice.
261229 D: results as one file + benches as an extra, not benches alone: they lose ranking, builds, settings (#620, Rob agreed).
261230 D: Detach also splits the instrument's assembly: single elements, gaps unlocked (Rob). W: it left a plain assembly, whose gaps stayed locked though the messages said Detach frees them.
261230 D: a relay of OAPs may be one's own design in the search from one scan mirror onto the next, no other search; the search itself finds lenses only (#631, Rob). Judged, builds too, along the scan of its own bench alone, and a note says so. W: the parabolic scan engine is to be compared with the lens relays found; across the scan its relay is 6 to 9 waves off, where no single scan mirror sends light. X: the full grid of fields as for lenses (Strehl ratio 0 with no error at all).

### 261231 A wide source's builds are judged by the share of the spread (#630)
D: collimators for wide sources are built as the others, each build judged by `parallel_share` (widest RMS spot
at the middle and four edge points, every colour, source distance set in each), and ordered by the median.
W: their Strehl ratios are about 0. Builds tell them apart where paper does not (0.015 mm source: 95 % on paper,
48 % built). Costs about 5 minutes: only the designs listed on paper are built.
