# tolerancing log

Decisions behind `tolerancing.md` (format: README "Maintaining these docs").

### 261204 Tolerancing scores builds with RaCr's own wavefront (#252)
D: the criterion is the worst Strehl ratio over 13 field points (+-x, +-y, diagonals, from the
largest field) from `c.wavefront` (equal-area pupil grid); the IP is refocused around each build's
own focus; a shimmed gap stays above a physical minimum; the x/y twins of the holder spec are
computed once.
W: the issue (and its prototype's pitfalls): the report must agree with the window; a fixed
refocus window and rim-heavy hexapolar sampling gave wrong yields; inverse sensitivity is slow.

### 261204 Compensators, draws and the verdict of tolerancing (#252)
D: the IP is put at the minimax of the Marechal estimate over the fields; a shimmed gap minimises
the mean wavefront variance (+-2 mm, >= 0.1 mm from touching; auto-pick needs a gain of 0.01).
Focus travel is measured from where the build puts the IP. Monte Carlo errors are uniform within
+-tolerance. Without a Monte Carlo, build = design - RSS of the losses at tolerance (x, y each).
W: Rob delegated the choice (261204). Minimax protects the worst field; a mean is smooth to search.

### 261204 Tolerancing defaults and thresholds (#252)
D: 500 builds, seed 1, Strehl drop 0.02, decentre 50 um, tilt 3', gap 50 um; holder search to 16x
the tolerance; verdict excellent / good / fair at p10 >= 0.9 / 0.8 / 0.6, "take care" below 2x;
non-Thorlabs lenses get the same figures marked "assumed"; Strehl at 33 pupil samples, 129 if steep.
W: Rob delegated the choice (261204). Typical catalogue and holder figures; 0.8 = Marechal.

### 261204 The source's placing is toleranced, as "element -1" (#254)
D: the scanner / input beam / object gets decentre, tilt (about where its light crosses the source
plane) and distance to the first lens: defaults 0.1 mm, 5' (1.5 mrad, two irises 200 mm apart),
0.5 mm; one included kind "source"; n/a for stop-filled beams, an object's tilt, a source on the lens.
W: Rob asked for it (#254); the other left-out errors were dropped. Moving the light, not the lenses
and IP, keeps every effect measured against the detector. Defaults chosen by me (delegated).

### 261206 Tolerancing judges and refocuses at the evaluation plane (#253)
D: where the EP is separate, each build is cut off there (`evaluated_state`, misalignments kept) and scored there; the refocus moves the EP (kept between its neighbours), not the IP; in `perturbed` the EP moves with the lens behind it (next entry). `field_grid` and `_set_gap` use the cut-off design too. Without a separate EP nothing changes (checked bit for bit). Lenses behind the EP have 0 sensitivity (the result's notes say so). Rob asked for this (#253).
W: the analysis perturbed `evaluation_z` but never judged there, so an intermediate-image design was scored at the wrong plane.

### 261206 The tolerancing EP goes with the lens behind it (#253)
D: `perturbed` carries a separate EP with the element behind it (`_evaluation_plane_shift`): the thickness and gap errors in front of it, and the gap it is in, move it; the EP keeps its distance from the next lens, so a gap error between two lenses gives focus travel. With no element behind it (EP beyond the last lens) it keeps its distance from the back of the element in front, as the IP does from the last lens. On a face it keeps to that lens (front face of the lens behind: goes with it; back face of the lens in front: stays on that face), so no gap error of either sign puts it inside a lens; touching lenses: with the one behind. Without a separate EP nothing changes (byte for byte, as before).
W: Rob decided (2026-12-06): "Moving with the lens behind makes sense". The tolerance-eval-plane worker had it so; round 15's review (6c50b2f) changed it to the lens in front, because a spacer error behind the EP showed as focus travel.
N: review 16: a plane closer to the lens in front than a negative gap error stops on that lens's back face (inside it, the lens would be cut off as behind the plane).

### 261206 The tolerancing refocus iterates until it converges (#281)
D: `evaluate_build` repeats the parabola step while it is above `REFOCUS_TOLERANCE_MM` (1 um), up to `REFOCUS_MOST_STEPS` (12), not three. A build near focus makes one move and stops, as before. If it is still moving after the cap, or an EP cannot go where the step asks (it is kept between its neighbours), `BuildResult.refocus_converged` is False; `to_dict` then has `"refocus_converged": false` (the key is absent when it converged), `MonteCarloResult.unconverged_builds` counts them, and the result's notes say how many builds. Rob: do it (#281).
W: a step is the vertex of a parabola, exact for a small move only: from 26 waves RMS (AC254-100-A, 8 mm beam at 2 deg, 40 mm short) three steps ended 0.34 mm off and worst Strehl 0.475 (151 waves, 80 mm short: 158 mm off). Now 10, 40 and 80 mm short all end within 5 um of the focus. JSON of the default bench and scan lens D (40 builds), with `evaluate_errors`, is identical to dev byte for byte; Monte Carlo of D, 40 builds: 78.8 s before, 76.5 s after (no change: near-focus builds stop after one move).
N: holder-spec builds are not counted in the note.

### 261220 A cylindrical lens's turn tolerance is 0.5 deg by default (#402)
D: `c.tolerance_set.DEFAULT_TURN_DEG` = 0.5 deg (30'): how far a cylindrical or rectangular lens may be turned about the axis from its place, for every vendor (none states it); a lens's own figure replaces it; a round lens has none.
W: the axis is set by eye or against the flat of its holder, to about half a degree. Proposed by me, agreed by Rob (2026-12-20).

### 261222 A tolerance report page carries its numbers and design (#296)
D: `r.tolerance_data` puts them in the page as JSON, so a report reopened from the menu, or after a restart, can be read by `get_open_tolerance_report`. An older page opens but holds no numbers, and the reply says so.
W: one file, so the numbers cannot be parted from the page; ~63 kB more on 180 kB at 200 builds.

### 261222 A cut pupil's accurate points in the design and every build (#530)
D: `evaluate_build` integrates the RMS and the refocus of a field that a rim cuts over `c.cut_pupil_quadrature`'s points (#298), for the nominal design and every build alike. The Strehl ratio and the shim's gap search stay on the grid. Rob decided (2026-12-22), accepting about 13 ms per cut field per build.
W: on the grid the RMS fell by 1 % as soon as a rim cut a sliver, so an error that starts a cut looked like an improvement. The edge of the light moves with the build's errors, so it is found anew in each build; once only, as the refocus moves just the plane (12 ms a cut field; 19 ms if found at each step). Rejected: only the nominal design (then every build that cuts seems 1 % better than it).

### 261226 A tilted source turns as one body; an object's tilt stays left out, and is said to be (#257)
D: `moved_light` turns a beam's direction, start and common point about the axis at the SP (`rotation_xy`, x then y, as a lens), then decentres it. An object's tilt is still not applied; the results' notes say so.
W: adding the tilt to the field's x and y angles was out by about tilt x tan(x) x tan(y) (2.4 um on scan lens D at 0.08 deg), and Zemax's coordinate break turns one body. A tilted object needs a z for each point: every OP is on `OS.source_z`, which the launch, the aiming, the wavefront's reference and the pupil all read. Rejected: moving `source_z` for each point, traced alone (it also changes the size of its cone).

### 261226 The builds of the Monte Carlo alone (#593)
D: `run_tolerance_analysis(builds_only=True)`: the same builds (a test compares them) without sensitivity, holder spec
and the builds with refocus alone. W: a search ranks some 15 designs by their builds and has no use for the rest. N: many analyses in one process need `gc.collect()` between trials
(`c.searched_design.as_built`): Optiland's optics are freed by the cyclic collector only, and came to 3 GB.

### 261229 Mirrors and scanners are toleranced as lenses are (#613)
D: every mirror (fold, scanning, curved, OAP) gets decentre in x, y and z, tilt, turn about the axis and gap,
from the set's mounting values (turn = tilt), marked "assumed"; +-1 % focal length if curved. It moves as one
body about where the axis meets it; axis and other parts stay put. Not tied to #523 (displaced parts on the bench).
W: they were silently perfect: the parabolic scan engine looked very tolerant, while 10' of either parabola
costs 0.2 to 0.4 of the Strehl ratio. Rob asked for the same for folds and scanners.

### 261229 The tolerance report shows what was checked (#614)
D: its first picture has arrows for each error tried and a cross on an optic taken as perfect; a table has a
row for every part; a warning on top names the unchecked ones.
W: Rob found #613 only from experience; a report must show a beginner what it did not try.

### 261230 A second review: what was modelled wrongly (#611)
D: an asphere's focal length error scales its whole shape (`_changed_lens`), a part with air inside is scaled with its spaces, and one of more than four glasses with air inside is an objective aligned by its maker (`is_known_only_as_a_whole`). An ideal lens gets no tilt. In a design that magnifies, each build has the object focused with the image plane held, then the image plane, in `evaluate_build` and in `quick_builds` alike. A relay's scanner carries its own +-1 mm on the bench, not the beam in front of it.
W: radius alone gave an asphere 0.05 for 1 % (0.98 now); a microscope refocused by its camera alone had 9 builds in 10 under 0.05, with travel up to 0.75 m, where moving the sample 0.2 mm mends it. With object and image plane both free, each made up for the other over 90 mm: so the plane is held while the object is set.
N: not done: light lost in a build, an assembly as one body, aligned mirrors, light and beam expanders in the bench's own analysis. An object off centre still counts as blur.

### 261230 Assemblies as one body, and light lost in builds (#611)
D: a choice in the dialog, off by default so that the report agrees with the searches, which misplace each lens by itself. On: the assembly takes the mounting limits as one body, its lenses at most those of a machined holder among themselves.
W: a bought scan lens is made to its maker's limits and mounted once; each lens 0.15 mm off by itself is too harsh.
D: the light through the worst builds is told (card, headline, verdict) where they lose 1 % or more. N: clipping raises the Strehl ratio, so it alone hides that loss.

### 261230 What the header of the tolerance report says (Rob)
D: "The perfectly built design has a Strehl ratio of 0.999. Assumes ... It will need refocusing after assembly. The design includes a compensator (arrowed in the bench below) at the gap between A and B." No word of a detector (a scan lens has none) and none of the 0.8 limit there. The drawing calls the gap a compensator, not a shim.

### 261231 What an alignment error is, and what to make adjustable (#642, Rob)
D: a tolerance is an alignment error: what is left in a part once mounted and, if it can be, adjusted. The header says so. A card says which few adjustments win back most and what builds then reach.
D: the loss is told as tilt of the focal plane (what a tilted plane wins back) and blur. The headline stays on one flat plane.
W: a relay of two parabolas with a 7.75 mm beam read as hopeless (0.19 in 9 builds of 10), where setting the angles of the two parabolas gives about 0.9.
N: the plan assumes aberrations measured perfectly. A finer alignment may be possible, depending on skill and equipment.
D: mirrors' angles have numbers of their own, not the lens mount's: 10' after coarse alignment only, 3' after fine alignment (Rob; assumed, no source). Both are editable and every report where they matter shows both, on the same builds.
W: for parabolas the alignment decides the result, so one assumed number misleads. A mirror is on a tip/tilt mount, a lens is not.
D: the relay search shows both for a relay of parabolas added as the user's own (Rob), ranked by the coarse one. Its builds are still judged along the scan only (#631), which flatters them a little beside a full report.
N: `tilt_deg`, and the searches' tilt of a lens, no longer reach the mirrors of an older file: they get 10' and 3'.
