# collection log

Decisions behind `collection.md` (format: README "Maintaining these docs").

### 261207 Light delivered: of the light the objective collects, the share on the detector (#301)
D: `c.collection` gives, averaged over an evenly sampled object disc (radius of the farthest field point), of the light from isotropic points that the objective (up to the back aperture, else the first element) lets through, the share reaching the detector (else the IP), times the glass and coating losses behind the objective where known. Shown in the report (tile + card), the comparison row, the status bar, `Bench.light_delivered`, `get_light_delivered`; the old "Transmission" is renamed "Glass and coatings" (central ray). Rob, 2026-12-07: "I am only interested in counting rays that were within the collection angle of the objective ... The question is whether the optics downstream of the objective are able to funnel the collected light onto the detector."
W: the old number was one beamlet's coating loss, and the drawn fields may sample the object unevenly; the share of all 4 pi light was the first idea and is kept only in the API (`collected_of_all`), as a bigger NA is known to give more light. The back aperture marks the objective because a first element alone (an ideal lens before its iris) would count the objective's own aperture as a downstream loss.

### 261207 Stage A owns the flat layers above the tissue (2p_tissue_phantom #32)
D: `c.tissue_scattering.escaping_photons` takes `layers_above` and walks each photon through them (`through_layers`: s/p-mean Fresnel at each face, incoherent, TIR where there is no ray); light sent back re-enters the tissue displaced by its runs in the layers and scatters on. `c.scattered_collection` passes the bench's layers up to the objective's front. Coordinator, 2026-12-07, under Rob's standing instruction for routine choices.
W: one face missed the coverslip's back face: Z1 fresnel depth 0 failed (escape +7 sigma, radius D 0.035), and passes with the stack. A stack transmission weight alone overshoots (the reflected light mostly re-escapes, farther out). Stage B stays geometric, so nothing counts twice. Limitations: a far window reflects as if infinitely wide; windows are bare glass (their AR coatings are not used; see #316).

### 261208 No coverslip: the tissue's own face onto the immersion or air
D: Rob 261208: support phantoms without a coverslip. Agent's choices, open to change: traced as the coverslip stack with
no glass (`layers_above` = ((n of the SP gap, WD),)); refused only when the SP gap still holds the medium the phantom put
there (`OS.source_gap_tissue`; not its index or kind: an index-matched immersion runs, a leftover tissue medium of another index is refused); export
metadata names the layers.
W: tests: same arrivals as a 1 nm coverslip of the medium above, fates sum to 1 with escape = hemisphere Fresnel transmission
(air, water), TIR at asin(1/n).

### 261209 The footprint diagram and Detector tab show the phantom's photons
D: with a phantom, both show its Monte Carlo photons on the surface (`c.phantom_footprint`) as a density image, default
sampling (shares the kept Stage A and OBA rays); the object points' rays are left out, not overlaid (they are its emitters,
not its light). Shares are of emitted photons, geometric, as `c.scattered_collection` (equal to its `PlaceArrival`s).
W: Rob: changing the scattering changed nothing in the footprint diagram; both drew only object-point rays. N: at a
Fourier plane (the relay's back aperture) the shape barely changes with scattering, only the share does; at a field plane
(image) the halo grows.

### 261209 The phantom's scattered light drawn as a 90 % envelope (demo)
D: `c.scattered_paths`: radius holding 90 % of the photons going, up to the OBA of those collected only, behind it of those still going; symmetric about the axis (radius, not y); geometric. At a mirror the radius is that on the plane through its middle, not on its tilted face, where the photons' z spreads by the beam's width. Agent's choice, open to change.
W: Rob: the side view showed only the ballistic light. All escaped photons in front of the objective would fill the view (most leave at angles it does not take); y percentiles would put the band inside the ballistic marginal rays at a filled pupil.

### 261212 Focus measured about the ideal image of each photon's emission point (#339, #336)
D: `c.scattered_collection._focus`: at each plane behind the image plane, position = A * emission point + b is fitted by least
squares to the ballistic photons (all replicates pooled; A one number for x and y, b for each), and each kind's blur is the
residual from that map (RMS and EE50 radius). Stage A records each escaped photon's origin (`EscapedPhotons.origin_x_mm`,
`origin_y_mm`; NaN if a set has none; files from `c.ray_export` do not carry them). With fewer than `MIN_FOCUS_RAYS` ballistic
photons the kind's own photons are fitted, with a note. Best focus of the ballistic kind = RMS minimum (exact parabola vertex);
of the scattered kind = EE50 minimum where the RMS is over 1.5 x the EE50 (wings). Agent's choices, open to change.
W: the old RMS about the centroid included the emitter's own size: for a real-lens design a 2 mm disc moved the ballistic
best focus from -7.3 to -3.6 mm. The tilt of off-axis chief rays shifted it. Sequential through-focus (field at the tissue top, NA 0.1) differs too:
the ballistic light comes from the emitter's depth (longitudinal magnification) and fills the objective's whole aperture.

### 261226 A light guide's share is of all the light it sends (#540)
D: with a light guide and no back aperture marked, `is_of_all_light`: the light delivered is over all the light emitted, the light that misses
the first lens is a loss under that lens's name, and no element's glass and coating losses are left out (`uncounted_elements`). Agent's choice, open to change.
W: a guide has no objective. Over the light through the first lens, one that misses much of the light looks good, and an optimiser choosing
condensers (#593) would take it. ACL2520U 8.5 mm from a 3 mm guide of NA 0.59: 82.0 % either way; 25 mm away 5.4 % (15.2 % over the light
through it); LA1951 at 22 mm 16.8 % (38.9 %). Every front end says what the share is of (`light_counted`, `counted_text`, MCP `share_of`; the comparison has
a row of its own). Mark the first lens as the back aperture for the old meaning. An objective's share is as it was.
N: the phantom's places keep both: photons counted (`fraction_of_*`) and the light less losses (`with_losses`); the footer and the tile show the latter where known. `c.scattered_collection` grew past its size limit again; the sums are in `c.scattered_flux`.

### 261226 The light collection search: bound first, real-angle score, ties by room for error (#593, evaluation#318 Job 26)
D: recipe A searches two lens slots completely with an upper bound per pair and the likeliest first (`c.collection_search`), ranks by the share of the guide's light on the detector (in a mount: next entry) x glass and coating losses at each ray's own angle, gives designs within 1 point of the best of them one rank, ordered by room for error (overlapping coating ranges made 61 % and 65 % "equal", though the unknown is common to both), and says of a complete two-lens search that every pair was considered and what the untried ones can deliver at most "by our upper bound", never "proven". Three lenses are sifted by look-up tables. It traces on threads, not processes. Defaults: 2 mm clearance for the unknown mounts, lenses that fit the cubes' cage, two lenses.
W: Job 24/26 A measured it: the bound drops 99.7 % of 1.4 million pairs untried ; the head-on score mis-orders the leaders by up to 0.9 points (three lenses: rank correlation 0.1 to 0.2), so the search itself uses real-angle losses, and the bound takes the lens's own real losses with the other lens at its best, which keeps it a bound for that score with no condition on coatings. Job 27 (review) found why the first bounds needed margins of 1 and 3 points: they were compared with a score that gaps had been fitted to (256 rays, 1 to 5 points too high), the distances tried missed up to 0.6 points, and 8192 rays put the last lens's bound up to 3.8 points too low. 144,000 pairs of nine scenes, 6,000 of them with high bounds and hard-tuned gaps, then stayed below their bound. Now every distance is covered, more rays are used, and designs are ranked by 4096 other rays; what is left (first-order argument, 0.5 points of sampling error, searched gaps) is no proof, hence the words. Worker processes broke scripts with no main guard and stayed behind after a cancel. A dichroic passed straight, a glass cube and a guide in a medium are refused, not approximated.

### 261226 The light collection search ranks by the light inside the stated clear apertures (#593, evaluation#318 Job 30)
D: the score, gap search, bounds, ties, room for error and first try count only light that passes every lens face inside its maker's stated clear aperture ("in a mount"). The share "through the whole glass" is listed second. The bench is unchanged (#145). No aperture stated: 90 % of the diameter, noted on the design. No option to rank by the whole glass.
W: a mount may block the light outside, and designs ranked through the whole glass lost up to 20 points there. The bounds' argument carries over: a clear aperture is a round rim at the same face, only narrower, so the distances at which a ray clears it are still one stretch (to first order); size x NA backwards and the face losses do not depend on it. Checked on 27,000 pairs of nine scenes, 3,600 of them with high bounds and hard-tuned gaps: none above its bound, nor without the 0.5 points. Best of the eight scenes in a mount 95.8, 91.0, 80.5, 54.2, 94.8, 90.8, 95.7, 93.3 % (through the whole glass, when ranked by that: 96.5, 93.0, 80.6, 65.1, 96.1, 93.0, 95.9, 92.7).
N: a kept part's faces share one value: Thorlabs' pages give some aspheres one for each face, the catalogue keeps the wider.

### 261227 Three and four lenses are tried in every order among the cubes, grown from fewer (#593)
D: `any_placing` (on in `recipe_a` for 3 and 4 lenses) tries the lenses at every place among the cubes; `c.collection_growth` builds designs up from the best with fewer lenses. Up to 4 lenses. Three keep the table sift of the old order, which the growth starts from. Two are searched as before, bit for bit.
W: three lenses stood 2 + 1, and behind a DFM1/M cube no catalogue lens alone can bring more than 65 % of the default guide's light onto a PDA45 (its bound; 93 % with another lens beside it), so more lenses in front could not help. 1 + 2 gives 70 % against 63 %, 2 + 2 76 %. Five lenses (2 + 3): 77 %, three times as long, no clear gain. The same search with twice the width (`WIDTH` 14) ended between 0.6 points lower and 0.2 higher: that is about how repeatable it is.
N: tried and changed: leaving a placing after its first growth, unsettled, dropped good ones (29 % grew to 59 %); growing only from the lens's own distance to the guide missed a basin (PMT5101/M 93.4 against 95.2 %). Growing three lenses with a cube between each two only from pairs missed the lens between the cubes: PMT5101/M behind two DFM1/M got 86 %, and 91 % once that order also begins from the table sift, which costs a few minutes more.

### 261227 Two lenses and no cube: far-behind pairs are passed over after a look (#593)
D: after the 20,000 likeliest, a pair whose starts give less than `LEAST_LOOK` = 0.2 of the tenth best (64 rays) is not searched. Only with no cube between the lenses. `complete` stays true, and every text says that this is no bound.
W: searched in full, 20 scenes (guides of 1 to 5 mm and NA 0.1 to 0.9, detectors of 1 to 20 mm, 20 and 40 mm of clearance, short, narrow, wide and long-focus lenses, an own housing): the pairs of the ten best gave 0.46 of their final share or more in the look, those of the thirty best that go to the last tuning 0.12 or more (a 1 mm detector), else 0.30. The first choice, a third, had been set on 0.7, and left a margin of 1.4. 0.2 costs about a minute more.
N: the number of threads once changed which pairs were dropped and the random starts. Tried and dropped: a least gain for each move of the gap search (a small guide's gaps climb a plateau for 300 traces a pair): it lost up to 3 points on single pairs for 15 % of the time.

### 261227 Two lenses behind a small guide: the search ends once nothing better is possible (#593)
D: a pair is tried only if its bound is more than `HARDLY_BETTER` (0.2 points) above the tenth best; the batch of the very highest bounds goes first; a pair that brings `ALL_THROUGH` of what its glass and coatings let through is not started again from other gaps.
W: behind a 2 mm guide of NA 0.3 thousands of pairs bring all but the coatings' losses: 98.01 % at best with Thorlabs' lenses, and 21,000 bounds equal the tenth best to 0.01 points. Every one was searched, for 345 s (the form said 2 minutes), with 170 to 320 designs traced for each. Now 22 s, with both makers 39 s, and behind a cube 34 s in place of 236 s. Where not quite all of the light gets through (4 mm, NA 0.3: 97.8 %) it still takes 2.5 minutes, and with a cube and both makers too (the form says 1).

### 261227 With a phantom, the emitter alone sets the object points
D: `follow_emitter` makes them: on the axis and at the emitter's edge in y, NA 0.1, on the source plane (not at the emitter's depth); editing fields is refused; removing the phantom brings the old points back (this session only). Default emitter: disc, 500 um radius, 5 um thick, 100 um deep.
D: files: the emitter is always written out (0.1.8 reads None as its own default); None read with a phantom = 0.1.8's default, kept as an explicit emitter, so the phantom's results stay (`settle_opened_phantom`). Saved points that differ are replaced, with a note.
W: the operator: the drawn rays must be the light the phantom describes; points left over from "object points" (2 mm off axis on a 9 mm objective) were meaningless.

### 261227 Up to five lenses onto a detector; "at most" as in the other searches (#593)
D: five lenses are grown as four are, but also begun from the first two lenses of one good design with four and the last two of
another, with every lens tried between them (`_join_halves`), in the order of promise; 3 designs of a pool are grown and settled, not 6; an
order 7 points behind with four gets no fifth.
W: 5 mm guide of NA 0.59, two cubes, two to five lenses, per cent on the detector: PDA45 with DFM1/M 48 60 70 75; PDA45 with DFM2 62 74 80 79; PMT5101/M
with DFM1/M 54 82 90 95. The best has 2 + 1 + 2 lenses about the cubes each time. Without the narrowing 43 min and 74.9 %, with it 31 min and 74.5 %.
D: what a further lens must add is 3 points of light (`WORTH_A_LENS`), and more than the search's own error, taken as 1 point for each
(`SEARCH_ERROR`): two such errors, at 1.96, are 2.8 points. W: a lens is an extra part to buy, hold and clean; the same scene searched
in two ways ends up to a point apart. N: with four lenses one scene ended 2 points apart (90 and 92), so near 3 points the advice can be wrong.
D: the designs with fewer lenses come from the pools that growth makes anyway, so they cost seconds.
D: the form starts with four lenses, not three. W: the fourth brought 6 to 10 points in each of the four scenes measured (one cube and two), the fifth 5, 5, 0
and 0; the search takes 9 minutes with one cube, not 4, and shows the best with two and three too.

### 261227 The emitter's unscattered rays start in the tissue and fill the objective
D: supersedes "NA 0.1, on the source plane" of the entry above. The points are at the middle of the emitter's thickness and refracted at the tissue's top; their cones fill the objective (stated NA, else what the back aperture, stop or first lens lets through on the axis). They follow every edit. No control. "Unscattered rays" are these, "photons" the Monte Carlo's, which did not change.
W: the operator: unscattered light fills the objective and uses its full NA. The refraction is done in the launch, as the photons' is, not by a surface: exact, and no module that counts surfaces had to change. Rejected: an apparent depth in the immersion alone (misses the spherical aberration: 0.20 waves RMS at NA 1, 0.1 mm, 1.36 under water).
W: cones about the axis, even in the sine, for an objective: it is telecentric towards the sample, and this fills its back aperture evenly. Towards the first lens, a point 0.5 mm off axis 2 mm from an objective would miss a side of it. Aiming at the back aperture (`fill_stop_at`) would do too, but costs more on each redraw and must find a chief ray.
D: an afocal phantom design is still judged by light from the tissue's top as well (`availability.is_afocal_phantom`): the depth of the emitter must not switch its page.
N: an objective placed at focus on the tissue's top now shows the default emitter, 0.1 mm deeper, out of focus. That is what the photons already did.
D (review): "Put source on focus" puts the emitter on F, at the smallest spot of its refracted cone, not at its paraxial depth. W: autofocus takes the smallest spot; the two agree to 0.02 mm at 20x, NA 1, 0.1 mm of 1.36 under water, where the paraxial depth is 0.45 mm off (1.3 um in the tissue).
D (review): the rays are aimed at the first lens that is not a window, and the ZMX file's stop is there. W: a coverslip is 5 um above the source plane, so the emitter's edge aimed at its middle set off almost sideways, and none got through.
D (review): the gap optimiser is repeated until the cone agrees with the gap; letting the cone follow every trial was rejected: the smallest spot is then at the longest gap, with next to no light.

### 261228 A tissue phantom behind an objective as the source of the detector search (#593)
D: the photons at the objective's back stand in place of the guide's rays; one set for searching and ranking, another for the figure given, a third on the bench. W: 12.5 mm, NA 0.8 water objective, 1 mm field, 600 um deep in LS100, DFM1/M, 4 lenses: PMT5101/M 87 % (at best 96), PDA45 79 % (87); two cubes 86 and 78 %; without scattering 98 % everywhere, with two lenses. Search and bench within 0.3 points.
D: the bound from the last lens takes the light in the fullest cells of size x NA (`most_light_in`), as this light is densest in the middle; where in doubt it is too high. No design of eight searches came above it.
N: `phantom_objective_rays` hands the photons out with the least scattered first. A list cut short made every share 2 points too high; the check on the bench showed it. Permute before cutting.
D: the bench is asked, not copied, by the form; what stands behind the objective is dropped. Rejected: a source of stored rays in the scene (hundreds of kB for each job and project).

### 261229 The phantom's collection path: exact first distance, wide first lenses, best of each size (#616)
D (Rob): the first lens stands exactly where the user says, 80 mm behind the objective to start with; lenses in front of the first cube may be up to 2" wide, those behind
it fit the cage; all sizes are searched and the best of each is shown; the dichroic between objective and first lens is ignored, and the result says so.
W: 12.5 mm, NA 0.8 water objective, 0.8 mm field, 300 um deep in LS100, C4W, PMT5101/M, two Thorlabs lenses, first at 100 mm: 82 % with 2", 75 % with 1".
D: focal lengths to 200 mm in front of the first cube. W: at 100 mm the best has f 60, at 250 mm f 100; 300 and 400 found the same designs.

### 261229 The phantom's light into a light guide: one lens or a 4f pair, no cube (#616)
D (Rob): a drop-down on the phantom card: onto a detector through cage cubes, or into a light guide of a given width and NA. There by one lens, so that the light scans over
the guide's face, or by a short 4f pair that images the back aperture onto it.
D: the pair's guide always stands in the first-order image; only lenses and their spacing are searched. W: otherwise the search trades the image away for light, and it is no 4f.
D: a rule of thumb (few photons, then more), no bound. W: with one free gap all pairs can be looked at: 341,000 in 20 s, with the same ten designs as 64 photons for every pair.
W: 12.5 mm, NA 0.8 water, 0.8 mm field, 5 mm NA 0.59 guide, Thorlabs: one lens 79 %, a pair 86 %.

### 261229 Simulated builds in place of room for error behind a phantom, and a comparison page about light
D (Rob): 200 builds with limits on the form: objective 1 mm off centre; lenses 0.15 mm, 10', 0.5 mm along the axis; detector 0.5 mm in x, y, z. Agent's
additions: focal length 1 %, mirrors tilt 10'. Near-ties are ordered by what nine builds in ten reach. The comparison leaves out image quality.
W: room for error (lenses at 90 %, detector at 80 % of its size) had no reason behind its numbers, was said nowhere, and cannot stand for an objective off
centre or a part off along the axis. N: one path fell from 89 to 78 % as placed and kept 90 % with its detector set, so the page gives both.
The light guide's search keeps room for error until Rob decides.

### 261229 The PDA45's window counts in every design (Rob)
D: part of the detector in the searches, A-coated (Rob's choice; the maker states borosilicate, n = 1.52, and no coating). W: a user's path had the window
and those found had not, so the comparison was unfair. N: bare, the window costs 6 to 7 points of light at these angles, coated about 0.5.
261229 N: the PDA45 window bends steep light, so the size x NA ceiling of the fibre form went from 94.5 to 100 %.

### 261230 Which mount the detector needs, and a tolerance report from the bench (#611)
D (Rob): give what nine builds in ten reach with the detector fixed, slid along the axis, moved in x and y, and both; not everybody can move it, so the form asks and starts at "not at all", and designs are ordered by the user's own way.
D: Tolerance analysis on a bench that collects light gives the comparison page for one design, with the builds of the searches, so the two agree. A beam expander is judged on the axis with its spacing set in every build, as its search does.
N: a detector that is not at its best place gains from being moved even without errors, so nine in ten with it moved can be above "perfect alignment". A detector's acceptance angle is not known to these builds; the page says so.
D: "most light" is no task of the gap optimiser: its warning names the search instead.
N: a relay of scanned or tilted beams is no beam expander: judged on the axis alone, one with a Strehl ratio of 0.06 at the ends of its scan was called perfect. It is refused, as before.
