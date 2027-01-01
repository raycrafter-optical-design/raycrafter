# catalog log

Decisions behind `catalog.md` (format: README "Maintaining these docs").

### 261227 Up to five lenses in the scan lens search; three stay the start (#593)
D: four and five are grown from the best with one fewer and begun from a diverging lens first and from two equal achromats last
(`c.scan_lens_growth`), a minute or two each. The mirror starts nearer than the front focal point (`ScanTask.mirror_nearer`, half of what
the limit on the angle at the image allows), for these only. W: light is narrower then behind a diverging lens; else such designs are
refused for light at a rim before their gaps are moved. One to three lenses are searched as before.
W: median Strehl ratio as built, two / three / four / five lenses. The form's start (f = 50, 4 mm, 13 deg, 920-1040): .73 .85 .86 .86. f = 75,
5.5 mm, 11 deg: at 920 nm .80 .94 .93 .93; 800-1040 nm in one focus, each colour at its own place .71 .83 .89 .88, with any coating four .91,
five .94; all colours at one place (lateral colour counts) .58 .76 .79 .81.
So a fourth lens pays over a wide range of colours, seldom else; supersedes "four are not searched".
D: with four or five allowed the first four of each number are judged as built (`BUILT_OF_EACH_COUNT`). W: one of each was, and the third on
paper of three lenses is .94 as built, the first .90: the advice compared the wrong ones.
D: the limits stay: 2.4 to 2.5 f for the length (at 3 f the form's start gives the same designs; good ones for 75 mm are 1.6 to 2.4 f) and coated lenses.

### 261224 A black-box tube lens goes on the bench flipped
D: `c.placement.make_lens` sets `flipped` for `l.whitebox.is_usually_flipped` (tube lenses): image side to the
light. `c.element_drawing.black_box_side_text` never calls a tube lens "reversed".
W: it was fitted from the objective's side, but in a scanning microscope the light comes from the scan lens. Rob's choice.
N: files keep the way round they were saved with; replacing a black box by another keeps the old one's.

### 261130 Several vendors; ship only what can be modelled (#143)
D: one module per vendor, listed in `l.vendors`, combined in `LensCatalog` keyed by part number
plus optional vendor. One build script ships only lenses `c.lens_support` accepts (a `LensSurface`
can hold it, focal length within 0.5%); data bundled in the wheel.
W: Edmund has hybrids and conics a category filter would trace as spheres; clashes of numbers
are plausible; a few vendors are only a few MB. Rob agreed.

### 261130 Camera lenses and the like are not this catalogue (#143)
N: Rob: the next imports (camera lenses etc.) will need much more filtering, and will probably
be separate tools. Not decided in detail.

### 261130 Browse by mechanical diameter (#143)
D: the browser groups and filters by outside diameter.
W: Edmund's 72 clear diameters (24.4 for a 25.4 mm lens) would clutter the tree and hide the
size one buys by. Rob agreed.

### 261130 Add Edmund Optics (#143)
D: no inked twins (aspheres: 261201; balls, drums, eyepieces and classified "Other": 261213). A coating
the file does not state is "Not stated", traced uncoated with a note. Reflectance: the vendor's
published limit; none found for 2000 nm and RAR; 980 and 1310 nm V-coats assumed like the others. Laser-line coatings get no design range, as Thorlabs'.
W: Rob's choices. The vendor file used is from 2019, the newest there is.

### 261201 Offer every lens that can be traced, unless it is likely to be odd (#2)
D: both vendors' aspheres and Thorlabs' 1235 fused silica lenses (as SILICA) are offered.
Out: relay lenses, unclassified and inked parts (balls, rods, eyepieces and the hybrids, of
model glass, are in since 261213); Edmund 33009-33020, whose file thickness cannot be right;
Thorlabs' two -Z numbers.
W: Rob's choice. X: 261130 "Add Edmund Optics" (spherical singlets and achromats only).

### 261201 An aperture for each surface of a design (#146)
D: designs take each surface's `DIAM`, including those worked out from the design's own rays;
designs whose surfaces cross or overlap within them are left out.
W: Rob agreed. Shrinking diameters would invent sizes; ray-derived ones are as the file draws
them. A survey: files' own rays reach a median 96% of the fixed ones.

### 261201 Only designs with a real stop (#146)
D: a design whose file gives only a pupil inside the glass (stop a negative distance in front
of it) is not offered (82 -> 67; 14 of the 15 are microscope objectives).
W: Rob chose this over keeping them with a warning: their stop would sit at the front surface.

### 261206 Pacific Optica Cousa as a Whitebox part (evaluation #26)
D: "Pacific Optica Cousa", a 10x air objective for two-photon microscopy, is a fourth packaged
black box (`KNOWN_BLACK_BOXES["Cousa"]`, `MICROSCOPE_OBJECTIVES`), fitted from the vendor's loose
`.zmx`/`.ZBB` (bands, range and order: optics.md 261206). Same code path as the Thorlabs boxes;
nothing about Cousa is in `core`. The three Thorlabs records stay byte for byte (Rob's instruction).
W: Rob asked for it. At 0.92 um the fit gives 20.0097 mm, Zemax's 20.0097.

### 261207 Patent water objectives in "Other" (#318)
D: lens-vault's 8 patent objectives (Olympus 20x/0.95W, Nikon 16x/0.8W, Olympus 40x/0.8W, with
variants and other examples) are a second input of `l.other`, each with its own licence notice
and its stated NA/WD/immersion on `CatalogEntry`. The object's water stays off the bench part.
W: Rob asked (#318) and confirmed publishing them (2026-12-07). Water as for the 20x user part
of 2p_tissue_phantom, not a second way (a placed 20x collects the same light, 0.148287 of 4 pi).

### 261207 Designs that pass only since #216 stay out until reviewed (#319)
D: 20 lens-designs.com designs left out by name (`NOT_YET_REVIEWED_PARTS`); the coordinator agreed.
W: unreviewed and mostly without short names; keeps the 74 shipped designs as they were.

### 261207 Review of #320: wording, search notes
D: tooltip in GUI terms ("Immersion tool", turned round). Notes say "Source/licence:", no person
or lens-vault path (fixed in lens-vault); the 20x is "0.94W", its patent's NA; `search_lenses` gives a note's first sentence; merged source values keep their order.
W: the coordinator's decisions, under Rob's standing instruction, on the review of #320.

### 261213 A dry patent objective in "Other" (a reference for the tissue-phantom work)
D: lens-vault's Olympus UPLSAPO10X (US 7,158,310, Emb. 4; 10x/0.4, WD 3.8 mm) is the ninth patent
objective. `stated_immersion` is "" when the record's immersion n_d is 1 (air), so the object-medium
check passes and the bench says no medium. Its 0.17 mm cover glass is not in the file (said in its
notes); the WD is the air gap from the glass's front face.
W: the coordinator's task for a dry reference objective (choices logged);
a placed lens needs its back aperture marked when a window sits in front of it.
Release: the record's licence says publication is not yet confirmed; confirm it before a release ships this design.

### 261213 Provenance tags on designs (2p_tissue_phantom#9)
D: `CatalogEntry.provenance` (six tiers from 2p_tissue_phantom#1, each with a stated meaning; empty =
no tier). Patent objectives are all `patent-pre-2010` (filing dates 2001, 2003, 1995, 2005); every
`Whitebox` black box is `black-box`. Not added to project files or user parts. Patent tag worked
out by lens-vault from the filing date (a record key, no format version change).
W: the tier tells a user how much to trust an objective; a catalogue key defaulting to empty needs
no version bump (files.md Rules). The agent chose these (Rob asleep): the cut at 2010-01-01 by
filing date, tagging all Whitebox boxes (not only the Cousa), and the tooltip as the only GUI place.
N: the packaged `other.json.gz` was patched with the two keys from lens-vault's rebuilt catalogue
(a plain rebuild would re-run every check); a later `make_catalogs.py` run gives the same.

### 261213 Edmund balls, drums and eyepieces offered; vendor lenses checked with RaCr's glasses (#144)
D: new categories `BALL_LENSES` "Ball lenses" (balls, half-balls) and `ROD_LENSES` "Rod and drum
lenses" (after Aspheres); Edmund eyepieces in `EYEPIECES`; relay lenses left out. lens-vault
classifies Edmund's unnamed lenses by prescription (singlet shape, doublets) and checks vendor
lenses' EFL with `c.glass_catalogues` (RaCr a dependency there, pinned by its `uv.lock`).
W: Rob (2026-12-13): offer what traces unless odd; relays are finite-conjugate designs, not
eyepieces. Balls trace: a face's clear aperture may equal its sphere (`SPHERE_MARGIN`).
Thorlabs fibre collimators stay out (category not listed). New coatings: Thorlabs E3 (7-12 um)
and F (8-12 um), 1% average assumed; Edmund's IR/NIR codes get their named range, no reflectance.
Counts: Thorlabs 2781 -> 3166, Edmund 5151 -> 5719, Other +4 (judged by their GCAT).

### 261213 A lens's glasses are judged by Zemax's lookup, not Optiland's reading (#144)
D: `unsupported_reason` refuses a glass RaCr lacks, or one whose `GCAT` catalogues give the name to
another glass than the bench's (`find_glass`, F/d/C within 2e-4); a name the GCAT lacks is the bench's.
W: comparing with Optiland's own reading refused right lenses: it guesses glasses it lacks (D-ZK3M)
from the GLAS line and its ZnSe, Si and Ge data miss their wavelengths. Same rule as `zmx_import`.

### 261213 Catalogue lenses of a model glass are offered (#144)
D: a lens file's `GLAS ___BLANK` (nd, Vd, dPgF, no name) is read as the ZMX import reads it: a
material named by its numbers, traced with Zemax's formula; no new field anywhere. Transmission: it
absorbs nothing (noted), as for an import. Edmund 5142 -> 5151 (the 9 hybrids); Other 83 -> 282
(199 more, 197 camera primes, listed by part number until lens-vault names them). The underwater
Nikkor (water on SURF 0, not in its record) is left out by name (`UNDERWATER_PARTS`), and so are
US08773783-1 and -3 (`IMPLAUSIBLE_MODEL_GLASS_PARTS`): model glasses with dPgF 0.748 and 0.06,
likely slips in the file, their colour results unverified (Rob, 2026-12-13).
W: Rob approved offering them (2026-12-13). Rejected: a nearest catalogue glass (changes the
optics); holding them out until named, as #319 did (the coordinator asked for them offered).

### 261213 Thorlabs fibre collimators stay out (#144)
D: the 143 fibre collimation packages (F028-F671) are not offered. Each file is a catalogue asphere
already offered (F220APC-1064 is C220TMD) plus the fibre-to-lens gap for one wavelength and connector.
W: Rob's choice (2026-12-13). Rejected: a part with a fixed object distance (new part kind, 143
near-duplicates); a cross-reference from each asphere to its collimators and gaps.

### 261215 Patent eyepieces from lens-vault (#386)
D: `l.other` reads `patent_eyepieces/patent_eyepieces_zmx.json` (lens-vault#13): own record branch
(`patent_eyepiece`) for provenance, notes and licence, none of NA/WD/immersion. Other 284 -> 301 (ten patent eyepieces, seven generic ones).
The notes say the field used (`clear_half_field_deg`, eye relief) where it is narrower than the
patent's. `apertures_derived` is read from the caveats' sentence (the JSON has no key; lens-vault
is shared, so a key is only proposed). Names stay neutral (trademarks). Generic eyepieces (provenance `generic`) carry no licence and name no source (Rob).
W: Rob cleared publication (2026-12-15). lens-vault first gave apertures wider than their
spheres (two designs refused) and ones that clipped most of the stated field; it now searches
field and eye relief for 95 % passing. Rejected: cutting apertures here.

### 261220 The vendors' cylindrical lenses are offered (#365)
D: Thorlabs (713) and Edmund (555) cylinders, read as plain cylinders with their power in y
(`TOROIDAL`, radius of rotation 0, as the ZMX import reads them); a rectangle from `SQAP` (the one
inside all faces). Category `CYLINDRICAL_LENSES`, Thorlabs' 12 cylindrical achromats included.
Thorlabs 3166 -> 3879, Edmund 5719 -> 6274; no other lens changed.
W: Rob's plan (2026-12-20). Every file is a plain cylinder; each passes the vendor EFL check in its
power section. ACY under Cylindrical lenses so that none is taken for a round achromat.

### 261220 Custom mirrors from f and diameter (#368)
D: `c.mirror_design`: sphere, paraboloid or other conic from f and diameter (no OAP: catalogue
parts only, 261221), saved as a one-mirror user part labelled with its name (no vendor). GUI in the Custom
button's drawer (gui log 261220). W: the mirror tool sets radius, not focal length; a designed,
saved mirror is placed like a lens part (Rob, 261220).

### 261221 Off-axis parabolas are catalogue parts, listed with the lenses (#481)
D: Thorlabs' 14 MPD (-P01) and Edmund's 17 90° OAPs are `CatalogEntry`s with `off_axis` set, in
the category "Off-axis parabolas" of the one catalogue, so the drawer, search, vendor filter and
`search_lenses` work unchanged; placing one makes the mirror `off_axis_settings` gives, tagged
`PlacedMirror.oap_part`. 90° only; coating a name (mirrors reflect perfectly); no thickness.
Edmund's stated size is the parent focal length (RFL twice it; the files' curvature and decentre
agree); its "AL" is protected aluminium. EO 36591 (no ZMX) entered by hand. Built by
`scripts/make_oap_catalogue.py`, with its own reader (`zmx_import` refuses EO 36599).
W: Rob's choices (261221): a part field, the lens drawer, `search_lenses` + `add_mirror(part_number=)`.

### 261221 Off-axis parabolas only from real parts (#481)
D: no hand-made OAP: the Mirror tool, the Custom mirror form and `add_mirror`/`set_mirror`/
`make_mirror_part` offer no off-axis angle or RFL; `set_mirror` refuses to reshape an OAP (only
turn, `collimates`, name, place). Old files and ZMX files with one still open.
W: Rob (261221): real systems are built from real parts; the hand-made OAP was a stop-gap.
Rejected: dropping the part tag on edit.

### 261222 Edmund's mirrors are offered: on axis, and more off-axis parabolas (#534)
D: 339 on-axis mirrors in a new category "Mirrors" (concave spherical 187, parabolic 80, convex 72) and 132 more
OAPs in "Off-axis parabolas". OAPs at 90 deg only (130 at 15 to 60 deg left out). Each coating variant its own
entry, as lenses are. One record per part number; the 17 Edmund OAPs of #481 stay as they are (none of
them is in the new data). Mirrors with a hole through the middle left out: all 14 elliptical, 4 parabolic. A placed
part's shape cannot be edited, as an OAP's.
W: Rob's choices (261222); the approach of #481 (entries beside the lenses, placed as a tagged `PlacedMirror`), so
that the lens path knows nothing of mirrors.

### 261223 A collimating asphere comes with its laser diode's window, as a locked assembly (#144)
D: the 345 Thorlabs and Edmund parts whose file holds a diode window (a thin flat plate at
either end) are placed as the lens and a window element at the file's spacing, locked as an
assembly named after the part; the ZMX import rebuilds that assembly. The window is uncoated, in
the file's glass, never narrower than the lens. Replacing a lens with one gives the lens alone.
W: Rob (261223). The lenses are corrected for the window (68117 at NA 0.58: 0.12 um RMS with
it, 2.6 um without; Airy 0.68 um), so dropping it would misrepresent them; fused into the lens it
was not the part one buys, and exported and imported as two unknown lenses. Rejected: dropping
the window; keeping it fused with a note.

### 261225 The Edmund aspheres' VIS, NIR and UV coatings (#162)
D: `VIS` 425-675 nm, `NIR` 600-1050 nm, `UV` 250-425 nm, R(avg) <= 1.5 % per surface, named
"BBAR (...)" so they are not taken for VIS 0° (0.4 %), NIR I or UV-AR. 93 aspheres now suit the
beams in range and trace at 1.5 % per surface instead of bare. #67-260 is coded VIS in the file
but Edmund's page sells it as the 30 mm NIR asphere (600-1050 nm): corrected to NIR by part
number; its description keeps the file's words.
W: published limits read from search snippets quoting Edmund (as for the other codes). UV uses
the pages' and price tables' 250-425 nm; the #33-951 and #49-693 drawings say 250-450 nm.

### 261225 Discontinued lenses are offered, and say so
D: parts a maker no longer sells are in the catalogue with `discontinued`, shown as the word
"Discontinued", usable as any other; no replacement is suggested for one. Suggestions (search,
replacement, ZMX match) list parts still sold first, but a search that starts their part number
does not put them last, where `search_lenses`' limit would drop them.
W: the operator's users have them. The ACT508 lenses are other designs, so none is named as a
substitute. Ordinary browsing keeps its order by focal length.

### 261225 Light passes a Thorlabs lens's whole glass; outside its stated clear aperture RaCr warns (#145)
D: light stops where the vendor's lens file stops it: at the rim for Thorlabs, at the stated clear aperture for
Edmund. Thorlabs' stated clear aperture ("> 90% of the diameter") gives a warning instead (`c.clear_aperture`).
W: the operator's decision (261225): it is where Thorlabs guarantees quality, not where light stops. Stopping it there
loses 19 % of an evenly filled 2" lens, a retaining ring about 10 %, and hides the worst rays, so the image looks
better than it is (an evaluation design's spot: 52.5 to 37.1 um). Thorlabs' own files pass the whole glass.
X: light stopped at the stated aperture (built, never released).
D: glass is drawn, spaced and exported at its outside size, which a placed lens carries where it is larger than what
passes light (`PlacedLens.outside_diameter_mm`). An untouched saved lens keeps its one size, so its gaps stay allowed.
W: the mount holds the whole glass; Edmund's was drawn 0.5-2 mm too small.
D: the stated aperture is looked up by vendor and part number, not saved with a lens.
W: it changes no result; a design with Thorlabs lenses then needs no new key and 0.1.7 opens it; saved designs are warned
about too, and a corrected value reaches them. A user's own part never has a catalogue number, so it
has nothing to lose; a catalogue lens saved as a user part keeps its number, and its warning.
D: the warning starts at 1 % of a field's light: were it all blocked, 99 % would still arrive, which the report's
"Light through" calls well within. Only light that reaches the image counts: a mount in the way of light an iris behind
the lens stops anyway changes nothing.
D: `search_lenses`' `min_diameter_mm` is the outside diameter (it was the clear one, #143), else the one size.
W: 25.4 missed Edmund's 1 inch lenses, and is the number people and agents ask for.
D: no size is guessed: an Edmund part that states one size keeps it, and its description says so.

### 261227 A scan lens and a tube lens searched for together (#593)
D: every scan lens and every tube lens is traced once by itself, and the wavefront error of a relay taken as the SUM of the two,
the tube lens met upside down (the image between turns the beam over). W: on 1500 relays at each place of the mirror
(f = 50 mm, 5 x) the rank correlation with the relay traced whole was 0.91, 0.85, 0.79 and 0.55 with the mirror -0.15, 0,
0.15 and 0.3 focal lengths from the front focal point, and the median ratio 1.00; not turned over it was 0.1 to 0.6. So some
2,000 million relays are compared in a minute. Third-order sums of each group say less: no higher orders.
D: triples are listed among fewer lenses, each standing for those within 6 times what is held to be the same (221 ways round of 585),
within 3 times (374) at the longest focal length; the exchange of lenses, among all, comes after. W: the best relay came
out the same with 585, 466, 305 and 221, in 145 to 320 s against 15; but the best scan lens of 50 mm by itself, a negative and
two positive lenses, is found with 374 and missed with 305.
D: exchanges go on from the best 5 of each ORDER OF POSITIVE AND NEGATIVE lenses as well as the best 40, and each focal length
goes through them by itself. W: exchanging one lens hardly ever changes that order. From the best alone the search ended at
a merit of 0.061 waves (Strehl ratio 0.86) and missed 0.049 (0.88), which was found only from the two single searches' designs.
D: tube lenses of three are listed as scan lenses are, and also grown from two. W: grown only, the best two found apart
had more lenses than they were compared with, and the search ended lower (0.067).
D: "found apart" is the best of every pair of the five best scan lenses and five best tube lenses, each chosen with the limits
of its own search; only the mirror and the objective are moved, and the beam may wander by 5 %. W: the gain must not be
overstated. With one of each and the relay's own 3 % it was 0.71 as built, where the designs of `find_scan_lens` and
`find_tube_lens` (f = 50 and 250 mm) put together make 0.75 (the first of each, 3.4 % wander) and 0.76 (the best of 25, 4.1 %).
D: `MOUNTING_LOSS_WEIGHT` 1.2. W: over 28 relays the rank correlation with the error as built was 0.90 without it, 0.98 at 1.2
and 0.59 at 2.5.
D: as built, the image plane behind an ideal lens is refocused in place of the distance between scan lens and tube lens. W:
the same change of the light's curvature: median 0.639 against 0.636 with that gap itself set in each build (40 builds), in two thirds of
the time.
N: what it gains (as built, 920 to 1040 nm, 6 lenses each): CRS +-13 deg, 4 mm to 20 mm: 0.86 together, 0.72 apart (0.75 to 0.76 with
the designs of the two searches), 0.92 for LSM54-850 + TL200-2P2, which fill 74 % of that aperture. Galvo +-10 deg, 5 mm to 15 mm: 0.89
together, 0.80 apart. Three designs and three bought pairs rebuilt with ordinary `Bench` calls agree to 0.01.
D: pairs to buy are shown at their own magnification for the same beam at the mirror, and say how much of the back
aperture they fill. W: no pair in the catalogue magnifies 5 x; a beam that is too narrow is easier to make sharp.
D: the scanner is on the bench only in a second, named design. W: a relay is judged with the source plane at the mirror's middle.
N: not tried: more than three lenses in either part; a third focus or a field lens at the image.

### 261228 The search is not kept to symmetry, and there is no choice (#608)
D: at magnification 1 (within 2 %) the best relay whose second half is the first turned round is found by a pass of its own
(shown: 261229 below). The search itself is neither kept to symmetry nor started from symmetric relays, and there is no
choice in the form. W: people expect a 1:1 relay to be symmetric and found the results odd; but the second half cancels only the
first's coma, distortion and lateral colour, while spherical aberration, astigmatism, field curvature and axial colour add up, and two
different halves can cancel some of those. For 4 mm at 13 deg, 920 to 1040 nm (merit in waves): 2 + 2 symmetric 0.087, which the search
finds by itself; 3 + 3 symmetric 0.067 (from the lists of 71 mm; 0.073, 0.084 and 0.086 from 84, 100 and 60) against 0.055 of any kind. Symmetric starts for
the main search gained at most 0.003, and once made it worse.
D: each scan lens of the lists is mirrored with the mirror at its front focal point only. W: the best of the other `MIRROR_SHIFTS`
were at most 0.0004 waves better, at 4 focal lengths with 25,000 to 38,000 pairs and 2,000 to 10,000 triples, for seven times the time.
D: symmetric means the same part numbers and gaps, not mirrors at the same distance. W: the second stands where the beam moves
least, a few mm off (spherical aberration of the pupil), and moving it back would only make it worse.

### 261228 Two Plössl pairs, and one bought scan lens twice, to compare a relay with (#608)
D: of a scan lens bought twice each mirror stands at half the sum of the maker's distance and the place behind the second where the
beam then moves least (LSM54-850, 4 mm at 13 deg: 19.8 mm). W: with the maker's 17.8 mm on both sides the
beam moves 23 % of its width on the second mirror, so that part of it misses the ideal lens there, 1.2 x as wide as the beam (none is lost
in the lenses); with 17.8 in front the second must stand at 21.9. At half the sum it moves 2 %, and there are the 18 mm of room asked for.
Checked with the box's forward map alone, the turned one solved by reciprocity: the same Strehl ratios (0.95, 0.99, 0.94) and wander.
D: "do better than every design found" is said only where all the light gets through, and with what it does not keep of the limits. W: every
design found passes all the light and keeps them; the Strehl ratio is of the light that is left.
D: the best is chosen by lowest Strehl ratio x light through x light that stays on the next mirror; the others are named in its
notes. W: the LSM04-BB and the SL50-2P2 have fair Strehl ratios at 13 deg of the light that is left, 78 to 83 %.
D: the pairs of Plössls are chosen by the ranking's own error on paper, the gap inside a pair fixed. W: it is what one would build
without a search; found with the gaps free it would be another search.
D: all that is shown beside a 1:1 relay (#608) adds 14 % to the time of its search (14.0 to 16.0 min on one Mac), a third of it
the symmetric relays and a third the builds.
D: the summary over the designs of a relay is short: whether two bought lenses do better, how many lenses to take, what symmetry
costs. The parts, the figures of each number of lenses and together against alone stand under "What was searched"; the housing
check is the first note of every design. W: all of it at the top was five lines, and nobody reads those.
D: with no design found, what there is to compare with is in the report and a click away, unless the search was ended early. W: it
was worked out anyway, and may be all there is; ended early, the ones judged as built and those not would stand side by side.

### 261226 What to make adjustable, and is another lens worth it (#593)
D: the choices are compared on a model of the builds' wavefronts (`c.build_model`), not by tracing each. W: a traced build
costs 0.3 to 0.5 s; 300 builds of some 10 choices, with travel and fineness, would take hours; the model takes some 5 s a design and
agreed with traced builds to 0.005 on the median of good designs (0.02 in one build). It can be far out for very poor ones
(Strehl ratio under some 0.2), which are traced.
D: the ladder starts from the focus alone, though the ranking also lets one gap be set. W: asked for so; the
ranking's assumption was not visible, and is now said in `covered` and in `as_built.adjusted_gap`.
D: centring one lens counts as one adjustment (x and y). W: it is one mount. A gap that is nearly as good goes first: simpler to make.
D: a further lens must add 0.05. W: more than an adjustment's 0.02, as it costs light, length, dispersion and money.
D: no search with other numbers of lenses. W: a count left out is said to be "not searched"; a second search costs minutes.

### 261226 Five black boxes fitted over wider angles (#575)
D: new fits: Cousa to 8.5 deg (was 7), SL50-2P2 16.5 (13.8; beam radius 6 mm, was 5), TL200-2P2 5 (3.8; 16 mm, was 13),
LSM04-BB 16 (12.7), LSM54-850 21 (17.4). Order one higher (8; Cousa 12), clipping order 7 (was 4). The FTH100-1064's record is kept
as it was. Drawn sizes are fixed (`whitebox.BOX_DRAWN_SEMI_APERTURE_MM`) at what they were.
W: on Zemax rays in neither fit, the RMS errors inside the old range are 3 to 10 times smaller than before and the rim is
followed as well or better (evaluation log, 2026-12-26). At the usual orders they were up to twice as large inside the old range. The
drawn size came from the edge rays of the range, which the lens now stops, so the TL200-2P2 came out 31 mm in half-width, wider than the lens (28 mm).

### 261226 A beam expander searched for among catalogue lenses (#593)
D: the gaps follow from the task and are not searched: two lenses have one gap that leaves the light parallel, three have two that
give the exact ratio too. W: closed form; 228 million triples in about 10 s, and nothing is left for a polish to trade against the ratio.
D: the ratio is that of the edge of the beam, so three lenses aim beside it near the axis. W: spherical aberration put 5x up to 1.6 % off.
D: designs expected to be within 0.02 waves are taken as equally good: the ratio, fewer lenses and length then decide.
W: at 3x, 4 mm, 920 to 1040 nm all of the first ten had a Strehl ratio of 1.00, and the list was of long triples while a pair of 105 mm did as well.
D: no focus between the lenses unless asked for. W: longer, and a strong pulse can ionise air there (the operator, #593).
D: the ratio of two lenses: the narrowest of 0.2, 0.5, 1, 2, 5 % that has four good pairs. W: a pair gives what its focal lengths give.
D: lenses clear over 1.5 times the beam. W: a Gaussian of that 1/e^2 width loses 1.1 % per lens. (The light: 261230, #632.)
D: own Monte Carlo, the spacing reset by moving the lens. W: `field_grid` refuses parallel light, and a user sets the spacing.

### 261226 A space kept free and a limit on pulse stretching (#593)
D: both hold inside the search (least gaps, first-order sifting, lenses left out), not on its result. W: with 60 mm asked for behind
the second of three lenses (f = 200 mm) not one of the ten best without the limit had it; the best with it is as good (0.97 on paper).
D: "between" is one search for each gap. W: a least gap must be known before the gaps are worked out.
D: a glass whose dispersion is not known is over any limit, and the value is None. W: taken as 0 it would be the best of all.
D: the lenses compared with (bought, achromats, simple pair) need not keep the limits, and it is said when they do not. W: a bought
lens that misses the limit by little may still be the better choice.

### 261226 A scan lens searched for among catalogue lenses (#593, recipe C)
D: at most three lenses. W: measured at f = 40, 50, 60, 75 mm (4 mm beam, 13 deg, 920 to 1040 nm), the worst Strehl ratio of
the field on paper is .83/.92/.94/.98 with three and .87/.92/.95/.99 with four; the few built have medians .78/.88/-/.94
against .83/.88/-/.80. A generator for four would pay, if at all, near 40 mm only.
D: every triple of some 600 representative ways round, then swaps among all. W: triples grown from the best pairs miss the
best (.79 against .92 at 50 mm).
D: lenses up to 52 mm. W: limited to 1.45 times the image, the best triple at 50 mm fell from .92 to .80.
D: a focal length missed on the coarse grid of gaps costs nothing until the gaps have moved. W: the best triple at 50 mm is
0.6 % off on the grid and was lost.
D: the image plane is where the worst point is best, not the mean. W: an even field is what was asked for.
D: a bought lens's mirror is moved from its maker's place as far as the limit on the angle at the image allows, as a design's
is, and is left there unless the lowest Strehl ratio times the light through gains more than a tie. W: at its maker's 37.8 mm the SL50-2P2
loses 10 % of the light at 13 deg (Strehl .81), 5 mm nearer none (.86); a fixed place for it and a free one for the
designs is not the same task. (At the designs' own distances the LSM04-BB lost 57 % of the light.)
D: a found design is "better than" a bought lens if its median as built is above it by more than a tie. W: the bought lens's
own making errors are not in its figure, so that is the most it can be, and they only add to the lead. Below it, by no more
than the design itself loses from paper to as built: "about as good". (Review; the first version asked for a lead of 0.1,
which had it the wrong way round.)
D: all bought scan lenses within 25 % of the focal length are set up and listed, each at its own; one used beyond its maker's
angle (SL50-2P2, 11.5 deg) is given at that angle too. W: the LSM54-850 (53.9 mm) beats every design at 50 mm and was named only.
D: the height and slope of `fast_trace.Traced` are the chief ray's. W: the mean of the beam was up to 0.5 points of f-theta off
RaCr's own figure (coma).
D: the search is for quality as built: what decentred and tilted lenses add at full field, to third order
(`mounting_loss_waves`), is part of the merit, from the choice of what is traced to the choice of what gets builds. W: of 39 designs
for 75 mm and 35 for 50 mm with 20 builds each, the rank correlation of the median as built is .10/.77 with quality on paper,
.11/.83 with the tube lens's rule (0.03 waves per wave of spherical aberration), .96/.95 with this at weight 1.2. It
agrees with RaCr's Zernike terms of each error to 10 % where the third order is all there is. (Review.)
D: lenses that are nearly the same (`twins_of`: radii within 3 %, thickness 1.5 mm) count as one lens when designs are told
apart. W: Edmund's 48795 and 67581 filled the first two places at 40 mm with one design.
N: the room for the scanner, 18 mm, is an assumption, and is said first in `covered` (`room_sentence`). The mirror and the
beam need 3.1 mm. The body of the GRS8-AG (same mirror and frequency; Thorlabs' drawing) is 15.9 mm wide and starts 33 mm from the
mirror's middle ALONG ITS SHAFT, so beside a lens up to some 60 mm wide, mount included, and not in front of it.
N: the CRS mirrors' clear aperture (7.2 x 5.0 mm) is in the scanner catalogue (`clear_aperture_mm`): it takes a beam up to 4.3 mm at
+-13 deg, pivot depth counted, the whole face 4.6.

### 261226 The found tube lens has the focal length asked for (#593, review)
D: the focal length is held wherever a gap gives it; its tolerance is used only where none does, and the design says so.
W: with the tolerance free every design ended at its long end (202 mm for 200), where the beam is slower and everything
easier, beside an achromat and a bought lens of 200. Changes `refine` (it moved the focal length too).
D: medians too close to call for the number of builds, or within 0.02, share a rank. W: 60 builds leave the median
uncertain by some 0.005 to 0.01, and the first nine of ten near-infrared designs lay within 0.05.
D: a design clearly behind the best after 20 builds gets no more; the two to compare with always get all.
D: the builds take each lens to be in a mount of its own diameter, and a design with lenses of different diameters says so. W: a 50 mm
Edmund lens in a 2 inch tube can lie 0.4 mm further off the axis than the default 0.15 mm allows.

### 261226 A tube lens searched for among catalogue lenses (#593, recipe E)
D: every pair is traced; every triple has its third-order sums taken over the real surfaces at the real gaps, colour
included, and only the best 20,000 are traced, the best 1,500 refined (`c.lens_search`). Every number shown is RaCr's own
analysis of the built design. W: the study (#593): a share worked out once per lens, or leaving out colour, fails.
D: designs are ranked by the median Strehl ratio AS BUILT (default tolerances), each build judged at all the wavelengths
(at most 3). W: on 55 designs (f = 200 mm, both bands, 60 builds) the best visible triple has 0.98 on paper and a median
of 0.40 built; one wavelength alone would hide the colour, as each build is refocused.
D: the sum of the sizes of the surfaces' spherical aberration only chooses which designs get the tolerance analysis
(`SPHERICAL_SIZE_WEIGHT`), it never ranks or drops one. W: on those 55 its rank correlation with the built median is
nil alone (-0.06); added to the paper error it raises it from 0.71 to 0.76 (0.83 from RaCr's paper Strehl). Triples
with 2.5 waves or more: built median 0.40 to 0.76; under 1.5 waves: 0.83 to 0.96.
D: the first gap of a triple starts at 6 lengths, up to 0.65 f. W: with 5 (to 0.45 f, the study's) the best
near-infrared triple, first gap 131 mm, was missed.
D: lenses must pass the whole light at the first lens. W: simple to state; a narrower lens near the image is left out,
and `covered` says so.
D: its own oriented arrays (`c.oriented_lenses`) on the shared shape table. W: `LensShapeTable.choose` has no "any
coating", no parts refused by name and not the maker's stated clear aperture; the table and its arrays are used unchanged.

### 261227 The LSM54-1050 as a black box, fitted to 24 degrees
D: fitted to 24 deg, a 6 mm beam radius and 750-1200 nm, order 8, clipping order 7. Drawn 21.5 mm in half-width, its housing.
W: Thorlabs' file stops at 14.5 deg, before any light is lost; all of a 6 mm beam passes to about 17 deg, 63 % at 20, 4 % at 24. Light beyond 14.5 deg is noted as extrapolated
(`BOX_VENDOR_FIELD_DEG`).
D: a box's caveats go in `whitebox.BOX_NOTES` (the entry's `notes`), not in the stated clear aperture of #145. W: `c.clear_aperture` leaves out black boxes, and the drawing's
35.4 mm is of one end only. The LSM54-850 has the same optics in Thorlabs' files (Zemax's rays are identical), so the two are listed apart only for their image planes and wavelengths.

### 261229 The best symmetric relay is ranked with the designs (#608)
D: it takes its place in the list by the same figure and builds, as one row more than asked for, marked with its different lenses to buy.
Supersedes 261228, where it stood beside the designs. W: with a small catalogue it came out slightly ahead, 0.72 against 0.70, and yet
the advice named another. One row more, so that it pushes no design out; judged last, so that the others' figures stay the same.
D: the same relay is the same lenses with the gaps in each half within what a mount holds; the found one then stays and is marked. W: the
search may find the same lenses at gaps millimetres off, as good but not symmetric: that is another design.
D: if it is first, the advice names it for its number of lenses, though a shorter one is as good; whether more lenses are worth it is judged as before.
261229 D: gap default 0.10 -> 0.5 mm (Thorlabs tubes), machined 0.1 (Rob). Scanner 1 mm, shown again once set (Rob: easy to move).
261229 D: list ranks by the median still; list and page show the distribution (Rob: "the distribution is what matters").
261229 N: page judged the on-bench design first: scanner along axis cost 0. W: its source is the laser. Now `ComparedDesign.judged`.
261230 D: review before the merge: a collimator's builds are of the bench as it stands, not of the lens turned round (the source limit moved the parallel beam: 0.39 for 0.53 at 0.5 mm). A relay's distortion is against f-tan, as its ideal lens images. A results file: unknown fields passed over in a report, never on a bench.

### 261230 Relays are ranked with the scanner set as the user can set it (#625)
D: the form asks how the scanner can be moved: nothing, x and y (default), or z too. Builds are ranked with it set by what is seen on the bench (beam centred on the back aperture; standing still while scanning), not to its drawn place. The light into the aperture stands beside the Strehl ratio; a design is labelled as needing x-y centring where that adds 0.02 or more, with a filter, not in lists apart.
W: Rob: "adjust scanner" is too vague, and not all scanners can be moved. Of eight relays (5x, 13 deg, 1 mm off) x-y took the light from about 70 to 93-97 %, z added up to 5 %; the Strehl ratio gained up to 0.14 from x-y in three and nothing in five, nothing from z. Clipping raises the Strehl ratio, so it alone misleads.
N: the relays to build in full were chosen by a model of the builds that disagreed with them; 15 quick builds replace it. A fixed scanner with the objective moved instead was not simulated.

### 261230 A better lens is chosen by its builds near the diffraction limit (#626)
D: the lenses listed (the best ten by their spots) get 40 builds each with the bench's own tolerances, and are put in order by the middle one, where one of the first three has a perfect Strehl ratio of 0.4 or more; elsewhere the spot stays the measure.
W: LC1582-B + AC254-050-B, 14 mm: the lens with the smallest spot (4.35 um) came to 0.35 in builds, one with 11.5 um to 0.64. Far from the limit every Strehl ratio is near 0 and says nothing. About 2 s a lens.
N: a lens that the spots leave out of the ten is not built. A beam expander is built on the axis only; a collimated source not at all.

### 261230 One block for build errors, with the kind of mount (#611)
D: every search asks "Lenses held in" (`build_limits.mount_rows`): the mounts of the tolerance analysis with their numbers in the entry, or own values, shown only then. An objective is 1 mm off everywhere: `ToleranceSet.objective_decentre_mm`, `OBJECTIVE_LIMITS` (the tube lens search, where the light comes from it), `BuildErrors`.
W: it was 0.15 mm in the tolerance analysis, 0.1 in the tube lens search and 1 in light collection, so one design looked easy to build in one window and hard in another. 1 mm is Rob's estimate.
N: values saved before have no mount: they count as own values (`Box.before`). Old project files take the 1 mm.

### 261230 How results are worded, for every search (Rob)
D: `lens_counts.lens_count_advice` makes the sentences for all: "Two lenses capture up to about 51 % of the light; adding a third is worthwhile, as it increases this to 59 %. Further lenses may gain more. Best design: ...". `CountRule.reach` has the words of each measure. "Best design with fewer lenses" where one with more is a little better.
D: what the user chose on the form is not repeated under the list; the web page has it.
D: the most that any lenses could do ("Best possible collection result") is shown only below 100 %.

### 261230 Laser beams in the searches are Gaussian (#632, Rob)
D: the searches for a scan lens, both scan relays and a beam expander judge a Gaussian beam to start with, the width typed being that at 1/e^2; even light can be chosen. It counts out to
what cuts it (scanner face, back aperture, next mirror), else 1.5 widths, as the bench traces it. The ranking, the final figures, the builds, the user's own designs and the bench opened all have this light.
W: in even light that stops at the width typed the Strehl ratios were too high for a real laser: 4 mm on a 5 mm scanner, 980 nm, +-10 deg, the median of builds of two found relays was 0.90 and 0.91 against 0.82 and 0.83.
N: tube lens, collimator and imaging searches keep even light: there the light comes from a sample or a source, not a laser. Saved searches read as even (`Box.before`).
N: with aberrations this large the RMS depends a little (4 % at 0.12 waves) on where behind the lenses it is taken; the light's start sets that place.

### 261230 One wavelength at a time, and every two together, after one search (#636, Rob)
D: a relay or scan lens search over a range ranks designs with the focus set for each wavelength, and reports each two and all of them in one focus from the same builds. What they are ranked for is chosen above the results, not before the search. It looks for designs good at either.
W: mostly one wavelength of the range is used at a time, now and then two. One focus for 780 to 1040 nm gave two LSM54 0.67 on paper, though they have 0.94 or more at each wavelength alone; the user must see both after one run.
N: `colours_together` (API) keeps one focus for all, with lateral colour. Lateral colour is not in the figures for two.

### 261231 The typical build and what 9 in 10 reach stand together (Rob)
D: the results list, the close look, the comparison page and the tolerance report give both figures; ranking stays by the typical (median) build. A tolerance report says its beam and wavelengths at the top.
W: the list gave the median only and the report led with 9 in 10, so one design seemed to be 0.92 in one place and 0.78 in the other.

### 261230 Rows of results say how many lenses, not which (Rob)
D: number of lenses and length in place of the part numbers, which stand beside the list; drawings take the room. "Pre-built" for scan lenses bought whole: every lens is bought.
W: with six lenses the part numbers could not be read, and the drawings were tiny.

### 270101 The Avocado objective as a black box, its two groups fitted as one
D: one surrogate for both of Pacific Optica's boxes and the stop between them, to 14 deg, a 13 mm beam radius and 405-1300 nm, order 11. No `BOX_INPUT_STOP_MM`.
W: the maker's boxes stop light at that stop themselves (no ray passed beyond its 17.062 mm), so the fit holds it: 34 of 206,240 reference rays are on the wrong side of its edge, all within 0.006 mm.
D: the housing ends at the box's output end. W: the focus is then 10.16 mm from the front face (10 mm stated) and the STEP file's first glass is within 0.3 mm of the box's input end.
