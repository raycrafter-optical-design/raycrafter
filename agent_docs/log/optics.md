# optics log

Decisions behind `optics.md` (format: README "Maintaining these docs").

### 261123 OL as the optics engine (pilot)
D: OL for ray tracing and analysis, not our own engine.
W: on SMOD4.5 matches Zemax to 4 digits for ray quantities; imports Thorlabs ZMF. Its ideal-lens OPD
error off axis is worked around (`optiland_fix.md`).

### 261123 Rebuild the OL system on every change (pilot)
D: OM keeps its own simple state; a fresh OL `Optic` is built from it per update.
W: no stale surfaces after add/delete/flip; ~8 ms/build. Lens-level layer over OL's surfaces.

### 261124 Lens surfaces have their clear aperture (#3)
D: every surface blocks rays outside the lens's clear semi-aperture; analyses use only rays that
get through ("no light" if none). Blocked rays drawn up to the rim plane.
W: without apertures, beams wider than a lens traced through non-existent surface -> wrong
results/NaN/crash. Matches Thorlabs' ZMX (fixed aperture per surface); Zemax check #4.

### 261124 Each fld traced at its own wavelength
D: default 555 nm; dispersion shows (e.g. chromatic focal shift between blue and red flds).
W: Rob's choice; using wavelength only for colour would mislead.

### 261124 Each fld's rays launched by RaCr, not OL (#7)
D: OL system built once per update; rays made in numpy (`c.ray_launch`), traced with
`optic.surfaces.trace`. Beams are defined at the SP (bench.md 261126).
X: pilot "beam vergence is an object at -1000/V mm" (analyses.md), except ZMX export.
W: OL's aperture/object/field angles are system-wide; one build per fld would cost ~8 ms each.

### 261126 Faster updates: shared glasses, one trace for all flds (#27)
D: each glass loaded once, shared by every build (`optic_builder.glass`); `trace_fast` traces
every fld's spot and SV rays in one call. Threaded/every-few-frames tracing put off.
W: glass lookups were nearly all of a rebuild; a trace call costs about the same for few rays as
many. 12 lenses x 9 flds: 260 -> 66 ms/frame (M2, offscreen), 17 ms tracing; thread gains little.

### 261126 A finite object is points on the SP (#29)
D: flds are all beams (object at infinity) or all `ObjectPoint`s (x, y height, object-space NA)
on SP (= object plane); no `object_z`; rays: 261203 (#220). Switching keeps each chief-ray angle;
with SP on the lens, the object goes to its front focal plane. Project format 2.
W: Rob's choices. SP (#41) already did what `object_z` would; one kind per design, as in Zemax,
keeps magnification, MTF and ZMX export well defined.

### 261128 Fields coloured by a design-wide rule (#86, #25)
D: `OS.colour_rule`: wavelength, angle/position, offset, custom (chosen automatically: 261206,
#284); `fld.colour` used only under custom. Ruled colours go in order of first appearance. Old
files with a hand-picked colour open as custom. ZMX with several angles -> angle rule, one angle -> wavelength. Rob agreed.
W: colours follow values as they change; first-appearance order keeps them still during a drag.
Colouring a one-angle ZMX by angle would make all its fields alike (departs from the issue).
Scanners (261221): the angle rule also uses the fast scanner's angle, as every field has the same typed
angle; the view shows one axis, so a 2nd scanner's angle is left out and its colours carry along. Rob's choice.

### 261128 Fields fill the stop by aiming every ray (#83)
D: the stop is a role on one aperture or lens; a design-wide setting makes every fld fill it,
chief ray through its centre. Every ray is aimed (real ray aiming). Rob's choice: if that is
too slow, skip aiming while components move and aim afterwards.
W: with the setting off nothing changes; a typed beam width is physical (a laser, a scan).

### 261128 A field that cannot fill the stop is launched as typed (#83)
D: e.g. where the source is imaged onto the stop. Single rays that cannot get there count as
blocked. Rob agreed.
W: the rest of the design stays usable, and a message can say why.

### 261128 Each redraw's aiming starts from the last solution (#83)
D: `AimMemory` keeps the solved rays and their Jacobians; only a first guess, so results match
aiming afresh. Skipping the aiming during drags is held back unless this proves too slow. Rob
agreed.
W: aimed trace, stop behind all lenses (M-series Mac), 12 lenses x 9 flds, dragging a lens:
96 ms afresh, 47 ms from the last (18 ms unaimed).

### 261130 Beam profile: uniform or Gaussian (#133)
D: design setting, uniform by default. Edge: beam width or filled stop; the 1/e^2 level is the fill factor
(261203, #141). Object points stay uniform (a light guide's do not, 261209). Ray averages, power shares,
PSF, Strehl, wavefront error and both MTFs use it.
W: Rob's choices. Rejected: always Gaussian (camera and telescope light is uniform, Zemax
comparisons); Gaussian only with the mirror (a laser into a stop would stay uniform).
Amended 261224 (Rob): the first scanner on the bench makes the beams Gaussian (`scanners.start_scanning`), as scanners scan a
laser; the user may set uniform again. A part's rated beam (`passing_beam_mm`) is still traced with a sharp-edged beam.

### 261201 Surfaces are spheres, conics or even aspheres, without an r^2 term (#2)
D: `LensSurface` holds a conic constant and even coefficients; a surface with an r^2 term is
refused by the catalogue build, ZMX import and project loading. Rob agreed.
W: OL 0.6.3's paraxial trace ignores the term (fixed in 0.7.0), and RayCrafter's own code takes
1/radius as the vertex curvature, so focal lengths and pupils would be wrong.
Amended 261223 (#144, Rob): a flat base with an r^2 term (Edmund 68105-68156, 24 parts) is read
as a parabola, c = 2 a_1 and k = -1, whose sag c h^2 / 2 is exact at every height
(`prescription.flat_base_as_parabola`); a curved base with one is still refused.

### 261201 Two Optiland asphere workarounds (#2)
D: a ray OL cannot place on an even asphere is dropped (`_CheckedEvenAsphere`); ZMX export writes
the aspheric coefficients itself. Rob agreed. Retired 261222: OL 0.7.0 does both; only
`_QuietEvenAsphere` (no NumPy warning for rays that miss) is left.
W: OL 0.6.3 counts such a ray as transmitted and omits coefficients of 1e-16 or less. Its limit of
100 iterations is kept: at 30 about 1% of real hits were lost.

### 261204 A model glass follows Zemax's formula, with dPgF (#240)
D: `c.model_glass`: n = A + B/lambda + C/lambda^3.5 (um), with A - 1, B, C linear in (nd - 1),
(nd - 1)/Vd and dPgF (nd - 1)/Vd; Zemax's constants found from its index tables. Name gets
` dPgF=..` when not 0. OL's `AbbeMaterial` (Buchdahl) is not used.
W: the form fits Zemax's indices to 1e-15 at 4 to 7 wavelengths for 4 glasses (and the d line of 8
more); the dPgF constants come from one glass. Zemax's n at d is not nd (by 3.5e-6 (nd - 1)).
A model glass is a material name (`MODEL nd=.. Vd=..`, #177): state and files need no new field; a
nearest catalogue glass would silently change the optics.
N: the immersion Partials were not this: RayCrafter's water and diamond are real data, Zemax
gets nd and Vd of them as a model glass. See `files.md` 261204.

### 261202 Custom materials: index + Abbe number at the d or e line (#184, #185)
D: a custom material is a model glass given at the d line (glass data) or the e line (oil data
sheets): `MODEL ne=... Ve=...`. Treated as non-absorbing. Rob's choice.
W: oils quote n_e, V_e. OL's `AbbeMaterialE` does not keep V_e (optiland#1087, fixed, unreleased),
so it is solved for the d-line model with the same e-line numbers (now with Zemax's formula, 261204).
Cauchy entry rejected (rarer).

### 261202 Materials named by RayCrafter take a chosen OL data set (#185)
D: `c.materials.optiland_source` names the data set where OL's pick by name is poor: diamond =
Peter 1923 formula (V_d 55.3); water = Daimon 20 C (#186).
W: OL's defaults are tables whose dispersion is wrong (diamond V_d 65.6, water 73).

### 261202 NA = n sin(theta) in a medium (#186)
D: an object point's NA is in the medium at SP; its cone is asin(NA/n); NA >= n refused. Beam
angles are angles in the medium. Rob's choice.
W: objective specs quote NA so (a water-dipping objective, NA 1.0); OL's `objectNA` agrees.

### 261202 An ideal lens in a medium keeps OL's meaning: f is its power in air (#186)
D: OL's paraxial surface focuses at n' f behind it in a medium, aberration free; kept, no
workaround. Rob agreed.
W: matches a real lens's catalogue f. The plan's "f = focal distance" came from a wrong
measurement (ray slopes read after the image surface, in air).

### 261203 A Gaussian beam's edge is set by a fill factor (#141)
D: `OS.gaussian_fill_factor` F = 1/e^2 diameter over the edge's (default 1, 0.1 to 10); brightness
exp(-2 r^2 / F^2) in edge radii, one setting for the design. Field editor: "fill =" beside the
profile, shown only for Gaussian beams. Rob chose F and its place.
W: the common way to say an objective's back aperture is overfilled. Rejected: truncation ratio
(1/F), edge in SDs (the old constant). ZMX: GFAC 1/F^2; field order still to be confirmed.

### 261203 A beam can be round across itself (#208)
D: `BeamField.round_across_beam` (default False): rays fill D in x and D/cos(angle) in y at SP,
as a laser beam stays round after a mirror. Off: D in SP, as Zemax does. No effect under fill
stop. Galvo imports set it.
W: TWINKLE galvo beams were 1.8% (spot) and 5% (wavefront) low at 8 deg; now spot = Zemax.

### 261203 Pupil coordinates stay at the entrance pupil when the stop is inverted (#212)
D: when the fields fill a stop that is an inverted image of the entrance pupil (a relay before it), (px, py) is aimed at -(px, py) times the stop's radius, so the pupil coordinate keeps its sign at the entrance, as in Zemax. Decided from the aiming's own Jacobian, per axis; no setting.
W: with (px, py) at the stop, the fan of relay_custom_spha came out reversed (+7.488 mm where Zemax has -7.488 mm). Upright stops are untouched (sign +1).
X: the issue's "state the fan's convention and keep the sign" was not needed; one convention (entrance pupil) everywhere.

### 261203 What Zemax's Paraxial surface does, measured (#217)
N: ray bending is n' tan(theta') = n tan(theta) - y / f (f in air), as OL's; RaCr matches it
to 1e-15 in air and (#186) in media. `PARM 2` is the OPD mode (1 is in Rob's own files and in our
export): see `c.ideal_lens_path` in analyses.md for the path. A finite object's rays are not
RaCr's: Zemax aims (px, py) at (px R, py R) on the entrance pupil plane, R = d tan(asin NA),
to 1e-14 (#220).

### 261203 Glasses are Zemax's, by exact name (#216, #213)
D: a glass name means the glass of that exact name in Zemax's catalogues (GCAT order); no nearest-name guess; unknown names refuse the import, naming the glass and surface. Data = Zemax's AGF formula and coefficients (shipped where Optiland lacks or differs). Rob's issue text.
W: Optiland's database matched Zemax to 1e-9 for most glasses, so only B270, K50, BASF2, LASFN8 were off in the evaluation designs; BK7 old names and SF3 were silently other glasses. Rejected: per-design numbers; shipping every catalogue (versions of a maker's catalogue differ, so only names Optiland lacks, and B270 where Zemax's index is known).
N: (261222, #221) Zemax's own indices of the 52 glasses in the evaluation runs equal RaCr's to 2e-16. Every glass taken
from Optiland was compared with Zemax's AGF files: six differed (K-GIR79 by 0.0035) and are now shipped. Not
compared: LZOS (Zemax names them LZ_*, another formula) and NSG (no AGF).

### 261203 A finite object's rays go to the entrance pupil, as Zemax's do (#220)
D: `launch_from_point`: pupil point (px, py) is the ray from the object point to (px R, py R) on the first lens's front plane, R = d tan(asin(NA/n)). Before: direction cosines (NA px, NA py) about the chief ray (even in sin(theta), a round cone). NA still means sin(theta) of the on-axis marginal ray (n times it), as in Zemax's Object Space NA. Rob's choice (1) of #220.
W: Zemax's rays reproduced to 1e-14 mm; ray-by-ray rows of the finite-object designs compared rays that were not the same rays. Weights (#170, `ray_weights`) and spots are in pupil coordinates, so they carry over; nothing in RaCr assumed an even-in-sin cone (checked: `_stop_set_values`, the MTF and wavefront grids, relative illumination fit over the pupil).
N: the lessons' microscope RMS spot (479 -> 478 um) moved with it. A high-NA object's pupil is no longer filled evenly in sin(theta) (the sine condition); NA is still its marginal ray's n sin(theta). Stop elsewhere: Zemax with aiming off uses the paraxial entrance pupil, which for RaCr's unaimed rays is the first lens's front (the stop is there); with real aiming Zemax aims at the real stop, which is what `_Aim` does when the fields fill the stop (#204).

### 261203 Beams tilt in x too (#210)
D: `BeamField.angle_x_deg` and `offset_x_mm` (default 0; project file keys, FORMAT_VERSION 24); the
galvo import keeps each beam's true direction. Slopes are tan(angle) per axis, as Zemax fields.
Rob agreed to the `c.state` change (2026-12-03).
W: the bow of a scan line (x ~ y^2) needs the x component; turning beams into y lost it (up to
1.9 mm on the TWINKLE scan lens). Analyses keep using the angle to the axis where OL's own pupil
is used (ZMX export, Seidel); the field editor only shows the x values, set them with `Bench.set_field`.

### 261203 Beams carry Zemax's vignetting factors; sweeps pivot and interpolate (#222, #224)
D: factors per beam (state, read-only in the window), applied by `vignetted_pupil` in the launch and the
aiming; a sweep interpolates them linearly in the square of the angle and swings a pivoted beam about its
pivot. Rob approved (2026-12-03).
W: US08964096-2 (fields 0, 16, 23 deg): RMS spot against field matches Zemax to 0.1 % from 0 to 9 deg with
angle^2 (linear in the angle: 24 % off; quadratic through the fields: 2 %). Between 11 and 19 deg the
program differ for another reason (a rim where two surfaces touch, rays Optiland loses; #226).

### 261203 A ray that started just beyond a sphere meets it a short way back (#226)
D: sphere and conic lens surfaces get `_ConicNearestVertexPlane` (`c.optic_builder`, listed in `optiland_fix.md`): where the root
nearest the surface's vertex plane lies behind the ray (beyond roundoff) and nearer than OL's pick, take it. Every other ray keeps OL's answer.
W: US08964096-2 lost 9 of 331 rays at 16 deg where the asphere in front of H-LAFL5 reaches 0.06 mm past its vertex plane at the rim: OL
rejects a root with t < 0 and takes the far side of the sphere (110 mm away). Zemax meets the point nearest the vertex plane, forward or back.
Rejected: a tolerance on how far back (an arbitrary number); a patch of OL itself (one place for all workarounds).

### 261226 A steep ray meets a curved image nearest its vertex plane
D: every curved IMG (sphere, conic, asphere, toroid) gets the rule of `c.image_optiland`: where a crossing is nearer the vertex plane
than OL's pick, take it. Other rays keep OL's answer to the bit. Same rule as `image_surface.on_shifted_image`, and as Zemax.
W: beyond 45 deg a ray aimed at the vertex of an IMG curved towards the lens first crosses the half sphere near its equator. OL takes that
one: a 5 mm detector showed 73 % of a cone of NA 0.8 that lands on it whole. Lens faces have an aperture, which OL prefers a crossing inside of.
Rejected: giving the IMG surface the detector's aperture (it would clip the trace; the detector is counted after it).

### 261204 Rim inset 2e-5 -> 1e-7, aiming tolerance 1e-6 -> 1e-8 (#239)
D: `STOP_FILL_FRACTION` 1 - 1e-7 (was 1 - 2e-5); `AIM_TOLERANCE` 1e-8, `WARM_AIM_TOLERANCE` 3e-8, `MIN_AIM_TOLERANCE_MM` 1e-8 mm (were 1e-6, 1e-5, 1e-7). Rays stay moved, not clip-tested.
W: the inset showed as 4 Partial rows against Zemax (AC254 position/slope, apodization_filled_stop slope and F/#: 1.1e-6 slope, 2e-5 F/#). The solver's actual error is ~1e-9 (Broyden is superlinear), far below its tolerance, so the tolerance can be tightened at no measurable cost (same solver trace counts on AC254 and apodization_filled_stop).
Rejected: clipping with a tolerance (a custom Optiland aperture on every surface, and rays outside the stop would pass); aiming at exactly 1.0 (with the old 1e-6 tolerance some rim rays land outside by ~1e-9 and are blocked: 14 of 127 rays on AC254 at 3 deg). `test_rim_inset` checks inset > 2 x tolerance.

### 261204 A chief-ray search that ends short is restarted from a ray that reaches the stop (#223 worker)
D: `_Aim.find_chiefs` runs the chief rays that the first search did not reach again from `_reaching_start`
(`_aim_chiefs_again`), not only those whose first guess was blocked. Fields the stop cannot be filled for stay unaimable.
W: US005899585 gave "The field cannot fill the stop" (NaN spot and wavefront) at 21.0 to 21.45 deg of a sweep: the offset 0 got
through, but a lens rim makes the stop position fall 27 mm per mm of offset there (the true slope is +2), so Newton walked
into the blocked side and stopped at 0.1 mm; the chief ray is at -10.0 mm. Scan start found it first time.

### 261206 A chief ray that reaches the stop but is blocked behind it is searched for again (#242)
D: `find_chiefs` runs `_aim_chiefs_again` also for a chief ray that was searched for from the scan (first guess blocked) and is
solved but does not reach the image (`_gets_through`); that run's scan prefers rays that reach the image. The retry's result
replaces the first only if it is solved and gets through (or the first did not reach the stop). Fields aimed from their own
offset are not checked and the first scan does not trace the whole system: on the fast path, checking every field's chief ray
and every scan ray doubled `find_chiefs` (US005899585: 13 -> 27 ms; now 15 ms). Real-ray test: LA1951-A spherical aberration.
W: US005899585 at 36.4 deg, 486 nm gave NaN spot and wavefront (neighbours finite): the first guess is blocked, the scan took the
sample nearest the stop's centre, a one-sample sliver of offsets (-43.5 mm) that reaches the stop and is blocked behind it, and Newton
solved there. The chief ray is at -19.3 mm, in the wide range that gets through (RMS 0.1158 mm, between 0.1114 and 0.1189 at 36.2, 36.6).
N: a chief ray blocked behind the stop at every offset keeps its first result (test).

### 261204 A stop behind the evaluation plane aims the rays (#245)
N: logged in bench.md ("A stop behind the evaluation plane still sets the pupil").

### 261204 Build errors are applied in core, never held by the bench (#252)
D: decentre, tilt and wedge of a lens are applied when the OL system is built (`c.optic_builder` ->
`c.perturbation.misalign`), from a copy of the design made by `perturbed`; not shown in the GUI.
W: the issue: needed only for tolerancing; RaCr builds only centred surfaces, OL supports moved ones.

### 261204 How build errors move a lens (#252)
D: misalignments travel with a copy of the design (`PerturbedState`, an OS subclass), not a context
or a `build_optic` argument. Tilt turns the lens about mid-thickness on the axis; wedge turns the
back surface about its vertex. A focal-length error scales every radius (conics, aspheres kept).
Gap and centre-thickness errors move every element behind, and the IP, before refocus.
W: Rob delegated the choice (261204). A copy keeps the bench free of build errors and caches
correct; mid-thickness is how a lens rocks in its seat; wedge = the vendor's centration figure.

### 261206 A black box clips at its vendor file's stop (#294)
D: a packaged box carries its vendor file's stop radius on its input plane in committed code, `l.whitebox.BOX_INPUT_STOP_MM` (Cousa 10 mm; LSM04-BB, LSM54-850 and SL50-2P2 have none: their stop is the entrance pupil of an EPD of 4, 6 and 4 mm, no clear aperture), put on `Surrogate.input_stop_radius_mm` by `whitebox.surrogate`; `BlackBoxInteraction` stops rays beyond it on the input plane (`i` = 0, as an aperture), so they count in vignetting, footprint, spot, wavefront and the box's transmission share. Drawn as two blades on the input plane (`element_drawing.lens_outline`; the plane is 1 mm behind the Cousa's front), and in the part's details ("input stop Ø20 mm"), `ElementInfo.input_stop_diameter_mm` and `get_design`. No file format change (derived from the part number); the surrogates are not regenerated.
W: Rob (2026-12-06, #294 option 1): "We must clip, yes." The Cousa's stop is also its pupil (Float By Stop Size); its surrogate was fitted with the stop widened to 13 mm, so only the box's own clipping from r about 10.4 mm was there, and Zemax stopped 19 of 331 rays (5.74 %) of the 7.5 deg beam of `cousa_with_achromat_scan_engine` that RayCrafter passed. Now 19 of 331, farthest ray 10.109 mm, as Zemax.
N: the radius is 9.99999999996 mm in the file, held as 10. A ray between the stop and the box's own limit has no definition in a fit made without the stop: with the stop it is stopped either way. The evaluation's Cousa-alone design (beam 19.99999999993 mm, the stop's own diameter) loses nothing in its Zemax-run fields (0 stopped); only its own-field sweep stops the rim from 1.5 deg (a swung beam is not centred on the stop), and its rows stay Match. Held as 10, not 9.99999999996: the beam's edge rays sit 4e-11 mm inside the stop, so the exact value would put them on a knife edge.

### 261206 Vignetting factors in a sweep: a design's own beams at either sign get their own (#234)
D: `vignetting_at_angle` builds its table per side of the axis (`_factors_by_angle`): beams on the query's side as they are, beams on the other side mirrored (`_mirrored`: the decentre along the axis the beam leans in most, and VAN, reversed), a side's own beam winning at the same angle; on-axis beams count for both.
W: the table was keyed by the unsigned angle and held the factors as they are, but the query mirrored for a negative angle, so a design whose beams are at negative angles got VDY and VAN reversed at its own angles (and the first of two mirrored beams won). Now `vignetting_at_angle(state, chief_ray_angle_deg(state, f)) == f.vignetting` for every beam.
N: US08964096-2 (beams at +16 and +23 deg) is unchanged. No Zemax run: a design with beams at negative y would show it (none in the evaluation yet). A beam leaning obliquely is mirrored along its larger axis only (approximation).

### 261206 The colour rule follows the fields until both angle and wavelength vary (#284)
D: `OS.colour_rule_automatic` (True for a new design, an import and an example that does not choose its
colours): `c.field_colours.update_automatic_rule` is called after every field edit (one decorator on the
OM wrappers `add_field` `remove_fields` `set_field_value` `set_field_wavelengths` `set_finite_object`, and on the
ZMX import and example loading, `start_automatic_rule`). One wavelength + several angles/positions: angle;
otherwise wavelength. Several of both: wavelength, and the flag goes off for good (Rob: "If the user starts to
add wavelengths then it should switch to colour coding by wavelength"; also independent of the order a
script sets values in); an import or example with several of both keeps its own rule, flag off. Choosing a rule or a field colour
turns it off; `set_colour_rule("auto")` (window: "Automatic") turns it on and re-evaluates (re-latching if both
vary). Project file v29 stores it; files before v29 open with it off, so nothing changes.
W: Rob (#284, 261206): with both varying no rule is meaningful, so stop switching. Rejected: evaluating inside
`field_colours()` (a getter must not edit); a new `ColourRule` member (auto is a mode, the rule in force
is still needed for drawing).

### 261206 Every angle at every chosen wavelength: one operation (#137)
D: `OM.set_field_wavelengths(list)` (`c.fields.set_wavelengths`): positions = flds equal but for wavelength and colour, in first-seen order; each becomes one fld per wavelength (a kept wavelength keeps its fld and colour, a new one copies the position's first fld). Dropped wavelengths drop their flds. Window: "λ" button beside +/- (comma-separated nm), Bench `set_field_wavelengths`, MCP tool of the same name. One model call = one undo step. With the scan mirror on it re-makes the scan's beams at those wavelengths, so the mirror no longer needs switching off to add one.
W: simplest consistent option: one list operation rather than a second list in the state (fields stay a flat list; files, ZMX and analyses unchanged). Rejected: separate angle and wavelength lists in OS (a state, file-format and ZMX change for no new capability).

### 261206 A black box can be turned round: traced backwards by the inverse of its surrogate (#299)
D: `PlacedLens.flipped` on a box means the light meets its output plane first. `BlackBoxInteraction(reverse=True)` finds the input-plane ray whose forward image is the arriving ray reversed (`c.black_box_inverse`, Newton on the fitted polynomials) and emits it reversed, with the forward optical path; stopped (intensity 0, carried on, never NaN) where there is no solution in the fitted domain, the clipping blocks it or it is beyond the input stop. Saved as `flipped` on a black box element. ZMX export, Seidel, transmission and STEP still refuse a box, turned or not.
W: a lossless lens is reciprocal, so no new Zemax data is needed (the fit is not changed). Cousa reversed at 920 nm, points on axis and 1.5 mm off, NA 0.1: wavefront RMS 0.002 and 0.009 waves, off axis leaving at 4.309 deg against atan(h/f) 4.287 (the lens's own 0.5 % distortion: the forward trace of that beam focuses at 1.4994 mm), 100 mm lens spots 0.4 and 1.8 um. Rejected: fitting a second, backwards polynomial (more Zemax runs, the same information).
X: the #266 rule "a box cannot be turned round" (`assemblies.BLACK_BOX_TURN_REASON`, now removed).
### 261206 A surrogate in wavelength bands that may meet: Cousa 405-1300 nm (#299)
D: `c.black_box` reads format version 2 (`interpolation.bands`: per band `um` [low, high] and `powers`). `Surrogate.at` interpolates a wavelength from the file's wavelengths of the band that holds it, with that band's powers, and refuses one outside every band or in a gap between bands, naming the ranges; `check_black_box_wavelengths` (placement, fields) says the same; `group_delay_dispersion_fs2` fits each band's path with its own powers (NaN in a gap), the GDD spectrum leaves a gap out (`Surrogate.covers`). `Band`s may meet at one wavelength (the reader refuses only a real overlap): `band_holding` gives the lower band at the shared one (a wavelength of the file itself, so `at` returns its entry), `group_delay_dispersion_fs2` gives it to the lower band only, `wavelength_bands_um`/`range_text` join bands that meet ("from 405 to 1300 nm"), `whitebox._gaps_nm` lists only real gaps. Cousa: visible 0.405-0.78 um (11 powers) and infrared 0.78-1.30 (8), order 11, domain 13 mm and 7 deg (drawn 43.3 mm wide). The three Thorlabs records are byte for byte as before.
W: eight powers follow Cousa's visible only to 0.15 waves (one band) or 0.035 (visible band, usual powers), 0.0009 with 11, so the fit chose two bands, and a version-1 reader would interpolate across bands, so the file is version 2. Rob would not release v0.0.11 with 780-800 nm refused, so the infrared band starts at the visible run's 0.78 um (same samples): 0.80 um left out and interpolated from 0.78 and 0.8155 um is off 2.2e-7 mm and 0.0004 waves (limits 1e-4, 0.01); the two bands differ by 2e-9 mm and 1.3e-6 waves at 0.78 um; EFL and GDD are smooth through 780 nm. More bridging samples gave no better fit. The catalogue's listed focal length is at the file's middle wavelength, 0.80 um (20.004 mm). Transmission (0.86, 800-1300 nm): in the visible it says "outside its range".
### 261207 A box turned round is traced from an approximate inverse (#302)
D: `solve_input_ray` starts from `approximate_inverse` (fitted once per wavelength to the rays the box lets through) and polishes with its own correction, exact-Jacobian Newton only as a fallback; rays that start outside the domain, blocked, or far off are given up without iterating. Polynomials are evaluated in chunks (`polynomial_values`). The gap optimiser gives a lost-light gap a finite merit (`LOST_LIGHT_MERIT`), not inf, which made Brent warn.
W: Rob (261207): "With the Cousa backwards the bench becomes insanely slow", "30 s to collimate". Points at the reversed Cousa (0 and 2 mm, 510 and 920 nm): window slow path 842 -> 109 ms, every tab 112 s -> 1.8 s (vignetting 102 s -> 0.5 s), collimate 51-64 s -> 0.7 s; the mirrored forward bench 90 -> 68 ms, 1.1 -> 0.9 s. Reversed is 1.5-1.8x forwards (panels, slow path); vignetting of points ~2x the same bench unflipped. Rejected: Newton from the paraxial start with central differences (#299: ~30 evaluations a ray, most for rays with no solution); exact Newton from the fitted start (7x the forward map); a fit including blocked rays (folds at 405-510 nm: error 1.3 of the domain, against 1e-8).
### 261208 Tissue phantom: exit plane = SP, coverslip as a window (2p_tissue_phantom #38)
D: the tissue's top is the SP, or the front of a window within `COVERSLIP_GAP_MM` of it (the coverslip), whose SP gap
is then the tissue; without one the SP gap is the medium above the tissue. No new element kind: the coverslip is an
ordinary window and the tissue an SP-gap medium, so the sequential optics are unchanged (rules above).
W: plan §WP8; the convention was set in WP2/WP3 (bench.md 261208, analyses.md `c.scattered_collection`). Docs worker.

### 261208 A phantom without a coverslip
D: Rob 261208: support phantoms without a coverslip. Agent's choices, open to change: the tissue top is then the SP and
the SP gap's medium (immersion or air) is the one flat layer the light leaves into (Fresnel, TIR into air in Stage A,
Snell in Stage B, as under a coverslip with no glass); the SP gap is the tissue only while it holds the medium
`set_tissue_phantom` put there (`OS.source_gap_tissue`), so index-matched or water-like immersions run.
W: the stack code already covers zero glass layers (test: same arrivals as a 1 nm coverslip of the medium above).

### 261208 Paraxial lens with aberrations: a thin lens plus five Seidel terms (#323)
D: a paraxial lens may carry `LensAberrations` (W040..W311, um of OPD, + full field): OL's thin lens, then each ray turned by -grad W / n' in direction cosines and given -W of path (Welford/Zemax signs, as `c.seidel`). rho = r / semi-aperture, H from the light's field (next entry), both as vectors. Kept in um, shown in waves at the selected field's wavelength. Seidel gives it its dialled terms through the paraxial rays (`seidel_terms_mm`); its thin lens adds none (it images every plane perfectly in OL).
W: Rob asked (#323) for sliders for the five Seidels on a paraxial lens, for teaching. Direction cosines, not slopes, so rays stay normal to the wavefront the OPD analyses see (transverse = -f grad W only to first order: 2 % at f/10, 4 deg). um rather than waves: a fixed element, like glass. Seidel analytic rather than refused: its read-back is the teaching point, and a fit of LA1509-A's own five terms traces LA1509-A's fans to 3 %. A plain paraxial lens has a row of zeros since #232 (analyses log).

### 261208 A paraxial lens with aberrations takes H from the light's field, not each ray's angle (#323)
D: t = (slope - c (x, y)) / tan(full field), c = u_m / y_m of the axial beam arriving at the lens (selected field; beams: their vergence about their centre; object points: from the axial point; 0 where it focuses on the lens). So H is the angle of the light seen from the lens's centre: a collimated beam's angle, or that of the point it comes from or converges on; the axial beam has H = 0 and all rays of a field share H. Same as splitting each ray into the chief and marginal rays (y = H ybar + rho' y_m, u = H ubar + rho' u_m), scaled so the full field keeps its meaning. rho stays r / semi-aperture (stop-shift mixing kept, Rob's teaching point). c is set on every build (`set_arriving_vergences`, before `misalign`: OL's paraxial trace is centred), so moves, f changes, fields and tolerance errors of lens and spacing are seen. `seidel_terms_mm` uses the same field (ubar - u hbar / h). Collimated light: c = 0, the trace is the old one to the bit.
W: behind a powered lens H picked up the convergence y u_m / y_m, even on axis, so opposite terms did not cancel (f = 200 with +1 wave, f = 1e6 with -1 in contact behind, 0/1.5/3 deg: W131 0.18, W222/W220 0.5, W311 1.1-1.5 waves RMS left; now <= 0.0002). 10 mm apart: W222/W220/W311 cancel (H rho is the Lagrange invariant), W040 leaves 1 - 0.95^4 (0.015 waves), W131 0.01. LA1509-A filling, to 1 deg, corrector 1 mm behind with its negated Seidel W scaled to the corrector's rim and field: 1.02-1.04 -> 0.004-0.017 waves (was 2.8-3.1 before the fix); AC254-100-A at 12 mm to 3 deg 0.38 -> 0.003, but filling it 0.069 -> 0.109 on axis (third order balanced against fifth). Seidel row behind LA1509-A vs traced W: 1.4-4.6 %.

### 261208 Fit the beams to the aberrated lens (#323)
D: `fit_beams_to_lens` (the panel's "Fill this lens", its own undo step; `fill=True` of `Bench.add_aberrated_lens` / `set_lens_aberrations` and the agent tools, default False; ticking, placing or editing never fit, gui.md 261208) makes the lens the stop, has the fields fill all of it and sets its full field to the largest field's angle there (the light's field, `paraxial_field_slope`, as the trace's H; at the stop the chief ray's; Seidel's own largest field, 10 deg, when every field is on the axis). Nothing is locked; `seidel.scale_note` says how the sums read the terms once the beams are changed. A given `full_field_deg` is kept.
W: Rob: fit the beam to the lens, not the lens to the beam; reuse the stop machinery, which also handles optics in front. The full field is the arrival angle after that optics (a test puts a paraxial lens behind LA1509-A and reads its row back as 1.000). Rejected: keeping the full field when every field is on the axis (Rob's first wording): it kept 5 deg and the Seidel card (largest field then 10 deg) read W131, W222 ... as 2x. N: `stop_fill_fraction` below 1 is not seen by Seidel's pupil (`optic_builder._set_pupil` uses the stop's whole radius), so the note does not report it.

### 261209 A light guide is a disc of object points with a cone each, Gaussian by default (#330)
D: `OS.light_guide` (core diameter, NA) makes the flds: object points at the core's centre and rim (+-r in y) x every wavelength, each with the guide's NA and its cone along the axis (chief ray parallel to it, object-space telecentric; a fibre's face sends each point's light about its normal; other object points are aimed at the first lens's centre, as Zemax aims them); the beam profile (Gaussian by default, fill factor against the cone's edge) weighs their rays across the pupil. Light delivered samples the core by area and each point's cone about the axis with `emission_weights` (cos(theta) x Gaussian in sin(theta) / NA: even radiance within the NA, as a multimode fibre's nearly is). New guide 0.2 mm, NA 0.22. Project format 33.
W: Rob (#330): an extended source, so the core images as a disc (he chose it over a diverging Gaussian beam, which is one virtual point with no etendue). Reuses object points, so every analysis works unchanged. Left out: drawn rays and image analyses weigh across the pupil plane (Zemax's object point; tan theta), light delivered in the direction sine: cos^4 apart, 2 % at NA 0.22, 15 % at 0.39 at the edge; a guide off the axis or not round.

### 261209 A light guide is a source of its own, not a set of fields (Rob)
D: switching a guide on keeps the user's light aside (`LightGuide.light_before`: fields, selection, profile, SP z and lock; format 35; a `scan_mirror_enabled` key in an old file is ignored) and switching it off puts it back as it was. The window shows the guide (sliders, `FibreSketch`, its wavelengths in the list's place), never its points as fields. The analyses of one fld do not apply (`light_guide.NOT_FOR_LIGHT_GUIDE`, Rob: "does not apply for now"); the spot is the image of the whole core (`c.light_guide_image`). Several wavelengths, set with "λ" (Rob wrote "wavelength(s)"; assumed, not asked).
W: Rob: "The user has selected a fibre ... It is its own thing", independent of beams and object points. The guide's points stay as `OS.fields` internally (tracing, drawing, light delivered and ZMX export need nothing new) rather than being made at trace time: every analysis reads `OS.fields`, so that would have touched ~40 modules. Rejected: reporting field analyses at the core's centre and edge (Rob chose "does not apply").

### 261209 Switching a guide off fits the light put back to the design now; the guide's NA stands (review)
D: `clear_light_guide` restores the user's `fields_fill_stop` only with a stop, and if the kept object points' NA is not below the SP medium's index now, leaves the guide's centre points (picked over clamping the NA: the same fallback as a guide with nothing kept). Fill-the-stop under a guide: refused, never switched on automatically, `filled_stop` None.
W: pre-release review: each case saved a design that would not reopen, or filling the stop overrode the guide's NA. Logged, not asked (routine choice).

### 261214 The datasheet objective (#355)
D: `objective` is a `PlacedLens` with an `AplanaticObjective` payload; OL gets a sphere surface (radius -n f) with our interaction model. Sine mapping, plane-wave path (Debye), 2 f NA back aperture at f behind the principal plane.
X: ideal thin lens with tan mapping (wrong off axis); a real lens prescription (no data; datasheet-only).
W: infinite conjugate only, no flip, never the stop, no ZMX (a paraxial lens would change the rays), Seidel refused; the front aperture of a field limit is calibrated to a measured fall-off, not independent; refractive only (no dispersion, loss, apodisation, polarisation); a warning when the gap in front is not the immersion medium.
W (review of #355, known limits): elements can still be placed inside the drawn objective body (placement treats it as a flat disc at its principal plane); `set_objective` does not move the source plane; with an image index n' != 1 and the default pupil distance the NA cone slides across the back aperture. Its back aperture is the stop of the stop-filling analyses: bench log, 261222 (#361).

### 261213 A catalogue lens's model glass is read from its file text (#144)
D: `prescription_from_zmx_text` names each `GLAS ___BLANK` by its numbers (OL's nameless `AbbeMaterial`
is not Zemax's formula, and was read as air). See `catalog.md` 261213.

### 261213 More of Zemax's catalogues shipped: LightPath, Corning, Heraeus, Vital, birefringent (#144)
D: glass data from Zemax's AGF files for LIGHTPATH (moulding glasses D-ZK3M, ECO550, BD2, ...),
CORNING (C79-80), HERAEUS (INFRASIL), VITAL and BIREFRINGENT (AL2O3 = ordinary index), and the
rest of INFRARED (ZNS_IR, GAAS, GERMANIUM, ...; existing entries unchanged). Herzberger (AGF 3),
Conrady (5) and Sellmeier 4 (9) are converted to refractiveindex.info formulas 7, 5 and 2 (same algebra). New catalogues go last in
`DEFAULT_CATALOGUES`: no name known before resolves differently (checked over all 3299 AGF names).
W: Rob (2026-12-13), to offer the catalogue lenses made of them. Crystals as their ordinary index,
as Zemax does on a surface that is not birefringent.

### 261215 Scanning mirrors part way along the path; scan positions are fields (#375)
D: (Rob, 2026-12-15) a scanner is a flat fold mirror that turns in its plane of incidence
(`PlacedMirror.scan`), traced unfolded: per ray, reflect at the turned face, then mirror through the
face at rest (`c.scanner_optiland`). Each fld = input light + every scanner's optical angle (as #79);
defaults 3 angles, +-5 deg, pivot on the face; at most 11 angles and 100 flds. 2+ scanners: a design
setting, corners always: lines and corners, lines and outline (default), grid. Drawn at rest. Not with
#79's mirror or a light guide (the light before is a laser); no ZMX yet.
W: stays on the straight path (#60). Stage 0 (issue comment): exact against a vector reflection, 2.4 ms
per scan position against 14.6 ms per rebuild; per-ray angles keep joined traces (21 flds: 5.1 ms with,
5.2 ms at rest). Angles are a tuple in path order, not keyed by element id: ids are not saved, so
reloaded designs would never equal (named designs, history).

### 261215 Analyses against scan angle: the sweeps turn the first scanner (#375, #136)
D: (Rob, 2026-12-15: field sweep, distortion, field curvature, beam crossing, vignetting, #136 walk
in this branch) a scanned fld's field angle is the first scanner's optical angle; every sweep turns
that scanner, the others kept (`fields.swung_to_angle`). Distortion of 2 scanners is over the scan
square of their angles with ideal f tan(a) d1 + f tan(b) d2, so a galvo pair's pincushion shows.
X: an angle per scanner on every plot (a choice of scanner per sweep): later, if wanted.
W: one place changes every sweep; checked against the equivalent tilted-beam design. Image
simulation and star pictures refused: they image a whole scene, a scanned beam comes from one direction.
N: 261222 (#388) Seidel behind a lens: the scanned beam's chief ray by the stop-shift formulas, the
fast scanner as the stop; rows in front of it have S1 and CL only.

### 261216 File sizes after the obstruction (#374)
N: see log/files.md "Files over the ~1000-line limit that grew with the obstruction".

### 261216 Cylindrical and rectangular lenses turn by 0 or 90 deg only (#403)
D: `PlacedLens.rotation_deg` is 0 or 90 (`cylinders.checked_rotation_deg`; any multiple of 90 kept as
one of them, else refused, in files too). x and y then never mix: each section is a system of
revolution with exact EFL, BFL, magnification and f-number (`c.cylinder_focus`). Rob, 261216.
W: any other angle couples x and y (two cylinders at 45/135 deg: paraxial BFL 28.5 against 20.1 mm
real), needing a 4x4 paraxial matrix and ZMX coordinate breaks; the arbitrary-angle code was removed.

### 261216 A curved mirror in a medium: paraxial f divided by n (#382)
D: the unfolded mirror's thin paraxial element gets f/n (`mirror_optiland`, n of the medium in front at
the build's wavelength): OL's paraxial surface bends by u' = (n u - y/f)/n', while reflection gives
u + 2yc whatever the index. Equal to OL's own folded mirror in water to 1e-9. Rob, 261216.
N: n at one wavelength: in a dispersing medium the paraxial focus at other wavelengths is off by the
index ratio (0.4 % in water); real rays are exact.

### 261216 Aiming starts from a fitted map of the field's last aiming (speed)
D: (Rob agreed to the speed fixes, 261216) each fld's solved aiming is fitted by a polynomial in stop
position (`c.aim_maps`, degree <= 5, 2 rays a term) and kept in `AimMemory`; the next aiming of the
fld, at any pupil points (a redraw, a cut spot's probes), starts from it; a ray a map's start leaves
off target (a map of a system since changed a lot: undo, typed value) is aimed again from the linear
start, so no ray is lost that it would find. Chief rays are reused only on the very same Optiland
system. Answers unchanged: the solve still runs to its tolerance.
W: the linear start missed by ~0.5 mm in a 27-surface objective (8 traces a solve); from the map,
~0.002 mm (3-4). Cut spots re-solved their chief rays per probe. A design with such an objective:
drag frame 274 -> 186 ms, settling after a fld deleted 8.1 -> 4.4 s (with availability tracing the
selected fld's wavefront once, and its spot taken from the redraw).

### 261216 Tilted flat plates follow the hardware (#425)
D: (Rob, 261216) a tilted plate (`PlacedLens.tilt_x_deg`, `tilt_y_deg`, `c.plate_tilt`) turns about its
centre, as in a cube or holder, and the elements behind stay on the axis: only the light is shifted
(`plate_shift_mm`) and aberrated. Flat plates only.
X: Zemax's convention (tilt about the front vertex, axis carried on through the tilted back vertex,
everything behind `t sin(i)` to the side): the same light, but it puts the parts behind where no
lens tube would. Documented, not modelled.
W: checked against the shift formula and Coddington's astigmatism of a converging beam (1 %).
D: a plate tilts about x or about y, not both: a dichroic or tilted filter does, and a ZMX file of a
turn about both needs a break's order flag (`PARM 6`), which Optiland's reader does not follow as
Zemax does (its trace of such a file differed by 0.03 % in spot size). Paraxial analyses take the
plate untilted (it has no power); Optiland's `ParaxialDomainWarning` saying so is silenced in
`c.plate_tilt` and in pytest's settings.
D: ZMX export writes a tilted plate as breaks round it that turn it about the bench's planes and bring
the axis back (`c.zmx_plate_export`), so a file holds the hardware; it reads back exactly.
D: (Rob, 261216) the side view draws a plate tilted about y (across the view) as its cut through the
centre, with the halves of its rims nearer the viewer solid and the far halves faint and dashed
(`plate_section`), so which way it leans shows; tilted about x it is a slanted slab.
D: (Rob, 261216) neighbours keep clear of a tilted plate's rim, not just its vertices: the rim's reach
(`rim_reach_mm`) counts in the gap rules (`c.gaps`), and a tilt whose rim would reach a neighbour is
refused. A 32 mm plate at 45 deg reaches ~11 mm further each side than its thickness.

### 261216 An OAP used as the stop is a disc across the path at P (#406)
D: (Rob agreed, 261216) the stop of an OAP is a disc across the path at P, centred on the axis
(`c.off_axis_parabola.stop_radius_mm`): a focusing one's is the mirror's circle; a collimating one's
the smallest disc about the axis holding the rim seen from the focus, so the whole face is lit and
the rim cuts some rays (~28% on axis at 90 deg). Aimed in that plane (`_Aim.stop_is_plane`).
W: it is what a Zemax file holds (a flat STOP surface at P, filled by real aiming), so files round-trip
exactly; the mirror's circle would leave part of a collimating face unlit, a non-round stop is not
something Zemax's aiming fills. The disc assumes light from the focus (focusing: from infinity).

### 261216 The OAP paper's Fig. 5 verdicts do not hold for light along the axis (#367)
D: tests pin that a paraboloid focuses a collimated beam along its parent axis perfectly, so the
paper's "RFL > 15 beam diameters" rule (Fig. 5) is not RayCrafter's; its Fig. 6 rule (RFL > 25 D,
light from the focus) is. Fig. 5's spots are consistent with its 2 m point source. Rob, 261216.

### 261216 A cylinder design's exit pupil and reference sphere are the y-z section's (#400)
D: (Rob, 261216) the wavefront of a design with a cylindrical lens is referred to the usual sphere
(centred on the chief ray's image), its radius the y-z section's exit pupil distance, as Zemax's
paraxial data (its trace is in y-z). RMS = Zemax's to 2e-5 on cylinder_pcx and crossed_pair.
W: a per-section pupil is #404; an astigmatic design then just shows its astigmatism, as in Zemax.

### 261216 With cylinders the pupil is laid on the reference sphere; a line focus is an image (#400)
D: (Rob, 261216) for designs with a cylindrical lens only, `PupilWave.cosine_l/m` are the wavelets'
cosines on the reference sphere (`laid_on_sphere`; the rays' own where the sphere is a plane), and
a light narrowed across one direction is an image (`cylinder_wavefront.narrowest_ratio`). Autofocus
on the wavefront is allowed with cylinders.
W: behind a lone cylinder every ray has one x cosine, so the pupil had no width; for all designs it
would change existing numbers by ~1% out of focus.

### 261216 With cylinders the MTF is checked frequency by frequency (#400, #440)
D: (Rob, 261216) with a cylindrical lens the MTF puts the quadratic part of the phase back exactly
(`QuadraticPart`) and stops each curve (NaN, a note) at the first frequency whose product's phase
is not resolved (`resolved_shift_count`), instead of refusing it all (`is_resolved`).
W: at a line focus the unfocused section has hundreds of waves; the focused one's MTF is exact.
N: cylinder-only for now; #440 considers it for every design.

### 261216 With cylinders, no diffraction image below a Fresnel number of 10 (#400)
D: (Rob, 261216) with a cylindrical lens, the PSF, MTF and Strehl ratio are refused when a
section's Fresnel number seen from the image (a theta / lambda) is below `MIN_FRESNEL_NUMBER` = 10
(`NOT_FOCUSED_REASON`); encircled energy is then geometric only. RMS wavefront and fans are given.
W: a section whose light reaches the image nearly parallel (e.g. telecentric, exit pupil at
infinity) has no diffraction image the Debye sum can describe; normal cylinder designs are at 170+.
N: image simulation stays refused for cylinders; Rob, 261216: not needed.

### 261219 Drag frames give up sooner on rays that will not aim (#447)
D: (Rob, 261219, option B) the pupil probes of the drag route (`spots.quickly_refit_spots` -> `pupil_fit.trace_fitted`)
aim with `aiming.WHILE_DRAGGING`: at most 12 steps a ray (`MAX_STEPS` is 30) and no second aiming from the linear start
of a ray a remembered map's start left off target. The exact pass on release is unchanged (`aiming.EXACT`).
W: a filled stop's beam heavily cut by the system has many hopeless probes, each using every step twice (~1.9 s a frame on
the Nikon CFI75 LWD 16XW). Checked: same rays through and light share on that and both Olympus objectives (0 % lost).
Rejected: a global switch; capping the exact pass too.

### 261221 A laser on a scanner is cut by the face (as #79's scan mirror did)
D: (Rob, 261221) `scanners.face_window`: with a scanner, a beam's rays are launched across the first scanner's face as the beam
sees it (across: half width; along: half length x cos(incidence + a/2), as #79), not across the typed width with the face
blocking the rest. A face with corners is launched over an ellipse that holds its lit part; the trace clips it, and rays
beside it weigh 0 (#507; rejected: mapping the pupil onto the outline, as the wavefront grids assume an even pupil). For a Gaussian beam the typed width is its 1/e^2 diameter, rays go out to the face or to 1.5 radii (1.1 % as
bright), and the weights are exp(-2 r^2) in those radii: the design's fill factor F and edge do not apply (its box is greyed,
Rob 261231). An elliptical face that the turn about its pivot has moved off the beam's centre has an outline of its own, as a
face with corners has: rays launched round the centre missed it on one side (half rings in the footprint). The scanner page's
"Fill" is that width over the scanner's width (100 % puts the edge at 13.5 %; Rob wants 10-15 %).
W: 0.1.0's scan mirror showed same-height rays of beams at different angles crossing at different z (622-669 mm on the Plossl +
ACT508 design), because its beam width followed the face seen; the scanners (#375) launched a fixed width and drew 1 z. Checked:
the crossings equal the old mirror's (test_scanner_fill). A uniform beam is cut the same way.
N: the ZMX export of a Gaussian beam on a scanner writes ENPD 1.5 x the 1/e^2 width and GFAC 2.25 (not the fill factor), so Zemax's rays go as far as ours and the face cuts them (`zmx_export.set_entrance_pupil_diameter`).
X: none. N: the share of power the face passes is `scanners.face_power_share` (#492): the true Gaussian (or uniform beam) on the
face as seen at each angle, not cut at 1.5 radii; the back-aperture power plot multiplies it in. Checked against the old launch
(rays to 1.5 radii, the face clipping them in the trace) within 1 %. The launch takes a rectangular face as the ellipse inside
it, so its corners' light is not traced (the power share counts it). The rays are launched across the 1st face only; a later
scanner (the 2nd of a pair, met off its centre and at its own angle) clips them in the trace, and the power plot's "off the
scanners" counts that from the trace (#493; the old launch agrees within 1 % on a GVS002, whose 2nd mirror is seen narrower).
Where the beam's width at the face is not its typed width (vergence, a lens before the scanner, an offset from an old
file) it is launched as typed, out to 1.5 of its 1/e^2 radii, and the faces clip it in the trace (#494, Rob 261221): the typed
width is a Gaussian's 1/e^2 diameter in every case. W: a window there needs the beam's width at the face, a trace on every
launch (the fast path). X: the cost is rays: at a fill of 150 % about 60 % of them reach past the face, at 300 % about 20 %.
With fields filling the stop the stop sets the beam, as without scanners, and the faces clip it in the trace.

### 261222 The source-plane scan mirror is removed (#482)
D: (Rob, 261220) `c.scan_mirror`, `ScanMirror`, `OS.scan_mirror`, `LightBeforeGuide.scan_mirror_enabled`, `set_scan_mirror` (OM, `Bench`, MCP, `get_design["scan_mirror"]`), its drawings (side view, folded, 3D, SVG, report) and
tests are gone: a scanning mirror on the bench (#375, #451) does what it did, from the front of the bench. An old file with a
`scan_mirror` key loads (`project_file.LEGACY_DESIGN_KEYS`, no format bump): the key is dropped, with a project note if the mirror was
on, and its beams stay as ordinary beams. `update_scan_mirror_files.py` (a one-off, not in the repo) turned the examples into a scanner at z = 1 mm.
W: checked on three designs (scanner_off_focus, thor_cousa_scan, Scan_engine_with_nikon16x) with a front scanner of the same face and
beam: spots, power shares, telecentricity, distortion and field curvature equal; an underfilled laser's power share is 0.95-0.98 (the
Gaussian tail is cut by the face, not at the laser's 1/e^2 radius). Dropped, not moved: relative illumination with the mirror's face as the aperture and teaching overlays drawn from
the mirror (#134; both now have a rule for scans: analyses log, 261222 #502); the underfilled-laser mode (#208).

### 261225 Black boxes report use outside the fitted range (#575)
D: a box used beyond its fit is said first on the status line, by name, limit and numbers ("SL50-2P2 field 14.1° > fit 13.8°"),
in full in the tooltip, report and summary; light beyond the vendor file's range but inside the fit is "extrapolated", apart from
"outside the fit". The share is of light (pupil area x intensity), not of rays. Vendor field range kept in `whitebox.BOX_VENDOR_FIELD_DEG` (SL50-2P2 only).
W: the hexapolar 127 rays crowd the centre, so a loss at the beam's edge (TL200-2P2, 6-12 %) read as nothing or as a few rays; a
31 x 31 area-even grid finds it. The bench black_box_scan_system: corners (+-10, +-10) give "SL50-2P2 field 14.1° > fit 13.8°". A turned-round
box has no numbers (approximate inverse start). Vendor ranges of the other boxes are open: not recorded in the packaged fits.

### 261226 Rays are aimed at the stop in compiled code (evaluation#318 Job 32)
D: `c.compiled_trace` traces runs of plain surfaces in one numba loop, for aiming and for the probes of a cut beam's
pupil. The aiming's steps, starts and tolerance stay.
W: a whole objective with its front to a parallel beam (27 faces before its iris, most of the iris out of reach) took
1.5-2 s an edit: 300 traces to the stop at rest, 8600 of a surface, each some 0.1 ms of Python however few the rays. Most of
those traces chase the few rays that cannot arrive, so a better start (maps, the last solution) saves none of them.
Rejected: giving up on such rays sooner: many that do arrive stall for as long (up to 30 steps), so spots changed; not
aiming them again from the linear start on the same system: a quarter of them are found then; OL's own compiled trace:
exact OL types only (optiland_fix.md), and our spheres need `_ConicNearestVertexPlane`.
Known and unchanged: where much of the beam cannot reach the stop, a launch without a memory finds fewer of the rays
that can than a redraw after an edit does (NIKON-CFI75-LWD16XW-JP2005189732-EX1, front to a point: 100 against 204 of
258, at the same places where both find one), so its spot is too small there until the first edit.

### 261226 A ray that could not be aimed is aimed afresh at the next redraw (evaluation#318 Job 32)
D: `Aim.launch_again` starts such a ray as a fresh launch does, not from where its search ended.
W: it stayed lost after an edit that let it through: NIKON-CFI75-LWD16XW front first, stop filled to 0.6: RMS spot 20.07
where a fresh trace has 21.05, and the stop's beam width read 6.3, 7.1 and 6.2 mm in three redraws of one design.

### 261227 Nothing waits for OL's compiled trace of an asphere (evaluation#318 Job 32, review)
D: it is used only if it is on the disk already; after an install a separate process compiles it, for the next start.
W: it takes 30 s (90 s at low priority on a busy PC), and the first start waited for it: 37 s to the window, 5 s before Job 32.
Rejected: compiling in a thread: numba compiles under one lock, so the window would stand still at the next function it needs;
our own loop for aspheres: OL's iteration stops by the whole bundle (`_effective_tolerance`), hard to keep to the last bit.

### 261227 The window aims afresh once edits have settled (evaluation#318 Job 32, review)
D: redraws start aiming from the last one; 0.3 s after the last edit a thread aims with nothing remembered, and only a difference is drawn. Reports, scripts and agents always aim afresh.
W: where two rays cross the stop at one place, the one found depends on the start, so an edited design could differ from the same design opened afresh: seldom, unless almost none of the beam gets through (then in about 1 case in 8).
Rejected: aiming afresh in each redraw (slow); telling the two rays apart by the sign of the slopes' determinant: the same for both. Left: which of the two is found is still not chosen by any rule, so
the settled number is repeatable but, with under a tenth of the beam through, may be 10 % or more from a dense trace.

### 261227 A new datasheet objective has an automatic field limit
D: `AutomaticFieldLimit`, a front aperture at the working distance of radius on-axis cone + 0.061 f (field number 22, tube 180 mm), worked out at use, so it follows f, NA and WD until the user sets a limit. Saved benches unchanged.
W: with none, a point 2 mm off axis was imaged by an f 9 mm, NA 0.7 objective. The window's first-offered aperture (cone only) cut every off-axis point. An estimate: wide-field objectives need it widened. Against stated field numbers (22 mm): Olympus 20x/1.0 0.55 mm (same), Nikon 16x/0.8 0.76 for 0.69, 25x/1.1 0.49 for 0.44: 11 % wide, as Nikon's tube is 200 mm.

### 261227 The Cousa's best collar setting on the galvo pair is real (#599)
D: `best_setting` is left as it is; each bench has its own value in the tests. 0.5 mm glass: 5.750 mm, 0.096 waves on the 3 x 3 galvo scan; 5.769 mm, 0.066 with three beams tilted at one point. On axis both 5.757 mm, 0.003. The rest of the RMS: the corners (3 x 3 from one point: 0.091). The rest of the gap: the mirrors stand 4.9 mm either side of the scan lens's focus (5.81 and 5.72 mm for x and y alone), and the Gaussian is not cut at 5 mm.
W: with a 5 mm edge in front, each mirror's beam gives the tilted beam's setting to 0.003 mm and 0.0005 waves; mirrors 3 x larger, 17 to 65 rays, and a weighted fit of our own change nothing. No fault in `best_setting`, the weights or the cut pupil.

### 261228 Every trace of a design goes through `c.compiled_trace` (remote focusing bench)
D: `trace_through` in place of `optic.surfaces.trace`: the same numbers and records, one numba loop over the plain surfaces, the rays
shared between up to 4 short-lived threads where there are many.
W: 120 surfaces cost 20 ms of Python per trace, some 20 times per change. Fourteen benches compared before and after: identical to the last bit.
X: fewer rays, or remembering more results: neither was needed. Kept threads: a process forked later would miss them.

### 270101 Slow work is shared between processes, not threads or a GPU (#644, Rob)
D: worker processes of our own (`c.work_sharing`), as many as the fast cores but one and the free memory allow, for the searches and the tolerance analysis. The results do not depend on their number.
W: a relay search used one core of an M2: 691 s, now 347 s with three workers. Tracing blocks of rays: three processes 2.2 x, four 2.1 x, four threads 1.6 x. Adding up wavefronts, the part for a GPU, is 5 %.
X: `multiprocessing` (runs the user's script again, and leaves workers behind when killed); splitting the moves of the gaps (`polish`) by rows: the last digits changed with the size of the batch.
N: with little free memory all is done in one process, as before. Light searches have threads of their own.

### 270102 Scan positions are named x and y, the directions the beam moves in (#645, Rob)
D: "Field 1: x=-10.00°, y=0.00°" in the window's lists and plot titles; the number stays. The mirrors' names where x and y do not tell them apart.
W: "Field 1" said nothing of where it is, and element names ("Scanning mirror" twice) not which is which. Until now names avoided x and y on purpose, as "x" might be taken for a mirror's own axis.
D: over 30 degrees from both axes counts as neither; chosen by the worker.
D: on x and y, + is the beam moving to +x / +y as it leaves the mirror (`axis_signs`), everywhere an angle is shown beside those names; the sweeps trace the angle as set. Rob was told, and has not answered.
W: a galvo pair's second mirror goes to -y at a positive angle, so the 2D map was upside down.

### 270102 The datasheet objective is turned round by `flipped`, and is the sine lens with limits (#648)
D: `PlacedLens.flipped`, as of any lens, written only where true. Every place that turns, copies, undoes or compares lenses reads it already; `AplanaticObjective` stays the datasheet, the same both ways. Saved benches load as they were; an older RayCrafter refuses only a turned one.
D: a new one faces the sample if the light is beams and a lens or a mirror is in front of it (not a cover glass or an iris alone: those stand at the sample of a dipping objective). Its field limit holds for the ray travelled backwards.
X: a field of `AplanaticObjective`: a second flag for one thing, which a flip of an assembly would miss.

### 270102 A beam off the middle of the back aperture: the sample sees less of some errors, truly (#648)
D: nothing is changed. Galvo pair and Plossls, fast mirror 10 deg, beam 4.2 mm off the middle of a 12 mm objective: RMS 0.106 waves in front, 0.101 in water, 0.095 in air (Strehl 0.65, 0.68, 0.71).
W: the cone is then tilted, and moving the sample along z takes out C (1 + t^2) along the tilt for C across it (t its tangent). So focus also cancels or adds astigmatism. Only the focus term does it: the front's own wave, with sqrt(n^2 - p^2) in place of r^2 as focus, gives 0.68 and 0.71; for a beam on the middle all agree to 0.001.
N: `test_refocusing_light_off_the_middle_of_the_back_aperture_costs_astigmatism` has the closed form.

### 270102 A water objective in air focuses outside its housing (#648, Rob)
D: in a medium other than its own, a turned objective has a real front: the datasheet's index inside, refraction at a flat face the working distance from the focus. In the right medium nothing changes. No working distance stated: the one drawn (`UNSTATED_WORKING_DISTANCE`).
W: n f with the gap's n put the focus of a 12 mm water objective with 3 mm of WD 1 mm inside it in air; a real one's moves in by about a millimetre. The same tracing gives the wrong medium's spherical aberration (5 waves there).
X: filling the gap with the objective's medium when it is placed: Rob decided against it (261207, `c.immersion`). X: a second surface for the front: many places count one surface for an ideal lens.
N: the unturned objective (light from the sample) still takes its datasheet's index whatever the gap holds, with the warning.

### 270102 The bench shows where a scan's beams move least (Rob)
D: a key plane, "least beam walk", that an objective's back aperture snaps to; its F is tagged "F, back aperture", and the blades are drawn. W: Rob had to place the objective by the footprint plot: aberrations of the scan optics put the plane 13 mm short of 1f on his bench.
