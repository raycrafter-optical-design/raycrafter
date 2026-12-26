# files log

Decisions behind `files.md` (format: README "Maintaining these docs").

### 261124 Loading ZMX matches lenses against the catalogue (#8)
D: each run of glass surfaces becomes a lens, looked up in the catalogue (curvatures,
thicknesses, glasses, both ways round) so part numbers and flips come back; unmatched =
"Imported lens N". Paraxial surfaces -> paraxial lenses. Simplifications reported as notes.
W: matching keeps designs editable as catalogue parts.

### 261124 Imported lens sizes kept; differences from Zemax reported (#20)
D: a catalogue lens keeps its catalogue size (unmatched lenses: 261202 #148). A note says where
RaCr blocks rays Zemax passes (Zemax blocks only at apertures). SQAP, DIAM, COMM read from the
file text (OL skips them).
W: Rob's choice. Widening lenses to match Zemax rejected: drawn size is often real (SMOD4.5
objective back aperture); resizing would hide clipping.

### 261126 Project files embed the ZMX they came from (#40)
D: `imported_from` on OS keeps the file's exact bytes (base64), name, SHA-256, importing version
and import notes. Record only, never loaded; replaced by next import, cleared by New. Always
embedded.
W: import is lossy and improving: allows re-import, reproducing import bugs, regression tests.
Path/hash only rejected (files move). Rob agreed.

### 261126 Imported projects keep the design as imported, until forgotten (#40)
D: `imported_from` also stores the bench as the importer made it, so RaCr can tell if the design
changed since import and what a newer importer does differently. "Save Without Original ZMX"
(`save_project(forget_import=True)`) drops it. Bench file methods in `design_files.py`.
W: the original file alone only says where a design started; a hash of the bench says that, not
what, changed. Rob's choice.

### 261129 Named designs in the project file (#81)
D: top-level `named_designs` list of {name, note, design}; each design has `DESIGN_KEYS`.
`read_project` gives bench and designs; `load_project` the bench alone.

### 261201 ZMX export corrects Optiland's text (#9)
D: `c.zmx_export` edits the file OL writes: fixed `DIAM` + `MEMA` on every surface with an
aperture, `GCAT` from the vendors' files, `PARM 2 1` on ideal lenses. `CLAP` kept. UTF-8 kept.
W: Zemax 2024 R1.03 reads OL's bare `DIAM` as automatic. RaCr cannot wait for an OL release.
Editing text keeps the workaround in one place and leaves `build_optic` (every redraw) alone.

### 261201 Exported stop at the source plane (#106, #9)
D: beams that fill no stop, source plane in front of the first surface: the file gets a flat
air surface there with `STOP`, EPD the beam's width there. Later surfaces number one higher
than in RaCr. Offsets still not written. Rob's choice, after comparing both in Zemax.
W: Zemax turns tilted beams about its one stop; with it on the first lens the 4f scan system's
5 deg beam landed 19.6 mm from the axis instead of on it.

### 261201 Export ticks Zemax's Afocal Image Space for an afocal output (#124)
D: `c.zmx_export.set_afocal_image_space` makes the seventh number of `FTYP` 1 when
`has_afocal_output` (the nearly-afocal test of #130, also behind the distortion of #124). Rob
agreed. Import ignores the flag.
W: without it Zemax measures distortion of the 4f scan example on the image plane (557.5 %);
with it on the leaving angles (-0.2416 %), as RaCr does. Found by saving the system from
Zemax with and without the box: `FTYP`'s seventh number and `HYPR` changed; a file with only
the first reads as afocal, one with only `HYPR` does not (Zemax checks, round 04).

### 261202 Save ZMX lists what the file leaves out (#173)
D: `c.zmx_left_out.left_out_of_zmx` lists the parts of a design that a ZMX file cannot hold
(other fields' widths, vergences, offsets, colours, wavelengths; assemblies; detector; back
aperture; Gaussian profile; named designs). `OM.save_zmx` returns the list; the
window, `DesignTools.save_zmx` (`left_out`) and `Bench.save_zmx` (a `UserWarning`) tell the user.
Rob agreed. Stores nothing; the file is unchanged.
W: cheapest answer to #11 #12 #105 #110 #111 #140 #134: no ZMX place for them, so say so. Storing
them in `NOTE` lines is a later option (#173) and needs a check in OpticStudio.

### 261202 Surfaces Zemax ignores are taken out of the text (#182)
D: a surface whose sixth `HIDE` number is 1 is dropped with its thickness by `c.zmx_unfold`,
with a note. Confirmed in OpticStudio 2024 (24.1.3): it reports them ignored, and RaCr's rays at
the stop match to 1.2e-8 mm (evaluation `relay_custom_spha`).
W: OL traces them. In one file, leaving them out gives its stored image semi-diameter to 1 nm;
tracing them gives twice that.

### 261202 Windows are saved by their spec (#185)
D: element type "window" holds its spec (diameter, thickness, material, coating), not surfaces;
rebuilt by `c.windows.make_window`. A model glass may be given at the e line.
W: the surfaces follow from the spec; storing both could disagree.

### 261202 Project format 18, user part format 8: media (#186)
D: every element saves "medium_after" (parts too, for their inner gaps), a design
"source_medium". An NA is checked against the SP medium after loading.
W: the medium belongs to the gap, which the element in front holds, as with locks.

### 261202 Two image radii; toroid ZMX written and read by us (#191)
D: "image_tangential_radius_mm" and "image_sagittal_radius_mm". `c.zmx_toroid` handles the image's
TOROIDAL lines until OL PR 1181 is released.
W: OL 0.6.3 writes PARM 1 as a curvature and reads the radius from the wrong PARM.

### 261202 `c.zmx_import` split by section
D: fields -> `c.zmx_import_fields` (the stop later -> `c.zmx_import_stop`), apertures and rays -> `c.zmx_import_apertures`,
file extras and shared records (`SurfaceExtras`, `ClearAperture`, `AirAperture`,
`SurfaceGrouping`, `FIRST_SURFACE_Z`) -> `c.zmx_import_surfaces`, so no new module imports
`c.zmx_import`. No behaviour change. Rob agreed (plan for #22 #148 #65).
W: 1314 lines, and #22, #148 and #65 each add to it.

### 261202 Apertures in air are imported as apertures (#22)
D: every round or rectangular aperture in air behind the SP (SQAP: a rectangle since #23, but the
circle inside it on a stop; annulus: its outer circle) becomes a set aperture, blocking or not. Left out with a note: in front of or at the SP,
obscurations, elliptical, off-centre, size 0, larger of two at one z, ones that do not fit beside
a lens. The image is moved behind any last aperture. Rob agreed.
W: the bench should match the file; leaving them out let through rays Zemax blocks.

### 261202 Re-import Original ZMX is an undoable edit of the bench (#61)
D: `c.zmx_reimport` imports the embedded file again; OM replaces only the bench, as an undo
step. Project file, named designs and undo stay; refused if modified since import unless
`discard_changes`. Rob's choice.
W: copying Import ZMX (fresh, saved, no project) silently lost a project's named designs.

### 261202 Imported lenses keep each surface's clear aperture (#148)
D: an unmatched lens: each surface with a file aperture (CLAP/FLAP) gets it as `semi_aperture_mm`, others None; lens size = max(file apertures, DIAM of surfaces with
none), default 12.7. Annular, off-centre and obscured lens surfaces: outer circle / left out, with
a note (they were silent). Notes on blocking are per surface. Matching complete designs dropped
(Rob, #173: an export is not meant to come back).
N: a SQAP on any face now makes the lens rectangular (`rectangle_mm`, `zmx_import_lenses.file_rectangle`, #416); faces then have no size of their own.
W: the old size was min(file apertures): it blocked more than Zemax at wider surfaces. Max keeps
`PlacedLens.semi_aperture` the widest (its documented meaning, used for outlines and the edge).
Lens-building code moved to `c.zmx_import_lenses` to keep `zmx_import` under 800 lines.

### 261202 A finite object is imported as object points (#65, #189)
D: a real finite object (thickness > 0) gives object points: SP at the object, gap unlocked;
heights from OL's chief ray of each field (any field type), NA from its on-axis marginal ray (any
aperture type; in a model glass or water, n sin(theta) in that source medium). Stop filling: as
261203 (#204); a virtual object stays a converging beam.
W: diverging beams gave the rays but no object heights, magnification or fixed object.

### 261202 Export writes a Gaussian profile as apodization factor 1 (#140)
D: `GFAC 1 1` (before `GCAT`) where the file's pupil is the beam's edge: stop at the SP with EPD =
beam width, or a filled stop.
Checked in Zemax: evaluation's `apodization_*` designs.
W: Zemax's Gaussian amplitude exp(-G rho^2) with G = 1 is RaCr's exp(-2 rho^2) intensity; OL writes none.

### 261203 ZMX media and windows (#189, #181)
D: a model glass or water in a gap is a medium: `medium_after` of the lens or window in front, an aperture at a flat wall with no lens, `object_medium` for the object. Export writes media as `___BLANK` (n_d, V_d), and marks each surface where a medium starts with the comment "RayCrafter medium". Import: marker -> medium; no marker -> water, a built-in's numbers, glass up to the image; any other model glass followed by glass stays a lens layer. The image-surface glass line is dropped. A flat plate of a window material is a window.
W: the image is in a medium, not behind a flat back face (#178), so autofocus, PSF, Strehl, wavefront and MTF work on the chamber (Zemax: wavefront 0.1462 against ours 0.1461). A model glass followed by glass is a medium or a cemented layer and the file alone cannot say which; our own files say so, Zemax's are read by the safe rule. Catalogue glass is a medium too since #200. Rob's choice (marker plus safe rule).

### 261203 A galvo in collimated light is imported as fields (#168)
D: one scanning mirror, first in the path, from a Zemax file: mirror kept at rest, each
configured angle a beam pivoting on its centre, direction from the exact reflection (x and y:
261203 #210). Rob's choice.
W: exact for round optics after it (TWINKLE scan lens: image radius to 0.14 um of Zemax).

### 261203 ZMX import reads Gaussian apodization (#199)
D: `GFAC G 1` -> Gaussian beams with F = 1/sqrt(G), only where the beams are as wide as an
EPD or fill the stop; otherwise uniform, with a note. Zemax read `GFAC 0.25 1` as factor 0.25.
W: dropping it silently was the main MTF difference on SMOD4.5 (0.078 on axis; 0.008 with it).

### 261203 A stop on a fold mirror is moved where it moves no ray (#205)
D: with ENPD, object at infinity, all fields on axis and ray aiming off, a STOP on a fold mirror
(or the galvo's) is accepted: it moves to the first surface after the object, with a note.
Anything else is refused as before.
W: the beam is then a cylinder about the axis wherever the stop is; Optiland needs some stop.

### 261203 A narrow aperture in front of collimated on-axis beams sets their width (#207)
D: a round centred aperture at/in front of the SP narrower than the beams makes the beams that
wide (with a note), only if every fld is collimated and on axis (a galvo's incoming beam is).
W: Zemax clips there: in the TWINKLE excitation file 270 of 331 pupil rays are vignetted at the
2 mm aperture, and its spot.txt at 0 and +10 degrees (0.0460, 0.1244 um) match RaCr with 2 mm
beams (0.0459, 0.1222), not 4.39 mm. Its `configurations.csv` RMS columns do NOT clip (they equal
the RMS of all 331 rays): compare with the per-angle `spot.txt` / `wavefront_map.txt` instead.

### 261203 A tilted flat plate in a ZMX file is imported (#206, #151, #425)
D: SCBD front tilt (word 1 = before surface) and back tilt (word 2 = after), flat plate in air, is
imported, and since #425 (261216) tilted on the bench (`tilt_imported_plates`); before, it was
imported untilted with the astigmatism left out noted, and before #206 refused. The plate is placed
so that its faces, turned about its centre (log/optics.md 261216), lie in the file's planes, and the
elements behind keep the file's distances along the axis: the same light as Zemax's (spots to 1e-15
mm against Optiland's trace of the file).
W: Zemax's decentre (-0.37 = the ray shift 0.365) does NOT restore the axis: its axis moves
t sin 45 = 0.78 mm, so beams leave 0.78 mm off axis (Zemax's chief slope 0.108 at its f = 7.2
objective confirms). The bench keeps the objective on its axis (the hardware): the TWINKLE
excitation wavefront then differs from Zemax's by up to 0.0031 waves at +10 degrees (0.0021
untilted, and again with the objective decentred as the file has it).

### 261203 The TWINKLE excitation file is tested against Zemax (#175)
D: `tests/data/zemax/twinkle_excitation.zmx`: chief ray, RMS spot (1.2 %, 2.5 % at +-10 deg)
and RMS wavefront (0.0025 waves absolute) against Zemax.
W: Zemax's wavefront is asymmetric in the angle (0.0129 / 0.0149 at -10 / +10) as its grid covers
only the part of the pupil that gets through, on opposite sides.

### 261203 Imported fields follow the file's ray aiming (#204)
D: real aiming (RAIM 2) fills an interior stop (behind the first lens's front face): a stop in air with no aperture of its own is made 2h (h: on-axis real marginal ray at the stop), and a filled stop wider than the file's pupil gets stop_fill_fraction = h/R (R: the stop's radius). Aiming off, paraxial or absent, object at infinity: each beam aims at the centre of the paraxial entrance pupil (Optiland's paraxial EPD, offset -(z_EP - source_z) tan(angle)), as Zemax does with aiming off, and a stop in air without an aperture of its own is not made an element. Finite objects, virtual objects and folds keep filling (ObjectPoint cannot aim at a pupil). Front stops keep the file's pupil. Rob's choice.
W: filled = Optiland real aiming to 0.01% RMS (Zemax on axis: relay_custom_spha, 0.02%); unfilled beams centred on the first lens lost the chief ray in 6 of 9 patent lenses. Filling overstates vignetting where the file does not aim (US08964096-2: chief rays equal Optiland's aiming-off to 1e-3 mm; its spots differ as RayCrafter's lens rims, sized by Zemax with the file's vignetting factors, block rays Optiland lets through). Paraxial aiming (RAIM 1) is approximated by the same. A pupil-fraction state field was rejected (OpticalState change).

### 261203 A file with only ignored surfaces is aimed at the pupil like any unfolded file (#212)
D: `load_zmx` aims at the paraxial entrance pupil (aiming off or paraxial, object at infinity) when the unfolding found no fold mirror and no galvo, i.e. also for a file whose only edit is leaving out ignored surfaces (and untilting plates). Before, any unfolding made the import fill the stop.
W: relay_custom_spha (RAIM 0, four ignored surfaces) was filled at its air stop; its fan then differed from Zemax's by 1.8 um from the filled stop's pupil mapping (the relay's spherical aberration), not 1e-8 mm as with the Zemax's uniform entrance pupil. Now exact (0.0 mm with no stop element and the image where Zemax has it).

### 261203 The lens-rim note looks at the galvo's beams too (#214)
D: after a galvo's angles became fields, `with_galvo_beams` traces each beam from the middle of
the mirror at rest, along its true direction (x and y components), through the file's Optiland
system (surfaces in front of the mirror skipped; `RayExtent` merged), so the rim note for surfaces
with no aperture in the file names the mirror tilts that reach beyond the rim. Nothing else changes
(imports of every test and evaluation file are identical).
W: #214 said that Zemax lets the TWINKLE excitation beam at +-10 degrees through the tube lens. It
does not: the tube lens has `FLAP 0 25.4` on every face, Zemax vignettes there (its chief ray has
`vignetteCode` 1 in `rays_at_image.csv`; 47 of the 61 rays that pass the 2 mm aperture are cut at
surface 23), RayCrafter blocks as well (about 36 of 70 spot rays pass), and Zemax only still
reports the vignetted chief ray's position where RayCrafter has no chief ray. So the "no chief ray
at +-10" row is not a rim difference; the check is general (a file without the FLAP gets the
note: tested).

### 261203 Glass names are looked up in the file's GCAT (#213, #216)
D: import takes a glass by exact name in the catalogues of the file's `GCAT` line (`c.glass_catalogues`); a name none has refuses the import ("Surface N: The glass X is in none of the catalogues searched ..."), as does one the bench would read as another glass (the bench keeps names only). Water/oils stay RayCrafter's own data. Export is unchanged in form, but the glass data (and so the index) of B270, K50 ... changed, see the PR.
W: the window materials (`zmx_media.WINDOW_GLASS_CATALOGUES`) now list MISC for SILICA/CAF2 because that is where Zemax has them.

### 261203 A galvo's beams keep their x direction (#210)
D: `galvo_fields` makes `angle_deg` = atan(dy/dz), `angle_x_deg` = atan(dx/dz) and offsets in y and x
(`BeamField.offset_x_mm`), no longer turning beams into y; the project file holds both keys
(FORMAT_VERSION 24). `zmx_import_fields` reads angle fields' x (XFLN), `save_zmx`
writes it (abs of both, as y was).
W: the scan line's bow (x ~ y^2) is in the chief rays' x; Zemax and RaCr then agree on (x, y).

### 261203 Image-height fields meet their heights through a filled stop (#204)
D: for fields given as real image heights where the fields fill the stop, the import solves each beam
angle again with RayCrafter's own chief ray (through the stop's centre) so it lands on the file's height.
Optiland's angle used its chief ray through the paraxial pupil's centre. US005899585 (Zemax run): chief ray
5.9 um off at 21.6 mm and its angle 0.008 deg off; now under 0.001 um (every ray of the grid within 0.04 um of
Zemax's at all three fields). Aiming off/paraxial: unchanged (same ray as Optiland's).
W: it is the file's definition (Zemax solves the height with its own aiming); a per-design offset would
not do. Found on the way, not done: US08964096-2's other differences are Zemax's vignetting factors (VDY,
VCX, VCY), see the issue #204 comment; sweeps (`fields.swung_to_angle`) keep a beam's offset, so with
aiming off they pivot at the source plane, not the paraxial pupil.

### 261203 Vignetting factors, the sweep pivot and an image-surface aperture: project format 25 (#222, #224, #225)
D: `BeamField.vignetting` (`VignettingFactors`: VDX VDY VCX VCY VAN; px' = VDX + (1-VCX) px, after the
tilt VAN), `BeamField.pivot_z_mm` and `OS.image_semi_aperture_mm`; one FORMAT_VERSION bump (25).
ZMX import reads the factors and the image CLAP (round centred ones),
export writes both. Rob approved (2026-12-03); the factors are read only in the
window ("from the file; RayCrafter otherwise finds the light itself"), the clear radius is editable.
W: US08964096-2's window (x +-0.6 from VCX alone) is not what its apertures cut, so only the same window
reproduces Zemax's chief ray, fans and spots (evidence in #222). VAN's direction is a guess (no file uses it).
N: the image CLAP stops nothing in the trace (see optics.md 261203): Zemax's fans and spots are not cut by it.

### 261205 Built-in media and window materials are written as a model glass fitted to their index (#241)
D: `zmx_media.model_glass_for` -> `model_glass.fit_model_glass`: least squares of A + B/lambda + C/lambda^3.5
over a 61-point F to C grid (more if the design's wavelengths lie outside), the design's wavelengths weighted 100;
the three numbers (nd, Vd, dPgF) follow by inverting the model's 3x3 constants. Falls back to d-line nd, Vd, 0
if the fit is no glass (Vd <= 0). Applies to every `_named_media()` material and DIAMOND, BOROFLOAT33. The glass
surface's COMM gets `RayCrafter material NAME` (`zmx_import_surfaces.MATERIAL_MARKER`); import returns that
name for a model glass carrying it. Old files (no marker) still match by nd, Vd as before.
W: Zemax has no catalogue entry equal to RayCrafter's data (MISC WATER is a different formula, nd 1.333044,
0.4 to 0.7 um only; no diamond). No Zemax file can hold a formula inline, so the model glass is the only
self-contained form. Zemax minus RayCrafter for the immersion designs (550 nm only): 4e-9 (water) and 1e-8
(diamond) at 550 nm; F, d, C within 7e-6 (water), 2e-5 (diamond); at 0.92 um 6e-4 and 1e-3 (it is not a design
wavelength; before: 1e-3, 2e-3). Several wavelengths: exact at up to 3, 1e-4 at four across 450 to 920.
A marker, not matching numbers: ISO_OIL is within 1e-4 of Cargille LDF, so a fit cannot be told by numbers.
N: changes the .zmx of the evaluation's immersion_achromat_into_water, immersion_diamond_window,
immersion_ideal_lens_into_water, immersion_object_under_coverslip: they need a new Zemax run.

### 261204 A fixed DIAM on a lens face is a floating aperture (#223)
D: `SurfaceExtras.fixed_semi_diameter` (DIAM's second word is 1); `zmx_import_surfaces.floating_aperture` gives a lens face (not the stop,
not mirrors, paraxial or air-only surfaces) with no CLAP/FLAP/SQAP an aperture of radius DIAM. So no "no aperture, Zemax blocks no rays" note there.
W: US005899585 has no FLAP line and 20 faces with DIAM x 1 0 0 1; Zemax's prescription lists "Floating Aperture, Maximum Radius = DIAM" on exactly those.
Not a rule for every DIAM x 1: SMOD4.5's surfaces 1 (stop), 2 (mirror), 20 (air) and 21 (paraxial) have it and Zemax lists none. Why Zemax adds one here
(the file's `FLOA` header, an old writer) is not known; a lens face outside this evidence is a guess. Masks at Zemax's rays at 15.12 and 21.6 mm are the same as before.

### 261204 The evaluation plane is saved, not exported to ZMX (#245)
D: FORMAT_VERSION 26: `evaluation_plane_separate` + `evaluation_z_mm` (null if never placed; any number, as
edits may have moved the plane out of the way since). ZMX export leaves it
out and says so (`c.zmx_left_out`); import never sets it.
W: Rob's decision 2 (part of the design). A ZMX file has one image surface; the natural later home would be a
dummy surface at the EP whose analyses Zemax runs with a "Surface" setting (the evaluation repo's
`make_zemax_reference.py` must gain that step for stage 5), not part of the exported design.

### 261206 Project format 29: the colour rule may be automatic (#284)
D: `colour_rule_automatic` (bool) in every design (DESIGN_KEYS). ZMX
export leaves it out (not an optics setting); a ZMX import starts automatic, then `update_automatic_rule`.
W: Rob (#284). Old files must look as they were saved, so they must not start switching rules.

### 261206 The default design is the default bench everywhere
D: `OpticalModel()` (so `Bench()`, MCP headless, `MainWindow()`) starts with `default_design.raycrafter`; the argument
`add_default_lens` became `empty` (True = no lens, as File > New). `MainWindow()` without a model does not autofocus
(opens as saved); with a model it does. `start_default_design` removed. Tests about the ACT508-200-A alone build it
with `tests/act508.py` (`act508_model`, `act508_bench`).
W: Rob 261206: "Let's be brave and change everything: tests and API to the new default bench." Parsing the file (~1 ms)
is faster than the old `add_lens` start (~6 ms), so nothing is cached.

### 261212 Only the current format is read; a new key needs no new version (#341)
D: old upgrade steps, their tests and `c.project_upgrades` deleted; every file we held re-saved at
35 / parts 13. A new key gets a missing-value line in `ADDED_DESIGN_KEYS`, not a bump; bump only
for a rename, restructure or new meaning, at most once per release. Release v0.1.0 says: re-save
older files with v0.0.15 first.
W: 34 bumps, 31 only adding keys, because strict loading needed an upgrade step per key. Counting
on from 35, not from 1, so an older RaCr refuses newer files rather than misreading them.

### 261216 Files over the ~1000-line limit that grew with the obstruction (#374)
D: each grew by what an element type needs in it; none was split for #374.
- `c.state` 1490 -> 1629: `PlacedObstruction`, `ObstructionShape`, its defaults, `bends_nothing`, its `element_from_dict` branch (every element type lives there).
- `c.project_file` 1467 -> 1521: `OBSTRUCTION_KEYS` and its element branch; the elements' (de)serialisation is now `c.project_elements` (#389).
- `c.analysis` 1119 -> 1189: the see-through check that skips `pupil_fit` for a spot cut only by obstructions (fast path).
- `c.model` 1367 -> 1385: the one-line obstruction wrappers. `c.ray_launch` 1169 -> 1199: `trace_reference_rays`, `reference_copy`.
- `c.plot_geometry` 1367 -> 1396: `ObstructionLines`. `raycrafter.api` 1094 -> 1133: `ElementInfo`'s obstruction fields (methods in `obstruction_methods`).
- `raycrafter.control.tools` 1423 -> 1445: obstruction properties and the tools' registration. `g.side_view` 1144 -> 1164: picking, colour and hover.
- `c.plot_geometry` 1396 -> 1403 (#388): `mirror_swing_outlines_mm`, a scanning mirror's face at the ends of its scan.
W: CLAUDE.md asks the reason for a file over ~1000 lines to be in its topic's log; the others point here.
N: the lit-pupil measuring rays of rim-cut spots (#412) grew `c.analysis` 1179 -> 1263: `SpotResult.measured_by`, the reworked `refit_sparse_spots`, `_fitted_spot` and the drag route `quickly_refit_spots` with `trace_fast`'s `exact_lit_pupil`; `c.model` 1496 -> 1509 and `g.main_window` 1758 -> 1761 pass that flag on. The spot code of `c.analysis` (`refit_sparse_spots` and its helpers) is the part to split out if it grows again.

### 261216 Files over the ~1000-line limit that grew with live instruments (#377)
D: each grew by the wrappers, fields or keys instruments need in it; none was split for #377.
- `c.model` 1383 -> 1470: the instrument wrappers and the guard `_keeps_instruments` (on every element edit).
- `c.state` 1629 -> 1665: `Instrument`, `OS.instruments`, its `state_from_dict` line.
- `c.project_file` 1521 -> 1531: the `instruments` key (read and written by `c.instruments`).
- `g.main_window` 1717 -> 1733: the Instruments menu and refusals of the guard to the status bar.
- `r.html_report` 998 -> 1000: the instrument chip.
W: CLAUDE.md asks the reason for a file over ~1000 lines to be in its topic's log; the others point here.
N: the Newtonian's diagonal offset (#369) added `PlacedMirror.offset_mm` to `c.state` (1665 -> 1671), its file key to `c.project_file` (1531 -> 1538; since split into `c.project_elements`/`c.project_fields`, #389), its hover text to `c.plot_geometry` (1403 -> 1405) and its `get_design` line to `raycrafter.control.tools` (1455 -> 1457).
N: cylindrical lenses (#365) added `PlacedLens.rotation_deg`/`rectangle_mm` to `c.state` (1671 -> 1691), their file keys to `c.project_file` (1538 -> 1572; since split into `c.project_elements`/`c.project_fields`, #389), the section drawing and stamp to `c.plot_geometry` (1405 -> 1436), two wrappers to `c.model` (1470 -> 1482), the cylinder properties and sections to `raycrafter.control.tools` (1457 -> 1468), the mixin to `raycrafter.api` (1136 -> 1138) and refusals to `c.wavefront` (1302 -> 1304); `r.html_report` stays at 998 (its EFL chips moved to `r.report_header.focal_length_chips`).
N: the off-axis parabola (#376) added `PlacedMirror.off_axis_deg`/`collimates` and the RFL to `c.state` (1691 -> 1730), their file keys to `c.project_file` (1572 -> 1589; since split into `c.project_elements`/`c.project_fields`, #389), its hover and tag text to `c.plot_geometry` (1436 -> 1449), its `get_design` keys to `raycrafter.control.tools` (1468 -> 1474), `ElementInfo` fields to `raycrafter.api` (1138 -> 1147) and its ray-path line to `c.analysis` (1189 -> 1190). `c.zmx_unfold` went over the limit (987 -> 1024): the unfolder's `_off_axis_mirror` step (it keeps the unfolder's state, so it stays a method); the reading and the kept lines are in `c.zmx_off_axis_mirror`. Splitting the unfolder (its fold, galvo and scanner steps) is the way back under it.

### 261216 Instrument inputs added later take their defaults in older files (#411)
D: an `InputSpec` with `may_be_absent` may be missing from a file and takes its default; any other
missing input, and any unknown one, is refused. Rob, 261216.
W: rejected: defaults for every missing input (a truncated file would load silently, its inputs at
odds with its stored elements); a format bump (files stay readable without re-saving).

### 261216 A plate tilted by coordinate breaks is the same plate as an SCBD one (#151)
D: COORDBRK (tilt about x or y, no thickness), a flat glass face, a flat air face of no thickness, and a
COORDBRK tilting back exactly is read as a tilted plate (`read_break_plate`) and imported as the SCBD
plate is (#206, #425). The break behind may also decentre the axis back onto the one in front (as our
export writes a plate). Anything else after a tilted break is still a fold or refused.
W: both forms put the faces and the axis behind in the same places. Met in a collection design (two
dichroics in converging light, about 1 wave of astigmatism, which #425 now keeps).

### 261216 Flat dummy surfaces out of order along the path are left out (#151)
D: in an unfolded file, a flat standard surface in air (no stop, obscuration, tilt) that steps back, or
that a backward step lands on, is left out with a note naming its aperture; its distances are merged
into its neighbour's, so every other surface keeps its place. Any other backward step is still refused.
Rob agreed, 261216.
W: files place mount apertures (a cube's ports, a lens tube) by stepping back into a lens; RayCrafter's
surfaces must be in order. The apertures lost are usually wider than the lenses beside them.
N: `c.zmx_unfold` 1024 -> 1111 (the plate and out-of-order steps keep the unfolder's state, so they are
methods; the readings are in `c.zmx_plate` and `c.zmx_out_of_order`). Splitting the unfolder is the
way back under the limit (see the #376 note above).

### 261216 Save ZMX puts STOP on an OAP's surface where the beams pivot in its vertex plane (#406)
D: (Rob agreed, 261216) with the beams pivoting in a focusing OAP's parent vertex plane (as imported
from Thorlabs' files) and the OAP the first element, not filled, `off_axis_blocks` writes STOP on the
mirror surface itself (`stop_on_the_face`), as Thorlabs' files do; otherwise a flat STOP disc at P.
W: Zemax's paraxial trace ignores the decentre, so its pupil (aiming off) is then the vertex plane: the
pivot, which the stop at the source plane loses (MPD129 1 deg: 145.960 um, Zemax 144.804). Other
pivots get a virtual stop (#433, below).
N: `c.zmx_import` 996 -> 1003: reading back a filled OAP stop disc (`zmx_curved_mirror.stop_disc`). `load_zmx` is the part to split if it grows again.
N: ZMX gaps (#416, #418) grew `c.zmx_import` 1003 -> 1019 (`clear_aperture` reads OBDC beside SQAP; `finish_lens` turns a cylinder before sizing its rectangle) and `c.zmx_unfold` 1128 -> 1156 (`_spider_turn`, `_take_turned_spider`; the pattern itself is read in `c.zmx_obstructions`). Splitting the unfolder's fold, galvo and scanner steps is the way back under the limit.

### 261222 Large files split along their sections (code tidy)
D: (Rob asked, 261222) the files over ~1000 lines were split into cohesive modules, moves only: `c.state` -> `c.state_elements`, `c.state_fields` (re-exported by `c.state`); `c.model` -> mixins `c.model_analyses`, `c.model_files`; `c.analysis` -> `c.spots`; `c.plot_geometry` -> `c.element_drawing`; `c.optic_builder` -> `c.optic_apertures`; `c.zmx_import` -> `c.zmx_import_media`, `c.zmx_import_surfaces`; `ct.tools` -> `ct.tool_names` and mixins `ct.field_tools`, `ct.file_tools`, `ct.user_part_tools`; `g.main_window` -> mixins `g.window_layout`, `g.element_commands`, `g.analysis_tab_control`; `g.field_editor` -> `g.field_controls`, mixin `g.field_editor_display`; `g.side_view` -> mixins `g.side_view_hover`, `g.side_view_placement`; `r.html_report` -> `r.report_cards`.
W: CLAUDE.md's soft limit. A GUI mixin's base is `Any` to the type checker (the host's attributes are taken on trust).
N: still over, left for now: `c.zmx_unfold` 1201 (the unfolder's steps keep its state; see the #376 and #151 notes above), `c.wavefront` 1310 (log/analyses.md), `c.scattered_collection` 1305, `raycrafter.api` 1182 (`ElementInfo`, `FieldInfo`, `Bench`), `c.model` 1008 (the editing wrappers).

### 261221 Save ZMX keeps any single pivot with a virtual stop (#433)
D: (Rob's proposal in #433, agreed 261221) collimated beams sharing one `pivot_z_mm` off the source
plane get a flat apertureless STOP as surface 1 at the pivot, DISZ back to the source-plane surface
(negative behind it). Import takes that DISZ out of the text first (`c.zmx_virtual_stop`) and pivots
the beams after. W: Zemax's paraxial pupil (aiming off) is then the pivot; the unfolder and RaCr's
element order refuse a surface behind the one in front. N: `c.zmx_import` 1035 -> 1045.

### 261221 Save ZMX writes a scanner's polygon plate as the rectangle that holds it (#451, #483)
D: (Rob, 261221) a catalogue scanner's polygon face goes to the .zmx as its enclosing rectangle, with no
user-defined aperture (.uda) file. W: simpler files; the corners differ. `gvs002_clipping` in evaluation
compares the clipping at the scan ends with Zemax.

### 261221 Save ZMX reverses a collimating OAP's axis behind an odd number of mirrors (#367)
D: (Rob agreed the probe plan, 261221) `zmx_off_axis_mirror.off_axis_blocks` turns the parent's axes 180 deg about
x (y and z reversed, CURV > 0: the same mirror) for a collimating OAP behind an odd number of mirrors. W: light from
the focus meets the paraboloid twice, from opposite sides of the surface; Zemax picks by the side the light comes
from, the other side after an odd number of mirrors, so it met the parabola behind the ray and stopped every ray.
Evaluation's Zemax probes (2026-12-21): the lone collimating OAP, traced right, lost all rays with a fold in front;
with the axes reversed it and parabolic_scan_engine trace right. A focusing OAP meets light along its axis once.
A: a flat surface at P to start the ray there (no help: Zemax still took the far point), P put at -y (a half turn
about the axis: the same surface), Zemax's off-axis conic freeform (`OFFAXISCF`) as converted, a 1e-3 deg tilt.

### 261221 Import: an object at infinity in a medium keeps it; its beams' angles are in that medium (#489)
D: (Rob agreed, 261224) the glass of surface 0 becomes the source medium for an object at infinity too, as for a finite object (`zmx_import_media._medium_at_infinity`). It falls back to air, with a note, when the glass is no medium RC can hold or cannot be read, or when the medium ends before the source plane.
W: Zemax gives field angles in object space, i.e. in the object's medium, and RC defines a beam's angle in a medium the same way. Before, the import always put the object in air, so Save ZMX then Load ZMX refracted the beams differently (a 2 degree chief ray at 7.73 mm, not 10.31 mm). Zemax confirmed it (`immersion_collimated_from_water`, run of 261221). The air fallback stays because flat faces in front of the first element are left out on import, so a medium that ends there has nowhere to be held.

### 261222 Optiland 0.7.0 reads the ZMX text RayCrafter prepares (`c.zmx_optiland_text`)
D: (Rob agreed, 261222) before Optiland's reader sees a ZMX, `for_optiland` writes RC's n_d/V_d on each GLAS line of a glass RC has, removes the pickups and removes fixed semi-diameters (DIAM ... 1); each surface then gets RC's own material of its glass. One OL workaround module (`optiland_fix.md`).
W: 0.7.0 refuses or makes n = 1.5 of glasses its database lacks or spells differently (K50, BASF2, SILICA, GERMANIUM; evaluation#95); its pickups would point at the wrong surface once `c.zmx_unfold` renumbers them, and the file already holds the solved values; it clips at a fixed semi-diameter wherever the medium changes, where RC decides that itself (#223). Rejected: accepting 0.7.0's reading (wrong glasses, refused vendor files).

### 261222 Save ZMX keeps a field's sign only where the bench is one-sided (#518)
D: `c.zmx_export_fields.signs_matter` decides, for x and y apart: a tilted plate, fold, scanner, OAP, an obstruction off the axis or an uneven spider keeps the signs of angles and object heights; on any other bench the size only, as before.
W: a file has one field list for every wavelength, and on a symmetric bench +3 and -3 deg do the same, so writing both adds fields for nothing. On a one-sided bench dropping the sign sent the light the other way.

### 261222 Marginal ray height solves are applied on import (#491)
D: `c.zmx_thickness_solves` solves `MAZH` thicknesses in the text before anything else reads it (paraxial ray at zone 0, else the real ray, aimed as the file says), in turn until none moves; `PZUP` followers go along. One that cannot be applied keeps the file's thickness, with a note. Other solves (`CHZH`, curvature) are only named in a note.
W: Zemax solves again when it opens the file, so the stored number can differ from what it uses. US08964096-2 within 1e-6 mm of Zemax, paraxial and real aiming; of ~494 vendor and patent files, 452 give the stored value within 1e-6 mm and all but two within 0.01 mm. No file at hand has the other solves to test with.

### 261222 Any catalogue glass is a medium, by its name (#200)
D: `materials.check_medium` takes any glass RC has data for, in a gap, up to the image or round the object. Glass up to the image behind a curved surface with no lens of its own: a thin lens of that glass holds the curve, its flat back face in the same glass as the medium. The medium drop-down shows such a glass as one extra row.
W: replaces the flat back face at the image (#178), with which nothing could focus in the glass. An aperture can hold a flat wall but not a curve; the flat back bends no ray.

### 261222 An imported curved mirror is tagged as a catalogue part only if the file names it (#497, #534)
D: `zmx_import_catalogue.name_catalogue_mirror`: a comment must name the part, and its focal length, conic, angle and size must be the file's.
W: vendors sell one shape in several coatings, not all in the catalogue, so shape alone would guess.

### 261223 Import: a beam source plane on a face that ends the medium goes 1e-6 mm in front of it (#552)
D: `zmx_import_media.source_plane_off_medium_change` (Rob's choice, option 1 of #552). With beams, apertures at or in front of the source plane are kept there, as the bench clips the rays carried back (an in-front medium face only if it holds the source medium); Save ZMX marks a source plane on a surface in front of the first lens even at gap 0, with a filled stop.
W: on the bench an aperture on the source plane is in front of it (`OpticalState.is_in_front_of_source`), so it cannot end the medium; changing that bench rule (option 2) touches the export, the optic builder and the layout. The nudge moves a 2 degree beam by < 1e-7 mm; a cube's round trip matches to 1e-9 mm. Before, such a file came back in air (3.46 mm, not 4.62 mm), and an in-front aperture was dropped, passing rays Zemax stops.

### 261223 A multi-configuration ZMX: the user chooses which configuration to import (#524)
D: (Rob decided, 261223) one configuration becomes the design: the active one by default (text untouched), else `c.zmx_configurations.with_configuration` writes that configuration's editor values into the text before anything reads it; operands it cannot write are named in a note. The GUI asks (`g.zmx_configuration_dialog`), scripts and agents pass `configuration`; a scan (PRAM tilts only) is still imported whole. Pickups stay out of scope (values as Zemax solved them).
W: RC has one design per file, so "a design per configuration" is a choice at import. Writing into the text reuses the whole import unchanged; the active configuration is how the surfaces are saved, so the default import cannot change.

### 261224 A model glass fit that misses 1e-6 at the design's wavelengths is refitted (#569, evaluation #272)
D: (Rob decided, 261224) `zmx_media.model_glass_for` keeps the first fit (`FIT_WEIGHT` 100) where it is within `INDEX_PROMISE` (1e-6) at every wavelength: bit for bit what it was. Where not, it refits with the wavelengths weighted `REFIT_WEIGHTS` (1e3 up to 1e8) and takes the first fit that is a model glass (nd > 1, Vd > 0), keeps the 1e-6, and stays within 2e-3 of the material across F to C (or the first fit's own miss there, if larger). If none does (more than three wavelengths, or wavelengths no model glass follows), the first fit stands and, for up to three wavelengths, a `UserWarning` gives the miss.
W: Cousa's water (0.91, 0.92, 0.93 um) was missed by -6.9e-6, -8.1e-7, +7.2e-6, which showed as slopes of 2.5e-6 in the evaluation (#272). Weight 1e3 gives nd 1.3337519, Vd 68.75, dPgF -0.2401 within 6.4e-7 (F to C: 7.3e-4, before 5.3e-4). An exact solve at three wavelengths can have Vd < 0 (-103 for Cousa). The F to C bound is needed: an exact fit at 8 to 12 um is a glass of nd 2.9, Vd 3 for diamond. Of 60 material and wavelength sets tried, 13 changed (the 0.78 to 0.82 and 0.91 to 0.93 um sets of most materials); the ten exports in evaluation with a model glass (nine water, one diamond; one wavelength, or F, d, C) are unchanged.
N: Borofloat at 0.78 to 0.82 um cannot be met by any model glass (6.7e-6): it warns. Designs with a model glass at other wavelength sets get a new .zmx and need a new Zemax run.

### 261224 Import: real aiming onto a curved front stop with an entrance pupil is reproduced (#572, evaluation #235)
D: `zmx_import_stop.filled_front_stop_radius_mm` also fills a stop on the front of the first lens or curved mirror when the aiming is real, the aperture is an ENPD or F/# and the object is at infinity, to `marginal_ray_radius_at_stop_mm` (the real on-axis marginal height; "float by stop size" is as before). Left as it was: a flat front (same rays, the vertex plane is the stop; a flat base with aspheric terms has a sag, so it counts as curved), a pupil under `STOP_FILL_RANGE`'s least fraction of the rim (filled, it would be widened to 0.05 of the rim; the file's own pupil is exact), a finite object (ENPD or object NA on a curved front: a later decision, no file has been checked against Zemax), paraxial or no aiming, and an off-axis mirror, which is excluded in `_real_aiming_fills_curved_front` (#463). `aiming_notes` no longer says aiming "makes no difference" for a curved front stop that is not filled: it says the beams go over the vertex plane, off the surface by its sag.
W: US02158507-1 (stop on the curved front, R 5.283 mm, ENPD 2.032, RAIM 2) was Zemax with aiming off to 7.5e-10 in slope; against Zemax's real aiming 5.0e-4 / 7.1e-4 at 7 / 10 deg (rim rays at -0.999 / +1.034 mm on the stop, Zemax's +-1.016). The real height, not the paraxial one: Zemax's real aiming on US08964096-2 (interior stop, F/#) fills 11.792 mm, where the paraxial height is 11.890. The off-axis mirror needs its own test because oap_MPD129_real_ray_aiming's real height (12.716 mm) only just exceeds its 12.7 mm rim: it stays unfilled by accident, and a smaller pupil would fill it and say "reproduced", which #463 shows is false. Landed with #573 (Seidel with a partly filled stop), or the design's Seidel row goes from Match to Fail.

### 261225 Import: the curved front stop is filled for a finite object too (#572, evaluation #298)
D: `_real_aiming_fills_curved_front` no longer needs an object at infinity: with real aiming and an ENPD or F/# a curved front stop is filled to the real marginal height for an object at any distance (object points for a real object, beams for a virtual one). An object-space NA is filled in the same way (a later Zemax run, below). The note on an unfilled curved front names what is left: a pupil wider than the rim, a very small part of it, or one that could not be worked out (an NA with the object at infinity). Flat fronts, pupils under 0.05 of the rim, paraxial/no aiming and the off-axis mirror (#463) are as before.
W: Zemax run of 2026-12-24 (evaluation #298): US02158507-1 with its object at 300 mm and real aiming, rim rays at +-1.016334 mm on the stop at 0, 7 and 10 deg (unfilled: up to 9.4e-4 mm and 6.3e-4 in slope off); with aiming off -1.004493 / +1.028760 (7 deg) and -0.999500 / +1.034375 (10 deg), which RayCrafter still gives to 1e-8. Filled, the stop rays are within 1e-7 mm and the rim rays at the image within 1e-8 mm of Zemax's. Tested with copies of the two `system.zmx` (`tests/data/zemax`). Virtual (-300 mm), 20 mm and F/# cases agree with Optiland's real aiming to 1e-7 mm, but have no Zemax run. The other apertures and the flat front: Zemax runs of 2026-12-25 (evaluation#326, singlets with a finite object, real aiming), rim rays on the stop the same at every field: `front_stop_curved_object_na` (NA 0.3) +-13.605438 mm, the real height (paraxial 12.5794; unfilled -14.0210 / +13.2400 at 4 mm); `front_stop_curved_f_number` (F/2) +-7.746530; `front_stop_flat_finite_object` +-5.000000, so a flat front needs no fill.

### 261225 Configurations: curvature, conic, glass and semi-diameter pickups are followed (#585, evaluation #5)
D: `zmx_configurations._follow_surface_pickups` gives each such value picked up from a surface the chosen configuration changes its new value, and pickups of those in turn. A row of its own wins. A pickup is followed only where the saved values obey it as read (`CURV v 4 surface scale column`, `PKUP surface scale column`, column 0; `GLAS name 2 surface`, `DIAM v 2 surface`); else a note says the result may be wrong.
W: a double-pass file whose CRVT rows change the sign of six curvatures kept the saved configuration's on the way back: the return lenses were bent the wrong way, 11.79 mm at the image instead of 1.86. The check on the saved values is there because the format is not documented: an unknown form is named, not guessed.
X: 261223 (#524) "Pickups stay out of scope".
N: `_blocks_rays` (the note on an imported aperture) now has the trace's `RIM_TOLERANCE_MM`: a beam that just fills its aperture was said to be blocked, by 2e-16 mm.

### 261225 Review of #589: what a ZMX import refuses, warns of, or now keeps
D: refused: a length unit other than mm, and a curved face from a medium into air with no lens. Warned: FNUM type 1 and object-space telecentric (finite object), angles kept when beams leave a medium, pickups of another configuration column. A flat bare face where a medium ends is an aperture of air. A Gaussian wider than the stop keeps its width.
W: each loaded wrongly with no note. Refusing beats scaling lengths: no file in inches was at hand to check every scaled value.
D: `project_elements` writes `rectangle_mm` only where there is one.
W: 0.1.7 refuses an unknown key, so it refused every project with an aperture or window.

### 261225 Which mechanical semi-diameter (MEMA) of a ZMX file is the glass (#145)
D: only one marked as fixed (second word 1); written so for a lens with two sizes.
W: Zemax works out the unmarked ones from the clear sizes, also on Zemax-saved files where they differ from DIAM. Vendor files mark almost none, even real sizes, but their lenses are matched to the catalogue, which has both sizes.
X: every MEMA larger than DIAM: would give lenses a glass size nobody stated.

### 261225 An Edmund lens's outside size is a key 0.1.7 refuses (#145)
D: `outside_diameter_mm` in the lens's part, written only where the glass is larger than what passes light.
W: 0.1.7 refuses any key it does not know, at every level, so no added key can be made harmless to it. The way round, no key
and the size looked up in the catalogue on opening, would redraw every saved Edmund lens larger, could make its saved gaps too
small, and changes committed exports' MEMA. Thorlabs' whole-glass lenses need no key.
N: 0.1.8 was given the key before its release (kept and written back, not used), so only 0.1.7 and older are cut off.

### 261226 A cube that turns the light is written as a fold mirror in its glass, and read back as a cube (#592)
D: `c.zmx_cube` hands the fold export a bench with the diagonal as a mirror inside the block; the import makes a cube of exactly that shape again, one that turns all of the light (the file has no share), and says so.
W: the fold export then needs no signs of its own for cubes. Reading back as glass and a mirror is not possible: no mirror stands inside an element on the bench.
X: a marker comment that carries the share, kind and return pass: a second file format inside the ZMX, for a file meant for checking in Zemax.
N: only a mirror with our comment on it is read as a cube: a right-angle prism has the same surfaces, and would become a cube without a word.
