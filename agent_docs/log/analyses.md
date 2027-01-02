# analyses log

Decisions behind `analyses.md` (format: README "Maintaining these docs").


### 261123 Modelling choices in the analyses (pilot)
D: through-focus and the spot autofocus propagate traced image-plane rays in straight lines (no
re-trace). Airy radius uses NA from the traced rays.
W: each fast (<1 ms vectorised) and right for any vergence or tilt.

### 261124 f-number from the transmitted beam
D: f/# = |EFL| / diameter of the on-axis beam that gets through every lens, shown e.g. "f/1.9
(beam clipped to 10.8 mm)" when a rim cuts the beam.
W: an overfilled lens's rim sets the cone. Probably differs from Zemax paraxial F/# (system
aperture, #5); matching Zemax not the aim. No field stops yet. Cost: see gui.md "Responsiveness
first" (computed only when not dragging).
N: 261204 (#5) Rob kept it. Users are told in the `SystemSummary.f_number` docstring (links evaluation's clipped_negative_lens). Equals
Zemax image-space F/# when unclipped; where clipped Zemax ignores apertures (Float By Stop Size: stop).

### 261126 Distortion measured against the near-axis magnification (#30)
D: ideal grid scaled by the image/object ratio of a near-axis point on the IP, not paraxial M.
Corners at the farthest object point. Traced by RaCr (`c.distortion`).
W: with paraxial M a defocused image reads as distorted; Zemax and OL avoid it the same way.

### 261129 Field sweeps: footprint and RMS against field angle (#45, #46, #78)
D: the selected fld is swung in y, pivoting where it crosses SP, at the filled stop, or at its
`pivot_z_mm` (#224). RMS is about each spot's own centroid, provisionally: Rob has no firm view yet.
W: agrees with the spot diagram and the #99 table. OL's reference (primary wavelength's chief ray)
adds coma shift and lateral colour.

### 261129 2D scans in the analyses only (#108)
D: the footprint scans the chief ray over x and y angles with copies of the selected beam tilted
in x (`replace(beam, angle_x_deg=)`), never stored in a design. Rob's choice.
W: gives the 2D field of view without touching the design.

### 261129 Rays through focus are a bottom tab (#82)
D: "Focus rays" tab beside spot and through-focus, slow path, zoomable. Rob chose a tab over
turning the side view into the close-up, or a separate window.

### 261129 Teaching overlays: one list, drawn in the side view (#85)
D: `c.overlays` computes them; SV draws them (`g.teaching_overlays`, View menu, four groups).
With no stop chosen the front of the first lens stands in, and says so (Rob's choice). Pupils
from near-axis rays through the stop, not OL's EPL/XPL, which need OL's own aperture set up.
W: as in the issue. Cost when on: ~2x the fast trace (17 vs 8 ms, 6 lenses, M-series), paid
on every change so they follow a drag; nothing when off.

### 261129 Coated surfaces reflect the vendor's published limit (#88)
D: within a coating's range, a flat reflectance per surface (A, B, C 0.5%; AB, D 1%; E, E1
1.25%; V coats 0.25% within 5 nm); outside it, and for lenses not in the catalogue, bare
Fresnel. Normal incidence, along the selected fld's chief ray. Said wherever shown. Rob's
choice of rule; the V-coat band width is ours.
W: the catalogue has no reflectance curves. One value for all, or ignoring coatings, rejected.
Known effect: a step at each range edge (e.g. A coats read 72% just past 700 nm).

### 261129 GDD counts the bench's glass only (#87)
D: no extra parts (objective, AOM) and no new design setting; the input pulse duration is typed
in the window's dialog and in scripts, not saved. Footer shows one transmission and one GDD
number; per-surface detail is in the web report. Rob's choices.

### 261129 Relative illumination from conservation of energy (#50)
D: irradiance = light a patch of the scene sends through (area of the transmitted beam across
its direction, or an object point's projected solid angle) over the image-plane area the patch
maps to (chief rays turned a little in x and y), relative to the axis, aperture filled (chosen
stop, else first lens). None for a collimated output or a diverging beam. Rob agreed.
W: dropped: the solid angle of one fld's rays at the IP (Rimmer), right only where the plane is
in focus; ACT508-200-A rose to 104% at 20 deg, energy gives 76%. Both give cos^4 for a thin lens.
N: Rob: these analyses are to be checked against Zemax (not yet done).

### 261129 Wavefront, PSF and Strehl from RaCr's own rays (#47, #49)
D: phases from RaCr's launched rays and OL's `opd` (reference: 261203 #219); PSF by a sum over
the rays (#198, #236), Strehl its peak; RMS with piston and tilt removed. Rob agreed. OL's
wavefront and FFT PSF rejected: they ignore offsets (#10) and a filled stop.
W: checked: first dark ring at 0.61 wl/NA, defocus RMS, Marechal.

### 261129 Ideal lenses' optical path corrected in RaCr's wavefront (OL #1248, #47)
D: `c.ideal_lens_path` corrects the path at each paraxial lens in RaCr's traced rays; OL
unpatched (the rule: 261203 #217, 261204 and 261205 #233). Rob agreed.
W: not a monkeypatch: the evaluation repo already replaces OL's thin-lens method (ray direction
after a mirror), which would clash.

### 261129 Polychromatic MTF from RaCr's wavefronts (#89)
D: the equal-power mean over wavelengths of each complex OTF, the pupil's autocorrelation from
`c.wavefront`'s rays resampled on direction cosines, all phases at one image point. Rob agreed.
W: lateral colour counts. OL's `FFTMTF` rejected: magnitudes only, and wrong for ideal lenses off
axis. Transforming a computed PSF rejected: cutting it off biases the low frequencies.

### 261129 Image simulation: geometric, from one traced radius (#125)
D: one radius of a flat scene traced per colour and rotated, light added up picture to image;
shading from the aperture the scene fills (a filled stop, as relative illumination; a beam's own
otherwise, 261225 #582), plus what blocks the fld's own rays;
white = C, d, F unless the design is not visible; pupil places do not turn with the radius. Rob agreed.
W: fast, and enough for a symmetric design. Rejected: shading from the fld's own cone (a fixed NA
does not dim as cos^4); places turning (rings far from focus) or random per cell (grain).

### 261130 Analyses that mean nothing are greyed with a reason; Strehl when collimated (#114)
D: through-focus needs a real focus (autofocus's test), field curvature that and a fld off axis,
PSF where the rays can follow the phase (261203 #218); else empty, with a reason, in every front end. A collimated output keeps
RMS wavefront and Strehl. Rob agreed.
W: a "best focus" there was arbitrary. Rejected: gating on "collimated" (a later lens may focus).

### 261201 Nearly afocal: |EFL| over 10 times the longest lens focal length (#130)
D: with a beam collimated in and out; then EFL and BFL infinite, no f-number, as if exactly
afocal, in the summary and reports. Rob agreed.
W: collimated output alone hid a weak lens's EFL (the report did). A fixed limit (10 m) rejected:
a 300 + 30 mm telescope 1 mm off has 9 m, and a 20 m lens is no telescope.

### 261201 Afocal output: distortion measured on the leaving rays (#124)
D: if `availability.has_afocal_output` (#130's nearly-afocal test), `c.distortion` compares the
slopes (f-tan) or angles (f-theta) of the rays that leave, scaled by the angular magnification
measured next to the axis, instead of their positions on the image plane. Titles, axis labels,
the agent tool (`angular_magnification`, `measured_on_output_angles`) and the explanation say
so. Rob agreed; the same test will decide the afocal flag of the ZMX export.
W: Zemax gave 557.5 % for the 4f scan system in focal image space, the same meaningless number,
and -0.2416 % in afocal image space, which this reproduces. The divergence test of
`c.collimation` alone was rejected: a narrow beam through a weak lens is collimated too, and
that lens has a focal length and an image.

### 261201 No MTF for a collimated output; moved to `c.mtf` (#126)
D: none only if collimated with no image on the IP (`wavefront.output_is_collimated`); kept when
defocused, and for a weak lens at its focus. Rob agreed.
W: not the nearly-afocal rule (#130): a long-focus lens has an image. `c.availability` imports
`c.analysis`, so `compute_mtf` could not stay there.

### 261222 Gaussian light shows an equivalent Airy radius (#139)
D: with Gaussian light the Airy radius shown (readouts, spot circle, through-focus line, PSF,
report, agent results) is 0.61 lambda / NA times the FWHM of the Gaussian pupil's diffraction
spot over that of an evenly lit pupil, `beam_profile.equivalent_airy_ratio(F)` (1.02 at F = 2,
1.10 at 1, 1.23 at 0.7, 1.50 at 0.5; 1 for uniform, which keeps "Airy radius"). It is named
"Equivalent Airy radius" and ignores aberrations and obstructions. F is that of the light that gets
through (261222 #506). Rob chose it.
W: it equals Airy for even light and works for underfilled beams. Not chosen: the FWHM itself
(a diameter, 0.84 of the Airy radius even for uniform light, so it would replace the Airy
readout everywhere); the 1/e^2 radius (a uniform pupil's is 0.67 of its Airy radius, so the
number would shrink while the spot widens); the first dark ring (1.17 at F = 1, but at F = 0.5
the ring is very faint, 2.9). X: the first #139 decision (261202: not recomputed, labelled
"uniform pupil").

### 261202 A lens face meets the medium beside it, not air (#186)
D: `c.glass_path` takes the gap's medium on each side of a lens; `c.transmission` counts a
face against a medium as bare glass against it (kind "in a medium"): a coating is for air.
Rob asked for the interface. The medium's own absorption and dispersion: #188.
W: the trace already had glass against water; only the transmission path assumed air.

### 261202 An image in a medium: NA n' sin, EFL and f-number from the power (#188)
D: spot NA = n' sin(theta'), Airy 0.61 lambda/NA, depth n' lambda/NA^2; EFL and f-number
use 1/power (OL's f2 / n'), so an ideal lens keeps f and f/# in water. Rob agreed.
W: follows "f is the power in air" (#186); OL's f2 is the image-side focal length n'/power.

### 261202 Water's absorption from Hale and Querry; its index from Daimon (#188)
D: transmission takes water's k from OL's H2O "Hale" (`m.absorption_source`), its index
and GDD from Daimon. Rob agreed.
W: Daimon's formula has no k; Hale's index has wrong dispersion. 30 cm passes 55% at 800 nm.

### 261202 A heavily cut beam's spot is traced again where its light gets through (#129)
D: the spot's weights add up to the share of light through; under 3 rays: no focus and no
collimation (when the fit is used: 261203 #4). Rob agreed.
W: one ray looked collimated. Rejected: refusing; fixing autofocus alone; more rings everywhere.
N: gap optimisation: #193 (same fit per trial gap; gaps compared by share of light, within 10%).

### 261203 Any cut of the spot pattern fits it to the light, not only a heavy one (#4)
D: `spots.pattern_is_cut` / `fit_is_better`: a spot (and the collimation) with any drawn ray
stopped is traced again, fitted to the light (`c.pupil_fit`), and the fit is used if the opening is
round (>= 99% of the fitted pattern's drawn rays get through) or if fewer than 19 of 127 drawn rays
got through (as before). Gap optimisation keeps the 19 (it compares gaps by the share of light, #193).
Tried and rejected: fitting at every cut: a straight fold-mirror edge on a round beam (87 of 127
through) is a D, not an ellipse, and the fit left out its corners (RMS spot 7.5% off against 2%
for the plain pattern; fold_one_up and the other fold designs).
W: ACN127-020-A under a 20 mm beam passes the central 10.8 mm (37 of 127 drawn rays, 30% of the
light). Zemax's 8911 rays through reach 0.54 of the pupil's radius (the same edge: it does clip
at the back surface, as RayCrafter does, and the vignetted share agrees: 29.5% against 29.2 to 30.3%);
the drawn rings stopped at 0.50 and the Gauss-Legendre rings (r = 0.18, 0.41, 0.62) held only two inside
the edge, so the RMS spot, the radius of the light and the divergence came out 8% small (evaluation
clipped_negative_lens). Sampling, not a different clip.
N: costs the probe traces (about 3 ms, see #129) on every cut field, where it was only on heavy
cuts. `SpotResult.x.size` is no longer the number of pattern rays through: use `pattern_rays_through`.

### 261202 The MTF tab from RayCrafter's own rays (#174)
D: one wavelength of the colour MTF's method (`c.mtf`); OL's `FFTMTF` and its workarounds retired; per-axis diffraction limits of the pupil that gets through. Rob agreed.
W: OL's pupil model ignored offsets (#10), pivots in front of the first lens and mirrors (#169, #134) and cut cones (#142); ours agreed with Zemax to 0.003 (#169).

### 261202 Wavefronts sampled over the light that gets through (#174)
D: where a rim or aperture cuts the pupil, `c.wavefront` probes it (`c.pupil_fit`) and lays its grid over the light that passes. Rob agreed.
W: a grid over the whole pupil put the edge only to a grid step: cut-cone MTF cutoff 308 against 343 (Zemax 348) cycles/mm; now 346 at NA 0.04 and 0.3 alike.
N: costs a probe and a second trace only for a cut field (about 20-30 ms); uncut designs are unchanged to 1e-9. Edge placed to about 0.5% of the pupil radius, so cutoffs come out 0.5% low.

### 261203 A spot's numbers come from Gauss-Legendre rings; hexapolar rays only drawn (#170)
D: `c.spot_pupil`: spots trace hexapolar rays (drawn, weight 0) plus 6 Gauss rings in r^2 of
6i rays (the numbers). Non-drawing measures (foci, distortion, crossings) trace the rings alone;
collimation and gap optimisation keep the drawn ones for the rim. Rob chose hexapolar drawing.
W: area-weighted rings were up to 32% off (AL7560); Gauss within 0.01% of a 30x64 sum on every
evaluation design; no measurable fast-path cost. Rejected: Gauss rings drawn (no rim ray, uneven).

### 261203 A finite object imaged at infinity: distortion on the leaving rays (#166)
D: an object point's output is afocal (`availability.images_at_infinity`) if collimated and its
on-axis image is over 10x the longest lens f from the last lens; distortion then compares output
slopes with object height (scale 1/f); EFL and f-number still quoted; ZMX export ticks Afocal
Image Space. Rob agreed. Zemax check: #203.
W: the image plane's distance set the scale (-30 or -40 for one objective). The #124/#130 rule
keeps one notion of "afocal". Checked by reversibility on AC254-050-A (1e-4 %).

### 261203 Afocal f-theta distortion follows Zemax: tan(leaving angle) against m * angle (#211)
For a collimated output Zemax's f-theta is tan(theta_out) / (m theta_in) - 1 (its "Real" and
"Ref. Cosine"); RaCr had theta_out / (m theta_in) - 1, 7.53 % against 4.82 % on
keplerian_telescope_no_eye. Decided (Rob) to report Zemax's number, with the plot title saying
"output tan θ vs m·θ" so the meaning stays clear. Focused images are unchanged. The f-theta grid
for an afocal output now holds slopes, so its axis labels are the f-tan ones.

### 261203 Field curvature is Zemax's: rays beside the chief ray (#215)
D: `compute_field_curvature` gives the tangential and sagittal focus of rays 1e-3 of the beam
radius either side of the chief ray (Coddington), along z from the chief ray's point on the IP;
blocked rays beside the chief ray still count, a blocked chief ray gives NaN. Rob decided on
Zemax's definition.
W: the best focus of a whole fan mixed in spherical aberration and coma (4-9 mm off Zemax on the
flipped aspheres and the biconvex singlet; 1.5-2.5 mm on the fold designs, where the cause was the
same, not the folds). Now within 0.005 mm of Zemax's plot.
N: image in glass or water: shift in air, ~1/n of that in the medium (Zemax: -0.08434 mm on
paraxial_excitation_chamber, ours 0.1316/1.56). The real_lenses lesson's field curvature numbers changed (tangential 2.37 -> 1.81 mm at 10 deg).

### 261203 Ideal-lens path: the integral of the bent rays, not one fitted sphere (#217)
D: `c.ideal_lens_path` adds, at each paraxial lens, the line integral (origin, slope fit: 261204
and 261205 #233) of (n' L' - n L) . dr (L the direction cosines before and after, from n' tan' = n
tan - r/f), 16-node Gauss-Legendre along each line. Same as a fitted sphere for any stigmatic
light, tested. No extra rays. Rob: match Zemax if not costly.
W: measured on Zemax's per-ray OPD (`PARM 2 1` is OPD mode 1, which "integrates the actual phase"),
rays at Zemax's pupil points, exit-pupil sphere as #219: rms difference 0.02 waves on a Galilean and
a Keplerian telescope with an ideal eye (RMS wavefront 5 and 9 waves) against 0.24-0.27 for the
fitted sphere, and 0.002-0.02 against 0.015-0.035 on SMOD4.5 at 6.5 and 10 deg. Tried and
rejected: integrating with each ray's own slope held fixed along the line (7 waves off), the sphere
of a parabasal ray (mode 0, 0.2-0.4 off). The path of the line (pupil line of true rays,
straight line in the lens plane) makes no difference.
W: Zemax's ray bending is Optiland's, n' tan' = n tan - r/f, in air and in media; leaving slopes
agree to 1e-15 on every ideal-lens evaluation design. The #217 Fail rows were not the lens: finite
objects fill the pupil differently (#220), and RMS wavefront uses a different reference (#219).

### 261203 Phases about the exit pupil's reference sphere, as Zemax's OPD (#199, #219)
D: `c.wavefront` takes each ray to the sphere centred on the chief ray's image point through the
exit pupil (radius = pupil distance / N of the chief ray, negative for a virtual pupil), not to
the plane wave at that point. The PSF, Strehl ratio, RMS wavefront, MTF and the autofocus by
wavefront all use the one phase. Rob: match Zemax. (Decided here, not in #219 as planned, because
the MTF of the fold designs at 2 deg, 0.12 off, was this term.)
W: per ray it reproduces Zemax's OPD to 1e-7 waves (fold_one_up 2 deg), 1.6e-5 (object under a
coverslip, virtual pupil), 1e-4 (Galilean telescope with an eye, virtual pupil). The old phase
dropped s^2 / 2 R for a ray s from the chief ray. Fold designs at 2 deg: MTF difference 0.12 ->
0.012, RMS wavefront through the cut pupil 0.392 -> 0.353 (Zemax's map 0.347). The finite pupil
only matters where the spot is not tiny against R, so on-axis and fine images are unchanged.
N: Strehl against Zemax's Huygens PSF does not follow: fold_one_up 2 deg 0.096 -> 0.090 (Zemax
0.077), object under a coverslip 0.959 -> 0.954 (0.961), fold_clipping_mirror 0.190 -> 0.201
(0.157; #198). Left: fold_SMOD45/`SMOD4.5` (the last element is an ideal lens: per-ray OPD
differs from Zemax's by 0.019 waves RMS at 10 deg in smooth fourth-order terms) and the
asphere_Edmund67248 1 deg MTF (0.02: unchanged by the sphere or by finer sampling).

### 261203 The exit pupil of a galvo beam (merge of #199 and #210)
D: `exit_pupil_distance_mm` zeroes `offset_x_mm` as well as `offset_mm` before it launches the
chief ray just off the axis. W: the two branches were each green: #199 removed the beam's offset
(y only) and #210 then gave galvo beams an x offset (the mirror's pivot is off the axis), so the
"on-axis" chief ray still started off the axis, found a pupil at +0.9 mm instead of the scan
lens's -753 mm (virtual) and put the reference sphere about the wrong point. TWINKLE scan lens RMS wavefront (-8 deg) 0.096
against Zemax's 0.057 waves, excitation 0.0003 against 0.0045; both are Zemax's again. Test: the pupil is the same
with the beam offset or tilted sideways (`test_wavefront.py`).

### 261205 Ideal lens: the slopes are fitted to RaCr's own sampling, not the caller's rays (#233)
D: `c.ideal_lens_path.path_correction` no longer fits the slopes of the rays of the trace it corrects. `slope_fits`
traces `SAMPLING_RINGS` = 12 hexapolar rings (469 rays) of each field's whole pupil to the end of the system,
fits every ideal lens's arriving slopes with `fit_slopes` (rays stopped in front of the lens left out; those
the lens or later surfaces block kept, so the caller's rays lie inside the fit), and keeps the result per
(repr of the state + the whole design of an `EvaluatedState`, repr of the field), 64 entries (a field sweep has 33; a call keeps the fits it needs even when it has more than that). The caller's rays
only evaluate the polynomial (`SlopeFit.slopes`, tensor form, faster than building every term). `path_correction`
takes `lights`, not `arrived` and `wavelengths_nm`.
W: the phase of a ray moved with the other rays traced with it (by the fit's tolerance, 2e-4 waves, and by far more
for a fan alone: a line of rays does not fix a 2-D fit), so the evaluation had to trace fans together with the
full set. Rob: unbiased, low-noise comparison of designs; no per-caller dependence.
Numbers: probe `ideal_lens_behind_aberrated_singlet` per-ray rms difference from Zemax mode 1 at 0, 5, 10 deg:
unchanged, 0.00007, 0.029, 0.243 waves (tangential fan 0.0001, 0.0003 at 5, 10 deg; a sagittal fan traced alone now equals
its value in the full set to 1e-9 mm). Cold `trace_wavefronts` time (fit not remembered), 65 / 33 rays across:
fold_SMOD45 (5 fields) 40 / 18 -> 39 / 21 ms, Galilean 30 / 12 -> 20 / 12, Keplerian 43 / 16 -> 25 / 16, the probe
288 / 112 -> 114 / 85 ms (it needs degree 14); remembered, a repeat is faster still. Evaluation (compare on every
ideal-lens design, analyze + compare SMOD4.5, scan_and_tube_lens, scoreboard): every number moved by 5e-6 or less,
scoreboard unchanged; the probe's compare takes 17 s, was 108 s.
N: the off-axis difference (0.029 / 0.243 waves, an x^2 and x^2 y term in lens coordinates about the chief ray,
cubic in the field, zero on the tangential fan) is Zemax's integration path through a non-conservative field, not a
RaCr error: nothing in 261204's list reproduces it (the rule: 261222 #510), and RaCr's straight line from the lens's axis point is as
defensible a choice. The probe's all-rays and sagittal rows stay partial/fail on the evaluation side.

### 261204 Ideal lens behind an aberrated beam: converged fit, origin at the lens axis (#233)
D: `c.ideal_lens_path`: the slopes' polynomial is Chebyshev, of the lowest degree (<= 16) that follows them to
1e-7 mm of phase (`fit_slopes`; was fixed degree 4, which left 0.56 waves of Zemax's 58 on axis); the line
integral starts at the lens's axis point where the beam covers it, else at the beam's middle (was always the
middle). Probe `ideal_lens_behind_aberrated_singlet`, per-ray rms difference from Zemax's mode 1 at 0, 5, 10 deg:
0.556, 0.567, 0.679 -> 0.00007, 0.029, 0.243 waves (tangential fan 0.0001, 0.0003 at 5 and 10 deg; all the rest is
sagittal, an x^2 y term growing as the field cubed). Evaluation scoreboard (round-2 branch): probe RMS wavefront
against field and the tangential fan fail -> partial, nothing else changed verdict (fold_SMOD45 per-ray 0.0244 ->
0.0236 at 10 deg, Keplerian 0.0241 -> 0.0205, Galilean unchanged, SMOD4.5 within 1e-4 waves).
W: the 0.079 / 0.33 waves that degree 10 left off axis are not the fit (10 and 14 agree to 0.0004). They are the
path: the change in direction cosines has a curl once the light is aberrated, so the phase the lens adds
depends on the line it is integrated along. Tried against the probe's Zemax per-ray OPD (all rays, 5 and 10 deg):
straight lines from the middle 0.079 / 0.330, from the chief ray 0.073 / 0.303, from the vertex 0.029 / 0.242;
x then y 1.2 / 2.8, y then x 0.57 / 1.4; a line along the pupil radius from the chief ray with real rays traced
along it (Chebyshev in the line parameter) 0.07 / 0.28; the least-squares potential of the change (no path at all)
1.5 / 3.5; the ray's own arriving slope held fixed 200 waves; any single starting point of straight lines at best
0.020 / 0.133 (not a real point of the lens); the pupil radius from a different pupil point 0.020 / 0.136; a dogleg
vertex -> (0, a y) -> ray at best 0.025 / 0.19 (a = -0.1 to -0.2); the reference sphere: Zemax's exit pupil distance is
RayCrafter's (30.68549 mm), and its radius would have to be 31.8 / 34.2 mm to cancel the difference at 5 / 10 deg
(and still leaves 0.025 / 0.20). What is left is an x^2 y term in the pupil (it vanishes on the tangential fan, as it must by symmetry), so
it is Zemax's path, not documented (found since: 261222 #510).
W: the vertex as origin only where the beam covers it: for a beam 10 mm off the axis (Galilean telescope after the
first lens, radius 2.9 mm) a line from the vertex runs through slopes no ray gives, and its per-ray phase is
0.06 (clamped to the beam's edge) to 0.11 (the vertex itself) waves off Zemax, against 0.023 from the middle.
N: left: probe 5 and 10 deg still fail (0.029, 0.243; partial is 0.02). Zemax's path needs a Zemax run that records
the lens plane (ray intercepts and the phase added at the Paraxial surface, not only the OPD at the image).
`degree_check` of evaluation's `opd_probe` sets `POLYNOMIAL_DEGREE` (now the highest degree allowed, no longer
the degree used).

### 261203 The PSF sums the sphere's wavelets, not plane waves along the rays (#198)
D: `PupilWave.intensity` (so the PSF picture and the Strehl peak) takes each ray's direction as
that of the line from its point on the exit pupil's reference sphere to P (`wavelet_l/m`,
`psf_cosines`): the Huygens integral of the phases on that sphere. `cosine_l/m` (the ray's own)
stay for the RMS wavefront's tilt, NA and best focus (the MTF too until 261223, #558). `compute_psf(state, pixel_um)` /
`Bench.psf(pixel_um=)`: the picture on a grid of that pixel with P in the middle one, and
`strehl_on_grid` its largest pixel, which is how Zemax's Huygens PSF reads its Strehl ratio.
Rob: match Zemax, physically right.
W: Zemax's Huygens PSF of `fold_periscope` and `fold_out_of_plane` (2 deg, an even number of
mirrors) agrees with it to 0.003 over its 128 x 128 grid, against 0.040 with the rays' own
directions (the image was 8 um too near the axis). The two differ by the ray's transverse
aberration over the pupil distance, so only where the spot is large against it (60 um at 39 mm
here); every other design's PSF agrees to 0.005 either way. The phase at P is that on the sphere
either way. The tilt behind the RMS stays in the rays' cosines: Zemax takes it out in pupil
coordinates, which the rays' cosines match better than the sphere's would (0.353 / 0.209 against
0.343 / 0.198, for Zemax's map 0.347 / 0.207). The rays' own directions depend on an arbitrary point
(moving the sphere's centre 0.02 to 0.1 mm swung a cut beam's Strehl over 0.169 to 0.272); the wavelets do not.
N: what #198 found in Zemax, none of it copied. (1) Its Strehl is the largest pixel of its PSF
grid: `cut_cone_object_point` 1 mm, our PSF equals Zemax's pixel for pixel (0.1334 on the chief
ray's pixel, 0.133 in Zemax), but its peak, 0.172, falls 0.9 um between 2 um pixels. (2) Its
Huygens PSF sums over the reference sphere of the opposite sign (its Wavefront Map and OPD are
right) whenever its reported exit pupil position is positive: `fold_one_up`, `fold_one_away`,
`fold_clipping_mirror` (one mirror: +39 mm, though the pupil is real) and
`immersion_object_under_coverslip` (+1.4 mm, virtual) agree with us to 0.002 to 0.006 over the
grid with the sign reversed, and not otherwise; where it is negative (`fold_periscope`,
`fold_out_of_plane`, -39 mm) to 0.003 as it is. So the same optics give Strehl 0.089 through two
mirrors and 0.077 through one. Reversed, our Strehl: `fold_clipping_mirror` 2 deg 0.157 (Zemax
0.157); `fold_one_up` 0.0903 (0.0898); coverslip 0.954 against
0.961 (0.962 reversed).

### 261203 Zemax's FFT MTF against ours on fast aspheres (#199)
D: no change to `c.mtf`. W: the MTF rows of the aspheres and fold_SMOD45's growth with field
angle are Zemax's FFT method (pupil index taken as linear in l, m): reproduced on our own
wavefronts to 0.002 to 0.005 with no tuning; unchanged by 129 to 513 rays, oversampling 2 or 4,
the sphere (#219) and #198. The difference tracks how far Zemax's own L, M depart from a plane in
px, py (`rays_at_image.csv`: 0.012 for ACL2520U 0 deg, 0.024 at 1 deg, 0.011 Edmund 1 deg,
0.0057 AL2550G; designs under 0.003 differ by under 0.002). X: the index-linear MTF as our method (matches Zemax, loses tilted fields and cut
pupils); weighting by the pupil's area in (l, m) (nearer the Debye sum, 0.07 worse against Zemax for an ideal lens on
axis). N: not explained, fold_SMOD45 10 deg sagittal: index-linear 0.068 against our 0.097 (the
tangential one is explained, 0.0856 -> 0.0138); the Debye sum disagrees with both there by 0.12 to
0.16. Proposed in the evaluation: compare with Zemax's Huygens MTF where the nonlinearity is over
0.005.

### 261203 Seidel, wavefront map and OPD fan, encircled energy, incident angle: report only (#229)
D: four Zemax analyses we lacked go into the web report and `PLOT_KINDS` only; no window tab yet.
W: Rob's choice; where they go in the window waits on the layout question (#230).

### 261203 Seidel signs: Zemax's (#229, #232)
D: `c.seidel` gives minus OL's `third_order()` S1-S5, so S1 > 0 for a simple positive lens, and
OL's own CL, CT (CL = -h^2 phi/V for a positive lens).
W: Zemax's signs, so the card reads as Zemax's Seidel window. For S1-S5 they are Welford's (OL's
are minus them: S4 = -H^2 phi/n on LA1509-A). For CL, CT Zemax prints minus Welford's: the
evaluation's Zemax runs (refractor_achromat_4in_f10, the triplets, SCTs) had our Welford CL, CT
negated on every surface. Rob agreed to Welford's (261203), then to Zemax's colour sign
(261222).

### 261203 Seidel refused for an ideal lens in front of the EP (#229, #232)
D: a plain ideal lens in front of the EP gives a reason, not coefficients (one with aberrations
is read: optics.md 261208).
W: OL gives its paraxial surface no third-order terms, so the sums would be silently wrong.
Adding a perfect lens's thin-lens terms is left to #232. Rob agreed.

### 261203 Wavefront and RMS wherever the image plane is; PSF only where the rays can follow (#218)
D: `c.wavefront` no longer refuses the wavefront, RMS and sweep for a non-collimated output with the
image plane far from any focus (`has_image` false): they are Zemax's, defocus included. The PSF and
Strehl are tried and refused with `OUT_OF_FOCUS_PSF_REASON` (RMS still given) where the 129-ray grid
cannot follow the phase (`LARGEST_PHASE_STEP_WAVES`). Collimated outputs keep the plane-wave form;
the MTF's "far from any focus" refusal is unchanged. Rays that miss the reference sphere get no
sphere term (Zemax's); a beam's pivot is honoured when finding the exit pupil. Decided by the
/zemax-loop worker on Rob's "compute it as Zemax does"; Rob to confirm.
W: relay_custom_spha RMS 139 -> 7.642 waves (Zemax 7.613, map; 7.660 its operand), per ray 1e-4
waves; twinkle_collection per ray 0.0006 to 0.006 waves of 300 to 1160 at 0 to 8 deg, map RMS 0 deg
310 against 303, 8 deg 760 against 771 (a 65 grid on a step of 1700 waves at the sphere's edge).
Rejected: raising the collimated limit, or a sphere about the virtual focus (neither is what Zemax
does, and the 1000 urad rule would still leave an in-between output). A plane across the ray for
misses (the old fallback) was 9 % off on the relay.
N: Zemax makes the PSF refusal moot there (no Huygens PSF asked); `compare_raycrafter` still reads
the PSF's refusal as the wavefront's (evaluation change proposed in #218).

### 261204 What Zemax's Paraxial surface adds, from its own lens-plane numbers (#233)
(The rule was found later: 261222 #510.)
D: no code change to `c.ideal_lens_path`: the 0.03 / 0.24 waves (5 / 10 deg) stay. Zemax run 5
(`rays_at_paraxial_surface_3.csv`: 4921 rays a field, intercepts, directions and OPTH before and after
the lens; mode 0 too) was analysed; test with a fan of its numbers added (`test_ideal_lens_path`).
W: verified exactly: the bending is n' (slope after) = n (slope before) - (x, y) / f (3e-16); the added phase
is OPTH after - OPTH before - the distance travelled (air 1.0), and with it Zemax's image OPD is rebuilt from
its path at the lens (plus straight propagation to the image and the exit-pupil sphere about the chief
ray's image point, radius sqrt(exit pupil distance^2 + chief height^2)) to 4e-12, 5e-7, 3e-5 waves at 0,
5, 10 deg, so this is the phase that enters the OPD. Found: it is exactly 0 at the chief ray of every
field (not at the lens vertex); its gradient equals (L' - L, M' - M) (the change in direction cosines)
to 1e-7 mm per mm on axis and 1.7e-4 / 2.9e-4 (5 deg), 4.0e-4 / 6.8e-4 (10 deg) off it, all of it
perpendicular to the line from the vertex but for a x^2 y term; on the tangential fan it is exact. Zemax's
path_before + gap is the arriving wave's OPL W with grad W = (L, M) to 1e-7, so phase + W is a
potential of the leaving direction cosines. It is not a local function of a ray's intercept and
direction: own arriving slope held fixed (the ideal-lens formula with the ray's own direction) is 0.1 mm
(200 waves) off on axis; slopes growing linearly from the axis 0.013 mm; the plane-wave potential
D0 - D - L.r likewise; mode 0 is not Optiland's formula nor any of these either (it differs from
mode 1 by 0.04 mm at the edge on axis). On axis it is the radial integral of the change to 1e-7.
Off axis it equals the straight-line integral from the vertex (less its value at the chief ray) to
0.029 / 0.243 waves, and none of the following does better: lines from one point (best 0.020 / 0.133,
the point not on the lens), lines radial in the pupil or in the coordinates of the surface before, in the
directions before or after (from the chief ray, or from a best origin: residual in the gradient
along the line 2e-4 to 5e-4 against 4e-7 on axis), x then y, y then x, tangential axis then an arc
about the vertex or chief (5 to 13 waves), the mean over 120 starting points (0.45 / 1.2), a
discrete chord sum along the hexapolar spokes (2.7e-4 mm on axis), least squares in lens or pupil
coordinates (1.5 / 3.5), the derivative in px or py alone (1.4e-3 against a phase slope of 1.8).
N: the rule is therefore a path integral close to straight lines from the vertex but not any family
above; Zemax's source is closed. Left for Rob: ask Zemax (or find the documentation of the Paraxial
surface's OPD mode 1) how it integrates; or accept 0.03 / 0.24 waves as a tolerance reason in
evaluation (Zemax path, 52 and 42 waves of OPD). The all-rays and sagittal rows cannot reach 0.005.

### 261204 Energy-conserving pupil amplitude in the PSF, Strehl and MTF (#236)
D: `PupilWave.psf_ray_weights` = amplitude x sqrt(J / N^e) in the PSF sum and
`PupilWave.cosine_amplitude` = amplitude x (J N^e)^-1/2 for the MTF's pupil (`c.pupil_density`),
J from the cosines on their grid (whose: #580). e = `OBLIQUITY_EXPONENT` = 0 (thin screen); the scalar
Debye integral is e = 1. Strehl search centres and the encircled energy's Parseval integral
follow the new weights. RMS wavefront, tilt and best focus: 261205 #244.
W: the PSF summed equal-amplitude rays (1 / J in (l, m)) and the MTF an even pupil (J^0); at NA 0.64
an ideal lens has J over 2.8x. Axis of fold_SMOD45 at 100 cycles/mm: 0.914 -> 0.871 (e = 0), 0.859
(e = 1); Zemax FFT 0.914, Huygens 0.828. e = 1 moves the fast aspheres on axis 0.01 from both
Zemax MTFs (Edmund67248 0.001 -> 0.011), which leave N out, so e = 0 until Rob chooses.
N: the evaluation's rule against Zemax's MTFs must change with this (see #236): no Zemax MTF is a
reference for an ideal lens at high NA.

### 261204 Footprint diagram: a standard analysis on any surface (#238)
D: `c.footprint_diagram` is Zemax's Footprint Diagram, for any surface chosen from a list, with a
tab of its own (drop-down, legend, clear aperture, Zemax's numbers); the old "Footprint" tab is the
"Field of view" tab (plot kind `footprint` keeps its name). The back aperture's trace
(`trace_to_surface`) is reused, so both agree; the back aperture tab and right-click stay.
W: Rob: footprint plots must be obvious, not found by right-click, as the SMOD author used them.
Default surface: back aperture, else stop, else the first lens (the implicit stop), else the image.
N: Fields are traced at their own wavelengths; `wavelengths_nm` (API and tool only) traces each at
the ones given. The window has no wavelength choice yet.

### 261204 Footprint diagram draws each field's rim only, as Zemax (#238)
D: Zemax's Footprint Diagram traces rays round the pupil's perimeter only (FootprintDiagram2.png: a ring per field), so the plot, window and report draw the rim rays by default; "Fill beams" (off by default; `fill_beams=True` in `Bench.plot`/`draw_named_plot`) adds the area rays. The area rays are still traced: extremes, max radius and the share inside are unchanged.
W: Rob: on the 4f scan system the points covered the whole area, unlike Zemax's circle at the back aperture.

### 261204 The drawn ring count of a spot is a parameter (#246)
D: `spot_pupil(rings=SPOT_RINGS)`, `trace_fast(spot_rings=)`, `refit_sparse_spots(rings=)`, `Bench.spots(rings=None)`; the GUI default stays 6 (127 rays).
W: Zemax's spot plots use 10 rings (331 rays) so dots did not line up and only rings 3 and 6 paired with Zemax's 5 and 10. Drawn rays have area 0, so RMS and centroid are unchanged by `rings` (tested).
N: only `Bench.spots` exposes it; other analyses keep 6. Ring r has 6r points from angle 0, as Zemax's and evaluation's `hexapolar_index` (checked against a Zemax rays_at_image.csv).

### 261204 A Zemax ray fan loses the first open point after a stopped ray: no RayCrafter change (#258)
D: nothing changed in the fan. twinkle_collection at +-8, +-10 deg and US005899585 at 21.6 mm end 0.01 to 0.03 of the pupil from Zemax's at the low end only (and the +-8 windows are not mirror images in Zemax) because Zemax draws fan point k only if rays k and k-1 are both unvignetted. This reproduces all 11 fans of both designs, every blank and every drawn point.
W: not the aiming (RayCrafter's and Zemax's fan errors at the same py agree to 0.2 nm, 3e-7 um at +-10 deg) and not a rim (all 5044 hexapolar rays at +-8 and +-10 deg have the same stopped status as Zemax's `vignetteCode`; `vignetteCode` is only 0 or 1, not the surface, so Zemax's own stopping surface cannot be named). RayCrafter's ends are the filter's rim (surfaces 12 and 13) at one end and the 2.5 mm image opening at the other. The comparison must allow for the dropped point (evaluation side).

### 261204 Tilt: pupil coordinates for a collimated output only; plane across the chief ray (#243, #219)
D: Rob: "Yes. switch to Zemax." (#243, #219). A collimated output's phases are on a plane across the chief ray
(`_on_plane_across_chief_ray`) and its tilt is a plane in pupil coordinates (`PupilWave.tilt_in_pupil`, set by
`against_plane_wave`). Where there is an image the tilt stays a plane in the rays' cosines.
(As if focused there by a perfect lens; its focal length changes neither Strehl nor RMS.)
W: Zemax's own RMS operand: focused designs match the cosine plane to 0.15 % (AL7560 1 deg 6.5595 against 6.5700;
pupil plane 6.8737), so switching them too (the first build) made five scoreboard rows worse (partial to fail: Galilean
and Keplerian with eye, three aspheres, ideal_lens_behind_aberrated_singlet). Collimated Keplerian, 0.75 / 1.2 / 1.5 deg:
2.344 / 5.749 / 8.349 -> 2.3147 / 5.693 / 8.316 (Zemax 2.3187 / 5.7018 / 8.3290; 129 grid, 2.3164 at 257).
The US005899585 21.6 mm "Zemax 2.323" is the evaluation's own pupil plane fitted to Zemax's map (Zernike listing
2.290), not the operand; RayCrafter keeps 2.457 there (cosines). Rob to confirm the split.

### 261204 RMS wavefront over a cut pupil: edge rays and the exact integral of a linear wavefront (#261)
D: where a rim cuts the pupil, `trace_wavefronts(edge_rays=True)` (used by `compute_psf` and `compute_wavefront_map`
only) traces rays on the edge of the light and integrates the wavefront as piecewise linear over the lit triangles
(`c.rim_quadrature`, `PupilWave.nodes`); the PSF and sweeps keep the grid (the MTF uses the edge rays' places, #579). Worker's choice, Rob to confirm.
W: the grid's staircase put the rim to a cell: 15.12 mm 0.9959 (65) vs 1.0124 converged, -1.6 %, and the sign and size
depend on where the grid falls (phase average over shifts = converged; the box-anchored phase is the minimum), so
more rays only converged slowly. Now 65: 1.0146 map (+0.2 %), 1.0131 reported at 129 (+0.07 %); 21.6 mm 2.4586 / 2.4567
(converged 2.4561). Cost 0.2 s a cut field (bisection: 6 launches), so it is not in sweeps.
N: rejected: cell-centred or shifted grids (the same noise), row or column trapezoids with exact ends (tips where the
rim runs along the rows), lumped weights alone (overestimate a steep rim by +1 % at 65), centroid rule alone
(interpolation error of a balanced aberration: cut_cone -1.5 % at 33). Only the lumped plus centroid blend that is exact for
linear wavefronts stays (error at 65 under 0.3 % on every cut field of the evaluation but twinkle_collection, whose
wavefront jumps by thousands of waves from ray to ray at any grid and is left as it was).

### 261205 A blocked chief ray is still the wavefront's reference; the step far from focus is Zemax's (#235)
D: `c.wavefront._trace_lights` takes the reference (sphere centre, zero of the phase, direction) from the chief ray
even where an aperture blocks it (Optiland keeps tracing a blocked ray); the mean of the rays through only if the
chief ray misses a surface (non-finite). The step where rays leave the exit-pupil sphere (#218) is kept: no change,
no continuity fix. Rob: match Zemax; unbiased, low-noise comparison, not exact agreement.
W: twinkle_collection +-10 deg (chief ray blocked in both): per-ray phase against Zemax's `opd` 1412 waves rms off
with the mean of the rays, 0.0026 with the chief ray; fitted map RMS (513 grid) 582.5 -> 510.1. At 0, 4, 6, 8 deg RayCrafter
traced at Zemax's own 64 x 64 map nodes (entrance pupil px = (column - 32) s, py = (row - 32) / 31, s = 1/31 at 0 deg and
2.9/31 at 10 deg: the map is drawn over the exit pupil's footprint) gives the node values to 0.001 waves (0.025 at worst) and
the fitted RMS to 1e-5 of Zemax's: 302.60, 409.38, 568.89, 771.16, 527.85 (10 deg) against Zemax's 302.60, 409.38, 568.89,
771.17, 527.85. So the physics is Zemax's and what separates the evaluation's numbers is the sampling of a step of R = 0.93 mm
(1700 waves): converged RMS (513 to 2049 across) 308.0, 401.1, 576.3, 771.7, 510.1 at 0, 4, 6, 8, 10 deg, Zemax's grids
-1.8, +2.1, -1.3, -0.1, +3.5 %; shifting a 64-grid by up to half a cell moves the RMS by sigma 0.9, 1.2, 0.9, 0.6, 1.9 % (0 to
8 deg 65 across: -0.7, -0.6, -1.1, -0.4 % from converged, our own noise). Zemax's numbers there are the noisy ones.
X: 261203 "Wavefront and RMS wherever the image plane is": with a chief ray blocked the reference was ours, not Zemax's.
N: the evaluation's "RMS wavefront against Zemax's Wavefront Map" on twinkle_collection cannot pass a 1 % rule at 64 x 64
whatever RayCrafter does (not implemented here; evaluation side: not comparable, or compare the maps node by node).
Other designs: only twinkle_collection and twinkle_excitation (1e-6 of RMS) change.

### 261205 RMS wavefront of an apodised beam is weighted by amplitude, as Zemax's (#244)
D: `PupilWave.without_tilt`, `nodes` (so `rms_waves` and the map's RMS), `best_focus_offset_mm` and `compute_wavefront_map`
count each ray by its amplitude (sqrt of brightness), not its brightness. Strehl, PSF, MTF and the RMS spot keep the light. Rob chose Zemax's convention.
W: Zemax's RMS wavefront (centroid) from its own rays: Gaussian no_stop 0.1042 (amplitude 0.1050, intensity 0.1108, unweighted 0.0980), overfilled 0.1378
(0.1381, 0.1419, 0.1340), SMOD4.5 0.85 um 10 deg 0.1637 (0.1631, 0.1525, 0.1671). The issue's first proposal (unweighted) does not match.
N: RayCrafter, SMOD4.5 0.85 um, 0 / 5 / 10 deg: 0.0094 / 0.0349 / 0.1451 -> 0.0089 / 0.0384 / 0.1538 (Zemax 0.0090 / 0.0391 / 0.1637).

### 261205 Image simulation and Seidel follow the evaluation plane (#249)
D: image simulation is imaged at the EP (inside `prepare_image_simulation`, so the window, tools, `Bench` and plots all follow); Seidel sums at the EP are over the surfaces in front of it, the pupil, stop and full field those of the whole design, so with the plane behind the last lens they are the design's own and they do not change as it moves along a gap. Rob decided to fix both (2026-12-05). The detector and footprint diagram stay at the image plane.
W: a surface's Seidel coefficient depends only on the surfaces before it; the cut-off optic would have lost a stop behind the plane, so the whole design is built and its rows kept. A stop behind the plane aims the image simulation's light too, so its copies carry the change to `whole_design` (`_replaced`: before, `replace` left the aimed copy with the original fields and source plane). The Seidel plot says "Sum to the plane".

### 261206 Seidel adds an even asphere's r^4 term (#237)
D: `compute_seidel` adds 8 A4 (n' - n) h^p hbar^q to the rows' S1, S2, S3 and S5 for each even asphere, over Optiland's sums. Retired 261222: Optiland 0.7.0 counts the term itself; `_asphere_terms` deleted.
W: OL's third-order code uses only the conic constant, so S1 was wrong by the whole r^4 term (AL2550G: -0.110 against Zemax's -0.0275; behind the stop S2, S3, S5 too). Done here, not by changing K to K + 8 A4/C^3, because that has no value on a flat aspheric face. All nine asphere designs in the evaluation now agree with Zemax's per-surface table to the 6 printed decimals. Remove `_asphere_terms` when the OL fix (evaluation patch `seidel_asphere_terms`) is released and pinned.

### 261206 Vignetting with the evaluation plane in front of the stop (#263)
D: `stop.stop_holder(state)` is the design that holds the stop (the whole design for a cut-off one); `c.vignetting` and `c.image_simulation` read the stop's index and name there.
W: `with_stop_filled` already fills the stop in the whole design and cuts it, so the rays were right, but `_find_illumination` looked for the stop in the cut-off design, where it is not, and hit its own assertion.
N: no Zemax number: the fix only names the stop and lets the relative illumination run; between ideal lenses it equals the whole design's (`test_vignetting`).

### 261206 RMS wavefront of an uncut pupil from polar Gauss-Legendre points (#271)
D: `with_quadrature` traces an uncut, smooth field a second time at `c.pupil_quadrature.polar_nodes` (12 rings Gauss-Legendre in r^2, 36 spokes) and `PupilWave.nodes` integrates the RMS over them, in `compute_psf`, `compute_wavefront_vs_field` and the map's RMS without tilt. The grid stays for PSF, Strehl, MTF and non-smooth pupils (cut ones: 261222 #298). Amplitude weighting (#244) unchanged. Chosen by the worker; Rob has not been asked.
W: the grid RMS was 1.0 to 1.5 % short at 33 across (15 rows partial, evaluation #141 B). 48 x 160 points agree with 12 x 36 to 1e-8 on the default bench, to 1e-5 on aspheres up to 72 waves and US designs; 6 x 16 would do, 12 x 36 is the margin and adds 1 to 10 % to the sweep. Rejected: raising the grid (129 across costs 13 s in the sweep and is still 0.15 % short), edge rays on every field (only fix the rim).
N: `wavefront.py` was about 1270 lines (soft limit ~1000; 1173 before this); the quadrature itself is a separate module. Done (move only): `compute_psf`, `compute_wavefront_vs_field` and their two result classes are in `wavefront_results.py` (264 lines); `PupilWave`, with what is summed over its rays, is in `pupil_wave.py` (676 lines, moved 261225 when `wavefront.py` had 1647), and `wavefront.py` traces the rays and fills it in (about 1050).

### 261206 Seidel allowed with a black box behind the evaluation plane (#276)
D: `_unavailable_reason` refuses a black box only if it is in the cut at the EP (in front of it), as it does an ideal lens; with no EP every lens is in front, so a box still refuses. The rows kept are those in front, so they equal the design's without the box (`test_seidel`: box behind, rows equal; box in front, refused). Report and Bench use `unavailable_reason`, so they follow with no change of their own.
W: Rob approved (2026-12-06, release review of v0.0.10): a box behind the plane is not in the light being summed, as an ideal lens is not.

### 261206 Wavefront autofocus and the tolerancing refocus use the RMS's quadrature (#275)
D: `PupilWave.focus_parabola` (variance a + 2 b t + c t^2 for a plane moved t along the axis, over `nodes`, amplitude-weighted) replaces the tolerancing's own `_focus_parabola` and the ray sum in `best_focus_offset_mm`. `focusing._wavefront_focus_z` traces with `quadrature=True`; `tolerancing.evaluate_build` does too for the refocus, the RMS and the focal surface. Spot-based focus (`FOCUS_ON_SPOT`, the default, through-focus, focal rays, key planes) is unchanged. Rob approved (#275) and confirmed 90daea8 (the tolerancing's refocus counts each ray by its amplitude; this replaces the old rule that the tolerancing and the autofocus stayed on the grid).
W: the autofocus and the RMS the window shows then count the same points: on LB1630-A with a 40 mm beam at 2 degrees the plane moves by 30 um (230.877 -> 230.847), and the grid's offset at the new plane is 28 um where the quadrature's is under 0.1 um. Over the evaluation's 39 RayCrafter designs with a wavefront focus the move is under 3 um on 32, 4 to 11 um on three, and 30 to 67 um on the biconvex and three flipped aspheres (AL7560 flipped 67 um).
N: the offset is exact for a plane wave; the exit pupil's reference sphere moves with the plane, so a RMS re-traced at nearby planes has its lowest point 33 um further on that lens (RMS 0.07 % lower, of 9.8 waves). That was true on the grid too and is not changed here.

### 261206 A black box's GDD from its surrogate's path (#289)
D: `central_ray_path` no longer refuses a design with a black box; it lists the box (`BlackBoxCrossing`) with the ray that entered it. `compute_dispersion` adds `Surrogate.group_delay_dispersion_fs2` for it (NaN outside the file's wavelengths, beyond the fitted beam, or with under `INTERPOLATION_FEWEST` wavelengths: each says so). Surrogate files and `whitebox.json.gz` are unchanged.
W: the surrogate's `path` is the phase optical path of the ray between two planes, and GDD = lambda^3/(2 pi c^2) d2P/dlambda^2 holds for any phase path (as for n L in glass): two catalogue lenses' glass sum 4616 fs^2 against 4630 from their Optiland path (`test_black_box_gdd`). On axis at 920 nm: Cousa 4908, LSM04-BB 960, LSM54-850 3049, SL50-2P2 1646 fs^2. Fit noise in the path (0.26 nm) is 3 to 6 fs^2 of GDD. Orchestrator 261206: go ahead after the phase 1 proposal.

### 261206 A black box's transmission is a measured value kept beside its surrogate (#289)
D: `l.whitebox.BOX_TRANSMISSION` holds a whole-box transmission table with its source; the Cousa has 0.86 flat over 800-1300 nm (measured at 910 nm, Yu et al. 2024, Nature Methods, doi 10.1038/s41592-023-02098-1: "86% of 910 nm light transmitted through the objective"; 91 % at 532 nm, outside the range). A design with it multiplies 0.86 into the total and spectrum, the box a row of its own like the GDD; boxes without a value keep "not available". Rob, 2026-12-06: "Use 86 percent it's fine."
W: surrogates carry no loss data and are rebuilt from uncommitted vendor files, so the value sits in a small committed table. Zemax's polarised Transmission analysis of the vendor black box gives only ~47-48 %, about what 18 bare surfaces pass: a Zemax-side limit (the vendor file has no coatings), so it is not used.
N: flat over the range is an assumption (one wavelength measured); the table form takes a measured curve later.

### 261208 Seidel reads a paraxial lens with aberrations (#323)
N: one-line pointer; the decision is in optics.md (261208 Paraxial lens with aberrations). A plain ideal lens is still refused (#232).

### 261208 Seidel getter, waves chart and the scaled-terms note (#323)
D: `Bench.seidel(field_index)` returns the `SeidelResult` (per surface and summed S1-S5, CL, CT in mm; W040..W311 in waves at `wavelength_nm`; `unavailable_reason` instead of raising, as `psf`), `get_seidel` the same via `to_dict()`. A plain paraxial lens still refuses (#232). The report card has a mm / waves toggle for the sums' chart (report3d.md). `SeidelResult.lens_notes` carries the scaled-terms line for the card, the lens panel and `get_seidel`.
W: Rob (#323): see the Seidel terms in the chart; scripts and agents need the numbers; sliders are at the lens rim and full field, the card at the beam's pupil. The window has no Seidel plot (report and `plot("seidel")` only), so nothing to add there; `plot("seidel")` stays in mm (Zemax's).

### 261213 The light-guide rule is in the `compute_` functions (#331)
D: each analysis of `NOT_FOR_LIGHT_GUIDE` asks `light_guide.light_guide_reason` first and returns an empty result whose `unavailable_reason` says so; the report (cards with a reason drop out), the `get_*` tools (empty lists, `note`), `Bench` and `draw_named_plot` only pass it on, as for any other reason. The spot card, RMS chip and tile, `get_summary["core_image"]` and the status bar give the core image's RMS (no Airy radius or image height).
W: one rule that every front end follows, so `Bench` follows it too (Rob, on #331). X: 261209, the rule applied separately at each front end (a tool decorator, a report card filter, a plot check) for the demo.

### 261209 Release review (0.0.12): one run per key across threads; phantom views
D: `scattered_collection._KeptByBytes.get` keeps a per-key in-flight `threading.Event`: threads asking for a key being worked
out wait for it (a failure lets the next caller try again). `g.phantom_density.PhantomJob` hands the shown result back again when
asked for it while another run is under way (undo mid-run left "tracing…" up). `g.phantom_results` drops a queued run when
the phantom is removed. Docstrings of `set_tissue_phantom` (tool, Bench) say the fields take its wavelength.
W: review: the band, the table and the density views asked for the same Stage A together and ran it up to 3x.

### 261209 A light guide's core is sampled evenly by area (review)
D: `core_sample_points` is a 19-point sunflower (equal areas, equal weights) in place of a hexagonal grid; the fast path's 3 points weigh centre 1/2, rims 1/4 each.
W: the hex grid's rim points hold ~0.61/19 of the area, the centre and inner ring ~1.31/19: equal weights made a uniform 0.2 mm core image 79.5 um RMS, not 70.7 (r/sqrt 2). The sunflower gives the disc's mean r^2 exactly; area weights on the hex grid were rejected as needing a numerical clipped-Voronoi area.

### 261216 File sizes after the obstruction (#374)
N: see log/files.md "Files over the ~1000-line limit that grew with the obstruction".

### 261216 The window keeps the pattern of a lightly cut spot; exact after 5 s still (#129, #412)
D: `c.light_cut_policy`: in the window, a spot with 90 % or more of its drawn rays through (no
obstruction) keeps its pattern instead of being refitted to its light; `g.exact_spots` measures
it exactly once the bench has been still 5 s. The report, scripts and MCP always refit. Rob agreed.
W: the refit costs 0.3 to 0.8 s per settle on objectives of ~30 surfaces; above 90 % through, the
pattern's RMS was within 1.4 % of the refitted one on every cut field of the evaluation designs
(78 % through: 3.5 %; 48 %: 32 %; a beam nearly all stopped: no spot). Rejected: refitting only
in the report (the window's numbers would stay off).
N: the sweeps (RMS against field, footprint) stay quick in the window; a refocus is exact.
Amended 261224 (Rob): while dragging, only the selected fld's cut spot is refitted (`quickly_refit_spots`); the others keep their
pattern until release. W: refitting all nine scan points through three black boxes was ~90 % of a 290 ms frame. Rejected: one joined trace for all flds (saves ~30 %).

### 261216 Field curvature's optional zero is the curves' own axial focus (#443)
D: "Zero on axial focus" subtracts the on-axis thin-pencil focus (`FieldCurvatureResult.axial_shift_mm`,
paraxial focus), not the whole beam's RMS best focus, which the issue's "best-focus plane" might
suggest. Window and its SVG export only; report, tools and `Bench` stay from the image surface (Zemax's plot).
W: Rob agreed: the image plane is usually at RMS best focus already, so that zero would leave the
spherical-aberration offset which hides the curvature.

### 261219 The eyepiece view: what it shows and from what (#417)
D: telescopes with an eyepiece only (greyed otherwise); north up, east left (the design's flips and
turns not applied); 14 doubles from the WDS (Albireo to pairs below 1″), then Jupiter now (UTC,
not settable). Ephemeris from published formulas only (Meeus ch. 43/44, Standish, IAU pole), no
Stellarium code. Each star keeps its own colour; the colour of speckles and rings only when the
brightest star is magnitude 1 or brighter. Jupiter's belts are drawn, not today's; the Great Red
Spot is drawn where IMCCE's JGRS (JUPOS) says, fetched when Jupiter is shown, with a stored value
refreshed at releases for no network. Pickering grades: each grade's seeing (`c.seeing`) is the
one below's in a first reading of Pickering's descriptions, 10 half of 9 (0.175″). Rob decided
all of these.
W: Rob, from the eyepiece: the first reading was a grade too harsh; at 10 the view stands all but
still. Rob: the eye sees a star's colour even at magnitude 3, but the colour of seeing only on
really bright white stars. Rejected: fading all colour by the light reaching the eye; today's
clouds from downloaded maps (licensing, out of date in weeks).

### 261220 Cylinders: field curvature and distortion as Zemax's; the rest stays refused (#401, #452)
D: (Rob, 261220) with a cylindrical lens, field curvature is given (tangential = y fans, sagittal
= x fans; a section with no power has no curve, `FieldCurvatureResult.note`) and so is distortion
(curve of the y-z section; the grid's ideal x scaled by a near-axis beam in x,
`DistortionResult.magnification_x`, and its percent Zemax's distance moved over ideal radius,
signed by the radial change). Seidel sums, teaching overlays, star test, eyepiece view and image
simulation stay refused for good ("Not for cylindrical lenses").
W: matches Zemax on the evaluation's six cylinder designs (field curvature to 6e-4 mm, curves to
1e-9 %, grid largest to 1e-5 %). The distance measure is only for cylinders: on scan grids (rows
not along the ideal grid's, a 4f relay inverting) it gives 200-300 %, where the radial measure is
right; in a design of revolution the two are equal. Seidel sums assume revolution; image
simulation would need a 2D field-varying PSF, not worth it for cylinders.

### 261220 The light sheet uses the exact diffraction integral, not Debye's (#439)
D: `c.light_sheet` takes the wave from the rays on the plane at the last element's back and carries it on by the exact 2D Rayleigh-Sommerfeld kernel (z/r) exp(iknr)/sqrt(r), not as a sum of plane waves (Debye's integral, the first version). Its waist then shows the focal shift of its Fresnel number (towards the lens).
W: Zemax's POP could not settle two planes of evaluation's `cylinder_pcx` (its 2048 and 4096 samplings differ by 0.035), so a third calculation decided: a hand trace to the lens's flat back and the exact integral, converged to 2e-5. Debye's sum was 0.008-0.034 of the peak out away from the waist (it misses the beam edges' diffraction; an independent Debye sum gave the same); the exact integral is within 0.001. As fast for ordinary designs (the kernel in place). Agreed by Rob (2026-12-20).
N: needs more rays where planes come close to the lens; the search stops at the last element, and dark Gaussian end rays are left out.

### 261220 The alignment card: every design, Gaussian diffraction, GUI only (#448)
D: (Rob, 261220) the "Card" tab shows the light on a card at a chosen plane (IP, EP, any surface)
for every design, not only afocal ones; GUI only (no report figure, `Bench` or MCP tool). Beam
size as D4-sigma (ISO 11146). (Rob, 261222) the picture adds an ideal Gaussian beam's
diffraction to the rays, propagated from the source by the path's A and B (from traced pencils):
a beam's angular spread lambda/(4 pi sigma) times B, a point's waist lambda/(4 pi sigma_theta)
times A; what is left out (rings round a cut beam) is said in the user docs, not on the card
(Rob 261221). A light guide's core: its centre traced once and spread over the core's image.
Not with a tissue phantom (Rob, 261221): the tab is hidden, as the card would show the
emitters' rays, not the phantom's light. The card has a fixed size, rings 5 to 25 mm across
(Rob, 261221): it first scaled with the beam, which no real card does.
W: Rob: a card is as useful for a spot pattern, or a beam going through focus, as for an afocal
relay; an afocal-only tab would vanish under the user when a lens moved. A full wave
calculation at every plane is too slow for a drag. The plan in the issue blurred by
w0 = lambda/(pi theta) from the rays' convergence, which is infinite for a collimated beam (an
afocal relay, the card's main use); propagating from the source is exact for a Gaussian beam
through paraxial optics at every plane. 100 points over a light guide's core, each with the same
pupil pattern, drew a sunflower spiral where the core is small (Rob's fibre, 261221); Monte
Carlo sampling would swap it for noise and need more rays. Sparse rays smoothed wider (Rob,
261222): the halo of strong spherical aberration was a scatter of dots; chosen per ray, by the
rays near it, as a per-pixel choice pulls light out past a sharp edge; 4 rays, not 10, so that
a beam's edge (half the count) does not count as sparse.

### 261222 Seidel: an ideal lens's own terms are 0, its colour that of the media (#232)
D: an ideal (paraxial) lens is no longer refused: its row has S1-S5 = 0 at every conjugate and
stop position, and CL = h (dn' u' - dn u), CT = h (dn' ubar' - dn ubar) from the media on
either side (0 in air). The sums are then the real surfaces', mixed by the stop shift through
the ideal lens's paraxial rays.
W: the terms are those that reproduce our own trace. OL (as Zemax's Paraxial surface) bends a
ray as n' tan u' = n tan u - y/f, linear in heights and tangents as free space is, so every
object point at any conjugate goes to one image point at a height in proportion: no third-order
term of any kind. Checked against the traced fans (W040, W131, W220, W222 within 4 %, the rest
5th order), the traced chief ray's distortion (1 %) and the paraxial focus shift in water
(`test_seidel_ideal_lens`). Rejected: Welford's thin-lens terms (ch. 7, the issue's first idea),
which describe a real lens of spherical faces (Petzval H^2 phi / n whatever its shape) and would
disagree with the trace; and OL's own row, a flat refracting surface's, with a stray
0.5 (ubar'^2 - ubar^2) distortion (50x the true S5 behind a singlet). Zemax's help lists the
Paraxial surface among those its Seidel window does not describe, so what Zemax shows for it is
for the #232 part 3 check to find out.

### 261222 Zernike terms of the wavefront (#504)
D: Noll 1-21, RMS-normalised (= Zemax "Zernike Standard"); 21 terms only (Rob). Fitted to the
Wavefront map's OPD (tilt and defocus left in) by projection over `c.pupil_quadrature`, unweighted
by the beam profile. Refused unless the pupil is a whole disc: any lost ray of the 33-grid refuses,
no tolerance (Rob), as do cylinders, jumps and a light guide. Own polynomials, checked against OL's
`ZernikeNoll` (OL's carry its backend; ours are plain numpy). Report: a triangle of the shapes,
each normalised, the coefficient printed and small terms faded (Rob), and the bars.
W: on a cut pupil the terms are not orthogonal and mislead; Noll/Standard matches Zemax and the
adaptive-optics convention users know. The quadrature is exact for these polynomials, so the
squares of terms 2-21 and the residual add exactly to the RMS.

### 261222 No image simulation with scanning mirrors (#388)
D: refused for good, not a known problem (Rob, 261222): `scanners.IMAGE_SIMULATION_REASON`.
W: scanning mirrors move one beam from point to point, so no scene is imaged at once.

### 261222 The equivalent Airy radius uses the light that gets through (#506)
D: each spot and wavefront carries its own `light_fill_factor` (1/e^2 radius over the radius of the light, from the traced rays); `beam_profile.airy_scale` uses it, not the design's fill factor.
W: the design's F describes the beam's own edge, not an aperture's or a scanner's: a beam cut at 0.4 of its 1/e^2 radius showed x1.10 where x1.014 is right. An opening off the beam's middle counts by its own radius (an estimate).

### 261222 RMS of a cut pupil from spokes that end at the edge of the light (#298)
D: `c.cut_pupil_quadrature` (144 spokes, 12 Gauss points per lit stretch) for the sweep over field angle and the wavefront autofocus. The PSF and the map keep the edge rays (#261); tolerancing uses the points too (#530, its log).
W: the grid is ~1 % short, so a sliver cut moved the RMS by 1 %. Cousa at 0.15 deg: 0.05788 waves (0.05737 before, Zemax 0.057897). ~13 ms a cut field, a tenth of the edge rays' cost. Thin vanes are only partly resolved (up to 0.36 % off).

### 261222 Image simulation: vanes and mirror outlines are applied after the turn (#392)
D: still one traced radius (261129 #125): the rays go past obstructions that are not round about the axis, and past fold mirrors that clip, and `c.image_shadows` tests each ray's crossing, turned with it, by the share of its patch of the beam that gets past.
W: neither bends a ray, so only the shadow breaks the symmetry. Within 0.03 of a full trace (`star_field`) at nine places. Rejected for their cost: tracing the scene in two dimensions, a PSF per place. Geometric: no diffraction spikes.

### 261222 With scanners, relative illumination and overlays use the beam as set (#502)
D: for a scanned beam (not filling a stop) the relative illumination is the power that gets through, what misses the first face counted as lost, over the area the scan covers, at an even rate. With no stop chosen the teaching overlays take the fast scanner as the stop, as wide as the beam on it (1/e^2 for a Gaussian). A chosen stop is used as before. Rob agreed.
W: a laser is one beam of set width, not a scene filling an aperture: filling the first lens gave 0.84 at 5 deg on thor_cousa_scan, where nothing is cut and the scan covers the image evenly (0.99 now; the turning mirror catches a little less). Rejected: filling the scanner's face (#134), right only for a beam that fills it.

### 261222 Ideal lens: Zemax's phase rule found, and not copied (#510, #511)
D: `c.ideal_lens_path` keeps its straight line. Zemax adds the integral of ((n' L' - n L) . e) d|r - r_chief| along the pupil line from the chief ray to the ray (real rays between), e the fixed unit vector on the lens from the chief ray to the ray. The Zernike and per-ray rows of ideal-lens designs stay as explained differences. Rob agreed.
W: the rule matches Zemax's per-ray OPD to 0.0002 waves rms or better (RaCr's own line: fold_SMOD45 10 deg 0.0185, Galilean 1.5 deg 0.0220, Keplerian 1.5 deg 0.0190, probe 5 / 10 deg 0.026 / 0.221), but it drops each step's part sideways to e. A wave's slope must agree with its rays; the misfit (waves per pupil radius, RaCr / Zemax): 0.021 / 0.084, 0.089 / 0.126, 0.219 / 0.238, probe 3.75 / 3.74 and 8.86 / 8.76.
N: #511's first suspect, exit-pupil coordinates, is wrong: Zemax's rays fitted on entrance-pupil coordinates give its Zernike terms.

### 261223 The MTF's pupil on the reference sphere, h / R (#558)
D: the MTF lays its pupil in the wavelets' cosines, as the PSF (`PupilWave.mtf_cosines`): frequencies scale as h / R (R exit pupil to IP), as Zemax's Huygens MTF. Rob agreed.
W: exact scalar field 0.0005 (f/50 7 mm beyond focus, 17 Fresnel zones), 0.007 (stopped_down_beam_focus, 8.9); rays' own 0.037, 0.12. Zemax's Huygens MTF 0.0093 (f/50); FFT MTF follows h / f'.
N: the rays' own cosines under 5 zones, the first way round a pupil close to the focus, went on 261225 (next entry).

### 261225 A pupil close to the focus: the light is summed from the last lens, for an object point's cone only (#558)
D: `summed_sphere.summed_radius_mm`. PSF, Strehl, MTF and EE use one sphere, its cosines and its phases: the exit pupil's, but for a cone narrower there than at the last lens or curved mirror (no window) and not cut by the first one's rim, the one through that element. RMS and OPD keep the exit pupil's. Made by a worker; the operator has not been asked.
W: coverslip design (2.3 zones) against Rayleigh-Sommerfeld from the lens: Strehl 1 mm out 0.011 -> 0.257 (exact 0.257), MTF 0.54 -> 0.0003 off, PSF in focus 0.29 of the peak -> 0.009; NA 0.044 (7.8 zones, over the old threshold) Strehl 0.106 -> 0.374 (exact). Rejected: plane waves with the rays' cosines wherever under 5 zones (the review's proposal): 0.015 off there, and it breaks what was right, a slow beam's PSF: 0.14 of the peak off at 0.6 mm on f = 100 mm 15 mm out of focus, 0.25 for a 2 mm beam started 600 mm in front, both 0.002 from the exit pupil's sphere. Rejected: a threshold in zones (7.8 and 23 fail too for a cone, 1.5 is right for a beam).
N: from the review: a window in front of the image had been taken as the last lens (Strehl 0.525 for 0.257), and a relay whose first lens cuts the cone lost its true edge (PSF 0.089 of the peak off for 0.001).
N: beams under 5 zones: MTF up to 0.1 off -> 0.001 (sphere, not the rays' cosines). A cone's edge has no true place: lens or far pupil differ by twice the defocus over the distance, a step of 0.05 in Strehl at half a wave where an element's move swaps them; moving the IP never does.

### 261223 The f-number and pictures through a rectangle (#23)
D: a beam a rectangle cuts has the f-number of the circle of equal area, as one a fold mirror cuts (`c.transmitted_beam`); with a cylinder on the bench each section keeps its own width. Image simulation traces past the rectangle and cuts each ray after the turn round the axis (`c.image_shadows`). Rob agreed.
W: one fan along y gave 6 mm for a 12 x 6 mm window and 12 mm for it turned; now 9.57 for both (exact 9.575). A defocused point came out round.
N: `c.image_simulation` went 1016 -> 1036 lines: finding whether a rectangle cuts the light belongs with the same question for mirrors. Then 1066 with #582 (where the scene's beams pivot, and their weight, belong with `scene_lighting`).

### 261224 A rim that cuts only a sliver of the pupil: a polar rule, not the plain grid (#568)
D: where a drawn ray is stopped but no quadrature ray and no obstruction, and the lit pupil's grid sees no cut, `spots._polar_grid_spot` measures the spot (`POLAR_GRID`): 24 x 72 `polar_nodes` over the whole pupil. Other fallbacks keep the plain grid.
W: its staircase lost 0.16 % of the pupil, the RMS 0.36 % low on US08964096-2 at 10.35 deg (11.5507 against Zemax 11.5918; converged 11.5919, now 11.59193). Rejected: the spot's own 126 quadrature rays (they miss a sliver of up to 1e-3 of the area, and an annulus of 3 %); a finer plain grid (4x the rays); the same rule for every cut spot (a staircase of half a ring, 0.3 % of the area, for a rim between rings).

### 261224 The PSF and MTF of a curved image on its tangent plane (#570)
D: the MTF pupil, PSF, Strehl and encircled energy are laid out on the image surface's tangent plane at P (`PupilWave.tangent`), not the plane across the axis; the geometric MTF (its diffraction-limit factor and where the rays land), the geometric encircled energy and the Strehl bound go with them (`on_plane_mm`); `star_test` stays on the plane across the axis. The axes are the orthonormal pair nearest x and y (e1 = unit(x - (x.n)n), e2 = n x e1): equal to the (x, y) projections of the issue where n has no x or no y part, and square where it has both. Flat images (and P at the vertex) make no tangent plane, so they do not change.
W: evaluation #264: tangential MTF 0.0098 / 0.0092 off Zemax's FFT MTF at twinkle_tube_lens 2.8 deg / twinkle_scan_lens 11 deg, 0.0041 / 0.0027 on the tangent plane (sagittal 0.0039 / 0.0024); the reviewer's separate tangential and sagittal frequency scales fitted to k to 4e-4 at all 8 curved fields. Test: a perfect lens on a bowl at 10 deg, the tangential MTF and PSF are the flat image's stretched by k (0.904), the sagittal the same. Rejected: scaling only the MTF's frequency axis (the PSF and Strehl would disagree with it).

### 261224 Seidel coefficients follow the part of the stop the fields fill (#573, evaluation #235)
D: `optic_builder._set_pupil` sets Optiland's aperture from `FilledStop.filled_radius_mm`, not `radius_mm`. S1 then goes as `stop_fill_fraction`^4, S2 ^3, S3 and S4 ^2, S5 ^1 (`test_seidel`).
W: it ignored the fraction (S1 0.000850 at 0.677 and at 1.0 on US02158507-1, (1.5/1.016)^4 times Zemax's 0.000179); every other reader (`stop_aiming`, `zmx_export`) already used the filled radius, so F/#, NA and the spots followed the fill and the Seidel terms did not. It only showed once an import filled a stop partly in a design with a Seidel row (#572); `floating_stop_diam5_clap12p7` (fraction 0.394) has none. Landed with #572, or that design's Seidel row goes from 2e-9 to 0.0061.

### 261224 The field sweep's Strehl ratio from the quadrature points (#571)
D: `compute_wavefront_vs_field` takes the Strehl ratio from `PupilWave.strehl(over_quadrature=True)`: the peak is found on the grid as before, then looked at more closely over the polar Gauss-Legendre points that already give the RMS (`pupil_quadrature.polar_jacobian` gives each point's J for the weight sqrt(J / N), from the polynomial through a diameter's 24 points: through a spoke's 12 it amplified the rays' rounding 1e5 times and gave 0.2243 and 0.93 for the 24 x 72 and 36 x 120 points of objective_olympus_xlumplfln20xw, 0.2341 at 12 x 36). Where the wavefront steps by more than 0.4 wave between neighbouring points (`LARGEST_QUADRATURE_STEP_WAVES`), with vanes weighed in, the grid is used as before. The PSF (65 across) is unchanged. Chosen by the worker; Rob has not been asked.
W: the sweep's 33-across grid read 0.2036 where 0.2080 is converged (keplerian_telescope_no_eye on axis, evaluation #275; Zemax Huygens 0.209, the rest being #236's amplitude definition). Same remedy as the RMS (#271), whose points the sweep traces anyway: no extra trace, and the sum is over 432 points, fewer than the grid's 797. Now 0.2080 on the axis, and within 5.5e-4 of the 513 grid on 8 of 9 designs checked at 5 angles (asphere_ACL2520U 1.4e-3 at one angle, where a 24 x 72 sum agrees with the 12 x 36 to 2e-4). Rejected: more rays (129 across: 0.2075, 257: 0.2077, 513: 0.2080 at 16 x the rays), a quadrature for every field (aliasing beyond half a wave per point: 0.01 to 0.1 off at 1 to 3 waves RMS).
N: the cut pupil's Strehl: entry of 261225 (evaluation #275).
N (review, after merging #570): J and N of the points are of the cosines on a curved image's tangent plane (`psf_cosines` since #580), as the grid's `psf_ray_weights` are; with OBLIQUITY_EXPONENT 0 the weight is sqrt(J) alone, which depends on the plane, and x and y cosines put the sum 0.0006 to 0.0009 below the 513 grid on a bowl at 20 deg (now 1e-4). Checked against closed forms (defocus sinc^2, spherical with uneven J and Gaussian amplitude, coma's Bessel J0): 1e-6.

### 261225 Seidel of a vergent beam launched in front of the first lens (#539)
D: `seidel._paraxial_system` describes a beam at the first lens (`field_launch.beam_at_first_lens`), as `zmx_export` does; `ChiefRayShift.of` scales the shifted chief ray back to the field's angle (`field_scale` = ubar / (ubar + Q u), 1 for a collimated beam) and says whether the marginal ray is below the axis at the crossing, the EP (`pupil_below_axis`: then S2, S5, CT turn, as Zemax with its stop at the SP). A beam focused on the lens is refused. Chosen by the worker; the operator has not been asked.
W: S1 was the launched beam's at the lens (4.96e-4 mm for 8 mm, 2 D, 100 mm in front of LA1509-A; 2.017e-4 at 6.4 mm, 2.5 D). Chief + Q marginal keeps the marginal ray's slope u, so with u != 0 the chief ray left at tan(theta)(1 - V d): S2, S3, S4, S5 of the wrong field (factor 1.25 for that beam). Checks: Welford's thin lens with its conjugate factor shifted to the SP (1e-3; converging, diverging, through a focus), a filled stop at the SP (1e-9), traced fans W040, W131, W220, W222 (2 %). Each part was needed: without the field scale 8 of these tests fail, without the pupil sign the two through-focus ones.
N (review): the refusal tested 1 - V d == 0, which rounding misses (6 or 7 D at d = 1/V left 1e-16 of the beam and terms of 1e10 to 1e43 mm): now below `SMALLEST_BEAM_SHARE` of the launched width. An independent surface-by-surface Welford sum with the stop at the SP (marginal ray positive there) agrees to 1e-15 for LA1509-A, LB1676-A and R 200 / -300 mm mirrors, converging, diverging and through a focus, with offsets; CT turns with S2 through a focus; traced W131 through a focus has the Seidel sign (-0.150 vs -0.150 waves at 0.1 deg).

### 261225 The NA of a curved image on its tangent plane (#574)
D: `numerical_aperture` (the Airy radius) is the larger spread of `ray_cosines`, on the tangent plane of a curved image. The encircled-energy limit: see #577 below. Chosen by the worker; the operator has not been asked yet.
W: a perfect lens's local NAs there are n' sin(theta) across the tilt and n' sin(theta) cos(beta) along it (beta: chief ray to normal). The larger is the across one for any round cone, so the Airy radius changes only for a beam wider along the tilt.
N (review): it does where the beam is wider along the tilt: twinkle_scan_lens edge field 24.73 -> 25.06 um (near-telecentric, image tilted 9.3 deg; no evaluation row shows it).

### 261225 The MTF of a cut pupil reaches the rim (#579)
D: `mtf.with_pupil_edge` gives a pupil a rim or an aperture cuts the edge rays of `c.wavefront.trace_rim_edges`: the lattice edge of `with_edge_rays` (#261), without its `is_smooth_between_rays` test, found with the obstructions seen through, so an obstruction's edge (weighed into the cells, #395) gets none. Uncut pupils unchanged (#480). Reviewed (evaluation #263); the operator's standing approval for reviewed fixes.
W: the pupil ended at the grid's convex hull inside the rim: cut_cone_object_point 129 vs 257 across 0.0041, 0.0061 from Zemax's Huygens MTF (now 0.0002 and 0.0039); a 14 x 12 mm rectangle 0.0059 / 0.0078 off its triangle (now 0.0048 / 0.0029). Rejected: bisecting the rim per angle (~31,000 traces a field, against ~8 traces of ~900 rays); the plain locator, which put ~200 rays on an SCT's secondary shadow at 0.2 to 0.3 of the pupil.

### 261225 A scene's beams pivot where the design's beams do (#582, evaluation #194)
D: `image_simulation.scene_lighting` keeps the design's SP and the beam's `pivot_z_mm` unless the fields fill a stop (then the SP goes to the stop, as before); it no longer pivots on the first lens or an unfilled chosen stop. That is the design's entrance pupil and the export's (`zmx_export.file_pivot_z_mm`). `_illumination` weighs a beam that fills no stop by its own light (`light_from_scene` of the lit bench, x cos^3), not the first lens filled; `star_field.trace_stars` keeps the pivot (`fields.pivoted`), as `star_test` does (#490). From evaluation #194's investigation and review; the operator has not been asked.
W: swung about the first lens the beams walked off the pupil a relay images onto a later lens: chessboard corner / centre 0.27 against Zemax 1.00 (cousa_with_paraxial_scan_engine), 0.03 / 0.99 (SL50-2P2); the first-lens weight was held at 0.80 from 11 deg out on FTH100-1064 (cos^4 0.93). Now 0.99, 0.98, 0.88 (Zemax 0.87); the picture moved by 0.001 or more on 16 of the 44 chessboards with a Zemax run, all nearer Zemax (SMOD4.5, twinkle_scan_lens 0.00 -> 1.01, 0.99) but paraxial_excitation_chamber (0.988 -> 0.985, Zemax 1.000) and Cousa (1.002 -> 1.006, Zemax 1.004). Rejected: RayCrafter's computed entrance pupil (the first-lens stand-in, same failure); the image of the limiting aperture (right only when the scene overfills the lenses, which `_with_limiting_aperture_filled` already handles); moving the SP to `pivot_z_mm` (lenses would then stand in front of the SP, which changes their media).
N: with no stop filled, where the SP is now matters, as it does for the design's own off-axis beams (apodization_uniform corner 0.957 -> 1.018, no Zemax run). The scene pivot equals `file_pivot_z_mm` on all 83 evaluation beam designs where that is defined.

### 261225 The pupil weights on the reference sphere: the sphere's own J (#580, evaluation #266)
D: `PupilWave.psf_ray_weights`, `cosine_amplitude` and `quadrature_strehl_terms` take J from the cosines they lay the pupil out in: the wavelets' on the reference sphere, the rays' only where the rays' own cosines are used. No guard for cut pupils. Supersedes #236's choice of the rays' J for the PSF, made because it was nearer Zemax's Huygens Strehl ratio of a clipped fold relay. Reviewed (evaluation #266); the operator's standing approval for reviewed fixes.
W: the light of a pupil cell crosses the sphere over R^2 J_s / N, so with the rays' J each cell's light went as J_rays / J_s. Against exact scalar MTFs built from Zemax's rays (no sphere, no weights): seidel_ideal_stop_then_singlet 3 deg 0.0084 -> 0.0004, fold_periscope 0.0031 -> 0.0004 (0 deg) and 0.0201 -> 0.0024 (2 deg, clipped), Galilean_telescope 0.0024 -> 0.0006. Against Goodman's pupil integral, 1.5 waves of W040 over 68 Fresnel zones: 0.04 -> 0.001. Zemax's Huygens PSF counts every ray the same: with even weights ours reproduces it on both clipped relays (Strehl ratio 0.158 / 0.157; the PSF through the peak within 0.0035), so the old agreement there was with that shortcut, and the exact Strehl ratio is 0.0961 (0.0886 -> 0.0952).
N: a rim's own diffraction, where it cuts the light far from the pupil, is in no pupil method (up to 0.03 in T at fold_periscope 2 deg): a note says so (261226, #581).

### 261225 The encircled-energy limit is the perfect lens's own curve on every image (#577, #574)
D: `encircled_energy._diffraction_limit` sums the same pupil with no aberrations, uniform over direction cosine, for flat and curved images, on and off the axis; a hole or a cylinder keeps the pupil as lit. Vignetting counts, as in the MTF's limit. `_from_psf` puts a cubic spline through its rings and the far square adds only what lies beyond the near one. Chosen by the worker; the operator has not been asked yet.
W: off the axis a perfect lens's spot is an ellipse (NA ratio cos^2 of the field's angle on a flat image, less on a tilted one), and the Airy curve of the larger NA lay 0.010 / 0.031 / 0.10 above it at 10 / 17 / 30 deg flat, 0.046 / 0.16 at 10 / 17 on a 60 mm bowl; now within 0.002 of the closed form. Equal rays would be 0.03 out on the axis at NA 0.45 (tangent law), hence the weight J. The sum was 0.006 high from straight lines between rings of pixels, not from the grid's rim (the same at 65 and 129 rays): that would have put the limit on the axis 0.006 off the Airy curve, and above 1 far out. Rejected: the ellipse's closed form (exact and quick, but not for a cut pupil: 0.04 out on twinkle_excitation at 14 deg).
N: Zemax's "Diff. Limit" is the same curve at every field (four designs, an SCT whose shadow moves among them): the axis's pupil, so ours is lower off the axis on purpose. Largest change in evaluation's designs: twinkle_excitation at -14 deg, 24 % of the light through, 80 % radius 0.99 -> 2.22 um (its own curve's 2.36).

### 261225 The MTF pupil's edge cells count by their share inside (evaluation #312)
D: each product of the autocorrelation is weighed by the light in both cells (`mtf._transfer`), the amplitude left whole: the smaller of their shares inside the pupil or, where the edge cuts both, the part inside the outline and the outline shifted. Reviewed (evaluation #312); the operator's standing approval for reviewed fixes.
W: whole cells by their centres put a rectangular pupil 0.0045 off its triangle at 129 rays. Rejected: the share in the amplitude (a side along the shift then counts share^2: 0.0024 left); averaging every cell (0.024 wrong on an aberrated SCT); a finer grid (4 x the cells for half the error). The smaller share alone is exact only where the two cuts are nested or alike: with opposite sides it was up to 0.0023 high next to a rectangle's cutoff, and 0.013 for a pupil 18 times longer than wide turned by 10 degrees (0.0009 before the shares).

### 261225 A ray on a straight side of the light counts half a cell in the PSF and Strehl ratio (#591)
D: `pupil_density.side_shares`: 1/2 + ((n1 / n0)^2 - 1) / 24 of a cell, at most 1, for the rays of the grid's outer lines (n0 rays; n1 in the next line), plus the strip the box leaves outside (`LightBox.left_outside`: `FIT_MARGIN` and half the step of the search for the edge; the second, found in the review, was the rest of the error, 0.314 for 0.311 at 65 rays, now 0.312). Worker's choice; the operator has not been asked.
W: the box puts the grid's outer lines on the light's edge. Against closed forms behind rectangles: PSF 0.010 -> 0.0015 off, Strehl 0.4 mm out of focus at 33 rays 0.272 -> 0.312 (0.311), light through 0.417 -> 0.406 (0.407). Half a cell on every side is wrong on a round rim (its short outer line makes up for the next ones: the exact weight is 0.95); a yes / no test for "straight" would step as a rectangle's corners reach the beam's rim.
N: not one function with the MTF's `_share_inside`: that measures the resampled pupil's cells against the outline of rays traced on the edge, which the PSF's grid has not (0.015 to 0.05 s a field, too dear for the sweep and tolerancing), and against the outline of the grid's own rays a round rim would lose a strip. Rejected: rays at the middles of the cells (the review: moves the MTF by 0.008). A straight edge not along x or y was right on average already.

### 261225 The Strehl ratio of a cut pupil from the points along spokes (evaluation #275)
D: the sweep and tolerancing sum the PSF's peak over the points `with_cut_quadrature` traces for the RMS (tolerancing over an uncut pupil's polar points too), J from `pupil_quadrature.fitted_jacobian`; the grid stays where the wavefront steps by more than 0.4 wave between points. With spider vanes 433 spokes (`VANED_SPOKES`), not 144; tolerancing keeps 144. The remedy is that of the review on evaluation #275; 433 and tolerancing's 144 were chosen by the worker, the operator has not been asked.
W: 33 rays across, each whole, gave objective_olympus_xlumplfln20xw 0.3893 at 0.66 mm (converged 0.381, now 0.3814). Over 9 cut designs the largest error went from 0.0081 to 0.0004, the plot's time by a few %. Rejected: 129 rays (70 % slower, up to 0.003 off).
W (vanes): a vane is measured by the spokes that fall on it. A multiple of 4 falls alike on four vanes and the errors add: newtonian_200mm_f5 with its vanes at 6 angles was at most 0.0039 off at 144, 0.0018 at 288, 0.0008 at 576, 0.0006 at 720; 289 gave 0.0009 and 433 0.0006 (0.0005 with 3 vanes). The grid: 0.026. It adds some 45 ms a field (the plot of that design 0.75 -> 1.2 s), 13 fields a build in tolerancing: there 144.
N: tolerancing's Strehl ratios move by up to 0.011 (grid 0.002 to 0.011 off a 257 grid, points up to 0.0009), mostly down, a build taking up to 10 % longer. The single-field PSF and Strehl ratio (65 across) are up to 0.003 low on a cut pupil: not changed.

### 261226 Far from focus the diffraction MTF is worked out frequency by frequency (#440)
D: a wave the rays do not resolve gets `c.shifted_pupil`'s MTF where each frequency's product is resolved, at least as far as the geometric MTF would go; else the geometric MTF as before. The whole-curve check comes first, so no other design's MTF moves.
W: 22 fields of the evaluation's designs, largest error of the drawn curve 0.0035 against a finely sampled overlap of the traced pupil (geometric: 0.005 to 0.049). Rejected: the cylinder check at the default 101 frequencies (up to 0.6 off between
points: the MTF falls within a step or two); a grid of its own for each frequency (10^7 samples); evenly spaced frequencies (0.014 off near 0 on asphere_AL7560); the phase less its quadratic looked up as it is (0.0065 off where it bends 0.4 waves between
rays: hence `SmoothPart`). Edge cells are continued from their neighbours, as scipy's interpolator takes 0.3 s to get ready.
N: fields that bend more than 0.5 waves between rays stay geometric (100mm_TL_biconvex_obj_at_infinity, flipped aspheres). The pupil's grid classes are a module of their own since (`c.mtf_pupil`).
Review: against the overlap of analytic pupils (no rays; round, ring, rectangle, cut, coma, spherical, both sides of focus, finite object) 0.0024 at most.
Values run on across the switch (1e-4).
Time on a Mac, five of the fields (medians of 9, two rounds), against the geometric MTF before: oap_built_90deg 2 and sct_8in_f10_flat_corrector 1 1.2 x; ideal_lens_behind_aberrated_singlet 1 and 2 and
virtual_stop_US08964096-2 2 1.4 to 2.1 x (0.17-0.24 -> 0.3-0.49 s; on Windows the author had 1.1 x at most). It is on the slow path only.

### 261226 The usual MTF's default curve gets points where straight lines leave it (#440)
D: `c.mtf_points`. The 101 even points stay; where lines between them are over 0.004 off, points are added until they are within 0.001. Range still to the cutoff.
W: just before the change to `c.shifted_pupil` the lines were up to 0.25 off (round) and 0.58 (a ring 70 % covered). Now 0.003 at most against analytic pupils (round, ring, rectangle, cut; finite and infinite objects). Rejected: `shifted_pupil.worked_out`'s
51 frequencies with its cubic spline (a grid for each, or `FarFromFocus`: over 1.3 x the time); a cubic spline (0.008 off through half steps, so quarter steps for every curve: 1.7 x the time);
a rule on the wavefront alone (it would move well-drawn curves). The OTF is divided by the limit first: the limit's corner at 0 is what a spline follows worst.
Review: (1) a curve was judged by the usual points alone, which two colours a whole turn apart per step fool (0.97 off, no word): judged at parts of a step now where rays turn by more than 1/3 cycle.
(2) A line focus kept lines up to 0.96 off (cylinder_pcx, cylinder_crossed_pair), its other axis up to 0.06: now `_until_faded`, 0.002 at most against an even disc's overlap; some 0.1 s more (2 x), only there. (3) A slit's curve was up to 0.1 off
at its end (8 x 0.2 mm, in focus), 8 x 3 mm 0.0055: a point at the corner. (4) The agent tools' points were picked evenly by number: 0.09 (25) and 0.27 (11) off, now 0.02 and 0.08 at most on 20 designs.
N: thin spider vanes bend the limit itself within the first step or two: up to 0.004 off there. The usual points' values do not move.

### 261226 Polarisation is followed in the unfolded path's axes, along the central ray only (#592)
D: Jones vectors in the path's x and y, which a mirror leaves as they are; the share multiplies the transmission's total. A design with nothing polarised skips it all.
W: legs' axes are mirror images behind a mirror, and an ideal mirror's field is minus that same reflection, so there is no matrix for a fold to get wrong. 1500 random benches agree with 3 x 3 matrices in space to 1e-12.
D (unknown phase): the leak of a polariser or polarising cube is out of step with the rest, and every share a coating's phase can move has its range beside it (footer, table, report, tools).
W: in step gave one number (e.g. 17.9 % where 17.9 to 24.3 % is possible) that looked sure; out of step is the mean over the phase. The range alone would leave the total without a number. A mirror stays ideal: real ones are far
nearer to that than to a random phase, but its range is shown too, as a dielectric one may be anywhere in it.
W (cube): what is not let through is turned, so Tp and Rs fix all four shares and energy adds up; the defaults (95 %, 99.5 %) are typical, no vendor's. A new cube is half and half.
X: s and p with an added phase of pi at each fold (the same light, but two conventions to keep apart); Stokes and Mueller (no simpler, and no phase to add later); a warning for every polarised beam at a fold (s, p and unpolarised light are sure).

### 261226 Reflection at each ray's own angle where light is counted; a maker's coating as a range (#540)
D: `c.face_reflection` + `c.ray_losses`: in the light delivered and the phantom's light each ray loses at each face what an unpolarised ray does at its angle (Fresnel; a single layer by its matrix; a held value), and is absorbed along its own path in the glass and the media. The central-ray transmission (footer "Glass/coatings", glass card) stays head-on. Agent's choices, open to change.
W: measured: near the axis the angles change no printed digit, the paths 0.01 to 0.03 points; a 3 mm guide of NA 0.59 through two ACL2520U loses 1.8 points more bare (83.8 -> 82.0 %) and 1.6 coated. Absorption along the central ray was 1.4 points too much at 350 nm for that cone through N-BK7 of the same shape, 0.1 at 405 and 555 nm; up to 0.6 for N-SF11 at 405.
D (broadband): only the head-on limit is published, so: assumed = limit + rise of a quarter-half-quarter design (band average) x 1.25, never negative; least and most = limit + 0.5 and 2 x the rise, capped at bare glass. The range is shown beside the share from 1 point.
W: Thorlabs' -C6 -C7 -C11 -C13 files give 0 to 45 deg (polarisation not stated): rise 0.72 to 0.97 points at 45 deg, design alone 0.62 to 0.69, hence 1.25. Nothing is published beyond 45 deg: there the range is held by 52 designs of 3 to 8 layers optimised head-on (rise at 60 deg 3.8 to 6.7 points, assumed 4.8; at 65 deg 6.5 to 10.0, assumed 8.4). They are band averages: at one wavelength a coating can be above the range (12 to 14 % of -C7's and -C11's wavelengths at 45 deg, half of the UV -C3's). Rejected: least = limit x bare glass's ratio (0.6 at 60 deg, which no design comes near); one number; the published limit at every angle; a stack fitted per coating (the layers are not known).
N: each face takes the light as unpolarised: s and p kept apart give up to 0.35 points more for a 40 deg cone through four bare faces (0.25 to 0.28 for the guide above). A glass whose table is k = 0 throughout (B270) has no absorption data: `glass_path.absorption_range_nm` is None.

### 261226 A rim far from the pupil: a note, not the propagation (#581)
D: `c.rim_diffraction` names each rim that cuts a field's light, or comes within 1 / sqrt(N) pupil radii of its edge, with a Fresnel number N under 1000, in the notes of the MTF, PSF and Strehl sweep, with the size of the error by N. No number changes. An agent decided this, on the recommendation of #581's study; the operator has not been asked and may change it.
W: Zemax's POP confirmed the effect (fold_periscope 2 deg: MTF 0.031 off); carrying the wave to each rim would be some 500 lines, 0.25 to 4 s a field, and would move RaCr away from Zemax's Huygens MTF, which cuts the pupil sharply too. N from one field's rays (the growth of Y / y along the path, Lagrange's invariant), not a second, tilted field: nothing to aim, so finite objects, folds, light sent back and scanners need no code. It gives the study's N within 3 % but on the two periscopes (45 and 43 for 49 and 47): there N is counted from the sphere RaCr sums from, laid through the pupil near the axis, 39 mm from the image, while the 2 deg beam's own pupil, the study's, is at 41 mm (N 48).
N: the MTF speaks on 14 of 157 designs (evaluation's and the examples; 37 of 597 fields), the sweep also on a few with a collimated output (lumplfln40xw, uplsapo10x, double_pass_relay_1300nm). #581's prototype has the error above 0.005 on 9 of the fields it measured, at 0.001 on others (the obstruction and the aperture at 390 and 909 zones). The sizes are the review's own sweep (210 cases at each of 17 N: rim at least half the beam, up to a wave of defocus and spherical aberration): the worst, "usually less". Its Strehl errors are 1.3 to 2 times the MTF's, so half the MTF's, taken first from two designs, was wrong. Rejected: "more than 0.03" under 30 zones (0.005 on send_light_back_tilted): the range seen in tests instead.

### 261226 The PSF of light that leaves parallel is its far field, divergence kept in (#596)
D: `c.far_field`: against a plane wave, as an angle; the light as it is, and beside it the Strehl ratio refocused (the brightest focus) where they differ by over 0.01. µrad, or mrad from 1 mrad half width; arc seconds only for the Airy angle. No MTF in cycles/mrad: compute, colour, geometric fallback, panel and report would each need it. Agent's choices within the issue, open to change.
W: Zemax's Huygens PSF in Afocal Image Space is this: mrad, the divergence left in. keplerian_telescope_no_eye (0.27 waves RMS): Zemax 0.209, here 0.208 (0.54 refocused), its grid within 0.002; all 28 fields of 14 afocal designs within 0.01. Galilean_beam_expander 0.999 both, its grid within 0.006, or 0.0008 with the angles 0.7 % wider: that is Zemax's 128 points across the pupil (review): 0.6 to 0.7 % on every near-perfect beam it was run on so (an ideal lens's too), 0.08 % on 4f_scan_system, run with 512.
N: evaluation's double_pass_relay_1300nm has no Zemax PSF at all (skipped in its request), and is not set to afocal: there Zemax's would be that of a plane 500 mm on, another quantity.
N: the picture and the peak search use the spot behind the perfect lens (divergence x f), set in `c.far_field` only: `against_plane_wave` keeps `spot_rms_mm`, the beam's width on the IP, so the sweep searches a wide window coarsely. Setting it there made the 513-ray reference of `test_sweep_strehl` (afocal pair, 2 deg) find a peak of 0.0677 where the sweep, whose 33-ray grid picks between two near-equal ones, gives 0.0658: left as it is.
N (review): refocused was first the smallest RMS wavefront error. That is the best a moved lens can give only for small aberrations: W040 = 3 waves 0.12 there, 0.26 a wave of defocus to either side; so the brightest focus is searched for (checked against the closed form). With a cylinder one focus for both sections leaves half of a one-way divergence in, so each has its own. Past 1 mrad RMS (the status bar's limit too) the PSF is one on the image plane again, mostly refused as far from focus; the refusal names the limit. Not smoothed: far field and image plane are different questions.

### 261226 Two-photon spot: a vector sum, beside the same light's best (#595)
D: sum of plane waves with vector fields, not the PSF's scalar sum. "Best" is the same light with no
aberrations, not a filled pupil. The signal is given for a large and for a tiny object. The tab is greyed
only with a light guide: else it says in a sentence why there is no spot.
W: linear light makes the squared spot 9 % longer along the polarisation at NA 0.8 (20 % at 1.05), z
under 0.5 %. Unpolarised light agrees with Zipfel 2003's fits to 3 % (constants from a secondary source: the
paper could not be opened). A 100 fs pulse changes a perfect lens's spot by under 0.1 % and the Cousa
scan engine's by 0.2 %, so the central wavelength is enough.

### 261226 Two-photon spot: an ideal lens counts as an objective; the Cousa needs glass and water (#595, review)
D: behind an ideal lens the rays take an objective's directions (sine condition). Not with glass behind
it: its aberration would have to be worked out anew. A black-box objective in air gets a notice.
W: a beam that fills NA 0.79 in water leaves an ideal lens at NA 0.68, and z came out 3.2 um for 2.3. The
Cousa with 0.17 mm of glass and 0.4 mm of water is at its best (z 6.36 um at 920 nm, Gaussian; measured
5.97 at 910 nm with its pupil filled, Yu et al. 2024); bare 10.4, glass alone in air 5.4.
D: the points of the pupil grow with how far the sums go; a spot whose rays' RMS radius is over 3
wavelengths / NA (about 1 % of the best peak) is refused.
W: with too few points false light added 2 % to the Cousa's signal and 2 to 20 % to a Gaussian's, and the
default achromat's at 10 degrees was 30 % off. Now 1 %.

### 261226 Two-photon spot: upright, headed FWHM, with the stated NA evenly filled (#595, operator)
D: the side view stands upright at the right, light from above; x/y at the top left, the text under it. The
sizes are called FWHM everywhere. A third row gives the objective's stated NA evenly filled.
W: people expect the axial picture vertical and quote FWHM. The Cousa's 6.36 um (5 mm Gaussian beam) looked
wrong beside its maker's figure, which is for a filled pupil: evenly filled it is 0.68 and 5.94 um at 910 nm
(measured 0.69 and 5.97), 0.69 and 6.00 at 920.
R: each row's name on a line above its numbers: larger pictures without a notice, but with one the text
took nearly all their room, and it read less well. The third name goes on two lines instead when narrow.

### 261226 The Cousa's black box has its correction collar fixed (#595, operator)
D: the panel says so, and warns when the glass or water on the bench differs and the spot is poor (under 0.8 of the best peak); a poor spot at the right glass has another cause, such as a steep angle.
W: the real collar takes 0 to 1 mm of glass. The maker's file is one configuration: 0.17 mm BK7, 0.35 mm sea water. So other glass spoils the model's spot (z 7.2 um at 0.5 mm of glass) where the user would turn the collar.

### 261226 Light on the detector is one number, kept apart from its polarisation (#592, operator)
D: for a beam, rays x glass x polarisation = what lands; the trace is kept, and a turn of a wave plate only multiplies it by the new share.
W: the operator turns the plate and watches the light on the detector: a trace at each step (20 ms) would be felt, and the shares do not depend on one another. The objective's own losses stay out, as in the footer's other numbers.
X: the uncut power of a Gaussian beam as 100 %: the beam's edge is where the design starts, and every other share is of the light launched.

### 261227 A scanned beam: what misses the first scan mirror is lost light (#592, review)
D: `c.light_on_target` multiplies by `scanners.launched_power_share`; the rays start on the mirror, so they never miss it.
W: a CRS 8 kHz in an 8 mm beam read 100 % on the detector where 61 % falls on the mirror.

### 261227 A cut beam's measured spot may not be far wider than its drawn rays (evaluation#318 Job 32, review)
D: `spots._wider_than_drawn` (RMS 1.4 times the drawn rays', 30 or more through): measured by the plain grid instead.
W: where a pupil folds over, a few measuring rays aimed from the last redraw's solutions crossed the stop from the other side: 14.0 µm after an edit, 9.0 µm
opened anew (reversed US02528212-1).
Also where they land over twice as far out as the drawn ones (`REACHES_BEYOND_DRAWN`): reversed WO2017-138250_Example02P read
211 µm opened anew, 183 µm after edits and by 48 rings: there the fresh aim was the wrong one.

### 261227 The edge of a cut beam is looked for between two rays, on 72 lines (f-number)
D: `c.transmitted_beam` (moved out of `c.analysis`, then 1055 lines): on every line at once, batches of rays between the last one through and the first one stopped, to 1e-5 of the beam's radius. 72 lines of 101 rays for edges that are not round, instead of 36 of 201. Made by a worker; the operator has not been asked.
W: the last ray through is up to a step short of the edge: f/6.911 for 14 x 12 mm (exact 6.837; now 6.838), f/50.00 for 1.001 mm on f = 50 (49.95). With exact edges 36 lines leave the diameter of a square 0.13 % off and of 4:1 0.14 %; 72 leave 0.03 and 0.07 %, for the same rays.
N: a cut round beam's f-number takes 1 to 1.5 ms more (a summary +10 %), a rectangle's 2.5 (+7 %); a tilted mirror's bench is quicker, as the trace without its mirrors was not used.
D: whether a mirror or a rectangle cuts anything is judged by where the light ends on the lines, not by which rays are stopped; nothing is compared (no second system built) where no ray is lost. With a tilted plate on the bench any cut light is measured on the lines.
W: a square just inside a round rim stops no ray that the rim lets through: 0.82 mm in 1 mm read 0.82 (exact 0.906), 14.8 in 15 mm 14.80 (14.97). A 25.4 mm window at 60 deg read 12.8 mm in a 20 mm beam, or 20 mm uncut turned the other way; now 16.6 for both.

### 270102 A map over a scan has its own even grid, and covers both signs of each angle (#645, Rob)
D: 5 x 5 by default, 9 x 9 as an option, from one end of each scan to the other; the value written in each cell; the Strehl ratio's colours always 0 to 1, cells at 0.8 or more marked.
W: the curve follows one line of the scan, from 0 up, and Rob read one line's value as another's. Some scan patterns are only lines and corners, so the design's fields make no grid.
D: light is good in both maps (the RMS's colours are turned round); a cut beam is a missing corner, as the curve's hollow marker has no place on a coloured cell; 0.7996 is written 0.79. Chosen by the worker; Rob has not been asked.

### 270102 Simulated images of a scan: every depth is the focal plane in turn, and each scan point has its own focus (#649)
D: brightness goes by the correlation of a whole block of sample with itself, not with one focal plane, averaged over the block's quarter turns and mirror images. Rob approved the issue (samples, panel, own foci); this refinement is the worker's.
W: one plane cuts too few structures: with another seed a corner of the axons' map moved by up to 2 points, now 0.3 (all samples: under 1). The map is then of the sample in general, and a picture's own mean differs from it by up to 3 points.

### 270102 One answer wherever a thing is asked (review before the merge into main)
D: a wave too coarse at its brightest focus is traced finer (`FocusedPoint.needs_more_rays`). W: the Strehl ratio at the focus of the smallest RMS was kept without a word, 0.080 for 0.113 (scan engine, 10 deg).
D: the focus that wavelengths share (`own_focus.sharing_focus`) holds in the PSF's title and the comparison's spot too, not only in the curves and the tolerance analysis.
D: an unmarked objective of real lenses is known by the liquid it focuses into (`focal_bow._unmarked_objective`). X: by the parallel light it gets, as an ideal one is: a scan lens behind a relay gets that too, and its bow then read 134 times too large. W: the Diesel2p's bow of 15 um read 0.1.
D: a lens swap's builds are judged on one flat plane, as its spots are. N: whether a swap on a scanning bench should leave curvature out altogether is open.
D: a part in one housing can be centred in "What to make adjustable", by its body's key.
X: reading an older file's `tilt_deg` as the mirrors' angle: a file of today with the default angle looks the same. It is in the changelog.

### 270102 Simulated 2-photon images: nine different fields of view, and cells with nuclei (#649)
D: Rob asked for the title, for pictures that differ slightly, for gaps in the page's colour, and for cells as they look under two photons. W: nine copies of one piece looked odd.
D: the pieces are picked by a search over the block (`CELL_PIECES` and the like), not at random: brightness must differ by the scan alone. A dim nucleus makes cells lose more than the filled balls did.
D: the cells follow a published figure that Rob gave (GCaMP, mouse cortex): thin rims, pear shapes, a few bright throughout, a grainy glow between them. The glow is not counted, or the numbers would be of the neuropil. N: bodies in that figure are some 15 um across; Rob's issue says 30.
D: the card is there at once with placeholders. Rob looked for it while it was worked out and thought it was missing.
