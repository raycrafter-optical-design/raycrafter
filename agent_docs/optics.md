# optics: building the OL system, launching and tracing rays, fields

## Scope
`c.optic_builder` `c.ray_launch` `c.aiming` `c.scan_mirror` `c.light_guide` `c.beam_profile`
`c.fields` `c.field_colours` `c.prescription` `c.materials` `c.glass_catalogues` `c.model_glass`
`c.perturbation` `c.black_box` `c.black_box_inverse` `c.black_box_paraxial` `c.black_box_notes`
`c.aberrated_lens` `c.aberrated_lens_fit`.
Tests: unit `test_black_box` (a surrogate in OL against the lens it was fitted to; the paraxial
workaround against an ideal lens, forwards and backwards), `test_black_box_part` (a packaged
box on the bench: build, wavelength checks, warnings, refusals, project file), `test_black_box_stop` (the Cousa's 10 mm input stop, #294), `test_black_box_reversed` (a box turned round: the inverse, the round trip, collection from point sources, #299), `test_black_box_reversed_speed` (its work counted: polynomial evaluations, no Jacobian, Rob's collimate without warnings, #302), `test_black_box_bands` (a surrogate in separate wavelength bands, the packaged Cousa's visible and infrared, #299), `test_glass_names` (which glass a name means; Zemax's indices), `test_model_glass` (Zemax's model glass formula against its indices), `test_physics` (ACT508-200-A BFL etc.; must always pass) `test_fast_trace`
`test_stop` `test_rim_inset` `test_fields` `test_vignetting_factors` `test_field_colours` `test_finite_object` `test_paraxial_lens`
`test_prescription` `test_aspheres` `test_scan_mirror` `test_beam_profile` `test_windows`
(materials, e-line model glass) `test_round_across_beam` `test_underfilled_mirror`
`test_overlapping_surfaces` `test_perturbation` (each build error against an exact result)
`test_aberrated_lens` (#323: each term read back by Seidel, alone and mixed; deviations add; traced
transverse aberration = -f grad W; all zero = the plain lens; LA1509-A's fans from its own terms; stop shift, algebra and its row behind a real lens against the traced W, beam and finite object; file; agent tools; report not ideal-only; H from the light's field: opposite terms in contact cancel, both orders, beams and a finite object, 10 mm apart, the arriving vergence follows what is in front, a finite object at the stop unmixed, LA1509-A corrected by its negated Seidel W).

## Map
- `c.aberrated_lens` (#323): the paraxial lens with aberrations, for teaching. A paraxial
  `PlacedLens` with `aberrations` (`c.state.LensAberrations`: `full_field_deg`, W040 W131 W222
  W220 W311 in um; None = plain). `AberratedThinLens` (OL's `ThinLensInteractionModel` subclass,
  put on the paraxial surface by `optic_builder` via `give_aberrations`): thin lens, then
  n'(L, M) -= grad W, OPD -= W; all zero returns before touching the rays. W in vectors p = r/a,
  t = field slopes/tan(full field) (`field_slopes`: slope - c (x, y), c = the arriving axial
  beam's vergence u/y, `AberratedThinLens.arriving_vergence_per_mm`, set on every build by
  `set_arriving_vergences` from a paraxial trace of the selected field's axial ray through the
  centred system; `wavefront_mm`, `wavefront_gradient`; theta from the field direction).
  `seidel_terms_mm`: the lens's S1-S5 from the design's paraxial marginal and chief rays (stop
  shift built in; field = `paraxial_field_slope` = ubar - (u/h) hbar), used by `c.seidel`. `petzval_um` = W220 - W222/2,
  `seidel_sums_mm` (Zemax's S, mm), `waves`/`length_um`/`from_waves`, `check_aberrations`. Edits:
  `c.placement.make_paraxial_lens(..., aberrations)`, `set_lens_aberrations` (name "Aberrated f=").
- `c.aberrated_lens_fit` (#323): `fit_beams_to_lens(state, i)` = `set_stop` + `set_fields_fill_stop` +
  `stop_fill_fraction` 1 + full field := `seidel.field_angle_at_element_deg` (the largest field's
  angle at the lens, `aberrated_lens.paraxial_field_slope` = ubar - (u/h) hbar, the H of the trace and
  of `seidel_terms_mm`; so after any optics in front; 10 deg if every field is on the axis, as Seidel
  takes it; kept if 0); False with the scan mirror or a light guide on (`stop.light_set_elsewhere`). Not locked.
  `OM.fit_beams_to_lens`. Used only by "Fill this lens" and `fill=True` of `Bench` and the agent tools
  (ticking, placing and editing never fit, gui.md 261208).
- `c.prescription`: `LensSurface` (sphere, conic or even asphere; sag formula in the module
  docstring), model glass names (`model_glass_name`, `model_glass_numbers`, `model_glass_offset`), `lens_surface_from_geometry`, `unsupported_asphere_reason`; surfaces of one
  catalogue lens; `surface_sag`, `face_sag`,
  `glass_elements` (also used by the drawings, the 3D scene and STEP export), `surfaces_in_air`, `flipped_prescription`, `lens_thickness`, `prescription_from_zmx_text`,
  `without_trailing_dummies` (a flat surface in air behind the last glass is no part of a lens,
  unless it has its own clear aperture; also applied on loading, `c.project_file`, #147).
  No OL objects.
- `c.glass_catalogues`: `find_glass`, `file_catalogues`, `material_of`, `unknown_glass_message`; no Qt.
- `c.model_glass`: Zemax's model glass (nd, Vd, dPgF -> index at any wavelength:
  `model_glass_index`, the OL material `ZemaxModelGlass`; `d_line_numbers_of_e_line_glass`; the
  other way, `fit_model_glass`: the three numbers nearest a material's index, #241). The
  module docstring has the formula and where it came from. Do not use OL's `AbbeMaterial`.
- `c.materials`: materials offered by name (`WINDOW_MATERIALS`), the OL data set where OL's
  pick by name is poor (`optiland_source`: diamond = Peter 1923), labels (`material_label`), `named_material` and `resolve_material` (name, label or custom index + Abbe number, for scripts and agents).
- `c.perturbation` (#252): build errors for tolerancing, never bench state. `ElementErrors` (per
  element: decentre, tilt, wedge in x/y, focal length %, centre thickness, gap; `ERROR_KINDS`);
  `perturbed(OS, errors by element index)` -> a copy: radii scaled by (1 + %), first glass
  thickened, elements behind and IP moved by thickness + gap changes, the EP (when set) goes with the
  element behind it, keeping its distance from it (from the element in front when none is behind), as the IP does from the last (#253); misaligned
  lenses -> `PerturbedState` (an OS subclass) with `misalignments` by element id, applied by
  `misalign` when `c.optic_builder` builds the `Optic` (each surface's OL `cs` x, y, z, rx, ry,
  rz). Tilt about mid-thickness on the axis; wedge = back surface turned about its vertex.
  `c.evaluation_plane.cut_off` of a `PerturbedState` gives a `PerturbedEvaluatedState` (both
  subclasses) keeping the misalignments of the lenses kept (#253). Zero errors -> a plain equal OS. Used by the tolerance analysis. The source's errors (#254)
  go under `SOURCE_INDEX` (-1; "source" in plain errors, `errors_from_plain`): its `gap_mm`
  moves `OS.source_z` away from the first lens in `perturbed`; decentre and tilt change the
  fields traced (`moved_light`: a beam's offset/angle, an object point's position). With the
  scan mirror on, `c.ray_launch` adds a beam's offset (0 for the mirror's own) to the mirror's
  rays, so it moves the scanner across.
- `c.optic_builder`: OS -> OL `Optic` (`build_optic`), rebuilt on every update; `glass` (cached,
  shared by every build); clear apertures on every lens surface (its own, else the lens's); a set iris is a flat surface,
  an open one has none; the OL stop is the first lens surface, or the element the flds fill
  (`filled_stop`); `is_afocal` (a focal length of 1000 km or more is
  infinite, #57; use it, not `isfinite`); `build_optic_for_beam` /
  `build_optic_for_object` (OL's own object + entrance pupil, for ZMX export,
  `c.zmx_export`).
- `c.ray_launch`: each fld's rays made in numpy (`launch_beam`, `launch_from_point`,
  `pupil_points`), joined and traced in one call (`trace_rays`, via `optic.surfaces.trace`);
  `beam_at_first_lens` carries a beam from SP to the first lens (ZMX export).
  `launch_fields` is the entry point: when the flds fill the stop it aims them together
  (`_Aim`; `unaimable_fields`). A design cut off at the EP (`c.state.EvaluatedState`, bench.md)
  is aimed by its whole design when the stop is behind the EP (`_aiming`, `c.stop.aiming_design`),
  the rays then traced through the cut one. `AimMemory` (OM's `aim_memory`, used by `trace_fast`) starts
  each redraw from the last solution.
  A chief-ray first guess that a surface blocks (pupil aberration of a wide-angle retrofocus lens)
  is replaced by a scan for one that reaches the stop (`_Aim._reaching_start`); else the field was
  "unaimable" and launched as typed, i.e. vignetted. A search that ends short of the stop's centre
  is run again from that scan's start (`_Aim._aim_chiefs_again`, 261204); so is one started from the
  scan that reaches the stop but that a surface behind it blocks (`_Aim._gets_through`; that second
  scan prefers rays that reach the image, #242, 261206).
  `BeamField.vignetting` (#222, Zemax's VDX VDY VCX VCY VAN): `vignetted_pupil` maps a beam's pupil
  points to the window (compress, turn by VAN, shift), the first thing `launch_beam` does and what
  `_Aim._targets` aims at, so every analysis follows (fans: `RayFanResult.pupil` is then the window).
  `fields.vignetting_at_angle` gives a swung beam the factors interpolated from the design's beams
  (linear in angle^2): the beams on the query's side of the axis as they are (a beam gets its own at its
  own angle, of either sign, #234), the others mirrored (decentre along its lean, tilt) where the side
  has none at that angle. `fields.swung_vignetting` (used by `swung_to_angle`) gives a beam leaning off
  the axis the design's factors are for (the tolerance grid's x and diagonal points) the positive side's
  factors with the window turned to its lean (`_turned`: decentre turned, VAN added). `BeamField.pivot_z_mm` (#224): `fields.swung_to_angle` re-aims a pivoted beam
  through that z (`fields.pivoted` gives the offset that keeps it, also for the exit pupil probe, #218);
  `set_field_value` of an offset clears it. Probes of the system itself put a beam
  on the axis with default factors.
  `BeamField.angle_x_deg` / `offset_x_mm` (#210): a beam tilted in x too, direction (tan x, tan y, 1)
  as Zemax's field angles; set by a galvo's ZMX import, the scripting API and analyses (`replace`).
  `fields.chief_ray_angle_deg` = angle to the axis (`BeamField.angle_to_axis_deg`);
  `swung_to_angle` swings along the way the beam leans; `tilted_across` steps at right angles.
  Analyses that use OL's own object/pupil (MTF, wavefront, `build_optic_for_beam`) take the angle
  to the axis in y: right for round lenses, approximate otherwise.
  `BeamField.round_across_beam` (#208): `launch_beam` makes the SP section an ellipse stretched by
  1/cos(angle to the axis) along the tilt's projection (`_section_offsets`; vergence works from
  the stretched position); the only place the geometry lives. No effect while the flds fill the
  stop (`_Aim`, which takes the x tilt and `offset_x_mm` into its guess) or the scan mirror is on
  (`fields_match_mirror` refuses a mirror with x tilts in a file; switching it on makes new beams).
  Pupil coordinates mean the entrance pupil also while the stop is filled (#212): `_pupil_signs`
  reads from the aiming's Jacobian (stop position per unknown) whether the stop is an inverted
  image of the entrance pupil, per axis, and `_Aim._targets` then aims at -(px, py) of the stop.
  Fans, spots by pupil point, wavefront maps and the like then run as in Zemax, whose (px, py)
  is at the entrance pupil. Assumed for real aiming too (no Zemax run has an inverted stop with
  RAIM on); a beam's unknowns are its place at SP, an object point's its slopes (entrance pupil
  assumed in front of the object).
  `launch_from_point` (#220) launches a finite object's rays as Zemax with aiming off: pupil point
  (px, py) is the ray from the object point to (px R, py R) on the plane of the first lens's
  front vertex, centred on the axis, R = d tan(asin(NA/n)), d the object-to-lens distance. So
  tan(angle), not sin(angle), is even in px; the on-axis marginal ray still has sin = NA/n; an
  off-axis point's cone is the pupil disc seen obliquely (not round); chief ray as before.
  That plane is the entrance pupil whenever the fields are not aimed at a stop (a stop in front
  of the lens or the lens itself; RaCr's unaimed rays have always been centred on the first lens).
  When the fields fill a stop (`_Aim`) the ray goes to (px, py) of the stop, i.e. real aiming,
  and NA is not used, as in Zemax with real aiming. A point on or behind the lens plane (virtual
  object, d <= 0) keeps the old round cone about its chief ray, even in sin(theta).
- `c.aiming`: `aim`, the vectorised Newton/Broyden solver for real ray aiming (no optics).
- `c.scan_mirror`: the mirror on SP, over- (#79) or underfilled (`ScanMirror.underfilled`, #208): `set_scan_mirror` (rules: the scan it
  takes from the flds and the flds it then makes; an SP on the first lens goes to the axis start,
  unlocked, #265), what may be edited meanwhile
  (`check_may_set`, `check_may_add_or_remove`, `fields_sharing`), `fields_match_mirror` (files),
  and the geometry: `mirror_rays` (rays spread over the turned elliptical face),
  `side_outline`, `laser_coordinates` (where on the laser a ray came from). Geometry in its
  docstring. Setting: `ScanMirror` on `OS.scan_mirror`. Underfilled: `_underfilled_rays` traces
  the laser's section (pupil = laser, `laser_diameter_mm`) to the turned face plane and reflects
  it; `MirrorRays.hits_face` False (outside the ellipse) -> `launch_beam` sets those rays' `i` to 0.
  Scan flds then have the laser's diameter (`scan_beam_diameter_mm`) and `round_across_beam`;
  `ray_weights` uses pupil coordinates (the laser's edge); `mirror_power_shares` counts hits.
  Analyses that aim a copy of a field at a stop would ignore the mirror: relative illumination and
  the overlays' rays launch as described instead (analyses.md, 261205 log, #134).
- `c.light_guide`: the end of a light guide (fibre) on SP (#330; `OS.light_guide`, `LightGuide`):
  `set_light_guide` / `clear_light_guide`; it makes the flds as the scan mirror does (object points
  at its centre and rim, `POINT_HEIGHTS`, x every wavelength; guards `check_may_set`,
  `check_may_add_or_remove`, `fields_sharing`; file check `fields_match_guide`; list names
  `point_place` names them in legends; the user's light is kept aside, `LightGuide.light_before`
  (`LightBeforeGuide`, with its `fields_fill_stop`), and `clear_light_guide` puts it back, fitted to the design
  now: a scan mirror's beams made afresh, fill-the-stop only with a stop and no mirror, object points whose NA the
  SP medium no longer allows replaced by the guide's centre points). Its points are
  Gaussian under `OS.beam_profile` (`beam_profile.is_gaussian`); `emission_weights` for the light
  delivered (`c.collection`). Simplifications in its docstring.
- `c.beam_profile`: uniform or Gaussian beams (#133; `OS.beam_profile`): `ray_weights` (the
  brightness of each ray, from its pupil coordinates; a spot's rays also by their area:
  `c.spot_pupil`, analyses.md), `weighted_mean`, `share`,
  `mirror_power_shares`, `set_beam_profile`, `set_fill_factor` (`OS.gaussian_fill_factor`,
  #141: 1/e^2 diameter over the edge's; `FILL_FACTOR_RANGE`), `gaussian_diffraction_limit`.
  Definition in its docstring. ZMX writes it as `GFAC 1/F^2 1` (`zmx_export`).
- `c.fields`: the two kinds of fld (`BeamField` = object at infinity, `ObjectPoint` = finite
  object on SP); switching a design between them; `field_height_mm`, `chief_ray_angle_deg`, `swung_to_angle`
  (one fld at another angle, for analyses); `has_one_beam_angle` (every fld a beam at one angle:
  what a collimated output does, `c.focusing`); `source_plane_is_placeless` (collimated, one angle, no
  scanner: the SP has no position, so the source gap's lock may tie it to a lens yet to come, #300),
  `has_angled_beams`, `diverging_point_distance_mm` (the point source's distance in front of SP);
  `set_rays_per_field` (rays drawn per fld, `OS.rays_per_field`; limits in `c.state`); `set_wavelengths` (#137: every position (flds equal but for wavelength and colour) at every wavelength, position-major; OM `set_field_wavelengths`, `_edits_fields`; under the scan mirror it hands to `scan_mirror.set_wavelengths`).
- `c.black_box`: a vendor's black-box lens as a surrogate fitted to rays Zemax traced through
  it (#266; format and fits: evaluation repo, its #26-#34): `read_surrogate` / `Surrogate`
  (`at(um)`: own wavelength or interpolated inside the range, else `ValueError`; `paraxial`);
  `BlackBoxInteraction`, the OL interaction model on a flat surface `input_offset_mm` behind
  the input plane, handing on rays referred back to its plane for the plain output-plane
  surface behind; outside the fitted domain -> NaN, blocked -> `i` 0. `reverse=True` (a box turned round, #299): see below.
  `BlackBoxSurface`: the box front records where rays *arrive* (not the referred-back point),
  so ray paths and footprints are right; its recorded directions are those leaving.
  `check_black_box_wavelengths`: in a band, and one of the file's own if the band has too few to
  interpolate (`INTERPOLATION_FEWEST`). Format version 2 (#299): `Surrogate.bands`, each `Band` its
  own wavelengths and powers (`interpolate(..., powers)`); bands may meet at one shared wavelength
  (Cousa's at 780 nm: `band_holding` gives the lower band, `wavelength_bands_um`/`range_text` join them);
  a gap between bands (none in the packaged boxes) is refused by `at`, `covers` and the check, naming
  the ranges (GDD per band, NaN in the gap); version 1 is one band. `Surrogate.input_stop_radius_mm` (#294; `l.whitebox.
  BOX_INPUT_STOP_MM`, not in the fitted files): the vendor file's stop on the input plane, which the
  fit was made without; `BlackBoxInteraction` sets `i` 0 for a ray beyond it on that plane (a
  ray outside the fitted domain too: carried straight on, `_carry_straight_on`, not NaN, so not
  a 'lost' ray of `c.black_box_notes`). One `hypot` per trace, nothing without a stop.
- A black box on the bench (#266): a `PlacedLens` with `black_box` = the part number
  (`is_black_box`), two flat air surfaces (body front, output plane: `c.placement.
  black_box_surfaces`). `c.optic_builder._add_black_box` puts `BlackBoxInteraction` on the
  first (input offset = the surrogate's `lens_front_z_mm`; made a `BlackBoxSurface`), no rims (the surrogate clips), air
  both sides or `ValueError`; every build ends with `use_black_box_paraxial`. A beam the box has
  no data for is refused where boxes are placed (`c.placement`) or replace a lens
  (`c.replacement`), fields edited (`c.fields`, rolled back) and built:
  `c.black_box.check_black_box_wavelengths`. Any temporary `OS` built to measure a lens (e.g.
  `c.fields.place_object_in_front`, #273) must carry the design's own wavelengths, or a box refuses
  the default 555 nm. `Surrogate.group_delay_dispersion_fs2` (#289, analyses.md: the
  box's GDD from its path against wavelength; `BlackBoxInteraction.input_rays`: the rays of the latest trace on the input plane). `Surrogate.source`: the archive's name (no hash), the OpticStudio version and the fit's checks. Air both sides is refused the same way (#270,
  `c.black_box.check_black_box_media`): in `placement` (insert, append, delete: the gap in front
  takes both gaps' place), `media.set_gap_medium`,
  `replacement`, any move (`moving.move_element` tries it on a copy first: `moving.box_move_refusal`,
  whose reason `SideView.on_element_dragged` and `key_planes.move_to` show; a box carried past a
  lens, or past an iris that parts two media) and `project_file` (named designs too).
  Its focal length (`c.replacement.focal_length_mm`)
  is the surrogate's. Turned round (`PlacedLens.flipped`, #299: `c.assemblies.flip_lens`, Bench `flip_lens`, F key, saved in the project file, v30): see below. A replaced lens of the other kind (box <-> glass) comes unflipped. Refused: Plossl, Seidel (`BLACK_BOX_REASON`, only for a box in front of the EP, #276), transmission
  (only the Cousa has a measured value, `l.whitebox.BOX_TRANSMISSION`; else `c.transmission.black_box_reason`, #289), ZMX export, STEP solids, a new
  vendor or part number as a user part (part file v10); tolerances only mounting
  (`BLACK_BOX_BASIS`; own values of `BLACK_BOX_FIXED` refused and ignored), `c.perturbation`
  leaves it as fitted. Project file v28: `{"type": "black_box", "front_z_mm", "part_number"}`.
- A black box turned round (#299; `PlacedLens.flipped`): `optic_builder._add_black_box` puts
  `BlackBoxInteraction(reverse=True)` on the first surface, which is then the surrogate's *output*
  plane (light arrives there; the body, `black_box_surfaces`, is the same two flats, drawn
  mirrored: `plot_geometry.lens_outline` puts the input stop 1 mm in front of the far end).
  `_reversed` solves, per wavelength, for the input-plane ray whose forward image is the reverse of
  the arriving one (`c.black_box_inverse.solve_input_ray`, #302: from an approximate inverse fitted
  per wavelength to the rays let through, its own correction, Newton with the exact Jacobian as a
  fallback; residual 1e-10 mm / 1e-12), emits it reversed with the forward optical path, and stops (`i` 0, carried straight on,
  never NaN) a ray with no solution, one the clipping blocks, or one beyond the input stop on the
  input plane. `input_rays` holds the solved forward rays (GDD). `paraxial_matrix` is `[[d, b],
  [c, a]]` between the planes. A stopped ray is vignetting, not a `black_box_warnings` 'lost' ray,
  unless `black_box_inverse.beyond_fit` marks it (`BlackBoxInteraction.outside_fit`): its approximate
  start is outside the domain but not beyond the input stop, for a target near the images the inverse was
  fitted to (`TARGET_REACH`), e.g. a point beyond the Cousa's 7 degrees; `black_box_warnings` counts it
  (forwards `outside_fit` = the NaN rays). Brute force (review 0.0.11): every ray let through forwards is
  let back through, but ~1e-5 on the clipping's very edge (the start falls on the blocked side and is
  given up), far below the clipping fit's own error.
  Round trip forward -> reversed: 2e-11 mm, 5e-12 in direction, equal optical path.
- Which way round a box is (#299): drawn as a body that narrows towards its output (focus, sample)
  end (`c.plot_geometry._box_body_outline`; `BOX_TAPER_START`, `BOX_TAPER_WIDTH`), and said in words by
  `l.whitebox.facing_text` / `side_names` (objective: back aperture / sample; scan lens: scan mirror /
  focus; else input / output) through `c.plot_geometry.black_box_facing` ("sample side faces the
  light") and `black_box_side_text` ("reversed: ..." when turned round, else the facing). Used by the hover tag, status line
  after a flip, flip menu tooltip, bench viewer, report names and table, `ElementInfo.reversed` /
  `.facing`, MCP `get_design` elements (`reversed`, `facing`).
- `c.black_box_inverse` (#302): `solve_input_ray(transfer, targets, clipping)` (the inverse of a
  `RayTransfer` at one wavelength, vectorised); `approximate_inverse` (`InverseFit`: polynomials of
  the forward form, order 7, least squares to the images of a grid of the rays the box lets through;
  ~25 ms, kept in `RayTransfer.cache`). Start from G(target); give up at once a start beyond
  `START_REACH` (1.02 of the domain), blocked, or with an image `START_RESIDUAL` off; correct by
  q + G(target) - G(F(q)) (1-2 steps), Newton (`RayTransfer.with_jacobian`, exact) where that does
  not halve the residual. About 2 evaluations of `F` per ray let through (was ~30); ~3x the forward
  map's time (4x for tiny batches). `c.black_box` evaluates through `polynomial_values` (256 rays at
  a time, terms as rows: 2-3x quicker than `basis @ coefficients`, forwards too).
- `c.black_box_notes`: `black_box_warnings(state)`: per field, the share of rays outside the
  fitted beam (NaN, so not `transmitted`), lest the loss pass for vignetting. Shown in the
  status line (worked out at each change, kept through drags), HTML report and MCP
  `get_summary["warnings"]`. One trace per field, only with a box.
- `c.black_box_paraxial`: OL workaround (`optiland_fix.md`): OL's paraxial trace ignores
  interaction models (evaluation#119). `use_black_box_paraxial(optic)` gives a system holding
  a box `BlackBoxParaxial` (box's 2x2 matrix; reversed `[[d, b], [c, a]]`); others keep OL's.
  `trace_generic` is a copy of OL 0.6.3's plus one branch.
- `c.field_colours`: the colour each fld is drawn in (`field_colours(state)`; never read
  `field.colour` to draw): `OS.colour_rule` (`ColourRule` in `c.state`) by wavelength, angle,
  offset or the user's choice. `OS.colour_rule_automatic` (#284): `update_automatic_rule` follows the
  flds (angle/position if one wavelength and several angles, else wavelength; both several: wavelength,
  off for good; `start_automatic_rule` for imports/examples keeps their rule then);
  `set_colour_rule(state, "auto")` (`AUTOMATIC`) turns it back on. Palette and hue
  picking: `raycrafter.palette` (gui.md).

## Rules and pitfalls
- A beam angle must be under 90 deg either way (`c.fields.check_field_angle`, #209): launch
  slopes are tan(angle). `set_field_value` and the ZMX import refuse others; the GUI caps 45.
- A fld's diameter is read in one place, `launch_beam`. Anything that makes beams from a beam
  (`replace`, `beam_at_first_lens`) keeps `round_across_beam`; on axis
  it changes nothing (`_probe_transmitted_beam`, f-number). `image_simulation._lighting` turns
  it off: a scene fills a round pupil. Gaussian weights use pupil coordinates, so stay round
  across the beam.
- A surface is more than its radius: use `surface_sag(surface, h)`, `LensSurface.is_flat`
  (not `isinf(radius)`: a flat base may carry aspheric terms) and `reach_mm`, and compare
  shapes with conic and coefficients too. 1/radius is still the vertex curvature, as an h^2
  term is refused.
- Every sphere or conic lens surface is a `_ConicNearestVertexPlane` (`c.optic_builder`, #226): a ray
  that left the surface in front of it just beyond it (rims that touch or overlap) meets it a short way
  back, not on the sphere's far side, as in Zemax; OL's own geometry loses it. Do not replace the
  geometry of these surfaces again without keeping `distance`.
- Optiland keeps a ray it failed to place on an even asphere: every `even_asphere` surface is
  given `c.optic_builder`'s checked geometry (`optiland_fix.md`). A conic without aspheric
  terms stays a standard surface (exact, faster).
- A fold mirror is a tilted `_MirrorFace` surface in air: `aperture.r_max` may not exist, and
  a surface's rays are not all near its vertex z. Rays that would meet its back get NaN.
- A model glass (index and Abbe number, at the d or e line, and perhaps Zemax's dPgF: `MODEL nd=.. Vd=..`
  `[dPgF=..]` / `MODEL ne=.. Ve=..`) is a material name; `glass` makes a `c.model_glass.ZemaxModelGlass`
  for it (Zemax's formula, 1e-9 of Zemax's index; an e-line one is first turned into the d-line
  numbers that give the same n_e and V_e). It has none of a `Material`'s data attributes: ask
  `c.glass_path`. Zemax has no water or diamond of RayCrafter's data: export writes a model glass fitted to
  them (`c.zmx_media.model_glass_for`, #241, `files.md` 261205).
- Load glasses through `c.optic_builder.glass`, never `Material(name)`: Optiland takes the
  nearest name when there is no exact one (SF3 -> LASF35) and gives some glasses other data than
  Zemax (B270 by 8e-5). `c.glass_catalogues` does what Zemax does: exact name (any case), searched
  in the catalogues of the file's `GCAT` line, else `DEFAULT_CATALOGUES` (the bench keeps only
  names); a name no catalogue has raises ValueError, never another glass (#213). Data: Optiland's
  database where equal to Zemax's, else RayCrafter's copy of Zemax's AGF entry
  (`material_data/zemax_glass/<CATALOGUE>.json`, made by `scripts/make_zemax_glass_data.py`: only
  glasses Optiland lacks, plus `--override` ones whose Zemax index is known; add a catalogue
  by running the script on its AGF). `zmx_import` refuses a file whose glass would mean another
  glass on the bench (F2 of CDGM first) and notes a few-1e-5 maker difference.
- A surface may have its own clear aperture (`LensSurface.semi_aperture_mm`, #146; None for
  catalogue singlets and doublets). `PlacedLens.semi_aperture` is then the widest, for lists and
  labels. Where one face is meant, use `PlacedLens.surface_semi_apertures_mm` (stop and back
  aperture: the front one; a stop: `stop.stop_surface_number`). `glass_elements` gives each element its two face sizes, `face_sag`
  a face's shape out to the element's edge (drawing: report3d.md). Designs get it from
  a catalogue (catalog.md), and ZMX import of lenses not in the catalogue from the file's
  apertures (files.md, #148).
- With the scan mirror on, the flds are its scan (every angle x every wavelength, ordered by
  angle then wavelength) and `launch_beam` takes only a fld's angle and vergence: the rays fill
  the mirror's outline. Edit flds only through `c.fields.set_field_value` and the model's
  add/remove, which keep to this. Ray paths drawn start on the face (`c.analysis`,
  `_start_on_mirror`). Not applied to aimed flds, `beam_at_first_lens` (ZMX export) or
  image simulation (switched off).
- The profile moves no ray and is not in the rays' intensity (OL's, which absorption changes):
  anything that averages over rays or counts a share of them must weigh them with
  `c.beam_profile.ray_weights` (spots carry `SpotResult.weight`; footprints
  `PlaneFootprint.weight`; `PupilWave.amplitude` is its square root). The MTF takes it from `PupilWave.amplitude`. Never: Airy radius, object
  points, relative illumination, image simulation.
- A design's flds are all beams or all object points, never mixed. With object points SP is the
  object plane.
- Each fld is traced at its own wavelength (nm in RaCr, um to OL).
- Behind each element is its gap's medium; the object and image surfaces are in the media at
  SP and IP (`c.optic_builder._medium_behind`). An element in front of SP gets SP's medium
  (rays start at SP). The image surface must be in the IP medium, or slopes there are in air.
- Tissue phantom (`OS.tissue_phantom`; analyses.md `c.scattered_collection`, bench.md
  `c.phantom_settings`): the tissue's exit plane (top) is the SP, or the front of a coverslip =
  the first window with its front within `COVERSLIP_GAP_MM` (0.01) of SP; a farther window is
  not one. Coverslip: the SP gap is the tissue (`phantom_medium`). None (supported, Rob 261208):
  the SP gap is what is above the tissue (immersion, or air when dry) and the light leaves the
  tissue straight into it (the same flat stack with no glass layer: Fresnel, TIR into air). An
  SP gap holding the tissue (`source_gap_holds_tissue`: still the medium `set_tissue_phantom` put
  there, `OS.source_gap_tissue`; never by index or kind) with no coverslip is refused. The flds stay the object points; the phantom adds no rays to them and
  no other analysis reads it. Its rays are launched by `c.scattered_collection` (refracted into
  the SP gap medium, stepped back to SP) at `phantom.wavelength_nm`, not the flds'.
- An object point's NA is n sin(theta) in the SP medium: `launch_from_point` uses NA/n, as
  OL's `objectNA` does. NA means the on-axis marginal ray's sin(theta) (times n), as in Zemax's
  Object Space NA; the other rays are not even in sin(theta) (#220, see `launch_from_point`). OL's ideal lens in a medium focuses at n' f (its f is the power in
  air), aberration free.
- A design may carry its own stop (`LensSurface.is_own_stop`, from the file's STOP). A lens that
  is the stop has it there (`c.stop.stop_surface_number`, `stop_z_mm`), else at its front. OL's
  stop is there only while the flds fill it; flds launched as typed keep OL's pupil at the front
  of the first lens, where they are centred.
- Rim rays are aimed inside the stop by `STOP_FILL_FRACTION` (1e-7 of its radius); it must stay
  further inside than the coarsest aiming tolerance (`c.ray_launch.AIM_TOLERANCE`,
  `WARM_AIM_TOLERANCE`: 1e-8, 3e-8), or edge rays are blocked. Zemax's rim rays are at exactly 1,
  so the inset is the error of a ray-by-ray comparison with Zemax: keep it small (#239).
- Launch several flds with one `launch_fields` call: aiming them one by one costs a set of
  traces each. Nothing should assume a ray starts where the fld describes it.
- Blocked rays (outside a lens's clear aperture) get zero intensity; analyses drop them
  (`c.analysis.transmitted`). No light -> say so, never crash or show NaN as a number.
- OL's object, pupil and field angles are system-wide, so RaCr launches its own rays; only ZMX export
  uses OL's object model.
- Every OL bug workaround: one marked place + `optiland_fix.md` entry (dev.md).

## Log
### 261123 OL as the optics engine (pilot)
D: OL for ray tracing and analysis, not our own engine.
W: on SMOD4.5 matches Zemax to 4 digits for ray quantities; imports Thorlabs ZMF. Wavefront
quantities (RMS WFE, Strehl, PSF, MTF) wrong off axis from an ideal-lens OPD bug (reported
upstream; real-lens systems unaffected).

### 261123 Rebuild the OL system on every change (pilot)
D: OM keeps its own simple state; a fresh OL `Optic` is built from it per update.
W: no stale surfaces after add/delete/flip; ~8 ms/build. Lens-level layer over OL's surfaces.

### 261124 Lens surfaces have their clear aperture (#3)
D: every surface blocks rays outside the lens's clear semi-aperture; analyses use only rays that
get through ("no light" if none). MTF uses the on-axis transmitted part of the beam. Blocked
rays drawn up to the rim plane.
W: without apertures, beams wider than a lens traced through non-existent surface -> wrong
results/NaN/crash. Matches Thorlabs' ZMX (fixed aperture per surface); Zemax check #4.

### 261124 One wavelength (555 nm) for every lens
D: all tracing at 555 nm; picker lists catalogue f. IR-designed lenses come out a few % off.
X: superseded by 261124 "Each fld traced at its own wavelength".

### 261124 Each fld traced at its own wavelength
D: default 555 nm; dispersion shows (e.g. chromatic focal shift between blue and red flds).
X: 261124 "One wavelength (555 nm) for every lens".
W: Rob's choice; using wavelength only for colour would mislead.

### 261124 Each fld's rays launched by RaCr, not OL (#7)
D: OL system built once per update; rays made in numpy (`c.ray_launch`), traced with
`optic.surfaces.trace`. MTF still uses OL's object and pupil, so ignores fld offset (#10).
X: pilot "beam vergence is an object at -1000/V mm" (analyses.md), except MTF and ZMX export.
Where a beam is defined: later superseded by 261126 SP (bench.md).
W: OL's aperture/object/field angles are system-wide; one build per fld would cost ~8 ms each.

### 261126 Faster updates: shared glasses, one trace for all flds (#27)
D: each glass loaded once, shared by every build (`optic_builder.glass`); `trace_fast` traces
every fld's spot and SV rays in one call. Threaded/every-few-frames tracing put off.
W: glass lookups were nearly all of a rebuild; a trace call costs about the same for few rays as
many. 12 lenses x 9 flds: 260 -> 66 ms/frame (M2, offscreen), 17 ms tracing; thread gains little.

### 261126 A finite object is points on the SP (#29)
D: flds are all beams (object at infinity) or all `ObjectPoint`s (x, y height, object-space NA)
on SP (= object plane); no `object_z`. Rays fill a cone of half-angle asin(NA) about a chief ray
aimed at the first lens centre (stop item later). (The rays' spread changed in #220: below.) Switching keeps each chief-ray angle; with SP
on the lens, the object goes to its front focal plane. Project format 2.
W: Rob's choices. SP (#41) already did what `object_z` would; one kind per design, as in Zemax,
keeps magnification, MTF and ZMX export well defined.

### 261128 Fields coloured by a design-wide rule (#86, #25)
D: `OS.colour_rule`: wavelength (default), angle/position, offset, custom; `fld.colour` used only
under custom. Ruled colours go in order of first appearance. Old files with a hand-picked colour
open as custom. ZMX with several angles -> angle rule, one angle -> wavelength. Rob agreed.
W: colours follow values as they change; first-appearance order keeps them still during a drag.
Colouring a one-angle ZMX by angle would make all its fields alike (departs from the issue).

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

### 261130 Overfilled scan mirror: its outline sets the beams (#79)
D: optional mirror on SP (minor axis, thickness; face sqrt(2) x minor long; axis at half the
thickness; 45 deg at rest). While on, the flds are its scan (angles to a max, every wavelength)
and rays fill the face, uniform. No clipping or collision checks: SV draws it at true size. Off
by default.
W: Rob's choices: the lab's lasers overfill the mirror a little, so the beam's width along the
scan changes (+8%/-9% at -/+10 deg). Tried first: a laser narrower than the mirror (little
changes).
N: Gaussian brightness across the outline is left to a beam profile issue.

### 261130 Beam profile: uniform or Gaussian cut off at 2 SD (#133)
D: design setting, uniform by default; the scan mirror switches it to Gaussian. Edge (2 SD = 1/e^2
radius): beam width, filled stop, or mirror at rest (the laser stands still before the mirror).
Object points and scenes stay uniform. Stage 1: ray averages and power shares; stage 2: PSF,
Strehl, MTF. The 2 SD level may become a setting later.
W: Rob's choices. Rejected: always Gaussian (camera and telescope light is uniform, Zemax
comparisons); Gaussian only with the mirror (a laser into a stop would stay uniform).
N: 261130 stage 2 done: PSF, Strehl, wavefront error and both MTFs use the profile.

### 261201 SF5, SF10, SF11 from Optiland's SCHOTT-SF catalogue
D: `_load_glass` names that catalogue for these three. Rob agreed.
W: by name OL 0.6.3 loads the N- glasses (index 2.4e-4 off for SF5 at 1064 nm). With the right
data SF5 designs match Zemax's rays; SF10 and SF11 are not checked in Zemax.

### 261201 Surfaces are spheres, conics or even aspheres, without an r^2 term (#2)
D: `LensSurface` holds a conic constant and even coefficients; a surface with an r^2 term is
refused by the catalogue build, ZMX import and project loading. Rob agreed.
W: OL 0.6.3's paraxial trace ignores the term (fixed upstream, unreleased), so focal lengths and
pupils would be wrong; no catalogue lens has one.

### 261201 Two Optiland asphere workarounds (#2)
D: a ray OL cannot place on an even asphere is dropped (`_CheckedEvenAsphere`); ZMX export writes
the aspheric coefficients itself. Rob agreed.
W: OL 0.6.3 counts such a ray as transmitted and omits coefficients of 1e-16 or less. Its limit of
100 iterations is kept: at 30 about 1% of real hits were lost.

### 261202 A model glass is a material name holding its numbers (#177)
D: `MODEL nd=... Vd=...`; `glass` builds OL's `AbbeMaterial` (Buchdahl). Zemax's partial
dispersion offset is not kept (import says so). Project format 16, user part format 6. Rob agreed.
W: every surface still names its glass, so state, files and drawings need no new field. A
nearest catalogue glass instead would silently change the optics. Not checked against Zemax.

### 261204 A model glass follows Zemax's formula, with dPgF (#240)
D: `c.model_glass`: n = A + B/lambda + C/lambda^3.5 (um), with A - 1, B, C linear in (nd - 1),
(nd - 1)/Vd and dPgF (nd - 1)/Vd; Zemax's constants found from its index tables. Name gets
` dPgF=..` when not 0. OL's `AbbeMaterial` (Buchdahl) is no longer used; its e-line workaround is gone.
W: the form fits Zemax's indices to 1e-15 at 4 to 7 wavelengths for 4 glasses (and the d line of 8
more); the dPgF constants come from one glass. Zemax's n at d is not nd (by 3.5e-6 (nd - 1)).
N: the immersion Partials were not this: RayCrafter's water and diamond are real data, Zemax
gets nd and Vd of them as a model glass. See `files.md` 261204.
X: 261202 A model glass is a material name holding its numbers (Buchdahl, no dPgF).

### 261202 Custom materials: index + Abbe number at the d or e line (#184, #185)
D: a custom material is a model glass given at the d line (glass data) or the e line (oil data
sheets): `MODEL ne=... Ve=...`. Treated as non-absorbing. Rob's choice.
W: oils quote n_e, V_e. OL's `AbbeMaterialE` does not keep V_e (optiland#1087, fixed, unreleased),
so it is solved for the d-line model with the same e-line numbers (now with Zemax's formula, 261204).
Cauchy entry rejected (rarer).

### 261202 Materials named by RayCrafter take a chosen OL data set (#185)
D: `c.materials.optiland_source` names the data set where OL's pick by name is poor: diamond =
Peter 1923 formula (V_d 55.3). Water will be Daimon 20 C (#186).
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
stop or scan mirror. Galvo imports set it. Rob approved; an underfilled scan mirror is stage 2.
W: TWINKLE galvo beams were 1.8% (spot) and 5% (wavefront) low at 8 deg; now spot = Zemax.

### 261203 An underfilled scan mirror (#208)
D: `ScanMirror.underfilled` (default off) + `laser_diameter_mm` (4): the laser, a round beam, is
traced to the turned face and reflected; rays outside the ellipse are blocked. Rob approved.
W: reflection keeps a beam round across itself, so the stage-1 geometry (`round_across_beam`)
comes out exactly (tested against it) while the clipping and thickness motion need the real
reflection; the beam's centre is where the face meets the laser's axis.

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

### 261203 A finite object's rays go to the entrance pupil, as Zemax's do (#220)
D: `launch_from_point`: pupil point (px, py) is the ray from the object point to (px R, py R) on the first lens's front plane, R = d tan(asin(NA/n)). Before: direction cosines (NA px, NA py) about the chief ray (even in sin(theta), a round cone). NA still means sin(theta) of the on-axis marginal ray (n times it), as in Zemax's Object Space NA. Rob's choice (1) of #220.
W: Zemax's rays reproduced to 1e-14 mm; ray-by-ray rows of the finite-object designs compared rays that were not the same rays. Weights (#170, `ray_weights`) and spots are in pupil coordinates, so they carry over; nothing in RaCr assumed an even-in-sin cone (checked: `_stop_set_values`, the MTF and wavefront grids, relative illumination fit over the pupil).
N: the lessons' microscope RMS spot (479 -> 478 um) moved with it. A high-NA object's pupil is no longer filled evenly in sin(theta) (the sine condition); NA is still its marginal ray's n sin(theta). Stop elsewhere: Zemax with aiming off uses the paraxial entrance pupil, which for RaCr's unaimed rays is the first lens's front (the stop is there); with real aiming Zemax aims at the real stop, which is what `_Aim` does when the fields fill the stop (#204).

### 261203 Beams tilt in x too (#210)
D: `BeamField.angle_x_deg` and `offset_x_mm` (default 0; project file keys, FORMAT_VERSION 24); the
galvo import keeps each beam's true direction. `TiltedBeam` is gone (`replace(beam, angle_x_deg=)`).
Slopes are tan(angle) per axis, as Zemax fields. Rob agreed to the `c.state` change (2026-12-03).
W: the bow of a scan line (x ~ y^2) needs the x component; turning beams into y lost it (up to
1.9 mm on the TWINKLE scan lens). Analyses keep using the angle to the axis where OL's own pupil
is used (MTF); the field editor only shows the x values, set them with `Bench.set_field`.

### 261203 Beams carry Zemax's vignetting factors; sweeps pivot and interpolate (#222, #224)
D: factors per beam (state, read-only in the window), applied by `vignetted_pupil` in the launch and the
aiming; a sweep interpolates them linearly in the square of the angle and swings a pivoted beam about its
pivot. Rob approved (2026-12-03).
W: US08964096-2 (fields 0, 16, 23 deg): RMS spot against field matches Zemax to 0.1 % from 0 to 9 deg with
angle^2 (linear in the angle: 24 % off; quadratic through the fields: 2 %). Between 11 and 19 deg the
program differ for another reason (a rim where two surfaces touch, rays Optiland loses; #226).
N: the image surface's clear opening is not in the trace: Zemax's own rays at the image (fans, spots) are
not cut by it (twinkle_collection), only the share of the light through is (`vignetting`, analyses.md).
N: wrong for the ray fan, see bench.md (#228): the fan is cut by it; spots and RMS operands are not.

### 261203 A ray that started just beyond a sphere meets it a short way back (#226)
D: sphere and conic lens surfaces get `_ConicNearestVertexPlane` (`c.optic_builder`, listed in `optiland_fix.md`): where the root
nearest the surface's vertex plane lies behind the ray (beyond roundoff) and nearer than OL's pick, take it. Every other ray keeps OL's answer.
W: US08964096-2 lost 9 of 331 rays at 16 deg where the asphere in front of H-LAFL5 reaches 0.06 mm past its vertex plane at the rim: OL
rejects a root with t < 0 and takes the far side of the sphere (110 mm away). Zemax meets the point nearest the vertex plane, forward or back.
Rejected: a tolerance on how far back (an arbitrary number); a patch of OL itself (one place for all workarounds).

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
N: a chief ray blocked behind the stop at every offset keeps its first result (test). The fix of 261204 (21 deg) was already in dev
before #242 was worked: with it every angle but this one was aimable.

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
D: a packaged box carries its vendor file's stop radius on its input plane in committed code, `l.whitebox.BOX_INPUT_STOP_MM` (Cousa 10 mm; LSM04-BB, LSM54-850 and SL50-2P2 have none: their stop is the entrance pupil of an EPD of 4, 6 and 4 mm, no clear aperture), put on `Surrogate.input_stop_radius_mm` by `whitebox.surrogate`; `BlackBoxInteraction` stops rays beyond it on the input plane (`i` = 0, as an aperture), so they count in vignetting, footprint, spot, wavefront and the box's transmission share. Drawn as two blades on the input plane (`plot_geometry.lens_outline`; the plane is 1 mm behind the Cousa's front), and in the part's details ("input stop Ø20 mm"), `ElementInfo.input_stop_diameter_mm` and `get_design`. No file format change (derived from the part number); the surrogates are not regenerated.
W: Rob (2026-12-06, #294 option 1): "We must clip, yes." The Cousa's stop is also its pupil (Float By Stop Size); its surrogate was fitted with the stop widened to 13 mm, so only the box's own clipping from r about 10.4 mm was there, and Zemax stopped 19 of 331 rays (5.74 %) of the 7.5 deg beam of `cousa_with_achromat_scan_engine` that RayCrafter passed. Now 19 of 331, farthest ray 10.109 mm, as Zemax.
N: the radius is 9.99999999996 mm in the file, held as 10. A ray between the stop and the box's own limit has no definition in a fit made without the stop: with the stop it is stopped either way. The evaluation's Cousa-alone design (beam 19.99999999993 mm, the stop's own diameter) loses nothing in its Zemax-run fields (0 stopped); only its own-field sweep stops the rim from 1.5 deg (a swung beam is not centred on the stop), and its rows stay Match. Held as 10, not 9.99999999996: the beam's edge rays sit 4e-11 mm inside the stop, so the exact value would put them on a knife edge.

### 261206 Vignetting factors in a sweep: a design's own beams at either sign get their own (#234)
D: `vignetting_at_angle` builds its table per side of the axis (`_factors_by_angle`): beams on the query's side as they are, beams on the other side mirrored (`_mirrored`: the decentre along the axis the beam leans in most, and VAN, reversed), a side's own beam winning at the same angle; on-axis beams count for both.
W: the table was keyed by the unsigned angle and held the factors as they are, but the query mirrored for a negative angle, so a design whose beams are at negative angles got VDY and VAN reversed at its own angles (and the first of two mirrored beams won). Now `vignetting_at_angle(state, chief_ray_angle_deg(state, f)) == f.vignetting` for every beam.
N: US08964096-2 (beams at +16 and +23 deg) is unchanged. No Zemax run: a design with beams at negative y would show it (none in the evaluation yet). A beam leaning obliquely is mirrored along its larger axis only (approximation).

### 261206 The colour rule follows the fields until both angle and wavelength vary (#284)
D: `OS.colour_rule_automatic` (True for a new design, an import and an example that does not choose its
colours): `c.field_colours.update_automatic_rule` is called after every field edit (one decorator on the
OM wrappers `add_field` `remove_fields` `set_field_value` `set_field_wavelengths` `set_finite_object` `set_scan_mirror`, and on the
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
D: `PlacedLens.flipped` on a box means the light meets its output plane first. `BlackBoxInteraction(reverse=True)` finds the input-plane ray whose forward image is the arriving ray reversed (`c.black_box_inverse`, Newton on the fitted polynomials) and emits it reversed, with the forward optical path; stopped (intensity 0, carried on, never NaN) where there is no solution in the fitted domain, the clipping blocks it or it is beyond the input stop. Project file v30 adds `flipped` to a black box element (user part v11); upgrades give False. ZMX export, Seidel, transmission and STEP still refuse a box, turned or not.
W: a lossless lens is reciprocal, so no new Zemax data is needed (the fit is not changed). Cousa reversed at 920 nm, points on axis and 1.5 mm off, NA 0.1: wavefront RMS 0.002 and 0.009 waves, off axis leaving at 4.309 deg against atan(h/f) 4.287 (the lens's own 0.5 % distortion: the forward trace of that beam focuses at 1.4994 mm), 100 mm lens spots 0.4 and 1.8 um. Rejected: fitting a second, backwards polynomial (more Zemax runs, the same information).
X: the #266 rule "a box cannot be turned round" (`assemblies.BLACK_BOX_TURN_REASON`, now removed).
### 261206 A surrogate fitted in separate wavelength bands: Cousa 405-780 and 800-1300 nm (#299)
D: `c.black_box` reads format version 2 (`interpolation.bands`: per band `um` [low, high] and `powers`). `Surrogate.at` interpolates a wavelength from the file's wavelengths of the band that holds it, with that band's powers, and refuses one in the gap (or outside) with "known only from 405 to 780 nm and from 800 to 1300 nm"; `check_black_box_wavelengths` (placement, fields) says the same and "in the gap between its bands"; `group_delay_dispersion_fs2` fits each band's path with its own powers (NaN in the gap), the GDD spectrum leaves the gap out (`Surrogate.covers`) and its note lists both ranges. Cousa is repackaged from evaluation's fit: visible 405-780 (11 powers) and infrared 800-1300 (8), order 11, domain 13 mm and 7 deg (drawn 43.3 mm wide, was 40.7). The three Thorlabs records are those of before, byte for byte.
W: eight powers follow Cousa's visible only to 0.15 waves (one band) or 0.035 (visible band, usual powers), 0.0009 with 11, so the fit chose two bands, and a version-1 reader would have interpolated across the gap, so the file is version 2. The catalogue's listed focal length is at the file's middle wavelength, now 0.80 um (20.004 mm, was 1.046 um, 20.028); the beam default of 555 nm is now accepted. Transmission (0.86, 800-1300 nm) is unchanged: in the visible it says "outside its range".
N: the packaged file was made by `make_catalogs.py --vendor Whitebox` from the four fitted files, with the Thorlabs records then put back as before (their descriptions on dev say "Thorlabs's file", the script's wording is now "the Thorlabs file").
### 261207 A box turned round is traced from an approximate inverse (#302)
D: `solve_input_ray` starts from `approximate_inverse` (fitted once per wavelength to the rays the box lets through) and polishes with its own correction, exact-Jacobian Newton only as a fallback; rays that start outside the domain, blocked, or far off are given up without iterating. Polynomials are evaluated in chunks (`polynomial_values`). The gap optimiser gives a lost-light gap a finite merit (`LOST_LIGHT_MERIT`), not inf, which made Brent warn.
W: Rob (261207): "With the Cousa backwards the bench becomes insanely slow", "30 s to collimate". Points at the reversed Cousa (0 and 2 mm, 510 and 920 nm): window slow path 842 -> 109 ms, every tab 112 s -> 1.8 s (vignetting 102 s -> 0.5 s), collimate 51-64 s -> 0.7 s; the mirrored forward bench 90 -> 68 ms, 1.1 -> 0.9 s. Reversed is 1.5-1.8x forwards (panels, slow path); vignetting of points ~2x the same bench unflipped. Rejected: Newton from the paraxial start with central differences (#299: ~30 evaluations a ray, most for rays with no solution); exact Newton from the fitted start (7x the forward map); a fit including blocked rays (folds at 405-510 nm: error 1.3 of the domain, against 1e-8).
### 261207 Cousa's bands meet at 0.78 um: 405-1300 nm with no gap (#299)
D: the evaluation's fit now starts the infrared band at the visible run's 0.78 um (visible 0.405-0.78 with 11 powers, infrared 0.78-1.30 with 8; same samples, no new Zemax run), so `Surrogate.at` takes every wavelength from 405 to 1300 nm. `Band`s may meet at one wavelength (the reader refuses only a real overlap); `band_holding` gives the lower band at the shared one (a wavelength of the file itself, so `at` returns its entry), `group_delay_dispersion_fs2` gives it to the lower band only, `wavelength_bands_um`/`range_text` join bands that meet ("from 405 to 1300 nm"), `whitebox._gaps_nm` lists only real gaps. Generic gap refusal stays (tested on a synthetic file). Packaged: only Cousa's record changed, the Thorlabs ones are byte for byte as before.
W: Rob would not release v0.0.11 with 780-800 nm refused. Evaluation numbers: 0.80 um left out and interpolated from 0.78 and 0.8155 um upwards 2.2e-7 mm and 0.0004 waves (limits 1e-4, 0.01); the two bands differ by 2e-9 mm and 1.3e-6 waves at 0.78 um; EFL and GDD are smooth through 780 nm (GDD kink under 1 fs^2 in 6300). Alternatives: more bridging samples (0.75, 0.71 um) gave no better fit; one band over everything still 0.15 waves.
X: 261206 A surrogate fitted in separate wavelength bands: Cousa 405-780 and 800-1300 nm (#299) (its gap only; bands kept).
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
D: a paraxial lens may carry `LensAberrations` (W040..W311, um of OPD, + full field): OL's thin lens, then each ray turned by -grad W / n' in direction cosines and given -W of path (Welford/Zemax signs, as `c.seidel`). rho = r / semi-aperture, H = tan(angle) / tan(full field), both as vectors (theta from the ray's own field direction). Kept in um, shown in waves at the selected field's wavelength. Seidel gives it its dialled terms through the paraxial rays (`seidel_terms_mm`); its thin lens adds none (it images every plane perfectly in OL).
W: Rob asked (#323) for sliders for the five Seidels on a paraxial lens, for teaching. Direction cosines, not slopes, so rays stay normal to the wavefront the OPD analyses see (transverse = -f grad W only to first order: 2 % at f/10, 4 deg). um rather than waves: a fixed element, like glass. Seidel analytic rather than refused: its read-back is the teaching point, and a fit of LA1509-A's own five terms traces LA1509-A's fans to 3 %. A plain paraxial lens is still refused (#232).

### 261208 A paraxial lens with aberrations takes H from the light's field, not each ray's angle (#323)
D: t = (slope - c (x, y)) / tan(full field), c = u_m / y_m of the axial beam arriving at the lens (selected field; beams: their vergence about their centre; object points: from the axial point; 0 where it focuses on the lens). So H is the angle of the light seen from the lens's centre: a collimated beam's angle, or that of the point it comes from or converges on; the axial beam has H = 0 and all rays of a field share H. Same as splitting each ray into the chief and marginal rays (y = H ybar + rho' y_m, u = H ubar + rho' u_m), scaled so the full field keeps its meaning. rho stays r / semi-aperture (stop-shift mixing kept, Rob's teaching point). c is set on every build (`set_arriving_vergences`, before `misalign`: OL's paraxial trace is centred), so moves, f changes, fields and tolerance errors of lens and spacing are seen. `seidel_terms_mm` uses the same field (ubar - u hbar / h). Collimated light: c = 0, the trace is the old one to the bit.
W: behind a powered lens H picked up the convergence y u_m / y_m, even on axis, so opposite terms did not cancel (f = 200 with +1 wave, f = 1e6 with -1 in contact behind, 0/1.5/3 deg: W131 0.18, W222/W220 0.5, W311 1.1-1.5 waves RMS left; now <= 0.0002). 10 mm apart: W222/W220/W311 cancel (H rho is the Lagrange invariant), W040 leaves 1 - 0.95^4 (0.015 waves), W131 0.01. LA1509-A filling, to 1 deg, corrector 1 mm behind with its negated Seidel W scaled to the corrector's rim and field: 1.02-1.04 -> 0.004-0.017 waves (was 2.8-3.1 before the fix); AC254-100-A at 12 mm to 3 deg 0.38 -> 0.003, but filling it 0.069 -> 0.109 on axis (third order balanced against fifth). Seidel row behind LA1509-A vs traced W: 1.4-4.6 %.
X: 261208 Paraxial lens with aberrations: a thin lens plus five Seidel terms (#323) (its H = tan(angle) / tan(full field) only).

### 261208 Fit the beams to the aberrated lens (#323)
D: ticking "Aberrations" on a paraxial lens (window), placing one with the box ticked, `Bench.add_aberrated_lens(fill=True)` (default) and `set_lens_aberrations(fill=None)` (only when the lens was plain; True forces, False never) make the lens the stop, have the fields fill all of it and set its full field to the largest field's angle there (the light's field, `paraxial_field_slope`, as the trace's H; at the stop the chief ray's). "Fill this lens" in the panel does it again (its own undo step). Nothing is locked; `seidel.scale_note` says how the sums read the terms once the beams are changed. A given `full_field_deg` is kept.
W: Rob: fit the beam to the lens, not the lens to the beam; reuse the stop machinery, which also handles optics in front. The full field is the arrival angle after that optics (a test puts a paraxial lens behind LA1509-A and reads its row back as 1.000). X: Rob wrote "full field = the design's largest field angle if not zero, else keep it": with every field on the axis that kept 5 deg, and the Seidel card (whose largest field is then 10 deg) read W131, W222 ... as 2x; so it is Seidel's own largest field here. One line in `fit_beams_to_lens` to change. N: `stop_fill_fraction` below 1 is not seen by Seidel's pupil (`optic_builder._set_pupil` uses the stop's whole radius), so the note does not report it.
N: 261208: superseded for when it happens: only "Fill this lens" and `fill=True` (default False) fit
the beams; ticking or placing changes only the lens (gui.md "The aberrations panel is docked ...").

### 261209 A light guide is a disc of object points with a cone each, Gaussian by default (#330)
D: `OS.light_guide` (core diameter, NA) makes the flds: object points at the core's centre and rim (+-r in y) x every wavelength, each with the guide's NA; the beam profile (Gaussian by default, fill factor against the cone's edge) weighs their rays across the pupil. Light delivered samples the core by area and each point's cone about the axis with `emission_weights` (cos(theta) x Gaussian in sin(theta) / NA: even radiance within the NA, as a multimode fibre's nearly is). New guide 0.2 mm, NA 0.22. Project format 33.
W: Rob (#330): an extended source, so the core images as a disc (he chose it over a diverging Gaussian beam, which is one virtual point with no etendue). Reuses object points, so every analysis works unchanged. Left out: off-axis points' cones aimed at the first lens's centre (Zemax's object point), not along the guide's axis (matters for a guide wide for its distance to the lens); drawn rays and image analyses weigh across the pupil plane (Zemax's object point; tan theta), light delivered in the direction sine: cos^4 apart, 2 % at NA 0.22, 15 % at 0.39 at the edge; a guide off the axis or not round.

### 261209 Leaving the light guide keeps only its centre points (Rob)
D: `clear_light_guide` (and beams, via `set_finite_object(False)`) keeps the centre point at each wavelength and drops the rim points; the field list names the guide's points ("Centre 488 nm", "Rim above ...").
W: Rob found the default design's three beams became nine fields, left behind as unexplained copies when going back to beams. Keeping all points as the user's own (the first version) was rejected for that reason.

### 261209 A light guide is a source of its own, not a set of fields (Rob)
D: switching a guide on keeps the user's light aside (`LightGuide.light_before`: fields, selection, profile, scan mirror, SP z and lock; format 35) and switching it off puts it back as it was. The window shows the guide (sliders, `FibreSketch`, its wavelengths in the list's place), never its points as fields. The analyses of one fld do not apply (`availability.NOT_FOR_LIGHT_GUIDE`, Rob: "does not apply for now"); the spot is the image of the whole core (`c.light_guide_image`). Several wavelengths, set with "λ" (Rob wrote "wavelength(s)"; assumed, not asked).
W: Rob: "The user has selected a fibre ... It is its own thing", independent of beams and object points. The guide's points stay as `OS.fields` internally (tracing, drawing, light delivered and ZMX export need nothing new) rather than being made at trace time: every analysis reads `OS.fields`, so that would have touched ~40 modules. Rejected: reporting field analyses at the core's centre and edge (Rob chose "does not apply").
X: 261209 "Leaving the light guide keeps only its centre points (Rob)".

### 261209 A light guide's cones run along the axis, not towards the first lens (Rob)
D: `ray_launch.launch_from_point` centres a guide point's pupil disc straight in front of the point, so its chief ray is parallel to the axis (object-space telecentric); other object points are still aimed at the first lens's centre, as Zemax aims them.
W: Rob asked why the rim beams pivot towards the lens centre: a fibre's face sends each point's light about its normal. Drops the first simplification of "A light guide is a disc of object points ..." (261209); the light delivered already took the cones about the axis.

### 261209 Switching a guide off fits the light put back to the design now; the guide's NA stands (review)
D: `clear_light_guide` regenerates a returning scan mirror's beams from its current settings (fill off), restores the user's `fields_fill_stop` only with a stop, and if the kept object points' NA is not below the SP medium's index now, leaves the guide's centre points (picked over clamping the NA: the same fallback as a guide with nothing kept). Fill-the-stop is treated as for the scan mirror: refused, never switched on automatically, `filled_stop` None under a guide.
W: pre-release review: each case saved a design that would not reopen, or filling the stop overrode the guide's NA. Logged, not asked (routine choice).
