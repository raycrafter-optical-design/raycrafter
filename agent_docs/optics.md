# optics: building the OL system, launching and tracing rays, fields

## Scope
`c.optic_builder` `c.optic_apertures` `c.ray_launch` `c.field_launch` `c.stop_aiming` `c.compiled_trace` `c.work_sharing` `c.sharing_worker` `c.aim_memory` `c.aiming` `c.aim_maps` `c.light_guide` `c.beam_profile`
`c.fields` `c.field_names` `c.all_fields` `c.field_colours` `c.prescription` `c.materials` `c.glass_catalogues` `c.model_glass`
`c.perturbation` `c.plate_tilt` `c.black_box` `c.black_box_inverse` `c.interaction_paraxial` `c.black_box_notes`
`c.aberrated_lens` `c.aberrated_lens_fit` `c.objective` `c.objective_field_limit` `c.objective_design` `c.sct_design` `c.hubble_design` `c.diesel2p_design`
`c.objective_optiland` `c.mirror_optiland` `c.off_axis_parabola` `c.scanners` `c.scanner_optiland` `c.cylinders`
`c.cylinder_focus` `c.cylinder_optiland` `c.section_view`.
Tests (#365, #403): unit `test_cylinders` (a plano-convex cylinder's power section against the
sphere's, BFL 46.70 mm; no bend in the other; crossed pair = each section's sphere with the other as
a plate, 43.407 mm; 90 deg swaps x and y; turns other than 0/90 refused; each section's EFL and BFL
against a real paraxial ray in it (one, crossed, apart, thick, mixed), its f-number against its own
beam width; rectangle clipping; refusals; fast trace against a sphere), `test_cylinder_files`
(project file, user part, ZMX lines and refusals, ZMX round trips at 0/90 deg, crossed, acylinder,
drawing, 3D, tools).
Tests (#375): unit `test_scanning_mirror` (against a 3D vector reflection of the turned face, unfolded: points, directions, optical paths to 1e-10; at rest bit for bit the fold mirror; clip at the turned face; ideal 4f: no walk, slope x f1/f2; pivot walk = t (1 - cos phi) / cos(45 + phi); zero wavefront behind an ideal lens; scanned beam = beam tilted about the mirror; joined = alone), `test_scanners` (patterns and counts, wavelengths, shared edits, refusals, caps, undo, files, user parts, fast trace, aiming through a scanner).
Tests (#376): unit `test_off_axis_parabola` (perfect focus at RFL on axis; real rays against an independent 3D reflection; paraxial f = RFL; a Z of two OAPs; rules, file, Bench, tools, scene).
Tests (#373): unit `test_curved_mirror` (unfolded against OL's folded mirror, bit for bit, in air and in water (#382); paraboloid on axis and its coma; a sphere's exact spherical aberration; f, f-number; the wavefront's reference sphere; bench aiming at 2 and 5 deg against the folded trace (#385); clearance of the sag (#384); Seidel (#381); rules).
Tests (#355): unit `test_objective` (sine mapping, 2fNA in water, zero on-axis OPD, no linear coma against an ideal-lens control, telecentricity, limits), `test_objective_field_limit` (front aperture, fall-off, calibration against the Olympus table), `test_objective_optiland` (the surface and the prototype's known values, ~1e-9 mm), `test_objective_bench` (a bench with one: wavefront, Strehl, PSF, MTF, file, tools, refusals).
Tests: unit `test_black_box` (a surrogate in OL against the lens it was fitted to; the paraxial
workaround against an ideal lens, forwards and backwards), `test_black_box_part` (a packaged
box on the bench: build, wavelength checks, warnings, refusals, project file), `test_black_box_stop` (the Cousa's 10 mm input stop, #294), `test_black_box_reversed` (a box turned round: the inverse, the round trip, collection from point sources, #299), `test_black_box_reversed_speed` (its work counted: polynomial evaluations, no Jacobian, Rob's collimate without warnings, #302), `test_black_box_bands` (a surrogate in separate wavelength bands, the packaged Cousa's visible and infrared, #299), `test_glass_names` (which glass a name means; Zemax's indices), `test_model_glass` (Zemax's model glass formula against its indices), `test_physics` (ACT508-200-A BFL etc.; must always pass) `test_fast_trace`
`test_stop` `test_rim_inset` `test_rim_tolerance` `test_fields` `test_vignetting_factors` `test_field_colours` `test_finite_object` `test_paraxial_lens`
`test_prescription` `test_aspheres` `test_beam_profile` `test_windows`
(materials, e-line model glass) `test_round_across_beam`
`test_overlapping_surfaces` `test_perturbation` (each build error against an exact result)
`test_aberrated_lens` (#323: each term read back by Seidel, alone and mixed; deviations add; traced
transverse aberration = -f grad W; all zero = the plain lens; LA1509-A's fans from its own terms; stop shift, algebra and its row behind a real lens against the traced W, beam and finite object; file; agent tools; report not ideal-only; H from the light's field: opposite terms in contact cancel, both orders, beams and a finite object, 10 mm apart, the arriving vergence follows what is in front, a finite object at the stop unmixed, LA1509-A corrected by its negated Seidel W).

## Map
- `c.objective_design` (#420): designs a refractor's objective (`c.refractor`) from type, D and N:
  `OBJECTIVE_TYPES` (`ObjectiveType`: glasses front to back, start shapes, default N): achromat
  N-BK7/N-F2 (secondary ~f/1970), ED doublet S-FPL53/N-KZFS2, triplet S-FPL53/N-KZFS2/S-FPL53
  (~f/82000); air-spaced. `design_objective` (lru-cached) solves every curvature and the image
  distance by least squares (`_Merit`: own exact meridional trace at C, d, F; EFL at d = N D and
  paraxial C = F as constraints, weighted lightly then heavily (`solve`); on-axis rings; coma of a
  0.5 deg fan). Thickness follows the curvatures each step (shares of D with mm floors). Image at
  the d line's best focus (least RMS spot), not the polychromatic one: an achromat's C/F focus is
  half its secondary spectrum away. First element D/2 (the stop); those behind sized to pass the beam
  to 1 deg (`semi_apertures_mm`: a triplet's last is wider). `ObjectiveDesign.lenses()` -> `PlacedLens`
  "Objective n, glass". Starts: `objective_starts.json` (`STARTS_FILE`, per type every 0.5 of N
  at 6 in; `stored_start` interpolates; remake with `scripts/make_objective_starts.py` after a
  change of type, glass or merit). Times: doublet ~10 ms, triplet 0.1-0.8 s (Rebuild/dialog only,
  never the fast path). Tests in `test_refractor` (bench.md).
- `c.sct_design` (#421): designs an SCT (`c.sct`). `two_mirror_layout` (paraxial: d, p, convex
  R2); `design_sct` (lru-cached) -> `SctDesign` (`elements()`, `back_focus_mm` negative = inside
  the tube, `obstruction_share`, `tube_length_mm`). Both mirrors spheres; corrector N-BK7, D/50
  (floor 4 mm), front sphere + back even asphere r^4, r^6, r^8 (no r^2: OL paraxial). `_solve`: least
  squares on `_Trace` (own folded meridional real-ray trace, Newton intersections) of on-axis rings
  (annulus outside the secondary) at d, C and F (half weight); free: corrector, plus convex R2 and d
  (EFL = N D, image b behind primary), or the image (flat, same primary), or the primary's radius
  (flat, slower primary, f1 = 2d + b). Flat plate: formulae exact, no solve. Image at the d line's
  best focus. Mirrors and the primary's hole (#456: where the light back from the secondary
  crosses the primary's vertex plane) sized by meridional fans to the field's edge
  (`footprint_mm`). ~0.1-0.2 s.
- `c.diesel2p_design`: the Diesel2p mesoscope's lenses (`c.diesel2p`) from the paper's tables (`PrintedSurface` rows,
  never changed; source, licence and checks in its docstring), the gaps between the groups, a function per group
  that gives its lenses from z = 0, and paraxial matrices at 910 nm. Tests `test_diesel2p_design`.
- `c.hubble_design` (#422): the Hubble (`c.hubble`). Constants are Allen et al. 1990, Tables E-1/E-2
  (`PRIMARY_RADIUS_MM`, `AS_BUILT_PRIMARY_CONIC`, `DESIGN_PRIMARY_CONIC`, ...) and Lallo 2012,
  Table 1 (secondary 281 mm, 33 %); the source is in its docstring. `design_hubble(mirror)`
  (lru-cached) -> `HubbleDesign` (`elements()`, `back_focus_mm`, `rms_wavefront_nm`). `_ray` traces
  rays parallel to the axis through the two exact conics (meridional, closed-form intersections);
  the wavefront is -(1/f) integral of the transverse aberration, and the image is where its area
  weighted RMS is least (`_best_refocus_mm`), over the annulus the baffle leaves. The Zemax
  comparison designs are in the evaluation repo (`hubble_*`).
- `c.objective` (#355): the datasheet objective, an aplanatic virtual objective with no lenses
  (provenance `datasheet-only`). `AplanaticObjective` (frozen: f, NA, object index n, working
  distance, back aperture diameter (default 2 f NA) and distance behind the principal plane
  (default f), `field_limit`); `leave`, `trace(positions, directions)` (the exit rays,
  `TracedRays`), `opd_mm`, `trace_rays`, `acceptance_share`. Abbe sine condition: exit position
  P = Y + n f (L, M); output collimated, tan(alpha) = |Y| / (n' f). Frame: object focal plane
  z = 0, principal plane z = n f, so a validation script calls `AplanaticObjective.trace` on
  its own rays and `opd_mm` for the wavefront. Not a stop (its stop is its back aperture).
  Turned round (`PlacedLens.flipped`, `is_objective_to_sample`, #648): parallel light to a sample n f behind it, n
  the gap's; `accepts_to_sample` has the limits, the back aperture then in front (`stop.back_aperture_behind_mm` < 0),
  the field limit asked of the ray travelled backwards. Collimated light in only (converging: paraxially right).
  In a medium it is not made for (`optic_builder.objective_medium_is_wrong`) the light goes in the datasheet's index up to
  the flat front face (`AplanaticObjective.front_behind_plane_mm`) and is refracted there: the focus stays outside the
  housing, WD n' / n from it, with the spherical aberration. Its rays are then recorded at the front; `turned_at` keeps
  where they turned, which `c.analysis._with_turn_in_objective` adds to the drawn rays. `c.objective_field_limit`:
  `FrontAperture`, `FieldFalloff` (PCHIP of share against height), `calibrate_front_aperture`,
  `AutomaticFieldLimit` (the default of a new objective from the GUI, tools and API; the core
  dataclass's own default is None). Read `AplanaticObjective.applied_field_limit`, not
  `field_limit`, wherever the limit's numbers are needed.
  `c.objective_optiland`: `AplanaticInteractionModel` (OL `BaseInteractionModel` on a sphere of
  radius -n f; adds the Debye plane-path correction n (rho - P.u) to OL's path so the OPD is
  the plane's: 0 on axis, tilt and piston only per field), `give_objective`; turned round `ObjectiveToSample`
  (`SineThinLens` with the limits, a flat paraxial surface at the principal plane), `give_objective_to_sample`. `c.optic_builder`
  puts it on a paraxial-typed surface carrying f, so OL's paraxial tools see an ideal lens, with
  the datasheet's n in front of it (`paraxial_matrix`, `c.interaction_paraxial`, #363);
  `c.ideal_lens_path` leaves it out (its path is already right). The `PlacedLens` is paraxial
  (`objective` payload, `is_objective`); `c.placement.make_objective` (`to_sample`), `set_objective`,
  `light_goes_to_sample_at` (how a new one faces: beams, and a lens or mirror in front). Tests: `test_objective_to_sample`.
- `c.mirror_optiland` (#373): a curved mirror traced unfolded. `UnfoldedMirrorModel` (OL
  `BaseInteractionModel` on a conic of OL radius -`radius_mm`, in air): reflects at the real face,
  then mirrors the ray through the vertex plane (z, N -> -z, -N); `give_curved_mirror` also makes the
  surface type "paraxial" with `f` = R/2, so OL's first-order tools see a thin element (they never call
  the model). Rays are recorded on the face's mirror image (`c.fold_mirrors.face_sag_mm`). In a medium
  (#382) the model's `f` is f / n (OL's paraxial surface takes f as a power in air), n at the build's
  wavelength (`optic_builder._mirror_medium_index`, which also refuses different media either side;
  `c.media` joins the gaps either side of a curved mirror). Real rays do not depend on n.
  Off-axis parabola (#376, `PlacedMirror.is_off_axis`): `give_off_axis_parabola` puts
  `OffAxisParabolaGeometry` (the parent paraboloid in `c.off_axis_parabola`'s `ParentFrame`; its
  own root: the first crossing ahead inside the rim, else the nearer behind inside it (a source plane
  on the mirror), else the first ahead; `face_z_mm` (sag) takes the one nearer P), `OffAxisOutline`
  (round about P, across the parent axis) and `UnfoldedOffAxisModel` (reflect, then mirror through
  the tangent plane at P) on a plain surface at P; paraxial f = RFL (checked against real rays:
  both sections, finite conjugates, chief ray).
- `c.off_axis_parabola` (#376): the OAP's geometry, no OL: RFL = 2 f_p / (1 + cos theta),
  `parent_frame` (local axes: origin P, z the incoming light; focusing: light along the parent axis;
  `collimates`: light from the focus), `line_crossing`, `surface_normal`, `unfolded`, `rim_local`
  (a cylinder along the parent axis, the cut-out), `face_grid_local` (3D mesh), `stop_radius_mm`
  (the disc the flds fill as the stop, #406: the mirror's radius focusing; collimating, the disc about
  the axis holding the rim seen from the focus, which is a plane curve, so an off-centre ellipse).
- `c.scanner_optiland` (#375): a scanning mirror traced unfolded. `ScanningMirrorModel` (OL
  `BaseInteractionModel` on the fold mirror's tilted `_MirrorFace`, which loses its aperture to the
  model): per ray, on to the turned face (+ n s to the path), clip by the outline there, reflect, mirror
  through the face at rest. Exact rigid motion: no path correction, tau (pivot behind the face) comes
  out by itself. Angle per ray from `rays.scan_angles_deg` (`SCAN_ANGLES_ATTRIBUTE`: element_id ->
  array), set by `field_launch.give_scan_angles` (in `launch_as_described` and `Aim._rays`) and kept by
  `join_rays`; rays without it (probes) see the mirror at rest. Paraxial: identity (at rest).
- `c.scanner_face` (#507): the 1st scanner's face as the beam sees it, pure geometry: `corners_seen_mm` (a rectangle's or polygon's
  corners at the turned face, pivot shift included), `SeenOutline` (`contains`, `reach_mm`, `holds_disc`), `launch_ellipse`,
  `power_on_face` / `power_on_outline`. `SeenEllipse`: the same for an elliptical face wider than the beam one way and narrower the
  other, launched over the whole beam and clipped (#532); any other ellipse is launched over itself (`FaceSeen.outline` None). A face with corners is launched over an ellipse that HOLDS its lit part and the trace
  clips it; `scanners.on_first_face` says which rays miss it and `ray_weights` gives those 0, so every share and average is of the
  light off the face, as for a round one. Rules: count light by `ray_weights`, never by rays blocked (`PupilWave.light_is_cut`, not
  `some_rays_cut`; `spots.drawn_rays_launched`); rays that stand for the beam's width (fans drawn, marginal, rims) launch with
  `drawn_in=` (`pupil_drawn_in_to_face`). Spots only the face cuts keep the clipped pattern (`spots.cut_only_by_first_face`).
  The ray and OPD fans run to the face's edge, shown as 1: `scanners.fan_across_light` (#532). The summary's
  `rays_transmitted` goes with `rays_launched` (rays beside the face are not lost light).
- `c.scanners` (#375): the rules. A laser wider than the 1st scanner's face is cut by it as the beam sees it: `face_window`
  (across = face half width, along = half length x cos(incidence + a/2), positive angle narrower; Gaussian: width is the
  1/e^2 diameter, rays out to `GAUSSIAN_CUTOFF_RADII` = 1.5 radii or the face), `windowed_pupil` (used by
  `field_launch.launch_beam` and `beam_profile.ray_weights`, weights exp(-2 r^2) in 1/e^2 radii); `face_seen` (`FaceSeen`: the
  face's half sizes as the beam sees it at its angle, rectangle or ellipse; `face_window` divides them by the beam's radius),
  `face_power_share` (#492: the power on that face, `power_on_face`, a polar mean; the back-aperture power plot's "off the
  mirror", `field_sweep._scanner_power_shares`, and the bar's "power 86 %"; with 2+ scanners "off the scanners" also times
  the traced share left past the last, `_share_past_scanners`, #493: later faces clip in the trace, so
  `BackApertureResult.launched_share` (the 1st face's) is what `share_inside` is scaled by), `beam_fill`/`BeamFill` (at rest),
  `beam_width_for_fill` (the scanner page's fill); none with vergence, offset or a lens before the scanner, or while the
  fields fill the stop. `launch_window` (#494): the face's window where known, else the typed beam to 1.5 1/e^2 radii (edge
  for uniform), the faces clipping it in the trace; None with a filled stop (the stop sets the beam). `windowed_pupil`,
  `ray_weights` and `zmx_export.shaped_by_scanner` read it; `launched_power_share` is the power the rays carry. `PlacedMirror.scan` (`MirrorScan`: optical max angle, count,
  pivot depth); a laser off the mirror's middle is the fld's offset (#136; the user cannot set it with scanners, #487); fields carry
  `scan_angles_deg` (tuple, one optical angle per scanner in path order,
  `scanning_mirrors`). `scan_points` (one scanner: its angles; 2+: `OS.scan_pattern`, lines and corners,
  lines and outline (default), grid), `make_scan_fields` (position x point x wavelength; position =
  field less wavelength, colour, angles), `sync_fields` (called by `placement` insert/append/delete,
  `set_scan`, `set_scan_pattern`, `OM.record_undo_step`), `set_scan`, `make_scan`, guards
  (`check_may_scan`, `check_design_may_scan`, `check_may_add_or_remove`, `fields_sharing`,
  `check_field_count`: `MAX_ANGLE_COUNT` 11, `MAX_FIELD_COUNT` 100).
  Beams only (#487): `check_design_may_scan` also refuses object points / a phantom; `fields.set_finite_object(True)`, `set_light_guide` and `set_tissue_phantom` refuse with scanners (`check_light_may_change`, `BEAMS_ONLY_REASON`); `check_may_set` / `sets_value` refuse a nonzero beam angle or offset (`SCAN_SET_ATTRIBUTES`; 0 allowed) in `fields.set_field_value`, ZMX both ways in `c.zmx_scanner` (files.md),
  `ray_angles_by_mirror`; the fast axis `fast_number`, bench.md. What a scan position is called: `c.field_names`. `MirrorScan` also has `part` (catalogue scanner, `c.scanner_parts`, bench.md; `check_part_limit` caps its angle, `set_scan` refuses stopping it or changing its part). OM `set_mirror_scan`, `set_scan_pattern`.
- `c.field_names` (#645): the one place that names flds. `field_name` "Field 1" (the number alone: agents, core sentences, legends);
  `field_title` "Field 1: x=-10.00°, y=0.00°" (the window's lists and titles; + the wavelength if several), `titled` joins it to what a plot says;
  `scan_line` "x swept, y at -10.00°" (which line a sweep follows: `scan_line` of every sweep's result, set by its compute; `with_scan_line` puts it after an axis label).
  `axis_names`: x and y are the directions the beam moves in, unfolded; the mirrors' names where two move it the same way or one is over `NEAR_AXIS_DEG` (30) from both.
  `axis_signs`: on x and y, + is the beam moving to +x / +y, whatever the sign of the angle as set (`scan_angles_deg`; a galvo pair's second mirror goes to -y); under a mirror's name as set. Map axes too. Sweeps trace
  the angle as set; `swept_backwards` makes their line say "x swept towards -x".
  `named_angles`: each scanner's name with a fld's angle there, sign included, for all of these; drops the angles of scanners behind the evaluation plane (`cut_off` leaves them in the flds).
  The report's words (`r.scan_fields`: "X scan swung, Y scan at −10°") are made from the same functions.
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
  takes it; kept if 0); False with a light guide on (`stop.light_set_elsewhere`). Not locked.
  `OM.fit_beams_to_lens`. Used only by "Fill this lens" and `fill=True` of `Bench` and the agent tools
  (ticking, placing and editing never fit, gui.md 261208).
- `c.prescription`: `LensSurface` (sphere, conic or even asphere; sag formula in the module
  docstring), model glass names (`model_glass_name`, `model_glass_numbers`, `model_glass_offset`; from a file's
  `GLAS ___BLANK` lines: `model_glass_of_line`, `model_glasses_in_zmx_text`, which `prescription_from_zmx_text`
  uses, as OL's nameless material is not Zemax's, #144), `lens_surface_from_geometry`, `unsupported_asphere_reason`; surfaces of one
  catalogue lens; `surface_sag`, `surface_sag_and_slope` (NaN off the surface), `face_sag`,
  `glass_elements` (also used by the drawings, the 3D scene and STEP export), `surfaces_in_air`, `flipped_prescription`, `lens_thickness`, `prescription_from_zmx_text`,
  `without_trailing_dummies` (a flat surface in air behind the last glass is no part of a lens,
  unless it has its own clear aperture; also applied on loading, `c.project_file`, #147).
  No OL objects.
- `c.glass_catalogues`: `find_glass`, `file_catalogues`, `material_of`, `unknown_glass_message`, `read_catalogue`; `has_formula` and
  `formula_range_um` of a material; `silence_missing_absorption` and `rows_in_order` (OL workarounds, `optiland_fix.md`); no Qt.
  A table with a row twice or out of place is put in order; one with two values at a wavelength is not (VC78_MOLD, #535):
  choose in the data, with a reason, as `SECOND_TRANSMITTANCE_KEPT` of `scripts/make_zemax_glass_data.py` does for L-LAH85.
- `c.model_glass`: Zemax's model glass (nd, Vd, dPgF -> index at any wavelength:
  `model_glass_index`, the OL material `ZemaxModelGlass`; `d_line_numbers_of_e_line_glass`; the
  other way, `fit_model_glass`: the three numbers nearest a material's index, #241). The
  module docstring has the formula and where it came from. Do not use OL's `AbbeMaterial`.
- `c.materials`: materials offered by name (`WINDOW_MATERIALS`), the OL data set where OL's
  pick by name is poor (`optiland_source`: diamond = Peter 1923), labels (`material_label`), `named_material` and `resolve_material` (name, label or custom index + Abbe number, for scripts and agents).
- `c.plate_tilt` (#425): a flat plate tilted on the bench (`PlacedLens.tilt_x_deg`, `tilt_y_deg`;
  `is_flat_plate`, `tilt_problem`, `set_plate_tilt`, at most `MAX_PLATE_TILT_DEG`). Turned about its
  centre when built (`turn_tilted_plates`, before `misalign`; `place_turned` is shared with it), the
  parts behind left on the axis. Optiland's z anchor of a turned first element:
  `first_vertex_local_z`, used by `field_launch.local_z` and every other bench-to-OL z conversion.
  About x or y, never both (`TILT_AXES`, `tilt_angles_deg`). Round or rectangular (#438): turned about
  the axis (`rotation_deg`), then tilted (`own_turn`; 3D and STEP turn a rectangle's own-axes solid once);
  `half_extent_mm` is its reach across a tilt. Turning a tilted rectangle
  (`cylinders.set_lens_rotation`) is refused like a tilt where its rim would reach a neighbour
  (`gaps.turning_reaches_a_neighbour`). Turned round (`c.assemblies` `_mirror`,
  `flip_lens`) a lean about x reverses; `c.windows.set_window` keeps the tilt. `rim_reach_mm`: how far a tilted rim
  reaches past its vertex plane; `c.gaps.closest_sag_difference_mm` subtracts it (as far out as the neighbour goes across the tilt), so neighbours and
  drags keep clear of the rim, and `set_plate_tilt` refuses a tilt whose rim would reach one.
  `plate_section` -> `PlateSection`: the side view's cut through the centre (tilted about y: near
  rims solid, far rims faint, `LensOutline.faint_lines`). `tilted_plates`. Paraxial values take
  a plate as straight (OL's warning filtered here and in `pyproject.toml`) through `as_centred`,
  as OL refuses a tilted or misaligned first element with an object point; the status bar marks
  the BFL "(plates straight)".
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
  fields traced (`moved_light`: a beam's offset/angle/vergence, turned as one body with its source about the axis at the SP (`_turned_beam`, #257),
  not tilt added to its two angles; an object point's position, its tilt left out).
- `c.optic_builder`: OS -> OL `Optic` (`build_optic`), rebuilt on every update; a cylinder is OL's
  toroid (`radius_x` inf) with `rz` (0 or 90 deg), a rectangular lens a turned `RectangularOpening` (#365; `rectangles_seen_through`: traced as if none cut, to find whether one does); `glass` (cached,
  shared by every build); clear apertures on every lens surface (its own, else the lens's); a set iris (round or rectangular, #23) is a flat surface,
  an open one has none; an obstruction (#374) is a flat surface whose aperture is
  `ObstructionAperture` (clips what `c.obstructions.blocked` says; none if it blocks nothing);
  the OL stop is the first lens surface (`unfilled_stop_element`), or the element the flds fill
  (`filled_stop`; its aperture is the part the flds fill, `filled_radius_mm`, `_set_pupil`, #573); `is_afocal` (a focal length of 1000 km or more is
  infinite, #57; use it, not `isfinite`); `build_optic_for_beam` /
  `build_optic_for_object` (OL's own object + entrance pupil, for ZMX export,
  `c.zmx_export`, and `c.seidel`).
- `c.optic_apertures`: the OL apertures `c.optic_builder` gives the surfaces: inclusive rims
  (`RIM_TOLERANCE_MM`), `lens_aperture`, `iris_opening`, `face_outline` (fold mirror),
  `ObstructionAperture`, `take_off_own_outlines` (before OL's ZMX writer, #543); `obstructions_seen_through(optic)` lets reference rays pass obstructions.
  `PupilStop`: the Cousa's 10 mm stop, 1 mm inside its first glass (`give_pupil_stop`): rays on its first face are tested
  where they would cross it going straight on (turned round: after the last face). Whoever asks an
  aperture's `contains` about recorded rays gets the points from `tested_points`. The ZMX has it on the face itself.
- `c.ray_launch`: the entry points (`launch_fields`, `launch_rays`, `unaimable_fields`); rays are
  joined and traced in one call (`join_rays`, `trace_rays`, via `optic.surfaces.trace`).
- `c.field_launch`: a fld's rays as it describes them, made in numpy (`launch_beam`,
  `launch_from_point`, `pupil_points`), `transmitted`, `local_z`; `beam_at_first_lens` carries a
  beam from SP to the first lens (ZMX export, Seidel #539).
- `c.stop_aiming`: `Aim`, the fields aimed at a filled stop (below). `c.aim_memory`: what it
  starts from (`AimMemory`, `ChiefMemory`).
  Reference rays (chief rays, field curvature's and distortion's rays, the f-number's probes,
  telecentricity, overlays, glass path, collimation, aiming's "gets through") are traced with
  `trace_reference_rays`, which sees through obstructions, as Zemax traces them through an
  obscuration (#374); `reference_copy` keeps the chief rays traced together with the light.
  `launch_fields`: when the flds fill the stop it aims them together
  (`Aim`; `unaimable_fields`). An OAP stop is aimed on the plane across the path at P, before the
  face (`Aim.stop_is_plane`, #406), the disc `c.off_axis_parabola.stop_radius_mm`; its outline trims the rest. A design cut off at the EP (`c.state.EvaluatedState`, bench.md)
  is aimed by its whole design when the stop is behind the EP (`_aiming`, `c.stop.aiming_design`),
  the rays then traced through the cut one. `AimMemory` (OM's `aim_memory`, used by `trace_fast`) starts
  each redraw from the last solution: only `trace_fast(from_memory=True)`, the window's redraws. Every other caller
  aims afresh (a new `AimMemory`; `analysis.trace_fast` with none makes one, so a script and the window opened afresh
  agree), and so does the window once edits have settled (`g.exact_spots`, gui.md): never show a number aimed from a memory as final. `ChiefMemory` (`launch_rays(..., chiefs)`) keeps a field's
  chief rays across launches at other pupil points on the same optic: `c.pupil_fit`'s probes (#293).
  `AimMemory` also keeps, by fld (`light_key`), its `c.aim_maps` map and its chief ray with the
  optic it was solved on; a launch on that very optic takes the chief ray as found, and any aiming
  of the fld starts from its map (`_start_from_maps`), then solves to the same tolerance; a ray left
  off target is aimed again from the linear start (a map of a system since changed). At most
  `MAX_KEPT_MAPS`; chief rays of other optics dropped. `Aim.launch_again` starts only the rays aimed
  last time from the last solution; one that was not is aimed as a fresh launch would (evaluation#318
  Job 32), at most 12 steps while dragged. Near the edge of what can reach the stop, which rays are found can still depend on the start.
- `c.work_sharing` (#644): `in_order(function, context, items)` inside `between_cores()` shares items between worker
  processes (`c.sharing_worker`), results in the items' order and the same as without. Used by every `find_...` search,
  `own_design_adapter.judge` and `run_tolerance_analysis` (they are decorated); by `simulated_builds`, `expander_as_built`,
  `all_triples`, the lists and swaps of `relay_lists`, `advise_designs` (with an `AdviceFor`), the errors, limits and builds of
  `tolerance_analyses`, `adjustments`, `tolerance_adjustments`. To share more: a function at the top of a module, `(context, item) -> result`, both picklable, that changes
  nothing outside (what a build notes comes back with its result: `ScannerSetter.notes`), 50 ms an item or more. Never split a
  batch of rays by the number of workers: the last digits change with the size of a batch. Workers: fast cores - 1, by free
  memory (`MEMORY_EACH`; a container's limits count), `RAYCRAFTER_CORES` overrides; tests have 1. They run only the code the
  parent runs (`made_with_now`), at a low priority; `stop` ends a wait. Tests `test_work_sharing`.
- `c.compiled_trace`: rays traced in numba. **Trace a design with `trace_through`, never `optic.surfaces.trace`** (0.15 ms+ of Python a
  surface): same rays and records on every surface, OPD too, seen-through rims included. `trace_in_turn`: a surface at a step, no records
  (`c.ray_losses`). Many rays are shared out between threads (`_parts`). Where only their ends are wanted: `CompiledTrace` (to the
  stop, `Aim.to_stop`) and `trace_to_image` (`c.pupil_fit`'s probes and fitted pattern, the plain
  grid of `c.spots`): no OPD, no records on the surfaces (it empties them). Runs of plain surfaces
  (`_is_plain`: `Plane` / `_ConicNearestVertexPlane` square to the axis, round rim or none, refracting,
  uniform media) in one loop; an even asphere through OL's compiled trace (`_asphere_alone`), only once `load_asphere_trace` found it on the disk; any other surface by its own `trace`, in turn. It repeats OL's arithmetic
  and `_ConicNearestVertexPlane.distance` to the last bit (`test_compiled_trace`): **change either and
  change `_distance_to_conic`**. A new kind of face or rim is traced the slow way until added there.
  At start-up `g.app` runs `compile_plain_trace` (2 s after an install) and `load_asphere_trace`; if that finds nothing,
  a process of its own compiles it (30-90 s) for the next start. Scripts, workers and the MCP server never load it: their aspheres take
  their own `trace`, same bits.
  A chief-ray first guess that a surface blocks (pupil aberration of a wide-angle retrofocus lens)
  is replaced by a scan for one that reaches the stop (`Aim._reaching_start`); else the field was
  "unaimable" and launched as typed, i.e. vignetted. A search that ends short of the stop's centre
  is run again from that scan's start (`Aim._aim_chiefs_again`, 261204); so is one started from the
  scan that reaches the stop but that a surface behind it blocks (`Aim._gets_through`; that second
  scan prefers rays that reach the image, #242, 261206).
  `BeamField.vignetting` (#222, Zemax's VDX VDY VCX VCY VAN): `vignetted_pupil` maps a beam's pupil
  points to the window (compress, turn by VAN, shift), the first thing `launch_beam` does and what
  `Aim._targets` aims at, so every analysis follows (fans: `RayFanResult.pupil` is then the window).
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
  The MTF and wavefront use RaCr's own rays (analyses.md); what uses OL's own object/pupil
  (`build_optic_for_beam` / `build_optic_for_object`: ZMX export, Seidel) takes the angle to the
  axis in y: right for round lenses, approximate otherwise.
  `BeamField.round_across_beam` (#208): `launch_beam` makes the SP section an ellipse stretched by
  1/cos(angle to the axis) along the tilt's projection (`_section_offsets`; vergence works from
  the stretched position); the only place the geometry lives. No effect while the flds fill the
  stop (`Aim`, which takes the x tilt and `offset_x_mm` into its guess) .
  Pupil coordinates mean the entrance pupil also while the stop is filled (#212): `_pupil_signs`
  reads from the aiming's Jacobian (stop position per unknown) whether the stop is an inverted
  image of the entrance pupil, per axis, and `Aim._targets` then aims at -(px, py) of the stop.
  Fans, spots by pupil point, wavefront maps and the like then run as in Zemax, whose (px, py)
  is at the entrance pupil. Assumed for real aiming too (no Zemax run has an inverted stop with
  RAIM on). A beam's unknowns are its place at SP, whose Jacobian is the pupil-to-stop
  magnification. An object point's are its slopes, whose Jacobian also carries the sign of the
  distance to the entrance pupil, so `_point_pupil_signs` takes the sign from the stop position
  per source height instead (#325: entrance pupil behind the object point, as in the patent
  water objectives). It falls back to the slopes' sign when the pupil is at infinity (telecentric).
  `launch_from_point` (#220) launches a finite object's rays as Zemax with aiming off: pupil point
  (px, py) is the ray from the object point to (px R, py R) on the plane of the first lens's
  front vertex, centred on the axis, R = d tan(asin(NA/n)), d the object-to-lens distance. So
  tan(angle), not sin(angle), is even in px; the on-axis marginal ray still has sin = NA/n; an
  off-axis point's cone is the pupil disc seen obliquely (not round); chief ray as before.
  That plane is the entrance pupil whenever the fields are not aimed at a stop (a stop in front
  of the lens or the lens itself; RaCr's unaimed rays have always been centred on the first lens).
  When the fields fill a stop (`Aim`) the ray goes to (px, py) of the stop, i.e. real aiming,
  and NA is not used, as in Zemax with real aiming. A point on or behind the lens plane (virtual
  object, d <= 0) keeps the old round cone about its chief ray, even in sin(theta).
- `c.cylinders` (#365): cylindrical lenses. `LensSurface.is_cylinder` (the curve in the surface's own
  y-z section, flat in x-z); `PlacedLens.rotation_deg` (turned about the axis, +x towards +y, OL's
  `rz` in radians), 0 or 90 deg only (#403, Rob: `checked_rotation_deg`, any multiple of 90 kept as
  0/90, else `ValueError`; used by `set_lens_rotation` and the project file) and
  `PlacedLens.rectangle_mm` (width, height in its own x, y; `semi_aperture` = half the height).
  `is_shaped` (cylindrical or rectangular: may be turned), `has_shaped_openings` (one on the bench, or a
  rectangular aperture: the design is not the same all round the axis), `is_quarter_turned`, `power_axis` ("y"
  at 0, "x" at 90, for a cylinder made with its power in its own y), `power_angle_deg` (90 or 0).
  `side_section` (the y-z section as a lens of revolution: a cylinder's curve or a flat; what the
  SV, the report and the gap media draw). `set_lens_rotation` (OM wrapper; refused for a round
  lens of revolution). Refusals (#401): `NOT_FOR_CYLINDERS` (image simulation, Seidel, teaching,
  star test, eyepiece view) -> `CYLINDER_REASON` (`cylinder_reason`, asked by each compute
  function after `light_guide_reason`; `availability.unavailable_reasons`). Field curvature and
  distortion are given per section (analyses.md); tolerancing too, with a turn error and
  tolerance (#402, tolerancing.md). The wavefront analyses and autofocus on the wavefront
  work (#400: `c.cylinder_wavefront`, analyses.md). With a cylinder, autofocus on the spot also
  takes a line focus (`focusing._narrows_to_a_line`).
- `c.section_view` (#449, #576): the side view from above. `x_section_view` (drawing only: every element
  turned +90 deg about z, `x_section_element`; image radii and detector sides swapped),
  `drawn_state(state, section)`, `drawn_element`, `drawn_paths` (for the folded view), `folded_refusal`
  (a fold out of the section). A new element kind that is not round needs a line in `x_section_element`.
  The rays are a fan along x from `c.analysis.trace_fast(fan_along="x")`, drawn by their x
  (`ray_polylines(paths, along)`); the fields are not turned. That trace also launches 3 rays along y, which
  the stop's values are read from. GUI side: `g.section_switch`. Tests: `test_section_view`,
  `test_section_view_in_space` (against a folded OL system), gui `test_section_with_mirrors`.
- `c.cylinder_focus` (#365, #404): both sections' first order, exact as every turn is 0/90. OL's
  paraxial trace is y-only and reads only `geometry.radius`, so `c.optic_builder` has
  `c.cylinder_optiland.give_cylinder_face` set each cylinder's to its y section (OL workaround):
  every single paraxial number is the y-z section's. A ray that misses the sphere OL's toroid
  iteration starts on (corners of a steep rectangle) OL starts again from the vertex plane (0.7.0).
  `c.cylinders.x_section_state` (every shaped lens turned a quarter turn more, `quarter_turned`,
  so the rectangles turn too), `section_summaries` -> `SectionSummaries` (`y`, `x`: EFL, BFL,
  magnification; `y_f_number`, `x_f_number`: `compute_f_number` of each, the beam width along
  each section; `differ`). Slow path only (four builds): status bar, report chips,
  `get_summary`'s `sections`. Focal points of each section: `c.key_planes` (#404). Principal
  planes and pupils are shown only by the teaching overlays, refused for cylinders (#401).
- `c.aiming`: `aim`, the vectorised Newton/Broyden solver for real ray aiming (no optics); `AimingEffort` (`EXACT`,
  `WHILE_DRAGGING`: 12 steps, no retry from the linear start, #447) rides on `ChiefMemory.effort` to `stop_aiming.Aim.launch`.
- `c.aim_maps`: `AimMap`, a polynomial in stop position fitted to a fld's solved unknowns
  (`fit_map`): its guesses and slopes start the next aiming of the fld at any pupil points
  (`stop_aiming.Aim._known_maps`), inside the box of the rays it was fitted to only.
- `c.light_guide`: the end of a light guide (fibre) on SP (#330; `OS.light_guide`, `LightGuide`):
  `set_light_guide` / `clear_light_guide`; it makes the flds (object points
  at its centre and rim, `POINT_HEIGHTS`, x every wavelength; guards `check_may_set`,
  `check_may_add_or_remove`, `fields_sharing`; file check `fields_match_guide`; list names
  `point_place` names them in legends; the user's light is kept aside, `LightGuide.light_before`
  (`LightBeforeGuide`, with its `fields_fill_stop`), and `clear_light_guide` puts it back, fitted to the design
  now: fill-the-stop only with a stop, object points whose NA the
  SP medium no longer allows replaced by the guide's centre points). Its points are
  Gaussian under `OS.beam_profile` (`beam_profile.is_gaussian`); `emission_weights` for the light
  delivered (`c.collection`). Simplifications in its docstring. `light_guide_reason(state, kind)`:
  `LIGHT_GUIDE_REASON` for each analysis of one fld (`NOT_FOR_LIGHT_GUIDE`, #331), asked first by
  its compute function (analyses.md).
- `c.beam_profile`: uniform or Gaussian beams (#133; `OS.beam_profile`): `ray_weights` (the
  brightness of each ray, from its pupil coordinates; a spot's rays also by their area:
  `c.spot_pupil`, analyses.md), `weighted_mean`, `share`,
  `set_beam_profile`, `set_fill_factor` (`OS.gaussian_fill_factor`,
  #141: 1/e^2 diameter over the edge's; `FILL_FACTOR_RANGE`), `set_profile_and_fill_factor`
  (both or neither: the MCP tool), `gaussian_diffraction_limit`,
  `fill_factor_applies` (False on a scanned beam: the GUI greys its box).
  `gaussian_radii` (pupil points in 1/e^2 radii); `light_fill_factor`, `airy_scale` / `equivalent_airy_ratio(F)`: the equivalent Airy radius with Gaussian light (#139,
  analyses.md "Beam profile"). Definition in its docstring. ZMX writes it as `GFAC 1/F^2 1` (`zmx_export`).
- `c.all_fields`: one value of every fld changed at once (context bar "All fields", Rob 261214): angle and height y scale from the outermost fld (`FieldSpread` remembers the spread through zero), offset shifts, width and NA set all. Atomic. `OM.set_all_fields`. `c.fields.set_fields_value`: one value for chosen flds (the light editor's table with several rows selected, #454), all or none; `OM.set_fields_value`. `c.fields.set_field_values`: several values of one fld, all or none (MCP `set_field`).
- `c.fields`: the two kinds of fld (`BeamField` = object at infinity, `ObjectPoint` = finite
  object on SP); switching a design between them; `WAVELENGTH_RANGE_NM` / `check_wavelength`
  (150 nm to 25 um, a bound on nonsense for scripts and agents; the window's box keeps 300-2000 nm,
  `g.field_controls.WAVELENGTH_BOX_RANGE_NM`); `field_height_mm`, `chief_ray_angle_deg`, `swung_to_angle`
  (one fld at another angle, for analyses); `has_one_beam_angle` (every fld a beam at one angle:
  what a collimated output does, `c.focusing`); `source_plane_is_placeless` (collimated, one angle, no
  scanner: the SP has no position, so the source gap's lock may tie it to a lens yet to come, #300),
  `has_angled_beams`, `diverging_point_distance_mm` (the point source's distance in front of SP);
  `set_rays_per_field` (rays drawn per fld, `OS.rays_per_field`; limits in `c.state`); `set_wavelengths` (#137: every position (flds equal but for wavelength and colour) at every wavelength, position-major; OM `set_field_wavelengths`, `edits_fields`).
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
  both sides or `ValueError`; every build ends with `use_interaction_paraxial`. A beam the box has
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
  mirrored: `element_drawing.lens_outline` puts the input stop 1 mm in front of the far end).
  `_reversed` solves, per wavelength, for the input-plane ray whose forward image is the reverse of
  the arriving one (`c.black_box_inverse.solve_input_ray`, #302: from an approximate inverse fitted
  per wavelength to the rays let through, its own correction, Newton with the exact Jacobian as a
  fallback; residual 1e-10 mm / 1e-12), emits it reversed with the forward optical path, and stops (`i` 0, carried straight on,
  never NaN) a ray with no solution, one the clipping blocks, or one beyond the input stop on the
  input plane. `input_rays` holds the solved forward rays (GDD). `paraxial_matrix` is `[[d, b],
  [c, a]]` between the planes. A stopped ray is vignetting, not a `black_box_warnings` 'lost' ray,
  unless `black_box_inverse.beyond_fit` marks it (`BlackBoxInteraction.outside_fit`): its approximate
  start is outside the domain but not beyond the input stop, for a target near the images the inverse was
  fitted to (`TARGET_REACH`), e.g. a point beyond the Cousa's 8.5 degrees; `black_box_warnings` counts it
  (forwards `outside_fit` = the NaN rays). Brute force (review 0.0.11): every ray let through forwards is
  let back through, but ~1e-5 on the clipping's very edge (the start falls on the blocked side and is
  given up), far below the clipping fit's own error.
  Round trip forward -> reversed: 2e-11 mm, 5e-12 in direction, equal optical path.
- Which way round a box is (#299): drawn as a body that narrows towards its output (focus, sample)
  end (`c.element_drawing._box_body_outline`; `BOX_TAPER_START`, `BOX_TAPER_WIDTH`), and said in words by
  `l.whitebox.facing_text` / `side_names` (objective: back aperture / sample; scan lens: scan mirror /
  focus; else input / output) through `c.element_drawing.black_box_facing` ("sample side faces the
  light") and `black_box_side_text` ("reversed: ..." when turned round, except a tube lens, else the facing). Used by the hover tag, status line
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
- `c.black_box_notes` (#266, #575): `black_box_notes(state)` -> `BoxNote(short, full)` per field and box whose
  light goes beyond a box's fit; `black_box_warnings` is their `full`. Names the limit and the numbers: "SL50-2P2
  field 17.0° beyond the fitted 16.5°; 100 % of its light ..." (field = ray angle on the input plane; aperture =
  radius, only for lost rays not already too steep; a box turned round has no numbers, its solved start is
  approximate). The share is of the **light**: 31x31 rays evenly over the pupil's area (`pupil_points("uniform")`),
  each weighted by the intensity arriving, not a count of a hexapolar pattern (127 rays missed the TL200-2P2's
  6-12 % loss). Below `LIGHT_SHARE_MIN` (0.5 %) no note. `Surrogate.vendor_field_deg`
  (`whitebox.BOX_VENDOR_FIELD_DEG`: SL50-2P2 11.5 deg, its fit goes to 16.5; from the fields of each vendor file): light beyond the vendor
  file but inside the fit is "extrapolated", a separate note (traced, unlike outside the fit); not recorded for
  the FTH100-1064 (its file turns mirrors) and the Cousa (fields to 3 deg, fit to 8.5). A wavelength beyond a box is refused where set, so never a note. Status line:
  `short` of the worst field per box and limit goes FIRST in the line (it cuts off the end), the `full`
  sentences go in the tooltip; the report and MCP `get_summary["warnings"]` take `full`. Worked out at each
  change, kept through drags; one trace per field, only with a box.
- `c.interaction_paraxial`: OL workaround (`optiland_fix.md`): OL's paraxial trace ignores
  interaction models (evaluation#119). `use_interaction_paraxial(optic)` gives a system with a
  surface whose model has a `paraxial_matrix(wavelength_um)` (a black box, a datasheet objective)
  `InteractionParaxial` (that 2x2 matrix; reversed `[[d, b], [c, a]]` / det; `magnification`
  corrected for det); others keep OL's. `trace_generic` is a copy of OL 0.7.1's plus one branch (no Abbe lens branch).
- `c.field_colours`: the colour each fld is drawn in (`field_colours(state)`; never read
  `field.colour` to draw): `OS.colour_rule` (`ColourRule` in `c.state`) by wavelength, angle,
  offset or the user's choice. `OS.colour_rule_automatic` (#284): `update_automatic_rule` follows the
  flds (angle/position if one wavelength and several angles, else wavelength; both several: wavelength,
  off for good; `start_automatic_rule` for imports/examples keeps their rule then); with scanners the angle
  rule adds the angle of the scanner that scans nearest y, the side view's axis (`scanners.drawn_number`; the fast one if equal;
  a pair's fast mirror scans in x), so colours follow the scan, not the typed angle;
  `set_colour_rule(state, "auto")` (`AUTOMATIC`) turns it back on. Palette and hue
  picking: `raycrafter.palette` (gui.md).

## Rules and pitfalls
- Optiland's z is anchored on its first surface: convert bench z with `field_launch.local_z` or
  `plate_tilt.first_vertex_local_z`, never `optic.surfaces[1].geometry.cs.z` (a tilted or
  misaligned first element moves that vertex, #425).
- A beam angle must be under 90 deg either way (`c.fields.check_field_angle`, #209): launch
  slopes are tan(angle). `set_field_value` and the ZMX import refuse others; the GUI caps 45.
- A fld's diameter is read in one place, `launch_beam`. Anything that makes beams from a beam
  (`replace`, `beam_at_first_lens`) keeps `round_across_beam`; on axis
  it changes nothing (`transmitted_beam.probe_transmitted_beam`, f-number). `image_simulation.scene_lighting` turns
  it off: a scene fills a round pupil. Gaussian weights use pupil coordinates, so stay round
  across the beam.
- A surface is more than its radius: use `surface_sag(surface, h)`, `LensSurface.is_flat`
  (not `isinf(radius)`: a flat base may carry aspheric terms) and `reach_mm`, and compare
  shapes with conic and coefficients too. 1/radius is still the vertex curvature, as an h^2
  term is refused (on a flat base it is read as a parabola, c = 2 a_1, k = -1: exact).
- Every sphere or conic lens surface is a `_ConicNearestVertexPlane` (`c.optic_builder`, #226): a ray
  that left the surface in front of it just beyond it (rims that touch or overlap) meets it a short way
  back, not on the sphere's far side, as in Zemax; OL's own geometry loses it. Do not replace the
  geometry of these surfaces again without keeping `distance`.
- Optiland keeps a ray it failed to place on an even asphere: every `even_asphere` surface is
  given `c.optic_builder`'s checked geometry (`optiland_fix.md`). A conic without aspheric
  terms stays a standard surface (exact, faster).
- A fold mirror is a tilted `_MirrorFace` surface in air: `aperture.r_max` may not exist, and
  a surface's rays are not all near its vertex z. Rays that would meet its back get NaN.
- A curved mirror (#373) is a conic surface whose recorded rays are unfolded: they lie on the
  mirror image of OL's geometry (sag of the other sign). Code that reads a surface's geometry to
  place rays (e.g. `c.analysis._ray_paths` for blocked rays) must use `c.fold_mirrors.face_sag_mm`.
- A model glass (index and Abbe number, at the d or e line, and perhaps Zemax's dPgF: `MODEL nd=.. Vd=..`
  `[dPgF=..]` / `MODEL ne=.. Ve=..`) is a material name; `glass` makes a `c.model_glass.ZemaxModelGlass`
  for it (Zemax's formula, 1e-9 of Zemax's index; an e-line one is first turned into the d-line
  numbers that give the same n_e and V_e). It has none of a `Material`'s data attributes: ask
  `c.glass_path`. Zemax has no water or diamond of RayCrafter's data: export writes a model glass fitted to
  them (`c.zmx_media.model_glass_for`, #241, `files.md` 261205).
- Load glasses through `c.optic_builder.glass`, never `Material(name)`: Optiland takes the
  nearest name when there is no exact one (SF3 -> LASF35) and gives some glasses other data than
  Zemax (B270 by 8e-5). `c.glass_catalogues` does what Zemax does: exact name (any case), searched
  in the catalogues of the file's `GCAT` line (a dated or suffixed maker's name, OHARA-2018-10-19,
  SUMITA_NEW, is read as the maker's by `read_catalogue`, with an import note, #358), else `DEFAULT_CATALOGUES` (the bench keeps only
  names); a name no catalogue has raises ValueError, never another glass (#213). Data: Optiland's
  database where equal to Zemax's, else RayCrafter's copy of Zemax's AGF entry
  (`material_data/zemax_glass/<CATALOGUE>.json`, made by `scripts/make_zemax_glass_data.py`: only
  glasses Optiland lacks, plus `--override` ones whose Zemax index is known (B270, and six of Ohara, CDGM and Sumita, #221); AGF formulas 1, 2,
  3 (Herzberger), 5 (Conrady) and 9 (Sellmeier 4); add a catalogue by running the script on its AGF, and append
  a new one to `DEFAULT_CATALOGUES`, last, so it takes no name from those before it). `zmx_import` refuses a file whose glass would mean another
  glass on the bench (F2 of CDGM first) and notes a few-1e-5 maker difference.
- A surface may have its own clear aperture (`LensSurface.semi_aperture_mm`, #146; None for
  catalogue singlets and doublets). `PlacedLens.semi_aperture` is then the widest, for lists and
  labels. Where one face is meant, use `PlacedLens.surface_semi_apertures_mm` (stop and back
  aperture: the front one; a stop: `stop.stop_surface_number`). `glass_elements` gives each element its two face sizes, `face_sag`
  a face's shape out to the element's edge (drawing: report3d.md). Designs get it from
  a catalogue (catalog.md), and ZMX import of lenses not in the catalogue from the file's
  apertures (files.md, #148).
- With a scanning mirror part way along the path (#375) the flds are its scan (`c.scanners`):
  never set `scan_angles_deg` by hand, and launch rays only through `launch_fields*` (or call
  `give_scan_angles`), or the scanner traces them at rest. Code that builds its own `RealRays` from a
  fld would see the scanners at rest: the collection paths from tissue refuse scanners
  (`scanners.COLLECTION_REASON`, in `collection.unavailable_reason`, #388).
- The profile moves no ray and is not in the rays' intensity (OL's, which absorption changes):
  anything that averages over rays or counts a share of them must weigh them with
  `c.beam_profile.ray_weights` (spots carry `SpotResult.weight`; footprints
  `PlaneFootprint.weight`; `PupilWave.amplitude` is its square root). The MTF takes it from `PupilWave.amplitude`. Never: Airy radius, object
  points other than a light guide's (`beam_profile.is_gaussian`), relative illumination, image simulation.
- A design's flds are all beams or all object points, never mixed. With object points SP is the
  object plane.
- Each fld is traced at its own wavelength (nm in RaCr, um to OL).
- Behind each element is its gap's medium; the object and image surfaces are in the media at
  SP and IP (`c.optic_builder._medium_behind`). An element in front of SP gets SP's medium
  (rays start at SP). The image surface must be in the IP medium, or slopes there are in air.
- Tissue phantom (`OS.tissue_phantom`; collection.md `c.scattered_collection`, bench.md
  `c.phantom_settings`): the tissue's exit plane (top) is the SP, or the front of a coverslip =
  the first window with its front within `COVERSLIP_GAP_MM` (0.01) of SP; a farther window is
  not one. Coverslip: the SP gap is the tissue (`phantom_medium`). None (supported, Rob 261208):
  the SP gap is what is above the tissue (immersion, or air when dry) and the light leaves the
  tissue straight into it (the same flat stack with no glass layer: Fresnel, TIR into air). An
  SP gap holding the tissue (`source_gap_holds_tissue`: still the medium `set_tissue_phantom` put
  there, `OS.source_gap_tissue`; never by index or kind) with no coverslip is refused. The flds are the emitter's unscattered rays (next entry). Its photons are launched by `c.scattered_collection` (refracted into
  the SP gap medium, stepped back to SP) at `phantom.wavelength_nm`, not the flds'.
- An object point in tissue (`ObjectPoint.in_tissue`, `c.emitter_points`) has no surface of its own in the OL system: `field_launch._launch_from_tissue` launches
  its rays on the SP, already refracted, moved sideways by `shift_in_tissue` (also `stop_aiming.Aim._shifts_in_tissue`), and `wavefront.path_at_start` adds
  `optical_path_in_tissue_mm`. Exact (same spots and phases as the tissue traced as glass, to 2e-4 waves at NA 1, 1 mm). Paraxial values take the apparent
  depth (`optic_builder.build_optic_for_object`, `aberrated_lens`). Not in: Seidel terms (a note says so), GDD and glass path. Anything new that
  starts rays at an object point must go through `ray_launch` / `field_launch`, and copy a point with `replace`, not make one.
- An object point's NA is n sin(theta) in the SP medium: `launch_from_point` uses NA/n, as
  OL's `objectNA` does. NA means the on-axis marginal ray's sin(theta) (times n), as in Zemax's
  Object Space NA; the other rays are not even in sin(theta) (#220, see `launch_from_point`). OL's ideal lens in a medium focuses at n' f (its f is the power in
  air), aberration free.
- A design may carry its own stop (`LensSurface.is_own_stop`, from the file's STOP). A lens that
  is the stop has it there (`c.stop.stop_surface_number`, `stop_z_mm`), else at its front. OL's
  stop is there only while the flds fill it; flds launched as typed keep OL's pupil at the front
  of the first lens, where they are centred.
- Rims are inclusive, to `RIM_TOLERANCE_MM` (1e-9 mm, `c.optic_apertures`; #390): every rim built
  there (iris, lens, mirror outlines) is that much wider, and an obstruction that much smaller,
  so a beam as wide as an opening loses no rays to rounding. New rims use `radial_aperture`.
- Rim rays are aimed inside the stop by `STOP_FILL_FRACTION` (1e-7 of its radius); it must stay
  further inside than the coarsest aiming tolerance (`c.stop_aiming.AIM_TOLERANCE`,
  `WARM_AIM_TOLERANCE`: 1e-8, 3e-8), or edge rays are blocked. Zemax's rim rays are at exactly 1,
  so the inset is the error of a ray-by-ray comparison with Zemax: keep it small (#239).
- Launch several flds with one `launch_fields` call: aiming them one by one costs a set of
  traces each. Nothing should assume a ray starts where the fld describes it.
- Blocked rays (outside a lens's clear aperture) get zero intensity; analyses drop them
  (`c.analysis.transmitted`). No light -> say so, never crash or show NaN as a number.
- OL's object, pupil and field angles are system-wide, so RaCr launches its own rays (the MTF and
  wavefront too); only ZMX export and Seidel use OL's object model
  (`build_optic_for_beam`, `build_optic_for_object`).
- Every OL bug workaround: one marked place + `optiland_fix.md` entry (dev.md).
- A cylindrical or rectangular lens is turned by 0 or 90 deg only (#403, Rob): then x and y never
  mix, and each section is a system of revolution (`c.cylinder_focus`). Every way in goes through
  `c.cylinders.checked_rotation_deg`. Another angle would need a 4x4 (x, y) paraxial matrix, the
  turned-section conics and ZMX coordinate breaks back: do not let one in by another path.

## Log
In `log/optics.md`: read it only before changing or reversing a decision; add new entries there.

- Light guide `rays` (`GuideRays`, #96): a display choice. `points` (default): the guide's three object points each launch their cone. `directions`: `field_launch._launch_guide_beam` launches, for each point, one beam across the whole core (px R, py R on the source plane, parallel, leaning by the sine of the cone's edge: up for the point above the axis, down for the one below, none for the centre), so each beam focuses to a point (the second set of Koehler conjugates). Beams are drawn only: `launch_fields_reporting(draw_guide_beams=True)` (default False, so no analysis gets them), used by `analysis.trace_fast` (`_guide_beam_paths`, one extra trace for the paths) and `trace_ray_bundles`; spots, core image, detector, collection and the light delivered are those of `points`. File: `light_guide.rays` via `ADDED_LIGHT_GUIDE_KEYS` (no format bump); legend names "Straight ahead/Upward/Downward" (`light_guide.point_place`).
