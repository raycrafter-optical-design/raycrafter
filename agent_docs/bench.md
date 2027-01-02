# bench: the bench state and every edit to it

## Scope
`c.__init__` (exports OM) `c.state` `c.state_elements` `c.state_fields` `c.model` `c.model_guards` `c.model_analyses` `c.model_files` `c.placement` `c.apertures` `c.fold_mirrors` `c.mirror_outline` `c.scanner_parts` `c.scan_fold_plane` `c.obstructions` `c.windows` `c.beam_splitter_cube` `c.polarisation_plates` `c.polarisation_parts` `c.arm_clashes` `c.lens_coating` `c.correction_collar` `c.media` `c.immersion` `c.detector` `c.detector_parts` `c.image_surface` `c.image_optiland`
`c.stop` `c.back_aperture` `c.key_planes` `c.evaluation_plane` `c.moving` `c.gaps` `c.assemblies` `c.plossl` `c.instruments` `c.instrument_kinds` `c.opening_view` `c.relay_4f` `c.beam_expander_parts` `c.part_focus` `c.tunable_lens` `c.sealed_parts` `c.newtonian` `c.refractor` `c.sct` `c.hubble` `c.parabolic_scan_engine` `c.diesel2p` `c.twinkle` `c.eyepieces` `c.telescope_fields` `c.replacement` `c.gap_optimisation` `c.design_request` `c.design_form` `c.design_check` `c.design_fingerprint` `c.build_fingerprint` `c.saved_searches` `c.past_search_words` `c.gap_descent` `c.gap_trials` `c.first_order_gaps` `c.gap_search` `c.lens_swap_request` `c.lens_swap_first_order` `c.lens_swap_sieve` `c.lens_swap_sifting` `c.lens_swap_limits` `c.lens_swap` `c.lens_swap_bench` `c.lens_swap_result` `c.focusing` `c.focal_links` `c.history` `c.examples`
`c.named_designs` `c.labels` `c.tolerance_set` `c.tolerances` `c.mount_presets` `c.phantom_settings` `c.emitter_points` `c.emitter_view` `c.stated_aperture`.
Tests: unit `test_bench_editing` `test_hubble` `test_diesel2p` `test_gaps` `test_gap_locks` `test_source_plane` `test_assemblies`
`test_plossl` `test_lens_replacement` `test_gap_optimisation` `test_gap_search` `test_lens_swap` `test_lens_swap_benches` `test_lens_swap_limits` `test_gap_descent` `test_first_order_gaps` `test_design_fingerprint` `test_saved_searches` `test_past_searches` `test_design_form` `test_undo` `test_unsaved_changes`
`test_apertures` `test_rectangular_apertures` `test_fold_mirrors` `test_mirror_polygon` `test_scanner_parts` `test_scanner_warnings_behind_power` `test_obstructions` `test_curved_mirror` `test_windows` `test_polarisation` `test_polarisation_in_space` (analyses.md) `test_beam_splitter_cube` (every topic of a cube; the independent trace in space: `tests/cube_in_space.py`) `test_media` `test_medium_on_empty_bench` `test_immersion` `test_correction_collar` `test_aperture_in_locked_gap` `test_detector` `test_detector_parts` `test_own_housing` `test_image_surface` `test_image_asphere` `test_image_steep_rays` `test_stop` `test_stop_fill_fraction` `test_back_aperture`
`test_key_planes` `test_rim_clearance` `test_focusing` (incl. #279, data `tests/data/scanner_off_focus.raycrafter`) `test_focal_links` `test_examples` `test_remote_focusing` (#603: a double pass through real parts, `tests/remote_focus_benches.py`; gui `test_remote_focusing_window`) `test_labels`
`test_evaluation_plane` `test_summary_evaluation_plane` `test_instruments` `test_newtonian` `test_refractor` `test_eyepieces` `test_telescope_fields` `test_retired_instruments` (#453: files and parts of the removed kinds, data `tests/data/retired_instruments`) `test_parabolic_scan_engine` (the instrument, and what a kind with scanners, light and an image medium does) `test_parabolic_scan_engine_paper` (the PSE example against Holdsworth et al. 2011, an independent trace and Zemax-bound ZMX) `test_hand_built_oap_relays` (#495: the PSE and Z built by hand from catalogue OAPs and plain or real galvo scanners) `test_hand_built_lens_relays` (#483: a GVS002 pair with scan and tube lens, and a 4f relay between two single galvos, built by hand by key-plane snapping, held to ideal-lens relays); gui `test_placing` `test_gaps` `test_assemblies` `test_undo`
`test_apertures` `test_detector` `test_instruments`. Also unit `test_placing_beside_apertures` `test_tolerance_set` `test_phantom_settings` `test_emitter_points`.

## Map
- `c.state`: data only. Elements: `PlacedLens` (prescription, z, flip, size;
  two sizes from the catalogue, #145: light uses `semi_aperture` / `rectangle_mm`, everything that draws, spaces or
  makes the glass uses `outside_semi_diameter_mm` or `whole_glass()`, the same number where no other is known) and
  `PlacedAperture` (z, `diameter_mm` or `rectangle_mm`, neither = open: test `is_open`, never one size), both with `locked_to_next`, `assembly_id`.
  `BeamField`/`ObjectPoint` (flds), `ImportedSource`, OS
  (`elements`; `lenses` = lenses only; flds, `source_z`, `image_z`, locks, asm names, `detector`, `imported_from`,
  `colour_rule` + `colour_rule_automatic`, #284).
  `state_to_dict`/`state_from_dict` = JSON form for other processes (report worker, agent
  link). HOT. The other element types (aperture, mirrors, obstruction, cube section), element
  ids and the `Detector` are in `c.state_elements`; the fld types, `BeamProfile`, `ColourRule`
  and the light guide in `c.state_fields`; `c.state` re-exports them all (import from there).
- `c.model`: OM = OS + catalogue + user-parts folder + undo + saved marker + files. Edits are
  one-line wrappers naming their `c.<topic>` function. The decorators that guard them are in
  `c.model_guards` (with a return pass: return_pass.md). Field edits carry `edits_fields`, which
  runs `field_colours.update_automatic_rule` after them (#284: the one place). HOT. Mixins:
  `c.model_analyses` (`ModelAnalyses`: the read-only analysis wrappers, `trace_fast`,
  `compute_*`) and `c.model_files` (`ModelFiles`: named designs, undo, project/ZMX/STEP/SVG
  files, user parts).
- `c.placement`: make lenses; add/insert/delete elements; SP position; front-of-bench rules
  (`source_plane_problem`, `front_limits`, `keep_source_gap`, `FIRST_ELEMENT_MIN_Z`).
- `c.apertures`: `make_aperture`, `set_aperture_diameter`, `set_aperture_rectangle` (#23: width
  along x, height along y, centred, not turned; each size clears the other), `open_diameter_mm`
  (drawn size of an open one). A rectangular one is never the stop: `c.stop.set_stop`, `set_aperture_rectangle`
  and the project file refuse it (stop aiming takes a round stop). `size_text` words the size.
- `c.fold_mirrors`: mirrors (`PlacedMirror`): flat fold mirrors (#150) and curved ones (#373,
  `radius_mm` + concave / None flat, `conic`; the sign is defined in `PlacedMirror`'s docstring).
  `make_mirror`, `set_mirror` (a radius makes it curved: incidence 0, round, centred; None flat again).
  A flat mirror's incidence is 5 to 85 (`INCIDENCE_RANGE_DEG`) or exactly 0 (#421: `is_normal_incidence`,
  name "Flat mirror"; round, centred, no scan, `turn_deg` ignored unless tilted: `tilt_deg`, 0 to 5 (`TILT_RANGE_DEG`), #588, return_pass.md: turns the light, not the axis; `is_tilted`, `face_angle_deg` = incidence or tilt; `c.state.is_plain_fold` = a flat mirror that may be left out of a trace; `_check_normal_incidence`; made flat
  at 0 it defaults round and centred; the light goes straight back, as after a curved mirror),
  `offset_mm` (#369: a flat face's centre moved back along the tilt, a Newtonian's diagonal; 0 for a
  curved or scanning mirror; less than half the face's length; clipped in `optic_apertures.face_outline`,
  drawn by `rim_points`; ZMX export refuses it),
  `curved_settings`, `flat_settings`, `face_axes`, `rim_points` (outline for drawing),
  `turned_face` and `swing_rims` (a scanner's
  face at the ends of its scan, for drawing, #388), `face_sag_mm`,
  `face_profile_mm` (the curved face as the unfolded path sees it). Traced unfolded: a fold mirror as
  a tilted air surface with the face's outline, a curved one by `c.mirror_optiland` (`c.optic_builder`);
  `z` stays distance along the light. `c.state.is_fold_mirror` (flat), `is_focusing` (lens or curved
  mirror), `OS.focusing_elements` (what "the first lens" and the "no lens" refusals use).
  Off-axis parabola (#376): `off_axis_deg` (theta, 0.5-150) and `collimates` on a curved mirror;
  `radius_mm` is the parent's 2 f_p, conic -1, incidence theta/2, round, centred (`_check_off_axis`,
  `off_axis_settings(rfl, theta)`). Only catalogue parts or files make one; `set_mirror` refuses
  to reshape it (#481, `c.oap_parts`).
  `focal_length_mm` is RFL (paraxial about the path; Zemax's EFL is the parent f), `parent_focal_length_mm`.
  `oap_part` (#481, `OapPart`) tags a catalogue mirror, off axis or on (#534; `c.oap_parts`, catalog.md):
  `usual_name` is then "Thorlabs MPD129-P01"; `set_mirror` refuses to change its radius, conic, angle, shape,
  size or offset (`_refuse_shape_change`).
  `rim_points` is the unfolded true rim.
  Outlines (`MirrorShape`): ROUND, RECTANGLE, ELLIPSE (diameter = width across the tilt, length
  = that x sqrt 2, for 45 deg), ELLIPSE_FREE (#451: its own `width_mm` x `length_mm`; chosen over an
  optional length on ELLIPSE because old files and every `ELLIPSE` branch stay as they are) and
  POLYGON (#451: `PlacedMirror.outline_mm`, a tuple of (u, v) mm, None for the others; only parts
  make one, the Mirror tool's drop-down shows it read-only). Face axes u (= x, across the tilt, along
  a scanner's shaft) and v (= y, along the tilt, + towards the side the light turns to), origin
  where the path's axis meets the face at rest; right-handed with the normal on the side the unfolded
  light goes on to, so a vendor outline (counter-clockwise from the front) takes v or u negated.
  Documented in `c.mirror_outline`: `check_polygon` (convex, area > 0, either winding;
  `fold_mirrors._check_outline`; a polygon is flat, never offset, a changed shape forgets the corners),
  `ConvexOutline.contains` (numpy, the clip test: `optic_apertures._InclusivePolygon`, at rest and, via
  `scanner_optiland`'s outline, on the turned face), `rim_uv_mm` (`rim_points` draws exactly the
  corners). `half_width_mm` / `half_length_mm` of a polygon = its reach from the axis point.
  A flat mirror may scan (`PlacedMirror.scan`, #375; rules in `c.scanners`, optics.md):
  `set_mirror(scan=...)` hands to `scanners.set_scan`; a scanning mirror cannot be made curved.
  `placement.append_element` / `insert_elements` / `delete_element` make the scan's flds again.
- `c.scanner_parts` (#451, Stage 3): catalogue scanners on the bench, no new element type: one or two
  scanning `PlacedMirror`s whose face is the measured outline (`face_settings`: polygon, or
  `ELLIPSE_FREE` for CRS) and whose `MirrorScan` has `part` (`ScannerPart`: maker, part number,
  mirror index), the measured pivot depth and max = min(5, part max); each mirror's `label` is the part
  number, or "<part> fast" / "<part> slow" for a pair (first, smaller mirror = fast; made unique by
  `_unique_labels`). `make_scanner(entry, z,
  rotation_deg, mirrors_before, state)` (rotation None = `default_rotation_deg`: 90 for a single, so it
  scans in the side view's y-z like a new fold mirror; 0 for a pair; Rob 261220); `fit_beams_to_scanners` (`placement.insert_elements`/
  `append_element` call it: a newly placed catalogue scanner in front of any power sets every beam to its rated
  width, the smallest of such parts; Rob 261220); `light_is_beams`, `switch_light_to_beams`
  (OM wrapper: phantom and light guide off, object points made beams, each beam straight and centred, one per
  width and wavelength; #487), `place_scanner` (behind the last element) /
  `insert_scanner` (at z; `placement.insert_elements`, so the front-of-bench and overlap rules and
  `sync_fields` apply), `scanner_warnings` (= `beam_warnings`: the beam wider than the part passes at its scan range (`passing_beam_mm`): the fields' widest diameter
  in front of any power; behind a lens or curved mirror that width scaled by Optiland's paraxial marginal ray (#485;
  on axis, at rest; one `build_optic`, ~1-50 ms, only when a catalogue scanner is behind power); plus
  `c.scan_fold_plane.fold_plane_warnings` (#495); all surfaced with the
  black-box and immersion warnings in `get_summary`, the status bar and the report), `internal_gap_mm`.
  A pair is a locked assembly named after the part. Orientation and gap: the module docstring (read it
  before touching signs; `test_scanner_parts` fits the plates to the CAD's by a rigid motion, for every
  pair, with 0-2 mirrors in front). OM `add_scanner`, `insert_scanner` (both take `mirror_index`),
  `set_fast_scanner`.
- `c.scan_fold_plane` (#495): `fold_plane_warnings(state)`: a scanning mirror whose turn direction (= its scan
  direction, unfolded) is nearer the turn of each of the next two OAPs behind it than across it
  (`scans_in_plane`) is warned about: a PSE or Z relay corrects only a scan across the OAPs' plane. The hand-built
  warning for a relay built by hand.
  Rules elsewhere: `scanners.check_part_limit` / `part_limit_deg` (the cap, in `make_scan` and
  `set_scan`; a tagged mirror's range is the part's), `scanners.fast_number` / `automatic_fast_number` / `set_fast_scanner` (the design's fast axis,
  below), `fold_mirrors._refuse_changes_to_a_scanner_part` (no curving,
  resizing, reshaping or stopping a tagged mirror; values sent back unchanged are fine).
- `c.obstructions`: opaque obstructions with spider vanes (`PlacedObstruction`, #374): a body
  (`ObstructionShape` round / ellipse / rectangle, optionally off centre) and N vanes (default 4 of
  1 mm at 45 degrees, `DEFAULT_VANE_*` in `c.state_elements`; 0 allowed) running outwards from the body's
  centre. `make_obstruction`, `set_obstruction` (tried on a copy), `obstruction_settings`; geometry
  `blocked` (what the OL surface clips, `c.optic_apertures.ObstructionAperture`), `body_outline_mm`,
  `vane_outlines_mm` (drawing), `description`; `all_round_about_axis` (only a centred round body
  with no vanes keeps the rotational symmetry image simulation assumes: else `c.image_shadows`).
- `c.windows`: flat plates (#185): `make_window`, `set_window` (placed as a replaced lens:
  locked gaps first, else centred; None keeps a setting), `named_coating`, `WINDOW_COATINGS` (Thorlabs and Edmund tables). A window
  is a `PlacedLens` with `window` (`WindowSpec`: material, thickness, coating) set; rectangular (#23, `width_mm` and
  `height_mm` instead of a diameter) with `rectangle_mm`. Never turned about the axis: `set_lens_rotation` refuses it
  (swap the sides). `c.cylinders.rectangle_of_sides`: the sides asked for, a missing one kept.
- `c.beam_splitter_cube` (#592): a cube is a square window as thick as it is wide with `PlacedLens.cube`
  (`BeamSplitterCube`: `turn_deg`, `turns`, `turns_back`), so whatever works on a window works on it. `make_cube`,
  `set_cube`, `side_deg` (what users give: the side the turned light leaves by), `met_from_behind`, `diagonal_corners_mm`, `ways_text`.
  Unfolded it is one block of glass either way, so OL gets no surface for the diagonal; `turns` folds the path at the
  block's middle (`c.fold_path.folds`). `is_window` is true of a cube: ask `is_beam_splitter_cube` (`c.state`) first where they differ.
  Glasses: `materials.CUBE_MATERIALS` (N-BK7, N-SF1, fused silica) or a model glass, its own list: windows have no N-SF1.
  Refused: tilt (`plate_tilt.tilt_problem`), turning round (also in an asm), `set_window`, a side that is not a quarter turn.
  How the diagonal shares the light: `kind` (`CubeKind`: SPLIT with `turned_share`, 0.5 by default; POLARISING with `p_transmitted` = Tp,
  `s_turned` = Rs), or a maker's extinction ratios (`shares_from_extinction`). It loses nothing: Rp = 1 - Tp, Ts = 1 - Rs. What becomes of the light: `c.polarisation`, analyses.md.
  Light that enters or leaves by another face, or misses the diagonal, is just what the block's two square faces stop (checked with a six-faced
  box, `tests/cube_in_space.through_the_box`), so nothing more is clipped.
- `c.polarisation_plates` (#592): wave plates and polarisers are round windows with `PlacedLens.polarisation` (`PolarisationPlate`:
  `kind`, `axis_deg`, `design_wavelength_nm`, `extinction_ratio`), so whatever works on a window works on them; `is_window` is true: ask
  `is_polarisation_plate` (`c.state`) first where they differ. `make_plate`, `set_plate`, `plate_settings`. Refused: tilt, `set_window`.
  Turned round (alone or in an asm) the axis goes a -> 180 - a (`PolarisationPlate.turned_round`). On the way back the axis is the same number: `return_pass.mirrored` leaves it.
  Its axis, what it is made for and a cube's shares are not in `optics_alone`: gaps found (#593) stay good when they change.
  `OS.source_polarisation` (`SourcePolarisation`, `c.polarisation.set_source`): one for all flds.
- `c.polarisation_parts` (#592): catalogue plates, polarisers, cubes (`l.polarisation_parts`, catalog.md) on the bench: the plate or cube
  with `vendor` + `part_number` (a custom one has vendor None: `part_of(element)` tells). `make_part`, `add_part` (OM `make_polarisation_part`,
  `add_polarisation_part`), `plate_of`, `cube_of`; OM's `set_cube` and `set_polarisation_plate` go through its `set_cube`, `set_plate`: of a part only
  `PLATE_SETTINGS` (axis) or `CUBE_SETTINGS` (side, ways) can be set, the rest raises. A variable beam splitter = plate + cube in an asm, both with its number (the plate has a label), one row in the parts list.
  Project files: `beam_splitter_cube_part`, `polarisation_plate_part` hold the number and those settings; the figures are read from the catalogue again, so never drop a part from it.
  Extra fields a custom one leaves empty: `PolarisationPlate.waves`, `crystal`, `achromatic_nm`; `BeamSplitterCube.p_turned`, `s_transmitted`, `straight_share` (of a split; `has_makers_shares`; shares need not add up to 1: the rest is lost).
  Coatings are keys such as "AR 0.25% 627-639 nm" (`c.windows.stated_coating`). Plates: the mount's clear aperture is `semi_aperture`, the glass `outside_diameter_mm`; cubes: `clear_aperture` warns.
  Crystals are one ray's index (`c.materials.CRYSTALS`, `CALCITE_E`): ZMX gets model glasses, as Zemax's names for them mean both rays. Tests: unit `test_polarisation_parts`, gui `test_polarisation_parts_gui`.
- `c.arm_clashes.clash_warnings(state)` (#592): glass on different legs that overlaps in space, only on a bench with a cube: the hulls
  of what the 3D view draws, parted by a plane or not (`linprog`). A warning, never a refusal: report, `DesignSummary.warnings`, and in the status bar in short
  (`short_clash_text`) before the other readouts, as the line cuts off its end; in full in its tooltip.
  Not looked at: mirrors, mounts, the light. About 3 ms, so not during a drag.
- `c.correction_collar`: the Cousa from its published lenses (`l.cousa`, catalog.md) has a collar: the gap behind
  surface `COLLAR_SURFACE`, held in `PlacedLens.surfaces`, so nothing new is saved. `has_collar`, `collar_gap_mm`,
  `cover_glass_mm` (the mark, from the gap by the inverse of `cousa.gap_for_cover_glass_mm`), `set_gap` / `set_cover_glass`
  (OM `set_collar`): the back half stays, the front half moves towards the sample, which stays unless the gap to it is
  locked. `best_setting` (~0.3 s: `minimize_scalar` over the gap, each at the common best focus of the selected
  wavelength's fields, from `PupilWave.focus_parabola`), `set_for_bench` (OM `set_collar_for_bench`): also moves
  everything behind the objective, so the depth in the water stays; a gap within `WORTH_TURNING_WAVES` of the best is
  kept. Refused for object points, a lens turned round and a return pass. GUI: gui.md.
- `c.lens_coating` (#316): the coating the user gives a real-glass lens the catalogue does not know:
  `PlacedLens.coating` (`LensCoating` in `c.state_elements`: kind, design wavelength, reflectance; None =
  unknown, taken as bare). `make_coating` (names from scripts), `check_coating`, `set_lens_coating`
  (`whole_assembly`; OM wrapper gives the catalogue), `coating_problem` (why not: catalogue states it,
  window, black box, ideal), `coating_source` (what `c.transmission` asks: catalogue first, then the
  user's), `thin_film_reflectance` (single MgF2 layer per face, Dodge's index). Moves no ray:
  `OS.modified_since_import` ignores it, instruments allow it and keep it on a rebuild (`keep_coating`),
  a replacement brings its own. Tests `test_lens_coating`.
- A paraxial lens with aberrations (#323) is a paraxial `PlacedLens` with `aberrations`
  (`LensAberrations`) set: `c.placement.make_paraxial_lens(..., aberrations)`, `set_lens_aberrations`
  (None makes it plain again; OM wrappers). Physics and the decision: optics.md, `c.aberrated_lens`.
- `c.media`: a medium in a gap (#186): any name `materials.check_medium` accepts (`IMMERSION_MEDIA`, a window
  material, a model glass, any catalogue glass, #200; a plain string in the project file): `set_gap_medium` (with `joined_gaps` across open
  apertures, obstructions and mirrors, #432), `open_aperture_problem`, `mirror_problem`,
  `edge_mirror_problem` (a mirror at an instrument's edge between two media is refused: by
  `set_gap_medium`, placing and moving), `join_gap_media` (after every `keeps_instruments` or `edits_instruments` edit of OM: joined gaps take the
  medium of the gap in front, so moves and deletions never leave them two media; nothing joins
  across a live instrument's edge, so its inside keeps its built air, #398), `check_numerical_apertures`, `medium_index`. Kept as
  `medium_after` of the element in front (`OS.source_medium` for the SP gap); the reorder
  rules are in its docstring and in `c.placement`, `c.moving`, `c.assemblies`, `c.replacement`.
  A medium that fills the whole bench (`medium_filling_bench`: empty, or only apertures of any size, obstructions and mirrors on it) is the source's: `medium_behind_added`
  leaves it in front of the first lens or window, air behind (`added_medium_note`: the tools' `notes`). Tests `test_medium_on_empty_bench`.
- `c.immersion` (#318): a catalogue design's front (object-side) medium (`object_medium`, its
  `SURF 0`, as the ZMX import reads it). Placing it fills nothing; `immersion_warnings`
  (`get_summary`, `Bench.summary`, report, status line) names the gap on its front
  (`object_side_gap`: the SP gap or the one in front; after it if flipped) while it holds
  another medium, or (`_medium_behind_too_warning`) the gap on its back while both hold the same medium; Water stands in for a design's model water (`WATER_TOLERANCE_N_D`). Found by
  part number in `l.vendors`.
- `c.detector`: the sensor on the IP (`OS.detector`, one at most; `Detector.acceptance_na`, a fibre's face, and `acceptance_half_angle_deg`, a recessed photocathode's angle to the axis, #27: `accepted` / `within_acceptance`, used by the detector fraction and `c.collection`, loss `OUTSIDE_DETECTOR_NA`): `set_detector`,
  `changed_detector`, `remove_detector`, `place_detector`; equal-area `pupil_points` and
  `contains`. `c.analysis` traces them.
- `c.detector_parts` (#593): detectors by name (`Detector.part_number`, None = custom): the packaged list
  `detector_parts.json` (sizes, housing openings by depth, wavelengths, notes, a source for every number,
  derived ones marked). `clears_housing(state, x, y, directions)`: goes back along each ray from where it lands and
  tests it at both ends of every opening (those in front of the back of the last element that bends light are left out, and `housing_warnings` says so); used by `analysis._detector_light`, `collection` (loss `DETECTOR_HOUSING`),
  `scattered_collection` and `phantom_footprint`, NOT by spots, MTF or other image analyses. `housing_warnings`
  (summary, report, status bar), `housing_lines` / `housing_profile_mm` (SV, folded view, report, SVG, 3D).
  How to add a detector: an entry in the JSON (numbers only, never a maker's file or drawing), its front and
  openings measured along the light from the housing's front, each with a source; nothing else lists them.
  A named one's shape and size are fixed (`changed_detector` refuses others until `part_number="custom"`).
- `c.image_optiland.give_image_shape`: in OL's trace a ray meets a curved IMG at the crossing nearest its vertex plane
  (`optiland_fix.md`); OL took a steep one (> 45 deg, IMG curved towards the lens) to the half sphere's rim.
- `c.image_surface`: the IMG shape (#191): `ImageShape` (`image_shape(state)`) of
  `OS.image_tangential_radius_mm` (y-z) and `OS.image_sagittal_radius_mm` (x-z), inf = flat,
  + = centre towards +z; equal = round ("bowl", `is_round`), else a toroid as Zemax TOROIDAL. A round one
  may have `OS.image_conic` and `OS.image_aspheric_coefficients` (#195; r^2, r^4, ... as `LensSurface`,
  r^2 allowed; tests `test_image_asphere`): `checked_image_shape` is the one validator (a toroid with them:
  `ValueError`), `is_spherical` picks the sphere's closed forms. "Is it curved?" is `is_flat` /
  `is_flat_in_side_view`, never the radius (terms on a flat radius). `drawn_limit_mm`: how far to draw it.
  `set_image_radius` (one radius = bowl; sets the whole shape, so conic and terms go unless given), `image_sag_mm`, `on_shifted_image` (moving the IMG
  moves the surface: use it, not position + slope*t), `on_vertex_plane` (for results about planes).
  `OS.image_semi_aperture_mm` (#225; None = none): a round centred opening, `set_image_semi_aperture`
  (0 or None removes it), `inside_image_aperture` (what the share of light uses; the trace does not),
  `image_aperture_marks` (the bars the side view and report draw). It moves with the image.
- `c.stop`: which element is the aperture stop (`is_stop`, one at most) and whether the flds
  fill it (`OS.fields_fill_stop`): `set_stop`, `set_fields_fill_stop`, `filled_stop`; never while a light guide sets the light (`fill_refusal`, `light_set_elsewhere`: the setter raises, automatic triggers skip,
  `filled_stop` is None under a guide; `with_stop_filled` drops the guide from its copy); where in
  the element it is (`stop_surface_number`, `stop_z_mm`, `stop_radius_mm`: a design's own
  stop, else the front). A design brings its stop (`take_up_own_stop`, called by
  `c.placement` and `c.replacement` as lenses go on the bench). A user part's saved marks (#308):
  `placement._hand_on_roles` keeps `is_stop` / `is_back_aperture` only if the bench has none (first
  of each); a kept own stop (`has_own_stop`) has the flds fill it, as `take_up_own_stop` would;
  otherwise `fields_fill_stop` is untouched (`c.moving` re-inserts apertures this way). `OS.stop_fill_fraction` (#204,
  0.05 to 1, `set_stop_fill_fraction`): the flds' rays fill that part of the stop's radius;
  `FilledStop.filled_radius_mm` is what `stop_aiming.Aim` aims at (and scales its tolerance and
  warm start by). `with_stop_filled` with no stop chosen fills `stop_stand_in`: a datasheet objective's
  back aperture wherever it is on the bench (#361: `back_aperture_behind_mm`, radius at most f NA; an
  objective holds `is_stop` only in such scratch copies, `fill_stop_at`), else the first lens; the results
  name it (`stop_stand_in` / `stand_in_text`). It (overlays, vignetting, image simulation: "the whole stop lit")
  sets it to 1 in its copy. Uses that follow it by themselves: the rays (width, NA in
  `StopSetValues`), f-number (the beam through, so ~1/f), Gaussian edge (`ray_weights` use pupil
  coordinates; `beam_profile_text` says so), 3D/side view/report (they draw the rays).
- `c.back_aperture`: which element the beams are looked at on (`is_back_aperture`, one at most):
  `set_back_aperture`, `back_aperture_index`, `clear_radius_mm`, `back_aperture_problem` (a lens or an
  aperture only: never a mirror or an obstruction). Analysed by `c.field_sweep`. A rectangular lens
  (#365) or aperture (#23): `clear_rectangle_half_sides_mm` (turned with the lens) is the opening, `inside_opening` tests points;
  the footprint diagram and back aperture results carry `rectangle_half_sides_mm`, drawn by
  `plot_geometry.opening_outline`.
- `c.key_planes.least_walk_plane`: where behind the last lens and the last scanner the scanned beams' middles move least
  (minimax from their mean, over the bench's fields; the back aperture plot follows one scan line from its middle, so its
  number is smaller), as if the dragged lens or scanner and all behind it were not there. Windows are no lenses
  here. Blocked scan positions are left out and counted in its name. Takes only `Anchor.takes_scanned_beams`: a back
  aperture, a lens's F, an aperture or mirror itself. `least_walk_at_objective` for `get_key_planes`.
- An objective to the sample records its rays at its principal plane, or in a wrong medium at its front; its back aperture is
  in front of both: `field_sweep.trace_to_surface` carries the rays to `stop.stop_z_mm`.
- `c.key_planes`: focal points of each lens or asm (`all_focal_planes`, `lens_unit`: a telescope's eyepiece
  and eye are units of their own, its lenses none if it has mirrors, #459; `is_nearly_afocal`: none for an asm
  1000x longer than its strongest lens), foci of the
  selected fld (`foci`; with a cylinder, a line focus in either section counts, `_line_foci`, labelled
  "..., x line"); with a cylinder in a lens or asm, the focal points of each section (#404:
  `KeyPlane.section` "y"/"x", symbol "F′ (x-z)"; the x-z ones from `cylinders.x_section_state`; a
  section with no power has none); `one_section` (y-z, else x-z) for callers wanting one pair
  (`focal_links`, `beam_crossing`); an off-axis parabola's own F and F′ one RFL either side
  (`off_axis_focal_planes`, #495: in `all_focal_planes` and its anchors, not in `lens_unit`, so
  `focal_links` and `beam_crossing` see lenses only; `own_focal_planes`: an element's lens unit's or
  OAP's); `anchors`, `targets`, `snap`, `move_to` (exact, or refused). `source_planes`:
  the source as a target when it has a place of its own: the object plane, the pivot of beams
  at several angles (`fields.has_angled_beams`, #286) or the point diverging beams come from
  (`fields.diverging_point_distance_mm`, "point source", #300), and stays put (#260); `takes`: only a
  lens's focal points go on it. `scanner_planes` (#483): each scanning mirror's z and a close-coupled pair's midpoint, for focal points only (a lens's or an OAP's, `takes`); a pair's mirror anchors also "its partner" and "its pair's midpoint" (`_pair_anchors`, from the catalogue gap). `placement.source_gap_holds`: with no lens the lock holds only where
  `fields.source_plane_is_placeless` (collimated beams at one angle, no scanner; #300).
  **Scan planes** (#529): `scan_plane_z_mm` = where a black-box scan lens's vendor puts the scan
  mirror (one lens by itself, not flipped; `l.whitebox.scan_mirror_distance_mm`). Its F
  `KeyPlane` carries it; `targets` adds a `SCAN_PLANE` plane (scanners only) and the lens has an
  "its scan plane" anchor (onto `SCANNER` planes only). `takes` keeps scanners and that F apart, so
  the two planes, mm apart, never compete. Apertures and the source plane keep F.
- `c.evaluation_plane`: the evaluation plane (EP, #245): where the image-plane analyses are worked
  out. `OS.evaluation_plane_separate` + `OS.evaluation_z` (the user's z, kept while coupled);
  `evaluation_z` (in use: `allowed_evaluation_z` moves it out of a lens or to the first lens's back
  while an edit leaves it there; behind the IP is allowed), `set_evaluation_plane` (refusals: `check_evaluation_z`),
  `separate_evaluation_plane`, `couple_evaluation_plane`; `evaluated_state` (the state itself while
  coupled) = `cut_off`: an `EvaluatedState` (`c.state`) with the elements in front, a flat IP at the
  EP, no detector, and `whole_design` (a `PerturbedState` keeps its misalignments, #253), whose stop still aims the rays when it is behind the EP
  (`c.stop.aiming_design`, `aimed_stop`; `ray_launch` builds the whole optic once, `whole_optic`).
  `evaluation_plane_text` = the report figures' and image simulation's "at the evaluation plane, z = .." (no longer on the GUI plots, #297). Snapping and "Nearest
  focus": `c.key_planes.evaluation_plane_targets` (snapped to by `g.plane_guide`), `nearest_focus_z`.
  OM: follow-analysis wrappers take `OM.evaluated_state()`; `OM.trace_at_evaluation_plane`;
  `trace_fast` stays the whole design (SV). `Bench.summary` / `get_summary` take their spots and chief rays
  from `evaluated_state` (#282), the first-order values from the whole design. Follow / stay lists: the module docstring and #245;
  image simulation and the Seidel plot follow too (#249, log/analyses.md 261205).
- `c.tolerance_set` (#252): the design's tolerance set, pure data (`OS.tolerances`, a
  `ToleranceSet`): mounting tolerances (decentre, tilt, gap), per-lens `ElementTolerances` by
  element id (None = default), compensator gaps, `auto_pick_gap`, `included_tolerances`
  (`INCLUDED_NAMES`: `TOLERANCE_NAMES` and `SOURCE_KIND`), Monte Carlo count and seed,
  criterion wavelengths, `strehl_drop`; the source's placing (`source_decentre_mm`,
  `source_tilt_deg`, `source_gap_mm`, #254; saved in the file); `objective_decentre_mm` (1 mm), `assemblies_as_one` (`c.assembly_errors`) (#611); `return_mirror_tilt_deg` (#588, return_pass.md); `mirror_coarse_tilt_deg`, `mirror_fine_tilt_deg` (#642, tolerancing.md).
  File form by element index: `tolerances_to_file`, `tolerances_from_file` (null = defaults).
  Changes no optics (`OS.modified_since_import` ignores it).
- `c.phantom_settings` (2p_tissue_phantom #13 #14): the design's tissue phantom and emitter
  (`OS.tissue_phantom`, `OS.emitter`; `c.tissue_scattering` dataclasses; None = none / the default). `PRESETS`,
  `preset_at_wavelength` (a preset scaled from 520 nm: `c.tissue_scattering.scaled_to_wavelength`),
  `set_tissue_phantom` (preset or the design's own, values replace; preset + `wavelength_nm` = scaled, #37; with a coverslip on the SP,
  `scattered_collection.has_coverslip`, fills the SP gap with `phantom_medium` (in `c.scattered_collection`), a model glass at the phantom's n and
  wavelength, the medium before kept in `OS.source_medium_before_phantom`, the medium put there in `OS.source_gap_tissue`
  (cleared by `clear_tissue_phantom` and by `media.set_gap_medium` changing the medium at the SP; saved in the file); without one the SP gap is what is above the
  tissue and is kept, but `_restore_source_gap` puts back the medium before if the tissue's is still there from a
  coverslip since removed), `phantom_warnings` (no warning for no coverslip or air above; none for the wavelength: `set_tissue_phantom` gives every fld the phantom's, `fields.set_wavelengths`), `tissue_top_properties`
  (`get_design`'s `tissue_top`: z_mm, coverslip, medium) and `tissue_top_summary` (its line in `phantom_details`), `clear_tissue_phantom` (`_restore_source_gap`),
  `set_emitter` (from `emitter_in_use`; None = `default_emitter`, a disc of 500 um radius, 5 um thick, 100 um deep), `follow_emitter` (the fields are the
  emitter's unscattered rays, `c.emitter_points`; `fields.check_no_phantom` refuses edits; run after every edit by the
  `c.model_guards` decorators, `set_back_aperture`, `set_emitter` and each window redraw; colours kept), `settle_opened_phantom` (says when a file's points differ),
  `design_phantom` (for the analyses; refuses no phantom). File form `phantom_to_file` / `emitter_to_file` (inf = null).
  Changes no optics (`OS.modified_since_import` ignores both); ZMX leaves them out (`c.zmx_left_out`), but has the unscattered rays (files.md).
- `c.emitter_view`: the flat layers between a phantom's emitter and the first lens that is not a window (`layers_to_lens`): how far
  that lens looks to be from the point (`lens_from_tissue_mm`, where rays not about the axis are aimed: never at the coverslip), and where the
  point looks to be from it (`best_focus_z_mm`). That lens is `OS.first_lens_behind_windows`; `fields.source_to_lens_mm` goes from the emitter to it.
- `c.emitter_points`: a phantom's unscattered rays. `emitter_points` = `ObjectPoint`s at the middle of the emitter's thickness (axis, edge in y) with
  `in_tissue` (`PointInTissue`: depth below the SP, tissue index, `cone_about_axis`; never saved, made again on opening). `objective_cone` = the NA:
  stated (datasheet objective; `c.stated_aperture.stated_lens_aperture` for a black box, the Cousa, a catalogue design), else traced on the axis
  (`_widest_na`, remembered by the elements) up to the marked back aperture, else the stop, else the first non-window; under 0.999 of the least index
  on the way; 0.1 with nothing to fill. About the axis with a stated NA or a marked back aperture, else towards the first lens. `unscattered_rays_text` = the panel's line.
- `c.tolerances` (#252): the rules. `lens_tolerances` -> `LensTolerances` (value + basis of
  each: set for this lens, the mounting value (`_mounting_basis`: the mount preset's with that value,
  each number by itself), or the vendor's figure from `VENDOR_TOLERANCES` by catalogue
  vendor and `lens_kind` (singlet, doublet = more than one glass, Thorlabs' Ø ≤ 3 mm LA1; #259:
  Thorlabs and Edmund, sources in the comment), else `TYPICAL_TOLERANCES` marked "assumed";
  one basis text per figure, so a singlet's names no doublet; an ideal lens has no
  thickness or wedge, a flat element no focal length, the last element no gap). `_wedge`: a centring given as
  `beam_deviation_deg` (Edmund's drawings) / (n - 1) of the last glass the light meets, n at the d line (or the
  nearest wavelength with data); Thorlabs' centration, defined nowhere we found, is taken as the wedge;
  `source_name` ("Scanner" / "Object" / "Input beam") and `source_tolerances` (a
  `LensTolerances`; 0 with the reason as basis where meaningless, `NOT_APPLICABLE_BASES`);
  `set_tolerances` (`mount=` a preset), `set_element_tolerances` (validated, all or nothing),
  `compensator_gap_indices`, `tolerance_set_summary` (for Bench/MCP).
- `c.mount_presets` (#259): decentre, tilt and gap by kind of mount: `MOUNT_PRESETS` (thorlabs_parts = the
  defaults, custom_machined), each number `STATED`, `DERIVED` or `JUDGED` with its reason
  (`MountPreset.basis`, `support_summary`). The design keeps only the values; `matching_mount` finds the preset.
  A new preset needs values no other has.
- `c.labels`: the user's names (#109): `set_label` (every element has `label`; `name` is the
  label, else the part number or usual name). `assemblies.rename_assembly` names an asm. Names
  change no optics (`OS.modified_since_import` ignores them); saved in project files and parts. A name
  passes to the lens that replaces it (`c.replacement.replace_lenses`); deleting drops it.
- `c.moving`: `move_element` (drag an element with its block; swap neighbouring blocks; loose
  apertures). `push_image_plane` (side-view drags only; not "Move to", scripts or agents): the last lens
  pushes the IP ahead, staying max(1 mm, f/10) in front of it, or the gap it had if less.
- `c.image_gives_way`: "Lock focus" (`OM.focus_is_locked`, set by MW) and moves: `for_edit` is what an edit runs in
  (`keeps_instruments` does it), `gives_way` whether, `out_of_the_way` how. Tests `test_image_gives_way`.
- `c.gaps`: `AirGap`, `air_gaps`, `set_gap`, `set_gap_locked`, `block_indices`/`blocks`,
  `minimum_gap_mm` / `touching_gap_mm` (use surface sag), `Clearances` (what an edit may leave), `MIN_IMAGE_GAP_MM`, `minimum_image_gap_mm` (0.05 mm in a medium: a depth in the sample, e.g. 0.35 mm of water behind a cover glass, which `c.replacement` keeps when that glass is changed), `gap_index_at` (picking a gap at a z),
  `facing_surface`.
- `c.assemblies`: make/split/flip asm; `flip_lens`.
- `c.instruments` (#377): live instruments. `OS.instruments` = assembly id -> `Instrument` (`c.state`:
  `kind`, `inputs` by name); the elements are a plain asm (2+ elements). `KINDS` (registry), `kind_of`,
  `instrument_id` / `instrument_of` (by element index), `add_instrument` (behind the last element or at
  `front_z`, asm named after the kind), `insert_instrument` (elements a recipe built, placed live: how
  `add_instrument` and a user part's placing end, #398), `set_inputs` (rebuild in place), `detach` (splits the asm too: single elements, gaps unlocked), `remove_instrument`,
  `instrument_results` (the kind's results, warnings first), `describe` (report line), `edit_problem` (the guard), `instruments_to_file` /
  `instruments_from_file` (files.md; a kind in `RETIRED_KINDS`, #453, is left out of the instruments with a note: its assembly stays plain), `recipe_to_file` / `recipe_from_file` (a user part's, catalog.md).
  Save ZMX writes plain elements and lists the recipe as left out (`c.zmx_left_out`). Rules in its docstring. A kind's `stop_index` element becomes the
  stop (filled) when placed on a bench with none; with `focus_behind_mm` the IP goes to its focus when it
  is placed last, and a rebuild of the last instrument keeps the IP's distance from that focus (unless
  the IP gap is locked).
  A gap inside an instrument is refused with `gaps.fixed_in_assembly_reason` (its inputs or Detach, not
  "split it", #398).
- `c.instrument_kinds`: `InputSpec` (number with unit and limits, or `choices`, optionally shown by
  `choice_labels`; `may_be_absent` for an input added after release, which older files lack, opening with its default; `minimum_text`, e.g. "auto", for a minimum that means something else),
  `InstrumentResult` (`display`: words in place of "label = value"; `warning`: shown first), `InstrumentKind`
  (`build(inputs)` -> elements from z = 0; `results(inputs)`; `checked_inputs`; optional `stop_index`,
  `focus_behind_mm`, `is_telescope` (the window shows the star
  tabs while one is on the bench: `instruments.has_telescope`), `assembly_name(inputs)` (its name follows
  its inputs until renamed: a cage cube's part number, `default_name`), `in_instruments_menu` (False: placed
  from a window of its own, the optomech drawer, #450), `single_part` (True: the user sees one
  part, listed, named and deleted whole, never detached: a cage cube; `single_part_indices`,
  `describe_part`)), `light` (`InstrumentLight`: the beam, scan pattern and source plane it is made for, set by
  `_take_up_light` only when it is placed first on the path, never on a rebuild), `image_medium` (behind its
  last element when it is placed last), `publication` (`Publication`: taken from a paper; what the window
  says before placing it, and `list_instrument_kinds`' `publication`).
  Scanners in an instrument: `set_inputs` ends with `scanners.sync_fields`; `_same_instrument` ignores a catalogue
  mirror's `outline_mm`, which `resync_parts` derives from the mirrors in front.
- `c.beam_expander_parts` (#628): `KIND` "beam_expander", bought expanders (`PARTS`: Thorlabs' 18 GBE) as two fitted groups
  (`l.whitebox.EXPANDER_GROUPS`, catalog.md) and `focus_mm`, which changes only the gap; `collimating_focus_mm` by a ray
  at `ZONE` of the maker's beam; limits per part, for +-4 dioptres (Rob, 261230; `focus_limits_mm`, `InstrumentKind.input_limits`). The front stays and the output group moves (the real ring moves the input group). One housing drawn as two
  shells (`box_shells`, `_OUTPUT_PLANE_MM`), stamped once, one row in the parts list. Tests `test_beam_expander_parts`
  (Zemax's rays), `test_beam_expander_gui`. To the user a part, not an instrument (Rob, 261230): tool `ADD_BEAM_EXPANDER`
  (Lens button, gui.md), `single_part` (`cage_cube_indices` where only a cube is meant), `bar_inputs`: Focus alone on the
  bar, applied at once. Another part: fit both groups in evaluation (one box at a time), add it to `EXPANDER_RIMS_MM`,
  `box_shells._EXPANDERS` and `_EXPANDER_PLANES_MM`, `PARTS`, `BEAM_MM`, `RANGES_NM`; Zemax's rays: `tests/beam_expander_rays.py`.
  Placed focused for the selected beam; Collimate on the bar does it again (`InstrumentKind.collimated_inputs`,
  given by `c.part_focus` the convergence of the beam that arrives, traced on the bench; at a limit it says so); a change of
  wavelength leaves the focus alone, as a real ring (Rob, 261230). Scripts and agents: focus 0 unless given. Transmission: 0.99 per group (`whitebox.BOX_TRANSMISSION`), from the maker's coating limit, not a measurement.
- `c.tunable_lens`: `KIND` "tunable_lens", a custom ETL, generic: **its numbers are
  from public datasheets only**, no maker's own model. Two elements, cover window and liquid lens
  (membrane, liquid, back window), `single_part`; P = (n - 1) / R exactly, at `wavelength_nm`; the membrane's rim is fixed
  and the length constant, so tuning moves nothing. `build` refuses a range over which the membrane would touch a window or
  be too steep, whatever the power now. On the bar: `power_dpt` and the focal length (`InstrumentKind.focal_power_input`,
  `g.focal_length_box`), and Inputs…. Made as a user part with its recipe (`user_parts.part_from_recipe`, OM / Bench / MCP
  `make_tunable_lens_part`; `new_part_inputs`: starts at the power nearest none). Taken to lie flat (axis vertical; Rob). Not modelled: membrane
  thickness, absorption. Tests `test_tunable_lens`, `test_tunable_lens_gui`.
- `c.sealed_parts` (#639): the kinds above are `InstrumentKind.is_sealed`, lenses in one housing: **one part wherever parts are named, counted,
  mounted or set**. `parts`, `part_number`, `part_name`, `is_gap_fixed` (no gap inside is ever set, but `focus_gap_input`'s, the
  expander's focus; `with_focus_as_set` then brings the inputs in step). So: errors as one body only (catalog.md, `c.assembly_errors`), met twice
  whole (return_pass.md), one `PlacedPart` in the searches. Gap and lens numbers in results count parts: never index `elements` with them.
  A cage cube is `single_part` but not sealed. Test `test_sealed_parts`.
- `c.parabolic_scan_engine`: `KIND` "parabolic_scan_engine", the PSE of Holdsworth et al. 2011 (plain mirrors, 25
  scan points), the second scanner to -y, then an ideal f 100 mm lens 1 f behind it, 70 mm across (2 in. clips the
  corners), image at its focus. One input `scan_deg` (optical, each way; to 12, where the OAPs' rims begin to cut).
  `make_mirrors` and `make_parabola` are also what the PSE examples are built from: one prescription.
  `examples.parabolic_scan_engine` keeps the second scanner to +y and an aperture for the lens: evaluation's Zemax
  run is of that. `InstrumentKind.opening_view` (`c.opening_view`): the plots shown once it is placed from the menu.
- `c.remote_focusing` (#605): `KIND` "remote_focusing" (input `system`: the two of Rupprecht et al. 2016, theirs with the
  same objective twice, a matched pair) and `PLAY_KIND` "remote_focusing_play" (every parameter; perfect relay). Both:
  `mirror_mm` (+ towards the remote lens = deeper), image plane on the focus (`focus_behind_mm`), results from
  `c.axial_focus`, cached (`measure`). `c.remote_focus_bench`: `RemoteFocusSystem` -> elements; the rule M n_m f_r = n_s f_s
  (`rule_ratio`), `mirror_for_shift_mm` (inf where no mirror position gives it). Beam 9.6 mm (1/e^2): the one that gives the
  paper's 2.6 um at rest; the paper's D has the opposite sign (its Eq. 3 and 4 against a trace). The 27 mm of cube and
  plate glass, met by light that is not parallel, is an error too: 1 wave at the rim for 14 mm and +300 um.
  Its return pass belongs to the instrument (`InstrumentKind.return_pass`, `return_pass.owner`): `return_pass.md`. Tests: `test_remote_focusing_instrument`, `test_axial_focus`, gui
  `test_remote_focusing_panel`.
- New fields of `InstrumentKind` for such kinds (#605): `presets` (`InstrumentPreset`: the menu entry opens a list),
  `explorer` (`InstrumentExplorer`: a panel with sliders, readings, a sentence, a curve on a thread), `return_pass`
  (inputs -> index of the mirror), `beam_diameter_mm` (inputs -> the beam's width in front, set again on a rebuild).
- `c.relay_4f`: the first kind, `KIND` "relay_4f": two ideal lenses f1 + f2 apart (inputs f1, f2, Ø;
  results M = -f2/f1, length 2 (f1 + f2)). Physics test in `test_instruments`. Not in the Instruments
  menu (Rob does not need it there); scripts, agents and files still have it.
- `c.newtonian` (#369): `KIND` "newtonian", prime focus. Unfolded: the diagonal's shadow
  (`PlacedObstruction`, Ø = minor axis, vanes) at 0, the paraboloid primary (the stop) f - L behind,
  the 45 degree elliptical diagonal f - L behind that, the focus L behind it. The spider is always
  four vanes of the default width. `telescope_summary` supplies both the live preview and the plain-text `summary`. `retired_inputs` (stock/exact, vanes)
  are dropped on reading a file. Cone width
  w = d + (D - d) L / F (`cone_width_mm`; F = f less the rim's sag, `rim_to_focus_mm`), slope
  b = (D - d) / (2 F); the minor axis holds the cone's oblique section on the face
  (`minor_axis_mm`, exact, no stock sizes, #444): w / (1 - b^2) offset, w / (1 - b) centred. Never use the textbook w alone: it vignettes the field.
  d is capped by the eyepiece's field stop (`BARREL_FIELD_STOPS_MM`, now defined in `c.eyepieces`); L = 0 means D / 2 + 50 mm.
  Offset "on": `offset_across_mm` = h b / (1 - b^2), h = w / 2 (derivations in the docstrings), the
  diagonal's `offset_mm` that times sqrt 2, the shadow's `centre_y_mm` minus it (light turns to +y).
  Physics tests in `test_newtonian` (cone, minor axis and offset by hand, the field lit to its edge
  at f/3 to f/8 with the offset on and off, on-axis spot, coma, obstruction); the offset face's
  clipping in `test_fold_mirrors`. Coma corrector (#411, Rob 261216): input `coma_corrector`, "none" or a
  part number of `l.other.coma_correctors()` (any mirror; labelled "<part>, designed for f/N"); the lens
  (`placement.make_lens`) at its fixed design spacing s before the mirror's focus (not scaled with N);
  refused unless L >= s + m / 2; `focus_behind_mm` its paraxial image of the focus at the d line
  (`corrector_trace`, 46.18 mm for ROSS-CC-F4; factor on f 0.99093, so EFL 792.74 at 200 mm f/4).
  Results first `corrector_result` ("corrector designed for f/4; mirror f/5", a note past 1 stop,
  `stops_apart`) and `system_focal_length_mm`. Tests in `test_coma_corrector` (lens-vault's numbers).
- `c.refractor` (#420): `KIND` "refractor", prime focus. Inputs `objective` (a key of
  `c.objective_design.OBJECTIVE_TYPES`), `aperture_in` 2-12, `focal_ratio` 4-10 (default f/10; the
  window's dialog suggests the type's own, f/7 for apos). `build` = `objective(inputs).lenses()`
  (`c.objective_design`, cached), first lens the stop (`stop_index` 0), `focus_behind_mm` the d
  line's best focus. Results: f, N, D, back focus, secondary spectrum (µm and f/n), RMS spot (C, d, F),
  Airy radius; `summary`, `prescription_rows` (the dialog's table). `inputs_in_dialog`: its dialog is
  `g.telescope_dialogs.TelescopeDialog`. Physics tests in `test_refractor` (RayCrafter's trace: EFL,
  no clipping, C = F focus, achromat secondary ~f/2000, apos 20x smaller, d Strehl at default N for
  4 and 12 in, coma under 1/20 a paraboloid's at 0.5 deg).
- `c.sct` (#421): `KIND` "sct", Schmidt-Cassegrain. Inputs `aperture_in` 5-18, `primary_ratio`
  1.5-5 (f/2), `focal_ratio` 4-30 (f/10), `back_focus_mm` 0-300 (150, behind the primary),
  `field_mm` 0-46 (18, fully lit at focus; sizes the secondary), `corrector` (`c.sct_design.CORRECTORS`:
  asphere, flat), `secondary` (`SECONDARIES`: convex, flat_same_primary, flat_slower_primary).
  `build` = `design(inputs).elements()` (`c.sct_design`, cached): corrector lens (stop, z = 0),
  the secondary's shadow (round, no vanes), the primary's hole (#456: an obstruction just in front
  of the primary; as wide as the secondary's shadow, wider
  only if the lit field needs it), spherical primary, secondary (convex, or a flat mirror at incidence 0), a set
  aperture where the light goes back through the hole, unfolded; no hole or aperture with the focus
  inside the tube. `focus_behind_mm` from the last element to the d line's best focus.
  A focus inside the tube (flat secondary, same primary) is built: the back-focus result is a
  `warning`. Results: f, N, D, focus, primary N, secondary, obstruction %, corrector to primary,
  RMS spot (C, d, F), Airy radius; `summary`, `prescription_rows`, `asphere_text` (the dialog's).
  `inputs_in_dialog`: `g.telescope_dialogs.TelescopeDialog`. Physics tests in `test_sct`
  (RayCrafter's trace: two-mirror formulae exact with a flat plate, EFL and b held with the
  asphere, secondary = on-axis cone, field fully lit to its edge, S_I cancelled, flat plate's S_I and
  the classic coma against Welford's sums for two spheres, the two flat secondaries' focus and
  primary).
- `c.diesel2p`: `KIND` "diesel2p", one scan path of the Diesel2p mesoscope from the X galvo to the sample
  (lenses: `c.diesel2p_design`, optics.md). One input `field_mm`, the scan each way at the sample;
  `galvo_angle_deg` turns it into both galvos' angle (a fitted cubic, held to the trace by `test_diesel2p`).
  The galvos are catalogue parts with their own labels ("X galvo"). No stop: a scanner's mirror cannot be one.
- `c.twinkle` (#606): `KIND` "twinkle", the excitation path of the Twinkle two-photon microscope, from its two
  scanners to the sample, Gaussian at 920 nm. Distances from the authors' Zemax file, lenses from
  the paper, the Nikon from its patent (the module's docstring says which source each number has, and
  where they differ). Inputs `scan_deg`, `beam_mm` (1/e^2) and `scanner_gap_mm`, the scanners' midpoint
  to the scan lens: 66.1 mm in the file, `CONJUGATE_SCANNER_GAP_MM` for the scanners to be imaged on
  the back aperture. `VALIDATION` names its page in the evaluation repository. No stop: the
  objective's would be filled whatever the beam's width (`InstrumentKind.beam_diameter_mm`).
- `c.hubble` (#422): `KIND` "hubble", the 2.4 m f/24 Ritchey-Chretien. One input `mirror`
  (`c.hubble_design.MIRRORS`: `original` as flown, `corrected`; default original). `build` =
  `design(inputs).elements()` (`c.hubble_design`, cached): the secondary's baffle (round, 33 % of D,
  no vanes), the primary's 0.6 m hole (#466: obstruction, then a set aperture where the light goes
  back through it, as the SCT), the primary (the stop, `stop_index` 2, 2400 mm, conic as `mirror`),
  the secondary (281 mm), unfolded; `focus_behind_mm` from the hole's aperture to the wavefront's
  best focus. Results:
  f, N, D, focus behind primary, obstruction %, RMS wavefront (nm), Airy radius; `summary`,
  `prescription_rows`, `source_text` (the dialog's). No COSTAR, no atmosphere, no spider (width not
  in the sources). `inputs_in_dialog`: `g.telescope_dialogs.TelescopeDialog`. Raised for it: a
  mirror may be 3000 mm (`c.fold_mirrors.SIZE_RANGE_MM`), a stop 2000 mm in radius can be filled
  (`c.stop_aiming.MAX_AIMED_BEAM_RADIUS_MM`). Physics tests in `test_hubble` (EFL and f/24, the
  obstruction, the as-built RMS wavefront against the Allen report's 0.4 wave / 253 nm, encircled
  energy at 0.1", corrected Strehl > 0.95, a 25 mm Plössl 2304x).
- `c.eyepieces` (#419, stage 1: core): the eyepiece every telescope kind shares. `with_eyepiece(KIND,
  focus_problem)` wraps a telescope kind (it needs `InstrumentKind.telescope_optics` -> `TelescopeOptics`
  f and D, `stop_index`, `focus_behind_mm`); `newtonian`, `refractor`, `sct` end in it. Adds the inputs
  `eyepiece` (`none`, `plossl`, `kellner`, `erfle`: `FORMS`), `eyepiece_focal_length_mm` (2-60),
  `eyepiece_view` (`eyepiece` afocal, image plane at the exit pupil / `eye`: an ideal 17 mm lens at the
  exit pupil, its pupil the exit pupil up to 7 mm, retina 17 mm behind) and, for a kind with no `barrel`
  input of its own, `eyepiece_barrel`; all `may_be_absent` (old files: none = focal plane, `view_of`).
  `make_eyepiece(form, f)` (cached; `Eyepiece`: lens, eye relief, front focal distance, apparent field,
  field stop 2 f tan(half field)) scales lens-vault's generic form (`l.other.generic_eyepieces`:
  radii, thicknesses, apertures, eye relief by f / f_form; one `PlacedLens`, telescope side first, not a
  catalogue part). Placed with its front focal point on the telescope's d-line image (`focus_behind_mm`),
  so the output is collimated on the axis; the eye at the traced exit pupil (`compute_annotations`, the
  stop imaged by all behind it; build refused if it is not behind the eyepiece). The assembled
  elements are remembered per inputs (`lru_cache`); never on the drag path. Results: `eyepiece`,
  `magnification`, `true_field_deg` (field stop capped by the barrel), `exit_pupil_mm`, and warnings
  `exit_pupil_too_large` (> 7 mm), `field_stop_exceeds_barrel`, `glass_exceeds_barrel` (glass wider
  than the barrel's nominal diameter, `BARREL_DIAMETERS_MM`) and `lit_field_deg` (#458: the true field
  is wider than `TelescopeOptics.lit_field_mm`, the Newtonian's and SCT's illuminated field; the
  reported true field stays the eyepiece's). Helpers for the window: `entries(f)`,
  `entry_text` ("25 mm Plössl, 80×"), `STANDARD_FOCAL_LENGTHS_MM`. An SCT whose
  focus is inside the tube refuses an eyepiece (`sct.focus_problem`). `Bench` and MCP need nothing new:
  `add_instrument` / `set_instrument_inputs` take these inputs (`list_instrument_kinds` shows them).
  `visible_field_stop_mm`: the field seen (eyepiece's stop capped by the barrel's, or the barrel's).
- `c.telescope_fields` (#459): `set_telescope_fields`, called by `c.instruments` after placing or
  rebuilding a telescope kind: the fields become on axis + edge (`edge_field_deg`: half the visible
  field, capped by `lit_field_mm`), each at every wavelength the fields had; the user's fields are
  replaced. Object points, scanners, light guide: left alone. Tests `test_telescope_fields`.
- `c.plossl`: `make_plossl` (from one lens), `face_as_plossl`, `replace_plossl_pair`.
- `c.replacement`: replace a lens/run in place, anchored on rear PP.
- `c.gap_optimisation`: `optimise_gap` (collimate / focus) on a copy; with a phantom repeated until its cone is the one the gap lets through (`_settled_with_emitter`; the other searches keep the cone and say so, `emitter_points.held_cone_note`); a heavily cut beam is
  measured with a fitted pattern (`c.pupil_fit`, #193); `apply_optimisation`;
  `suggest_flip`. Slow path only. A gap that loses light has the finite `LOST_LIGHT_MERIT` (an
  infinite one made Brent's refinement warn "invalid value", #302).
- Several gaps at once, lenses fixed (#593 step 1; window: `g.gaps_window`). `c.design_request`: the form (`DesignRequest`:
  task, gaps, magnification, longest length, smallest gap) and `checked_request` (refusals; which gap can move is
  `gap_optimisation.check_can_optimise`). `c.design_check`: the full check (`check_design` -> `DesignCheck`: quality,
  `TargetResult`s, light, `glass_foci`); `blur_of_spots`, the one rule for "in focus" (autofocus's: RMS width, or
  across a line focus, under `FOCUS_SHRINK` of that at the last lens), for it and for each quick trial, by the rays its
  quality is measured by; and `best_of`, which alone decides what is better: the task, then the
  nearest to the other targets (`as_near`: within `NEAR` tolerances or `NEAR_SHARE` of the miss), then the best light.
  `c.gap_trials`: one quick trial (`GapTrials.evaluate`; rims seen through) -> `Trial`: residuals and, as smooth
  numbers, how far each limit is kept or broken (`Trial.place(Aims)`). `c.gap_descent` `descend`: numbers only,
  Gauss-Newton steps with the limits made linear, in groups (limits, task, targets). `c.first_order_gaps`: starting points
  that do the task and have the magnification to first order. `c.gap_search`: `optimise_gaps(OS, request, progress,
  stop)` -> `GapsOptimisation` (`changes`, `notes()`, `design`), `apply_optimised_gaps` (all or none). Its best ends are
  checked in full, and more designs if none does there what its quick trial said (`checked_in_full`).
- A lens swapped for a better one (#593 step 2). `c.lens_swap_request`: `LensSwapRequest` (only the lens is needed),
  `complete_request` (task read off the bench where safe, gaps beside the lens and the last, magnification now, default
  range of focal lengths), `swap_problem` (what is refused: assembly, return pass, cylinder, black box, objective, plate,
  and a lens that decides what light is sent: the stop, or in front of it, with fields that fill the stop).
  `c.lens_swap_first_order` `BenchFirstOrder`: each element as a 2 x 2 matrix measured with two rays, `solve` for
  thousands of lenses at once (starting gaps, least miss of the magnification, share of the lens the light needs).
  Cones of object points are aimed at the first lens, so their slopes change with the source gap (`turned_by`).
  `c.lens_swap_sieve` `QuickTrace`: real rays through every lens at its first-order gaps, about 1000 lenses in 1 to 12 s; it checks
  itself against RayCrafter's trace of the bench as it is and raises `QuickTraceUnavailable` (tilted plate, ideal lens, black
  box, cylinder): all lenses are then searched, a few of every kind first.
  `c.lens_swap` `find_better_lenses(OS, request, progress, stop, table)` -> `LensSwapResult` (`c.lens_swap_result`): present lens and turned
  round by the full gap search, then `c.lens_shapes` sifted, the `LEADERS` of the quick trace searched with one descent each,
  more for the best `SECOND_LOOK`, full search for the best; every candidate held to the light of the bench as it was (`_HeldTrials`), and with several gaps to the magnification asked for
  (`_LensSwap.requests`: within 0.02 % first, the whole tolerance only for a lens that cannot; `IN_HAND_PERCENT` kept free for the full check, else the best are refused). `c.lens_swap_bench` `put_lens` is the one function that puts a
  lens and its gaps on a bench: the listed figures are measured on what it makes, and `apply_lens_swap` uses it.
  `c.lens_swap_sifting` `LensSifting` (inherited by the search): which lenses are searched, and why the others are not.
  `c.lens_swap_limits`: the shared limits (`c.search_limits`, catalog.md; `LensSwapRequest` inherits `SearchLimits`) on any bench: the space is a stretch between
  two neighbouring elements of any kind (`free_space_gaps`; "before" / "behind" the lens swapped, "gap N" behind the Nth lens, "between", an element id),
  `space_problem` / `pulse_problem` refuse, `SpaceKept` is a limit in every trial (`GapTrials.short_of_space_mm`), in the solver's shortest gaps and in the quick trace.
  GDD: on the axis with no medium the lens's glass alone decides (`adds_up_on_axis`); else the leaders are measured. The present lens is kept, last, `keeps_limits` False.
  Datasheet objectives and ideal lenses count as 0 GDD: `gdd_not_counted` names them in `gdd_note`, notes, words and table.
- `c.design_form` (#593): what the window's form starts with: `likeliest_task`, `gap_choices` (names, and why one
  cannot move, from `check_can_optimise`), `design_now`, `starting_magnification` (the present one if the bench does
  the task by the full check, else any). Tests `test_design_form`.
- **The searches for lenses, as the window sees them** (#593; the window is `g.search_window`, gui.md). `c.search_report` is
  the whole interface: a search is a `Search` (`form`, `start(values)` -> `RunningSearch`: `progress`, `finish_now`,
  `cancel`, `report`; `design(key)` -> the `OS` to open; `curve(design)` -> `RunningCurve`) and hands back a `SearchReport`: one `Measure`, about ten
  `ReportedDesign` by `tie_group`, what stands `beside` them, `LensCount`, `Adjustment`, what was searched and left out,
  or `why_nothing`. `drawing_of(OS)` makes a design's drawing (`straight=True`, the searches for light: unfolded; `drawn_straight` redraws old saved ones; `c.folded_drawing`, turned so that the light ends to the
  right); `report_to_plain` for another process or a file. `ReportedDesign.curve` (`Curve`): the measure against the angle
  or the wavelength, for the figure beside a design: what the search knows, with the builds at each place
  (`AsBuilt.by_place`); `c.search_curve` works out the angles between with `compute_wavefront_vs_field`, in the worker,
  once a design is looked at. `ReportedDesign.doubt`: a bought lens traced past its maker's own file
  (`strehl_adapter.doubt_of`, `black_box_notes.past_vendor_field`): in the list, on the tile ("?"), beside the figure and in
  `left_out`; `also`: a lens it stands for too (`whitebox.one_of_each`). So a search needs only an adapter from its own result.
- `c.search_form`: what a form is made of (`SearchForm`, `Row`, `Box`; the words beside a value, what is wrong with it).
  `c.search_objective`: the largest angle from an objective's maker, magnification and field of view (`MAKERS`: each one's
  tube lens and where that is from; `largest_angle_deg`, `angle_rows`), and the back aperture from the NA. `Box.shown`,
  `Row.shown`: a box or row that only some values need. Tests `test_search_objective`.
  `c.search_scanners`: the scanner row of the three scan forms: every single scanner of the catalogue (a pair cannot be chosen), or one "not in this list",
  whose mirror's width is then asked for (`mirror_mm` -> request `mirror_width_mm`, the same number as `face_width_mm` of a listed one: it cuts a
  Gaussian beam, and `found_on_bench.with_scanner` makes the plain mirror that wide); `scanner_problem` (too narrow, no room); the scan
  angle follows the scanner's limit (`angle_within_reach`). Tests `test_search_scanners`.
  `c.search_forms`: the forms (`tube_lens_form` ... `onto_detector_form`) and the rows all share (makers, coatings, a
  space to keep free, pulses: `c.search_limits`). `wavelengths_of`: five over the form's range; `Box.follows`: a limit that
  follows other values until it is typed. `Row.held`: how strictly a number is held to (`HELD`; a test asks it of every form). `c.search_sketch`: the drawing beside a form, ideal lenses with
  the values in it (`Sketch`, `ray_through`); a scan lens as 2 to 5 thin lenses that ARE telecentric (`telecentric_lenses`, for every value of the form),
  a tube lens as close ones of the focal length asked for; f is a name over them (`SketchName`), never a length; onto a detector it is made from the search's scene (`collection_adapter.sketch_of`). Tests `test_search_forms`. Times (`TUBE_MINUTES` ...) are measured ones only, from a fast computer to a slower one; a choice never timed says "much longer" (`NOT_TIMED`). A quantity in two searches has one name, sign and unit: constants `BEAM_DIAMETER`, `BACK_APERTURE`, angles `EITHER_SIDE`. The minutes are those with coatings for the colours: `time_words(..., any_coating)`. No "either way" in user text (a test reads the source).
- A detector of the user's own (#593): `Detector.housing` (`DetectorHousing`, `HousingOpening` in `c.state_elements`) and
  `label`, only where `part_number` is None; `c.detector_parts` `part_of` gives a `DetectorPart` for it as for a named one, so
  all that counts, warns or draws a housing takes both (ask `detector.part_number is None` where a part number is meant).
  `own_detector`, `own_plain`, `housing_from_plain`, `check_housing`; `state.detector_from_dict`. In a form: the `HOUSING` box
  opens `g.housing_dialog` (section to scale and a box for each size); its key (`own`) is also the choice of the box before it;
  it follows a maker's detector and keeps the sizes once "Custom detector" is chosen. `DetectorChoice.own` takes it to the
  search. Renamed in the detector's menu on the bench. Tests `test_own_housing`.
- **Ten rules for every search's form and result** (#593; build each once, as a shared row or a
  shared part of the result, and go through them before a search joins):
  1. A microscopist's words that name the thing on the table ("back aperture diameter", not "width of the light").
  2. Ask nothing the user may not know or care about: such a row has "any", and the search says what it chose and how
     far one may move from it. Offer to work out what needs optics (an angle) from what people know.
  3. Every number says how strictly it is held to: exactly, at most, at least, within so much.
  4. A wavelength range, from and to; one wavelength only on purpose, and its consequence is said.
  5. The drawing shows what is searched, from the same scene: every lens place, cube and housing.
  6. A limit follows what it depends on until the user types one, and what is already used up is shown.
  7. The design's own figure first, with where it is taken, then "0.61 in practice"
     (`design_figures`, `practice_words` of `c.search_report`: the only words for it, in few words in a narrow place). Never the worst alone.
     The light onto a detector and a swapped lens are not toleranced: their explanation says so. The bench opens at
     the colour the figures are for (`strehl_adapter.Reporter._as_opened`), so that it shows the same ones.
  8. A plain way back to the first page from everywhere.
  9. Start values are the usual case, and a part that is not in the list can be given by hand.
  10. Numbers that change live stay in their places.
- **Joining a search to the window**: an adapter module with `joined_form()` (its `SearchForm`; `without_rows` takes out
  what the search has no choice for) and `run(values, news, stop)` -> `SearchResult` (the report, and each design's OS by
  its key). `c.search_adapter`: what adapters share (`part_of`, `air_lengths`, `tie_groups` from the search's own `rank`,
  `Teller`: progress as stages and shares of the time, measured on real searches). `c.strehl_adapter`: what those with a
  `FoundDesign` share (`Steps`: the engine's `StepShares` and sentences to stages; `Reporter`: designs, limits, advice, lens
  counts, why nothing). `c.tube_lens_adapter`, `c.scan_lens_adapter`, `c.scan_relay_adapter`, `c.expander_adapter`, `c.collection_adapter`,
  `c.lens_swap_adapter`. The detector search has three forms (#616): a light guide's (`joined_form`, `ONTO_DETECTOR`, "Fibre collection system") and that of the tissue phantom and
  objective on the bench (`joined_phantom_form(now)`, `PHANTOM_PATH`), which `c.collection_bench_form` `phantom_form` makes from the first, and the same light into a light guide
  (`joined_into_guide_form(now)`, `PHANTOM_INTO_GUIDE`); `is_phantom(values)` and `is_into_guide(values)` tell them
  apart. Those of the phantom ask the bench each time, `PhantomSearch` sends it along, and `SearchWindow.changeEvent` looks again when the user comes back. `SearchForm.missing`: what the
  bench lacks, for a greyed card. `SearchForm.family` (`Family`): searches that share a card and have a drop-down on top of their forms (the two relays, `RELAYS`; the phantom's two, `PATHS`); it is no value.
  A search saved while one form had both sources is read as that of its source (`saved_searches._saved_from`). Name the adapter in `lens_search_worker.RUN` and `lens_search_jobs.joined_searches` (scripting.md)
  and it is in the window. They map the engine's progress by how its sentences begin: `test_search_adapters` fails if a
  stage is never told. What a search does not work out is left out of the report, never filled in.
- Scan lens and tube lens together in the window (#593): `c.scan_relay_form` (between mirrors `enlarged_words`, `width_outlook` say whether it enlarges the beam or is 1:1, which symmetric relays and a scan lens bought twice need; the scan angle and how much wider the laser is made
  follow from the objective, its field and its back aperture; `three_wavelengths`, not five: each costs minutes),
  `c.scan_relay_adapter` (`Reporter.set_parallel`, `shown_as`: drawn up to the back aperture, as the ideal lens behind it only stands
  for the objective, and no places "in the image"). At 1:1 the best symmetric relay is one of the designs, marked by its `title` (`SYMMETRIC_KEY` beside them is only in past searches). Beside the designs: at 1:1 the best scan lens bought twice, always two Plössl pairs (#608), `apart` and the first pair to buy, with how much of
  the back aperture it fills. Those in `LIST_ONLY_KEYS` have no tile in the strip (`CountStrip`), which has no room, and are named in their row of the list instead (`two_lines`). The same code makes a second form, on the same card, *Relay one scan mirror onto the next* (`MIRROR_RELAY`;
  `scan_and_tube_form(to_mirror=True)`, `joined_form(to_mirror=True)`): the beam's width on that mirror in place of the objective's
  rows; no text of it may speak of an objective (a test looks). `run` is one for both: the values say which (`onto_mirror`: only
  that form has `next_mm`; values from when one form did both have `goes_to`). Tests `test_scan_relay_adapter`.
- The search for a better lens in the window (#593): begins with the bench, so it is not on the first page but in the lens's
  menu (`g.search_actions` `show_better_lens` -> `SearchWindow.offer`). `c.better_lens_form`: the form, made for the bench;
  its rows for free space (`SPACE_PLACES`) and pulses go to the request as in the other forms (`request_limits`).
  `c.lens_swap_adapter`: `joined_form(OS, index)`, `run(values, news, stop, OS)`, `swapped_bench` (the design on the bench as
  it is by then: refused once its fingerprint is neither the searched one nor one of the designs found). `lens_search_worker.RUN_ON_BENCH`,
  `lens_search_jobs.BetterLensSearch`. Its figure is the spot or the angle, never Strehl, and has no range, so rules 2, 4 and 7
  do not all apply. `BestSoFar` has `flipped` and `changes` so that the best so far can be drawn. Tests `test_lens_swap_adapter`.
- **Light from a finite distance** (#618): one card (`source_forms.FINITE`), two forms (`collimator_form`, `imaging_form`).
  *Collimate a source*: the tube lens search with the light turned round (`c.collimator_adapter`): f = beam width / (2 NA), found and
  built as a lens that focuses onto the source, since a wavefront error is the same both ways. `turned` turns what is said of a design,
  `c.turned_design` `collimating` its bench, `to_judge` what its simulated builds are made of (source really off its place, ideal lens behind; as the comparison page judges it), `adjustments_turned` the advice; so whatever counts parts or gaps must go through them. A source wider than
  `is_wide` allows is judged by `parallel_share` (the source's own spread over the whole spread), with no simulated builds. `find_collimators(CollimatorRequest)` (`c.collimator_request`): for scripts and agents.
  `TubeLensRequest.fixed_na`: the source's NA is what is fixed, so a design (or one's own) of another focal length is measured with its own
  beam, 2 f NA (`tube_lens_search._light_at`), never the one asked for.
  *Image an object*: `c.imaging_request` (`ImagingRequest`, `checked_imaging`), `c.imaging_task` (`ImagingTask`: for each pair and gap the
  object's distance follows from the magnification; `GAP_SHARES`, `refined`), `c.imaging_search` (`find_imaging_lenses`, `imaging_light`,
  `with_object_points`), `c.imaging_adapter`. Its fast light is `fast_trace.PointLight` (object points in place of angles). The magnification is held to
  first order; `edge_magnification` is that of the whole object, distorted. Above 1x the focus is set by moving the object (`advice_for_object`). Up to three lenses: `c.imaging_triples` `grown_triples` adds a third to the best pairs, then exchanges each lens for every other (all
  triples are too many; a test compares it with every triple of a small table). Tests `test_finite_source_searches`.
- **The user's own designs beside those found** (#609). `c.own_design`: `own_lenses(bench)` -> `OwnLenses` (the lenses, windows and, asked for,
  cage cubes, where they stand; `mirror_mm`, `onward_mm`: how far scanner, stop or objective stood in front, back aperture or next mirror
  behind; None where the bench does not say, then the form's distance with a note; beams that start on the first lens say nothing);
  `in_light`: with a search's light. Refused (ValueError for the user): return pass, no lens, ideal lens, curved or scan mirror between lenses.
  A sealed part is one of `OwnLenses.parts` (`groups`: its lenses) and stays an instrument on the judged bench, so its Focus or Power is there (#639).
  Windows are parts but no lenses (`has_power`): the gap that is set and the count of two lenses ignore them. A flat mirror behind is a fold, not
  the objective; only a mirror relay with no scan mirror behind takes it as the next mirror (`next_mirror_mm`). Light that leaves parallel has no
  focus (`focusing.comes_to_a_focus`; `focus_z` alone gives a plane for it).
  `c.own_design_judged`: tube lens, scan lens, expander, relay by the searches' own functions (`finished`: same builds and seeds, advice,
  versions for the bench). Only the focus is set, or the one gap for parallel light, a relay's only if > 1.5 mm off. Scan lens = the
  lenses in front of the last focus between them. `c.own_design_collected`: `collection_judged` (`own_lenses(with_cubes=True)`; without a
  detector the last gap is set), `swap_judged` (whole bench in the light of the bench the search began with).
  `c.own_design_phantom` `path_judged`: a bench with a phantom and an objective, in the phantom searches. Nothing is rebuilt or refused for
  how it is made: the search's `figure_rays` go through the bench itself (`collection._behind_objective`), in clear apertures, on the search's detector
  (where most light arrives if the bench has none; a housing that does not fit is said). Tests in `test_collection_phantom`.
  `c.own_design_adapter.judge(search, values, bench, start)` -> `OwnResult`: one entry for every form; a new form needs a line there.
  Relay between scan mirrors only (#631): a relay of OAPs, `c.own_design_parabolas` (`relay_parabolas`: which, between the two scanners;
  `turned_to_scan`: turned about the axis until its bench's scan is along y, the one direction the searches judge). Its builds are judged at
  `LINE_POINTS` (`along_y` of `field_grid`, `quick_builds`, `as_built`, `relay_advice`), as an OAP relay is waves off across its scan. Tests `test_own_design_parabolas`.
  Coarse and fine alignment (#642): `_judge_relay` takes both angles from the user's bench; `c.tube_lens_search._add_as_built` makes the same builds again
  with the fine one (`AsBuilt.fine`); `c.strehl_adapter._alignment_facts` shows both. The design is ranked by the coarse one.
  Kind `OWN`, in `SearchReport.own`: in no ranking, tie, lens count or advice. Main check (`test_own_design`): a found design added as one's own gets
  the same figures. Always judged after the search, by a job of its own (`ct.lens_search_jobs.WorkerJudge`, worker key `judge`): one way for
  designs added during, afterwards and to a past search. `WorkerSearch.own_keys`: which of `benches` are the user's.
- **Past searches** (#593): each search that ends is saved (`c.saved_searches`: a compressed JSON file of about 30 kB in
  `~/.raycrafter/searches`, or `RAYCRAFTER_SAVED_SEARCHES`; two lines, first what the list shows, then report, designs and
  bench; at most 50) and offered in place of a new one **only if nothing differs** (`SavedSearch.answers`): the question
  (`question_of`: form, values, bench) and the program (`c.build_fingerprint` `MadeWith`: version, all code a search uses,
  catalogues). So a new adapter must: name the bench in `Search.starting_bench(values)` if it reads **anything** of it; read no value that
  its form hides, unless it begins with the bench; keep to seeded draws and no time limit. Code from outside `SEARCH_CODE` that a search
  comes to import fails a test. `ct.past_searches` `PastSearches` joins the two to the searches; the list is
  `g.past_searches_page`; words `c.past_search_words`. Agents read them with `get_open_search_results(include_past=True)` (scripting.md).
- `c.design_fingerprint` `whole_fingerprint(OS)`: everything on the bench but the ids. `design_fingerprint(OS)`: the same for designs that send the light the same way
  (`OS.optics_alone`, without colours, locks, assemblies and ids). `apply_optimised_gaps` refuses a result whose
  `design` is not the bench's. A new state field counts unless it is left out in one of these two.
- `c.focusing`: where the IP belongs. Moved by hand: `image_z_within_limits` (side view and
  Focus rays drags; `behind_last_element_z` the nearest) and `set_image_z` (OM, MCP: refuses a
  locked image gap or a z not behind the last element, `may_hold_image`, the limit of `focus_z` too). `focus_z` (the IP only, as "Lock focus" uses): a real
  focus; else for a collimated output `collimated_image_z` (scanners turning 2+ angles: the first
  scanner's image, `scanner_image_z`, #388; one beam angle: just behind the
  last element; else `source_image_z`); else refused. `autofocus` also puts SP on the first
  lens where `source_may_go_to_first_lens` (never with scanners: the lens may be behind one).
  `gap_optimisation.apply_optimisation` does the same
  after collimating the system (#57). Its tests `real_focus_z` and `is_collimated` are also
  those of `c.availability` (analyses.md), and `real_focus_z` also of rays through focus and the
  focal shift. A real focus: behind the last lens, within 3000 mm of it, or further only as a real cone faster than f/100
  (`focus_is_near_enough`: the Hubble, #422; an eyepiece's output is not),
  collimated or not, and narrower than `FOCUS_SHRINK` of the light at the lens (#167).
  A collimated output whose SP (or, while scanners turn the beams, first scanning mirror) has no
  real image refuses with `no_source_image_error`: a `SourceOffFocusError` (a `ValueError`; the
  GUI offers the cure) naming the SP or front scanner, its distance from the first lens unit's F
  and where the beams cross with it on F, only when that is a real image; else the plain message
  (#279, #501).
  Criterion at a real focus: `FOCUS_ON_SPOT` (default) or `FOCUS_ON_WAVEFRONT`
  (`PupilWave.best_focus_offset_mm` over the RMS wavefront's own `nodes`, traced with `quadrature=True` as the window's RMS is, #275; closed form for plane waves; repeated from the new plane,
  at most `WAVEFRONT_FOCUS_STEPS`, because the exit pupil's sphere moves with it, #199; started from the spot focus, not the image plane's place, which for a high-NA lens drifted ~170 mm away, #321). `OM.focus_criterion` = the window's choice
  (Focus button, "Lock focus"); not in OS, not saved. `Bench`/agents pass `criterion`, default spot.
- `c.focal_links`: planes beside a lens or asm against its focal points (#57): `focal_links`
  (SP, apertures, IP), `gap_notes` (what SV's gap labels add), `planes_matter` (when "close but
  off" is worth saying), `FocusWatch` (a lens change took a plane off), `put_back_on_focus`
  (makes room for an aperture off either end: shifts the whole design, or moves the IP back).
  `put_source_on_focus` (#279; `source_link`, `source_noun`, `put_source_on_focus_text` = the
  action's words, None when nothing to do): SP onto the first unit's F, SP only; refused for a
  locked source gap or an F in front of the axis start. With a tissue phantom it is the emitter that goes on F
  (`_put_emitter_on_focus`; plane name "Emitter"): where the smallest spot of its unscattered rays looks to be
  (`key_planes.light_looks_from_z_mm`, also the snap plane), so that autofocus agrees; the tissue moves, with its coverslip.
  With a curved mirror in front of every lens there is neither link: the first lens's F says nothing then.
  With the first scanning mirror in front of every lens and curved mirror (#501) there is a
  SCANNER link instead of the SOURCE one, and the same action moves the scanner
  (`_move_scanner_onto`, by `key_planes.move_to`: its locked block goes along; refused if a
  locked gap or assembly joins it to the lens). A mirror's place is its face's z (as snapping);
  a close-coupled pair's is its midpoint, or either mirror if that one is on F.
  Before a black-box scan lens the scanner's target is its scan plane, not F, at every wavelength
  (#529; `_scanner_target`, `FocalLink.is_scan_plane`; words from `short_name` / `target_name`,
  never "F"; `FocusWatch.was_on` names what a plane was on).
  Focal distances are cached per lens: cheap on every drag step.
- `c.history`: `UndoHistory` of whole-OS deep copies, each with a tag (OM: the chosen named
  design, so undo gives it back); `same_design` ignores selected fld and compares what is
  kept by element id (fast scanner, tolerances) by element index, as the file does
  (`scanners.fast_scanner_index`, `tolerances_to_file`): ids are new on every load.
- `c.named_designs`: `NamedDesign` (name, note, bench copy); add/update/edit/remove, choosing one
  (`design_for_bench`), `matching_design`, which to show after deleting one
  (`design_to_show_after_deleting`; `OM.delete_named_design`, the window; `remove_named_design`
  keeps the bench, scripts and agents). Held by OM beside the bench (`OM.named_designs`), not
  in OS. The one on the bench (`OM.current_design`) takes its changes only when left or saved
  (`keep_bench`); a comparison reads `OM.designs_as_shown` (`with_bench`) (#81).
  Switching alone is no unsaved change (`only_switched`), unless the saved bench was no design's.
- `c.examples`: built-in example designs; those with a laser have a Gaussian beam (`EXAMPLES`: beam expanders, telescope, scan relay,
  `parabolic_scan_engine` (the paper's PSE by hand, #453: 2 x MPD249-P01, RFL 101.6 mm, the catalogue's nearest to the paper's 100, between two plain 7 mm scanning mirrors on the foci; the PSE of Holdsworth et al. 2011, doi 10.1117/12.903430) and `parabolic_scan_engine_catalogue` (the same with a QS7X-AG and a QS7Y-AG, the QS7Y-AG to -y, and in place of the aperture a scan lens, Edmund 49390 flipped, F on the second galvo, the back aperture, image at its focus; both are built from `c.parabolic_scan_engine`; Help lists only the latter, "… from catalogue parts", as the paper's is in the Instruments menu; `_catalogue_lens` takes a vendor), `galvo_pair_scan_tube_catalogue` (GVS002, AC508-100-A, ACT508-300-A flipped, back aperture; lenses placed by `_put_lens_on_plane`: focal point on a key plane) and `relay_4f_galvos_catalogue` (QS7X-AG, AC254-075-A, AC508-150-A flipped, QS10Y-AG: the lens relay by hand), `basic_microscope`, `phantom_relay` and `light_guide_relay`: a 4f relay of ideal lenses with
  the Zinter phantom or a fibre, `_relay_4f`), `cooke_triplet` and `reverse_telephoto` (Optiland's
  own sample lenses, `optiland.samples.objectives`, unchanged, as in its gallery; `_optiland_sample`
  imports them by `c.optiland_json.import_optic`, names the lenses, sizes each `LENS_SIZE_MARGIN`
  wider than its rays; the reverse telephoto is scaled from Optiland's f = 2 mm to 50 mm, Rob
  261222, and its stop in air is dropped by the import; the Cooke triplet is doubled to f = 100 mm), parts on the
  bench with no teaching text. Help's submenus and what each opens with are `EXAMPLE_MENUS` and `OpeningView`
  (`show_opening_view` applies it); `scan_relay` and `phantom_relay` are in no menu (`UNLISTED_EXAMPLES`: `new_design(example=)` still has them). The Cousa
  example scans with a GVS002 pair, so its elements are two mirrors, then the lenses.
  `light_sheet_tunable_lens` (Fahrbach et al. 2013, doi 10.1364/OE.21.021010), **traced backwards**, camera = SP, sample = IP
  (Rob: from the sample, tuning it looked like having to move the camera): a 4f relay of two AC254-100-A, in its middle the custom ETL
  then an LC1582-A; an ideal tube lens, back aperture (the stop, filled) and 10x/0.3 W. The IP, with "Lock focus" on
  (`OpeningView.lock_focus`), is the plane the camera sees: 0.17 mm nearer the objective per dioptre. The membrane is on the
  image of the objective's back focal plane as the offset lens shifts it, so the magnification (8.8; the paper's 9.0) stays within
  1 % over the ETL's range. "Light delivered" (6 %) means nothing here: of what the first achromat takes from the camera.
  The next design switches the lock off again (`MW.lock_focus_set_by_example`). The paper gives no spacings, tube lens or order of the two: those are ours.
  `laser_power_control`: linear light, a half-wave plate 22.5 degrees off it, a polarising cube, the card.
  Collimating gaps are solved when built, then locked.

## Who calls the bench
- GUI: MW and its helpers call OM directly, then `MW.request_update()`.
- Scripts and MCP: `raycrafter.api.Bench` -> `ct.tools.DesignTools` -> OM. Connected Bench / MCP
  -> agent link -> the window's OM on the Qt thread. So GUI and scripts share the rules.

## How to add a bench edit
1. Function of an OS in the owning `c.<topic>` (new module if none fits); raise `ValueError`
   with a user-readable reason if refused. Docstring holds the rules.
2. One-line OM wrapper whose docstring names that function.
3. GUI: menu entry or tool (gui.md); show `ValueError` in the status bar.
4. `DesignTools` method + `Bench` method or `*_methods` mixin (scripting.md).
5. Unit test of the rule + a GUI test in the matching `tests/test_integration/gui/` file.
6. New OS field or component: README "Checklist: adding something to a design" (project file,
   `state_from_dict`, window, scripts, report). Undo needs nothing (snapshots).

## How to add a scanner part (#451)
1. The part goes in the scanner catalogue (catalog.md "How to add a scanner"): `scripts/measure_scanners.py`
   writes its outlines, pivot depths, `turn_deg` and `travel_sign`; `make_catalogs.py --scanners`.
2. Nothing else: `scanner_parts` reads the entry. Add the part to `CAD_MIRRORS` in `test_scanner_parts`
   if it is a pair (its origin, shaft `u` and normal `n` per mirror, which `measure_scanners.py` has in
   `mirror["_origin"]`, `["_u"]`, `["_normal"]`) so that its plates are fitted to the CAD's.
3. A part whose geometry the rules do not hold (not 45 degrees at rest, shafts not at 90 degrees) needs
   `scanner_parts` changed, not worked round.

## How to add an instrument kind (#377)
1. A Qt-free module `c.<kind>` with `KIND = InstrumentKind(...)`: inputs (`InputSpec`), `build`
   (elements in axis order, front at z = 0; raise `ValueError` for inputs that make no instrument),
   `results`. Add it to `c.instruments.KINDS`. `name` is saved in files: never rename it.
2. Physics test against a known value (`test_instruments` has the relay's).
3. Nothing else: the Instruments menu, its dialog and page, `Bench`/MCP and the report read `KINDS`.
   A kind with more than `g.instrument_settings.MAX_INPUTS_ON_BAR` inputs has them in the dialog
   ("Inputs…" on its page). A new input type beyond number and choice needs
   `g.instrument_settings.input_box` and `InputSpec.checked`.
4. A telescope: set `telescope_optics`, then wrap the kind: `KIND = eyepieces.with_eyepiece(InstrumentKind(...))`.
   Optional: `inputs_in_dialog=True` (inputs behind "Inputs…" even if few; the refractor's dialog
   shows its design), `is_telescope=True` (shows the "Stars" and "Star test" tabs), `stop_index` (the element to make the stop, filled), `focus_behind_mm` (an image of its
   own: the IP is put there), `InputSpec.minimum_text`.

## Rules and pitfalls
- Scanner parts (#451): rigid hardware. A tagged mirror's outline and a pair's second `turn_deg` are
  derived, not free: `scanner_parts.resync_parts` (run by `scanners.sync_fields`, `set_mirror` of a
  tagged mirror, `moving.move_element` when the order changed, file load) recomputes them from the part,
  the first mirror's `turn_deg` (the unit's rotation; user-free) and the number of mirrors in front
  (`fold_path`'s axes after a mirror are mirror images), leaving right values alone (2 us per call).
  Editing a pair's second `turn_deg` is refused; a single's turn is free. A pair is a pair only while
  its mirrors are neighbours in one assembly: always ask `scanners.pair_partner`, never `assembly_id`
  (a lone mirror may be in a scan engine's assembly). A split pair's mirrors, and one mirror placed
  alone (`make_scanner/place_scanner/insert_scanner(mirror_index=)`, #487; label "<part> mirror 1/2",
  default rotation 90), are single scanners with free turns (outline still per mirror from the part).
  Rule (b) of `automatic_fast_number`, `scanner_planes`' midpoint, `_pair_anchors` and the rated-beam
  warning's "first mirror stands for the pair" all ask it, as do the GUI's Orientation and split entry. New edit paths that reorder
  or add mirrors must reach `sync_fields`.
  A pair's gap is `pivot_spacing - (depth1 + depth2) cos 45` (not `face_spacing_mm`: the straight
  distance between the face points). Splitting a pair's assembly keeps the tags and names.
  **One wavelength, cheapest pattern, rated beam** (Rob 261220): with scanners the fields have one
  wavelength (`scanners.keep_first_wavelength`, run by `sync_fields`: a new scanner keeps the first;
  `fields.set_wavelengths` refuses several, `scanners.check_one_wavelength`; `switch_light_to_beams` ends with
  one); when the bench goes from no scanners to some, `scanners.start_scanning` (placement and
  `set_scan`) makes the beams Gaussian (Rob 261224; the shipped examples set uniform again) and sets `ScanPattern.LINES_AND_CORNERS`, also `OpticalState`'s default and a file's missing key;
  `scanner_parts.rated_beam_mm(state)` is the smallest `passing_beam_mm` of the catalogue scanners the beam meets
  before any power (also what `fit_beams_to_scanners` uses); the window caps the width there. `passing_beam_mm(part,
  mirror_index, max_angles_deg)` (Rob 261221: realistic for the scan set, no margin): the part alone on a probe bench,
  grid of each mirror's ends and centre, `analysis.trace_ray_bundles` with the rim, bisection to 0.05 mm, floored to
  0.1 mm; a beam wider than the 1st face never passes (`face_window`, #507); lru-cached (20-70 ms a miss: only when a scan range changes). The catalogue's `max_beam_diameter_mm` is the
  maker's statement, shown nowhere and used by nothing on the bench.
  **The fast axis** (Rob 261220): fast/slow is not a per-mirror property (only inside a close-coupled pair
  is it meaningful, and there the first, smaller mirror is fast). The design has one fast axis, the
  scanner sweeps and "against scan angle" plots turn: `OS.fast_scanner_id` (an `element_id`, None =
  automatic; a gone or non-scanning mirror falls back to automatic; file key `fast_scanner` = its
  element index), else `scanners.automatic_fast_number`: (a) the first resonant scanner, (b) the first
  mirror of the first close-coupled pair, (c) a galvo whose face area is at most
  `MUCH_SMALLER_AREA_RATIO` (0.8) of the next smallest's, (d) the first scanning mirror. `slow_number` =
  the first scanner on the path that is not the fast one (the 2D grids' second axis). Scanners are
  x and y in fld names and plots where that tells them apart, else named by element name (`c.field_names`, optics.md); get_design's `fast_scanner` is an element name.
- Instruments (#377, Rob 261215): their elements change only through their inputs. OM methods that
  can change elements carry `keeps_instruments` (`c.model_guards`): with an instrument on the bench they
  deep-copy OS (~0.3 ms), run, and put it back in place (the same OS object) with a `ValueError`
  if `instruments.edit_problem` objects (the elements compared relative to the first; z, names, stop/back-aperture marks and the
  gap behind are free). A new OM method that edits elements needs the decorator, or a place with
  its reason in `test_instruments.UNGUARDED_METHODS` (the test fails until it has one). The OM
  methods that add, rebuild, detach or remove an instrument carry `edits_instruments` instead
  (joins the gap media, refuses a mirror left between two). Moving the whole
  instrument is allowed; a rebuild keeps its front, moves what is behind by its change in length,
  and hands ids, names and marks on by position; an EP inside it keeps its fraction of the length. Opening a file does not rebuild.
- Every element has an `element_id` (`c.state.new_element_id`): not compared, not saved in
  files, kept by moves, flips, undo and the link. Core functions take indices;
  `OS.element_index` turns an index or id into one at the edge (agent tools, `Bench`). A new
  edit that copies an element decides which copy keeps the id: a replacement takes the old
  one's (`c.replacement`), added copies get new ones (`c.plossl`, `UserPart.elements_at`;
  `c.placement` renews any id already taken).
- A gap's medium travels like its lock: any new edit that reorders, adds or copies elements must
  keep each gap's `medium_after` (`c.media` docstring). A medium changes only at a surface: an
  open aperture never separates two media.
- `OS.elements` mixes lenses, apertures and fold mirrors: index code works on elements; code that needs optics
  of a lens uses `OS.lenses` or `isinstance(e, PlacedLens)`.
- "First lens" and "first element" differ. Source gap, object-point aiming and object distance
  use the first *lens* (`first_lens_z`); OL's z origin uses the first *surface*
  (`first_surface_z`).
- Every edit that can move the first lens or put something in front of the SP checks
  `placement.source_plane_problem` (on a copy first) and refuses.
- A curved mirror (#373) is at normal incidence and round only (tilted waits for #365's
  two-section paraxial trace; rectangular is not offered, Rob #442). It focuses: not a thin insert (placed as a paraxial lens is), it is
  in `OS.focusing_elements` (so a mirror alone is a design to analyse, and the first one keeps the
  source gap), may be the stop (`c.stop.stop_radius_mm`: its half diameter; an OAP's is a disc across the path at P,
  `c.off_axis_parabola.stop_radius_mm`, #406: a collimating one's is the smallest disc about the
  axis holding the rim seen from the focus, so the whole face is lit but ~28% of an on-axis point's
  rays are cut by the rim and the "set by stop" NA describes the disc; it assumes light from the
  focus, a focusing OAP's from infinity), never the back aperture (Rob, #385: never needed;
  `c.back_aperture.back_aperture_problem`). Made flat it loses the stop
  (`fold_mirrors.set_mirror`; old files: `project_file._drop_fold_mirror_stop`). Its
  `clear_radius_mm` (centred) is its half diameter, for footprints. Code that skips mirrors
  because they "bend nothing" must use `is_fold_mirror`.
  Its face keeps its neighbours clear (#384): `c.gaps.facing_surface` gives it the real face in
  front and its unfolded mirror image behind, so a concave one needs its rim sag on both sides
  (an OAP, tilted, is kept clear of nothing). The gaps either side hold one medium (#382,
  `c.media`). It is never turned round, alone or in an assembly
  (`c.assemblies.curved_mirror_turn_reason`, #383).
- A fold mirror is a "thin insert" (`c.state.is_thin_insert`) as an aperture is: the rules for
  placing, locked gaps and deleting test that, not `PlacedAperture`. It is never the stop or the
  back aperture, and an assembly holding one cannot be flipped. Its face reaches in front of and
  behind its z; nothing keeps it clear of its neighbours. `OS.last_back_z_ignoring_mirrors` and
  `first_surface_z_ignoring_mirrors` are what analyses use to see the lenses (analyses.md).
- An obstruction (#374) is a thin insert like a fold mirror: never the stop or the back aperture
  (`c.stop`, `c.back_aperture`, `c.project_file._check_stop` refuse), it bends nothing
  (`c.state.bends_nothing`, so `last_back_z_ignoring_mirrors` and `first_surface_z_ignoring_mirrors`
  skip it), the gaps either side hold one medium (`c.media._joins_gaps`), turning an assembly
  round mirrors it in x (`c.assemblies._mirror`). One that blocks nothing (`blocks_nothing`) has
  no OL surface, so it cannot change a result.
- The detector is not an element: it lives on the IP, blocks nothing (a named one's housing cuts only the light counted on it) and is not in OL or ZMX.
- The back aperture is a mark like the stop: replacing the lens passes it on, a Plossl keeps it
  on its first lens, it changes no optics (left out of `modified_since_import`), not in ZMX. It
  may be an open aperture (a plane with no light blocked): it then has no size
  (`c.back_aperture.has_no_size`) and every view draws it as a plane of fixed height.
- A stop aperture is never open. Replacing the stop lens passes the role on. With no stop (cleared
  or deleted) `OS.fields_fill_stop` is off too.
- An open aperture has no OL surface (`surface_count` 0), so it cannot change a result.
- A block of apertures alone is "loose": lenses never swap with or push it (`c.moving`). Only a
  single aperture with no locked gap beside it enters locked gaps (dragged or placed); once
  there, it is in a block and a drag moves the block, as for a lens.
- Elements never overlap, at the vertices or towards the rim: dragging, placing, appending,
  inserting and swapping keep `gaps.touching_gap_mm` between neighbours. A pair already closer
  (imported) may stay so but not get closer (`gaps.Clearances`). Flipping (`assemblies.overlap_when_turned`)
  and replacing change shapes, so they are refused by `gaps.new_overlap_mm` instead. A lens block dragged past the centre of a neighbouring block -> swap, if
  the wider gap it may need fits (`moving._try_swap`).
- Locked gaps join lenses into a block that moves as one; asm inner gaps are always locked.
- Locked gaps and thickness: a lens, real or paraxial, never goes into a locked gap without
  unlocking it. An aperture (no thickness) may, placed or dragged there: it splits the gap into
  two locked ones and joins the asm; nothing else moves. Dragged on, or deleted, it leaves what
  was around it locked and the asm whole (`c.moving`).
- Several elements may share a z (an aperture touching a lens): z alone gives no order
  (`placement._insertion_index`). A drag never brings the first element or the image gap
  inside their limits (`moving._end_limits`).
- SP never behind the first lens, mirror or scanner (`placement.first_path_element`: the first
  element that is not an aperture/obstruction; with object points any element; #486).
  SP gap locked at 0 mm by default, so SP follows the first lens. The lock ties SP to a first lens with
  nothing but apertures in front: a lens appended or inserted behind a mirror does not hold it
  (`_append_element`, `front_limits`), and a mirror/scanner inserted in front of a locked SP that would
  then be behind it releases the lock and puts SP back where it was, else at the start of the axis
  (`release_source_behind_front`). An unlocked SP behind a new mirror is refused
  (`source_plane_problem`). File load repairs a design with SP behind a mirror the same way, with a
  note (`put_source_in_front`). Autofocus's "SP on the first lens" skips a bench with a mirror in
  front (`focusing.source_may_go_to_first_lens`). Edits that can move the first lens go through
  `c.placement` (e.g. `placement.set_gap`, not `gaps.set_gap`). `project_file.save_project` refuses a
  design that would not load.
- The IP is moved only to a real focus, or for a collimated output to where `c.focusing` puts
  it (one beam angle: just behind the last element; else the image of the SP). With neither
  (diverging light; several angles with the SP at the first lens) autofocus raises and "Lock
  focus" leaves it. Never clamp it to the last lens.
- A bare source plane is not presumed to belong on the first lens's F (#279): its gap label warns of
  "off F" only when near. A scanner in front of every lens does belong there (the scan lens's F):
  its gap warns at any distance (#501).
- "Lock focus" goes as near the last element as `focus_z` does (just behind it), not only `minimum_image_gap_mm` (#603: 0.7 mm behind a 354240-B).
- With "Lock focus" on, the IP is no obstacle to a move (`move_element`, `move_to`; with a return pass also the edits
  that can lengthen it): the edit is made with the IP out of the way, then the IP goes back if still behind the last
  element, else along with it, and MW refocuses. Otherwise a lens creeps on by its gap to the IP - 1 mm an event.
  Exception: what does not focus (iris, fold mirror, window, cube, plate) stops before a real focus, or beams' crossing,
  which it cannot move; not where the IP only follows the last element (one collimated beam). New edit that brings
  the last element nearer to the IP: add it to `MOVES` or `RETURN_PASS_EDITS`.
- Locked IP gap: IP moves with the last lens; refuses autofocus, "Lock focus", new lenses behind. Except autofocus (not "Lock focus")
  with only windows behind the last lens (`focusing.sample_gap_index`): they and the IP move together (`focus_by_moving_sample`).
- Edits are refused, never silently adjusted (typed gaps, Plossl overlap); a replacement that overlaps opens a free gap instead.
- `UndoHistory` does not watch: the front end calls `record` when nothing is held (MW does it in
  `recompute_and_redraw`), so a drag = one step; `undo_merge_key` merges spun values.
- `gap_optimisation` builds the OL system once per search and changes thicknesses; never call it
  on the fast path. `gap_search` does the same and takes seconds to a minute: a worker or a script only.
- A new limit for all searches (`gap_search`, `lens_swap`): a field in `DesignRequest` (and of the same name in
  `LensSwapRequest`, which passes it on), a `TargetResult` in `design_check`, its miss in `gap_trials` beside the
  longest length; one that depends on the lens alone can also sift shapes in `LensSifting.sift`. A limit for the searches by
  focal length and beam width too goes in `SearchLimits`.
- `lens_swap`: whatever a swap is to do on the bench goes in `put_lens`, or the list no longer shows what
  applying gives.
- `gap_search`: a rule about one gap (limits, what moves, how light is measured) belongs in `gap_optimisation`,
  which it calls; a new target needs a `TargetResult` in `check_design` and an entry in `Trial.place`'s targets,
  a new limit an entry in `Trial.limits_mm` that is smooth on both sides of 0 (never inf where it is broken).

## Log
In `log/bench.md`: read it only before changing or reversing a decision; add new entries there.

- `c.search_coverage.coverage_words(key, values)`: how thorough a search is, first in the form's outlook (#620). Change it
  with the engine: it is a claim about it. `c.saved_searches.export_search` / `import_search`: a `.raysearch` file is the
  saved result under another name; an imported one becomes a past search.
