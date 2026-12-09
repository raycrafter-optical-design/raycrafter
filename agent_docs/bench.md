# bench: the bench state and every edit to it

## Scope
`c.__init__` (exports OM) `c.state` `c.model` `c.placement` `c.apertures` `c.fold_mirrors` `c.windows` `c.media` `c.immersion` `c.detector` `c.image_surface`
`c.stop` `c.back_aperture` `c.key_planes` `c.evaluation_plane` `c.moving` `c.gaps` `c.assemblies` `c.plossl` `c.replacement` `c.gap_optimisation` `c.focusing` `c.focal_links` `c.history` `c.examples`
`c.named_designs` `c.labels` `c.tolerance_set` `c.tolerances` `c.phantom_settings`.
Tests: unit `test_bench_editing` `test_gaps` `test_gap_locks` `test_source_plane` `test_assemblies`
`test_plossl` `test_lens_replacement` `test_gap_optimisation` `test_undo` `test_unsaved_changes`
`test_apertures` `test_fold_mirrors` `test_windows` `test_media` `test_immersion` `test_aperture_in_locked_gap` `test_detector` `test_image_surface` `test_stop` `test_stop_fill_fraction` `test_back_aperture`
`test_key_planes` `test_rim_clearance` `test_focusing` (incl. #279, data `tests/data/scanner_off_focus.raycrafter`) `test_focal_links` `test_examples` `test_labels`
`test_evaluation_plane` `test_summary_evaluation_plane` `test_evaluation_plane_coupled` (+ `coupled_baseline`, data `tests/data/evaluation_plane_coupled.npz`); gui `test_placing` `test_gaps` `test_assemblies` `test_undo`
`test_apertures` `test_detector`. Also unit `test_placing_beside_apertures` `test_tolerance_set` `test_phantom_settings`.

## Map
- `c.state`: data only. Elements: `PlacedLens` (prescription, z, flip, size) and
  `PlacedAperture` (z, `diameter_mm`, None = open), both with `locked_to_next`, `assembly_id`.
  `BeamField`/`ObjectPoint` (flds), `ImportedSource`, `ScanMirror` (optics.md), OS
  (`elements`; `lenses` = lenses only; flds, `source_z`, `image_z`, locks, asm names, `detector`, `imported_from`,
  `colour_rule` + `colour_rule_automatic`, #284).
  `state_to_dict`/`state_from_dict` = JSON form for other processes (report worker, agent
  link). HOT.
- `c.model`: OM = OS + catalogue + user-parts folder + undo + saved marker + files. Edits are
  one-line wrappers naming their `c.<topic>` function. Field edits carry `_edits_fields`, which
  runs `field_colours.update_automatic_rule` after them (#284: the one place). HOT.
- `c.placement`: make lenses; add/insert/delete elements; SP position; front-of-bench rules
  (`source_plane_problem`, `front_limits`, `keep_source_gap`, `FIRST_ELEMENT_MIN_Z`).
- `c.apertures`: `make_aperture`, `set_aperture_diameter`, `open_diameter_mm` (drawn size of
  an open one).
- `c.fold_mirrors`: flat fold mirrors (`PlacedMirror`, #150): `make_mirror`, `set_mirror`,
  `face_axes`, `rim_points` (outline for drawing). Traced unfolded, as a tilted air surface with
  the face's outline (`c.optic_builder`); `z` stays distance along the light.
- `c.windows`: flat plates (#185): `make_window`, `set_window` (placed as a replaced lens:
  locked gaps first, else centred; None keeps a setting), `named_coating`, `WINDOW_COATINGS` (Thorlabs and Edmund tables). A window
  is a `PlacedLens` with `window` (`WindowSpec`: material, thickness, coating) set.
- A paraxial lens with aberrations (#323) is a paraxial `PlacedLens` with `aberrations`
  (`LensAberrations`) set: `c.placement.make_paraxial_lens(..., aberrations)`, `set_lens_aberrations`
  (None makes it plain again; OM wrappers). Physics and the decision: optics.md, `c.aberrated_lens`.
- `c.media`: a medium in a gap (#186): `set_gap_medium` (with `joined_gaps` across open
  apertures), `open_aperture_problem`, `check_numerical_apertures`, `medium_index`. Kept as
  `medium_after` of the element in front (`OS.source_medium` for the SP gap); the reorder
  rules are in its docstring and in `c.placement`, `c.moving`, `c.assemblies`, `c.replacement`.
- `c.immersion` (#318): a catalogue design's front (object-side) medium (`object_medium`, its
  `SURF 0`, as the ZMX import reads it). Placing it fills nothing; `immersion_warnings`
  (`get_summary`, `Bench.summary`, report, status line) names the gap on its front
  (`object_side_gap`: the SP gap or the one in front; after it if flipped) while it holds
  another medium; Water stands in for a design's model water (`WATER_TOLERANCE_N_D`). Found by
  part number in `l.vendors`.
- `c.detector`: the sensor on the IP (`OS.detector`, one at most; `Detector.acceptance_na`, a fibre's face: `accepted` / `within_acceptance`, used by the detector fraction and `c.collection`, loss `OUTSIDE_DETECTOR_NA`): `set_detector`,
  `changed_detector`, `remove_detector`, `place_detector`; equal-area `pupil_points` and
  `contains`. `c.analysis` traces them.
- `c.image_surface`: the IMG shape (#191): `ImageShape` (`image_shape(state)`) of
  `OS.image_tangential_radius_mm` (y-z) and `OS.image_sagittal_radius_mm` (x-z), inf = flat,
  + = centre towards +z; equal = sphere ("bowl"), else a toroid as Zemax TOROIDAL.
  `set_image_radius` (one radius = bowl), `image_sag_mm`, `on_shifted_image` (moving the IMG
  moves the surface: use it, not position + slope*t), `on_vertex_plane` (for results about planes).
  `OS.image_semi_aperture_mm` (#225; None = none): a round centred opening, `set_image_semi_aperture`
  (0 or None removes it), `inside_image_aperture` (what the share of light uses; the trace does not),
  `image_aperture_marks` (the bars the side view and report draw). It moves with the image.
- `c.stop`: which element is the aperture stop (`is_stop`, one at most) and whether the flds
  fill it (`OS.fields_fill_stop`): `set_stop`, `set_fields_fill_stop`, `filled_stop`; never while the scan mirror
  or a light guide sets the light (`fill_refusal`, `light_set_elsewhere`: the setter raises, automatic triggers skip,
  `filled_stop` is None under a guide; `with_stop_filled` drops the guide from its copy); where in
  the element it is (`stop_surface_number`, `stop_z_mm`, `stop_radius_mm`: a design's own
  stop, else the front). A design brings its stop (`take_up_own_stop`, called by
  `c.placement` and `c.replacement` as lenses go on the bench). A user part's saved marks (#308):
  `placement._hand_on_roles` keeps `is_stop` / `is_back_aperture` only if the bench has none (first
  of each); a kept own stop (`has_own_stop`) has the flds fill it, as `take_up_own_stop` would;
  otherwise `fields_fill_stop` is untouched (`c.moving` re-inserts apertures this way). `OS.stop_fill_fraction` (#204,
  0.05 to 1, `set_stop_fill_fraction`): the flds' rays fill that part of the stop's radius;
  `FilledStop.filled_radius_mm` is what `ray_launch._Aim` aims at (and scales its tolerance and
  warm start by). `with_stop_filled` (overlays, vignetting, image simulation: "the whole stop lit")
  sets it to 1 in its copy. Uses that follow it by themselves: the rays (width, NA in
  `StopSetValues`), f-number (the beam through, so ~1/f), Gaussian edge (`ray_weights` use pupil
  coordinates; `beam_profile_text` says so), 3D/side view/report (they draw the rays).
- `c.back_aperture`: which element the beams are looked at on (`is_back_aperture`, one at most):
  `set_back_aperture`, `back_aperture_index`, `clear_radius_mm`. Analysed by `c.field_sweep`.
- `c.key_planes`: focal points of each lens or asm (`all_focal_planes`, `lens_unit`), foci of the
  selected fld (`foci`); `anchors`, `targets`, `snap`, `move_to` (exact, or refused). `source_planes`:
  the source as a target when it has a place of its own: scan mirror, object plane, the pivot of beams
  at several angles (`fields.has_angled_beams`, #286) or the point diverging beams come from
  (`fields.diverging_point_distance_mm`, "point source", #300), and stays put (#260); `takes`: only a
  lens's focal points go on it. `placement.source_gap_holds`: with no lens the lock holds only where
  `fields.source_plane_is_placeless` (collimated beams at one angle, no scanner; #300).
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
  image simulation and the Seidel plot follow too (#249, analyses.md log 261205).
- `c.tolerance_set` (#252): the design's tolerance set, pure data (`OS.tolerances`, a
  `ToleranceSet`): mounting tolerances (decentre, tilt, gap), per-lens `ElementTolerances` by
  element id (None = default), compensator gaps, `auto_pick_gap`, `included_tolerances`
  (`INCLUDED_NAMES`: `TOLERANCE_NAMES` and `SOURCE_KIND`), Monte Carlo count and seed,
  criterion wavelengths, `strehl_drop`; the source's placing (`source_decentre_mm`,
  `source_tilt_deg`, `source_gap_mm`, #254; optional in the file, older files gain the kind).
  File form by element index: `tolerances_to_file`, `tolerances_from_file` (null = defaults).
  Changes no optics (`OS.modified_since_import` ignores it).
- `c.phantom_settings` (2p_tissue_phantom #13 #14): the design's tissue phantom and emitter
  (`OS.tissue_phantom`, `OS.emitter`; `c.tissue_scattering` dataclasses; None = none / the default). `PRESETS`,
  `set_tissue_phantom` (preset or the design's own, values replace; with a coverslip on the SP,
  `scattered_collection.has_coverslip`, fills the SP gap with `phantom_medium` (in `c.scattered_collection`), a model glass at the phantom's n and
  wavelength, the medium before kept in `OS.source_medium_before_phantom`, the medium put there in `OS.source_gap_tissue`
  (cleared by `clear_tissue_phantom` and by `media.set_gap_medium` changing the medium at the SP; file key added within
  format 32, `LATE_DESIGN_KEYS`: missing reads as null); without one the SP gap is what is above the
  tissue and is kept, but `_restore_source_gap` puts back the medium before if the tissue's is still there from a
  coverslip since removed), `phantom_warnings` (no warning for no coverslip or air above; none for the wavelength: `set_tissue_phantom` gives every fld the phantom's, `fields.set_wavelengths`), `tissue_top_properties`
  (`get_design`'s `tissue_top`: z_mm, coverslip, medium) and `tissue_top_summary` (its line in `phantom_details`), `clear_tissue_phantom` (`_restore_source_gap`),
  `set_emitter` (from `emitter_in_use`; None = `default_emitter`, a disc of the object-field radius, 1 um, depth 0),
  `design_phantom` (for the analyses; refuses no phantom). File form `phantom_to_file` / `emitter_to_file` (inf = null).
  Changes no optics (`OS.modified_since_import` ignores both); ZMX leaves them out (`c.zmx_left_out`).
- `c.tolerances` (#252): the rules. `lens_tolerances` -> `LensTolerances` (value + basis of
  each: set for this lens, the mounting default, or the vendor's figure from `VENDOR_TOLERANCES`
  (one basis text per figure, so a singlet's names no doublet)
  by catalogue vendor, else `TYPICAL_TOLERANCES` marked "assumed"; an ideal lens has no
  thickness or wedge, a flat element no focal length, the last element no gap);
  `source_name` ("Scanner" / "Object" / "Input beam") and `source_tolerances` (a
  `LensTolerances`; 0 with the reason as basis where meaningless, `NOT_APPLICABLE_BASES`);
  `set_tolerances`, `set_element_tolerances` (validated, all or nothing),
  `compensator_gap_indices`, `tolerance_set_summary` (for Bench/MCP).
- `c.labels`: the user's names (#109): `set_label` (every element has `label`; `name` is the
  label, else the part number or usual name). `assemblies.rename_assembly` names an asm. Names
  change no optics (`OS.modified_since_import` ignores them); saved in project files and parts. A name
  passes to the lens that replaces it (`c.replacement.replace_lenses`); deleting drops it.
- `c.moving`: `move_element` (drag an element with its block; swap neighbouring blocks; loose
  apertures).
- `c.gaps`: `AirGap`, `air_gaps`, `set_gap`, `set_gap_locked`, `block_indices`/`blocks`,
  `is_held_aperture`,
  `minimum_gap_mm` / `touching_gap_mm` (use surface sag), `Clearances` (what an edit may leave), `MIN_IMAGE_GAP_MM`, `gap_index_at` (picking a gap at a z),
  `facing_surface`.
- `c.assemblies`: make/split/flip asm; `flip_lens`.
- `c.plossl`: `make_plossl` (from one lens), `face_as_plossl`, `replace_plossl_pair`.
- `c.replacement`: replace a lens/run in place, anchored on rear PP.
- `c.gap_optimisation`: `optimise_gap` (collimate / focus) on a copy; a heavily cut beam is
  measured with a fitted pattern (`c.pupil_fit`, #193); `apply_optimisation`;
  `suggest_flip`. Slow path only. A gap that loses light has the finite `LOST_LIGHT_MERIT` (an
  infinite one made Brent's refinement warn "invalid value", #302).
- `c.focusing`: where the IP belongs. `focus_z` (the IP only, as "Lock focus" uses): a real
  focus; else for a collimated output `collimated_image_z` (one beam angle: just behind the
  last element; else `source_image_z`); else refused. `autofocus` also puts SP on the first
  lens where `source_may_go_to_first_lens`. `gap_optimisation.apply_optimisation` does the same
  after collimating the system (#57). Its tests `real_focus_z` and `is_collimated` are also
  those of `c.availability` (analyses.md), and `real_focus_z` also of rays through focus and the
  focal shift. A real focus: behind the last lens, within `FURTHEST_FOCUS_MM` (3000) of it,
  collimated or not, and narrower than `FOCUS_SHRINK` of the light at the lens (#167).
  A collimated output whose SP has no real image refuses with `no_source_image_error`: a
  `SourceOffFocusError` (a `ValueError`; the GUI offers the cure) naming the SP, its distance
  from the first lens unit's F and where the beams cross with it on F, only when that is a real
  image; else the plain message (#279).
  Criterion at a real focus: `FOCUS_ON_SPOT` (default) or `FOCUS_ON_WAVEFRONT`
  (`PupilWave.best_focus_offset_mm` over the RMS wavefront's own `nodes`, traced with `quadrature=True` as the window's RMS is, #275; closed form for plane waves; repeated from the new plane,
  at most `WAVEFRONT_FOCUS_STEPS`, because the exit pupil's sphere moves with it, #199). `OM.focus_criterion` = the window's choice
  (Focus button, "Lock focus"); not in OS, not saved. `Bench`/agents pass `criterion`, default spot.
- `c.focal_links`: planes beside a lens or asm against its focal points (#57): `focal_links`
  (SP, apertures, IP), `gap_notes` (what SV's gap labels add), `planes_matter` (when "close but
  off" is worth saying), `FocusWatch` (a lens change took a plane off), `put_back_on_focus`
  (makes room for an aperture off either end: shifts the whole design, or moves the IP back).
  `put_source_on_focus` (#279; `source_link`, `source_noun`, `put_source_on_focus_text` = the
  action's words, None when nothing to do): SP onto the first unit's F, SP only; refused for a
  locked source gap or an F in front of the axis start. With the scan mirror on, `gap_notes`
  warns of a source gap off F however far (Rob, 261206).
  Focal distances are cached per lens: cheap on every drag step.
- `c.history`: `UndoHistory` of whole-OS deep copies, each with a tag (OM: the chosen named
  design, so undo gives it back); `same_design` ignores selected fld.
- `c.named_designs`: `NamedDesign` (name, note, bench copy); add/update/edit/remove, choosing one
  (`design_for_bench`), `matching_design`. Held by OM beside the bench (`OM.named_designs`), not
  in OS; OM's `current_design` and `design_is_edited` say which one the bench is (#81).
- `c.examples`: built-in example designs (`EXAMPLES`: beam expanders, telescope, scan relay,
  `basic_microscope`, `phantom_relay` and `light_guide_relay`: a 4f relay of ideal lenses with
  the Zinter phantom or a fibre, `_relay_4f`), parts on the bench with no teaching text; Help > Examples and File >
  New from Example. Collimating gaps are solved when built, then locked.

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

## Rules and pitfalls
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
- A fold mirror is a "thin insert" (`c.state.is_thin_insert`) as an aperture is: the rules for
  placing, locked gaps and deleting test that, not `PlacedAperture`. It is never the stop or the
  back aperture, and an assembly holding one cannot be flipped. Its face reaches in front of and
  behind its z; nothing keeps it clear of its neighbours. `OS.last_back_z_ignoring_mirrors` and
  `first_surface_z_ignoring_mirrors` are what analyses use to see the lenses (analyses.md).
- The detector is not an element: it lives on the IP, blocks nothing and is not in OL or ZMX.
- The back aperture is a mark like the stop: replacing the lens passes it on, a Plossl keeps it
  on its first lens, it changes no optics (left out of `modified_since_import`), not in ZMX. It
  may be an open aperture (a plane with no light blocked): it then has no size
  (`c.back_aperture.has_no_size`) and every view draws it as a plane of fixed height.
- A stop aperture is never open. Replacing the stop lens passes the role on. With no stop (cleared
  or deleted) `OS.fields_fill_stop` is off too.
- An open aperture has no OL surface (`surface_count` 0), so it cannot change a result.
- A block of apertures alone is "loose": lenses never swap with or push it (`c.moving`). Only a
  single aperture enters locked gaps; a joined group of them does not.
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
- SP never behind the first lens. SP gap locked at 0 mm by default, so SP follows the first lens.
  Edits that can move the first lens go through `c.placement` (e.g. `placement.set_gap`, not
  `gaps.set_gap`). `project_file.save_project` refuses a design that would not load.
- The IP is moved only to a real focus, or for a collimated output to where `c.focusing` puts
  it (one beam angle: just behind the last element; else the image of the SP). With neither
  (diverging light; several angles with the SP at the first lens) autofocus raises and "Lock
  focus" leaves it. Never clamp it to the last lens.
- A scanner is presumed to belong on the scan lens's F; a bare source plane is not (#279):
  only with `OS.scan_mirror.enabled` does the source gap label warn of "off F" at any distance.
- Locked IP gap: IP moves with the last lens; refuses autofocus, "Lock focus", new lenses behind.
- Edits are refused, never silently adjusted (typed gaps, Plossl overlap, replacement overlap).
- `UndoHistory` does not watch: the front end calls `record` when nothing is held (MW does it in
  `recompute_and_redraw`), so a drag = one step; `undo_merge_key` merges spun values.
- `gap_optimisation` builds the OL system once per search and changes thicknesses; never call it
  on the fast path.

## Log
### 261126 Undo = whole-OS snapshots (#37)
D: `c.history.UndoHistory` stores OS copies, recorded when nothing held (drag = 1 step). Quick
edits to one value merge. New/Load clear history.
W: snapshots cover future OS fields (locks, goals) free; cheap. Merge stops spinbox flooding.
Clearing simplest; unsaved-changes prompt exists. Merge+clear: Rob agreed.

### 261126 Typed gaps refused, not adjusted (#35)
D: too-small gap (surfaces overlap, or <1 mm to IP) refused, minimum shown. "Lock focus" on ->
IP gap can't be typed. Plossl inner gap shown but fixed. Dragging unchanged (can still overlap
concave lenses at the rim).
W: silently changing a typed number misleads; "Lock focus" would overwrite it at once. Rob agreed.

### 261126 Gap locks = flag per lens; Plossl pair = locked pair (#36)
D: `PlacedLens.locked_to_next` + `OS.image_gap_locked`. Locked gaps form blocks that drag/swap as
one. Locked IP gap moves IP with last lens; refuses autofocus, "Lock focus", lenses behind;
typing a locked gap refused. Rob chose this over replacing `group_id` with locks.
W: one mechanism for moving together; a pair keeps an identity for flipping and saving.

### 261126 Assemblies replace Plossl groups; user parts in the user's folder (#43)
D: `group_id` -> `assembly_id` + a name per asm in OS. Plossl = asm named "Plossl pair". Lock
gaps then "Make assembly"; flip reverses and flips lenses in place. "Save as user part" -> JSON
in the platform data folder (`c.user_parts`). Scripts: `plossl_group`/`split_plossl` ->
`assembly`/`split_assembly`, no alias.
W: Rob chose the user folder so parts are shared between designs.

### 261126 Fields defined at a SP with its own z (#41)
D: `OS.source_z` is where each fld's diameter, offset, angle, vergence apply. SP gap locked at
0 mm by default (follows the first lens); unlocked, SP stays and lenses stop at it. Rob's choice.
X: 261124 "beam defined at first lens's front vertex" (optics.md); offset rule of 261124 "ZMX
fields are aimed through the stop" (files.md).

### 261126 Replacing a lens keeps its rear PP (#63)
D: "Replace with same f…", "Swap lens…", "Replace with paraxial" put the new lens's rear PP
where the old one's was. Locked gap in front keeps the front vertex; behind keeps the back
vertex; overlap refused. Plossl member: replace both or split. Picker coating filter defaults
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
or its whole asm). Core takes any lens behind the gap (`measure_after_lens_index`); later lenses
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
D: a zero-thickness aperture may be put into a locked gap, slides within it and leaves it locked
when deleted. Real and paraxial lenses still need the gap unlocked. Rob's rule.
W: it changes no lens spacing; needed for a stop at the intermediate focus of a fixed relay.

### 261128 Apertures drag into and out of locked gaps
D: dragging a single aperture puts it in the free place nearest the pointer, in or out of
locked gaps and asms, as deleting and placing it would. Rob's choice.
W: being able to place one there but not drag it there was unexpected.
X: in 261128 "Apertures may stand in a locked gap or inside an assembly", the aperture only
sliding between its neighbours.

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
is the design the bench matches, else the last chosen ("edited"). Choosing one is an undo step;
keeping, renaming and forgetting are not. A named design has no import record. Rob chose named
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
(not with the scan mirror on). Added, inserted or swapped in; not on loading a file.
W: Rob chose this over only tagging it, or nothing: a design's rays should go through its iris
without being asked. Typed widths and object NA are then unused until filling is unticked.

### 261201 Autofocus may go by the RMS wavefront error
D: second criterion beside the smallest RMS spot (still the default), of the selected fld only.
Right-click menu of the Focus button; "Lock focus" follows it. Rob asked for Zemax's most
plausible alternative.
W: with spherical aberration the smallest spot is a ring. Zemax's Quick Focus has spot radial, x,
y, and wavefront; x and y are for astigmatism. Zemax averages all flds and wavelengths; RaCr not.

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
X: in 261126 "Typed gaps refused, not adjusted", dragging left unchanged.

### 261202 The image surface may be a sphere (#191)
D: `OS.image_radius_mm`. Moving the image moves the sphere, and results about planes use the
plane through its vertex.
W: needed to match Zemax on the TWINKLE lenses; position + slope*shift through focus was 4 %
off on a steep case, so rays are intersected with the moved sphere.

### 261202 The image has a tangential and a sagittal radius (#191)
D: two radii; equal = a sphere, else a toroid as Zemax's TOROIDAL. "Bowl" (keep them equal) is
the window's editing aid, not saved. Format 20.
W: a toroid has exact circles in both planes and is what Zemax exchanges; Optiland's biconic is
a sum of two circles, no sphere when the radii are equal.

### 261202 One test for a real focus, measured from the last lens (#167)
D: `focusing.real_focus_z` for autofocus, through-focus, rays through focus and focal shift; a
focus counts up to 3000 mm behind the last lens, collimated or not. Rob chose this.
W: they disagreed (600 mm for a collimated output vs 2000 mm, NA > 1e-4), both from the IP, so
autofocus depended on where the IP was. 3000 covers the f = 2500 catalogue lens. Rejected: 2000;
600 for collimated outputs (a 1 mm beam through f = 1000 mm would have no focus).

### 261203 Flips and replacements that overlap at the rim are refused (#194)
D: refused, not made by opening the gap. An overlap the bench already had may stay but not grow
(`gaps.new_overlap_mm`). Rob agreed.
W: as other edits that do not fit. `Clearances` is for moves; these edits change shapes.

### 261203 Every element can be named; `name` is the name (#109)
D: `label` on lenses and apertures as on mirrors; `name` returns it, else the usual name, so
focal points, snaps, tags, report and agents show it. Asm renamed with `rename_assembly`. Not
written to ZMX (Zemax is surface-based). Fields not named yet. Rob's choices.
W: one property used everywhere, rather than a separate display name to wire into each label.
N: `c.model` is now just over 1000 lines (two wrappers); split it when it next grows.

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
It is not an Optiland aperture: Zemax's spot operands (RMS vs field) are not cut by the image CLAP, but its
ray fan and its surface counts are (#228), so `c.vignetting`'s share of light and `compute_ray_fan` apply it. Rob: "do it"
(2026-12-03), as a design feature for sensors, field stops, pinholes and fibre cores.
W: twinkle_collection: the clipped trace made fans and RMS spots disagree with Zemax's (14.6 % of fan points
in one program only at +-10 deg, RMS 5 % low from 5.4 deg); only the share of light matched.
N: (#228, 261203) the first finding, that fans are not cut by the image CLAP, was confounded: the chief ray was blocked
and subtracted as NaN, so the clipped fan was empty. With the fan drawn against a blocked chief ray, twinkle_collection's
fans end where Zemax's do, at the rays landing on the opening's edge (|y| = 2.4997 mm at +-10 deg). The spots: Zemax's
RMS-vs-field operand ignores the opening (RayCrafter equals it to 1e-8 up to 7.2 deg), so the spot stays uncut.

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
D: in a gap only (inside a lens refused), from the first lens's back to the IP. It keeps its z when
elements or the IP move; while an edit leaves it inside a lens (-> nearer face), in front of the
first lens's back or behind the IP, it is used there and returns to its z once free. Re-coupling
keeps the z; the first separation puts it half-way from the first lens's back to the IP.
W: as the SP keeps its z; nothing to refuse after other edits, so no edit learns about the EP.
Rejected: refusing edits that cross it (#245: "let the EP move out of the way").

### 261204 The tolerance set is part of the design (#252)
D: `OS.tolerances`: mounting tolerances set by the user with per-lens overrides; manufacturing
tolerances default from the vendor's spec for the catalogue family and are editable per lens;
saved in project files (format 27).
W: the issue (proposal item 2).

### 261205 A scanner is not tied to a lens it never had a gap to (#265, #260)
D: with a scan mirror and no lens, the source gap's lock does not hold: the first lens leaves the
scanner where it is and unlocks the gap. Switching the mirror on with the SP on the first lens
moves the SP to the axis start, unlocked. Lenses snap and "Move to" by F/F′ onto scanner or object.
W: the default lock put a 0 mm gap under a physical mirror. A lock with a non-zero gap is kept.

### 261205 The evaluation plane may go behind the image plane (#245)
D: no upper limit on the EP; the analyses cut the design there as if nothing were at the IP. The SV
draws faint ghost rays from the IP to it, and dragging it at the right edge grows the axis.
W: Rob: stopping at the IP is unexpected for a user. Growth by timer, not per mouse move, so a
resting pointer grows it steadily. X: the upper limit in "261204 Evaluation plane editing rules".

### 261206 Cutting a perturbed design off keeps its misalignments (#253)
D: `evaluation_plane.cut_off` of a `PerturbedState` returns a `PerturbedEvaluatedState` (`c.perturbation`) with the misalignments of the lenses kept, not a plain `EvaluatedState`; no special case in tolerancing. Logged in analyses.md ("Tolerancing judges and refocuses at the evaluation plane").
W: a cut build lost its decentres and tilts. Rob asked for the tolerance analysis at the EP (#253).

### 261206 A scanner off F is flagged and fixable; autofocus says why it refused (#279)
D: with the scan mirror on, the source gap label warns "x off F" however far the SP is from the first lens's F
(tooltip: a scanner normally sits there); without it nothing changes (near-F rule only). Autofocus's refusal
for a collimated output with no real SP image names the cause (SP off F of the first lens unit, and where the
beams cross once on F; plain message if on F would not give a real image). `focal_links.put_source_on_focus`
(gap menu "Put scanner on F of ..", a bar with that button after the refusal, `Bench`/MCP `put_source_on_focus`)
moves the SP only, refused while the source gap is locked. Rob: "If there are scanners on the bench then we
should assume something needs to be 1 f from the scanners. So it's ok to have the flag in this situation.
Normally I would not presume what the user intends."
W: the design of #279 had its scanner 32.3 mm off F (more than `NEAR_SHARE`), so autofocus failed silently.
`has_one_beam_angle` moved to `c.fields` so `c.focusing` may import `c.focal_links`.

### 261206 Beams at several angles: the source plane is built on like a scanner (#286)
D: on an empty bench with beams at two or more angles the source gap's lock does not hold (as for a lone scanner, #265):
the first lens leaves the source plane where it is and unlocks the gap. The plane is a snap and "Move to" target for a lens's
F ("its F on the source plane"), unless a lock holds it on the first lens with no gap. One angle: unchanged. The off-F
warning stays for scanners only (#279). Rob (#286): "The lens also does not snap its front focal plane to the source. That
should happen, I feel."
W: the default lock put the plane on the first lens (an object plane the lens could not leave), the same fault as #265.

### 261206 The source gap's lock holds on an empty bench only where the source plane is placeless (#300)
D: `placement.source_gap_holds` (empty bench) = locked and `fields.source_plane_is_placeless`: only collimated
beams at one angle, no scan mirror, no pivot z. Every other source (scanner, beams at several angles, beams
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

### 261207 An immersion objective brings its medium (#318)
D: a catalogue design whose file has its object in a medium, put first facing the source, fills an
empty SP gap with it (same undo step; the window says so); otherwise `immersion_warnings` warns.
W: the coordinator's decision under Rob's standing instruction, after review of #320: as the ZMX
import does with surface 0; a forgotten water over-states collection by up to 43 %.

### 261207 An immersion objective fills nothing; it warns by orientation (#318)
D: placing a catalogue immersion design changes no medium. `immersion_warnings` names the gap on
its front (in front, or after it if turned round) while it lacks the design's medium.
W: Rob's preference (2026-12-07): the fill was confusing, and he turns the objective round to
focus a scanned beam into water on its right. X: 261207 "An immersion objective brings its medium".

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
